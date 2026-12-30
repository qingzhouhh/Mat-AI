# 伪标签、仲裁与人工审核流程

伪标签用于补充训练数据，不代表已经验证的真值。本文说明候选如何生成、仲裁、校准、审核和发布，以及哪些数据不能进入训练导出。

当前实现位于 `matcurvs_patch/pseudolabels/`，命令行入口位于 `scripts/*pseudo_label*.py`。小型可运行样例在 [`examples/pseudo_labels/`](../examples/pseudo_labels/README.md)。

## 1. 数据边界

流程遵守以下约束：

- 自动接收只允许 `split=train`。
- `validation`、`test`、`diagnostic`、`holdout` 不进入训练导出。
- 构建版本前必须提供非空的 Holdout 锁；样本 ID 或分组 ID 命中锁时，即使候选自身标记为 `train`，也直接判为 C 级并拒绝。
- 没有 `group_id` 的候选不能自动接收，避免无法检查论文或底图级泄漏。
- 同一轮模型生成的伪标签不得用于评估该模型。每条决策都记录 `same_round_evaluation_allowed=false`。
- `draft` 策略永远不会产生 A 级；只有经过 Validation 校准的 `calibrated` 策略可以自动接收。
- 最终指标必须以独立 Holdout 和真实标注为准，不能使用伪标签替代。

## 2. 流程

```text
多个提取器或模型
        |
候选 JSON/JSONL
        |
字段校验、内容寻址和重复合并
        |
按 (sample_id, task) 分组
        |
证据评分 + 来源验证 + 模型一致性
        |
Validation 校准阈值
        |
  A 自动接收      B 人工审核      C 拒绝或弃权
        |               |               |
        +---------------+---------------+
                        |
             追加审核事件、重建有效状态
                        |
               训练导出 JSONL
                        |
             版本校验 / 激活 / 回滚
```

## 3. 候选结构

一个候选表示某个模型在一个样本、一个任务上的一次预测。JSONL 每行一个对象，必要字段如下：

```json
{
  "sample_id": "sample_001",
  "task": "trajectory",
  "source_model": "curve_tracker",
  "model_version": "v1",
  "weight_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
  "prediction": {"curves": [{"bbox": [12, 20, 180, 96]}]},
  "confidence": 0.94,
  "evidence": {
    "ink_support": 0.96,
    "geometry_continuity": 0.91
  },
  "hard_failures": [],
  "split": "train",
  "paper_id": "paper_001",
  "group_id": "paper_001"
}
```

支持的任务为 `foreground`、`instance`、`trajectory`、`curve_count`、`x_axis`、`label_binding` 和 `ocr`。

`candidate_id` 由候选内容计算，相同内容重复出现时自动合并，并在 `provenance.occurrences` 中保留来源文件和行号。重复内容若来自不同 Split、分组或论文，流程标记冲突，不会静默采用第一条记录。

`confidence` 和 `evidence` 的取值范围是 `[0, 1]`。缺失、越界或非数值会写入 `validation_issues`，并阻止 A 级自动接收。

## 4. 策略与计分

策略文件定义阈值、最低独立来源数、最小模型一致率、特征权重、各任务必需证据和已验证来源。默认策略模板见 [`configs/pseudolabels/pilot_policy.json`](../configs/pseudolabels/pilot_policy.json)。

| 任务 | 默认必需证据 |
| --- | --- |
| `foreground` | `ink_support` |
| `instance` | `ink_support`、`geometry_continuity` |
| `trajectory` | `ink_support`、`geometry_continuity` |
| `curve_count` | `count_evidence` |
| `x_axis` | `axis_constraint` |
| `label_binding` | `legend_consistency` |
| `ocr` | `text_consistency` |

候选分数由 `confidence` 和任务相关证据加权得到。评价证据时只使用该任务必需的特征以及候选实际报告的特征，避免曲线数量、OCR 等任务因其他任务特征缺失而被系统性压低。缺失必需证据会单独记录，并阻止自动接收。

`decision_score` 是排序分，不是概率。校准后的 `accept_threshold` 也只是同一计分函数上的阈值，不应写成“95% 置信概率”。

来源验证同时检查 `source_model`、`model_version` 和可选的 `weight_sha256`。生产策略应固定版本和权重哈希；版本为 `unspecified` 的候选不能通过来源验证。

如果两个来源名称指向相同的 `weight_sha256`，它们会被视为同一模型权重，不能重复计入独立来源数。

## 5. A、B、C 决策规则

| 级别 | 状态 | 典型条件 | 训练用途 |
| --- | --- | --- | --- |
| A | `auto_accepted` | `calibrated` 策略；Train；分数达到接收阈值；已验证独立来源数达标；模型一致；必需证据齐全；无硬失败和冲突；未命中 Holdout | 可自动进入训练导出 |
| B | `needs_review` | 至少有一个可选候选，分数达到复核阈值，但存在来源不足、证据不足、模型分歧、同源分歧、曲线数量冲突等未决问题 | 只有人工接受后才进入训练导出 |
| C | `rejected` | 命中 Holdout、非 Train、Split 冲突、分组缺失，或没有可用候选 | 不可进入训练导出 |
| C | `abstained` | 所有候选硬失败，或候选分数低于复核阈值 | 不可进入训练导出 |

一致性按任务计算：

- `curve_count` 比较曲线数量。
- `trajectory` 和 `instance` 比较轨迹数量以及曲线包围框的匹配程度。
- `foreground` 优先比较 Mask 哈希，其次比较包围框。
- 其他任务使用预测内容的词元相似度。

当前相似度用于第一版流程基线，尤其轨迹只比较数量和包围框，不等价于最终轨迹 IOU。正式扩大伪标签规模前，应按阶段 4 的训练结果替换或扩展排序器。

同一 `source_model` 对同一组产生多个不同预测时，会记录 `within_source_disagreement` 并进入人工审核，避免每个来源只挑最高分结果而隐藏内部冲突。

## 6. Validation 校准

校准只读取 `split=validation` 的候选和真值。候选文件里出现其他 Split，或样本、分组命中 Holdout 锁时会直接报错。

真值每行至少包含 `sample_id`、`task`、`split=validation`、`group_id`，以及下列二选一：

- `correct_candidate_ids`：正确候选 ID 列表。
- `correct_source_models`：在该验证组中预测正确的来源列表。

列表可以为空，表示所有候选都错误：

```json
{
  "sample_id": "val_00",
  "task": "curve_count",
  "split": "validation",
  "group_id": "val_group_00",
  "correct_source_models": []
}
```

校准先筛出满足来源、证据和一致性条件的验证组，再从低到高尝试阈值，选择满足 `target_precision` 和 `min_accepted_groups` 的最低阈值。这样在精确率达标时保留尽可能高的覆盖率。`min_validation_groups` 按真值中不同的 `group_id` 计数，避免把同一论文或底图的多个样本当作相互独立的校准组。

报告记录候选文件哈希、真值文件哈希、验证组数、接收组数、精确率、覆盖率和校准前策略哈希。阈值是否稳定仍取决于验证集规模与困难样本覆盖，不能仅凭少量样本得出普适概率。

## 7. 人工审核状态

审核事件只追加，不覆盖原始仲裁结果。同一事件重复提交时按 `event_id` 去重。

| 审核动作 | 允许对象 | 结果 |
| --- | --- | --- |
| `accept` | B 级 `needs_review` | `human_approved`，确认候选进入训练导出 |
| `reject` | Train 的 A 或 B | `rejected`，有效等级降为 C，移出训练导出 |
| `request_changes` | Train 的 A 或 B | 回到 `needs_review`，清除已选候选 |
| `abstain` | Train 的 A 或 B | `abstained`，有效等级降为 C，不进入训练导出 |

`accept` 必须引用可用的非硬失败候选；未指定 `candidate_id` 时采用仲裁阶段给出的 `proposed_candidate_id`。C 级决策和非 Train 决策不接受人工审核事件。

有效状态由审核事件重新计算，`effective_manifest.jsonl` 和 `training_export.jsonl` 都是派生文件。删除或手动修改派生文件后，校验会失败。

## 8. 版本目录与完整性

```text
<root>/
├── registry.json
└── versions/
    └── pseudo_v0001/
        ├── version_manifest.json
        ├── policy.json
        ├── holdout_lock_snapshot.json
        ├── candidate_manifest.jsonl
        ├── decision_manifest.jsonl
        ├── summary.json
        ├── queues/
        │   ├── auto_accepted.jsonl
        │   ├── review_queue.jsonl
        │   ├── rejected.jsonl
        │   └── abstained.jsonl
        ├── review_decisions.jsonl
        ├── effective_manifest.jsonl
        ├── training_export.jsonl
        └── review_summary.json
```

基础文件创建后不再修改。版本摘要覆盖策略、Holdout 快照、候选 Manifest、决策 Manifest、摘要和四个队列的 SHA256。审核事件只追加，每次追加后重新生成有效决策、训练导出和审核摘要。

校验会重新计算候选 ID 和全部仲裁决策，并核对：

- 版本清单、注册表与所有基础文件哈希一致。
- 队列与决策 Manifest 一致。
- A/B/C 规则与策略模式一致。
- 审核事件格式、事件 ID 和引用对象有效。
- 有效决策和训练导出可从审核事件重建。
- 训练导出只能包含 Train、A 或人工接受的 B，且不含 Holdout 样本或分组。

注册表保留构建和回滚历史。回滚前会先校验目标版本，切换后再次校验激活状态。

## 9. 命令示例

以下命令先运行仓库内的小型样例。`$PY` 指项目 Python 环境。

```bash
"$PY" scripts/calibrate_pseudo_label_policy.py \
  --candidates examples/pseudo_labels/validation_candidates.jsonl \
  --truth examples/pseudo_labels/validation_truth.jsonl \
  --base-policy configs/pseudolabels/pilot_policy.json \
  --holdout examples/pseudo_labels/holdout_lock.json \
  --output-policy data/pseudo_labels_pilot/calibrated_policy.json \
  --report data/pseudo_labels_pilot/calibration_report.json \
  --target-precision 0.95 --min-validation-groups 10 --json

"$PY" scripts/build_pseudo_label_version.py \
  --root data/pseudo_labels_pilot/registry \
  --candidates examples/pseudo_labels/train_candidates.jsonl \
  --policy data/pseudo_labels_pilot/calibrated_policy.json \
  --holdout examples/pseudo_labels/holdout_lock.json \
  --version-id pseudo_pilot_v1 --json

"$PY" scripts/review_pseudo_labels.py \
  --root data/pseudo_labels_pilot/registry \
  --version pseudo_pilot_v1 \
  --review examples/pseudo_labels/review_events.json --json

"$PY" scripts/validate_pseudo_label_version.py \
  --root data/pseudo_labels_pilot/registry --version pseudo_pilot_v1 --json

"$PY" scripts/rollback_pseudo_label_version.py \
  --root data/pseudo_labels_pilot/registry \
  --version pseudo_pilot_v1 --reason "restore reviewed version" --json
```

真实任务只需把路径替换为候选文件和 Holdout 锁。候选导出器应把模型原始输出转换为统一的 `prediction` 对象，不要在校验脚本中为特定模型、文件名或样本哈希添加分支。

## 10. 输出与后续训练

训练数据只读取当前激活版本的：

```text
versions/<active_version>/training_export.jsonl
```

每行包含样本与分组、任务、原候选 ID、来源模型和版本、权重哈希、预测、证据、策略哈希、候选 Manifest 哈希及决策 Manifest 哈希。训练脚本可以按 `quality_grade`、`review_status` 和 `label_origin` 筛选，但不应绕过 `training_export.jsonl` 直接读取 B 级审核队列。

当前流程只确定数据契约、仲裁基线、审核和发布闭环。扩大真实伪标签规模前，仍需在阶段 4 中用独立验证结果评估各任务收益，并分别报告 A 级自动接收和人工确认数据的效果。
