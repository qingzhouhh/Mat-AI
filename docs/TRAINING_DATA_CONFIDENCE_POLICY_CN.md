# 真实抽取数据的置信度筛选与训练数据策略

本文说明如何把 MatCurvs 对真实图片的自动抽取结果，按任务分别分流为自动接收、人工复核和不进入监督训练三类。入口为：

```bash
$PY scripts/select_training_data.py \
  --input data/matcurvs_outputs \
  --output data/model_datasets/confidence_selected_v1
```

脚本不复制图片、mask 或完整点集，只输出紧凑 JSONL 决策清单和源文件引用。

## 1. 为什么不能只看 overall confidence

当前 `confidence`、`overall_confidence`、`binding_confidence` 和自动 K 的 `margin` 都是规则自检分，不是统计概率。`0.90` 不能直接解释为“90% 正确”。

同一张抽取结果对不同训练任务的价值也不同。例如：

- 一张只有像素坐标的图不能训练 x 轴标定，但仍可能提供有效前景 mask；
- 相切修复后的并集前景仍可能有用，但尾部曲线身份不能直接当 instance identity 真值；
- 自动 K 低裕量时不能把它当可靠曲线数样本，但不一定影响已经可靠标定的 x 轴。

因此输出同时包含 `task_tiers` 和 `accepted_tasks`。下游必须按具体任务读取，不能只看顶层 `tier`。

## 2. 五类训练任务

| 任务字段 | 用途 | 必需证据 |
| --- | --- | --- |
| `foreground_mask` | 曲线前景/并集分割 | 曲线点、置信度、覆盖率和独立 K；不要求物理 x 轴 |
| `x_axis` | x 轴刻度与物理坐标标定 | `real` 或 `x_real_y_pixel`、x 轴标定置信度与轴质量 |
| `curve_count` | 曲线数预测与自动 K | 独立像素轨迹和自动 K 仲裁裕量 |
| `label_binding` | OCR 图例到曲线绑定 | 一对一绑定、绑定置信度、分配裕量；无标签图记为 `not_applicable` |
| `instance_identity` | 实例分离、轨迹身份与交叉处理 | 前景质量，且没有相切身份修复或已标记的不确定尾部 |

单任务分为：

- `A`：可自动进入该任务训练候选；
- `B`：可进入人工复核/主动学习队列；
- `C`：不进入该任务监督训练，只用于错误分析；
- `not_applicable`：该任务不适用于当前样本，例如无图例标签图。

顶层 `tier` 是队列分流：只要至少一项任务为 A 就进入 `accepted.jsonl`，实际可用任务列在 `accepted_tasks`；没有任何 A 但有 B 时进入 `review_queue.jsonl`；全部不可用才进入 `rejected.jsonl`。

## 3. 默认门槛

默认值只是可审计初值，后续应在人工校准集上按目标精确率调整：

```text
curve confidence              >= 0.90
x calibration confidence      >= 0.90
curve-count confidence        >= 0.85
auto-K arbiter margin         >= 0.20
label binding confidence      >= 0.85
assignment margin             >= 0 px
minimum points per curve      >= 8
minimum curve coverage        >= 0.60
maximum bridge residual       <= 3 px
```

确定性字段的优先级高于单一分数：`fallback_used=true`、无曲线、`curve_completeness.passed=false`、重复标签绑定等会直接拒绝对应任务，不能被高 `overall_confidence` 掩盖。

## 4. 遮挡桥接与相切修复的监督规则

每条曲线都输出：

```json
{
  "observed_point_indices": [0, 1, 2],
  "inferred_point_indices": [3, 4, 5],
  "exclude_occlusion_ranges": [[12.0, 18.0]],
  "identity_uncertain_from_x": 140.5,
  "appearance_supervision_allowed": true,
  "identity_supervision_allowed": false
}
```

训练约束：

1. `inferred_point_indices` 是遮挡桥接插值点，不得作为真实可见像素监督；
2. 出现 `identity_uncertain_from_x` 时，union/appearance mask 仍可能使用，但该 x 之后的曲线身份不能直接用于 instance identity 监督；
3. 多条桥接、桥接残差超阈值或只有插值点没有观测点时，相关任务进入 C；
4. 这些规则只改变训练监督范围，不删除原分析结果。

## 5. 常用命令

指定一个或多个结果文件：

```bash
$PY scripts/select_training_data.py \
  --input data/matcurvs_outputs/run_a/extraction.json \
          data/matcurvs_outputs/run_b/extraction.json \
  --output data/model_datasets/confidence_selected_v1
```

传入 JSONL manifest 时，行内可用 `extraction_file`、`prediction_file`、`result_file`、`label_file` 或 `file` 指向抽取文件：

```bash
$PY scripts/select_training_data.py \
  --input data/model_datasets/real_extractions_manifest.jsonl \
  --output data/model_datasets/confidence_selected_v1
```

需要调整阈值时，所有门槛都可显式传入：

```bash
$PY scripts/select_training_data.py \
  --input real_extractions.jsonl \
  --output selected_v1 \
  --min-x-calibration-confidence 0.93 \
  --min-auto-k-margin 0.25 \
  --min-label-binding-confidence 0.90
```

## 6. 输出文件

```text
accepted.jsonl       顶层 A：至少一个任务可自动接收
review_queue.jsonl   顶层 B：至少一个任务需要人工复核
rejected.jsonl       顶层 C：没有可自动接收或复核的任务
summary.json         总数、任务分级分布、观测点和插值点数、实际门槛
```

每条记录的 `curves` 只保存审计信息，不重复保存完整点集。训练程序应从 `source_file` 读原始数据，然后遵守 `observed_point_indices`、`exclude_occlusion_ranges` 与 `identity_uncertain_from_x`。

## 7. 标注数据的真实作用

运行置信度分流不需要人工标注；它能先把真实数据整理成自动候选、复核队列和拒绝集。但以下事情不能只靠无标注筛选证明：

1. 把 `0.90` 校准为真实 90% 精确率；
2. 判断“加入 A 层数据后 LR/IoU 是否真的提高”；
3. 训练遮挡连接、相切身份或自动 K 校准模型；
4. 证明允许少量 B 层复核数据进入训练不会放大错误。

因此建议两轨推进：

- **无需标注即可做**：置信度分流、遮挡点屏蔽、相切尾部禁用、主动学习队列、固定 hold 数据隔离和保守工程规则；
- **必须用人工标注校准**：阈值、各来源权重、遮挡/相切小模型、自动 K 融合和最终 LR/IoU 提升结论。

人工数据不必全量标注。最省成本的是对 B 层按不确定性抽样，先标 100–200 个 panel 作为校准集，再按任务目标精确率调整门槛。论文/Figure 分组必须在筛选前固定，hold 集不能参与阈值选择。

## 8. 与现有伪标签链路的关系

`scripts/mine_l2_pseudolabels.py` 负责从 L2 先生成初始候选；本入口用于对真实 Agent/MatCurvs 抽取结果做更细的任务级筛选。现有 L2 `A/B/C` 可以继续保留，本入口的筛选结果可作为后续 `build_union_dataset.py`、`convert_l2_pseudolabels.py` 或实例数据构建器的上游门禁。
