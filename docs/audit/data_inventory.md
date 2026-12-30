# 数据集与标注资产审计

审计快照：`f2dc0b7`  
审计范围：仓库本地数据目录、训练切分、合成数据、伪标签、评估清单和人工审核队列。  
边界：所有大体积数据目录当前均不进入 Git；本页只登记本地现状和可复现性缺口。

## 1. 目录概览

以下大小为当前节点上的近似占用，不代表仓库体积。

| 目录 | 目录/文件规模 | 用途 | 治理状态 |
| --- | --- | --- | --- |
| `data/model_datasets/` | 约 303 MB，22 个数据集目录 | 实例、前景、MN union、evidence ranker 训练与评估清单 | 部分数据集有 report/manifest，缺少统一许可与审核字段 |
| `data/synthetic/` | 约 268 MB，6 个版本 | 前景与实例/中心线合成训练数据 | 单图 annotation 存在，缺少数据集级统一 manifest |
| `data/pseudo_labels/` | 约 2.0 GB，27 个版本 | 教师模型和优先级伪标签 | 多版本并存，无统一 manifest、质量等级和审核状态 |
| `data/teachers/` | 约 19 MB，19 个版本 | 教师模型推理记录和预测清单 | 只能按目录和 prediction manifest 追溯 |
| `data/reasoning/` | 约 23 MB，3 个版本 | 推理/校准实验记录 | 非生产训练主数据 |
| `data/annotation_queues/` | 约 7.3 MB，2 个队列、120 个文件 | `agent_smoke_v1`、`l1_instance_review_v1` | 有队列，没有统一 accepted/rejected 回流目录 |
| `data/datasets/` | 约 85 MB | 带隙训练/测试 parquet、COD XRD、QA CSV/JSONL、MatCurvs 示例压缩包 | 数据源和许可未统一写入 manifest |
| `data/reviews/` | 约 1.1 MB，1 个运行数据库文件 | 在线人工审核状态 | 属于运行数据，不进入 Git |
| `data/runtime/`、`data/logs/` | 约 7.7 MB / 26 MB | 运行状态、日志和临时状态 | 运行证据，不是训练数据 |

## 2. L1 实例数据集

### 2.1 版本与规模

| 数据集版本 | Train 面板 / 曲线 / 论文 | Validation 面板 / 曲线 / 论文 | Hold 面板 / 曲线 / 论文 |
| --- | ---: | ---: | ---: |
| `l1_instance_v1` | 93 / 203 / 67 | 20 / 45 / 17 | 88 / 199 / 70 |
| `l1_instance_v2` | 94 / 207 / 68 | 20 / 45 / 17 | 89 / 201 / 71 |
| `l1_instance_v3_overlap_ignore` | 94 / 207 / 68 | 20 / 45 / 17 | 89 / 201 / 71 |

`l1_instance_v3_overlap_ignore` 的 `dataset_report.json` 记录：

- 三个 split 的论文级重叠均为 0：`train_val=[]`、`train_hold=[]`、`val_hold=[]`；这证明该数据集内部的论文分组门禁通过。
- `instance_ready=true`。
- hold 发现 1 个 reject，因此最终保留 89 个有效面板、201 条曲线。
- 每个面板的 manifest 记录 `paper_id`、裁剪框、曲线数量、instance mask、centerline、polyline、颜色特征等。

### 2.2 与锁定 Hold90 的重合关系

锁定 Hold90 清单包含 90 个面板、203 条 GT 曲线。将其与 `l1_instance_v3_overlap_ignore` 的 split 对比：

| 对比 | 重合面板数 | 结论 |
| --- | ---: | --- |
| Hold90 vs `l1_instance_v3` train | 0 | 无面板重合 |
| Hold90 vs `l1_instance_v3` validation | 0 | 无面板重合 |
| Hold90 vs `l1_instance_v3` hold | 89 | 89/89 个实例 hold 全部来自 Hold90；Hold90 另有 1 个面板未进入实例 hold |

因此：

1. `l1_instance_v3` 的 train 和 validation 没有泄漏到 Hold90。
2. `l1_instance_v3` 的 hold 不是第二份独立 Holdout，而是同一来源经过 instance 构建过滤后的 89 个有效面板。
3. Hold90 和实例 hold 的 SHA256 不同，但来源高度重合；评估报告不能用二者的结果互相补充成“两个独立验证集”。
4. 当前锁定基线来自私有 Hold90，仓库内另有 `l1_instance_v3` 的 hold 清单；两者必须分别标注数据集 ID、版本和用途。

## 3. 合成数据

当前有 6 个合成数据版本：

```text
foreground_v5_l1_exact793_seed20261219
foreground_v5_l1_hard300_seed20261218_v3
foreground_v5_mn733_hard300_seed20261218
foreground_v5_mn733_hard300_seed20261218_v2
foreground_v5_mn733_mix793_seed20261217
foreground_v5_mn733_mix793_seed20261217_v2
```

最新实例/中心线训练使用的 `mix793_v2`：

- 793 张图、793 个 annotation 文件；
- run manifest 记录 793 张合成图表、2,329 条合成曲线实例；
- 单图 annotation 顶层字段为 `image_path`、`image_size`、`lines`、`synthetic_metadata`；
- `lines` 是按曲线名组织的字典，每个条目包含 `mask_path`、`point_count`、`points`、`render`；
- `synthetic_metadata` 包含 `capture_simulation`、`dpi`、`font`、`n_curves`、`plot_crop`、`style`。

当前合成数据缺少统一的数据集级 manifest。建议后续补齐的字段包括：

```text
dataset_id / version / created_at / generator_version / seed
image_sha256 / source_version / base_id / paper_id / group_id
license_status / review_status / quality_level / label_origin
```

这些字段正是后续防止训练/验证/测试泄漏和追溯合成来源所需要的，但阶段 0 未修改数据。

## 4. 伪标签、教师输出和实验记录

- `data/pseudo_labels/` 有 27 个版本，包含 L2 和 MN 多轮实验；部分目录较大（例如 `l2_safe_foreground_all3525_v1` 有 3,481 个文件，`mn_round3_gatev2_30` 有 2,419 个文件）。
- `data/teachers/` 有 19 个版本，主要保存教师模型预测和 manifest。
- `data/reasoning/` 有 3 个版本。
- 当前没有统一的 `dataset_report.json` 覆盖这些目录，也没有统一的 `license_status`、`review_status`、`quality_level`、`base_id` 和 `group_id`。
- 伪标签应始终标记为“伪标签/教师输出”，不能自动升级为人工 GT。

## 5. 字段覆盖与数据治理缺口

对 `data/model_datasets/` 下的 38 个 `dataset_report.json` 和 `manifest` 文件进行字段扫描，结果如下：

| 字段 | 覆盖文件数 | 含义 |
| --- | ---: | --- |
| `paper_id` | 22/38 | 已有部分论文级分组信息 |
| `license_status` | 0/38 | 没有机器可查的许可状态 |
| `review_status` | 0/38 | 没有统一审核状态 |
| `group_id` | 0/38 | 没有统一的 `paper_id/base_id` 组合分组字段 |
| `label_origin` | 0/38 | 人工、合成、教师和规则来源没有统一枚举 |
| `image_sha256` | 0/38 | 数据集 manifest 中没有统一图像摘要 |
| `source_version` | 0/38 | 数据版本未在统一字段中追溯 |

此外：

- `data/reviewed/` 不存在，审核结果没有对应到统一的 accepted/rejected 数据回流目录；
- `data/reviews/` 中只有一个运行时 SQLite 文件，属于应用状态，不是可发布数据集；
- `data/annotation_queues/l1_instance_review_v1` 有 113 个文件，但缺少与源数据的统一版本字段；
- 仓库 Git 中没有数据文件，即 `git ls-files data` 为空；公开仓库只提供 `examples/sample_data/`。

## 6. 已有训练数据选择门禁

`agent/training_data_gate.py` 已经提供按置信度筛选训练记录的规则，而不是用所有输出直接训练。

当前默认策略包括：

- 曲线 confidence 至少 0.90；
- x 轴标定 confidence 至少 0.90；
- 曲线计数 confidence 至少 0.85；
- Auto-K 候选 margin 至少 0.20；
- 图例/标签绑定 confidence 至少 0.85；
- 单条曲线至少 8 个点、覆盖率至少 0.60；
- bridge/遮挡修复点不能作为纯点级监督；bridge residual 和 bridge 数量超过限制时进入复核或拒绝；
- 返回 A/B/C 三级，并保留排除理由、bridge 区间和可监督字段。

这个门禁是训练数据治理的基础，但仍需要与统一 dataset manifest、人工审核状态和数据许可字段结合。置信度本身是规则/模型自检分，不是统计正确概率。

## 7. 数据分层建议

数据进入训练前应至少区分以下层次：

| 层次 | 定义 | 当前对应资产 | 允许用途 |
| --- | --- | --- | --- |
| 人工 GT | 明确人工标注、已审核并可追溯 | L1 / Hold90 的部分标注 | 训练、验证、锁定 Holdout |
| 合成 GT | 由可控生成器产生并保留来源参数 | `data/synthetic/*` | 训练和跨域增强，按 `base_id` 分组隔离 |
| 教师/伪标签 | 教师模型输出，保留模型版本和分数 | `data/pseudo_labels/*`、`data/teachers/*` | 候选训练或蒸馏，必须按照置信度和复核门禁筛选 |
| 运行时输出 | 生产 Agent/MCP 的结果和 artifact | `data/artifacts/*`、`data/matcurvs_outputs/*` | 观察、审计和候选挖掘，不能直接当作 GT |

## 8. 当前不可复现或不可直接使用的部分

1. Hold90 原始标注和图像不在公开仓库；公开文档不能声称外部用户可以直接复现其数值。
2. `data/synthetic/*` 没有统一版本清单，无法仅凭一个缓存路径判断数据集合内容。
3. `data/pseudo_labels/*` 和 `data/teachers/*` 版本较多，未接入统一审核流。
4. `data/model_datasets/evidence_fusion_v*` 只有 `train_candidates.json`，没有完整 dataset report、特征版本和分组 manifest。
5. `data/datasets/` 中的 COD、QA 和 band-gap 数据没有统一的来源/许可 manifest；公开再分发前需要单独核对。
6. 当前没有公开 Mini-Holdout，也没有机器可读的“accepted / rejected / pending”数据状态接口。

## 9. 阶段 2 的数据建设前提

进入模型优化和训练前，至少先完成：

1. 为每个数据集生成统一的 `dataset_manifest.json`，记录版本、来源、文件哈希、切分、分组、许可和审核状态。
2. 把 `paper_id` 与 `base_id` 作为强制分组字段，任何增强图、裁剪图和派生图继承原始组。
3. 为合成数据和伪标签单独标记 `label_origin`，禁止与人工 GT 混合计数。
4. 将人工审核结果回流为 accepted/rejected/pending 状态，并保留审核人和原因。
5. 建立公开 Mini-Holdout，不能公开的分发数据只在内部私有评估中使用。
6. 所有训练/评估输出报告固定数据 manifest SHA256、模型 checkpoint SHA256、代码版本和缓存策略。
