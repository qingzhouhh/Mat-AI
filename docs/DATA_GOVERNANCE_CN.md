# 数据治理与数据集规范

数据治理层负责把不同来源的图片和曲线标注转成可追溯、可切分、可校验的数据集。它不修改原始图片或标注，也不自动删除重复样本。

## 1. 输入目录

当前内置 `matcurvs_l1` 和 `matcurvs_l2` 目录契约：

```text
matcurvs_l1/
├── images/
│   ├── <paper_id>_<panel_id>.png
│   └── ...
├── annotations/
│   ├── <paper_id>_<panel_id>.json
│   └── ...
└── leakage_clean_hold.txt
```

图片与标注按文件名 stem 配对。`<paper_id>_<panel_id>` 是数据源契约：`paper_id` 用于默认分组，完整 stem 作为 `base_id` 和 `source_id`。其他数据源把 `source_id` 作为不透明标识，除非接入新的适配器。

标注支持以下输入：

- MatCurvs L1 的 `lines -> points -> pixel/real`；
- 通用 `curves` 列表；
- `pixel_points`、`real_points` 和 `x_real_y_pixel_points`；
- 项目合成图表 Schema。

缺少图片、缺少标注、重复文件名、损坏图片或无法解析的标注会进入 `dataset_report.json` 的 `rejects`，不会静默丢弃。

## 2. 构建 Manifest

```bash
"$MATERIAL_AGENT_PYTHON" scripts/build_data_governance_dataset.py \
  --data-root /path/to/matcurvs_l1 \
  --hold-file /path/to/matcurvs_l1/leakage_clean_hold.txt \
  --output data/governance/matcurvs_l1_v1 \
  --source matcurvs_l1 \
  --dataset-version v1 \
  --group-key paper_id \
  --seed 42 \
  --val-fraction 0.2 \
  --json
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--group-key` | 使用 `paper_id`、`base_id`、`group_id` 或 `source_id` 分组；同一组不会跨 split |
| `--hold-file` | 每行一个需要锁定的面板 `source_id` 或 `sample_id` |
| `--val-fraction` | 从非 Holdout 样本中划给 Validation 的比例 |
| `--label-origin` | 标签来源说明，例如 `upstream_annotation`、`human`、`pseudo` |
| `--review-status` | `approved`、`pending`、`rejected` 或 `not_required` |
| `--created-at` | 可选；固定时间可用于重复构建并比较摘要 |

如果 Holdout 文件只列出某一论文组中的部分面板，默认会把同一组的其余面板一并锁入 Holdout，避免同组泄漏。这个扩展会记录在 `split_manifest.json` 的 `holdout_group_expansion` 中。使用 `--no-expand-holdout-groups` 时，遇到这种输入会直接报错。

## 3. 输出文件

```text
output/
├── manifest.jsonl
├── label_manifest.jsonl
├── split_manifest.json
├── holdout_lock.json
├── dataset_manifest.json
├── duplicate_report.json
├── dataset_report.json
└── processed/annotations/
    └── <sample_id>.json
```

| 文件 | 内容 |
| --- | --- |
| `manifest.jsonl` | 每个样本的来源、论文/底图 ID、图片与标注路径和 SHA256、规范化标注版本、图像质量、任务标签、许可状态、split 与工具版本 |
| `label_manifest.jsonl` | 标注原件和规范化文件的哈希、曲线数、标签来源、审核状态与问题 |
| `processed/annotations/*.json` | 统一为 `mat-ai/normalized-annotation/v1` 的标注；保留像素坐标、真实坐标、坐标轴、图例和可用的 Mask/中心线路径 |
| `split_manifest.json` | 分组键、随机种子、各 split 的样本与组列表、样本数和曲线数 |
| `holdout_lock.json` | 已锁定的 Holdout 样本、分组、Manifest 哈希和锁摘要 |
| `dataset_manifest.json` | 所有核心文件的哈希汇总和 `dataset_digest` |
| `duplicate_report.json` | SHA256 精确重复与 64-bit dHash 近似重复候选，不自动删除 |
| `dataset_report.json` | 切分、质量、任务标签、困难标签、重复、拒绝记录和可公开性状态 |

样本行至少包含：

```text
sample_id, source, source_version, source_id, paper_id, base_id, group_id,
image_path, image_relpath, image_sha256, annotation_path, annotation_sha256,
annotation_version, label_origin, quality_level, review_status,
license_status, split, task_labels, tool_versions, created_at
```

`annotation_sha256` 对应原始标注；`normalized_annotation_sha256` 对应统一格式后的文件。两者分别保留，便于判断问题发生在原始标注还是转换阶段。

## 4. 图像质量与去重

图像检查包括：

- 文件能否解码；
- 宽高是否低于硬阈值或复核阈值；
- 图像是否空白或信息量过低；
- Laplacian 方差是否提示模糊；
- 压缩后每像素字节数是否异常。

质量级别：

- `A`：没有触发检查项；
- `B`：可读，但存在低分辨率、模糊或压缩等复核项；
- `C`：损坏、空白或严重低分辨率。

去重分两层：

1. SHA256 识别字节完全相同的图片；
2. 64-bit dHash 识别近似重复，并使用 8 段分桶生成候选，再按汉明距离确认。

重复只写入报告。同一论文的不同子图可能视觉相似，因此不能仅凭近似重复自动删除。

## 5. 分组切分与 Holdout 锁定

切分按 `paper_id`、`base_id` 或其他显式分组键进行。同一分组只能出现在一个 split。Holdout 优先于随机切分，并生成独立的锁文件。

`holdout_lock.json` 绑定：

- 锁定的样本 ID 和分组 ID；
- 样本 Manifest 的 SHA256；
- 切分 Manifest 的 SHA256；
- 锁内容自身的 `lock_digest`。

只修改 split 字段、替换 Manifest、替换分组列表或移除锁文件，都会使校验失败。

## 6. 校验

```bash
"$MATERIAL_AGENT_PYTHON" scripts/validate_data_governance_manifest.py \
  --output-dir data/governance/matcurvs_l1_v1 \
  --data-root /path/to/matcurvs_l1 \
  --json
```

校验器检查：

- 所有 Manifest 存在，且文件哈希与 `dataset_manifest.json` 一致；
- 必需字段、Schema、唯一 `sample_id` 和 `source_id`；
- 规范化标注的 Schema、版本、曲线数和 SHA256；
- 原始图片与标注的存在性、SHA256、尺寸和图像质量；
- 分组是否跨 split、Holdout 样本或分组是否泄漏到 Train/Validation；
- Holdout 锁、分组列表、样本列表和计数是否一致；
- 许可证状态是否符合本地注册表；
- 重复报告与当前清单的确定性重算结果是否一致。

退出码为 `0` 表示没有错误；存在错误时返回非零，并在 `errors` 中给出 `code`、`sample_id` 或文件位置。

## 7. 模型评估数据门禁

模型评估不能只引用一个报告文件。阶段四使用以下可追溯链路：

```text
治理数据集
  -> 候选面板或显式 omission
  -> 模型配置与 checkpoint
  -> Validation 选择
  -> 锁定 Holdout 报告
  -> 晋级结论与生产回退
```

### 7.1 Evidence Fusion 候选数据

受治理候选文件必须绑定：

- `dataset_id`、`dataset_version`、`dataset_digest`；
- `sample_manifest_sha256`、`holdout_lock_digest`；
- 固定生成器版本 `evidence-candidate-collector-v2`。

每个候选面板还必须绑定治理 `sample_id`、split、图片 SHA256 和规范化标注 SHA256。审计器会检查重复面板、未匹配面板、跨 split 论文泄漏、特征版本、35 维数值特征和覆盖率。显式 omission 只能填写当前 split 中真实存在的治理样本。

旧版 `data/model_datasets/evidence_fusion_v3/train_candidates.json` 只有旧 `image_id`，没有治理哈希绑定，Validation 和 Holdout 覆盖也不完整，因此只能作迁移分析，不能用于训练或 Holdout 晋级。

审计命令：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/evaluate_evidence_fusion.py \
  --dataset-dir data/governance/matcurvs_l1_stage4_v1 \
  --candidates data/model_datasets/evidence_fusion_v3/train_candidates.json \
  --output data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json --json
```

### 7.2 Axis 刻度标注

刻度标注先做来源审计，再计算误差：

- 数值与像素坐标或轴线端点相同的刻度视为上游占位值，不作为物理真值；
- 非单调或明显越界的数值从评分视图排除，不修改原始数据文件；
- 轴几何、有效数值刻度轴、坐标映射样本分别计数；
- 源映射为 `unavailable` 时禁止重拟合占位刻度；
- 只有两个刻度且跨度过小、跨零或量级差异过大时，映射保持 `unavailable`。

因此，`calibrated_rate` 必须在明确的轴分母上计算。拒绝不可靠映射会造成标定率下降，但保留样本的坐标误差应更稳定；两者必须同时报告。

## 8. 许可状态查询

```bash
"$MATERIAL_AGENT_PYTHON" scripts/query_data_license.py --source matcurvs_l1 --json
"$MATERIAL_AGENT_PYTHON" scripts/query_data_license.py --json
```

代码许可证、图片版权、标注许可证和上游数据服务条款分别处理。未登记或无法确认的来源标记为 `unknown` 或 `review_required`，`dataset_manifest.json` 的 `publication_eligible` 为 `false`。

## 9. 可复现合成图表

快速生成 12 个场景：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/data_generation/generate_charts.py \
  --output data/synthetic/charts_v1 \
  --count 12 \
  --seed 42 \
  --json
```

生成较大数据集前先估算文件数和磁盘占用：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/data_generation/generate_charts.py \
  --output data/synthetic/charts_12k \
  --count 12000 \
  --seed 42 \
  --shard-size 1000 \
  --workers 0 \
  --dry-run
```

确认磁盘检查通过后再正式生成：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/data_generation/generate_charts.py \
  --output data/synthetic/charts_12k \
  --count 12000 \
  --seed 42 \
  --shard-size 1000 \
  --workers 0
```

`--workers 0` 会根据样本数选择并行度；也可以显式指定 `--workers 8`。生成器按分片顺序写 Manifest，数据文件按每 1000 个样本分目录，避免单目录堆积十万级文件。实测中，压缩后的单样本数据约在数十 KB 量级；1,200、12,000 和 120,000 个样本通常分别对应数十 MB、约 1 GB 和数 GB。最终空间以 `--dry-run` 的本机结果为准，生成过程默认最多使用可用磁盘的 85%。

本机实际生成 12,000 个样本的结果为 44,723 条曲线、12 个分片、125,446 个数据文件，payload 共 707,593,789 字节（约 675 MiB）；考虑小文件块开销后，目录 `du` 约 959 MiB，8 进程生成约 31 秒。相同参数下 `--resume` 会校验 12 个分片并全部复用。120,000 个样本的预检结果为 445,641 条曲线、1,251,282 个数据文件、预计 15,014,900,793 字节（约 13.98 GiB）；为避免根盘使用率继续升高，本次未落盘，后续可在确认磁盘、inode 与训练需求后生成。

输出目录结构：

```text
output/
├── images/shard_00000/...
├── annotations/shard_00000/...
├── masks/shard_00000/<sample_id>/
├── centerlines/shard_00000/<sample_id>/
├── manifest_shards/shard_00000.jsonl
├── manifest.jsonl
├── dataset_manifest.json
└── dataset_report.json
```

相同 `seed`、样本数、尺寸参数和 `shard_size` 会得到相同的图片、Mask、中心线、标注与 `dataset_digest`；`--workers` 只影响并行度和耗时，不改变数据集内容。中断后使用 `--resume` 复用配置一致、文件仍完整的分片；seed、尺寸或分片大小变化时不会误复用旧分片。

默认 12 个场景覆盖：

- 单曲线、多曲线；
- 同色曲线和交叉曲线；
- 长遮挡和短断裂；
- 实线、虚线和点线；
- 不同线宽、背景和噪声；
- 线性坐标与对数坐标；
- 密集图例与多子图。

每个样本同步输出：

- 原始 PNG 图片；
- 前景 Mask；
- 每条曲线的实例 Mask；
- 每条曲线的中心线；
- 像素轨迹、真实坐标和 `x_real_y_pixel` 坐标；
- 图例与曲线 ID 关联；
- 坐标轴、刻度、绘图区和比例；
- 生成参数、生成器版本和文件哈希。

合成数据用于补充少见场景，不替代真实图片，也不能替代独立真实 Holdout。

## 10. 已知边界

- 图像判断和近似去重是规则检查，用于筛选复核对象，不是准确率评估。
- 合成图的坐标、遮挡和 Mask 由生成器定义，不能证明模型在真实论文图表中的精度。
- 标注质量检查目前覆盖坐标越界、占位刻度、明显跳跃和候选数据覆盖；Mask、OCR 字符、图例绑定、显式遮挡和遮挡端点仍需要来源专用人工真值。
- 许可证注册表只记录当前核验状态，不代替对具体数据文件和服务条款的正式确认。
- 原始数据、规范化标注和报告均是本地产物；是否进入 Git 或发布包必须由 `.gitignore` 和许可状态共同决定。
