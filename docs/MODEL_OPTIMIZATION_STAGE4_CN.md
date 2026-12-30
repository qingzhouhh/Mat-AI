# 阶段四：MatCurvs 模型优化结果

完成日期：2026-12-25

本阶段按任务拆分 MatCurvs 的训练和评估，不把不同任务的指标合成一个“总准确率”。所有候选模型先冻结数据和基线，再分别报告 Validation、Holdout、困难子集、缓存条件和晋级结论。未通过门禁的模型保留实验记录，不进入生产默认路径。

## 1. 数据与隔离边界

本阶段评估使用统一治理数据集：

| 字段 | 值 |
| --- | --- |
| Dataset ID / Version | `matcurvs_l1` / `stage4-v1` |
| 本地目录 | `data/governance/matcurvs_l1_stage4_v1` |
| Dataset digest | `af1ac893595fbf99121da1281584bcb84911cf8a56d88bec3f70826294a9eeb5` |
| Sample manifest SHA256 | `e89740941413dda7d3be3efe6dba1cfaead5a8d8097119f8308ba63c01ce6bb9` |
| Holdout lock digest | `6504856a026e8480b84f816ec4562c404f3f961f9c22f71505ad0d9e43f11190` |

训练与诊断只读取治理 Manifest 和规范化标注，不修改原始图片、原始标注或 Holdout 清单。同论文和同底图不跨 split；Oracle-K 与 Auto-K、Native 与 Range-aligned、冷缓存与热缓存分别报告。

阶段四执行过程中发现坐标刻度标注存在上游占位值和两刻度歧义，因此修复了通用标定规则。修复后重跑的 Axis Holdout 属于**诊断结果**：它证明了尾部误差和状态治理有效，但当前 Holdout 已参与问题定位，不能作为正式晋级依据。正式晋级需要新的独立锁定 Holdout。

## 2. 任务结果与生产结论

### 2.1 Foreground

| 项目 | IoU | Precision | Recall | F1 | Thin-line Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前基线 | 0.44074 | 0.52739 | 0.72846 | 0.61183 | 0.77635 |
| 候选 v2（official IoU） | 0.45349 | 0.56177 | 0.70175 | 0.62400 | 0.76230 |
| 候选 v3（synth 2000） | 0.45285 | 0.51454 | 0.79067 | 0.62340 | 0.81767 |

两个候选的 Holdout IoU 分别提升约 1.27 和 1.21 个百分点，均未达到 2 个百分点晋级门槛。结论：保留生产基线，候选保留为实验版本。

### 2.2 Embedding / Centerline

| 项目 | `embedding_lr05` | `embedding_lr06` | `embedding_lr07` | Mean matched IoU |
| --- | ---: | ---: | ---: | ---: |
| 当前基线 | 33.54% | 18.56% | 5.28% | 0.35725 |
| 候选 v2 | 31.00% | 18.09% | 5.00% | 0.35133 |

候选的 `embedding_lr05` 下降 2.54 个百分点，交叉、密集和长曲线子集也未通过门禁。结论：保留生产基线。

### 2.3 Curve Tracking

| 项目 | LR@0.5 | LR@0.6 | LR@0.7 | False Merge | False Split | Matched IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 生产基线 | 64.11% | 48.94% | 31.96% | 1.90% | 83.20% | 0.62476 |
| 候选 v1 | 94.35% | 89.87% | 88.20% | 7.19% | 12.39% | 0.94145 |

候选明显改善了曲线召回和连续性，但 False Merge Rate 从 1.90% 升到 7.19%，会把不同曲线错误合并。结论：按门禁保留生产基线，候选用于下一轮降低误合并后重新锁定评估。

### 2.4 Curve Count

| 项目 | Exact K | MAE | Within-1 | ECE |
| --- | ---: | ---: | ---: | ---: |
| 确定性基线 | 50.00% | 0.76667 | 77.78% | 0.22293 |
| Ridge 候选 | 36.67% | 0.82222 | 86.67% | 0.30407 |

Ridge 候选的 Within-1 较高，但 Exact K 下降 13.33 个百分点，MAE 和 ECE 也更差。结论：保留确定性基线。

### 2.5 Axis / Coordinate Calibration

坐标评估把轴几何、有效数值刻度轴和坐标映射分开统计。占位刻度（数值与像素坐标或轴线端点相同）和非单调异常刻度不从数据集中删除，只在评分视图中排除。

最终诊断性 Holdout 结果：

| 指标 | 结果 |
| --- | ---: |
| Axis Detection F1 | 1.00000 |
| Plot Box IoU | 0.99650 |
| Tick Detection F1 | 0.87318 |
| Tick Detection Strict F1 | 0.62687 |
| Tick truth coverage | 0.60656 |
| x 轴标定率 | 98.36%（60 / 61） |
| x 刻度归一化误差均值 / 中位数 | 0.01181 / 0.00209 |
| y 轴标定率 | 100.00%（13 / 13） |
| y 刻度归一化误差均值 / 中位数 | 0.08549 / 0.00402 |

`Tick truth coverage = 0.60656` 表示标注中仍有一部分轴没有刻度真值，不代表预测准确率。y 轴均值受少量大误差尾部影响，中位数为 0.00402；训练集和验证集分别只有一个有效 y 刻度轴，因此不能据此宣称 y 轴已获得普遍可靠精度。

修复后的关键变化是拒绝不可信映射，而不是继续宣称坐标全部可标定。x 轴标定率从之前虚高的 100% 调整为 98.36%，同时均值误差从 0.12008 降到 0.01181。该变化缩小了保留结果上的误差，但也明确暴露了无法标定的样本。

### 2.6 Evidence Fusion Ranker

现有候选文件 `data/model_datasets/evidence_fusion_v3/train_candidates.json` 不能用于阶段四 Holdout 训练或评估：

- 94 个源面板中 93 个能匹配到治理样本，1 个属于显式使用排除；
- 93 个匹配面板缺少受治理的 `sample_id`、图片哈希和规范化标注哈希绑定；
- Validation 仅覆盖 3 / 22 个面板，Holdout 覆盖 0 / 90 个面板；
- 文件没有绑定 dataset digest、sample manifest、Holdout 锁和固定生成器版本。

治理审计因此返回：

```text
eligible_for_training = false
eligible_for_holdout_evaluation = false
decision = retain_baseline
```

生产继续使用确定性证据规则，不从未覆盖 Holdout 的旧候选数据生成模型指标。

## 3. 阶段四数据治理修复

1. 坐标映射只有在源映射可用且刻度支持稳定拟合时才输出 `calibrated=true`。上游占位刻度不会重新拟合为有效映射。
2. 两个刻度覆盖不足、跨零或量级差异过大时，映射进入 `unavailable`，不输出看似精确的物理坐标。
3. 单轴标定状态分别保存和恢复，避免 y 轴未标定时覆盖 x 轴的有效结果。
4. Evidence Fusion 候选数据必须绑定 dataset ID、版本、摘要、样本 Manifest、Holdout 锁和固定生成器版本 `evidence-candidate-collector-v2`。
5. 每个候选面板必须绑定治理 `sample_id`、split、图片 SHA256 和规范化标注 SHA256。重复、未匹配、跨 split 论文泄漏和非法 omission 都会阻断训练与评估。
6. 显式 omission 必须指向当前 split 中真实存在的治理样本，不能通过填写任意 sample ID 抵消覆盖率缺口。

## 4. 尚未具备真值的能力

以下能力当前不能报告正式准确率：

| 能力 | 缺口 |
| --- | --- |
| OCR CER / WER | 缺少轴标题、刻度、单位和图例文字的字符级真值 |
| Legend Binding | 缺少图例文本、颜色、样式与曲线 ID 的完整人工绑定真值 |
| 显式遮挡与遮挡端点 | 缺少遮挡区间和遮挡前后端点真值 |
| y 轴校准泛化 | 有效 y 刻度轴过少，当前结果不能代表一般图表 |
| Evidence Fusion 模型 | 需要重新生成覆盖 Train / Validation / Holdout 并绑定治理哈希的候选数据 |
| Axis 正式晋级 | 需要修复规则后新建立的独立锁定 Holdout |

## 5. 复现入口

先设置项目解释器：

```bash
PY=/path/to/project/.venv/bin/python
DATASET=data/governance/matcurvs_l1_stage4_v1
```

检查数据治理完整性：

```bash
"$PY" scripts/validate_data_governance_manifest.py \
  --output-dir "$DATASET" --json
```

审计 Evidence Fusion 候选数据并校验报告：

```bash
"$PY" scripts/evaluate_evidence_fusion.py \
  --dataset-dir "$DATASET" \
  --candidates data/model_datasets/evidence_fusion_v3/train_candidates.json \
  --output data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json --json

"$PY" scripts/validate_evaluation_report.py \
  --input data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json --json
```

运行 Axis Holdout 与纯几何基线：

```bash
"$PY" scripts/evaluate_axis_calibration.py \
  --dataset-dir "$DATASET" --split holdout --warm-repeat \
  --output data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json \
  --samples-output data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.samples.jsonl --json

"$PY" scripts/evaluate_axis_calibration.py \
  --dataset-dir "$DATASET" --split holdout --no-calibration \
  --output data/model_optimization_pilot/axis_geometry_holdout_v1.json \
  --samples-output data/model_optimization_pilot/axis_geometry_holdout_v1.samples.jsonl --json
```

其他任务的评估入口为：

```text
scripts/evaluate_foreground.py
scripts/evaluate_embedding_centerline.py
scripts/evaluate_curve_tracking.py
scripts/evaluate_curve_count.py
scripts/assess_model_promotion.py
scripts/register_model_experiment.py
```

评估脚本的参数和报告路径见 [脚本说明](../scripts/README.md) 与 [MatCurvs 模块说明](../matcurvs_patch/README.md)。
