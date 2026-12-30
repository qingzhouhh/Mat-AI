# WP10.4 MatCurvs Curve Count 与 Tracking 受控实验

## 执行结论

- 曲线计数候选：`bounded_color_rescue`。
- 曲线追踪候选：`guarded_threshold_040`。
- 冻结合成 Test 方向复核：计数 `True`，追踪 `True`。
- 两个候选均只标记为待人工复核暂时候选，不自动晋级或发布。
- 历史 Stage 4 Holdout 复用：`false`。
- 训练或改权重：`false`；模型晋级：`false`；正式发布：`false`。

## 类型保护

- 只有显式标记为 `functional_line_chart` 的数据启用几何恢复和颜色簇救援。
- `eis_nyquist`、`galvanostatic_curve`、XPS、XRD、Raman、异常图型及未知图型统一回退冻结基线。
- 治理 Validation 没有逐样本 chart_type 字段，因此按 MatCurvs L1 的线图基准范围声明；该来源在 JSON 中明确记录。

## 曲线计数 Validation

数据集：22 个样本、51 条曲线。

| 候选 | Exact-K | MAE | ECE | Within-1 | Coverage | 门禁 |
|---|---:|---:|---:|---:|---:|---|
| baseline_auto_k | 0.5000 | 0.7273 | 0.3613 | 0.8182 | 1.0000 | baseline |
| bounded_color_rescue | 0.5455 | 0.5909 | 0.3158 | 0.8636 | 1.0000 | PASS |
| median_signal_calibration | 0.5000 | 0.6818 | 0.3613 | 0.8182 | 1.0000 | FAIL: exact_k_gain_below_minimum |
| min_signal_consensus | 0.5455 | 0.7727 | 0.3158 | 0.8182 | 1.0000 | FAIL: mean_abs_error_increased |
| low_confidence_shrink | 0.5455 | 0.6364 | 0.4067 | 0.8636 | 1.0000 | FAIL: ece_increased, under_prediction_rate_increased |
| combined_rescue_and_shrink | 0.5909 | 0.5000 | 0.3613 | 0.9091 | 1.0000 | FAIL: under_prediction_rate_increased |

选区规则要求 Exact-K 提升，同时 MAE、ECE、覆盖率和错误方向不能越过门限。中间信号、最低信号与低置信度收缩候选未同时满足这些条件。

## 曲线追踪 Validation

数据集：22 个 panel、51 条曲线、422 个候选 pair。

| 候选 | LR@0.5 | LR@0.6 | LR@0.7 | Matched IoU | False Merge | False Split | Continuity | 门禁 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline_threshold_050 | 0.4258 | 0.3371 | 0.1856 | 0.5345 | 0.0123 | 0.9167 | 0.4955 | baseline |
| guarded_threshold_045 | 0.4939 | 0.4053 | 0.2235 | 0.5605 | 0.0123 | 0.9015 | 0.5232 | PASS |
| guarded_threshold_040 | 0.5545 | 0.4659 | 0.2841 | 0.5887 | 0.0123 | 0.8561 | 0.5586 | PASS |
| guarded_threshold_025 | 0.6015 | 0.5129 | 0.3311 | 0.6083 | 0.0126 | 0.8409 | 0.5793 | FAIL: false_merge_rate_increased, hard_subset_false_merge_increased:crossing, hard_subset_false_merge_increased:crowded, hard_subset_false_merge_increased:long_curve, hard_subset_false_merge_increased:multi_curve |
| guarded_threshold_020 | 0.6318 | 0.5432 | 0.3311 | 0.6165 | 0.0126 | 0.8409 | 0.5894 | FAIL: false_merge_rate_increased, hard_subset_false_merge_increased:crossing, hard_subset_false_merge_increased:crowded, hard_subset_false_merge_increased:long_curve, hard_subset_false_merge_increased:multi_curve |

追踪候选只对达到正常阈值的边直接接受；低于正常阈值的边还必须通过 gap、纵向偏差、方向不一致、重叠比例和短碎片跨度保护。False Merge 允许的最大增量为 0。

## 冻结合成 Test 方向复核

该层只用于确认所选候选没有方向回退，不参与候选选择，也不能当作 Human Gold 准确率。

- 曲线计数：{"coverage_not_reduced": true, "ece_not_increased": true, "exact_k_not_reduced": true, "mean_abs_error_not_increased": true}
- 曲线追踪：{"continuity_not_reduced": true, "curve_lr05_not_reduced": true, "curve_lr06_not_reduced": true, "curve_lr07_not_reduced": true, "false_merge_not_increased": true, "false_split_not_increased": true, "matched_iou_not_reduced": true}

## 边界

- 不训练模型、不修改权重、不下载数据、不启动服务、不执行 Git 写操作。
- 结果只适用于治理 Validation 与 WP9 生成器定义域，不代表真实论文全分布。
- 两处候选均保持 `model_promotion_allowed=false`、`release_ready=false`、`wp10_5_started=false`。
