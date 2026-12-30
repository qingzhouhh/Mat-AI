# Axis Calibration 数据缺口与接入前置

本文件只记录缺口和建议，不修改现有数据、基准或 Holdout。

## 1. 真实论文 Y 轴数值真值不足

- 治理 Validation：X 轴可信数值刻度轴 21/22；Y 轴仅 1/22，且“已校准且有真值”为 0。
- 现有 Y 轴标注大量是被排除的像素坐标或轴端点占位值。下一步需要许可清晰的真实论文 Y 轴数值刻度标注，且必须保留原始像素位置。

## 2. 冻结 WP9 Validation/Test 未覆盖 log 与非均匀刻度

- Validation Truth scale：`{"linear": 24}`；非均匀刻度轴 0。
- Test Truth scale：`{"linear": 18}`；非均匀刻度轴 0。
- 虽然生成器的 train 包含 `dotted_log_axis`，本轮没有把它当作 Validation/Test 证据。后续应新建独立版本基准，而不是静默修改当前冻结版本。

## 3. 归档 OCR 证据不可重放

- 现有 baseline rows 没有保存每个轴的原始 OCR tick、删除项和拟合系数，因此无法在同样输入上重新执行更严格的 mapping gate。
- 后续评估应保留 raw ticks、outlier reasons、scale 候选残差和最终决策，同时继续避免把真值写回生产输入。

## 4. 科学准入边界

- 受控数学验证不能替代真实图表端到端验证，也不能替代独立人工真值。
- log 轴、非均匀刻度和 Y 轴在补足证据前继续保持未验证状态。
- 不修改 MatCurvs 锁定 Holdout；任何新增评估集都应按 Paper-group 隔离、记录许可并独立冻结。
