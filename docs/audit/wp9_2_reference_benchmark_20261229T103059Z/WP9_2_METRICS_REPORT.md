# WP9.2 指标与评估脚本自检

本次没有输入模型预测，因此曲线计数、掩码 IoU、数值恢复和外部 Agreement 的指标值均按契约返回 `null`，而不是 0。缺失预测、显式 `abstain` 与 `error` 分开计数，三者都不算正确。

- Synthetic 样本数：45
- External 参考记录数：48
- Real-world 样本数：0（未物化）
- 评估入口：`scripts/evaluate_reference_benchmark.py`

## 允许的指标表达

- Synthetic：生成器域内 accuracy、回归对比和故障分类覆盖。
- External：仅 Agreement、MAE、RMSE、覆盖率、缺失率和 out-of-domain 比例。
- Real-world：仅 Consistency、Heuristic 和人工复核相关失败率。

报告中没有为 Synthetic 或 External 结果生成 `human_gold_accuracy` 字段。
