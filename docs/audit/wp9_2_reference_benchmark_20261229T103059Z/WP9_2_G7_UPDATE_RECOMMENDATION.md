# WP9.2 G7 更新建议

## 结论

G7 改为**分层准入评估机制已经建立，但 G7 本身仍未通过**。

- `g7_ready = false`
- `automatic_g7_pass = false`
- `requires_human_approval = true`
- `scientifically_verified = false`
- `release_ready = false`

## 分层适用边界

| 层 | 当前状态 | 允许主张 | 不能推导的结论 |
| --- | --- | --- | --- |
| Synthetic Ground Truth | 可用于生成器域内评估 | 生成器域内 accuracy、相对回归 | 真实论文泛化、人工 Gold accuracy |
| External Reference | 可用于许可范围内的数值 Agreement | Agreement、MAE/RMSE | 图像掩码精度、像素真值、人工 Gold accuracy |
| Real-world Consistency | `blocked_not_materialized` | 授权后仅 Consistency / Heuristic | 无独立参考时的 Accuracy |
| Human Gold | 仍未物化 | 完成双人独立标注与仲裁后另行审查 | 当前不能报告 |

## 建议

1. 允许人工审核后，用冻结 Benchmark 做分层、限定范围的重评。
2. 继续保持 `g7_ready=false`，直到真实论文图像权利、独立 Human Gold 和批准流程补齐。
3. 不自动进入 WP10 正式模型晋级，不创建正式 Release Manifest。

完整机器可读判断见 `WP9_2_G7_UPDATE_RECOMMENDATION.json`。
