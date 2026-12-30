# WP10.3 MatCurvs 实例分离受控实验

## 执行结论

- 验证集实验已执行：`true`。
- 训练已执行：`false`（本轮只评估实例分离后处理，不修改权重）。
- 历史 Stage 4 Holdout 是否复用：`false`。
- 是否允许模型晋级或发布：`false`。
- 结论：`masked_smooth_sigma3_0` 在验证集和独立合成基准中均保持指标方向，仅列为待人工复核的暂时候选，不允许自动晋级或发布。

## 基线与实验设置

- 基线检查点 SHA-256：`0bef8266b1f45b338915b298aa107b9b24b8e23e31b87e5dd9f4b760fe4a8dcd`。
- 数据：`matcurvs_l1 / stage4-v1`，只使用 `validation`。
- 验证集规模：22 个 panel、51 条曲线。
- 指标模式：Oracle-K、pixel 坐标、Hungarian 匹配、IoU@0.5。
- False merge/split 与 continuity 使用显式的阈值和定义，见实验配置与 JSON 契约。

## 验证集结果

| 候选 | Instance F1 | LR@0.5 | Matched IoU | False Merge | False Split | Continuity | 门禁 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline_kmeans | 0.3561 | 0.3561 | 0.3780 | 0.1735 | 0.0864 | 0.8022 | baseline |
| masked_smooth_sigma3_0 | 0.3879 | 0.3879 | 0.3836 | 0.1735 | 0.0864 | 0.8018 | PASS |
| graph_refine_color_025 | 0.3879 | 0.3879 | 0.3818 | 0.1735 | 0.0864 | 0.8022 | PASS |
| graph_refine_015 | 0.3879 | 0.3879 | 0.3817 | 0.1735 | 0.0864 | 0.8022 | PASS |
| masked_smooth_sigma1_5 | 0.3879 | 0.3879 | 0.3820 | 0.1735 | 0.1015 | 0.8024 | FAIL: false_split_rate_increased |
| color_spatial_kmeans | 0.3788 | 0.3788 | 0.3747 | 0.1977 | 0.2000 | 0.7922 | FAIL: false_merge_rate_increased, false_split_rate_increased, hard_subset_false_merge_increased:crossing, hard_subset_false_split_increased:crossing, hard_subset_false_merge_increased:crowded, hard_subset_false_merge_increased:long_curve, hard_subset_false_split_increased:long_curve |

## 独立合成基准复核

独立基准只用于确认验证集候选的指标方向；其结论仅适用于生成器定义的合成域，不能外推为真实论文全分布或 Human Gold 准确率。

- `baseline_kmeans`：Instance F1=0.8333，LR@0.5=0.8333，False Merge=0.1111，False Split=0.1111，Continuity=0.8747。
- `masked_smooth_sigma3_0`：Instance F1=0.8333，LR@0.5=0.8333，False Merge=0.1111，False Split=0.0000，Continuity=0.8829。

## 可靠性与边界

- 这是受控验证集和冻结合成域内的相对比较，不是 Human Gold 准确率。
- 历史曲线跟踪候选即使提高单项指标，只要 False Merge 恶化就不能晋级。
- 本轮不修改生产权重、不启动服务、不创建 Release Manifest。
- WP10.3 到此停止；在其独立证据和人工确认完成前不得自动进入 WP10.4。
