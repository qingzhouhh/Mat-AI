# WP3 · evidence_fusion_live_holdout

- 结论：`requires_live_dataset`，可关闭：`false`。
- 审计时间：`2026-12-28T08:59:37+00:00`。
- 验证时间：未提供。
- MatCurvs 数据集：`matcurvs_l1` / `stage4-v1`，Holdout 面板 `90` 个。
- 独立 Holdout Manifest：未提供。
- 独立 Holdout 评测报告：未提供。

## 现有证据

- Stage 8 门禁状态：`requires_live_dataset`，决策：`retain_baseline`。
- MatCurvs L1 候选准入：训练 否，Holdout 否。
- MatCurvs Holdout 候选覆盖：0/90。
- Starrydata2 候选集：角色 `numeric_consistency_candidate`，图像级评测就绪 否，标签状态 `pending`。

## 判定

- 当前不存在满足 Stage 8 定义的独立 Evidence Fusion 人工真值 Holdout。
- MatCurvs L1 的锁定 Holdout 继续保持锁定，不用于关闭本门禁。
- Starrydata2 当前只提供数值曲线候选，不提供图像级 Ground Truth。
- 生产链路继续使用确定性证据规则，不启用未获准的 Evidence Fusion 排序器。

## 阻断项

- 缺少独立 Evidence Fusion Holdout 的治理 Manifest。
- 缺少独立 Holdout 的评测报告。
- 现有 Stage 8 Evidence Fusion 报告未通过。
- 现有 MatCurvs L1 候选审计不满足 Holdout 评测准入条件。
- 独立 Holdout 候选覆盖不足，当前 MatCurvs L1 覆盖为 0/90。
- Starrydata2 当前候选集是数值曲线，缺少图像级人工真值，不能替代图像级 Ground Truth。
- 独立 Holdout 尚未绑定可追溯人工真值。
- MatCurvs 锁定 Holdout 不得作为 Evidence Fusion 的独立 Holdout。

## 下一步

- 建立与 MatCurvs Train、Validation 和锁定 Holdout 按论文组隔离的独立 Evidence Fusion 数据集。
- 为独立数据集绑定人工真值、样本来源、数据授权和不可变 Manifest SHA-256。
- 补齐 Train、Validation 和 Holdout 的候选覆盖，并将候选集绑定到治理摘要。
- 在独立环境执行 Evidence Fusion 评测，保存逐样本预测、指标和评测命令。
- 门禁关闭前继续保持生产链路使用确定性基线规则，不使用 MatCurvs 锁定 Holdout 或 Starrydata2 数值曲线替代图像级真值。
