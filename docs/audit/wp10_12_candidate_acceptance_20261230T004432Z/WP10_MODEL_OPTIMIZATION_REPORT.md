# WP10 模型优化与候选验收报告

生成时间：`2026-12-30T00:44:32+00:00`

## 最终结论

- WP10.12 候选验收审计：**完成（fail-closed）**。
- G9 候选验收：**未通过**。
- 候选决策：`retain_baseline`，继续保留冻结 `existing_bandgap_random_forest`。
- `candidate_promoted=false`、`production_baseline_replaced=false`。
- `release_ready=false`、`wp11_release_candidate_allowed=false`。

本报告不会把历史测试结果、模型文件存在或接口可调用解释为独立科学验证通过。

## 基线历史证据

- 模型：`existing_bandgap_random_forest`
- 权重 SHA-256：`f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e`
- 历史测试 MAE：`0.730709` eV
- 历史测试 RMSE：`1.00804` eV
- 历史测试 R²：`0.61513`
- 指标用途：`non_independent_historical_diagnostic_only`。历史测试集中的 1,185 条样本位于训练集已出现的 1,025 个化学体系中，不能作为独立泛化证据。

## 候选登记摘要

- 已登记模型：`6` 条（含冻结基线）。
- 新增验收候选：`5` 个。
- 已完成训练候选实验：`0` 个。
- 可进入晋级的人工候选：`0` 个。
- 已接受候选：`0` 个。

所有新增候选的十项 G9 门禁均未通过；缺失证据保持 `blocked` 或 `requires_authorization`，没有被降级为 `not_applicable` 后计作通过。

## 上游阻断状态

- 历史 WP10.9–WP10.11 证据校验：`True`。
- 训练授权：`False`。
- 训练状态：`training_blocked`。
- 结构模型状态：`structure_model_blocked`。
- 独立评测状态：`blocked`。
- 活跃阻断项：`13`。

## 决策边界

- 未训练、未调参、未执行候选推理或资源压测。
- 未安装依赖、下载数据、修改权重、启动服务、修改生产配置或触碰 Holdout。
- 未执行 Git 写操作，也未创建正式 Release Manifest。
- 当前不具备进入 WP11 Release Candidate 的条件。
