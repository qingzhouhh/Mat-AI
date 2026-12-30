# BandGap Candidate Acceptance Policy

本文档定义 WP10.12 / G9 的 BandGap 候选验收策略。策略采用 fail-closed：缺失、未执行、未授权或无法追溯的证据均不能计为通过，冻结 Random Forest 继续作为生产基线，直到出现完整验收证据并获得独立人工批准。

## 验收对象

WP10.11 登记的冻结 `existing_bandgap_random_forest` 是当前基线，不属于新的晋级候选。候选验收只评估其新增受控候选：

- `composition_random_forest_retrain`
- `composition_xgboost`
- `composition_lightgbm`
- `crystal_graph_cnn`
- `crystal_graph_megnet`

## 十项 G9 门禁

1. 科学指标达到预定义门槛。
2. 没有不可接受的性能或行为副作用。
3. 独立数据集验证通过。
4. 跨论文泛化通过。
5. 数据和模型许可明确。
6. 权重和配置可追溯。
7. 推理接口兼容。
8. 延迟、内存和显存满足资源预算。
9. 针对候选的回滚方案已经过验证。
10. G9 独立人工审核通过并具有可追溯批准记录。

十项均须为 `verified`，且同一候选不得同时存在阻断项。`blocked`、`not_executed`、`requires_authorization` 和缺失记录都不能推导为通过。

## 决策规则

- 没有完整候选证据时，`decision=retain_baseline`。
- 候选不能自动替换生产基线，不得自动进入 WP11。
- `wp10_12_audit_complete=true` 只表示验收审计完成，不表示 G9 通过。
- `candidate_promoted=false` 时必须保留冻结基线权重和当前服务语义。
- 历史测试集结果只属于诊断证据，不得改写为独立泛化结果。
- 未生成实际 Claim 或独立评测时，不补造候选指标、Trace 或人工结论。

## 当前结论

当前没有候选完成训练、消融、独立评测、跨论文验证、资源测量或回滚演练；数据许可仍为 `review_required`，当前数据没有受治理的 `paper_group_id`，verified structure pairing 为 0，且缺少人工 G9 批准。因此 WP10.12 强制输出 `retain_baseline`，不得创建正式 Release Manifest，也不得进入 WP11。

## 重新验收所需证据

重新执行候选验收前，至少需要：

1. 明确的数据和模型许可结论。
2. 标签、元素特征和结构配对阻断的关闭记录。
3. 经授权的隔离训练与有限消融记录。
4. 独立、合法、冻结且受访问控制的评测集。
5. 候选权重、配置、环境、依赖和接口的完整指纹。
6. 跨论文或经审查确认可替代的泛化证据。
7. 资源测量和可执行、已验证的回滚方案。
8. 人工 G9 批准记录，包含审批人、时间、范围和证据 ID。

在以上证据完整之前，任何报告都只能维持 `retain_baseline`，不能宣称模型性能提升、泛化通过或发布就绪。
