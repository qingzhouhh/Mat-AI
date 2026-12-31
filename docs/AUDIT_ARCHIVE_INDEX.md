# 审计归档索引

本页是 `docs/audit`、`docs/release` 和 `docs/roadmap` 的导航，不替代原始报告、Manifest 或 SHA-256 校验。冻结目录按生成时间只读保留；若某项结论已由新版本替代，应同时说明原版本和替代关系。

## 平台与发布

| 阶段 | 关键入口 |
| --- | --- |
| ROADMAP Phase 0–5 | [基线](roadmap/phase0/MAT_AI_BASELINE_REPORT.md)、[治理基础](roadmap/phase1/MAT_AI_PHASE1_REPORT.md)、[工作流](roadmap/phase2/MAT_AI_PHASE2_REPORT.md)、[数据治理](roadmap/phase3/MAT_AI_PHASE3_REPORT.md)、[模型准入](roadmap/phase4/MAT_AI_PHASE4_REPORT.md)、[发布预检](roadmap/phase5/MAT_AI_PHASE5_REPORT.md) |
| Live 服务复验 | [12 域本地实测](audit/wp_live_service_12_domains_20261230T035658Z/WP_LIVE_SERVICE_12_DOMAINS_REPORT.md) |
| Studio 改动与样例 | [UI 调整](audit/studio_ui_and_feature_samples_20261230/UI_ADJUSTMENT_REPORT.md)、[功能样例](audit/studio_ui_and_feature_samples_20261230/FEATURE_SAMPLE_REPORT.md) |
| 治理整改 | [整改验收](audit/governance_remediation_20261230/WP_GOVERNANCE_REMEDIATION_ACCEPTANCE.md) |
| 发布候选与门禁 | [WP6 最终关闭](release/stage20/WP6_6_FINAL_CLOSEOUT.md)、[WP7.2 门禁复验](release/stage20/wp7/WP7.2_STAGE8_GATE_REACCEPTANCE.md)、[WP7 最终报告](release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md) |

## MatCurvs 与科学验证

| 工作包 | 关键报告 |
| --- | --- |
| WP9 基准与错误传播 | [基准](audit/wp9_pre_g7_20261229T095922Z/WP9_BENCHMARK_REPORT.md)、[错误传播](audit/wp9_pre_g7_20261229T095922Z/WP9_ERROR_PROPAGATION_REPORT.md)、[科学验证](audit/wp9_pre_g7_20261229T095922Z/WP9_SCIENTIFIC_VALIDATION_REPORT.md) |
| WP10.3 实例分离 | [报告](audit/wp10_3_instance_separation_20261229T130045Z/WP10_3_INSTANCE_SEPARATION_REPORT.md) |
| WP10.4 曲线计数与追踪 | [报告](audit/wp10_4_curve_count_tracking_20261229T135846Z/WP10_4_CURVE_COUNT_TRACKING_REPORT.md) |
| WP10.5 图例绑定 | [报告](audit/wp10_5_legend_binding_20261229T141136Z/WP10_5_LEGEND_BINDING_REPORT.md) |
| WP10.6 轴校准 | [v1](audit/wp10_6_axis_calibration_20261229T143916Z/WP10_6_AXIS_CALIBRATION_REPORT.md)、[v2 重冻结](audit/wp10_6_axis_calibration_v2_20261230T080433Z/WP10_6_AXIS_CALIBRATION_REPORT.md) |

## RAG

- [WP10.7 检索基线](audit/wp10_7_rag_retrieval_20261229T151408Z/WP10_7_RAG_RETRIEVAL_REPORT.md)
- [WP10.7.1 索引修复验收](audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_1_INDEX_BUILD_ACCEPTANCE.md)
- [WP10.7.3 Reranker 报告](audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_3_RERANKER_REPORT.md)
- [WP10.7.4 拒答边界](audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_4_FALSE_ACCEPT_REPORT.md)
- [WP10.7.5 候选验收](audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.md)
- [Dense 索引恢复与切换](audit/wp10_7_dense_index_recovery_20261231T022410Z/DENSE_INDEX_RECOVERY.md)

## BandGap

- [WP10.8 优化审计](audit/wp10_8_bandgap_optimization_20261229T180701Z/WP10_8_BANDGAP_REPORT.md)
- [WP10.9 训练就绪审计](audit/wp10_9_bandgap_data_governance_20261229T192324Z/WP10_9_5_TRAINING_READINESS_REPORT.md)
- [WP10.10 双路线准备](audit/wp10_10_bandgap_dual_route_20261230T001131Z/WP10_10_FINAL_REPORT.md)
- [WP10.11 消融与泛化](audit/wp10_11_bandgap_ablation_generalization_20261230T003649Z/WP10_11_FINAL_REPORT.md)
- [WP10.12 候选验收](audit/wp10_12_candidate_acceptance_20261230T004432Z/WP10_CANDIDATE_ACCEPTANCE.json)

## 校验原则

- 原始 Manifest 的 SHA-256 优先于本页说明。
- 目录中的重复时间戳代表不同冻结快照，不得只保留“看起来更新”的一份。
- WP8–WP10 冻结审计曾引用根目录 `mat-ai-change-codex-*.md`；这些文件仅作为历史上下文保留，不是当前产品文档或执行入口。
- 本机演示草稿、幻灯片和不带证据的临时输出不得进入版本库。
