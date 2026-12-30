# Mat-AI ROADMAP 1.0 Phase 1 实施报告

生成时间：`2026-12-30T01:38:34Z`  
性质：只读治理与隔离测试，不启动服务、不安装依赖、不修改模型权重、数据权限、数据库或 Git。

## 结论

Phase 1 的平台治理基础已完成一轮可复核收敛：

- `phase1_core_complete=true`
- `roadmap_complete=false`
- `live_service_verified=false`
- `scientifically_verified=false`
- `release_ready=false`

本轮没有把运行绑定、离线推理或契约测试提升为科学有效性或生产批准。

## 本轮实施

1. **统一模型准入门**：在现有 `ModelRegistry` 之上增加独立准入视图，强制拆分 `implemented`、`runtime_binding_verified`、`weight_integrity_verified`、`scientifically_evaluated`、`candidate_accepted`、`production_approved`。
2. **统一数据与权限契约**：复用现有 `data_governance`、`materials_data_service` 和外部数据 Registry，定义 Material/Structure/Paper/Figure/Panel/Curve 逻辑引用及父链约束；不复制存储，不修改访问级别。
3. **权限 fail-closed**：`internal_production` 与 `external_exposure` 必须同时具备许可证据和包含 `approver/timestamp/scope/evidence_id` 的 `service_exposure_approval`，布尔配置不能代替审批。
4. **编排边界收敛**：`MaterialsAgent` 保持兼容门面，`OrchestrationRuntime` 统一装配 Planner、Router、ToolExecutor、Verifier、WorkflowExecutor 和 Trace Bundle；WorkflowExecutor 通过装配层复用同一个 ToolExecutor。
5. **Trace 传播**：工具 Envelope 与 Attempt Event 增加可选 `trace_id`；执行器仅在工具显式声明 `trace_id` 参数时注入，避免破坏严格 MCP 输入 Schema；Trace Bundle 对缺失 ID 补齐、对冲突 ID 保留并进入 `needs_review`。

## 当前治理事实

### 模型准入

- 已登记模型：13
- 运行绑定通过：13
- 本轮重新计算权重哈希并通过：0
- 科学评估通过：0
- 候选接受：0
- 生产批准：0
- `promotion_allowed=False`

说明：本轮对文件存在性和 Registry 约束做运行绑定检查，不重复扫描数 GB 权重；权重哈希状态保持保守，不把历史或路径存在冒充本轮哈希通过。

### 数据权限

- 外部 Registry 来源数：17
- 仅允许本地审计：3
- 内部研究批准：0
- 内部生产批准：0
- 对外暴露批准：0

JARVIS 的 JDFT-3D 不得外推到 STM、原始归档、D3、CFID；Starrydata2 CSV 不得替代图像级人工真值。子资源边界继续保留。

### 编排与 Trace

- 唯一兼容门面：`agent.core.MaterialsAgent`
- 唯一装配边界：`agent.orchestration.runtime.OrchestrationRuntime`
- 第二套执行状态库：`False`
- Envelope 含 `trace_id`：`True`
- Attempt Event 含 `trace_id`：`True`
- 注入策略：`explicit_trace_id_argument_only`
- 冲突策略：`preserve_and_mark_needs_review`

## 自动化测试

- 状态：`passed`
- 命令：`python -m pytest -q agent/tests/test_roadmap_phase1.py agent/tests/test_tool_contracts.py agent/tests/test_stage5_orchestration.py agent/tests/test_stage6_model_serving.py agent/tests/test_stage11_workflows.py agent/tests/test_stage11_research_task_execution.py agent/tests/test_stage14_materials_data_integration.py agent/tests/test_stage18_agent_e2e.py agent/tests/test_data_governance_contracts.py agent/tests/test_stage20_wp6_6_4_data_governance.py`
- 结果：`131 passed, 1 warning in 5.02s; full suite: 1403 passed, 2 pre-existing Stage 12 MLIP semantic failures preserved`

## 仍未解决

- 无 live API/Worker/MCP HTTP/Workbench 端到端验证；需要单独授权。
- 没有任何模型达到独立科学评估、候选接受或生产批准。
- 外部数据无内部研究、内部生产或对外暴露批准；仍 fail-closed。
- 权重完整性本轮未重新计算，不能宣称当前实时哈希验证完成。
- MatCurvs G7、BandGap G9、RAG Relevance Gold、MLIP 隔离科学验证和 Release 门禁均未关闭。

## 下一阶段边界

下一阶段可继续做科研工作流的离线 Schema、Registry 集成和测试；不得自动启动服务、下载数据/模型、安装依赖、训练、修改 Holdout、创建 Release Manifest 或进入 WP11/生产部署。
