# Changelog

本文件记录 Mat-AI 面向使用者的重要变化。格式参考 Keep a Changelog，版本号遵循语义化版本。

## [Unreleased]

### Added

- 新增 Stage 12 端到端验收模块 `model_services/e2e_acceptance.py` 与命令行入口 `scripts/run_stage12_e2e_acceptance.py`：执行七类材料科研任务，检查本机或隔离 API 健康、共享工具调用、数据与模型溯源、Trace 完整性、错误定位、降级边界和发布检查清单。
- 新增 Stage 12 补充报告 `data/reports/stage12/stage12_e2e_execution.json`、`stage12_e2e_execution.md`、`stage12_trace_bundles.json`、`stage12_service_health.json` 与 `stage12_release_checklist.json`；报告保持 `release_ready=false`，不覆盖原有模型服务验收报告。
- 新增 [`docs/STAGE12_E2E_ACCEPTANCE.md`](docs/STAGE12_E2E_ACCEPTANCE.md) 与 `agent/tests/test_stage12_e2e_acceptance.py`，说明七类任务、实际证据、运行命令、测试方式和仍阻断发布的事项。
- 新增 Stage 11 科研任务执行器 `agent/workflows/research_tasks.py` 与任务级验收入口 `scripts/run_stage11_task_acceptance.py`：按通用任务字段调用现有工具，缺少附件、联网权限、API Key 或人工确认时返回明确 `blocked_*`，不伪造执行结果。
- 新增 Stage 11 任务级补充报告 `data/reports/stage11/stage11_research_task_execution.json` 与 Markdown 报告，分别统计真实执行、`executed_needs_review`、降级、受控阻断、失败、引用、Verifier 和 Trace 完整性；原评估集、既有归档报告和生产资产保持不变。
- 新增共享谱图示意图渲染器 `agent/spectrum_templates.py`，XRD、XPS、EELS 模板统一标注 `ILLUSTRATIVE TEMPLATE - NOT MEASURED DATA`，不进入实测定量链路。
- 新增 Stage 11 任务执行专项测试，覆盖缺输入阻断、真实结构与 XRD 执行、空检索结果判为 `needs_review`、fallback 降级保留、引用定位、Materials Project 访问门禁和 ELN 人工确认。
- 新增 Stage 10 BandGap 材料模型能力验收：`model_services/stage10_material.py` 与 `scripts/run_stage10_material_acceptance.py` 复评现有独立测试切分、记录模型 SHA-256、执行服务探针并在临时目录隔离复训；未修改生产权重或 MatCurvs 划分。
- 新增 [`docs/STAGE10_MODEL_SERVICE.md`](docs/STAGE10_MODEL_SERVICE.md)，说明 BandGap 服务接口、指标、许可与不确定性边界，以及 MatCurvs 8 个任务中仍未关闭的项目。
- 新增 Stage 10 材料模型专项测试，覆盖隔离训练不覆盖生产文件、独立评估、可重复复训、候选训练状态、模型缺失或损坏时的显式降级，以及 CLI 跳过复训入口。
- 新增 Stage 9.3 本地材料数据查询层 `materials_data_service`：只读 Adapter 覆盖 Materials Project、JARVIS 和 Starrydata2，统一返回材料、性质、结构与实验曲线，并保留来源版本、单位、实验条件、Provenance、告警和 `trace_id`。
- 新增 `scripts/run_stage9_3_acceptance.py` 与 `agent/tests/test_stage9_3_data_service.py`，验证默认生产模式按 Registry 拒绝暴露、`local_audit` 边界、JARVIS `ehull` 待审单位、Starrydata2 曲线元数据关联、派生索引和原始资产只读性。
- 新增 MatCurvs 第 2 轮候选冻结与一次性 Holdout 门禁：`matcurvs_patch/model_optimization/round2_gate.py`、`scripts/freeze_matcurvs_round2_candidate.py` 和 `scripts/run_matcurvs_round2_holdout_gate.py`；门禁绑定源码、配置、模型、数据集和 Train/Validation 证据，只允许执行一次并保留执行台账。
- 新增 MatCurvs 第 2 轮门禁测试，覆盖 Holdout 显式开关、冻结摘要、候选发布标记、成对 Exact-K 审计、门槛判定和重复执行拒绝。
- 新增阶段七统一验收入口：`matcurvs_patch/runtime/stage7_acceptance.py` 与 `scripts/run_stage7_acceptance.py` 汇总 41 个工具契约、核心样例流程、15 类场景、关键 Holdout 报告、Tool/Model Trace、性能指标和发布自检；新增 `scripts/plan_rollback_release.py` 输出只读回滚计划。
- 模型推理支持沿用调用方的 `trace_id`，fallback 尝试链保留在 `attempts` 中；`/v1/traces/{trace_id}` 可在同一 ID 下同时查询 Tool Trace 和 Model Trace。
- 新增阶段六在线模型推理服务：`matcurvs_patch/runtime/model_registry.py` 统一解析和校验模型资产，`model_serving.py` 统一加载、推理、输出归一化、fallback 和 Trace，`model_arbitration.py` 独立处理相关来源折叠与置信度加权共识。
- `ModelRuntime` 新增加载前后的文件大小与 SHA-256 校验、未知/非法输出保护和冷热缓存统计；推理失败返回明确错误码，不伪装成成功。
- 新增 [`docs/STAGE6_MODEL_SERVING_CN.md`](docs/STAGE6_MODEL_SERVING_CN.md)，说明模型注册、推理契约、仲裁、降级、GPU 错误和验证入口。
- 新增阶段五控制面模块：`agent/planning/` 输出并校验结构化计划，`agent/routing/planner_router.py` 组合语义选工具与确定性校验，`agent/execution/` 统一工具超时、重试和尝试事件，`agent/verification/` 检查证据类别、来源和单位结构，`agent/orchestration/runtime.py` 负责组装。
- 工具注册表新增完整契约字段：版本、来源、输入/输出 Schema、超时、最大尝试次数、重试策略、只读/幂等属性、风险等级、确认要求、权限和前置工具。
- `GET /v1/traces/{trace_id}` 新增 `chain`，按步骤聚合重试、耗时、最终状态、回退与复核状态；阶段五专项测试覆盖计划引用、依赖阻断、超时、重试和 Trace API。
- 新增 `examples/sample_data/`，随源码提供显微图、XRD 图、合成峰位曲线与 Raman D/G 曲线 4 个可公开样例及 `SHA256SUMS`。
- 新增 `scripts/download_model_assets.py` 与可选依赖 `deploy/requirements-model-download.txt`，支持按清单固定上游 revision、`--dry-run` 和完整性校验。
- 在模型资产清单中固定 5 个公开上游模型的 Hugging Face revision，并登记 Qwen3-14B Q4_K_M 的大小与 SHA-256。
- 项目模型统一改为从 `qingzhouhh/Mat-AI-model` 页面根目录逐文件取得；下载与校验脚本均支持固定 revision、`project_models` profile 和 `--external-models-dir` 外部权重目录。
- 新增 [`SKILLS.md`](SKILLS.md)，说明六类任务的触发条件、推荐工具、硬边界和代码落点。
- 新增 [`docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md`](docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md)，统一降级、四层 Max Try 和 REST/SSE/MCP/stdio/Unix socket 通讯边界。
- 新增 MatCurvs 官方链路与当前生产链路的纵向彩色对比图，并说明不同评测口径不能直接相加。
- 新增 [`docs/README.md`](docs/README.md)、[`CONTRIBUTING.md`](CONTRIBUTING.md) 和本变更记录。
- 依赖拆分为 API、核心、视觉、完整 Agent 和开发五类清单。
- 将最小公共 XRD 基线（NaCl、Si、α-SiO2）和静态实体先验放入源码资源包；干净 clone 可运行本地 XRD 与实体消歧，`data/` 中的运行时资产仍优先且不进入 Git。

### Changed

- Stage 11 的 Trace Bundle 始终写入 `task_plan`；工具返回空结果时，Agent Verifier 新增 `tool_returned_no_match` 问题并输出 `needs_review`，不再把空检索包装为已验证。
- MatCurvs 第 2 轮 `short_span_curve_filter` 候选未通过一次性正式 Holdout 门禁，保持基线默认行为和规则默认关闭；候选、门禁与失败指标记录在受控实验文档中，不创建 Release Manifest。
- MatCurvs 第 2 轮基线与验证脚本默认拒绝 Holdout；只有通过候选冻结后的正式门禁入口才能显式启用 Holdout。
- `MaterialsAgent` 保留单 Agent 和既有入口，把规划、计划校验、工具执行和证据验证委托给阶段五组件；多步计划会解析前置结果引用，并在前置步骤失败时阻止依赖步骤执行。每次 `run()` 会清理上一轮计划状态。
- Trace 查询在保留原有 `invocations` 字段的同时返回 `chain`，外部 API 与 MCP 工具名称不变。
- README 改为面向首次使用者的入口页，突出快速开始，并把部署、架构和实验细节交给权威文档。
- 统一全部公开文档为面向部署者和使用者的表述：增加最短部署路线、六类 Skill 与七个 MCP Server 的映射，并把文件相关说明统一为“选择文件 / 提交文件 / 用户文件”。
- GitHub Actions 改为运行完整 `agent/tests` 测试集，并统一执行仓库安全检查与 Secret 扫描。
- 安全扫描范围加入 `SKILLS.md`、贡献指南、变更记录和文档索引。
- Docker Agent 镜像显式复制依赖拆分后的全部 requirements 文件。
- 更新早期 Agent 系统设计文档，明确哪些能力已经实现、哪些仍属于路线图。

### Fixed

- 密钥扫描器不再把 `API_KEY = os.getenv(...)`、`os.environ.get(...)` 等 Python 环境变量读取表达式误报为字面量密钥。
- 缺少可选外部 MatCurvs 源码时，相关测试显式跳过；本地 Hold90 评估报告和 53 MB 本地文献索引不再造成 CI 失败。
- 统一操作指南中的依赖安装命令，避免重复或遗漏 API/核心/视觉依赖。
- 修复 NumPy 2.4 移除 `np.trapz` 后曲线、Raman、GCD 和 XPS 计算失败的兼容问题。
- 补齐全量测试实际使用的 `smact`、`pypdf`、`requests` 和 `qwen-vl-utils` 依赖声明。

## [0.1.0] - 2026-12-22

### Added

- 首次公开 Mat-AI 源码快照：FastAPI/SSE、SQLite Job、四类资源 Worker、Agent Core、7 个 MCP Server 与 41 个工具。
- 图谱、PDF、材料计算、Materials Project、本地文献和 ELN 工作流。
- MatCurvs 生产适配层、模型资产清单、仓库安全检查和完整部署文档。
