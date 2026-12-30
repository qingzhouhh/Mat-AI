# Mat-AI 文档索引

第一次使用先看根目录的 [`README.md`](../README.md)。本页按使用阶段整理其余文档。具体参数、错误状态和工具列表，以源码、测试和 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 为准。

## 开始使用

| 顺序 | 文档 | 什么时候看 |
| --- | --- | --- |
| 1 | [README.md](../README.md) | 准备环境、下载模型、启动和快速体验 |
| 2 | [部署与启动](DEPLOYMENT.md) | 最短本地部署、验证命令、页面入口和当前交付边界 |
| 3 | [部署与 Codex 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md) | 完整安装、启动、验收、调用 API 和接入 Codex 的详细步骤 |
| 4 | [Studio 与命令行演示手册](STUDIO_AND_CLI_DEMO_GUIDE.md) | 九个 Studio 入口、对话样例、研究工作台、工具实验室，以及对应的 CLI 和 REST 命令 |
| 5 | [演示指南](DEMO_GUIDE.md) | 四类 WP7 演示任务的输入、预期结果、证据和限制 |
| 6 | [WP8 研究演示 D01–D04](WP8_DEMO_GUIDE.md) | 论文、曲线、跨源数据和实验辅助四条真实本地链路的操作方法与边界 |
| 7 | [可直接验证的题目](DEMO_VALIDATION_CASES.md) | 28 条确定性工具、对话与能力边界用例的预期值和机器可读清单 |
| 8 | [当前未关闭问题](CURRENT_OPEN_ISSUES.md) | 汇总当前问题状态、BandGap 可用边界、任务验证入口和历史清单 |
| 9 | [公开样例](../examples/sample_data/README.md) | 用轻量样例确认软件能跑通 |
| 10 | [演示准备与现场操作手册](DEMO_PRESENTATION_RUNBOOK.md) | 准备演示材料、时间线、逐步操作、原理讲解、Memory/双通道验证和现场故障兜底 |

## 部署和模型

| 文档 | 内容 |
| --- | --- |
| [模型与运行组件](MODEL_ASSETS_CN.md) | 公开上游模型、项目模型、PaddleOCR、Plottracer 等怎么准备和检查 |
| [常驻 PaddleOCR](PERSISTENT_OCR_SERVICE.md) | 为什么常驻、怎么启动、失败后怎么回退 |
| [常驻 Plottracer](PERSISTENT_PLOTTRACER_SERVICE.md) | 曲线追踪服务、CPU 限制和失败处理 |
| [已知限制](KNOWN_LIMITATIONS.md) | 当前 15 项未关闭阻断、能力边界和 WP7 未重新验证的项目 |
| [发布流程](RELEASE_PROCESS.md) | 候选冻结、门禁、演示、回归、判定和正式发布关闭条件 |
| [Agent 工作流](AGENT_WORKFLOW.md) | 单 Agent 规划、工具执行、Verifier、人工复核和 Trace |
| [脚本说明](../scripts/README.md) | 启动、验收、索引、评测、训练和安全检查脚本 |

## 架构和工具

| 文档 | 内容 |
| --- | --- |
| [系统架构](ARCHITECTURE.md) | 网页、命令行和 Codex/MCP 三条调用路线 |
| [Agent Memory 架构与 Opt-in 集成初版](AGENT_MEMORY_ARCHITECTURE.md) | Working、Episodic、Semantic、Procedural 与 Project scope 的边界；SQLite/FTS5、默认关闭的 Worker 上下文装载、受鉴权 REST 管理入口、审核门禁、演示命令和剩余缺口 |
| [阶段五：单 Agent 编排与工具体系](STAGE5_AGENT_CORE_CN.md) | 结构化计划、校验、超时重试、证据类别和完整 Trace 链 |
| [阶段六：统一模型推理服务](STAGE6_MODEL_SERVING_CN.md) | 模型注册、SHA-256 校验、统一推理、输出归一化、仲裁、降级和 GPU 错误 |
| [阶段七：端到端验收与发布](STAGE7_END_TO_END_RELEASE_CN.md) | 一次运行工具契约、15 类场景、模型回归、Trace、性能、发布清单和回滚计划 |
| [Stage 11：单 Agent 科研任务工作流](STAGE11_AGENT_WORKFLOW.md) | 固定 30 条任务的执行、受控阻断、Verifier、Trace 和复现方法 |
| [Stage 12：端到端材料 AI 验收](STAGE12_E2E_ACCEPTANCE.md) | 七类材料科研任务、服务健康、数据与模型溯源、Trace、降级边界和发布检查清单 |
| [Stage 18：Agent 端到端验收](STAGE18_AGENT_E2E_ACCEPTANCE.md) | 七条真实工具链路、异步任务、人工修订、Trace 与降级边界 |
| [Stage 19：发布门禁、回滚与模型扩展审计](STAGE19_RELEASE_GATE_AND_ROLLBACK.md) | 12 项发布门禁、正式清单缺口、临时回滚验证和模型服务边界 |
| [Stage 20 WP4：隔离环境回滚操作](release/stage20/wp4_rollback/WP4_OPERATIONS_CN.md) | 隔离目录与端口、V1/V2 前置条件、回滚执行、证据复核和当前阻断项 |
| [Stage 20 WP5：外部材料数据生产访问审计](release/stage20/DATA_PRODUCTION_ACCESS_AUDIT.md) | Materials Project、JARVIS、Starrydata2 的许可范围、生产访问门禁、审批责任与阻断项 |
| [Stage 20 WP6.1：模型资产审计](release/stage20/MODEL_ASSET_AUDIT.md) | 13 个登记资产的权重指纹、真实模型与仅接口能力分类、缺失资产、许可与发布阻断项 |
| [Stage 20 WP6.2：运行时依赖审计](release/stage20/RUNTIME_DEPENDENCY_AUDIT.md) | Python、PyTorch/CUDA、GPU、requirements、直接导入、独立运行组件及可复现性边界 |
| [Stage 20 WP6.3：模型资产治理](release/stage20/MODEL_ASSET_GOVERNANCE.md) | 模型路径治理、许可审查矩阵、按 profile 的发布准入策略和当前阻断项 |
| [Stage 20 WP6 收口审查](release/stage20/WP6_FINAL_AUDIT.md) | WP6.1–WP6.3 证据一致性、能力分类、阻断责任和正式发布结论 |
| [Stage 20 WP6.4 执行计划](release/stage20/WP6.4_EXECUTION_PLAN.md) | 运行环境复现的范围、输出、验收标准、风险和停止条件 |
| [Stage 20 WP6.4.5：运行环境可复现性最终审计](release/stage20/WP6_4_5_ENVIRONMENT_AUDIT.md) | 只读盘点现有环境、四份锁文件、运行资产、bootstrap dry-run 和两轮快照；当前状态 `partially_verified` |
| [Stage 20 WP6.4.5（历史 CPU 重建归档）](release/stage20/CLEAN_REBUILD_VERIFICATION.md) | 已归档的两次 Agent CPU、PaddleOCR、Plottracer 干净重建记录；不替代当前只读最终审计结论 |
| [Stage 20 WP6.5：发布资产治理与候选完整性审计](release/stage20/WP6_5_ASSET_GOVERNANCE_AUDIT.md) | 108 项统一资产、18 项模型、许可与权限矩阵、历史证据绑定和 18 项发布阻断；当前状态 `blocked` |
| [Stage 20 WP6.5：发布资产绑定预检](release/stage20/WP6_5_ASSET_BINDING_PREFLIGHT.md) | 5 个 profile 的准入结果：0 个准入、3 个阻断、2 个明确排除；不是正式 Release Manifest |
| [Stage 20 WP6.5 执行计划](release/stage20/WP6.5_EXECUTION_PLAN.md) | 记录本阶段的范围、输出、验收标准、风险和停止条件 |
| [Stage 20 WP6.6：最终收口复验](release/stage20/WP6_6_FINAL_CLOSEOUT.md) | 统一核对 WP6.1–WP6.5 的状态、数量、许可、profile、阻断项、自摘要和制品 SHA-256；收口完成但发布仍阻断 |
| [Stage 20 WP6.6.1：Agent CUDA 环境偏差治理](release/stage20/WP6_6_1_ENVIRONMENT_REPORT.md) | 只读确认共享环境的 `sse-starlette` 版本偏差、系统站点包遮蔽、服务影响和隔离修复/回滚方案；原环境未修改 |
| [Stage 20 WP6.6.2：四 profile 干净环境重建验收](release/stage20/WP6_6_2_REBUILD_REPORT.md) | 从空临时环境重建并验收 CPU、CUDA、PaddleOCR、Plottracer；四份锁文件、依赖闭包、隔离性和运行冒烟均通过 |
| [Stage 20 WP6.6.3：GPU 与模型实际推理验收](release/stage20/WP6_6_3_GPU_AND_MODEL_INFERENCE_REPORT.md) | 当前 GPU/CUDA、受控张量运算、10 个模型实际推理、Trace 和模型指纹；发布许可与科学准确性仍未通过 |
| [Stage 20 WP6.6.4：数据授权与科研证据边界审计](release/stage20/WP6_6_4_DATA_GOVERNANCE_REPORT.md) | 三源许可与生产门禁、46 个 raw 文件校验、MatCurvs L1 治理、人工真值 Holdout 方案和科学验证缺口 |
| [Stage 20 WP6.6.5：发布阻断项最终复核](release/stage20/WP6_6_5_FINAL_REPORT.md) | 18 项阻断逐项复核、7 个强制门禁、5 个 profile 准入和 41 项证据索引；当前 `release_ready=false` |
| [Stage 20 WP7：最终发布就绪评估](release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md) | 非正式候选冻结、Stage 8 三项门禁复核、12 项核心能力、四类演示和完整回归；判定 `demo_ready_with_restrictions`，`release_ready=false` |
| [Stage 20 WP8.0：发布收口基线](release/stage20/wp8/WP8.0_RELEASE_CLOSURE_BASELINE.md) | 核对 WP7 制品摘要与候选绑定，把 15 项未关闭阻断转成关闭条件和授权边界；未关闭阻断、未创建正式 Manifest |
| [WP8 最终验收报告](audit/wp8_batch_acceptance_20261229T094341Z/WP8_FINAL_ACCEPTANCE_REPORT.md) | WP8.1.3–WP8.6 本地实施与实测：107 项测试、12 类故障注入；`wp8_complete=false`、`release_ready=false` |
| [WP9 G7 前科学质量验证](audit/wp9_pre_g7_20261229T095922Z/WP9_SCIENTIFIC_VALIDATION_REPORT.md) | 历史评测与 Holdout 边界审计、人工标注和独立 Gold 规范、指标与质量契约；`g7_ready=false`、`scientifically_verified=false` |
| [WP9.2 Independent Reference Benchmark](audit/wp9_2_reference_benchmark_20261229T103059Z/WP9_2_IMPLEMENTATION_REPORT.md) | 三层基准：45 个生成器真值样本、48 条许可数值参考、真实论文一致性层保持未物化；含 STDIO/Tunnel/MCP 连接审计和 G8.0 只读 Git 审计；`g7_ready=false`、`release_ready=false` |
| [WP10.0 历史模型与数据血缘审计](audit/wp10_0_model_history_audit_20261229T110610Z/WP10_0_MODEL_HISTORY_AUDIT.md) | 只读核对 71 个旧训练目录、7 个候选运行、6 项晋级决定、模型指纹和数据血缘；记录配置漂移、主路径回退与优化优先级；`release_ready=false` |
| [WP10.1 Candidate Baseline 冻结](audit/wp10_1_baseline_freeze_20261229T114328Z/WP10_1_BASELINE_FREEZE.md) | 绑定 MatCurvs 数据版本、权重指纹、主路径回退、评估脚本、WP9.2 分层基准、指标契约、随机种子和四 profile 环境；Human Gold 尚未物化，`candidate_baseline_frozen=true`、`g7_ready=false`、`release_ready=false` |
| [WP10.2 优化优先级](audit/wp10_2_optimization_priority_20261229T122322Z/WP10_2_OPTIMIZATION_PRIORITY.md) | 结合 WP9 错误传播、Stage 4 任务结果、治理数据与冻结基准，按五维证据排序 8 个 MatCurvs 优化方向；只做规划，不训练、不晋级，`wp10_3_started=false`、`release_ready=false` |
| [WP10.3 MatCurvs 实例分离](audit/wp10_3_instance_separation_20261229T130045Z/WP10_3_INSTANCE_SEPARATION_REPORT.md) | 在治理 Validation 上比较 6 种实例分离后处理，并按 Instance F1、False Merge/Split、硬子集和延迟设置联合门禁；`masked_smooth_sigma3_0` 为待人工复核暂时候选，未晋级、未发布且未使用历史 Holdout |
| [WP10.4 Curve Count 与 Tracking](audit/wp10_4_curve_count_tracking_20261229T135846Z/WP10_4_CURVE_COUNT_TRACKING_REPORT.md) | 在治理 Validation 上比较受类型保护的曲线计数和追踪后处理，要求 False Merge 不上升；`bounded_color_rescue` 与 `guarded_threshold_040` 仅为待人工复核暂时候选，未训练、未晋级、未发布 |
| [WP10.5 Legend Binding](audit/wp10_5_legend_binding_20261229T141136Z/WP10_5_LEGEND_BINDING_REPORT.md) | 明确真实论文 legend 标签为 0，在冻结合成域验证给定 swatch/曲线后的颜色、线型评分与弃权；只产出待人工复核候选，图例定位/OCR/标记符未评测，审批与发布门禁不变 |
| [WP10.6 Axis Calibration v2 重新冻结](audit/wp10_6_axis_calibration_v2_20261230T080433Z/WP10_6_AXIS_CALIBRATION_REPORT.md) | 保留 v1 配置与历史审计，重新冻结当前 `scripts/calibrate_axis_ocr.py`；8 个审计制品自校验通过，候选仍未晋级、科学验证与发布门禁保持关闭 |
| [WP10.6 Axis Calibration v1 历史冻结](audit/wp10_6_axis_calibration_20261229T143916Z/WP10_6_AXIS_CALIBRATION_REPORT.md) | 历史审计保留原 SHA-256 绑定；后续 v2 新版本取代其活动契约，不改写原报告 |
| [WP10.7 RAG Retrieval](audit/wp10_7_rag_retrieval_20261229T151408Z/WP10_7_RAG_RETRIEVAL_REPORT.md) | 在 12 条受控查询上比较 14 组检索配置；审计发现原 Dense 索引 3,797 条非有限向量、1,178 条来源错位且缺 5 条，隔离重建后 14,877 条全部对齐；候选因 Recall@5 下降未入选，未晋级、未发布 |
| [WP10.7.1–5 RAG 离线候选](audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.md) | 修复隔离 Dense 构建、绑定 ID/内容/来源/模型指纹并完成 99 条待审 Relevance 队列、检索消融、Evidence Sufficiency、Trace 和离线回退检查；62 项制品校验通过，`c50` 候选因 Recall/NDCG 退化未入选，仍无人工 Gold、未晋级、未发布 |
| [WP10.8 BandGap 优化](audit/wp10_8_bandgap_optimization_20261229T180701Z/WP10_8_BANDGAP_REPORT.md) | 只读复核现有成分特征 RF、数据许可和化学体系泄漏；旧测试集 R² 0.6151 / MAE 0.7307 eV，但 1,185/3,415 条测试样本共享训练化学体系，结构 ID 无法可靠关联，XGBoost/CGCNN 等依赖与许可未满足；本轮不训练新模型、不晋级、不发布 |
| [WP10.9 BandGap 数据治理](audit/wp10_9_bandgap_data_governance_20261229T192324Z/WP10_9_5_TRAINING_READINESS_REPORT.md) | 复核历史 RF、标签、元素特征、训练集内化学体系分组切分与 MP/JARVIS 结构关联；19 条标签进入人工审核，支持 118 元素三态治理，内部切分重叠为 0，verified 结构配对仍为 0；最终 `training_blocked`，不训练、不晋级、不发布 |
| [WP10.10 BandGap 双路线训练准备](audit/wp10_10_bandgap_dual_route_20261230T001131Z/WP10_10_FINAL_REPORT.md) | 为冻结 RF 增加 fail-closed 输入 Guard、权重校验、Trace 与 Agent 状态语义；为未来结构模型重算 17,073 条样本的候选证据，`candidate=13,190`、`ambiguous=3,777`、`unmatched=106`、`verified=0`，正式结构训练候选为 0；不训练、不晋级、不发布 |
| [WP10.11 BandGap 消融与泛化预注册](audit/wp10_11_bandgap_ablation_generalization_20261230T003649Z/WP10_11_FINAL_REPORT.md) | 预注册单变量/有限组合消融、分组泛化轴、指标与待批准门槛；因许可、标签、独立评测、结构配对、依赖与训练授权均未满足，`ablation_executed=false`、`generalization_verified=false`，决策 `retain_baseline`、`candidate_promoted=false`、`release_ready=false` |
| [WP10.12 BandGap 候选验收](audit/wp10_12_candidate_acceptance_20261230T004432Z/WP10_MODEL_OPTIMIZATION_REPORT.md) | 按 G9 十项门禁逐候选验收；无候选完成训练、消融、独立评测、资源验证或人工审核，全部保持阻断，最终 `decision=retain_baseline`、`g9_candidate_acceptance_passed=false`、`candidate_promoted=false`、`wp11_release_candidate_allowed=false` |
| [Agent 工具注册表](AGENT_TOOL_REGISTRY.md) | 7 个 MCP Server、44 个工具各自做什么 |
| [BandGap RF 适用范围](BANDGAP_RF_APPLICABILITY.md) | 冻结成分 RF 的 11 维输入、元素支持、历史指标局限、拒绝策略和 Agent 调用边界 |
| [BandGap 消融与泛化协议](BANDGAP_ABLATION_AND_GENERALIZATION_PROTOCOL.md) | 候选模型、非穷举消融、泛化轴、建议门槛、禁止事项和训练前门禁 |
| [BandGap 候选验收策略](BANDGAP_CANDIDATE_ACCEPTANCE_POLICY.md) | G9 十项候选验收门禁、fail-closed 规则、回滚和人工批准要求，以及重新验收所需证据 |
| [工具调用与记录](TOOL_CONTRACTS_AND_TRACING.md) | 返回格式、超时、重试、Trace 和注册表 |
| [MCP 配置示例](mcp-config.example.toml) | Codex 或其他 MCP 客户端怎么连接 |
| [降级、重试与通信](RELIABILITY_RETRY_AND_TRANSPORT_CN.md) | 哪里会重试、失败后怎么降级、连接中断怎么办 |
| [Agent 质量契约](AGENT_QUALITY_CONTRACT.md) | 工具状态的 `verified/degraded/needs_review/failed` 分类、动作和跨工具传播规则 |
| [Research Workbench 使用说明](WP8_RESEARCH_WORKBENCH_GUIDE.md) | 如何只读查看 Job、Artifact、Trace、Review，以及什么情况下不能当作成功 |
| [SKILLS.md](../SKILLS.md) | 6 类科研任务分别该调用哪些工具 |

## 数据与结果说明

| 文档 | 内容 |
| --- | --- |
| [材料分析规则](MATERIALS_ANALYSIS_CONTRACT.md) | 输入要求、公式、单位、各图型指标和不能计算的情况 |
| [不同图型的数据输出](CHART_FAMILY_DATA_OUTPUTS.md) | XRD、Raman、XPS、EIS、GCD 等图能输出什么 |
| [数据治理与数据集规范](DATA_GOVERNANCE_CN.md) | 统一 Manifest、标注转换、去重、分组切分、Holdout 锁定和合成数据 |
| [Stage 9 材料数据统一查询层](STAGE9_DATA_SERVICE.md) | 三个本地 Adapter、统一返回契约、访问策略、派生缓存和生产前门禁 |
| [Stage 10 材料模型能力服务](STAGE10_MODEL_SERVICE.md) | BandGap 模型复评、隔离复训、服务接口、许可边界和 MatCurvs 剩余缺口 |
| [伪标签、仲裁与人工审核流程](PSEUDO_LABEL_WORKFLOW_CN.md) | 多模型候选、A/B/C 分级、Validation 校准、人工审核、版本校验与回滚 |
| [曲线置信度](CURVE_CONFIDENCE.md) | `confidence`、质量分和标签绑定分别表示什么 |
| [XRD 模拟与物相匹配](XRD_PREDICTION_SCOPE.md) | 本地 CIF、Materials Project 结构、理想 XRD 和候选物相怎么用 |
| [来源与数据说明](PROVENANCE.md) | 代码、模型、数据和结果分别来自哪里 |

## MatCurvs

| 文档 | 内容 |
| --- | --- |
| [MatCurvs 模块说明](../matcurvs_patch/README.md) | 模块组成、调用关系和验证入口 |
| [阶段四模型优化结果](MODEL_OPTIMIZATION_STAGE4_CN.md) | 各任务基线、候选、治理门禁、生产结论和复现入口 |
| [MatCurvs 第 2 轮受控实验](MATCURVS_ROUND2_EXPERIMENT_CN.md) | 短曲线过滤候选的 Train/Validation 结果、一次性 Holdout 门禁与停止条件 |
| [适配、优化与评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md) | 相对上游改了什么、训练数据怎么来、指标和遗留问题 |

## 开发和背景

| 文档 | 内容 |
| --- | --- |
| [贡献指南](../CONTRIBUTING.md) | 开发环境、测试、添加工具和提交要求 |
| [代码 Agent 约束](../AGENTS.md) | 在仓库中工作时的行为和安全要求 |
| [安全策略](../SECURITY.md) | 凭据、运行数据和漏洞报告 |
| [第三方声明](../THIRD_PARTY_NOTICES.md) | 第三方代码、模型、数据和论文的许可 |
| [变更记录](../CHANGELOG.md) | 版本变化 |
| [Agent 设计背景](AGENT_SYSTEM_DESIGN.md) | 为什么这样设计，以及目前还不支持什么 |

## 当前状态与评估

| 文档 | 内容 |
| --- | --- |
| [项目审计索引](audit/README.md) | 阶段 0 的结构、依赖、模型、数据、已知问题和验收报告 |
| [ROADMAP 1.0 Phase 0 基线](roadmap/phase0/MAT_AI_BASELINE_REPORT.md) | 六层架构、五条主线、能力矩阵、模型与数据治理统一基线和当前验收状态 |
| [ROADMAP 1.0 Phase 1 治理基础](roadmap/phase1/MAT_AI_PHASE1_REPORT.md) | 单编排边界、模型准入分层、统一实体/权限契约与跨工具 Trace 传播；不改变发布门禁 |
| [ROADMAP 1.0 Phase 2 工作流产品化](roadmap/phase2/MAT_AI_PHASE2_REPORT.md) | D01–D04 统一结果信封、Registry 预检、Quality/Trace/Artifact/Review 接线；保持离线与受限边界 |
| [ROADMAP 1.0 Phase 3 数据与知识治理](roadmap/phase3/MAT_AI_PHASE3_REPORT.md) | 组件级许可与权限矩阵、外部来源审批、Paper Group 切分/Holdout 锁、冻结版本与变更审计；未知权限继续 fail-closed |
| [ROADMAP 1.0 Phase 4 模型独立准入](roadmap/phase4/MAT_AI_PHASE4_REPORT.md) | RAG、MatCurvs、BandGap、MLIP 分族数据/运行/依赖/科学/许可/候选/生产门禁与权重哈希；不把运行成功升级为科学或生产批准 |
| [ROADMAP 1.0 Phase 5 平台与发布预检](roadmap/phase5/MAT_AI_PHASE5_REPORT.md) | 离线核对 live 服务、隔离部署、真实回滚、G7/G9、数据授权和 Release Manifest 门禁；只读探针未发现运行服务，保持待授权状态和 `release_ready=false` |
| [ROADMAP 1.0 Phase 5 Live 服务只读验收](roadmap/phase5/MAT_AI_LIVE_SERVICE_ACCEPTANCE_REPORT.md) | 本地服务栈已启动后的独立只读证据：API、MCP 7/44 与 ELN 只读调用、Worker 运行态、Workbench 协议与 socket 检查；保留完整 live/部署/回滚门禁未关闭状态 |
| [ROADMAP 1.0 Phase 5 隔离 Worker 执行验收](roadmap/phase5/MAT_AI_WORKER_ISOLATED_EXECUTION_REPORT.md) | 在临时 Job DB、结果和日志目录内执行真实 Worker handler 子进程，验证 `debug.echo`、状态迁移和 trace；不调用常驻 Worker |
| [Stage 8–12 项目现状](PROJECT_STATUS_STAGE9_12.md) | 当前已验收能力、未关闭门禁、模型与数据缺口 |
| [当前系统架构与代码现状](architecture/current_architecture.md) | 当前入口、模块、已有能力、已知缺口和重构边界 |
| [模型与 Checkpoint 清单](models/model_inventory.md) | 公开模型、项目模型、指标口径和回退行为 |
| [统一评估协议](evaluation/evaluation_protocol.md) | 数据隔离、指标定义、Hold90 锁定基线和报告校验 |
| [阶段一盘点与基线冻结报告](evaluation/stage1_baseline_report.md) | 阶段一事实核对、已通过项和剩余边界 |

## 推荐阅读顺序

```text
第一次部署
  README -> 部署与 Codex 接入指南 -> 模型与运行组件 -> 公开样例 -> 阶段七验收

了解系统
  系统架构 -> Agent 工具注册表 -> 调用与记录 -> 降级与通信 -> Stage 12 -> Stage 18

做图谱和材料分析
  材料分析规则 -> 不同图型的数据输出 -> 曲线置信度 -> XRD 模拟与物相匹配

维护 MatCurvs
  MatCurvs 模块说明 -> 适配、优化与评测 -> 脚本说明 -> 贡献指南

发布和回滚
  阶段七验收 -> Stage 19 发布审计 -> Stage 20 WP4 隔离回滚 -> Stage 20 WP5 数据访问审计 -> Stage 20 WP6 模型与依赖审计 -> WP6 收口审查 -> WP6.4 运行环境复现 -> WP6.4.5 最终审计 -> WP6.5 发布资产治理 -> WP6.6 最终收口复验 -> WP6.6.1 环境偏差审计 -> WP6.6.2 四 profile 重建验收 -> WP6.6.3 GPU 与模型推理 -> WP6.6.4 数据治理 -> WP6.6.5 阻断最终复核 -> Stage 20 WP7 最终发布就绪评估 -> Stage 20 WP8.0 发布收口基线 -> WP9 G7 前科学质量验证 -> WP9.2 Independent Reference Benchmark -> WP10.0 历史模型审计 -> WP10.1 Candidate Baseline 冻结 -> WP10.2 优化优先级 -> WP10.3 实例分离 -> WP10.4 曲线计数与追踪 -> WP10.5 Legend Binding -> WP10.6 Axis Calibration -> WP10.7 RAG Retrieval -> WP10.7.1–5 RAG 离线候选 -> WP10.8 BandGap 优化 -> WP10.9 BandGap 数据治理 -> Phase 4 模型独立准入 -> 已知限制 -> 发布流程 -> 脚本说明 -> 统一评估协议 -> 变更记录
```
