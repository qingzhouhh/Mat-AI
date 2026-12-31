# Mat-AI 文档导航

第一次使用先看根目录 [README.md](../README.md)。本页只保留常用、仍然有效的入口；历史冻结证据集中在 [审计归档索引](AUDIT_ARCHIVE_INDEX.md) 和 [阶段 0 审计目录](audit/README.md)，不在首页逐项平铺。

## 开始使用

| 文档 | 用途 |
| --- | --- |
| [常用命令手册](../command.md) | 启动、停止、状态、API、模型、MCP、测试、维护、清缓存 |
| [部署与启动](DEPLOYMENT.md) | 最短本地部署、验证命令和交付边界 |
| [操作与 Harness 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md) | 完整安装、服务栈、API、MCP、验收和 Codex 接入 |
| [Studio 与命令行统一手册](STUDIO_AND_CLI_DEMO_GUIDE.md) | 十个 Studio 入口、任务流程图、CLI/REST、Memory、故障排查和结果解释 |
| [可直接验证的题目](DEMO_VALIDATION_CASES.md) | 确定性工具、对话和能力边界的输入与预期结果 |
| [公开样例](../examples/sample_data/README.md) | 轻量数据与最小可运行样例 |
| [当前未关闭问题](CURRENT_OPEN_ISSUES.md) | 当前能力边界、阻断项和后续处理入口 |

## 架构与 Agent 契约

| 文档 | 用途 |
| --- | --- |
| [系统架构](ARCHITECTURE.md) | 入口、任务队列、Agent、工具、模型和持久化分层 |
| [Agent 系统设计](AGENT_SYSTEM_DESIGN.md) | 设计原则、职责边界和当前不支持范围 |
| [Agent 工作流](AGENT_WORKFLOW.md) | 规划、执行、Verifier、复核和 Trace |
| [异步执行与性能优化](PERFORMANCE_AND_ASYNC_OPTIMIZATION_CN.md) | Job/Worker 异步链路、SSE、缓存、确定性快路径、并行和剩余瓶颈 |
| [Agent 工具注册表](AGENT_TOOL_REGISTRY.md) | 7 个 MCP Server 与 44 个工具的权威入口 |
| [MCP 工具实现与依赖总览](TOOL_DEPENDENCIES_CN.md) | 44 个工具的数据源、模型、开源组件、执行方式与 DFT 当前边界 |
| [工具契约与 Trace](TOOL_CONTRACTS_AND_TRACING.md) | 输入输出、错误语义、证据和追踪要求 |
| [降级、重试与通信](RELIABILITY_RETRY_AND_TRANSPORT_CN.md) | 超时、重试、幂等、SSE 和 MCP 传输边界 |
| [Agent Memory 架构](AGENT_MEMORY_ARCHITECTURE.md) | SQLite/FTS5 opt-in 初版、作用域、审核和剩余缺口 |

## 模型、数据与科学边界

| 文档 | 用途 |
| --- | --- |
| [模型与运行组件](MODEL_ASSETS_CN.md) | 上游模型、项目模型、OCR/Plottracer 和缺失降级 |
| [材料分析契约](MATERIALS_ANALYSIS_CONTRACT.md) | 坐标空间、单位、质量状态和定量计算条件 |
| [不同图型的数据输出](CHART_FAMILY_DATA_OUTPUTS.md) | XRD、Raman、XPS、EIS 等图型字段 |
| [曲线置信度](CURVE_CONFIDENCE.md) | 质量分含义与人工复核边界 |
| [XRD 预测范围](XRD_PREDICTION_SCOPE.md) | 理想谱模拟与候选物相匹配的适用边界 |
| [BandGap RF 适用范围](BANDGAP_RF_APPLICABILITY.md) | 成分级模型输入、支持元素、拒绝策略和不可用场景 |
| [数据治理](DATA_GOVERNANCE_CN.md) | 数据来源、许可、隔离、去重和冻结原则 |
| [统一评估协议](evaluation/evaluation_protocol.md) | 指标口径、数据隔离和报告校验 |

## 运维、发布与开发

| 文档 | 用途 |
| --- | --- |
| [脚本说明](../scripts/README.md) | 启动、索引、评估、审计和安全检查脚本 |
| [已知限制](KNOWN_LIMITATIONS.md) | 尚未关闭的能力和发布阻断 |
| [发布流程](RELEASE_PROCESS.md) | 候选冻结、门禁、回滚和正式发布条件 |
| [贡献指南](../CONTRIBUTING.md) | 开发环境、测试和变更要求 |
| [Agent 约束](../AGENTS.md) | 自动化 Agent 在仓库中的安全与科学边界 |
| [安全策略](../SECURITY.md) | 凭据、运行数据、漏洞和发布检查 |
| [变更记录](../CHANGELOG.md) | 版本变化 |
| [第三方声明](../THIRD_PARTY_NOTICES.md) | 第三方代码、模型、数据和论文许可 |

## MatCurvs 与阶段材料

- [MatCurvs 模块说明](../matcurvs_patch/README.md)
- [适配、优化与评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)
- [ROADMAP Phase 0](roadmap/phase0/MAT_AI_BASELINE_REPORT.md)
- [ROADMAP Phase 5 发布预检](roadmap/phase5/MAT_AI_PHASE5_REPORT.md)

## 历史与验收证据

冻结的 WP8–WP10、ROADMAP 和发布审计保存在 `docs/audit/`、`docs/release/` 与 `docs/roadmap/`。这些目录包含 SHA-256 Manifest、JSONL 和矩阵文件，部分被自动测试直接读取；除新审计目录外，不应删除、改写或重算历史文件。

- [审计归档索引](AUDIT_ARCHIVE_INDEX.md)：按专题查找关键验收报告。
- [阶段 0 审计目录](audit/README.md)：项目结构、模块依赖、模型和数据基线。
- [WP7 发布就绪报告](release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md)。

历史报告中的指标只代表对应快照。Controlled/Synthetic/模型预测结果不能改称人工 Gold、真实科学准确率或生产批准。
