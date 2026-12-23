# Mat-AI 文档索引

本页按使用顺序整理文档。运行行为、参数和错误状态以源码、测试和 `deploy/mcp_registry.json` 为准。

## 第一次使用

1. 阅读根目录 [`README.md`](../README.md)，完成环境、模型、启动和基础验收。
2. 按 [`OPERATIONS_AND_HARNESS_GUIDE_CN.md`](OPERATIONS_AND_HARNESS_GUIDE_CN.md) 配置模型服务、PaddleOCR、Plottracer、REST/SSE 和 Codex/MCP。
3. 先运行 [`examples/sample_data/`](../examples/sample_data/README.md) 中的轻量样例，再导入自己的论文或图谱。

## 模型与部署

| 文档 | 解决的问题 |
| --- | --- |
| [`MODEL_ASSETS_CN.md`](MODEL_ASSETS_CN.md) | 公开上游模型、项目模型文件、安装位置、输入输出、降级行为和校验 |
| [`OPERATIONS_AND_HARNESS_GUIDE_CN.md`](OPERATIONS_AND_HARNESS_GUIDE_CN.md) | 全新 clone 后的环境、模型服务、OCR/Plottracer、启动、验收、REST/SSE 和 Codex/MCP |
| [`PERSISTENT_OCR_SERVICE.md`](PERSISTENT_OCR_SERVICE.md) | 常驻 PaddleOCR 服务 |
| [`PERSISTENT_PLOTTRACER_SERVICE.md`](PERSISTENT_PLOTTRACER_SERVICE.md) | 常驻 Plottracer 服务 |

## 架构、可靠性与结果契约

| 文档 | 解决的问题 |
| --- | --- |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 三条入口、分层职责、数据流和组件边界 |
| [`RELIABILITY_RETRY_AND_TRANSPORT_CN.md`](RELIABILITY_RETRY_AND_TRANSPORT_CN.md) | 降级状态、四层重试、SSE/MCP/stdio/Unix socket 和排障 |
| [`TOOL_CONTRACTS_AND_TRACING.md`](TOOL_CONTRACTS_AND_TRACING.md) | ToolEnvelope、策略、追踪和就绪检查 |
| [`MATERIALS_ANALYSIS_CONTRACT.md`](MATERIALS_ANALYSIS_CONTRACT.md) | 图型、字段、单位、公式和科研可用性边界 |
| [`CHART_FAMILY_DATA_OUTPUTS.md`](CHART_FAMILY_DATA_OUTPUTS.md) | 不同图型的数据输出与缓存一致性 |
| [`CURVE_CONFIDENCE.md`](CURVE_CONFIDENCE.md) | 曲线提取与语义置信度字段 |
| [`XRD_PREDICTION_SCOPE.md`](XRD_PREDICTION_SCOPE.md) | 理想 XRD 预测和实物谱分析的范围 |
| [`PROVENANCE.md`](PROVENANCE.md) | 代码、依赖、模型、数据和结果来源边界 |

## 工具与任务

| 文档 | 解决的问题 |
| --- | --- |
| [`AGENT_TOOL_REGISTRY.md`](AGENT_TOOL_REGISTRY.md) | 7 个 MCP Server、41 个工具和输入输出说明 |
| [`SKILLS.md`](../SKILLS.md) | 6 类科研任务到工具和服务的映射 |
| [`AGENTS.md`](../AGENTS.md) | Codex 等代码 Agent 的仓库级行为约束 |
| [`scripts/README.md`](../scripts/README.md) | 启动、验收、索引、评测和安全检查脚本 |

## MatCurvs 生产链路

| 文档 | 解决的问题 |
| --- | --- |
| [`MATCURVS_PATCH_AND_OPTIMIZATION_CN.md`](MATCURVS_PATCH_AND_OPTIMIZATION_CN.md) | 上游对比、补丁、训练数据、评测指标、有效收益和遗留问题 |
| [`MODEL_ASSETS_CN.md`](MODEL_ASSETS_CN.md) | MatCurvs 相关 checkpoint、JSON 模型和带隙模型的本地位置与降级 |

## 其他文档

- [`CONTRIBUTING.md`](../CONTRIBUTING.md)：开发环境、测试、工具扩展和提交规则。
- [`SECURITY.md`](../SECURITY.md)：凭据、运行数据和漏洞报告。
- [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)：第三方组件、模型和数据许可。
- [`CHANGELOG.md`](../CHANGELOG.md)：面向使用者的变更记录。
- [`AGENT_SYSTEM_DESIGN.md`](AGENT_SYSTEM_DESIGN.md)：早期设计背景；当前实现以本索引中的运行与契约文档为准。
