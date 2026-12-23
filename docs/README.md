# Mat-AI 文档索引

本页说明公开文档的阅读顺序和权威边界。遇到文档之间表述不一致时，按本页给出的
权威关系判断，不把设计草稿当成当前运行状态。

## 第一次使用，按这三步走

1. **先部署**：按 [`README.md`](../README.md#快速开始) 完成最小环境安装，再按
   [`OPERATIONS_AND_HARNESS_GUIDE_CN.md`](OPERATIONS_AND_HARNESS_GUIDE_CN.md) 启动、验收和接入。
2. **再使用**：浏览器打开 Studio/Chat/工具实验室，或按操作指南第 4 节使用 CLI、REST 和 SSE。
3. **接 Codex 或排查问题**：按操作指南第 5 节配置 MCP；排障时查看第 8-9 节，并对照
   [`RELIABILITY_RETRY_AND_TRANSPORT_CN.md`](RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。

没有真实图谱或论文时，可先使用 [`examples/sample_data/`](../examples/sample_data/README.md)
中的 4 个公开轻量样例验证文件选择、XRD 分析、曲线计算和 Artifact 下载。

如果只想了解“六类 Skill 为什么对应七个 MCP Server”，直接看
[`SKILLS.md`](../SKILLS.md#6-类-skill-与-7-个-mcp-server-的关系) 和操作指南第 0.2 节。

## 首次阅读

| 文档 | 解决的问题 |
| --- | --- |
| [`README.md`](../README.md) | 项目概览、5 分钟快速开始、Skill/MCP 关系和主要入口 |
| [`OPERATIONS_AND_HARNESS_GUIDE_CN.md`](OPERATIONS_AND_HARNESS_GUIDE_CN.md) | 全新 clone 后的环境、模型、启动、验收、REST/SSE 和 Codex 接入 |
| [`MODEL_ASSETS_AND_RELEASE_CN.md`](MODEL_ASSETS_AND_RELEASE_CN.md) | 模型安装位置、资产清单、校验、许可证和发布边界 |
| [`MODEL_PACKAGE_MANUAL_UPLOAD_AND_INSTALL_CN.md`](MODEL_PACKAGE_MANUAL_UPLOAD_AND_INSTALL_CN.md) | v2 模型包 8 个文件的用途、手动网页上传 Hugging Face、服务器安装和校验 |
| [`examples/sample_data/README.md`](../examples/sample_data/README.md) | 随源码提供的 4 个公开测试样例及完整性校验 |
| [`SKILLS.md`](../SKILLS.md) | 六类科研任务的触发条件、推荐工具、边界及与七个 MCP Server 的对应关系 |

## 权威内容归属

| 主题 | 权威位置 | 说明 |
| --- | --- | --- |
| 运行行为、参数校验和错误状态 | 源码、测试与 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) | 文档与代码冲突时以可执行实现和回归测试为准 |
| 安装、启动、验收和排障 | [`OPERATIONS_AND_HARNESS_GUIDE_CN.md`](OPERATIONS_AND_HARNESS_GUIDE_CN.md) | 不只保留简化步骤；完整参数和环境差异放这里 |
| 分层架构与组件边界 | [`ARCHITECTURE.md`](ARCHITECTURE.md) | 系统总图、调用路径、可信性边界 |
| 降级、Max Try 与通讯 | [`RELIABILITY_RETRY_AND_TRANSPORT_CN.md`](RELIABILITY_RETRY_AND_TRANSPORT_CN.md) | 五层降级、四层重试和端口/协议边界 |
| Tool 列表与输入输出契约 | [`AGENT_TOOL_REGISTRY.md`](AGENT_TOOL_REGISTRY.md)、[`TOOL_CONTRACTS_AND_TRACING.md`](TOOL_CONTRACTS_AND_TRACING.md) | 具体字段以注册表和 ToolEnvelope 为准 |
| 材料分析字段与物理边界 | [`MATERIALS_ANALYSIS_CONTRACT.md`](MATERIALS_ANALYSIS_CONTRACT.md) | 坐标空间、单位、峰和可靠性字段 |
| MatCurvs 生产链路 | [`MATCURVS_PATCH_AND_OPTIMIZATION_CN.md`](MATCURVS_PATCH_AND_OPTIMIZATION_CN.md) | 上游补丁、生产增强、负结果和资产边界 |
| 模型资产与发布 | [`MODEL_ASSETS_AND_RELEASE_CN.md`](MODEL_ASSETS_AND_RELEASE_CN.md)、[`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json) | 权重不进入 Git，清单记录路径和校验口径 |
| Skill 与 Agent 协作 | [`SKILLS.md`](../SKILLS.md)、[`AGENTS.md`](../AGENTS.md) | 任务到工具的映射和代码 Agent 行为约束 |
| 早期设计思路 | [`AGENT_SYSTEM_DESIGN.md`](AGENT_SYSTEM_DESIGN.md) | 保留设计理由和路线图；当前状态以本索引中的权威文档为准 |

## 分类目录

### 系统与运行

- [系统架构](ARCHITECTURE.md)
- [Agent 系统设计与能力状态](AGENT_SYSTEM_DESIGN.md)
- [降级策略、Max Try 与通讯策略](RELIABILITY_RETRY_AND_TRANSPORT_CN.md)
- [常驻 OCR 服务](PERSISTENT_OCR_SERVICE.md)
- [常驻 Plottracer 服务](PERSISTENT_PLOTTRACER_SERVICE.md)

### Tool、契约与追溯

- [Agent 工具注册表](AGENT_TOOL_REGISTRY.md)
- [Tool 契约、策略与追踪](TOOL_CONTRACTS_AND_TRACING.md)
- [材料分析契约](MATERIALS_ANALYSIS_CONTRACT.md)
- [Provenance 与资产边界](PROVENANCE.md)
- [Chart family 数据输出](CHART_FAMILY_DATA_OUTPUTS.md)
- [曲线置信度](CURVE_CONFIDENCE.md)
- [XRD 预测范围](XRD_PREDICTION_SCOPE.md)

### MatCurvs 与视觉链路

- [MatCurvs 补丁、优化、收益与遗留问题](MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)
- [模型资产与发布说明](MODEL_ASSETS_AND_RELEASE_CN.md)
- [v2 模型包手动上传与安装](MODEL_PACKAGE_MANUAL_UPLOAD_AND_INSTALL_CN.md)
- [`scripts/` 脚本说明](../scripts/README.md)

### 协作与发布

- [项目 Skill 目录](../SKILLS.md)
- [代码 Agent 约束](../AGENTS.md)
- [贡献与开发流程](../CONTRIBUTING.md)
- [安全策略](../SECURITY.md)
- [变更记录](../CHANGELOG.md)

## 如何避免文档漂移

1. 修改 Tool 输入输出时，同时更新对应 Server 实现、测试和 `deploy/mcp_registry.json`。
2. 修改启动、鉴权或部署流程时，更新 `OPERATIONS_AND_HARNESS_GUIDE_CN.md`，README 只保留最短入口。
3. 修改重试、超时或降级行为时，更新 `RELIABILITY_RETRY_AND_TRANSPORT_CN.md` 和测试。
4. 修改 MatCurvs 规则时，更新 `MATCURVS_PATCH_AND_OPTIMIZATION_CN.md` 与固定口径评测。
5. 历史设计文件必须明确标注为设计背景，不把已实现能力继续写成未来计划。
