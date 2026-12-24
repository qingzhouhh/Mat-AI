# Mat-AI 文档索引

本页是完整文档目录。根目录 [`README.md`](../README.md) 只保留安装、运行和常用入口；本页按
使用阶段列出全部说明。运行行为、参数和错误状态以源码、测试和
[`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 为准。

## 1. 第一次使用

| 顺序 | 文档 | 用途 |
| --- | --- | --- |
| 1 | [README.md](../README.md) | 项目定位、环境、模型准备、启动和最小使用说明 |
| 2 | [操作与 Harness 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md) | 从 clone 到启动、验收、REST/SSE、CLI 和 Codex/MCP 的完整步骤 |
| 3 | [公开样例](../examples/sample_data/README.md) | 使用轻量样例验证软件链路，不依赖私有论文或用户数据 |

## 2. 部署、模型与运行组件

| 文档 | 解决的问题 |
| --- | --- |
| [模型资产说明](MODEL_ASSETS_CN.md) | 公开上游模型、项目模型、独立运行组件、安装目录、输入输出、缺失时行为和校验 |
| [常驻 PaddleOCR 服务](PERSISTENT_OCR_SERVICE.md) | OCR 模型复用、本机 socket、标定流程和故障降级 |
| [常驻 Plottracer 服务](PERSISTENT_PLOTTRACER_SERVICE.md) | 曲线追踪服务复用、CPU 限制、自动轴跳过和备援链路 |
| [脚本说明](../scripts/README.md) | 启动、索引、验收、评测、训练辅助和安全检查脚本 |

## 3. 架构、工具与可靠性

| 文档 | 解决的问题 |
| --- | --- |
| [系统架构](ARCHITECTURE.md) | 网页/REST、CLI/Python 和 Codex/MCP 三条路径及分层职责 |
| [Agent 工具注册表](AGENT_TOOL_REGISTRY.md) | 7 个 MCP Server、41 个工具、中文功能和适用边界 |
| [工具契约与追踪](TOOL_CONTRACTS_AND_TRACING.md) | ToolResultEnvelope、超时、重试、幂等、Trace 和注册表接口 |
| [MCP 配置示例](mcp-config.example.toml) | 外部 Harness 连接本地或受控 MCP 端点的配置模板 |
| [降级、重试与通讯策略](RELIABILITY_RETRY_AND_TRANSPORT_CN.md) | 五层降级、四层 Max Try、SSE/MCP/stdio/Unix socket 和排障 |
| [SKILLS.md](../SKILLS.md) | 六类科研任务到工具、MCP Server 和证据边界的映射 |

## 4. 科研数据与结果契约

| 文档 | 解决的问题 |
| --- | --- |
| [材料分析契约](MATERIALS_ANALYSIS_CONTRACT.md) | 输入要求、公式、单位、图型指标、拒绝条件和科研可用性 |
| [不同图型的数据输出](CHART_FAMILY_DATA_OUTPUTS.md) | XRD、Raman、XPS、EIS、GCD、CV、UV-Vis、显微图与通用图型输出边界 |
| [曲线提取与语义置信度](CURVE_CONFIDENCE.md) | confidence、质量分、坐标空间、图例绑定和复核字段 |
| [XRD 预测与物相匹配范围](XRD_PREDICTION_SCOPE.md) | 本地 CIF、理想 XRD、Materials Project 显式来源和不可外推范围 |
| [来源与资产边界](PROVENANCE.md) | 代码、依赖、模型、数据和结果 provenance |

## 5. MatCurvs 模块文档

MatCurvs 专属实现、适配、训练、评测和对比图放在模块目录，不混入通用运维文档：

| 文档 | 解决的问题 |
| --- | --- |
| [MatCurvs 模块说明](../matcurvs_patch/README.md) | 模块组成、调用关系、主要文件和验证入口 |
| [生产适配、优化与评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md) | 上游对比、补丁、训练数据、指标口径、收益、遗留问题和复现命令 |

## 6. 开发、安全与设计背景

| 文档 | 解决的问题 |
| --- | --- |
| [贡献指南](../CONTRIBUTING.md) | 开发环境、测试、工具扩展、文档同步和提交要求 |
| [代码 Agent 约束](../AGENTS.md) | 在本仓库工作时的行为、路径和安全边界 |
| [安全策略](../SECURITY.md) | 凭据、运行数据、资产和漏洞报告规则 |
| [第三方声明](../THIRD_PARTY_NOTICES.md) | 第三方代码、模型、数据库和论文资源的许可与引用边界 |
| [变更记录](../CHANGELOG.md) | 面向使用者的版本变化 |
| [Agent 设计背景](AGENT_SYSTEM_DESIGN.md) | 早期设计原则、当前映射和仍未实现的能力边界 |

## 推荐阅读顺序

```text
首次部署
  README -> 操作与 Harness 接入指南 -> 模型资产说明 -> 公开样例

理解系统
  系统架构 -> Agent 工具注册表 -> 工具契约与追踪 -> 降级、重试与通讯策略

做科研分析
  材料分析契约 -> 不同图型的数据输出 -> 曲线置信度 -> XRD 预测范围

维护 MatCurvs
  MatCurvs 模块说明 -> 生产适配、优化与评测 -> 脚本说明与贡献指南
```
