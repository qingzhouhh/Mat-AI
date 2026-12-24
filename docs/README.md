# Mat-AI 文档索引

第一次使用先看根目录的 [`README.md`](../README.md)。本页按使用阶段整理其余文档。具体参数、错误状态和工具列表，以源码、测试和 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 为准。

## 开始使用

| 顺序 | 文档 | 什么时候看 |
| --- | --- | --- |
| 1 | [README.md](../README.md) | 准备环境、下载模型、启动和快速体验 |
| 2 | [部署与 Codex 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md) | 从克隆仓库到启动、验收、调用 API 和接入 Codex |
| 3 | [公开样例](../examples/sample_data/README.md) | 用轻量样例确认软件能跑通 |

## 部署和模型

| 文档 | 内容 |
| --- | --- |
| [模型与运行组件](MODEL_ASSETS_CN.md) | 公开上游模型、项目模型、PaddleOCR、Plottracer 等怎么准备和检查 |
| [常驻 PaddleOCR](PERSISTENT_OCR_SERVICE.md) | 为什么常驻、怎么启动、失败后怎么回退 |
| [常驻 Plottracer](PERSISTENT_PLOTTRACER_SERVICE.md) | 曲线追踪服务、CPU 限制和失败处理 |
| [脚本说明](../scripts/README.md) | 启动、验收、索引、评测、训练和安全检查脚本 |

## 架构和工具

| 文档 | 内容 |
| --- | --- |
| [系统架构](ARCHITECTURE.md) | 网页、命令行和 Codex/MCP 三条调用路线 |
| [Agent 工具注册表](AGENT_TOOL_REGISTRY.md) | 7 个 MCP Server、41 个工具各自做什么 |
| [工具调用与记录](TOOL_CONTRACTS_AND_TRACING.md) | 返回格式、超时、重试、Trace 和注册表 |
| [MCP 配置示例](mcp-config.example.toml) | Codex 或其他 MCP 客户端怎么连接 |
| [降级、重试与通信](RELIABILITY_RETRY_AND_TRANSPORT_CN.md) | 哪里会重试、失败后怎么降级、连接中断怎么办 |
| [SKILLS.md](../SKILLS.md) | 6 类科研任务分别该调用哪些工具 |

## 数据与结果说明

| 文档 | 内容 |
| --- | --- |
| [材料分析规则](MATERIALS_ANALYSIS_CONTRACT.md) | 输入要求、公式、单位、各图型指标和不能计算的情况 |
| [不同图型的数据输出](CHART_FAMILY_DATA_OUTPUTS.md) | XRD、Raman、XPS、EIS、GCD 等图能输出什么 |
| [曲线置信度](CURVE_CONFIDENCE.md) | `confidence`、质量分和标签绑定分别表示什么 |
| [XRD 模拟与物相匹配](XRD_PREDICTION_SCOPE.md) | 本地 CIF、Materials Project 结构、理想 XRD 和候选物相怎么用 |
| [来源与数据说明](PROVENANCE.md) | 代码、模型、数据和结果分别来自哪里 |

## MatCurvs

| 文档 | 内容 |
| --- | --- |
| [MatCurvs 模块说明](../matcurvs_patch/README.md) | 模块组成、调用关系和验证入口 |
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

## 推荐阅读顺序

```text
第一次部署
  README -> 部署与 Codex 接入指南 -> 模型与运行组件 -> 公开样例

了解系统
  系统架构 -> Agent 工具注册表 -> 工具调用与记录 -> 降级、重试与通信

做图谱和材料分析
  材料分析规则 -> 不同图型的数据输出 -> 曲线置信度 -> XRD 模拟与物相匹配

维护 MatCurvs
  MatCurvs 模块说明 -> 适配、优化与评测 -> 脚本说明 -> 贡献指南
```
