# Agent 设计思路

这篇文档记录 Mat-AI 为什么把任务规划、工具执行、结果检查和人工复核分开。当前接口以 [系统架构](ARCHITECTURE.md)、[部署指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)、[Agent 工具注册表](AGENT_TOOL_REGISTRY.md) 和 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 为准。

## 1. 基本做法

```text
理解任务 -> 选择工具 -> 执行 -> 校验证据 -> 返回答案或要求复核
```

不需要让一个语言模型包办所有步骤。能解析、能计算、能查数据库、能核对的工作交给固定工具；模型负责理解问题、选择工具和整理结果。图谱、物相、价态或电化学数据没有工具来源时，模型不能自行补数值。

系统分为五层：

1. **读取输入**：PDF、图片、Figure、panel、曲线和 OCR。
2. **执行工具**：结构解析、单位和电荷校验、XRD、图谱分析和数据库查询。
3. **整理答案**：根据工具结果写答案，同时检查状态、来源和缺失项。
4. **执行写操作**：生成草稿、记录实验或保存文件；写操作支持重复提交保护和人工复核。
5. **保存记录**：保留任务、调用记录、结果文件和人工审批；私有文件不提交到 Git。

这里的“五层”是**任务处理链的职责划分**，不是另一套部署架构，也不是五个独立服务。它与 [系统架构](ARCHITECTURE.md) 的对应关系如下：

| 本文件的处理步骤 | 系统架构中的实现位置 |
| --- | --- |
| 读取输入 | API 上传、Job 输入、PDF/图片分析器和视觉 Worker |
| 执行工具 | Request Router、任务策略、Tool Registry、7 个 MCP Server、模型适配层 |
| 整理答案 | Agent Core、结构化规划、质量合同、证据校验和回答组织 |
| 执行写操作 | ELN、Review、不可变 Revision、权限和幂等控制 |
| 保存记录 | Job Store、Trace Store、Artifact、Provenance 和人工审批 |

Agent Memory 目前是默认关闭的 opt-in 初版，不是已经上线的生产运行模块。`agent/memory/` 已实现 SQLite/FTS5 候选记忆、来源、项目/会话隔离、冲突、替代和撤销；Worker 在显式启用隔离数据库时可把有界 Context Pack 注入 Agent，但 Memory 永远不进入工具 Evidence。受现有鉴权保护的 REST 管理入口支持状态查询、候选提交、Memory 侧审核队列、显式审核决策和只读召回预览；Studio 仍无 Memory 页面，也没有 Memory MCP 管理端点、完整 CRUD/历史接口、自动候选提取或统一 Review Store 映射。当前对话上下文和 `TaskContext` 仍只是工作记忆的有限实现。目标边界、opt-in 配置和剩余缺口见 [Agent Memory 架构与 Opt-in 集成初版](AGENT_MEMORY_ARCHITECTURE.md)。

## 2. 现在已经能做什么

| 设计目标 | 当前实现 | 入口 |
| --- | --- | --- |
| 图谱曲线提取 | MatCurvs 适配、Plottracer、Axis/Legend、OCR、确定性与视觉备援 | `matcurvs`、`materials-calc` |
| PDF 图表处理 | 正文解析、Figure/panel、曲线工作流、论文摘要和配方草稿 | `materials-document` |
| 材料组成与结构计算 | 化学式解析、单位/电荷、晶体构建、XRD 与候选物相匹配 | `materials-structure`、`materials-calc` |
| 材料发现与性质对比 | 单材料查询、条件筛选和多材料矩阵 | `materials-property` |
| 文献证据 | 本地静态混合检索与在线开放检索 | `materials-literature` |
| 实验记录与审批 | 结构化写入、查询、幂等与人工审批 | `materials-eln` |
| 可解释运行 | ToolEnvelope、Trace、Readiness、降级原因和复核队列 | API、Worker、Trace Store |
| 外部调用 | REST/SSE、CLI、MCP Streamable HTTP 和 stdio | Studio、CLI、Codex |

## 3. 为什么优先使用确定性工具

摩尔质量、电荷守恒、晶格 XRD、已标定曲线坐标和数据库字段都有公式或明确来源，用工具计算更容易复现。语言模型适合理解问题、选择工具和整理多份结果，不适合猜缺失数值或跳过单位检查。

所以结果里除了答案，还会保留：

```text
status / outcome_class
source / fallback / degradation_reasons
coordinate_space / units
confidence / caveat / warnings
review_required / provenance / artifact
```

这样可以分清工具正常完成、结果降级、输入不足和真正失败。

## 4. 图片和 PDF 怎么分流

图谱、谱图和显微图会进入不同分析器。图片先识别图型，再做曲线提取、XRD 图像分析或显微图统计；PDF 先解析正文和图注，再寻找 Figure 和 panel。判断不出图型时只返回通用坐标结果，不强套 XRD、XPS 或 EIS 结论。

面板校正先自动处理，再交给人工复核：置信度高且符合规则的 panel 自动保留；缺失、重叠或低置信的边界进入复核。复核结果会写入记录，不只留在聊天文本里。

## 5. 目前不做什么

- 不做通用材料知识图谱推理，也不把本地文献快照当作实时全量数据库。
- 不自动把聊天摘要或模型总结写成长期记忆；Memory Service 已有显式准入，Worker 集成与 REST 管理入口默认关闭，召回只提供 `context_only` 上下文。
- 不从单张渲染图反算 Rwp/GOF、相含量、绝对元素含量或唯一化学机理。
- 不把 DFT/MD 模板生成描述成已经在当前主机完成相应计算。
- 不保证覆盖所有晶体结构、PDF 版式或图谱；不支持时会返回对应状态。
- 当前 SQLite、Unix socket 和本地文件方案按单机部署设计。多节点部署需要另外接入数据库、对象存储和任务队列。
- 重合、相切和长遮挡曲线仍可能认错；结果会保留低置信和人工复核标记。

## 6. 这些规则在哪些代码里

对应代码位置如下：

```text
agent/core.py              有界规划、工具选择和证据组织
agent/tool_registry.py     从注册表加载工具
agent/tool_contracts.py    统一输出、超时、重试和错误分类
agent/job_store.py         持久任务、幂等、租约和重试
agent/trace_store.py       Tool 调用追踪
agent/analyzers/           图型专业分析
matcurvs_patch/            MatCurvs 适配、规则、备援与评测
```

以后增加能力时，先补工具、参数定义、失败后的处理和测试，再接入 Agent 规划。新计算不要只写在提示词里，也不要在工具里偷偷分支处理。
