# Agent 设计背景与能力边界

本文保留 Mat-AI 早期的设计原则和能力路线图，便于理解为什么系统把规划、工具、证据和人工
复核分层。它不是当前接口规范；当前实现请以 [系统架构](ARCHITECTURE.md)、
[操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)、[Agent 工具注册表](AGENT_TOOL_REGISTRY.md)
和 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 为准。

## 1. 核心原则

```text
理解任务 -> 选择工具 -> 执行 -> 校验证据 -> 返回答案或要求复核
```

材料 Agent 不要求一个语言模型完成所有步骤。它应把可解析、可计算、可查询和可复核的工作
交给确定性工具，模型只负责任务理解、工具选择和证据组织。对于图谱、物相、价态或电化学
机理，模型不得在工具证据之外补写数值。

项目把能力分成五层：

1. **感知**：PDF、图片、Figure、panel、曲线和 OCR。
2. **工具**：结构解析、单位/电荷校验、XRD、图型分析和数据库查询。
3. **推理**：根据工具结果组织答案，并检查状态、来源和缺失项。
4. **行动**：生成草稿、记录实验或保存产物；写操作需要复核和幂等保护。
5. **记忆**：保存 Job、Trace、Artifact 和人工审批；不把私有文件提交到 Git。

## 2. 当前已实现的链路

| 设计目标 | 当前实现 | 入口 |
| --- | --- | --- |
| 图谱曲线提取 | MatCurvs 适配、Plottracer、Axis/Legend、OCR、确定性与视觉备援 | `matcurvs`、`materials-calc` |
| PDF 图表处理 | 正文解析、Figure/panel、曲线工作流、论文摘要和配方草稿 | `materials-document` |
| 材料组成与结构计算 | 化学式解析、单位/电荷、晶体构建、XRD 与候选物相匹配 | `materials-structure`、`materials-calc` |
| 材料发现与性质对比 | 单材料查询、条件筛选和多材料矩阵 | `materials-property` |
| 文献证据 | 本地静态混合检索与显式在线开放检索 | `materials-literature` |
| 实验记录与审批 | 结构化写入、查询、幂等与人工审批 | `materials-eln` |
| 可解释运行 | ToolEnvelope、Trace、Readiness、降级原因和复核队列 | API、Worker、Trace Store |
| 外部调用 | REST/SSE、CLI、MCP Streamable HTTP 与 stdio | Studio、CLI、Codex |

## 3. 为什么采用“确定性工具优先”

化学式摩尔质量、电荷守恒、晶格 XRD、已校验曲线坐标和数据库字段都有明确公式或来源，交给
确定性工具更容易复现。语言模型适合把用户问题映射到这些工具、处理开放文本，以及把多个
证据整理成连贯答案，但不适合猜缺失数值或绕过单位检查。

因此当前结果契约重点不是只返回一段答案，而是同时保留：

```text
status / outcome_class
source / fallback / degradation_reasons
coordinate_space / units
confidence / caveat / warnings
review_required / provenance / artifact
```

这样可以区分工具正常完成、结果降级、输入不足和真正失败。

## 4. 多模态路由

图谱、谱图和显微图走不同分析器。图片入口先识别类型，再分流到曲线提取、XRD 图像分析或
显微图统计；PDF 入口先解析正文与图注，再定位 Figure 和 panel。没有可靠图型证据时保持
通用坐标结果，不强行套用 XRD、XPS 或 EIS 结论。

面板校正采用“自动优先、人工兜底”：把高置信、规则一致的 panel 自动保留，把缺失、
重叠或低置信的边界交给人工复核。复核结果应进入结构化记录，而不是只保留在聊天文本中。

## 5. 仍未实现或不适合承诺的能力

- 不做通用材料知识图谱推理，也不把本地静态文献当作实时全量数据库。
- 不从单张渲染图反算 Rwp/GOF、相含量、绝对元素含量或唯一化学机理。
- 不把 DFT/MD 模板生成描述成已经在当前主机完成相应计算。
- 不覆盖所有晶体结构、所有 PDF 版式或所有图谱；不支持时会返回明确状态。
- 单机 SQLite、Unix socket 和本地文件适合单机部署；多节点扩展需要独立数据库、对象存储
  和任务队列，不能把当前本地路径当作分布式存储。
- 重合成、相切和长遮挡曲线仍可能存在身份歧义；自动结果必须保留低置信和复核标志。

## 6. 设计原则如何落地

当前代码中，设计约束分别落在：

```text
agent/core.py              有界规划、工具选择和证据组织
agent/tool_registry.py     从注册表加载工具
agent/tool_contracts.py    统一输出、超时、重试和错误分类
agent/job_store.py         持久任务、幂等、租约和重试
agent/trace_store.py       Tool 调用追踪
agent/analyzers/           图型专业分析
matcurvs_patch/            MatCurvs 适配、规则、备援与评测
```

后续增加能力时，优先新增明确工具、Schema、降级路径和测试，再接入 Agent 规划；不要把
新计算藏进提示词或单个工具的无记录分支。
