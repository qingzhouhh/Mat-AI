# Agent 函数职责清单

审计快照：`f2dc0b7`  
重点文件：`agent/core.py`、`agent/request_router.py`、`agent/worker.py`、`agent/tool_registry.py`、`agent/tool_contracts.py`

## 1. 主要函数职责

| 函数或模块 | 当前职责 | 是否保留能力 | 建议迁移位置 | 备注 |
| --- | --- | --- | --- | --- |
| `MaterialsAgent._run_uncached` | 统一处理对话入口、请求上下文、缓存、模型/工具选择、执行、异常和回答 | 保留，拆分实现 | `agent/planning`、`execution`、`response` | 1,681 行，是 Core 最大耦合点 |
| `MaterialsAgent._plan` | 根据问题与历史生成规划上下文 | 保留 | `agent/planning` | 当前与大量规则判断共享上下文 |
| `MaterialsAgent.call_tool` | 调用注册工具并记录尝试 | 保留 | `agent/execution` | 基础执行入口 |
| `MaterialsAgent.call_tool_with_file_progress` | 带文件与进度事件的工具执行 | 保留 | `agent/execution` | 与 SSE/进度保持契约 |
| `MaterialsAgent._verify` | 汇总工具证据并判断证据强度 | 保留并增强 | `agent/evidence` | 当前主要面向回答文本，可进一步结构化 |
| `MaterialsAgent._final_answer` | 将证据、边界和来源组织为最终回答 | 保留 | `agent/response` | 216 行，混合多个图型与上下文分支 |
| `MaterialsAgent._image_route_decision` | 根据问题、历史与附件决定图片分析路径 | 保留规则语义 | `agent/routing` | 关键词与继承规则较多，需要跨入口统一测试 |
| `MaterialsAgent._image_evidence_answer_flat` | 将图片工具结果解释为科研回答 | 保留能力 | `agent/skills/image` 或 `response` | 1,348 行，建议按图型和证据字段拆分 |
| `MaterialsAgent._pdf_evidence_answer` | 将 PDF/图表结果与文献证据组织为回答 | 保留能力 | `agent/skills/pdf`、`response` | 593 行，和历史/当前文档证据耦合 |
| `MaterialsAgent._xrd_prediction_answer` | 处理 XRD 模拟、数据源选择和边界说明 | 保留 | `agent/skills/xrd` | 与本地 CIF 和 Materials Project 路由相连 |
| `MaterialsAgent._render_spectrum_templates` | 生成示意 XRD/Raman/XPS 图 | 保留模板能力 | `agent/templates` | 输出是模板/示意图，不是实验测量结果 |
| `agent.request_router.route_request` | 在不读取附件、不调用模型的前提下判断 CPU/模型/视觉资源 | 保留 | `agent/routing` | Worker 领取前提示；Agent 内仍做权威路由 |
| `agent.worker.execute_job` | 按 `operation` 分派生产与实验任务 | 保留生产分派 | `agent/worker` | 当前还注册训练、数据构建和评测任务 |
| `agent.tool_registry.load_registry` | 从 `deploy/mcp_registry.json` 读取 7 个 MCP Server 与 41 个工具 | 保留 | `agent/tools` | 是 MCP 名称和调用策略的单一注册来源 |
| `agent.tool_contracts.normalize_tool_result` | 统一成功、降级、错误、fallback、耗时与摘要 | 保留并依赖 | `agent/tools` | 下游 Trace、Review 和回答依赖该结构 |
| `agent.trace_store.ToolTraceStore` | 持久化工具尝试和结果 | 保留 | `agent/observability` | 用于来源和问题定位 |
| `agent.review_store.register_from_worker_result` | 从结果中抽取人工复核项 | 保留 | `agent/governance` | 与 `review_required` 和证据等级关联 |
| `agent.artifacts.LocalArtifactStore` | 注册、检查和读取任务产物 | 保留 | `agent/artifacts` | 负责路径边界，不应放入模型模块 |

## 2. 请求处理流程

当前 `MaterialsAgent` 的实际处理顺序可以概括为：

```text
输入问题、历史、附件
    |
请求类型与附件继承判断
    |
资源路由提示 Request Router
    |
规划 / 直接回答判断
    |
Tool Registry 选择工具
    |
call_tool / call_tool_with_file_progress
    |
Tool Result 标准化
    |
证据验证与专业边界判断
    |
领域回答组织（图片 / PDF / XRD / 材料 / 文献 / 通用）
    |
Trace、Review、Artifact 与最终回答
```

实际代码没有把上述步骤做成完全独立的对象；它们在 `_run_uncached` 和专用回答方法中按条件交织。因此后续拆分应先保留顺序和各分支优先级，再提取模块。

## 3. 九项能力核对

| 审计项 | 当前实现 | 判断 |
| --- | --- | --- |
| 意图识别 | `request_router.py` 做资源预判；`core.py` 通过文本特征和上下文做权威路由 | 已有，规则分散 |
| 关键词路由 | `_image_route_decision`、PDF/XRD/材料实体和文献直达判断包含大量关键词、正则和条件分支 | 已有，需通用规则与回归样例统一 |
| Planner | `_plan` 组织可用工具和规划上下文；任务拆解仍嵌入 `_run_uncached` | 已有基础，未独立 |
| 工具选择 | Tool Registry 从 MCP 注册表加载工具；Core 决定调用对象和参数 | 已有，注册表与专用路径并存 |
| 工具执行与重试 | `call_tool` 及 Job/Worker 策略支持超时、重试与降级 | 已有，生产任务和训练任务共用 |
| 证据验证 | `_verify`、`research_readiness`、各专用回答方法检查工具 status、限制和来源 | 已有，解释层规则较重 |
| 最终回答 | `_final_answer` 与领域方法按图型、证据和问题组织回答 | 已有，但方法过大 |
| 缓存与 Trace | 响应缓存、语义/轨迹缓存、Tool Trace、Job Event 均有实现 | 已有，多套缓存，需历史报告明确口径 |
| 图片 / PDF / 文献逻辑 | 图片、PDF、文献均有专用工具、分析和回答路径 | 能力完整，集中在 Core 与两个大型 MCP 文件中 |

## 4. Worker 任务分类

当前 `agent/worker.py::HANDLERS` 同时包含三类任务。

### 生产能力

- `agent.chat`、`agent.batch`
- `literature.search`
- `tool.run`
- `document.extract`、`pdf.chart.workflow`、`pdf.document.figures`
- `matcurvs.extract`、`matcurvs.extract.precision`
- `vision.image.analyze`、`paper.process`、`paper.batch`
- `artifact.register`、`retrieval.index.build`、`retrieval.semantic.build`

### 离线训练、数据构建与评测能力

- `model.finetune`
- `model.instance.dataset.build`
- `model.instance.review_queue.build`
- `model.instance.auxiliary.train`
- `model.instance.embedding.train`
- `model.instance.evaluate`
- `model.candidate.router.train`
- `model.union.dataset.build`
- `pseudo.mn.mine`

这些离线任务可以保留脚本和入口，但不应作为普通在线 Agent 平台的职责继续扩张。阶段 1 只盘点，不在本轮删除或关闭。

### 模板和辅助能力

- `_render_spectrum_templates` 生成示意谱图。
- `quality.attribute`、调试任务和部分诊断路径用于控制面。

## 5. 路由、规则与结果边界

1. **附件继承规则已存在，但分散在多处。** 图片、PDF 和知识扩展判断分别有独立条件，任何新规则都应覆盖“何时继承上次附件”和“何时禁止继承”两类测试。
2. **关键词规则不能只测单一措辞。** 历史问题表现为换了说法后路由变化，后续应使用意图标签、同义表达和反例集合验证，而不是按样本文件名或句子写特判。
3. **工具失败后不能把旧结果补成新结论。** 旧附件、旧工具证据与新问题之间必须有明确继承条件；通用实体解析失败时应进入保守回答或请求澄清。
4. **`confidence` 和质量分不是统计准确率。** 所有回答、Trace 和 Review 当前遵循这一边界，后续不能把规则分展示为“正确概率”。

## 6. 阶段 5 建议边界

后续重构以以下单元为目标，但不在阶段 0/1 直接实施：

```text
agent/
    routing/
    planning/
    execution/
    evidence/
    skills/
        image/
        pdf/
        literature/
        materials/
        xrd/
    response/
    governance/
```

`agent/core.py` 最终只保留稳定的 `MaterialsAgent` 编排入口。阶段 5 开始前，必须先完成工具契约和 MatCurvs facade，避免同时移动两层边界。
