# Agent 工作流

Mat-AI 使用单个 Agent 和统一工具层。它不靠多 Agent 对话拼接结果，而是把任务输入、计划校验、工具执行、结果核验、人工复核和 Trace 放在同一条可追溯链路里。

## 主流程

```text
网页 / CLI / REST / MCP
  -> 输入与附件校验
  -> 请求路由（确定性任务优先）
  -> 单 Agent 规划与计划校验
  -> Tool Registry / 7 个 MCP Server / 44 个工具
  -> 科学计算、OCR/Plottracer、模型服务、本地数据与文献
  -> Verifier 与降级/复核判断
  -> Trace、Artifact、Job 结果
  -> 人工 Review / Revision（需要时）
```

## 路由原则

- 公式解析、精确材料查询、显式参数计算、已有结构 XRD 和候选匹配优先走确定性工具。
- 只有自由理解、歧义消解或综合规划需要 chat 模型。
- 工具结果使用统一的 envelope：`status`、`result`、`source`、`caveat`、`review_required` 等字段保留执行和证据边界。
- `degraded` 表示结果可用但存在限制；`needs_review` 表示关键输入或证据不足；二者都不能被 UI 或总结层删掉。

## 规划与执行

Orchestrator 把用户请求变成有步骤和参数的计划，再检查：

- 工具是否在注册表中；
- 参数是否符合工具 schema；
- 策略是否允许调用；
- 是否有超时、重试和降级路径；
- 输出能否写入 Trace 和 Artifact。

WP7 本地探针使用确定性规划替身验证规划、校验、执行和 Trace 组件；自然语言规划的真实模型推理证据来自 WP6.6.3。WP7 没有重新训练模型，也没有做 GPU 完整性复验。

## 工具层

当前是 7 个 MCP Server、44 个工具：

- `materials-literature`：本地和在线文献检索；
- `materials-property`：材料发现、性质和对比；
- `materials-structure`：组成、材料解析、晶体和化学计量；
- `materials-calc`：图谱、曲线、电化学指标、结构计算与 XRD；
- `materials-document`：PDF、Figure/Panel、论文曲线和批量处理；
- `matcurvs`：图型分类、曲线计数、提取和去重叠；
- `materials-eln`：实验记录、审批、修订和搜索。

完整工具表见 [Agent 工具注册表](AGENT_TOOL_REGISTRY.md)，契约和返回格式见 [工具调用与记录](TOOL_CONTRACTS_AND_TRACING.md)。

## 质量与证据

- 数值结果必须带单位、计算方法、输入条件和分析契约。
- 规则质量分只用于分流人工复核，不是结果正确概率。
- 图像数字化、峰值识别和曲线追踪不能替代原始谱图、Rietveld 精修或人工标定。
- `local_audit` 数据只用于本地研究复核，不代表生产访问或再分发授权。
- `ok` 只说明工具按契约完成；`review_required`、`degraded` 和 `caveat` 仍需展示。

## 任务、复核与 Trace

长任务进入 SQLite Job 状态机，保存幂等键、尝试次数、取消、失败和恢复信息。每次工具尝试记录 Trace ID、版本、输入/输出摘要、耗时、错误和降级原因。需要人工确认的任务创建 Review，修订产物以新版本落盘，不覆盖父产物。

## Research Workbench 中的工作流图

Studio 的 Research Workbench 会把单个 Job 的可审计执行事实绘制为节点—边图：

```text
任务输入 -> 路由与规划 -> 实际 Trace 工具步骤 -> 结果与证据 -> Artifact / 人工复核
```

- 工具节点来自已持久化 Trace，显示工具名、状态、尝试次数、耗时和 fallback；
- 尚无工具 Trace 的运行中任务展示 Job Checkpoint 中已记录的当前阶段；
- 降级、需复核、失败、取消和不可用状态使用不同颜色，不把执行成功等同于科学有效；
- 图最多展开 12 个 Trace 步骤并支持横向滚动，完整步骤继续在下方 Trace 区域查看；
- 图只展示 Job、Checkpoint、Trace、Artifact 和 Review 中已有的执行事实，不展示模型隐藏思维链，也不会把 `agent/workflows/catalog.py` 中未实际执行的计划步骤伪装成运行结果。

该图不修改 `materials-agent/job-workbench/v1` 接口契约，也不需要额外模型或外部 CDN；静态任务定义与实际运行证据仍保持明确区分。

## 标准任务流程图

Studio 左侧的“任务流程”页把 `agent/workflows/catalog.py` 中的 10 类标准任务，以及 Studio 的 1 个批处理封装流程，渲染为可视化流程图：

```text
任务输入 -> 输入/参数校验 -> 必需或可选执行步骤 -> 结果核验 -> 预期产物
                                      └-> 拒绝 / 人工审核
                                                     └-> 降级 / 待复核
```

- 每类任务显示 `required_inputs`、`required_tools`、`execution_plan`、`verification_requirements` 和 `expected_artifacts`；
- 必需步骤使用实线节点，可选步骤使用虚线节点，并明确标记是否可跳过；
- 输入校验失败进入 `invalid_input`、`out_of_scope` 或 `needs_review` 出口；
- 结果核验不足时保留可用结果，但标记 `degraded`、`partial` 或 `needs_review`；
- 该页展示标准路由定义；“研究工作台”中的运行实例图才展示某个 Job 实际执行的 Trace 步骤；
- 前端目录由自动化测试与 Python 的 `TASK_DEFAULTS` 逐项比对，防止字段或步骤漂移。
- 批处理流程图单独标为 `Studio 批处理`，展示通用批处理与全 PDF 论文批处理的逐项状态、汇总和下载包边界。

Stage 18 已用真实本地输入验证 7 条链路、28 次工具调用、2 条模型 Trace、7 项 Job 恢复检查和 6 项 Review/Revision 检查。该结果是行为验证，不是正式发布通过。

当前 WP7 的最终状态与剩余边界见 [WP7 最终报告](release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md)。
