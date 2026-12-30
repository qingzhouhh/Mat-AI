# WP8 四类 Demo 调用链映射

生成时间：`2026-12-29T07:28:37Z`

## 1. 说明

本文件映射 WP8 计划中的 D01–D04，并注明 WP7 历史 Demo 映射。所有路径都来自当前仓库代码。WP7 历史结果只证明当时的行为验收；当前 Agent HTTP API 未运行，本轮没有重新执行 Demo。

共同调用骨架：

```text
Browser
  -> agent/api.py
  -> SQLite Job（agent/job_store.py）
  -> agent/worker.py
  -> MaterialsAgent（agent/core.py）
  -> Planner / PlanValidator / ToolExecutor
  -> deploy/mcp_registry.json
  -> 对应 MCP Server
  -> Trace / Artifact / Review
```

当前服务状态：7 个 MCP stdio 进程存在，但无监听中的 Agent HTTP API；因此下述 API 路径当前不可直接 live 访问。

## 2. D01 — Paper Research

对应 WP7 历史 Demo：`demo_a_paper_to_curve` 的论文解析部分；Stage 18 `e2e_1`。

| 环节 | 真实代码/工具 | 输入/输出 |
| --- | --- | --- |
| 输入 | Studio/API 上传 PDF | `/v1/uploads`；或本地路径直接调用 `/v1/papers/process` |
| API | `agent/api.py` `/v1/chat`、`/v1/papers/process`、`/v1/jobs` | 返回 `job_id` |
| Job | `agent/job_store.py`、`agent/worker.py` `_paper_process` / `_agent_chat` | 任务状态、事件、结果 |
| Agent | `agent/request_router.py` → `agent/core.py` | 识别 PDF 科研任务并生成计划 |
| MCP Server | `materials-document` | `mcp_servers/document_tool.py` |
| 工具 | `extract_pdf_document`、`extract_pdf_recipe`、`find_pdf_figures` | 逐页文本/图片、配方草稿、Figure/Caption/Panel |
| Model | 常规确定性 PDF 路径不强制使用聊天模型；复杂语义规划可选 Qwen3-14B | 本流程不以模型替代 PDF 解析 |
| Data | 输入论文 + 本地第一物相/文献知识 | 论文仅限本地复核，须保留来源页/文件 |
| Output | 论文文本、Figure/Panel 图、配方草稿、研究报告 | 配方草稿必须 `review_required` 或带证据边界 |
| Trace | `agent/trace_store.py`；`TraceToolCaller` 历史验证 | 工具调用、输入/输出哈希、错误和降级原因 |
| Artifact | `agent/artifacts.py`、Job 输出登记 | 文本、图片、Figure/Panel、JSON |
| Human Review | `review_store.register_from_worker_result`、结果卡内嵌 Review | 论文配方、实体、Figure 归属可人工确认/修订 |

当前边界：WP7 历史结果为 13 页、7 Figure、7 Caption、12 Panel，配方提取为 `degraded_behavior`。配方不能自动写入生产 ELN。

## 3. D02 — Curve Digitization

对应 WP7 历史 Demo：`demo_a_paper_to_curve` 的曲线部分；Stage 18 `e2e_5`。

| 环节 | 真实代码/工具 | 输入/输出 |
| --- | --- | --- |
| 输入 | 上传图片，或从 PDF 选择 Figure/Panel | PNG/JPG/TIFF 或 Panel 路径 |
| API | `/v1/chat`（图片）、`/v1/tools/run`（工具直接调用）、`/v1/papers/process`（PDF） | 创建 Job |
| Job | `worker.py` `_agent_chat` / `_extract_curves` / `_pdf_chart_workflow` | 进度与曲线产物 |
| Agent | `request_router.py` 图片确定性路由；`core.py` 组织工具链 | 支持 `extract_curves` 和 `analyze_curve_file` |
| MCP Server | `matcurvs`、`materials-calc`、`materials-document` | 真实实现位于三个 Server |
| 工具 | `detect_image_type` → `count_chart_curves_cv` → `extract_curves`；PDF 路径可调用 `extract_pdf_figure_curves` / `process_pdf_chart_workflow` | 图像识别、曲线计数、轨迹提取、坐标/峰分析 |
| Model | `models/axisLine.pt`、`models/legend.pt`、foreground 回退 checkpoint、instance router 回退、证据/连接 JSON 模型；PaddleOCR/Plottracer 为独立组件 | 模型缺失/失败时应降级或标记不可用 |
| Data | 本地 MatCurvs 运行配置与已验证样本；不访问或修改锁定 Holdout | 无外部下载 |
| Output | JSON/CSV/XLSX、overlay、曲线点数、坐标空间、置信度、降级原因 | 真实坐标必须来自标定；否则保留像素/归一化空间 |
| Trace | 每次工具尝试记录，`e2e_5` 历史 Trace ID 为 `trace_stage18_e2e_5_63fdd0f44a` | 证明可追溯，不证明数字科学正确 |
| Artifact | Studio 曲线结果卡下载 JSON/CSV/XLSX/overlay | 历史 Stage 18 曲线链有 6 个产物 |
| Human Review | `review_revision.py` 支持坐标映射、图例、峰位和曲线筛选修正 | 修正生成新版本，不覆盖父产物 |

当前边界：WP7 历史结果为 2 条曲线、`coordinate_space=real`、状态 `degraded_behavior`，主要原因是 `legend_binding_unconfirmed`。这是 WP8.3 拟重点补齐的 Partial 闭环。

## 4. D03 — Multi-source Materials Research

对应 WP7 历史 Demo：`demo_b_materials_evidence`；Stage 18 `e2e_2`、`e2e_3`、`e2e_4`、`e2e_6`、`e2e_7`。

| 环节 | 真实代码/工具 | 输入/输出 |
| --- | --- | --- |
| 输入 | 材料式/材料名、性质条件、实验曲线条件或综合科研问题 | 例如 `Si`、`TiO2`、`Li|S` |
| API | `/v1/chat` 或 `/v1/tools/run` | 创建 Job |
| Job | `worker.py` `_agent_chat` / `_tool_run` | 串行执行多工具计划 |
| Agent | `core.py` 规划、校验、证据核验 | 不同来源分开展示，不能静默合并 |
| MCP Server | `materials-structure`、`materials-property`、`materials-calc`、`materials-literature` | 实体解析、跨库查询、结构/文献证据 |
| 工具 | `parse_composition`、`resolve_material`、`query_materials_data`、`query_jarvis_material`、`query_starrydata2_curves`、`analyze_curve_file`、`search_literature` | 每个结果带 source、version、unit、warnings |
| Model | `models/band_gap_rf.pkl` 可选；聊天模型用于综合解释 | 性质预测必须标注成分模型限制 |
| Data | `materials_data_service/` 与 `data/external/registry/` | MP/JARVIS/Starrydata2 仅 `local_audit` 可读；production fail-closed |
| Output | 材料候选、性质矩阵、曲线摘要、文献证据和综合报告 | 计算型 DFT 与实验曲线分开；无依据字段标 unknown |
| Trace | 每个查询和模型调用独立 Trace ID，可构建 Trace Bundle | 历史 5 条材料链共同构成证据 |
| Artifact | CSV/JSON/报告文件；Starrydata2 曲线可转为带单位 CSV | WP7 历史链已验证 CSV 产物 |
| Human Review | 多物相候选、跨源冲突、质量低时进入 Review | 数据许可不足时拒绝生产访问，而非触发普通复核 |

当前边界：Materials Project 许可与生产授权未完成；Starrydata2 曲线权利不能自动扩展到论文图片或人工标注。

## 5. D04 — Experiment Assistance

对应 WP7 历史 Demo：`demo_c_electrochem_analysis` 与 `demo_d_review_boundary`。

| 环节 | 真实代码/工具 | 输入/输出 |
| --- | --- | --- |
| 输入 | 数字化 EIS/GCD 曲线（JSON/CSV）及电流、质量、时间、电压单位 | 缺失必要参数时不得猜测 |
| API | `/v1/chat`、`/v1/tools/run`、`/v1/reviews`、`/v1/reviews/{id}/decision` | 创建任务、查询/提交复核 |
| Job | `worker.py`、`job_store.py` | 恢复、取消、幂等和重试在临时 SQLite 历史验收 |
| Agent | `core.py`、`verification/result_gate.py` | 缺参时输出 `needs_review`/`insufficient_input` |
| MCP Server | `materials-calc`、`materials-eln` | 曲线计算与 ELN 写入 |
| 工具 | `analyze_curve_file`；ELN 使用 `record_experiment`、`get_experiment`、`search_experiments`、`record_approval` | EIS Nyquist 几何指标、GCD 容量/能量积分、实验记录 |
| 专业算法 | `agent/electrochem_metrics.py` | 无频率轴时只给几何 `Rs`/`Rct`；GCD 不自动区分充/放电支路 |
| Model | 确定性计算优先；聊天模型只做解释 | 不给分子/分母缺失的数值补猜值 |
| Data | 用户实验曲线 + 隔离 ELN SQLite | 不修改生产 ELN |
| Output | EIS/GCD 指标、假设、警告、`needs_review` 或计算结果 | 必须带单位、方法、参数和适用边界 |
| Trace | 工具调用、缺失参数和错误原因可追溯 | Trace 不替代实验原始数据 |
| Artifact | 分析 JSON、修订产物、训练清单（仅隔离场景） | 不可变 revision 保留父版本摘要 |
| Human Review | `/v1/reviews` → `/v1/reviews/{id}/decision` → `review_revision.materialize_review_corrections` | 支持 accept / request_changes / reject；修订不覆盖父产物 |

当前边界：WP7 的 ELN、Job 恢复、Review 与 Revision 都在临时或隔离 SQLite 和临时目录验证；没有对生产数据库或生产 ELN 做写入验收。

## 6. 四类 Demo 与 WP8 UI 的对应

| WP8 Demo | Studio 入口（现状） | 需要补齐 |
| --- | --- | --- |
| D01 Paper Research | 对话 / 批量文件 | 统一 Input → Plan → Tools → Evidence → Report 详情 |
| D02 Curve Digitization | 图谱分析 / 曲线计算 | 清晰展示图例绑定、曲线表、坐标空间、降级与修正 |
| D03 Multi-source Materials | MP 材料库 / 文献检索 | 单任务内分开展示 MP/JARVIS/Starrydata2 与权限状态 |
| D04 Experiment Assistance | 曲线计算 + 结果卡 Review | 独立 Experiment/Review 区、不可变 Revision 与 ELN 边界 |

## 7. 当前无法验证的链路条件

- 当前没有 Agent HTTP 服务监听，无法从浏览器访问上述 API。
- 当前 7 个 MCP stdio 进程存在，但没有证据证明所有外部依赖（MinerU、Docling、在线文献、RAG 模型）当前可用。
- 本轮不执行模型推理、GPU 完整性、Holdout 或生产 ELN 测试。
- WP8.2/WP8.4 必须在批准后启动受控服务或使用明确隔离的进程内测试环境，记录每次实际调用和产物 SHA-256。
