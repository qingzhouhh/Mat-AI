# Mat-AI Studio 各功能入口逻辑、工具与展示说明

更新日期：2026-12-20  
适用范围：Mat-AI Studio、材料 Agent、7 个 MCP Server / 41 个工具  
用途：项目介绍、科研人员培训、面试讲解和本地演示

---

## 1. 一句话架构

Mat-AI Studio 不是把所有问题都丢给大模型。它采用“**前端工作台 → REST/SSE
任务接口 → SQLite 队列与资源 Worker → Agent 确定性路由 / 有界 Planner →
MCP 工具 → 结构化证据与附件**”的分层链路。

```text
Browser / Studio
  └─ HTTP + SSE
      └─ FastAPI（agent/api.py）
          └─ SQLite Job Store（持久化任务、状态、事件）
              └─ Worker（model / vision / cpu / gpu 资源分类）
                  ├─ MaterialsAgent（确定性路由 + 必要时的 Qwen Planner）
                  ├─ paper_processor / worker handlers
                  └─ LazyTool → 7 个 MCP Server / 41 个工具
```

三个核心原则：

1. **确定性任务不交给 LLM 猜**：PDF 图注定位、曲线提取、XRD 计算、曲线计算、
   图表类型识别、文献 BM25 检索、公式解析都走固定代码路径。
2. **LLM 负责需要语言组织的部分**：开放问答、模糊意图规划、文献归纳、中文翻译
   和按需知识扩展；它不替代物理计算，也不是文献知识库。
3. **结果必须带边界**：坐标空间、标定质量分、数据来源、页码、降级原因和人工
   复核提示都随结果返回；没有真实坐标就不编造物理量。

---

## 2. 公共运行机制

### 2.1 前端与 API

页面文件是 `web/studio.html`，共享主题和富文本渲染在：

- `web/assets/mat-ai-theme.css`
- `web/assets/mat-ai-rich-text.js`
- `web/assets/mat-ai-research-readiness.js`

前端公共函数：

| 函数 | 作用 |
| --- | --- |
| `api(path, options)` | 统一封装 `fetch`、JSON 响应和错误信息 |
| `upload(file, archive)` | 上传单文件或 ZIP，返回服务器上的受控相对路径 |
| `streamJob(jobId, onProgress)` | 订阅 `/v1/jobs/{job_id}/events` SSE，实时更新进度 |
| `submitChat` | 提交 `/v1/chat`，创建 `agent.chat` 任务 |
| `submitBatch` | 提交 `/v1/chat/batch`，创建 `agent.batch` 任务 |
| `submitPaperBatch` | 提交 `/v1/papers/batch`，创建 `paper.batch` 任务 |
| `submitTool` | 提交 `/v1/tools/run`，创建 `tool.run` 任务 |
| `renderAnswerContent` | 把 Markdown 标题、标签、来源和指标渲染成语义化富文本 |

API 入口在 `agent/api.py`：

- `POST /v1/uploads`：保存图片、PDF、CSV/JSON，文件名随机化并做体积限制。
- `POST /v1/uploads/archive`：安全展开 ZIP，只接受 PDF/图片，最多 50 个成员。
- `POST /v1/chat`：`submit_chat`，调用 `route_request` 做无模型的资源路由。
- `POST /v1/chat/batch`：`submit_chat_batch`，批量对话/图片任务。
- `POST /v1/papers/batch`：`submit_paper_batch`，论文批处理。
- `POST /v1/tools/run`：`submit_tool_run`，工具实验室和业务页面的统一工具执行入口。
- `GET /v1/jobs/{job_id}/events`：SSE 事件流；`GET /v1/jobs/{job_id}/result` 取最终结果。
- `GET /v1/mcp/registry`：读取动态 MCP 工具清单和 JSON Schema，供工具实验室生成表单。
- `GET /v1/xrd/phases`：读取本地 CIF 物相目录及 Materials Project 可用状态。
- `GET /v1/cif/library`、`POST /v1/cif/upload`、`POST /v1/cif/{phase_id}/review`：本地 CIF 校验与人工复核。

### 2.2 Job Store、Worker 和 SSE

- `agent/job_store.py` 使用 SQLite 保存任务状态、`attempt_count`、心跳、进度和事件。
- `OPERATION_RESOURCES` 把任务分到 `model`、`vision`、`cpu`、`gpu` 资源类，避免
  OCR/图像任务阻塞纯文本任务。
- 交互对话优先级为 `200`，批处理为 `60`，让用户问答先获得资源。
- `agent/worker.py:execute_job` 根据 `JOB_POLICIES` 执行超时、总时限、取消和重试。
- `_fail_or_retry` 只在错误可重试、未超过 `max_attempts`、剩余总时限足够时重新入队；
  退避时间带随机抖动。
- SSE 由 `job_event_stream` 持续推送 `status`、`retry_scheduled`、`completed` 等事件，
  页面不需要高频轮询。

### 2.3 工具注册、MCP 与降级

权威清单位于 `deploy/mcp_registry.json`，`agent/tool_registry.py` 把它转换为
`LazyTool`。工具第一次真正被调用时才导入模块，减少冷启动。

传输模式由 `MATERIAL_AGENT_TOOL_TRANSPORT` 控制：

- `inprocess`：默认，直接调用 Python 函数；适合本机演示和低延迟。
- `mcp_http`：通过 Streamable HTTP 连接到常驻 MCP Server。
- `auto`：优先 HTTP，失败时按策略回退。写工具和共享 GPU 服务不会静默回退，
  防止同一副作用执行两次或重复占用显存。

重试策略由 `agent/tool_contracts.py:policy_for_tool` 生成：

- 普通计算与校验工具：`max_attempts=1`，错误即返回。
- 只读模型/检索/图像/文档工具：`max_attempts=2`，仅对 `model_failure` 重试。
- 写工具：默认不重试；只有显式标记幂等时才允许重试。
- 每次调用统一包装为 `ToolResultEnvelope`，包含 `status`、`source`、`caveat`、
  `error`、`confidence`、`review_required`、`attempts` 和 `duration_ms`。

7 个 MCP Server：

| MCP Server | 端口 | 工具数 | 代表能力 |
| --- | ---: | ---: | --- |
| `materials-literature` | 8106 | 2 | 本地 RAG、在线开放文献 |
| `materials-property` | 8107 | 3 | MP 筛选/档案、属性对比、模型预测 |
| `materials-structure` | 8108 | 3 | 化学式解析、材料解析、SMACT 电荷筛查 |
| `materials-calc` | 8103 | 13 | pymatgen XRD、曲线计算、OpenCV 图像、单位校验 |
| `materials-document` | 8104 | 10 | PDF 解析、图注、面板、论文工作流、配方草稿 |
| `matcurvs` | 8105 | 6 | 曲线提取、计数、模型/ID 分类 |
| `materials-eln` | 8109 | 4 | 实验记录、查询、人工审批 |

---

## 3. 入口一：对话

### 3.1 用户看到的入口

左侧“对话”页签，支持：

- 自由提问；
- 上传图片、PDF；
- `auto`（自动）、`deterministic`（仅确定性结果）、`knowledge`（按需知识扩展）；
- 结果卡片、工具折叠卡片、来源、曲线 overlay 和 CSV/XLSX/JSON 下载。

### 3.2 端到端调用链

```text
#chatSend.click
  → 可选 upload() → POST /v1/uploads
  → submitChat() → POST /v1/chat
  → agent/api.py:submit_chat()
  → agent/request_router.py:route_request()
  → JobCreate(operation="agent.chat")
  → worker.py:_agent_chat()
  → worker.py:_agent_prompt()
  → agent/core.py:MaterialsAgent.run()
  → 确定性分支或 Qwen Planner
  → GET /v1/jobs/{job_id}/events（SSE）
  → streamJob() → renderResult() / renderAnswerContent()
```

### 3.3 Agent 内部如何选择路线

`MaterialsAgent.run()` 的优先级不是“先问模型”，而是：

1. **附件路由**：`_detect_image_request`、`_detect_pdf_request` 识别上传路径。
2. **确定性图片路线**：先调 `detect_image_type`，再根据图片类型调
   `extract_curves`、`analyze_xrd_image` 或 `analyze_image`。
3. **确定性 PDF 路线**：`_paper_workflow_args` 根据关键词选择
   `process_paper` 的 `summary / figures / figure / full / recipe` 模式。
4. **确定性材料路线**：识别化学式后调用 `resolve_material` /
   `parse_composition`；需要价态时追加 `check_composition_feasibility`。
5. **Materials Project 语义路线**：`plan_materials_project_request` 识别单材料
   档案、筛选或对比，直接调用 `discover_materials` / `compare_materials`。
6. **文献与知识路线**：`search_literature` 获取本地证据；若本地无直接证据，
   按模式决定是明确拒答还是用 Qwen 通用知识补充。
7. **有界 JSON ReAct**：只有上述确定性路线不适用时，才让本地 Qwen 输出
   `{thought, tool, args}` JSON，最多执行有限步，并做重复调用去重和数值溯源校验。

### 3.4 具体函数、库与模型

| 层级 | 实现 |
| --- | --- |
| API | FastAPI、Pydantic、SQLite |
| Agent 主循环 | `agent/core.py:MaterialsAgent.run` |
| 模型抽象 | `ChatProvider` / `QwenProvider`（`agent/llm_provider.py`） |
| 本地模型服务 | `Qwen3-14B-Q4_K_M`，通过 llama-server 的 OpenAI 兼容接口 |
| 结果校验 | `MaterialsAgent._verify`：检查答案中的数值是否能从工具证据回溯 |
| 降级 | 模型不可用时保留确定性证据；无证据时明确说明能力边界，不伪造数值 |

### 3.5 适合怎么介绍

> “对话入口是统一研究助手，不是单纯聊天。系统先按附件和问题做确定性路由；
> 只有开放问题才交给 Qwen 规划或组织语言。每条回答保留工具证据、来源和数值校验，
> 所以能同时做问答、读图、读 PDF、查材料和查文献。”

---

## 4. 入口二：MP 材料库

### 4.1 一个导航入口，两个业务页签

左侧“MP 材料库”只有一个入口，内部切换：

- **筛选发现**：按元素、带隙、e-hull、形成能、稳定性等条件筛选。
- **材料档案**：按 `material_id` 或化学式查看单个材料的属性和来源。

候选中可勾选 2–10 条，调用 `compare_materials` 生成确定性性质矩阵。系统不生成
主观“综合分”，只列清楚差异和适用边界。这里没有单独的 8110 端口；Materials
Project 是 `materials-property` MCP 的内部 Provider。

### 4.2 端到端调用链

```text
筛选发现：collectDiscoveryArgs() → runMaterialDiscovery()
  → submitTool("discover_materials", args)
  → POST /v1/tools/run
  → worker.py:_tool_run()
  → LazyTool("materials-property:8107")
  → mcp_servers/property.py:discover_materials()
  → agent/materials_capabilities.py:discover_materials()
  → agent/materials_project.py:query_materials_project()
  → Materials Project REST v2
```

```text
材料档案：runMaterialArchive()
  → submitTool("discover_materials", {"material_id": ...})

多材料对比：runMaterialCompare()
  → submitTool("compare_materials", {"identifiers": [...]})
  → mcp_servers/property.py:compare_materials()
  → agent/materials_capabilities.py:compare_materials()
```

### 4.3 关键函数与库

- `agent/materials_project.py`：REST v2 请求、参数清洗、超时/重试、内存 TTL 缓存、
  统一字段归一化和 `cache_hit` 标记，使用 `requests`。
- `agent/materials_capabilities.py`：把底层查询包装成“档案/筛选/对比”能力，输出
  `decision_summary`、`criteria`、`provenance` 和 `tradeoffs`。
- `mcp_servers/property.py`：MCP 边界、统一 envelope；旧 `predict_property` 保留。
- `web/studio.html`：`buildMaterialTable`、`renderMaterialDiscovery`、
  `renderMaterialArchive`、`renderMaterialCompare`。

### 4.4 输出与边界

- 输出：`material_id`、化学式、带隙、`energy_above_hull`、形成能、稳定性、晶体
  系统、数据来源、API 版本、获取时间、缓存命中和对比矩阵。
- 缓存：默认内存缓存，带 TTL；不会把缓存命中伪装成实时网络请求。
- 边界：来自 DFT 汇总库，不等于实验测量，也不等于已经验证可合成；Materials
  Project 网络/密钥失败时明确报错，不静默改用其他数据源。

---

## 5. 入口三：批量文件

### 5.1 支持什么

- ZIP 或直接多选图片/PDF；
- 全部是 PDF 时进入论文批处理；
- 图片或混合文件时进入通用 Agent 批处理；
- 每个批次最多 20 个文件，超限会直接拒绝。

### 5.2 端到端调用链

```text
batchRun.click
  → uploadSelection(files)
  → upload(file, archive=true) → POST /v1/uploads 或 /v1/uploads/archive
  ├─ 全 PDF：submitPaperBatch() → POST /v1/papers/batch
  │    → worker.py:_paper_batch()
  │    → agent/paper_processor.py:process_paper()
  │    → materials-document MCP（PyMuPDF / 可选 Docling/MinerU）
  │    → 可选 matcurvs MCP
  └─ 混合：submitBatch() → POST /v1/chat/batch
       → worker.py:_agent_batch()
       → 每项复用 MaterialsAgent 的单文件确定性链路
```

### 5.3 论文批处理细节

- `_paper_batch` 用 `sha256_file` 对同一批次去重；同一论文只跑一次，后续项复用结果。
- `process_paper` 产出 `paper.json`、`paper.md`、`figure_catalog.json`、
  `review_queue.json`、逐图/曲线文件和 `paper_bundle.zip`。
- 批次汇总写入 `batch_summary.json` 和 `training_manifest.jsonl`，最后打包
  `paper_batch_bundle.zip`。
- 每个 item 返回中文短摘要、页数、图表数、曲线数、坐标空间、状态和下载文件。

### 5.4 通用批处理细节

- `_agent_batch` 逐项调用同一个 `MaterialsAgent`，避免不同文件走不同质量口径。
- 每项保留单独 `trace_id`、`research_readiness` 和 artifact。
- 可传 `resume_from_job_id`，根据文件 SHA、问题和模式恢复未完成批次。

---

## 6. 入口四：图谱分析

### 6.1 支持图型与路由

- 普通曲线图；
- XRD / Rietveld 模板图；
- Raman；
- XPS（含分峰/拟合图）；
- EIS、CV、GCD、充放电/循环、UV-Vis、FTIR；
- 显微图 / SEM 颗粒与纤维图。

### 6.2 端到端调用链

```text
imageRun.click
  → 上传图片 → submitBatch(message, items, answer_mode)
  → POST /v1/chat/batch
  → worker.py:_agent_batch()
  → MaterialsAgent.run()
  → detect_image_type（materials-calc:8103）
  → image_route_decision（显式声明与视觉检测冲突时阻止误路由）
  ├─ 曲线/谱图：extract_curves（matcurvs:8105）
  ├─ 简易 XRD 像素峰：analyze_xrd_image（materials-calc:8103）
  └─ 显微图：analyze_image（materials-calc:8103）
```

### 6.3 曲线提取内部做了什么

`mcp_servers/matcurvs_tool.py:extract_curves` 是项目最重的视觉工具，主要步骤：

1. 图像预处理、图框/坐标轴检测、可选 Axis YOLO + Persistent OCR 刻度识别。
2. 曲线计数：`count_chart_curves` / consensus / CV 信号辅助，必要时用户指定。
3. 曲线追踪：Plottracer 或本地 hybrid / `matcurvs_lite`，追踪颜色组和连续轨迹。
4. 图例/样品名绑定：OCR 文本、颜色原型、系列角色和置信度。
5. 坐标空间恢复：`real`、`x_real_y_pixel` 或 `pixel`；无数字刻度时绝不冒充真实 y。
6. 后续分析：`agent/chart_analyzer.py:analyze_chart` 调 `infer_chart_family`，
   再由 `agent/analyzers/registry.py:analyze_family_profile` 进入 XRD、Raman、XPS、
   EIS、GCD、CV、UV-Vis 或显微图专用分析器。
7. 峰检测、d-spacing、Miller 指数、Rietveld Sim/Exp/Difference 角色、Raman D/G、
   XPS 双重峰、EIS 几何比较等按图型条件输出。
8. 生成 overlay、`extraction.json`、逐曲线 CSV/XLSX 和统一质量分。

### 6.4 输出层级与配色

Agent 的 `_image_evidence_answer` 先得到完整科学证据，再由
`_structure_image_answer` 只做分组，不改写实验结论：

- `## 图谱结论`：图型、总体结论；
- `## 材料与图例`：谱图类型、图例、样品名绑定、参考谱；
- `## 曲线与峰位`：每条曲线的候选峰/主峰/肩峰；
- `## 指标与计算`：相对强度、D/G、间距、问题计算；
- `## 方法与证据`：抽取引擎、降级来源；
- `## 坐标与标定`：坐标空间、x/y 轴真实性与刻度；
- `## 可靠性与限制`：规则质量分、不可用于的物理量；
- `## 数据与下载`：JSON/CSV/XLSX、overlay。

前端 `MatAiRichText.render` 用 DOM 节点渲染（不使用 `innerHTML` 注入工具文本），
并为 section 分配语义色：结论绿色、材料蓝色、曲线/坐标紫色、条件橙色、方法青绿色、
风险红色、数据棕金色。`rich-level-2/3/4` 分别表示总标题、子标题和条目层级。

### 6.5 可靠性边界

- `x_real_y_pixel`：可报真实 x 峰位，但不能报绝对 y、容量或真实强度积分。
- `pixel` / `normalized`：只能看形状与相对趋势。
- XPS 峰高不是积分峰面积，价态比例需要基线扣除与分峰拟合。
- Rietveld 渲染图不能计算 Rwp/GOF 或相含量；Bragg 近似 d 间距不是物相鉴定。

---

## 7. 入口五：XRD 模拟

### 7.1 两个功能

1. **理想 XRD 峰位与峰强计算**：默认使用本地已验证 CIF；用户显式选择时才从
   Materials Project 获取指定 `material_id` 结构。
2. **本地物相候选匹配**：把观测 2θ 峰与本地 CIF 参考谱做容差匹配。

### 7.2 端到端调用链

```text
进入 XRD 页
  → loadXrdCatalog() → GET /v1/xrd/phases
  → agent/xrd_phase_db.py 读取本地 CIF 目录
  → 预加载 Z（原子序数）/结构参数

xrdRun.click
  → submitTool("predict_xrd_peaks", args)
  → POST /v1/tools/run → worker.py:_tool_run()
  → materials-calc:8103:predict_xrd_peaks()
  → agent/xrd_phase_db.py 加载/校验结构
  → pymatgen XRDCalculator(wavelength="CuKa")
  → renderXrdChart() 画 SVG 棒状谱
  → renderXrdResult() 展示晶胞、空间群、峰表、来源
```

```text
phaseMatchRun.click
  → submitTool("match_xrd_phases", {"observed_peaks": [...]})
  → mcp_servers/materials_calc.py:match_xrd_phases()
  → agent/xrd_phase_match.py:match_local_xrd_phases()
  → pymatgen 计算候选参考峰 + 峰位残差排序
```

### 7.3 库与边界

- 库：`pymatgen.analysis.diffraction.xrd.XRDCalculator`、`pymatgen.core.Structure`、
  `SpacegroupAnalyzer`。
- 输出：`canonical_formula`、`phase`、晶胞 a/b/c/α/β/γ、空间群、体积、密度、
  波长、2θ 范围、每个峰的 2θ、d 间距、相对强度、hkl、多重度和来源校验值。
- 当前本地 CIF 库较小，结果是“候选证据”，不是自动实验物相鉴定结论。
- 理想粉末谱不包含织构、应变、择优取向、仪器展宽、非晶相和固溶体变化，不能
  代替实测谱或 Rietveld 精修。

---

## 8. 入口六：文献检索

### 8.1 本地检索和在线检索的边界

- 默认 `search_literature` 只查本地静态文献索引，返回片段、来源文件和实体核对。
- `search_online_literature` 是独立显式工具，按 Provider 隔离访问 OpenAlex、Crossref、
  arXiv、Europe PMC；它不会被普通对话自动伪装成本地库结果。
- Qwen3-14B 是生成模型，不是语料库；没有检索证据时，系统会明确说明是通用知识。

### 8.2 端到端调用链

```text
literatureRun.click / litSynthesize.click
  → submitTool("search_literature", {"query": ..., "top_k": ...})
  → POST /v1/tools/run → worker.py:_tool_run()
  → materials-literature:8106:search_literature()
  → agent/retriever.py:search()                    # BM25 粗排
  → agent/semantic_retrieval.py:hybrid_search()    # 可选 dense + RRF + reranker
  → agent/literature_metadata.py:enrich_result_metadata()
  → agent/entity_grounding.py:ground_results()
  → 返回 results + meta + caveat + degradation_reasons
```

### 8.3 RAG 细节

- `agent/retriever.py`：`tokenize`、`build_index`、`score`、`search` 实现 BM25。
- `agent/semantic_retrieval.py`：
  - `Qwen3Embedder`：Qwen3-Embedding；
  - `DenseIndex`：向量召回；
  - `reciprocal_rank_fusion`：融合 BM25 与 dense 排名；
  - `BGEReranker`：对候选重排。
- 当 GPU/模型/索引不可用或检索队列超时时，返回 `retrieval_mode=bm25_only`、
  `dense_executed=false`、`reranker_executed=false` 和明确降级原因。
- `entity_grounding` 会检查人物、机构、材料名和化学式是否真的出现在证据中；仅
  语义相近但不含实体的片段会被过滤，避免“张冠李戴”。
- 前端文献页只展示检索卡片；需要综合解释时，`litSynthesize` 把问题带入对话页的
  `knowledge` 模式，由 Agent 归纳并保留引用。

---

## 9. 入口七：曲线计算

### 9.1 输入与任务

输入是已经数字化的 JSON/CSV，不是原始仪器 `.raw`/`.spc`。任务包括：

- `summary`：范围、面积、摘要；
- `peaks`：候选峰；
- `y_at_x`：指定 x 的插值 y；
- `argmax_in_range`：区间最大值位置；
- `fwhm_main_peak`：主峰 FWHM；
- `raman_id_ig_ratio`：Raman D/G；
- `eis_high_freq_intercept` / `eis_metrics`：EIS 截距与几何指标；
- `stacked_intensity_offset`：堆叠曲线基线偏移；
- `peak_ratio`：两个区间峰强比；
- 以及 `scherrer_size`、`gcd_metrics`、`xps_peaks`、`xps_deconvolution` 等。

### 9.2 端到端调用链

```text
expRun.click
  → upload(file) → POST /v1/uploads
  → expFields(task) 动态生成参数
  → submitTool("analyze_curve_file", args)
  → POST /v1/tools/run → worker.py:_tool_run()
  → materials-calc:8103:analyze_curve_file()
  → _load_curve_series() 识别 CSV/JSON/L1 schema 和 coordinate_space
  → numpy 插值 / scipy.signal.find_peaks / 峰拟合
  → ToolResultEnvelope(result, source="numpy/scipy", caveat=...)
```

### 9.3 约束

- 文件必须显式说明坐标空间；`pixel` 或 `normalized` 不允许静默当作 `real`。
- 物理峰位、FWHM、EIS 截距、Scherrer 粒径等要求真实横纵坐标；不满足时返回
  明确错误而不是给出看似精确的数值。
- `peak_ratio` 默认按峰高，也可选择面积；不同模式不能混用。
- 输出包含输入参数、所选曲线、结果、单位、公式/假设和适用边界。

---

## 10. 入口八：工具实验室

### 10.1 作用

工具实验室是 41 个 MCP 工具的统一调试台，用于演示和验收：

- 左侧按 MCP Server 分组；
- 搜索工具名、类别和描述；
- 根据 `input_schema` 自动生成文本、数值、布尔、枚举、JSON 和文件上传表单；
- 运行结果展示完整结构化 JSON，便于检查 envelope、降级原因和 trace。

### 10.2 端到端调用链

```text
进入工具页
  → loadRegistry() → GET /v1/mcp/registry
  → api.py:mcp_registry() → build_runtime_registry()
  → deploy/mcp_registry.json + MCP list_tools 动态 Schema
  → selectTool() 生成表单

toolRun.click
  → 文件字段先 upload()
  → submitTool(tool.name, args) → POST /v1/tools/run
  → worker.py:_tool_run()
  → 路径白名单校验（当前用户目录或 data/documents）
  → LazyTool → inprocess / mcp_http / auto
  → 返回统一 ToolResultEnvelope
```

### 10.3 安全与治理

- `_tool_run` 删除用户传入的 `output_dir`，防止任意写目录。
- 所有 `_file/_path/file/manifest` 参数通过 `resolve_within_root` 限制在用户上传目录
  或 `data/documents`，不允许读取任意服务器文件。
- 服务端 `scripts/run_mcp_http.py` 使用 Streamable HTTP、`X-API-Key` 中间件和限流；
  限流只统计 `tools/call`，不会误伤 `initialize`/`list_tools`。
- 工具输出统一经过 `sanitize_value` 脱敏，API Key 不进入 trace 或 artifact。

---

## 11. PDF 为什么失败，以及现在是怎么处理的

### 11.1 已定位的真实故障

触发文件是一篇 97 页论文。真实异常链：

```text
process_paper
  → process_pdf_document_figures
  → find_pdf_figures
  → _segment_figure_panels
  → _whitespace_panel_boxes
  → _expand_boxes_to_expected
  → _split_box_grid
  → _cut_positions
  → IndexError: list index out of range
```

根因不是 LLM，而是复合图切分边界条件：相邻切割窗口可能选中同一个低墨水位置，
`dict.fromkeys` 去重后切割点数量减少，而 `_split_box_grid` 仍按固定的 `col + 1`
下标访问 `x_cuts`，于是越界。外层早期又把异常包装成笼统的 `parse_or_analyze`，
所以用户只看到“PDF 图表工作流失败：None”，看不到真正阶段。

### 11.2 修复方式

- `_cut_positions`：碰撞时补充最近的未使用等距位置；极窄图返回空列表。
- `_split_box_grid`：先检查 `x_cuts` / `y_cuts` 数量；不足时返回整图 `[box]`，不越界。
- `find_pdf_figures`：面板切分异常时保留整图并标记
  `panel_segmentation_failed_keep_figure`；单个 panel 分类失败只降级该 panel。
- `paper_processor.process_paper`：保留真实失败阶段（`pdf_parse`、`figure_locate`、
  `figure_workflow`、`single_figure_workflow`）和异常类。
- `_pdf_evidence_answer`：优先显示 `detail` 和 `stage`，不再只显示错误码或 `None`。

### 11.3 修复验证

对上述 97 页 PDF 以 `summary` 模式重跑：

- 状态：`ok`；
- 耗时：约 9.5 秒；
- 定位到 5 个 Figure；
- 不再出现 `IndexError`；
- 生成 `paper.json`、`paper.md`、`paper_bundle.zip`；
- 中英标题、压缩摘要、材料术语、CsPbBr3/CsPb2Br5 和带页码条件均生成。

### 11.4 其他可能的 PDF 失败类型

1. PDF 无文本层或扫描质量差：`document.json` 标记 `ocr_recommended`，结果进入
   `needs_review`，不会假装全文可靠。
2. 官方 MinerU / subfigure YOLO / Mask2Former 权重或 GPU 不可用：自动走
   PyMuPDF + OpenCV 降级链路，并在结果中保留 `degraded` 和 `capability_boundary`。
3. 图表工作流超时或 GPU 队列拥塞：由 job 超时/资源队列处理，返回明确错误码；
   不会把空结果当成成功。
4. 复合图切分异常：现在降级为整图，不再让整篇论文失败。
5. 文档不是 PDF、路径不存在、PDF 损坏：在入口参数校验阶段拒绝或返回
   `pdf_not_found` / `pdf_parse_failed`。

---

## 12. PDF 输出的中英双语与分层结构

### 12.1 生成层

`agent/paper_brief.py:build_paper_brief` 从标题、摘要、章节摘录、图注和页面文本
确定性抽取：

- 标题中英对照；
- 压缩英文摘要和中文结构化速览；
- 最多 4 条关键结论（英文依据 + 可选中文译述）；
- 化学式、元素中英文名、材料类型；
- 实验条件与量化信息（类别、数值、单位、页码、原文片段）；
- 方法与表征列表。

自动模式下，`MaterialsAgent._translate_paper_brief` 只把有限标题、摘要、结论和
结构化事实发送给本地 Qwen，要求输出严格 JSON，并禁止补原文没有的材料、数字或
机理。`deterministic` 模式不调用模型，保留确定性的中文速览和英文原文核对。

### 12.2 展示层

单篇 PDF 的回答固定按以下顺序：

```text
## 论文概览
## 一句话结论
## 关键结论（中英对照）
## 材料与元素
## 实验条件与量化信息
## 方法与表征
## 图表与曲线
## 可靠性与限制
```

`paper.md` 使用相同结构，并追加原始英文摘要、原始要点、图表目录和可靠性表；
`paper.json` 保存完整 `paper_brief`、阶段状态、artifact 路径和复核项。

Studio 的 `MatAiRichText.render` 会：

- 把 `##/###/####` 渲染为 `rich-level-2/3/4`；
- 把“中文/English/材料/元素/温度/方法/限制”等标签映射到不同语义色；
- 把 `[来源: ...]` 渲染为轻量来源徽章；
- 把峰位、质量分、坐标标定置信度等数值强调显示；
- 全部使用 `textContent` 构建节点，避免工具文本注入 HTML。

---

## 13. 本地演示建议顺序

1. **架构总览**：7 MCP / 41 tools、REST + SSE、资源分类 Worker。
2. **对话页**：先问“NaCl 的摩尔质量是多少？”展示确定性公式工具；再问开放材料问题
   展示 Qwen + 本地文献 + 通用知识边界。
3. **图谱分析页**：上传 XRD/XPS/Raman 图，展示曲线卡片、峰位、坐标空间、质量分、
   overlay 和 CSV/XLSX。
4. **PDF 入口**：上传论文，展示中英标题、压缩摘要、材料与元素、实验条件表、
   图表目录和 ZIP。
5. **MP 材料库**：筛一个带隙区间，再选 2–3 条对比。
6. **XRD 模拟**：选择本地 CIF 生成峰表；演示 MP `material_id` 可选源。
7. **文献检索**：展示 BM25/hybrid 的 `meta`，说明 dense/reranker 的真实执行状态。
8. **曲线计算**：上传 MatCurvs 导出的 CSV，计算 Raman I_D/I_G 或 EIS 截距。
9. **工具实验室**：任选 `parse_composition`、`detect_image_type` 或
   `predict_xrd_peaks` 展示统一 envelope、超时、重试和 trace。

---

## 14. 常见问题口径

**问：为什么不用一个大模型直接回答所有问题？**  
答：图谱坐标、XRD 峰位、PDF 图注定位和曲线计算是可确定复现的任务，交固定代码更
准确、更快、也更容易审计。大模型负责规划、归纳和表达，不负责编造物理量。

**问：官方权重不可用是什么意思？**  
答：MatCurvs 官方发布的 MinerU/subfigure-YOLO/分割与曲线权重可能未安装或 GPU
不可用。项目保留了本地 hybrid / Plottracer / OpenCV 替代引擎，并明确标出降级来源，
而不是假装运行了官方完整链路。

**问：为什么 PDF 输出以前全是英文？**  
答：旧版只拼接了抽取出的英文标题、摘要和结论；现在先做确定性中文速览和结构化
事实抽取，再在自动模式下用本地 Qwen 做源文约束翻译，同时保留英文原文核对。

**问：为什么有的图谱只有 `x_real_y_pixel`？**  
答：x 轴刻度 OCR 和标定成功，y 轴没有可核验数字刻度。此时可以报真实峰位，但不能
报绝对强度、容量或跨曲线峰高比较。

**问：为什么 PDF 有时仍进入 `needs_review`？**  
答：论文可能没有文本层、OCR 不可用、图注缺失，或曲线只有像素坐标。系统保留结果，
但把“能看什么、不能算什么”写清楚，等待人工复核。

---

## 15. 验收命令

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python

$PY -m py_compile agent/core.py agent/paper_brief.py agent/paper_processor.py \
  agent/worker.py mcp_servers/document_tool.py

$PY -m pytest -q agent/tests/test_paper_processor.py \
  agent/tests/test_tool_contracts.py agent/tests/test_ui_theme.py

scripts/local_stack.sh restart local
curl -fsS http://127.0.0.1:8090/ready
```

