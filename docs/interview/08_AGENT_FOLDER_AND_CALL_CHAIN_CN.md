# Mat-AI Agent 逐文件夹逻辑与全调用链说明（2026-12-22 当前版）

> 文档定位：这是一份“照着目录读代码、顺着请求看链路”的说明。先看大模块，再拆文件夹，再拆脚本和函数。所有结论以 2026-12-22 当前运行态为准。
> 关键口径：7 个 MCP Server、41 个工具、4 个资源 Worker、双入口部署（8090 本机无 Key，8091 强制 API Key）、仓库全量回归 755 passed、5 warnings、21 subtests passed，`agent/tests` 为 624 passed、4 warnings。548、563、533、708、727、738 都是更早快照；文档索引已同步到当前口径。

---

## 1. 先看全局：一句话和五条线

一句话：用户从 Studio、Chat、CLI、Codex 或任意 REST 客户端提交请求，FastAPI 先把请求落成 SQLite 里的持久化 job，再由 4 个按资源分类的 Worker 领取执行。Agent 先走确定性路由，只有需要规划和语言组织时才调用本地 Qwen，具体计算交给 7 个 MCP Server 的 41 个确定性工具或专用模型。结果统一包成 ToolResultEnvelope，点集进 artifact，调用过程进 trace，低置信或降级结果进 review 队列，浏览器通过 SSE 看进度和最终结果。

```text
Browser / Studio / CLI / Codex / REST
        |
        | HTTP + API Key，长任务用 SSE
        v
FastAPI（agent/api.py，8090 local / 8091 auth）
        |
        | 轻量 request_router：只做资源分类，不打开文件，不调模型
        v
SQLite Job Store（agent/job_store.py）
        |
        | 四个 Worker 按 cpu / model / vision / gpu 轮询领取
        v
Worker（agent/worker.py）
        |
        |-- 直连 handler：PDF、MatCurvs、训练、维护等
        |-- PersistentAgentService（Unix socket 常驻 Agent 子进程）
                |
                v
        MaterialsAgent（agent/core.py）
          |-- 确定性早退路由（能直接判断就不调 LLM）
          |-- 有界 Planner（最多 3 轮，Qwen3-14B）
          |-- LazyTool -> MCP Registry -> 7 个 MCP Server / 41 工具
          v
        ToolResultEnvelope
          |-- 真实结果 / 降级结果
          |-- artifact（大文件、曲线点集、overlay、CSV/XLSX、ZIP）
          |-- trace（每次工具尝试）
          |-- review（人工复核）
          v
        SSE / result JSON / 下载链接
```

必须同时看懂五条线：

1. **控制流**：API 提交 -> SQLite 入队 -> Worker 领取 -> Handler / Agent -> 工具 -> 结果回写。
2. **数据流**：上传文件保存到 data/uploads/<user_id>/ -> 工具读取 -> 输出写入 data/outputs 或 data/artifacts -> 最终结果只保留引用和摘要。
3. **模型流**：文字规划走 Qwen3-14B -> 检索走 BM25 + Qwen3-Embedding + RRF + BGE reranker -> 视觉计数/分类走 Qwen-VL -> 曲线前景走本地 trained foreground -> 工具计算走 pymatgen / ASE / SMACT / Pint / OpenCV / NumPy / SciPy / PyMuPDF。
4. **证据与审计流**：每个工具返回统一 envelope，状态、来源、降级原因、坐标空间、置信度、是否需复核都保留；大结果进 artifact；工具尝试进 trace；人工修正进不可变 revision。
5. **失败与降级流**：错误先分类，再决定重试、切换工具、降级为确定性算法，还是直接失败。降级不是静默成功，而是 status=degraded 加明确 fallback 和 caveat。

### 1.1 规则、LLM、VLM、专用模型各自负责什么

| 类型 | 典型模块 | 负责什么 | 不负责什么 |
| --- | --- | --- | --- |
| 确定性规则 | request_router、job_store、tool_contracts、OCR 刻度门禁、坐标标定、PDF panel 门禁、analyzer 契约 | 路由、排队、校验、计算、降级、质量门禁 | 不做开放式语言发挥 |
| 文本 LLM | agent/core.py + agent/llm_provider.py，Qwen3-14B | 模糊意图规划、工具选择、文献归纳、答案组织、按需知识解释 | 不计算摩尔质量、峰位、坐标、物相、容量，不编造数值 |
| 视觉 VLM | matcurvs_patch/vision_compat.py + mcp_servers/matcurvs_tool.py，Qwen2.5-VL-7B / Qwen3-VL-4B | 曲线条数计数、图型分类、双模型共识 | 不输出物理坐标，不替代轨迹提取 |
| 专用小模型 | foreground、instance router、connection scorer、centerline/embedding 实验分支 | 前景分割、候选路由、连接打分 | 不负责科学结论，未过 gate 的分支不默认上线 |
| 科学计算库 | pymatgen、ASE、SMACT、Pint、OpenCV、NumPy、SciPy、PyMuPDF | 组成、电荷、XRD、曲线分析、图像处理、PDF 解析 | 不做主观解释，不编造缺失输入 |

---

## 2. 大模块分层

| 层 | 目录/文件 | 职责 | 面试时怎么讲 |
| --- | --- | --- | --- |
| 接入层 | web/、agent/api.py | 页面、REST、SSE、上传、鉴权、任务查询、下载 | 用户只和 HTTP 打交道，长任务不阻塞连接 |
| 路由与排队层 | agent/request_router.py、agent/job_store.py | 资源分类、优先级、幂等、状态机、claim、心跳、重试、取消 | SQLite 是持久化队列，不是内存 asyncio.Queue |
| 执行层 | agent/worker.py、agent/agent_service.py | 4 类 Worker、子进程隔离、超时、取消、artifact、结果压缩 | 任务可恢复，父 Worker 不被长任务卡死 |
| Agent 编排层 | agent/core.py、agent/llm_provider.py、agent/tool_registry.py、agent/tool_contracts.py | 确定性早退、Planner、ReAct、LazyTool、统一 envelope、策略 | 规则优先，LLM 按需，工具只从 Registry 来 |
| 工具层 | mcp_servers/ | 7 个 MCP Server、41 个工具、统一 MCP 协议和 HTTP 入口 | 每个 Server 是独立进程，工具可按 inprocess 或 MCP HTTP 调用 |
| 领域算法层 | matcurvs_patch/、agent/analyzers/、agent/xps_analysis.py 等 | 曲线提取、计数、标定、图型分析、科学契约 | 算法细节和科学边界集中在这里 |
| 模型与训练层 | scripts/、training_runs/、data/model_datasets/、data/models/ | 数据集、训练、评测、checkpoint、轻量模型导出 | 训练可复现，负结果保留，未过 gate 不上线 |
| 数据与证据层 | data/、eval/、docs/ | 上传、输出、artifact、trace、review、评测报告、文档 | 原始资产不覆盖，修正走 revision |
| 部署与运维层 | deploy/、scripts/local_stack.sh、scripts/run_mcp_http.py | 双入口、4 Worker、7 MCP、健康检查、分享链接 | 本机是单机 SQLite 方案，多机迁移只是骨架 |

---

## 3. 从输入到输出的真实链路

### 3.1 链路 A：普通文字问答，例如“NaCl 是什么”

1. 浏览器/CLI 调 `POST /v1/chat`，带上 `message`、`answer_mode`、`session_id`。
2. `agent/api.py::submit_chat` 调 `agent/request_router.py::route_request`。这一步只看后缀、关键词和 answer_mode，不打开附件、不调模型。纯文字默认为 `model_chat`，资源类 `model`，优先级 200。
3. `agent/job_store.py::create_job` 写 SQLite，状态 `queued`，记录 `request_id`、`user_id`、`operation=agent.chat`、`input_json`、优先级、最大尝试次数和总时限。
4. `agent-worker-model` 调 `claim_next_job`，用 `BEGIN IMMEDIATE` 原子领取，状态变 `running`，`attempt_count` 加 1。
5. `agent/worker.py::execute_job` 进入 `_agent_chat`，通过 `PersistentAgentService.request` 把请求发给常驻 Agent 子进程。父 Worker 继续每 2 秒写心跳，每 250 毫秒看取消标记。
6. 子进程里 `agent/core.py::MaterialsAgent.run` 先做确定性早退判断。“NaCl 是什么”能命中材料实体先验，直接走 `resolve_material` 或确定性成分解析，不必先调 Planner。
7. 如果问题需要工具，Planner 只输出 JSON：`thought`、`tool`、`args`。Agent 用 `LazyTool` 调工具，经 MCP HTTP 或进程内调用，拿到统一 `ToolResultEnvelope`。
8. 需要语言解释时，按场景选 temperature（例如 `general_knowledge=0.35` 或 `literature_answer=0.15`），让 Qwen3-14B 只基于工具证据组织答案。
9. `agent/core.py` 做答案验证和来源绑定，返回 `answer`、`evidence`、`trace_id`、`artifact_refs`。
10. Worker 把大点集压缩出最终结果，完整点集留在 artifact；写 job 终态，SSE 推 `status` -> `result` -> `done`。

### 3.2 链路 B：文献/知识库问题

1. `answer_mode=knowledge` 或问题出现“原理、为什么、解释、文献、知识库”等词，`route_request` 会标成需要模型的路径。
2. `MaterialsAgent` 可能先直接走检索，而不是先让 Planner 猜工具。检索链是：本地 BM25 30 条 -> Qwen3-Embedding dense 30 条 -> RRF 融合 20 条 -> BGE reranker -> 元数据补全 -> 实体 grounding。
3. 实体 grounding 覆盖人名、团队、机构、化学式、材料名、引号实体和谱图标签。实体不在本地库时，返回 `entity_not_in_local_corpus`，不允许用语义近邻硬顶替。
4. 检索证据足够时直接进入答案合成，不再多调一次 Planner；证据不足或问题模糊时，Planner 才介入选择 `search_literature`、`search_online_literature` 或其他工具。
5. 线上检索 `search_online_literature` 是显式能力，来源包括 OpenAlex、Crossref、arXiv、Europe PMC，每个 provider 独立隔离，返回来源和时效信息，不覆盖本地检索口径。
6. 实际走了 BM25、dense 还是降级到纯 BM25，以每条 `search_literature` 结果的 `meta` 为准，不能只看配置文件就宣称走了全链路。

### 3.3 链路 C：图片/图谱分析

1. 前端先 `POST /v1/uploads` 保存图片，返回受控相对路径；再 `POST /v1/chat/batch` 或 `POST /v1/chat` 提交。
2. `route_request` 看到图片后缀，默认判断 `deterministic_image`，资源类 `vision`，优先级 60。如果用户明确要知识扩展，则切到 `model`。
3. `agent-worker-vision` 领取，进入 `_agent_batch` 或 `_agent_chat`。
4. `MaterialsAgent` 先调 `materials-calc:8103` 的 `detect_image_type` 判断图型，再决定：
   - 曲线/谱图：`matcurvs:8105` 的 `extract_curves`；
   - 简易 XRD 像素峰：`analyze_xrd_image`；
   - 显微图：`analyze_image`。
5. `extract_curves` 是项目最重的编排入口，内部顺序是：
   - 图片存在性检查；
   - 语义预判：图型、图例、OCR 刻度；
   - Rietveld 模板专项检测；
   - 曲线数 K 解析：显式 K、缓存、Qwen-VL、CV 信号、consensus；
   - 轨迹缓存查询：key 包含图片 SHA、K、checkpoint、提取配置、SEMANTIC_VERSION、CALIBRATION_VERSION、源码指纹；
   - 满足条件时先走 lite 快路径；
   - 否则 Plottracer 自动轴提取 -> trained foreground -> lite 兜底 -> 必要时 OpenCV 像素峰降级；
   - 图例/样品名/图型角色绑定；
   - x/y 轴标定，明确输出 `real`、`x_real_y_pixel` 或 `pixel`；
   - 峰检测、线段/角色分析、科研契约、overlay、CSV/XLSX/JSON 导出。
6. 曲线结果交给 `agent/chart_analyzer.py::analyze_chart`，按图型进入 `agent/analyzers/` 的 XRD、Raman、XPS、EIS、GCD、CV、UV-Vis、Micrograph 专用分析器，统一追加 `family_analysis`。
7. 结果回传 Agent。`_image_evidence_answer` 先生成科学证据，再由 `_structure_image_answer` 只做分组，不改写数值和结论。
8. 大点集写 artifact，overlay/CSV/XLSX 注册 artifact；低置信、缺轴、标签未绑定等写入 review 队列。

### 3.4 链路 D：PDF/论文工作流

1. `POST /v1/uploads` 上传 PDF，或 `POST /v1/papers/process`、`POST /v1/papers/batch` 直接提交。
2. 论文统一入口是 `process_paper`，兼容入口是 `process_pdf_document_figures` 和 `process_pdf_chart_workflow`。它们都在 `mcp_servers/document_tool.py`，编排逻辑在 `agent/paper_processor.py` 和 `agent/paper_brief.py`。
3. 解析优先 PyMuPDF；显式选 Docling 且失败时回退 PyMuPDF，并把 fallback 原因写入 manifest。MinerU 只在显式选择时使用。
4. `find_pdf_figures` 绑定 Figure caption、页码、渲染图和 panel 候选。
5. `panel_segmentation` 走 `axis_instance_graph_v1`：检测独立坐标框，排除外层容器框和贯穿网格子框，保留示意图内嵌小图，对左右/上下 panel 用中点切分，并输出 `selected_source`、候选数、YOLO 框数、whitespace 框数等诊断。
6. `extract_pdf_figure_curves` 先过定量轴门禁：没有数值刻度的示意图输出 `status=not_chart`、`n_curves=0`，不生成 CSV/XLSX/overlay，原始候选放在 `gate_raw_curves` 审计。
7. 真正的定量 panel 进入 `extract_curves`，再走 OCR 标定、图例绑定、峰分析和 artifact 导出。
8. 配方链路由 `extract_pdf_recipe` 负责：PyMuPDF 文本 + 规则优先 + pymatgen 校验，先给 `eln_record_preview` 草稿，不自动写 ELN。只有人明确调用 `record_experiment` 才落库。
9. 最后生成 `paper.json`、`paper.md`、`document.json`、`figure_catalog.json`、panel/overlay、CSV/XLSX、`recipe_draft.json`、`review_queue.json`、`workflow_summary.json` 和 `paper_bundle.zip`。

### 3.5 链路 E：XRD 模拟、物相匹配与材料属性

1. XRD 模拟：`predict_xrd_peaks` 先查本地已审核 CIF 库。默认不联网；只有显式给 `material_id` 才从 Materials Project 取指定结构。计算用 pymatgen `XRDCalculator`，输出晶胞、空间群、密度、峰位、d 值、HKL、多重度和 CSV/SVG。
2. 物相匹配：`match_xrd_phases` 只对本地已审核 CIF 和人工上传并批准的结构做排序。候选用位置残差和覆盖度打分，返回 provenance、残差和歧义边界。没有候选项说明本地库有限，不说明样品里没有某物相。
3. 材料属性：`materials-property:8107` 有 `predict_property`、`discover_materials`、`compare_materials`。`predict_property` 没有训练模型时明确返回 `not_trained`，不硬编数值。Materials Project 是内部 provider，没有单独的 Materials Project MCP Server，也没有 8110 端口。
4. 组成与电荷：`resolve_material`、`parse_composition`、`analyze_structure`、`validate_charge`、`check_composition_feasibility`。SMACT 是电荷/价态可行性筛查，不是热力学稳定或可合成性预测。

### 3.6 链路 F：工具实验室、ELN 与人工复核

1. 工具实验室从 `GET /v1/mcp/registry` 读取 41 个工具的 schema 和 policy，提交 `POST /v1/tools/run`，生成 `tool.run` job。
2. Worker 的 `_tool_run` 用 `LazyTool` 调指定工具，不经过 Planner，不调用 LLM。
3. ELN 写操作 `record_experiment`、`record_approval` 支持 `idempotency_key`。相同 key + 相同 payload 返回已有记录；相同 key + 不同 payload 返回 `idempotency_conflict`。
4. 复核队列接口是 `GET /v1/reviews`、`POST /v1/reviews/{review_id}`。允许的修正字段是 `axis_mapping`、`legend_bindings`、`enabled_curves`、`peaks`、`family`、`material_context`、`notes`。
5. 修正不会覆盖原 artifact，而是由 `agent/review_revision.py` 生成不可变 revision，记录 parent SHA、correction SHA、`training_record.json`、`training_manifest.jsonl`。
6. research readiness 是四级确定性分流：`usable_with_limits`、`needs_review`、`trend_only`、`insufficient_input`。它不是概率分数，也不是科研结论的自动担保。

---

## 4. 逐文件夹、逐脚本拆解

### 4.1 web/：只负责展示，不承担业务逻辑

| 文件 | 逻辑 |
| --- | --- |
| `web/studio.html` | 总工作台，包含对话、PDF 分析、图谱分析、XRD 模拟、文献检索、曲线计算、工具实验室、ELN/复核等入口 |
| `web/chat.html` | 对话页，支持文本、图片、PDF、会话历史和答案模式 |
| `web/tool_registry.html` | 41 个工具与 schema 的可视化与调用页 |
| `web/demo.html` | 演示与运维页 |
| `web/assets/mat-ai-theme.css` | 统一主题 |
| `web/assets/mat-ai-rich-text.js` | 将 Markdown/证据渲染成语义化富文本，用 DOM 节点而不是 innerHTML 注入工具文本 |
| `web/assets/mat-ai-research-readiness.js` | 展示科研可用性等级、复核提示和边界 |
| `web/assets/mat-ai-access-bootstrap.js` | 分享链接时从 URL fragment 读取 access_token，写入 localStorage，并立即从地址栏移除 fragment |

前端链路：`api()` 封装 fetch，`upload()` 上传，`streamJob()` 订阅 SSE，`submitChat` / `submitBatch` / `submitPaperBatch` / `submitTool` 提交任务，`renderAnswerContent` 渲染答案。轮询不是主路径，长任务通过 SSE 更新。

### 4.2 agent/：Agent 运行时核心

#### `agent/api.py`

入口与边界层，主要做这些事：

- `require_api_key` middleware：公开路径白名单，其他路径校验 API Key/Bearer；写入 `X-Request-ID`；把 SQLite 暂时不可用映射为可重试 503，把未知异常收敛为 500 且不泄漏 traceback。
- `POST /v1/uploads`：只接收 PDF、图片、JSON、CSV，按 user 隔离随机文件名，默认上限 256 MiB。
- `POST /v1/uploads/archive`：安全展开 ZIP，最多 50 个成员，只接受 PDF/图片，限制解压大小。
- `POST /v1/chat`：调 `route_request`，创建 `agent.chat`，交互优先级 200。
- `POST /v1/chat/batch`：调 `route_batch`，创建 `agent.batch`，优先级 60，最多 20 项。
- `POST /v1/papers/process` / `POST /v1/papers/batch`：论文任务。
- `POST /v1/tools/run`：工具实验室直接执行。
- `GET /v1/jobs/{id}` / `/result` / `/events`：任务详情、结果和 SSE。
- `POST /v1/jobs/{id}/cancel`：取消 queued 或 running 任务。
- `GET /v1/mcp/registry`、`GET /v1/traces/{trace_id}`、`GET /v1/artifacts/...`、`GET /v1/reviews`、`POST /v1/reviews/{id}`。
- `GET /ready`：真正探测 7 个 MCP 的 initialize + tools/list，并检查 4 个 Worker、checkpoint 和模型文件。
- `GET /version`：返回 Planner 模型、temperature profiles、检索算法和提示。
- `GET /metrics`、`GET /metrics/prometheus`：job、错误分类、24h 工具调用、缓存命中、降级率、复核率、共享服务队列和 retention 状态。

注意：`/ready` 里的 `vision_model=true` 只表示模型文件存在，不表示当前 GPU 显存可靠；GPU 完整性由 `scripts/check_gpu_memory_integrity.py` 单独检查。

#### `agent/request_router.py`

`route_request` 和 `route_batch` 是纯函数，不打开附件、不调用模型。它根据后缀、answer_mode 和关键词返回：

- 图片 + 明确知识扩展 -> `image_with_explanation`，资源 `model`；
- 图片 + 普通分析 -> `deterministic_image`，资源 `vision`；
- PDF -> `deterministic_pdf` 或 `pdf_with_explanation`；
- 明确 XRD 计算 -> `structured_xrd`，资源 `cpu`；
- 化学式 + 摩尔质量/组成/结构 -> `structured_material`，资源 `cpu`；
- 其他模糊文字 -> `model_chat`，资源 `model`。

它只是排队提示，真正路由仍由 Worker 里的 `MaterialsAgent` 决定。

#### `agent/job_store.py`

SQLite 持久化任务状态机，核心表和逻辑：

- 状态：`queued -> running -> succeeded / needs_review / failed / cancelled`。
- `claim_next_job` 用 `BEGIN IMMEDIATE` 原子领取，先看优先级高的，再看创建时间；不会两个 Worker 拿到同一个 job。
- 幂等：`(user_id, request_id)` 相同请求不会重复创建任务。
- 重试：`max_attempts`、`retry_at`、`retryable_classes`、退避时间，重试不是 sleep 阻塞，而是写回 `retry_at` 等下一次领取。
- 心跳：`heartbeat_at`、`stale_after_seconds`。Worker 每 2 秒更新；超过 stale 阈值才允许 stale 恢复。
- 取消：queued 直接取消；running 写 `cancel_requested=true`，由 Worker 杀整个子进程组。
- 总时限：`total_deadline_seconds` 防止无限重试。
- 事件表：job events 供 SSE 增量读取，支持 `after_event_id` 断点续传。

典型策略：`agent.chat` 900 秒、1 次尝试；`matcurvs.extract` 900 秒、2 次；`pdf.document.figures` 3600 秒、2 次；`paper.batch` 7200 秒、1 次；`model.finetune` 21600 秒、1 次；`tool.run` 1800 秒、1 次。

#### `agent/worker.py`

执行层，主要函数和逻辑：

- `claim_next_job` 后调用 `execute_job`，按 operation 分发到 chat、batch、tool、document、MatCurvs、PDF、paper、retrieval、training 等 handler。
- 每个 handler 在独立子进程中跑，父 Worker 负责心跳、取消、超时、进程组清理，避免长任务把 Worker 卡死。
- `_fail_or_retry`：先 `classify_exception`，只有可重试错误、未超过 `max_attempts`、剩余总时限足够才重新入队，退避带随机抖动。
- `PersistentAgentService`：`agent.chat`、`agent.batch`、`tool.run` 复用常驻 Agent 子进程，减少每次冷启动；服务失败、超时、取消或超过 `MATERIAL_AGENT_SERVICE_MAX_REQUESTS`（默认 100）时重建，失败则回退一次性隔离 handler。
- `_compact_curve` / `_compact_panels` / `_compact_tool_result` / `_compact_agent_result`：把 `pixel_points`、`real_points`、`x_real_y_pixel_points` 等大数组从 job result 中移走，完整点集留在 artifact；最终结果只保留元数据、统计、文件引用和 `detail_available=true`。
- `_evidence_outcome`：把 envelope、inner result、meta、extraction、PDF panel 层的 `degradation_reasons` 汇总到 job 顶层。Worker job 可以是 `succeeded`，但证据仍是 `degraded` 或 `needs_review`。
- artifact 注册：输出文件写入 content-addressed store，返回 artifact_id、sha256、filename、coordinate_space、units、confidence、caveats。

#### `agent/agent_service.py`

常驻 Agent 子进程服务：

- 通过 Unix domain socket（默认 `data/runtime/agent-service-<pid>.sock`）通信，不是 TCP。
- 父 Worker 传 `--parent-pid`，服务检查父 PID，避免变成孤儿进程。
- `request()` 连接、发送 JSON、边等结果边更新心跳、检查取消；超时杀整个 process group。
- 常驻带来的收益：首次请求约 1.9 秒，同一活服务的缓存请求约 0.4 到 0.7 秒。这不是结果缓存命中，而是模型和模块复用。

#### `agent/core.py`

`MaterialsAgent.run` 是 Agent 编排核心：

1. 读取环境、附件、answer_mode 和 route_hint。
2. 做确定性早退：材料实体、化学式、XRD、图片类型、显式工具意图能直接判断时，不先调 Planner。
3. 需要规划时调 `_plan()`，Planner 只能从 Registry 里选工具，输出严格 JSON。
4. ReAct 循环最多 `agent.max_iterations=3` 轮：规划 -> 调工具 -> 看结果 -> 决定继续或作答。
5. 工具调用统一经过 `normalize_tool_result`、policy、trace 和 artifact。
6. 答案合成按证据类型选择场景 temperature：`planner=0.1`、`pdf_answer=0.1`、`chart_answer=0.1`、`xrd_simulation=0.05`、`literature_answer=0.15`、`curve_calculation=0.05`、`image_knowledge=0.2`、`tool_explanation=0.2`、`general_knowledge=0.35`、`open_chat=0.4`。
7. 验证器检查答案中的数值是否来自工具结果，防幻觉。
8. 返回 answer、evidence、trace_id、artifact_refs、route、status 和 caveats。

#### `agent/llm_provider.py`

`ChatProvider` / `QwenProvider` 统一接本地 `llama-server` 的 OpenAI 兼容接口。默认模型 `Qwen3-14B-Q4_K_M.gguf`，地址 `127.0.0.1:8080`，超时 300 秒，`think=false`。Provider 只负责文字生成，不执行物理计算。

#### `agent/tool_registry.py`

- 单一来源是 `deploy/mcp_registry.json`。
- `LazyTool` 只在第一次真正调用时 import 模块，启动时只读 registry，不一次加载全部重依赖。
- 传输模式由 `MATERIAL_AGENT_TOOL_TRANSPORT` 控制：`inprocess`、`mcp_http`、`auto`。
- `auto` 先试 MCP HTTP；只有轻量只读工具允许回退进程内。写工具、非只读工具和 `MATERIAL_AGENT_SHARED_ONLY_SERVERS`（默认 `materials-literature,matcurvs`）不静默回退，防止重复副作用或重复加载重模型。
- MCP HTTP 调用用 `X-API-Key`，先 `initialize` 再 `call_tool`，优先取 `structured_content`，否则解析文本 JSON 再 `normalize_tool_result`。

#### `agent/tool_contracts.py`

统一工具契约：

- `ToolResultEnvelope` 严格 schema：`schema_version`、`tool`、`status`、`outcome_class`、`result`、`source`、`caveat`、`error`、`confidence`、`review_required`、`fallback`、`attempts`、`duration_ms`。
- `policy_for_tool` 为每个工具派生 `timeout_seconds`、`max_attempts`、`retry_backoff_seconds`、`retryable_outcomes`、`read_only`、`idempotent`。
- 类别超时：retrieval 180s、property 120s、structure 30s、calculation 120s、validation 30s、simulation 120s、image 300s、document 900s、chart 900s、workflow 3600s、vision 300s、qa 120s、eln 30s。
- 只读模型类工具默认最多 2 次；写工具 1 次，除非显式 `idempotent=true`。
- `normalize_tool_result` 统一状态、错误分类、来源、降级原因和 fallback。
- `_json_safe` 在 trace、job、artifact 持久化前做 secret 脱敏。

#### `agent/artifacts.py`

`LocalArtifactStore` 实现内容寻址：

- blob 路径按 SHA-256 前两位分桶，同一内容只存一份。
- metadata 路径按 artifact_id 分桶，artifact_id 包含 sha256、user_id、task_id 的哈希，保证不同用户/任务的相同内容有独立所有权，但不重复存 blob。
- 注册时做路径约束、存在性检查、大小检查、secret 脱敏。
- `get`、`list`、`count` 支撑下载、列表和配额。

#### `agent/trace_store.py`

`tool_invocations` 表存每次工具尝试：trace_id、step_id、tool_name、attempt、max_attempts、duration_ms、status、outcome_class、error_code、error_class、retryable、retry_reason、fallback_tool、fallback_reason、confidence、review_required、input_hash、output_hash、result_json。输入只存哈希，不复制原始私密文档；JSON 超过 50,000 字符会截断为预览。

#### `agent/review_store.py` 与 `agent/review_revision.py`

- `review_store.py` 管复核队列：review_id、user_id、job_id、item_key、scope、status、reasons、caveat、payload、decision、reviewer、notes、corrections。默认不复制完整曲线点集，只存引用和有界摘要。
- `review_revision.py` 管修正物化：校验 correction schema，复制父结果，应用修正，写新的版本化 JSON 和训练 manifest；原 artifact 永不覆盖。

#### `agent/service_queue.py`

跨进程共享模型服务的准入控制：

- 用 `fcntl.flock` 在 `data/runtime/service_queues/<service>/slot_N.lock` 上抢锁，默认每个服务 1 个 slot，可环境变量调整到 1 到 16。
- 服务包括 ocr、plottracer、retrieval、vlm。
- 超时抛可重试 `ServiceQueueTimeout`，不会无限堆积。
- 事件写入 `data/runtime/service_queue.db`，记录 wait_ms、run_ms、status、slot_count、wait_concurrency，供 `/metrics` 和 Prometheus 查看。
- 这是“多个 Worker 不要同时把同一块 GPU/OCR 打爆”的轻量门闸，不是分布式锁。

#### `agent/retention.py`、`agent/secret_safety.py`、`agent/security.py`

- retention 默认 dry-run，支持最小年龄和字节上限；保护 uploads、documents、jobs、reviews、ELN、papers、training_runs；不跟随 symlink；artifact 删除必须同时给 `--artifact-days` 和 `--allow-artifact-delete`。
- secret_safety 对当前环境 secret、Bearer、X-API-Key、api_key=、URL 凭据、敏感字典 key 做脱敏。
- security 负责身份、API Key、按用户限流、角色和配额。

#### `agent/analyzers/` 与 `agent/chart_analyzer.py`

`chart_analyzer.py` 保留旧扁平字段，同时追加 `family_analysis`。`analyzers/` 下每个文件负责一类图：

| 文件 | 输出与边界 |
| --- | --- |
| `base.py` / `registry.py` | 通用接口、图型路由和分析器注册 |
| `xrd.py` | 2θ、d 间距、相对强度、Miller 标签、物相候选；峰高不是结构因子 |
| `raman.py` | Raman shift、D/G 带、ID/IG；没有解析峰时明确用带最大值回退 |
| `xps.py` | 结合能、自旋轨道双峰、峰形拟合、背景、拟合残差和面积比；峰高不等于峰面积 |
| `eis.py` | 实轴范围、高频截距、Randles-CPE 候选拟合；缺频率轴拒绝拟合，拟合不是唯一机理 |
| `gcd.py` | 时长、电压范围、充放电支路容量和效率；缺电流、质量、单位或支路定义返回 insufficient_input |
| `cv.py` | 电位窗口、电流和曲线指标；可逆性需要峰对和扫速系列 |
| `uvvis.py` | 波长范围和吸收特征；带隙结论需要正确 Tauc 变换和线性拟合验证 |
| `micrograph.py` | 颗粒/边缘统计、Frangi 纤维长度/宽度/方向；没有可靠比例尺只给像素域或 null 物理单位 |

#### 其他 agent 脚本

- `agent/xps_analysis.py`：XPS 背景、峰形、多峰约束拟合和面积比。
- `agent/electrochem_metrics.py`：EIS/GCD/CV 的确定性指标。
- `agent/micrograph_fibers.py`：Frangi、Otsu、连通域、长度/宽度/方向统计。
- `agent/xrd_phase_match.py` / `agent/xrd_phase_db.py`：本地 CIF 库和物相排序。
- `agent/paper_processor.py` / `agent/paper_brief.py`：论文解析、Figure 目录、摘要、配方和 bundle 编排。
- `agent/materials_metrics.py`：材料分析统一契约，含单位、公式、假设、警告和 status。
- `agent/entity_grounding.py`：检索实体抽取、聚焦和缺失结论。
- `agent/retriever.py`：BM25、dense、RRF、rerank 的实际检索实现。
- `agent/research_readiness.py`：四级科研可用性分流。
- `agent/cif_library.py`：CIF 上传、pending_review、批准、校验和默认库隔离。

### 4.3 mcp_servers/：7 个 MCP Server / 41 个工具

| Server | 端口 | 工具数 | 主要工具 |
| --- | ---: | ---: | --- |
| materials-literature | 8106 | 2 | `search_literature`、`search_online_literature` |
| materials-property | 8107 | 3 | `predict_property`、`discover_materials`、`compare_materials` |
| materials-structure | 8108 | 3 | `parse_composition`、`resolve_material`、`check_composition_feasibility` |
| materials-calc | 8103 | 13 | `analyze_structure`、`validate_units`、`validate_charge`、`validate_recipe_record`、`build_crystal`、`predict_xrd_peaks`、`match_xrd_phases`、`analyze_image`、`detect_image_type`、`analyze_xrd_image`、`dft_interface`、`md_interface`、`analyze_curve_file` |
| materials-document | 8104 | 10 | `extract_pdf_document`、`extract_pdf_recipe`、`extract_pdf_document_mineru`、`extract_pdf_document_docling`、`search_pdf_document`、`find_pdf_figures`、`extract_pdf_figure_curves`、`process_pdf_chart_workflow`、`process_pdf_document_figures`、`process_paper` |
| matcurvs | 8105 | 6 | `extract_curves`、`extract_curves_precision`、`count_chart_curves`、`count_chart_curves_consensus`、`count_chart_curves_cv`、`classify_chart_panel` |
| materials-eln | 8109 | 4 | `record_experiment`、`get_experiment`、`search_experiments`、`record_approval` |

说明：2026-12-20 已撤回未成熟的 `plan_defect_study`，当前 41 个工具里没有它。

#### `mcp_servers/matcurvs_tool.py`

约 1.86 万行的重编排文件，当前不做一次性机械搬运。它包含：

- `extract_curves` / `extract_curves_precision` 主入口；
- 图片 SHA 缓存、轨迹缓存、calibration 缓存、semantic 缓存；
- 曲线数 K 解析、Qwen2.5/Qwen3 consensus、CV 计数信号；
- OCR 轴标定、Legend/Axis YOLO、Plottracer、trained foreground、lite、OpenCV 降级；
- 图例/样品名/角色绑定、颜色分类、瞬移段修复、端点恢复、Hungarian 轨迹匹配；
- 峰检测、图型专用后处理、科研契约、CSV/XLSX/JSON/overlay 导出；
- `SEMANTIC_VERSION=42`、`CALIBRATION_VERSION=21`，版本和源码指纹进入缓存键。

#### `mcp_servers/curve_tracking_utils.py`

P0/P1/P2 新增的轨迹工具：

- `recover_curve_endpoints()`：只沿同色 mask 短距离恢复端点，遇到竖直轴线、网格线和长缺口就 barrier。
- `_trace_mask_tracks()`：Hungarian 全局匹配，带 unmatched dummy、速度预测、共享交叉簇、交叉后保持身份、provisional track 过滤。
- 8 维连接特征：bias、dy_norm、direction_mismatch、gap_norm、curvature_mismatch、color_delta_norm、width_delta_norm、overlap_fraction。
- `load_connection_model()`：加载 `data/models/curve_connection_scorer_v1.json`；缺失、schema 不符、权重非有限时回退确定性 scorer，并在 `connection_model_used` 标记。

#### `mcp_servers/pdf_panel_geometry.py` 与 `document_tool.py`

- `pdf_panel_geometry.py`：`axis_instance_graph_v1`，识别独立坐标框，排除容器框和网格子框，保留示意图内嵌小图，输出 panel 切分和诊断。
- `document_tool.py`：PyMuPDF/Docling/MinerU 解析、caption/figure 绑定、panel 切分、图型过滤、曲线提取、配方草稿、bundle 打包。`panel_segmentation` 写入 figure manifest，`not_chart` 门禁写 `gate_raw_curves`。

#### `mcp_servers/materials_calc.py`、`literature.py`、`property.py`、`structure.py`、`eln.py`

- `materials_calc.py`：pymatgen、ASE、Pint、OpenCV、pymatgen XRD、曲线 QA、DFT/MD 模板。所有物理结论带单位和来源。
- `literature.py`：本地混合检索和显式在线检索；进程启动时预热 BM25 索引、embedding 和 reranker；进程 LRU 缓存 128 条完整查询；实际路径写 `meta`。
- `property.py`：Materials Project 内部 provider，支持发现和对比；无模型时 `not_trained`。
- `structure.py`：化学式解析、名称解析、SMACT 电荷可行性筛查；SMACT 是启发式筛查。
- `eln.py`：SQLite ELN，写操作带幂等键。

#### `scripts/run_mcp_http.py`

统一启动 7 个 Streamable HTTP MCP Server：

- 按 registry 映射 server name 到模块。
- `MCPAuthMiddleware`：非公开调用校验鉴权；只对真正的 `tools/call` 限流，不拦 initialize/tools/list 握手。
- `MCPTimeoutMiddleware`：按 registry policy 设置每工具超时。
- 非 loopback 绑定必须鉴权，除非显式 `--allow-insecure-remote`。
- 启动前跑 warmup；支持 `SIGUSR1` 打印线程栈。
- `/ready` 会真实 initialize + `tools/list`，不是只看 PID。

### 4.4 matcurvs_patch/：MatCurvs 的项目侧算法层

| 文件 | 角色 | 状态 |
| --- | --- | --- |
| `lite_engine.py` | 无权重 CPU 轻量曲线引擎，绘图区检测、颜色/连通域、同色拆分、图框残影/陡峰保护 | 生产可用，有条件的快路径和兜底 |
| `plottracer_adapter.py` | Plottracer 自动轴、Axis YOLO、plot-area rescue、remove-grid、像素索引修正 | 生产主路径之一 |
| `foreground_engine.py` | 本地 MiT-B3 foreground 模型推理 | 生产补位，官方权重缺失时使用 |
| `curve_tracer.py` | adaptive graph / LAB-XY KMeans，把 union 前景拆成实例 | 生产分离路径 |
| `curve_count_cv.py` | 图例、长跨度、颜色聚类计数信号 | 生产辅助信号 |
| `characterization_priors.py` | XPS/EIS/XRD/Raman 纯规则先验 | 生产规则 |
| `inference_runtime.py` | 进程内推理锁、CUDA cache 驱逐、context 污染标记 | 稳定性基础设施 |
| `vision_compat.py` | Qwen-VL placeholder 兼容 shim 和 256 MiB 显存完整性探针 | GPU 安全门禁 |
| `ink_router.py` | 候选路由实验 | 实验性 |
| `precision_engine.py` | precision/embedding 候选 | 实验性 |
| `centerline_model.py` | centerline 实验 | 未过 gate |
| `embedding_model.py` | embedding 候选实验 | 只做 routed candidate |
| `evidence_ranker.py` | 证据重排实验 | 默认关闭，`use_evidence_ranker=false` |
| `postprocess.py` | 后处理实验 | 默认关闭，`use_postprocess=false` |
| `crossing_repair.py` | 交叉修复实验 | 保留负结果 |

### 4.5 scripts/：运行、评测、训练、维护

#### 运行脚本

- `scripts/local_stack.sh`：支持 `local`、`api`、`dual` 三种模式和 `start`、`stop`、`restart`、`status`、`check-stdio`、`check-http`。启动 API、4 个 Worker、7 个 MCP、常驻 OCR/Plottracer/模型服务。
- `scripts/run_public_api.py`：8091 公网/鉴权入口。
- `scripts/init_api_key.py`：生成 API Key。
- `scripts/share_studio.sh`：Tunnelmole 临时分享，只转发带鉴权的 8091，生成一次性的 `#access_token=...` Studio 链接，不暴露 8090。
- `scripts/check_mcp_stack.py`：检查 7 个 MCP 的 initialize、tools/list 和工具数。
- `scripts/verify_single_host_runtime.py`：单机验收，查 readiness、Worker、幂等、重试、取消、上传约束。
- `scripts/check_gpu_memory_integrity.py`：256 MiB 0x00/0xFF H2D/D2H 回环检查；当前主机失败，退出码 1。
- `scripts/demo_cli.py`：本地 CLI，支持 `--question`、`--image`、`--pdf`、`--answer-mode`、`--json`、`--show-trace`。
- `scripts/mcp_client_demo.py`：stdio MCP 演示。
- `scripts/agent_smoke_matrix.py`：41 工具 smoke，重任务/写任务/网络任务按设计 skip。

#### 评测与训练脚本

- `scripts/evaluate_agent_hybrid_hold90.py`：Hold90 严格冷缓存评测，支持 `--no-auto-k`、`--pixel-only`、`--merge-inputs`。
- `scripts/evaluate_matcurvs_test100.py`：Test100 HTTP/SSE 批量评测，支持 `--reuse-uploads`。
- `scripts/train_connection_scorer.py`：P2 连接打分器训练，GroupKFold，输出轻量 JSON。
- 训练/数据构建脚本还包括 foreground、instance、centerline、embedding、router、union dataset 等，作为 job operation 或 CLI 运行；未过 gate 的分支不作为默认生产路径。

#### 维护与安全脚本

- `scripts/scan_secrets.py`：只输出路径、行号、命中类型和长度，不打印 secret 值。
- `scripts/maintenance_cleanup.py`：默认 dry-run，保护科研资产，按 retention 策略规划清理。
- `scripts/calibrate_axis_ocr.py`、`scripts/rapid_ocr_json.py`：Paddle/Rapid OCR 子进程入口。

### 4.6 deploy/、data/、eval/、training_runs/、docs/、matcurvs_repo/

- `deploy/mcp_registry.json`：7 个 Server、41 个工具、端口、callable、category、read_only、idempotent、timeout、max_attempts、描述的单一来源。
- `deploy/` 下还有 Compose、安全环境示例、远程 Codex MCP 模板、PostgreSQL/Redis/对象存储迁移骨架。注意：迁移骨架不是当前运行态，当前仍是单机 SQLite + 本地文件。
- `data/uploads/`：按 user 隔离的上传；`data/outputs/`：任务输出；`data/artifacts/`：内容寻址 artifact；`data/jobs/agent_jobs.db`：任务队列、事件和 trace；`data/reviews/`：复核队列和 revision；`data/eln/`：ELN SQLite；`data/runtime/`：socket、PID、服务队列和日志；`data/model_datasets/`、`data/models/`：训练数据和轻量模型。
- `eval/`：Hold90、Test100、历史版本和消融报告。正式报告路径见第 7 节。
- `training_runs/`：foreground、embedding、centerline 等 checkpoint。
- `docs/`：架构、契约、可靠性、评测和 interview 文档。
- `matcurvs_repo/` 或 `/root/for_SICCAS/Mat-AI/matcurvs`：官方参考实现，项目改动集中在 `matcurvs_patch/` 和 `mcp_servers/matcurvs_tool.py`，不直接改官方 checkout。

---

## 5. 通信系统、SQLite 排队、Unix socket、SSE 与降级

### 5.1 同机与跨机怎么通信

| 场景 | 协议 | 说明 |
| --- | --- | --- |
| 浏览器/CLI -> API | HTTP + SSE | 同机默认 127.0.0.1:8090；对外只暴露带 API Key 的 8091，外层建议 HTTPS 反向代理 |
| API -> 任务队列 | SQLite | 同机文件数据库，不跨机器。多机要换 PostgreSQL/Redis |
| Worker -> MCP | Streamable HTTP（默认 8103-8109）或进程内函数 | MCP 只建议绑定 loopback。跨机 MCP 必须 HTTPS + 鉴权，不能裸 HTTP 暴露 |
| Worker -> 常驻 Agent | Unix domain socket | 本机同一文件系统内，不是 TCP，不跨机 |
| OCR / Plottracer 常驻服务 | Unix domain socket | 减少重复加载，跨机不适用 |
| Worker -> SSE 客户端 | HTTP SSE | 服务端持续推送事件，浏览器不需要高频轮询 |

### 5.2 SQLite 排队到底是什么原理

SQLite 排队不是一个内存队列，而是一张持久化表加事务：

1. API 调用 `create_job` 插入一行 `queued`，带 operation、input_json、resource_class、priority、request_id、user_id、max_attempts、timeout、deadline。
2. 4 个 Worker 各自循环：`claim_next_job(resource_class=...)`。
3. claim 使用 `BEGIN IMMEDIATE` 获取写事务，按 `priority DESC, created_at ASC` 选一条 `queued` 或 `retry_at <= now` 的任务，把它更新成 `running`，`attempt_count += 1`，提交事务。
4. 因为写事务互斥，同一行只会被一个 Worker 领到。其他 Worker 要么看到没有任务，要么领下一条。
5. Worker 执行时每 2 秒写心跳。进程崩溃后，`heartbeat_at` 变旧，stale recovery 每隔 60 秒检查，把未取消的 stale running 任务重新队列化，把 stale cancel 标成 cancelled。
6. 可重试失败不阻塞 sleep，而是写 `retry_at = now + backoff`，本次释放 Worker，下一次 claim 再取。
7. 取消：queued 直接 cancelled；running 写 `cancel_requested=true`，Worker 在 250 毫秒内发现并杀子进程组。
8. SSE 从 job events 表和 job 状态表增量读事件，支持 `after_event_id` 续传。

为什么用 SQLite：单机演示不需要额外中间件，持久化好，崩溃后任务不丢，事务足够保证原子领取。局限：不适合多机并发写，所以生产迁移要换 PostgreSQL/Redis。

### 5.3 Unix socket 是什么原理

Unix domain socket 是同一台机器上两个进程之间的本地通信通道，表现为一个特殊文件（例如 `data/runtime/agent-service.sock`）。它不经过网卡和 TCP 端口，速度快，权限由文件系统控制。

在项目里：

- 父 Worker 启动常驻 Agent 子进程，子进程监听 Unix socket。
- 父 Worker 连接 socket，发送一条 JSON 请求。
- 子进程执行 `MaterialsAgent.run`，返回 JSON 结果。
- 父 Worker 仍然掌握心跳、超时和取消；子进程不自己决定任务生命周期。
- 子进程异常退出时，父 Worker 可以杀掉整个 process group，重新启动或回退一次性 handler。
- OCR、Plottracer 也有类似的常驻服务 socket，避免每个 Worker 重复加载模型。

### 5.4 MaxTry 到底有几层

不要把 MaxTry 理解成“所有错误都重试三次”。项目里是分层策略：

1. **工具契约层**：`tool_contracts.py::policy_for_tool`。只读模型类工具默认最多 2 次；写工具 1 次，除非 `idempotent=true`。分类错误不可重试，低置信不盲重试。
2. **MCP HTTP 客户端层**：`LazyTool` 根据传输模式调用。`auto` 只在轻量只读工具上允许进程内回退；写工具和共享重模型不静默重跑。
3. **Worker job 层**：`job_store.py` 的 `max_attempts`、`retryable_classes`、`retry_at`、`total_deadline_seconds`。只重试 timeout、model_unavailable、部分 internal 等明确可重试类。
4. **Agent 层**：`max_iterations=3` 限制 Planner 的 ReAct 轮数，避免无限规划。
5. **共享服务层**：`service_queue.py` 拿不到 slot 时在超时后抛可重试 `ServiceQueueTimeout`，不是无限等。

### 5.5 降级链路怎么走

降级不是失败，而是“有可用结果，但明确标记限制”。失败是“没有可用结果”。

| 场景 | 主路径 | 降级路径 | 结果标记 |
| --- | --- | --- | --- |
| 曲线提取 | official / Plottracer / trained foreground | plot-area rescue -> lite -> OpenCV 像素峰 | source、fallback、degraded、caveat |
| 曲线计数 | Qwen2.5-VL primary | Qwen3-VL verifier / CV 信号 / 保守 consensus | count policy、degraded、review_required |
| PDF 解析 | Docling（显式） | PyMuPDF | fallback 原因写入 manifest |
| PDF 示意图 | 曲线提取 | 定量轴门禁 -> `not_chart`，不生成 CSV/XLSX/overlay | `gate_raw_curves` 保留审计 |
| RAG 检索 | BM25 + dense + RRF + BGE rerank | dense/rerank 不可用时退 BM25 | 每条结果的 `meta` 写实际路径 |
| VLM 推理 | GPU Qwen-VL | GPU 完整性失败或显存不足 -> 确定性 CV 降级 | `gpu_memory_integrity_failed`、degraded |
| XRD 曲线骨架 | MatCurvs | analyze_xrd_image 像素峰 | 非 XRD 时跳过，要求复核 |
| 配方抽取 | 规则优先 | 证据不足则只给草稿/拒绝写 ELN | 不自动写 ELN |
| 材料属性 | 本地模型 | 无模型返回 not_trained | 不编造数值 |

### 5.6 通讯和降级常见坑

- **为什么不用一个大 Worker**：长 PDF 会阻塞聊天。拆成 cpu、model、vision、gpu 四个 Worker，chat 优先级 200，batch 60。
- **为什么 MCP 不全部进程内调用**：共享重模型要常驻，进程内多份会重复占显存。默认 loopback MCP HTTP；轻量只读可在 auto 下回退。
- **为什么 Worker 用子进程**：心跳、超时、取消、异常隔离都要父 Worker 能控制；同进程跑长任务会卡死控制面。
- **为什么有大结果压缩**：曲线点集很大，直接塞进 job result 会让 SQLite 和 SSE 变慢；点集进 artifact，结果只留引用。
- **为什么有 review revision**：人工修正不能覆盖原始结果，必须可追溯、可训练、可回滚。

---

## 6. 当前 GPU 故障与安全边界

当前 RTX 3090 在 2026-12-22 冷重启后空载 256 MiB 回环 5/5 通过，但加载 `llama-server` 与 GPU MCP、占用 `12832 MiB` 后首次探针即失败：171 个字节从 `0x00` 变为 `0x55`；停止全部 GPU 服务后，单进程 16 GiB 隔离测试在第 1 轮失败，全局偏移 `12541366300` 字节（约 11.68 GiB）处出现 `0x00 → 0x04`。这排除了 OOM、高温和多进程竞争，但重启不能修复。当前节点已停止待迁移；单次空载通过不能当作显卡健康。完整记录见 [GPU 显存完整性与新节点验收](../GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)。

代码处理：

- `matcurvs_patch/vision_compat.py::probe_gpu_memory_integrity` 在加载 Qwen-VL 前做 H2D/D2H 校验。
- `matcurvs_patch/inference_runtime.py` 维护进程内推理锁、CUDA cache evictor 和 context 污染标记。
- 校验失败时，Qwen-VL 工具在加载前安全降级为 `gpu_memory_integrity_failed`，不硬跑导致 CUDA 崩溃。
- 当前主机不能宣称完整 VLM 成功；`/ready` 的 `vision_model=true` 只代表模型文件存在。
- 同卡上的 `llama-server` 也建议在健康硬件上重新验收。

---

## 7. 代码怎么读：推荐顺序和命令

### 7.1 10 步阅读顺序

1. `deploy/mcp_registry.json`：先知道系统有哪些工具、端口和策略。
2. `agent/api.py`：看入口、鉴权、上传、任务提交、SSE、metrics。
3. `agent/request_router.py`：看资源分类，不调模型。
4. `agent/job_store.py`：看状态机、claim、心跳、重试、取消。
5. `agent/worker.py`：看 execute_job、子进程隔离、结果压缩、artifact。
6. `agent/agent_service.py`：看 Unix socket 常驻 Agent。
7. `agent/core.py`：看确定性早退、Planner、ReAct、答案合成、验证器。
8. `agent/tool_registry.py` + `agent/tool_contracts.py`：看 LazyTool、transport、envelope、policy、重试。
9. `mcp_servers/`：按业务顺序读 `materials_calc.py` -> `document_tool.py` -> `matcurvs_tool.py` -> `literature.py` -> `property.py` -> `structure.py` -> `eln.py`。
10. `matcurvs_patch/`、`agent/analyzers/`、`scripts/`、`eval/`：看算法、训练、评测和负结果。

### 7.2 运行与验收入口

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python

bash scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
$PY scripts/verify_single_host_runtime.py
$PY scripts/agent_smoke_matrix.py
$PY -m pytest -q
```

当前单项建议：

```bash
$PY scripts/check_gpu_memory_integrity.py --json
$PY scripts/check_mcp_stack.py
$PY scripts/demo_cli.py --question "NaCl是什么" --answer-mode auto --json --show-trace
$PY scripts/mcp_client_demo.py
```

Hold90 与 Test100：

```bash
$PY scripts/evaluate_agent_hybrid_hold90.py --no-auto-k --run-id p0p1p2_hold90_final --output eval/agent_hybrid_hold90_20261217/p0p1p2_hold90_final_20261221.json
$PY scripts/evaluate_matcurvs_test100.py --base-url http://127.0.0.1:8090 --user-id matcurvs-qa-test100 --reuse-uploads --run-id test100_v97_20261220 --output eval/matcurvs_test100_v97_20261220.json
```

训练连接打分器：

```bash
$PY scripts/train_connection_scorer.py
```

### 7.3 模块解耦判断

已经解耦的部分：

- 展示层 `web/` 与业务层 `agent/` 分离。
- 入口 `api.py` 与执行 `worker.py` 分离。
- 队列 `job_store.py` 与工具 `mcp_servers/` 分离。
- 工具契约 `tool_contracts.py` 与具体算法分离。
- 图谱分析已拆到 `agent/analyzers/`，旧字段兼容。
- 数据、训练、评测、文档各自独立目录。

仍然是单体的部分：

- `mcp_servers/matcurvs_tool.py` 约 1.86 万行，承担提取、计数、OCR、标定、缓存、导出、审计。建议按 facade/config/counting/semantics/extraction/calibration/peaks/exports 逐步拆，但必须先有契约测试和真实图片 smoke。
- `agent/worker.py` 约 3600 行，承担多类 handler、进程控制、artifact、训练调度。建议拆 handlers 和 process_runtime，但不要在一次改动里全搬。
- `mcp_servers/document_tool.py` 约 3200 行，承担解析、figure、panel、curve、bundle。
- `agent/core.py` 约 5700 行，承担 prompt、路由、tool loop、答案模板、verifier。

代码标记约定：

```python
# ##YYYYMMDD qing.zhou [TAG] explanation
```

可用标签：`[OFFICIAL-DIFF]`、`[PROJECT-ONLY]`、`[HARD-PATH]`、`[FALLBACK]`、`[EXPERIMENTAL]`、`[PROMOTION-GATED]`、`[SIMPLIFY]`。标记用于快速分辨官方逻辑、项目新增、高风险路径、降级逻辑和未上线实验。

---

## 8. 当前验收数字和不能说的话

### 8.1 当前数字

- 运行态：`/ready=true`，7 MCP / 41 tools，4 Worker alive。
- 部署：dual，8090 本机无 Key，8091 强制 API Key，未带 Key 访问 8091 返回 401。
- 最新明确回归：仓库根目录 `755 passed, 5 warnings, 21 subtests passed`；`agent/tests` 为 `624 passed, 4 warnings`。
- 历史快照：548、563、533、708、727、738 是不同时间的记录，不要混成一个当前数字。
- Hold90 v93：auto-K exact 55/90（61.11%），MAE 0.60；oracle-K 90/90，panel LR0.5/0.6/0.7 = 70.00% / 49.43% / 25.85%，curve-weighted = 71.43% / 52.71% / 30.54%，mean matched IoU = 0.562402。
- Hold90 v95：oracle-K only，cold cache，native panel LR0.5/0.6/0.7 = 69.72% / 49.57% / 24.52%，curve-weighted = 71.92% / 52.22% / 29.06%，mean IoU = 0.562073；range-aligned panel LR0.5/0.6/0.7 = 58.59% / 35.44% / 9.26%，curve-weighted = 59.11% / 37.44% / 9.85%，mean IoU = 0.507459。
- Hold90 P0/P1/P2 最终：与 v95 持平，无净回归，报告 `p0p1p2_hold90_final_20261221.json`。
- Test100 v97：100/100 valid，0 errors，ok=66，degraded=34，curve_count_match=95/100，family_match=94/100，real_x_ready=98/100，verification=100/100，trajectory_cache_hits=0，总耗时 602.576 秒，均 6.026 秒/图；没有像素轨迹 GT，所以不报 LR/IoU。
- 当前 GPU：高占用后完整性检查失败，节点已停止待迁移；代码中的 VLM 安全降级逻辑保留，不宣称完整 VLM 成功。

### 8.2 不能说的话

- 不要说“官方 checkpoint 已复现”：`official_hybrid_enabled=false`，官方 checkpoint 和 raw40k 未公开。
- 不要说 v95 是自动 K 结果：v95 是 `--no-auto-k` 的 oracle-K，自动 K 最新明确结果是 v93 的 61.11%。
- 不要说 v95 在所有指标上超过 v93：v93 的 panel LR0.5 和 LR0.7 更高。
- 不要说 Test100 有 LR/IoU：Test100 没有像素轨迹 GT。
- 不要说 96% 是当前端到端准确率：那是历史 Qwen 计数测试的数字，不是 Hold90 端到端自动 K。
- 不要说当前 RTX 3090 的 VLM 已经验证成功：显存完整性失败，只能安全降级。
- 不要说 `plan_defect_study` 还在：2026-12-20 已撤回。
- 不要把 PostgreSQL/Redis/MinIO/OIDC 迁移骨架说成已上线：当前是单机 SQLite 方案。

---

## 9. 大白话总结

这套系统不是“把问题丢给大模型”，而是：

- 先把请求变成可恢复的任务，排队，分配给合适的 Worker。
- 能确定性判断的，直接走规则和工具，不浪费一次 LLM。
- 必须用语言理解时，Qwen 只做规划和解释，不能算数。
- 所有工具输出同一套信封，失败有错误分类，降级有来源，结果有坐标空间和限制。
- 大结果进 artifact，过程进 trace，需要人看的时候进 review，修正不覆盖原件。
- MatCurvs 不是简单调用官方仓库，而是在官方权重缺失的前提下，搭了一条可降级、可评测、可审计的替代链路。
- 当前最大的限制是 GPU 显存完整性、自动 K 和图例/峰位 GT 不足，不是靠写更多规则就能假装解决。

把这份文档和 `06_MATCURVS_OPTIMIZATION_CN.md`、`mat_ai_agent_architecture.html` 一起看，就能从“系统怎么跑”到“MatCurvs 怎么改、为什么改、收益多少”全部串起来。
