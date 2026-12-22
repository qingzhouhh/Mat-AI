# Mat-AI Agent 全链路与工程实现（面试版）

更新时间：2026-12-21
适用场景：面试前快速回忆架构、面试中按链路讲清楚“怎么搭、怎么跑、为什么这么设计、踩过什么坑”。

> 先纠正旧文档里的三个过时口径：当前是 **7 个 MCP Server、41 个工具**；当前浏览器任务进度使用 **SSE**，不是轮询；当前文本模型入口是 **ChatProvider / QwenProvider → llama-server**，不是 Ollama-only。Materials Project 是 `materials-property:8107` 的内部底层数据 Provider，不单独开 8110。
> 2026-12-22 当前快照：仓库全量回归 755 passed、5 warnings、21 subtests passed，`agent/tests` 为 624 passed、4 warnings；4 个资源 Worker 为 cpu、model、vision、gpu；Hold90 v93 auto-K 55/90（61.11%，MAE 0.60），v95 仅 oracle-K；Test100 v97 100/100 valid；RTX 3090 冷重启后空载 5/5 通过，但加载约 12832 MiB（或单进程 16 GiB）后立即出现显存回读损坏，当前节点已停止待迁移，VLM 在加载前安全降级为 gpu_memory_integrity_failed。完整口径见 06/07/08/HTML 与 `docs/GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md`。

---

## 0. 先背结论

### 30 秒版本

Mat-AI 是一个面向材料科研数据获取与可审计分析的 Agent 平台。它把论文 PDF、谱图、显微图和实验记录变成可追溯的结构化数据。系统通过 7 个 MCP Server 暴露 41 个确定性工具，LLM 只负责意图理解、工具编排和解释，不替代数值计算、物理约束和人工审核。长任务走 FastAPI + SQLite job + worker + SSE，结果进 artifact，过程进 trace，人工复核进 review 队列。

### 2 分钟版本

我把系统分成四层来讲：

```text
接入层    web / CLI / Codex / REST / SSE
编排层    FastAPI -> request_router -> SQLite jobs -> worker -> MaterialsAgent
工具层    Tool Registry -> 7 MCP servers / 41 tools -> matcurvs_patch / pymatgen / SMACT / PyMuPDF / OpenCV
证据层    ToolResultEnvelope -> artifacts / traces / review / ELN
```

设计上有一个核心取舍：**能确定性算的，绝不让小模型猜**。材料公式、摩尔质量、电荷、晶胞、XRD 峰、图像类型、曲线坐标、FWHM、Scherrer、OCR 标定，全部走确定性工具和规则门禁。LLM 只在开放问答、通用工具规划和自然语言解释时出场，而且最多走 3 轮有界 JSON ReAct。最终答案还要经过数值 verifier，数字必须能在工具证据里找到。

工程可靠性方面，所有耗时任务都入 SQLite job 队列，由 worker 领取，带 heartbeat、stale lease 恢复、取消、总 deadline 和多层有界重试。任务进度通过 SSE 推送，结果大对象放 artifact，job 只存轻量引用，trace 记录每次工具尝试、降级原因和耗时。

当前版本是单机常驻形态：FastAPI 绑在 127.0.0.1:8090，7 个 MCP 绑在 8103 到 8109，CPU/model/vision/gpu 四个 worker 分别领取自己的队列。VLM、embedding/reranker 和 OCR/Plottracer 都在共享常驻服务中复用，worker 不允许对重模型做静默进程内回退。Docker Compose、PostgreSQL、Redis、MinIO、OIDC 是迁移骨架和契约，还没有切到运行时，面试时不能把它们说成已经上线。

---

## 1. 系统边界与设计原则

### 1.1 解决什么问题

| 场景 | 输入 | 输出 |
| --- | --- | --- |
| 文献检索 | 材料名称、问题 | 本地 BM25 + dense/RRF + rerank 证据，或显式调用在线开放源 |
| 论文找图 | 论文 PDF、Figure 号或图表家族 | Figure/panel 定位、曲线、CSV/XLSX/JSON、overlay |
| 谱图数字化 | XRD/Raman/XPS/EIS 等图片 | 曲线、峰位、坐标空间、置信度、复核标记 |
| 显微图分析 | SEM/显微图 | 颗粒/晶粒轮廓、像素域统计，无比例尺时明确不换算物理单位 |
| 材料计算 | 化学式、CIF、曲线文件 | 组成、摩尔质量、电荷、晶胞、XRD 峰、确定性指标 |
| 实验记录 | 配方草稿、实验 JSON | ELN 记录、审批和复核，不自动提交草稿 |
| Agent 问答 | 开放问题、图片、PDF | 证据化答案、trace、artifact、降级与复核提示 |

### 1.2 明确不做什么

- 不把 LLM 当作计算器。LLM 不负责峰位、FWHM、Scherrer、坐标换算、晶胞、XRD 峰、摩尔质量、电荷和物理单位。
- 不用规则硬猜未知物相。`predict_xrd_peaks` 基于本地审核 CIF 和 pymatgen，同化学式多晶型必须显式指定 `phase`，不会凭化学式编晶胞。
- 不把 DFT/MD 模板说成真实计算。`dft_interface`、`md_interface` 只生成任务参数模板，本机不执行 VASP 或长时 MD。
- 不把降级结果冒充 official。所有 fallback 必须保留 `source`、`status`、`fallback`、`caveat`、`confidence`、`coordinate_space`、`review_required`。
- 不自动把配方草稿写进 ELN。`extract_pdf_recipe` 只产出 `materials-agent/recipe-draft/v1` 草稿和 page evidence，人工确认后才记录。
- 不把在线检索当默认行为。`search_online_literature` 必须显式调用，并且与本地 RAG 分离。

### 1.3 四个原则

1. **确定性优先**：图片类型、PDF Figure/panel、化学式、坐标和峰位先用确定性工具和规则。
2. **契约先行**：统一 `TaskContext`、`ArtifactEnvelope`、`ToolResultEnvelope`、`JobPolicy`，让结果可解释、可复核、可恢复。
3. **证据可追溯**：每次工具调用记录 trace，输入只存 hash，不复制私有原文，输出保留 provenance。
4. **降级要诚实**：fallback 是换算法或换工具，不是偷偷把低质量结果当成功，也不重复执行写操作。

---

## 2. 总体架构、目录与端口

### 2.1 分层图

```text
Browser / CLI / Codex / HTTP Client
                |
                v
        FastAPI 127.0.0.1:8090
        - auth / quota / X-Request-ID
        - /v1/uploads /v1/chat /v1/jobs /v1/tools/run
        - SSE /v1/jobs/{job_id}/events
                |
                v
        request_router 资源分类（不打开文件、不调模型）
                |
                v
        SQLite job queue
        data/jobs/agent_jobs.db
                |
                v
        worker（CPU / GPU-vision-model）
        - claim / heartbeat / cancel / deadline / retry / stale recovery
        - 常驻 agent-service 或一次性隔离子进程
                |
                v
        MaterialsAgent（agent/core.py）
        - 确定性快路径
        - 有界 JSON ReAct planner
        - 最终回答 + 数值 verifier
                |
        +-------+-----------------------+
        |                               |
        v                               v
Tool Registry                   LLM / 专用模型
LazyTool + policy               Qwen3-14B llama-server:8080
        |                       Qwen2.5-VL / Qwen3-VL / OCR / Plottracer
        v
7 MCP servers / 41 tools（8103-8109）
        |
        v
artifacts / trace / review / ELN
```

### 2.2 端口与进程

| 进程或服务 | 地址 | 作用 |
| --- | --- | --- |
| FastAPI + HTML | 127.0.0.1:8090 | REST、SSE、Studio/Chat/Demo 页面 |
| llama-server | 127.0.0.1:8080 | OpenAI 兼容的 Qwen3-14B 推理服务 |
| materials-calc MCP | 127.0.0.1:8103 | 13 个计算、XRD 匹配、校验、图像和模拟模板工具 |
| materials-document MCP | 127.0.0.1:8104 | 10 个 PDF 解析、找图、曲线 workflow 和 paper 工具 |
| matcurvs MCP | 127.0.0.1:8105 | 6 个曲线提取、计数、分类工具 |
| materials-literature MCP | 127.0.0.1:8106 | 2 个本地和在线文献检索工具 |
| materials-property MCP | 127.0.0.1:8107 | 3 个工具：本地属性预测 + Materials Project 档案/筛选与确定性对比 |
| materials-structure MCP | 127.0.0.1:8108 | 3 个组成解析、材料解析和 SMACT 成分筛查工具 |
| materials-eln MCP | 127.0.0.1:8109 | 4 个实验记录、查询和审批工具 |
| CPU worker | 常驻进程 | 领取 cpu 任务 |
| Model worker | 常驻进程 | 领取 model 任务（交互 chat） |
| Vision worker | 常驻进程 | 领取 vision 任务（图片/PDF） |
| GPU worker | 常驻进程 | 领取 gpu/后台训练任务 |
| agent-service | `data/runtime/agent-service.sock` | 常驻 MaterialsAgent，复用模块和缓存 |
| PaddleOCR 常驻 | `data/runtime/ocr-paddle.sock` | 坐标轴 OCR 常驻服务 |
| Plottracer 常驻 | `data/runtime/plottracer.sock` | 曲线追踪常驻服务 |

启动和检查：

```bash
scripts/local_stack.sh start
scripts/local_stack.sh status
scripts/local_stack.sh restart
scripts/local_stack.sh stop
curl -sS http://127.0.0.1:8090/health
curl -sS http://127.0.0.1:8090/ready
curl -sS http://127.0.0.1:8090/version
curl -sS http://127.0.0.1:8090/metrics
```

`/ready` 不是只看 PID。它会真实连接 7 个 HTTP MCP，执行 `initialize` 和 `tools/list`，并检查 worker 和关键运行状态。这样做是为了修掉“进程活着但工具不可用”的假健康问题。

### 2.3 目录职责

| 目录或文件 | 职责 |
| --- | --- |
| `web/` | Studio、Chat、任务控制台、工具契约页和主题资源 |
| `agent/` | API、路由、job store、worker、agent service、工具注册、trace、contracts、artifact、review |
| `mcp_servers/` | 7 个 MCP Server 适配器和工具实现 |
| `matcurvs_patch/` | MatCurvs 项目专用算法、Plottracer 适配、foreground、adaptive、OCR 后处理 |
| `matcurvs_repo/` 或外部 checkout | 官方 MatCurvs 参考实现，保持 reference，不随意重构 |
| `scripts/` | 启动、评测、训练、生成、维护入口 |
| `deploy/` | MCP registry、Docker Compose、安全配置、PostgreSQL DDL 等迁移骨架 |
| `config.json` | 模型、检索、路径、MatCurvs 运行参数 |
| `data/` | 上传、输出、jobs、文档、缓存、模型数据、runtime socket |
| `eval/` | 评测报告和回归记录 |
| `training_runs/` | checkpoint 和训练结果 |
| `docs/` | 设计、实验和面试文档 |

---

## 3. 端到端请求链路

### 3.1 标准异步链路

```text
1. 浏览器或 CLI 上传文件
   POST /v1/uploads
   返回 upload_xxx.ext

2. 提交任务
   POST /v1/chat
   或 /v1/chat/batch
   或 /v1/tools/run
   或 /v1/jobs
   请求带 X-User-Id / X-Session-Id / X-Request-ID
   API 返回 job_id

3. 入队前资源分类
   agent/request_router.py 只根据输入类型和模式判断 cpu / model / vision / gpu
   不打开附件、不调用模型

4. worker 领取任务
   SQLite BEGIN IMMEDIATE
   按 priority DESC、created_at 领取，避免重复领取

5. 执行
   普通任务：一次性隔离子进程
   agent.chat / agent.batch / tool.run：优先常驻 agent-service
   父 worker 持续 heartbeat、检查 cancel、控制 attempt timeout 和 total deadline

6. 实时进度
   GET /v1/jobs/{job_id}/events
   SSE 事件：status / job_event / result / done
   支持 after_event_id 断点续传

7. 取结果和文件
   GET /v1/jobs/{job_id}/result
   GET /v1/artifacts/{artifact_id}/download
```

### 3.2 幂等与错误边界

- API 返回 `X-Request-ID`。
- `(user_id, request_id)` 幂等：同一个 request_id 重复提交相同 payload 返回原 job，不同 payload 返回 `request_id_conflict`。
- 输入超过限制返回结构化 4xx，未知异常只返回 `request_id` 和 `error_code`，完整 traceback 只写服务端日志。
- 错误分类包括 `timeout`、`model_unavailable`、`input_invalid`、`not_found`、`internal` 等，便于重试策略和排查。

### 3.3 Job 状态机

```text
queued -> running -> succeeded
                  -> failed
                  -> cancelled

running -> queued   （retry_scheduled 或 stale lease 恢复）
```

关键字段：`attempt_count`、`max_attempts`、`heartbeat_at`、`stale_after_seconds`、`total_deadline_seconds`、`retry_at`、`cancel_requested`。

要点：

- 重试不 sleep 阻塞 worker，而是把 `retry_at` 持久化，让 worker 继续处理其他任务。
- queued 取消直接变 cancelled。running 取消写 `cancel_requested=1`，父进程检查后 kill 整个进程组。
- 子进程使用 `start_new_session=True`，超时或取消时 `os.killpg` 杀进程组，避免孤儿进程。
- stale 恢复根据策略重入队、取消或失败，耗尽 attempts 后失败，不会无限循环。
- 当前 SQLite 是单机运行时，PostgreSQL/Redis 迁移契约在 `deploy/`，但没有切换。

### 3.4 入队前路由

`agent/request_router.py` 只做资源提示：

- 图片 + deterministic → `vision`
- 图片 + auto 且明确要求解释 → `model`
- PDF + deterministic → `vision`
- 明确 XRD 峰位或化学式结构问题 → `cpu`
- 开放问答或不明确 → `model`
- batch 全部是图片/PDF 且 deterministic → `vision`，否则 `model`

最终的权威路由在 worker 领取后由 `MaterialsAgent` 完成，避免在 API 层重复判断或打开大文件。

---

## 4. 框架设计与模块调用关系

### 4.1 核心模块表

| 文件 | 负责什么 | 关键点 |
| --- | --- | --- |
| `agent/api.py` | FastAPI 入口、认证、限流、上传、job、SSE、artifact、review | 不执行像素算法，只管理身份、异步任务和结果下载 |
| `agent/request_router.py` | 入队前资源分类 | 不打开文件、不调模型，只给队列提示 |
| `agent/job_store.py` | SQLite 状态机、幂等、claim、retry、stale、operation policy | `BEGIN IMMEDIATE`、`retry_at`、`heartbeat_at` |
| `agent/worker.py` | 父进程调度、heartbeat、cancel、timeout、artifact 注册、常驻服务调用 | 父子进程隔离，进程组管理 |
| `agent/agent_service.py` | 常驻 Unix socket Agent 服务 | 复用 MaterialsAgent、registry 和模块缓存，失败回退一次性子进程 |
| `agent/core.py` | MaterialsAgent 主链路 | 确定性快路径、有界 JSON ReAct、最终回答、数值 verifier |
| `agent/tool_registry.py` | 工具注册与调用 | LazyTool、单一 registry、transport 选择、写工具保护 |
| `agent/tool_contracts.py` | `ToolResultEnvelope` 与工具 policy | 状态、outcome、timeout、attempt、retryable、confidence、review |
| `agent/llm_provider.py` | ChatProvider / QwenProvider | 适配 OpenAI 兼容接口，不绑定具体厂商 |
| `agent/trace_store.py` | 工具调用 trace | 每次 attempt 的耗时、状态、error、retry_reason、fallback、hash |
| `agent/artifacts.py` | 本地内容寻址 artifact store | SHA-256 去重、元数据、单位、坐标空间、下载 |
| `agent/chart_analyzer.py` | 图型分析和 QuestionPlanner | XRD/Raman/XPS/EIS/GCD 的确定性指标 |
| `agent/materials_metrics.py` | `materials-analysis/v1` 分析契约 | 单位、公式、假设、警告、status |
| `agent/cif_library.py` | 本地 CIF 审核库 | pending_review 审核、SHA-256、来源和许可证 |
| `agent/recipe_extractor.py` | PDF 配方抽取草稿 | 规则 + pymatgen 校验，绝不自动写 ELN |
| `agent/review_store.py` | 人工复核队列 | pending / accepted / rejected / changes_requested |
| `mcp_servers/*.py` | 7 个 MCP Server | 各自封装工具、输入 schema、输出 envelope |
| `matcurvs_patch/*.py` | MatCurvs 项目算法 | Plottracer 适配、foreground、adaptive、centerline、embedding、lite fallback |
| `web/` | Studio、Chat、Demo、Tool Registry | 展示产物，不承担后端逻辑 |

### 4.2 一次请求的调用顺序

以图片分析为例：

```text
POST /v1/chat
-> agent/api.py 创建 job
-> agent/worker.py claim job
-> agent/agent_service.py 常驻服务（失败回退隔离子进程）
-> agent/core.py MaterialsAgent.run
-> detect_image_type
-> 用户显式图型冲突检查
-> extract_curves / analyze_xrd_image / analyze_image
-> ToolRegistry -> MCP HTTP 或 in-process
-> mcp_servers.matcurvs_tool 或 materials_calc
-> ToolResultEnvelope
-> trace_store 记录
-> worker 注册 artifact、review、压缩结果
-> SSE 推送状态和 result
-> 用户下载 JSON/CSV/XLSX/overlay
```

---

## 5. 多级模型调用：规则层、LLM 层、视觉层、专用模型

### 5.1 分层的必要性

小模型在自然语言上够用，但不适合做数值和几何判断。4B/14B 文本模型容易把“分析图片”理解成知识问答，或者编造坐标、峰位和材料结论。所以系统把能力分成五层：

| 层级 | 典型组件 | 负责什么 | 不负责什么 |
| --- | --- | --- | --- |
| 规则与确定性层 | request_router、core 快路径、工具 policy、verifier | 输入类型、图型、Figure/panel、化学式、单位、数值校验 | 开放知识解释 |
| 文本 LLM 层 | Qwen3-14B via llama-server | planner JSON、最终回答、显式知识扩展 | 坐标、峰位、物理计算 |
| 视觉 VLM 层 | Qwen2.5-VL-7B、Qwen3-VL-4B | 曲线计数、图型分类、仲裁 | 精确坐标标定、物理公式 |
| 专用检测模型 | Axis YOLO、Legend YOLO、foreground 模型、embedding router | 轴检测、图例遮挡、前景、实例候选 | 通用问答 |
| 传统算法与服务 | OpenCV、PaddleOCR、RapidOCR、Plottracer、BM25、dense、BGE rerank | 像素处理、OCR、曲线追踪、检索排序 | 领域事实判断 |

补充：`config.json` 中模型配置键名仍沿用历史名 `ollama`，但实际 `backend` 是 `llama-server`，文本模型是 `Qwen3-14B-Q4_K_M.gguf`，通过 ChatProvider/QwenProvider 走 OpenAI 兼容接口。不要被旧键名误导。

### 5.2 确定性快路径

在 `agent/core.py` 中，以下情况直接走确定性分支：

- 文本明确 XRD + 化学式 → `predict_xrd_peaks`
- 精确材料实体，如 `NaCl是什么`、`LiCoO2 摩尔质量` → `resolve_material`，不调用 planner LLM
- 明确问电荷中性/价态/组成是否合理，或常规价态检查发现非中性 → 追加 `check_composition_feasibility`（SMACT 规则筛查）
- 纯组成问题 → `parse_composition` + 一次 `search_literature`
- 明显文本知识问题，如是什么、为什么、原理、区别、解释，且不含计算词 → 跳过 planner，直接 `search_literature` 一次
- 图片输入：
  ```text
  detect_image_type
  -> 检查用户显式图型与视觉结果是否冲突
  -> line_chart 或曲线请求 -> extract_curves
  -> XRD/spectrum -> analyze_xrd_image
  -> micrograph -> analyze_image
  ```
  用户明确说 XRD/Raman/XPS/显微图，但视觉结果明显冲突时，返回 `blocked_conflict` 和 `needs_review`，不硬算。
- PDF 输入：
  - 指定 Figure/页或具体 figure → `process_pdf_chart_workflow`
  - 要求整篇、所有图、提取 PDF 中的曲线且未指定 Figure → `process_pdf_document_figures`
  - 从当前问题解析 `requested_family`，不继承历史旧目标
  - 无匹配返回 `needs_selection`、`no_matching_figure` 或 `no_matching_panel_after_extraction`

### 5.3 有界 JSON ReAct

开放问题才走 planner：

```text
question
-> planner 输出 JSON {thought, tool, args}
-> registry 查工具和 policy
-> 执行工具，得到 ToolResultEnvelope
-> 持久化 evidence 和 trace
-> 最多 max_iterations = 3
-> 基于 evidence 用 ANSWER_SYSTEM 作答
-> verifier 检查数字是否可溯源
```

配置：`max_iterations=3`、`max_tries=3`、`retry_backoff_sec=1`、`temperature=0.2`、`think=false`（Qwen3 使用 `/no_think`）。

防重复和防冗余策略：

- 已有可用的 `search_literature` 证据后，不再重复规划搜索。
- 相同 `(tool, args)` 跳过。
- 图片工具已有确定性证据时，跳过重复调用。
- planner 选择 `finish` 但没有文献证据时，自动补一次本地文献检索。
- 最终答案统一经过 `ANSWER_SYSTEM`，模型漏掉来源时自动追加 `[来源: ...]`。

### 5.4 数值 verifier

最终回答里的数字必须能在证据里找到，允许约 1% 误差。为了避免误杀，verifier 会忽略科学标签和上下文中的数字，例如 `Sn 3d5/2`、`C 1s`、`SnO2`、`3:2`、年份 2024/2025。校验失败时，图片知识扩展答案会回退到确定性答案。这一层是把“LLM 解释”与“科学数值”隔开的关键。

---

## 6. MCP：怎么做、怎么响应、为什么用

### 6.1 为什么用 MCP

- **标准协议**：工具发现、输入 schema、结构化输出统一，Codex、Claude、本地 CLI 都可以复用。
- **进程隔离**：不同能力拆成 7 个 server，重型模型和依赖不会互相污染。
- **可审计**：每个工具都有统一 envelope、trace 和 policy。
- **可替换**：文本模型和编排层不关心工具是 in-process、stdio 还是 HTTP，只通过 registry 调用。
- **和 Skill 的区别**：MCP 工具负责确定性计算，Agent 负责选择和编排，Skill 只是给 Agent 的操作指引，不替代工具隔离和输入校验。

### 6.2 7 个 MCP Server 与 41 个工具

| Server | 端口 | 数量 | 工具 |
| --- | --- | --- | --- |
| materials-calc | 8103 | 13 | `analyze_structure`、`validate_units`、`validate_charge`、`validate_recipe_record`、`build_crystal`、`predict_xrd_peaks`、`match_xrd_phases`、`dft_interface`、`md_interface`、`analyze_image`、`detect_image_type`、`analyze_xrd_image`、`analyze_curve_file` |
| materials-document | 8104 | 10 | `extract_pdf_document`、`extract_pdf_recipe`、`extract_pdf_document_mineru`、`extract_pdf_document_docling`、`search_pdf_document`、`find_pdf_figures`、`extract_pdf_figure_curves`、`process_pdf_chart_workflow`、`process_pdf_document_figures`、`process_paper` |
| matcurvs | 8105 | 6 | `extract_curves`、`extract_curves_precision`、`count_chart_curves`、`count_chart_curves_consensus`、`count_chart_curves_cv`、`classify_chart_panel` |
| materials-literature | 8106 | 2 | `search_literature`、`search_online_literature` |
| materials-property | 8107 | 3 | `predict_property`、`discover_materials`、`compare_materials` |
| materials-structure | 8108 | 3 | `parse_composition`、`resolve_material`、`check_composition_feasibility` |
| materials-eln | 8109 | 4 | `record_experiment`、`get_experiment`、`search_experiments`、`record_approval` |

Materials Project 的 REST v2 客户端、密钥、缓存和 bounded retry 保留在
`agent/materials_project.py`，不直接作为 MCP 工具暴露；`agent/materials_capabilities.py`
把读取包装为 `discover_materials`（单材料档案/条件筛选）和 `compare_materials`
（2–10 个材料矩阵）。这两个能力工具挂在现有 `materials-property:8107`，外层
`max_attempts=1`，避免与 Provider
自身重试叠加；不新增 8110，也不暴露底层 CRUD 工具。

### 6.3 通讯方式

- `stdio`：本地 Codex/Claude/CLI 启动 MCP 子进程，适合单用户本机。
- `Streamable HTTP`：8103 到 8109，适合团队私网和 Codex 远程 MCP 配置。
- `inprocess`：本地显式调试或 fallback 模式。
- `auto`：本地栈默认。优先 HTTP MCP，失败时仅 read-only 工具回退 in-process。写工具绝不双执行，避免重复写 ELN 或重复产生副作用。

`mcp_servers/_compat.py` 负责兼容 MCP 1.x FastMCP 和 2.x MCPServer，避免 import 失败后静默退化成“纯函数库”，也就是看起来服务起了但 stdio server 根本没启动。

`agent/tool_registry.py` 使用 `LazyTool` 懒加载：启动时只读 `deploy/mcp_registry.json`，真正调用时才 import。工具注册耗时曾从约 0.59s 降到小于 0.001s。`planner_tool_text()` 只给 planner 工具名、类别和描述，不塞 timeout/retry/read_only，减少上下文噪声。

### 6.4 统一返回：ToolResultEnvelope

```json
{
  "schema_version": "tool-result/v1",
  "tool": "extract_curves",
  "status": "degraded",
  "outcome_class": "degraded",
  "result": {},
  "source": "plottracer",
  "caveat": "x calibrated, y remains pixel",
  "error": null,
  "confidence": 0.75,
  "review_required": true,
  "fallback": {},
  "attempts": 1,
  "duration_ms": 820.0
}
```

状态：`ok`、`degraded`、`partial`、`needs_review`、`error`。
outcome：`success`、`degraded`、`model_failure`、`recognition_failure`、`low_confidence`、`no_match`、`validation_failure`、`internal_failure`。

### 6.5 工具 policy 与重试

工具类别 timeout 示例：

| 类别 | timeout 秒 |
| --- | --- |
| retrieval | 180 |
| property | 120 |
| structure | 30 |
| calculation | 120 |
| validation | 30 |
| simulation | 120 |
| image | 300 |
| document | 900 |
| chart | 900 |
| workflow | 3600 |
| vision | 300 |
| qa | 120 |
| eln | 30 |

规则：

- 默认 read-only 且属于模型相关类别：`max_attempts=2`，只对 `model_failure` 重试。
- 确定性计算和校验：1 次。
- 写操作没有 idempotency key：强制 1 次，绝不自动重试。
- 指数退避加抖动，最多 30s。
- Agent 层 `_call_tool` 记录每次 attempt，trace 里能看见为什么重试、耗时多少、最终用没用 fallback。

Trace 表 `tool_invocations` 通过 `GET /v1/traces/{trace_id}` 查询，字段包括 trace/session/task、step、tool、attempt/max_attempts、duration、status/outcome、error、retry_reason、fallback、confidence、review_required、input_hash/output_hash、result_json。输入只保存 hash，不复制私有原文。

---

## 7. 异步、隔离、降级、Max Try 与延迟优化

### 7.1 异步和隔离

- API 层只入队，不在请求线程跑重任务。
- worker 父进程负责 claim、heartbeat（约每 2s）、取消检测、总 deadline、attempt timeout、stale 恢复、artifact 注册、review 注册。
- 普通任务和重任务走 `agent.job_runner` 一次性子进程，超时/取消 kill 整个进程组。
- `agent.chat`、`agent.batch`、`tool.run` 优先走常驻 Unix socket 子进程，复用 MaterialsAgent、registry 和模块缓存。
- 常驻服务崩溃或启动失败时，回退到一次性隔离子进程。
- 常驻服务默认处理 100 个请求后重启，避免长期运行的内存累积。
- 父 worker 始终掌握 heartbeat、cancel、timeout，性能优化不破坏任务控制。

### 7.2 降级

降级不是简单 repeat，而是换算法或换工具，并且保留来源和限制：

| 场景 | 降级顺序 | 关键标记 |
| --- | --- | --- |
| PDF 解析 | 请求的 backend → PyMuPDF | `fallback`、`source` |
| MatCurvs 曲线 | official_hybrid_enabled=false，默认 Plottracer → Axis YOLO/plot-area → foreground/adaptive → lite → OpenCV peak；显式启用且 checkpoint 可用时才进入 official | `degraded`、`coordinate_space`、`caveat` |
| 坐标轴 | PaddleOCR → RapidOCR 对比 → Axis/plot-area rescue → normalized/pixel | `confidence`、`review_required` |
| 本地检索 | BM25 → 可选 dense → 可选 reranker | 检索算法和来源 |
| 在线文献 | 多 provider 隔离，部分失败 degraded，全失败 error | `corpus_mode=online_open_sources`、`freshness_verified` |

原则：`degraded` 不等于 official，也不能直接拿去算精确物理量。执行生命周期可以成功结束，但 `review_required` 必须展示。

### 7.3 Max Try 分层

| 层级 | 策略 |
| --- | --- |
| LLM 请求 | 只对 timeout、connection、temporary、unavailable 做有界重试 |
| Agent 工具调用 | 按 per-tool policy 和 retryable_outcomes 重试 |
| Worker job | 按 operation policy、retryable_classes、total deadline 重试 |
| 写操作 | 没有幂等键只 1 次，auto transport 不回落 in-process |

不做无界乘法重试：外层 total deadline 兜底，内部重试次数保持低，避免一个失败请求放大成几十次模型调用。

### 7.4 缓存与延迟优化

缓存 key 全部围绕内容哈希和配置版本，避免“旧缓存污染新逻辑”：

- `curve_count_cache.json`：按图片 SHA-256 缓存曲线计数。
- `calibration_cache.json`：坐标标定缓存。
- `semantic_cache.json`：语义绑定缓存。
- `trajectory_cache/*.json`：轨迹缓存，key 包含图片 SHA、K、checkpoint、提取配置、semantic version、source fingerprint。
- 命中 trajectory cache 后仍用当前代码重算语义绑定、峰分析、契约和 overlay，不直接复用旧派生逻辑。
- `MATCURVS_CACHE_ROOT` 可以指向空目录做严格冷缓存评测。
- BM25 索引约 46MB，按路径、mtime、size 缓存。
- 文献查询 LRU 128，key 包含 query、top_k、索引 mtime 和 size、语义状态。

历史实测数据（随环境和缓存变化，面试时说明是历史测量）：

| 优化点 | 优化前 | 优化后 |
| --- | --- | --- |
| 工具注册懒加载 | 约 0.59s | 小于 0.001s |
| 常驻 Agent 整笔缓存 job | 首次冷启动约 1.91s | 同服务第二次约 0.41s，单次常驻请求约 0.20s |
| 工具调用 | in-process 约 29ms | MCP HTTP 约 109ms，整笔缓存 job 都约 1.8s |
| NaCl 问答 | 重启后首次约 0.92s | 同服务约 0.24s |
| 文献 MCP | 冷调用加载模型 7.6 到 8.0s | 预热后新查询约 0.29s，LRU 约 0.4ms |
| Si 2p 同图分析 | 首次 46.3s | 第二次 19.8 到 25.2s，trajectory cache 约 2.0s |
| 大结果压缩 | 40-artifact 重放 59,567 bytes | 31,511 bytes，下降 47.1% |
| 大结果序列化 | 4.575ms | 0.556ms |
| 单图 job | 约 73KB | 约 13KB |

其他优化：

- 浏览器不再轮询 job，而是 SSE。SSE 每 0.1s 读一次小索引状态，15s keep-alive，支持断点续传。
- 前端 trace 展开时才拉详情，图片进入视口才加载，上传并发 3。
- MatCurvs 同步进度由 `progress_file` 写入 `data/runtime/tool-progress/<trace_id>.json`，Agent 线程每 0.1s 读取并桥接 SSE，工具不直接写 job DB。
- 异步 job 阶段来自真实执行点，不伪造百分比。

---

## 8. Artifact、Trace、Review 与结果压缩

### 8.1 Artifact

`LocalArtifactStore` 是内容寻址存储：

- SHA-256 去重 blob。
- artifact ID 带用户和任务身份，下载时校验归属。
- 完整元数据、来源、单位、坐标空间、confidence、caveat 保留在 artifact。
- job result 只保留轻量 artifact 引用。

Worker 在写 job 前会先删除重复点集再归一化，涉及 `pixel_points`、`real_points`、`x_real_y_pixel_points`、`points`、`x_real_y_points`、`normalized_points`，同时保留 `panel`、`label`、`series`、`confidence`、`stats`、`csv_file`、`excel_file` 等元数据。`update_job(..., include_result=False)` 避免写完大 JSON 又立即解码。`LocalArtifactStore.count()` 不再截断 500。

### 8.2 Trace

每次工具调用都写 trace，用户可以从 job 结果拿到 `trace_id`，再用 `GET /v1/traces/{trace_id}` 展开查看。trace 是排查“为什么慢、为什么降级、重试了几次、最后用了哪个工具”的第一入口。

### 8.3 Review

SQLite `review_store` 和 `/v1/reviews` 支持：

- 状态：`pending`、`accepted`、`rejected`、`changes_requested`
- `corrections_json` 不覆盖原 artifact，保留原始结果和人工修订
- 上传的 CIF 默认 `pending_review`，审核通过后才进入默认 XRD，审核并入统一 review 队列，`scope=cif_phase`

---

## 9. 关键业务链路

### 9.1 材料实体与公式

```text
NaCl是什么
-> 规则识别精确材料实体
-> resolve_material
-> 组成、别名、电荷中性判断、本地结构候选
-> 直接回答
```

材料实体走确定性路径，不调用 planner LLM。`parse_composition` 基于 pymatgen 解析化学式，返回真实元素、质量和摩尔质量。`check_composition_feasibility` 用 SMACT 4.0.2 做价态、电荷中性和电负性规则筛查：通过不代表热力学稳定或可合成，失败也不能单独证明材料不存在。该工具会先展示 `pymatgen_sp` 保守候选，再补请求集合的额外候选；`solution_counts` 保存完整候选数，`returned_candidate_count` 保存实际返回数，`max_solutions` 只截断展示而不改变结论或用总数冒充返回数。候选使用 `wiki` 低可信集合时会强制复核，只有保守和请求集合都为空时才回退宽集合，且回退结果保持 `feasible=null`。`validate_charge` 校验用户显式给出的氧化态。`predict_xrd_peaks` 只基于本地审核 CIF 和可选 Materials Project，不凭化学式猜晶胞。

### 9.2 图片与谱图

```text
图片
-> detect_image_type（启发式，不使用 ML）
-> 用户显式图型冲突检查
-> line_chart / 曲线请求 -> extract_curves
-> XRD/spectrum -> analyze_xrd_image
-> micrograph -> analyze_image
-> answer_mode 决定是否补充知识
-> artifact / trace / review
```

`answer_mode`：

- `deterministic`：只用结构化结果和模板。
- `auto`：普通请求不额外 RAG，明确要求解释、原理或知识库才检索。
- `knowledge`：图片后总是做本地 RAG，但 LLM 不得改数值。

### 9.3 PDF 图表 workflow

```text
PDF
-> PyMuPDF 默认解析，Docling/MinerU 可选
-> caption 门禁、Figure/panel 路由
-> 图型家族过滤
-> 曲线提取 / 标定 / 峰分析
-> analysis contract / overlay / CSV / XLSX / JSON
```

要点：

- 默认 PyMuPDF，速度快。历史解析 benchmark：PyMuPDF 1.96s/PDF，Docling 91.76s，MinerU 28.83s。
- 结构图 caption gate 会排除非曲线结构图，避免把示意图当数据图。
- 修复过旧 Figure 2 污染、浅色背景 panel 漏检、panel 数与 caption 对账。
- 无匹配时返回 `needs_selection`、`no_matching_figure` 等明确状态，不硬算。
- Figure 8 历史结果 panel a 8/10、b 10/10、c 8/10，保留部分结果并标记 `degraded` + `review_required`，自动 K 标 `automatic_curve_count_unconfirmed`。

### 9.4 本地与在线文献

- 本地 RAG：BM25 + dense/RRF + BGE rerank，BGE 模型为 `BAAI/bge-reranker-v2-m3`，embedding 为 `Qwen3-Embedding-0.6B`。实际路径以 `search_literature` 返回为准，失败时显式降级。
- 在线检索：`search_online_literature` 默认不联网，显式调用才请求 OpenAlex、Crossref、arXiv、Europe PMC。
- 在线 provider 单 provider 隔离、并发超时、限流、4MB 限制、DOI/标题去重、round-robin 合并。
- 部分失败 `degraded`，全失败 `error`，结果带 `corpus_mode=online_open_sources` 和 `freshness_verified`。

### 9.5 配方抽取与 ELN

`extract_pdf_recipe`：

```text
PyMuPDF -> 实验段落 -> 规则抽取 -> pymatgen 公式校验 -> recipe draft
```

- 输出 `materials-agent/recipe-draft/v1`，始终是 `draft`，带页码 evidence。
- 自动生成 `eln_record_preview`，但绝不自动写 ELN。
- 温度、时长限定在各自工艺子句，前驱体和溶剂不混淆。
- 扫描版 PDF 文本为空时不凭空抽取。
- 策略是先规则加审核积累数据，不一开始训练专有模型。

ELN 写工具支持 `idempotency_key`，审批通过 `record_approval` 记录。

### 9.6 材料曲线计算

`analyze_curve_file` 由 `agent/chart_analyzer.py` 和 `agent/materials_metrics.py` 做确定性计算，并附加 `materials-analysis/v1` 契约：

- XRD：2θ、d-spacing（θ=2θ/2）、Gaussian/Lorentzian/Pseudo-Voigt 拟合、FWHM、Scherrer。默认 λ=1.5406Å、K=0.9，必须报告假设。仪器 FWHM 大于等于实测 FWHM 时拒绝计算。
- Raman：D/G height/area、基线、窗口。不把非碳峰硬套 D/G。
- XPS：峰位、相对峰高。峰高不是面积，没有基线或拟合不能报价态比例。
- EIS：无频率轴只做 Nyquist 几何近似。无真实 Ω 返回 `insufficient_input`，不冒充等效电路拟合。
- GCD：需要真实时间、电流、质量、时间单位，`C=IΔt/(3.6m)`，缺参数拒绝，全曲线积分不等于可逆比容量。
- SEM/显微图：无比例尺保留 null 字段，只出像素域，有比例尺才算 μm 和 D10/D50/D90。

### 9.7 CIF 物相库

`agent/cif_library.py`：

- 上传默认 `pending_review`，审核通过才进默认 XRD。
- SHA-256 去重，原文件不可变，来源和许可证必填。
- 支持 COD、AFLOW、OQMD、JARVIS 等免费离线或公开源。
- Materials Project 作为内部可读 Provider，显式读取 API key；`predict_xrd_peaks`
  可在显式指定 MP 结构时复用，不单独开放 8110。
- ICSD 是商业库，不内置。
- 导入脚本 `scripts/import_cif_library.py`。

---

## 10. 踩坑与修复

| 现象 | 根因 | 解法 |
| --- | --- | --- |
| 小模型把“分析图片”答成知识问答 | 文本模型不懂文件路由 | 图片先走确定性 `detect_image_type` 和图型分派 |
| planner 工具清单和 registry 漂移 | 工具说明写了两处 | 单一 `deploy/mcp_registry.json`，planner 只读 registry |
| stdio MCP 看起来启动但没有工具 | MCP 2.x 与旧 FastMCP import 不兼容，静默失败 | `mcp_servers/_compat.py` 兼容 1.x 和 2.x |
| `/ready` 假健康 | 只检查 PID，不检查工具协议 | 真连 7 个 HTTP MCP，执行 initialize 和 tools/list |
| 重试乘法爆炸 | 每层各自重试且没有总预算 | LLM、tool、job 多层有界，外层 total deadline 兜底 |
| 写工具重复执行 | auto transport 失败后回落 in-process | 只有幂等键或明确幂等才重试，写工具不双执行 |
| job JSON 太大，UI 和 SQLite 变慢 | 点集直接塞进 job result | 点集放 artifact，job 只存引用，先压缩再序列化 |
| 浏览器界面慢 | 轮询和全量拉取 | 改 SSE、trace 展开才拉、图片进视口才加载、上传并发 3 |
| 任务卡在 running | 进程退出但 lease 没释放 | heartbeat、stale_after、requeue_stale_jobs、total deadline |
| 数值被模型编造 | 答案直接来自 LLM | 工具证据 + ANSWER_SYSTEM + 数值 verifier + 失败回退 |
| PDF 图被错选 | caption 和 Figure 路由不严 | caption 门禁、Figure/panel 路由、图型家族过滤、结构图 gate |
| 浅色 panel 漏检 | 背景切分阈值不稳定 | 浅色背景 panel 修复，panel 数与 caption 对账 |
| OCR 只标 x 轴不够 | 只读 x 不代表 y 可读 | 每轴 tick 数、单调性、残差、confidence 门禁 |
| 图例污染轨迹 | legend key 被当曲线 | Legend YOLO mask 仅用于 Plottracer raster |
| XRD 出现 Raman D/G 模板 | 图型指标串模板 | ChartAnalyzer 按 family 输出，不跨图型乱套 |
| 系列名含 `/` 导致导出错误 | `C/2` 被当路径分隔 | 导出文件名路径安全化，失败回退 CLI，4 个冷基线失败恢复 |
| 文档里把 S3/PostgreSQL 说成已上线 | 迁移骨架和运行时混淆 | 明确当前 SQLite + 本地文件，迁移只具备 DDL 和契约 |

---

## 11. 当前运行快照怎么读

面试现场可以打开：

```bash
curl -sS http://127.0.0.1:8090/ready
curl -sS http://127.0.0.1:8090/version
curl -sS http://127.0.0.1:8090/metrics
curl -sS http://127.0.0.1:8090/v1/operations
```

`/ready` 重点看：7 个 MCP 是否 ready，41 个工具是否可发现，cpu、model、vision、gpu 四个 Worker 是否 alive；`vision_model=true` 只表示模型文件存在，不代表 GPU 健康。

`/metrics` 是实时快照，不是永久 benchmark。快照里会看到 jobs total、succeeded、failed、cancelled、error_classes、stale_running、artifacts。面试时不要背某个时刻的数字，应该说“演示前查一次，重点看 stale_running 和 error_classes”。

`/v1/operations` 用来展示每种 operation 的 timeout、max_attempts、total_deadline、stale_after、retryable_classes。它证明可靠性策略不是写在文档里，而是运行时可查的。

---

## 12. 面试讲解顺序与高频问题

### 12.1 推荐代码走读顺序

```text
1. agent/api.py                 对外入口、SSE、认证、artifact
2. agent/request_router.py      入队资源分类
3. agent/job_store.py           SQLite 状态机、幂等、claim、retry、stale
4. agent/worker.py              子进程、heartbeat、cancel、artifact、常驻服务
5. agent/agent_service.py       常驻复用与回退
6. agent/core.py                确定性路由、planner、tool loop、verifier
7. agent/tool_registry.py       LazyTool、单一 registry、transport
8. agent/tool_contracts.py      ToolResultEnvelope、policy
9. mcp_servers/                 7 个 server 封装
10. mcp_servers/matcurvs_tool.py 提取级联、缓存、fallback
11. matcurvs_patch/             项目算法和后处理
12. agent/chart_analyzer.py     图型和 QuestionPlanner
13. agent/materials_metrics.py  物理契约
14. agent/cif_library.py / recipe_extractor.py / review_store.py
```

### 12.2 高频问题

**为什么不让 LLM 直接算？**
科学数值必须可复核。LLM 适合规划和解释，不适合保证峰位、坐标、单位和公式正确。确定性工具让结果可以追到代码、算法和输入。

**为什么同时要 Agent 和 workflow？**
Agent 决定“做什么”，workflow 定义“按什么固定顺序做”。PDF 找图和曲线提取内部步骤固定，确保可复现。Agent 只负责选能力和组织证据。

**为什么用 MCP？**
标准工具发现、schema、进程隔离和跨客户端复用。MCP 让 Codex 和网页、CLI 共用同一套工具，不复制逻辑。

**怎么控制幻觉？**
确定性工具优先、结构化 evidence、schema 校验、数值 verifier、显式 caveat、source 和 trace、人工 review。

**怎么做长任务？**
异步 job、worker heartbeat、取消、总 deadline、有界重试、stale lease 恢复、SSE 和轻量 artifact。

**怎么保证重试安全？**
分层重试，只重试瞬时错误。写工具没有 idempotency key 只执行一次。写工具在 auto transport 下不回落 in-process。

**当前是不是生产级？**
运行形态已经具备生产骨架：认证、限流、异步、trace、artifact、review、降级。但当前仍是单机 SQLite + 本地文件，官方 MatCurvs checkpoint 不全，科学质量还受 OCR、坐标标定、物相库覆盖和人工复核约束。面试时要诚实区分“工程形态”和“生产迁移”。

更详细的 MatCurvs 模型训练与评测见 `docs/interview/06_MATCURVS_OPTIMIZATION_CN.md`，演示脚本和现场操作见 `docs/interview/07_INTERVIEW_DEMO_PLAYBOOK_CN.md`。
