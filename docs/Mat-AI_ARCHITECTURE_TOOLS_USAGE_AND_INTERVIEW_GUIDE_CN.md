# Mat-AI 总架构、工具、功能、使用与面试准备指南

更新日期：2026-12-21  
项目目录：`/root/autodl-tmp/mat-ai/projects/material-agent`  
定位：当前版本的总 README、使用手册、故障边界说明和面试材料  
范围：Agent 编排层、Mat-AI Studio、REST/SSE、SQLite 任务系统、7 个 MCP Server / 41 个工具、MatCurvs 图谱链路、PDF 与批处理、RAG、部署运维、测试验收和面试问答

> 阅读原则：本文所有“当前能力”都以本机代码、MCP 注册表和实际测试为准。历史报告中的数字会明确标为历史指标；没有真实坐标或被安全门禁拦截的结果，不会被包装成成功推理。

> **2026-12-22 当前快照：** 仓库全量回归 `755 passed, 5 warnings, 21 subtests passed`，`agent/tests` 为 `624 passed, 4 warnings`；当前为 7 个 MCP / 41 个工具 / 4 个资源 Worker（cpu、model、vision、gpu）；Hold90 v93 auto-K 为 55/90=61.11%，v95 与 P0/P1/P2 为 oracle-K，不能混用；Test100 v97 为 100/100 valid、ok=66、degraded=34，无像素 GT，不报 LR/IoU；RTX 3090 冷重启后空载 5/5 通过，但加载约 12832 MiB 后立即出现显存回读损坏，单进程 16 GiB 测试也在约 11.68 GiB 处失败；当前节点已停止待迁移，VLM 安全降级。
>
> 配套文档：`docs/interview/04_AGENT_ARCHITECTURE_INTERVIEW_GUIDE.md`、`docs/interview/05_AGENT_FULL_CHAIN_CN.md`、`docs/interview/06_MATCURVS_OPTIMIZATION_CN.md`、`docs/interview/07_INTERVIEW_DEMO_PLAYBOOK_CN.md`、`docs/interview/08_AGENT_FOLDER_AND_CALL_CHAIN_CN.md` 和 `docs/interview/mat_ai_agent_architecture.html`。

---

## 1. 一句话定位与 30 秒介绍

Mat-AI 是一个面向材料科研人员的本地多模态分析 Agent。它把自然语言对话、论文 PDF、XRD/Raman/XPS/FTIR/UV-Vis/EIS/GCD/显微图、材料结构计算、Materials Project 查询、ELN 和实验曲线计算，统一到一个可追踪的任务系统里。

面试时可以这样介绍：

> Mat-AI 不是“把问题全部丢给大模型”。底层是 FastAPI + SQLite 持久化任务 + 按资源分类的 Worker，中间是 ReAct 风格但带确定性早路由的 Agent，下面通过 7 个 MCP Server 暴露 41 个可审计工具。曲线提取、寻峰、坐标标定、配方校验、XRD 计算和文献检索优先走确定性路径；Qwen 只负责开放式意图规划、归纳、翻译和知识扩展。每个结果都带坐标空间、置信度、来源、降级原因、trace 和可下载 artifact；需要人工判断的结果进入 review queue。为了提升速度，OCR、Plottracer 和 VLM 都做成共享常驻服务；为了可靠，关键工具具备投影/校验、超时、有限重试、降级和安全早退。

这个系统的目标不是替代科研判断，而是把“查、读、抽、算、复核、留档”连成闭环，减少重复操作，并明确标出结果可信到什么程度。

---

## 2. 当前运行快照

### 2.1 服务与模型

| 项目 | 当前配置/状态 |
| --- | --- |
| 主对话模型 | 本地 `Qwen3-14B-Q4_K_M.gguf`，由 `llama-server` 提供 OpenAI 兼容接口 |
| 模型 Provider 边界 | `agent/llm_provider.py` 中的 `ChatProvider` / `QwenProvider` |
| VLM 配置 | Qwen3-VL-4B、Qwen2.5-VL-7B；当前主机显存完整性门禁会拦截并降级 |
| RAG | BM25 + Qwen3-Embedding-0.6B + RRF + BGE reranker；实际执行哪些阶段必须看 `meta` |
| Web/API | FastAPI；`dual` 模式同时提供 `8090` 本机免 Key 与 `8091` API Key 鉴权 |
| 页面 | `/studio`：工作台；`/chat`：对话；`/demo`：任务控制台；`/demo/tools`：工具清单；`/docs`：OpenAPI |
| 持久化任务 | SQLite：任务状态、事件、重试、心跳、取消和持久化 trace |
| 实时推送 | SSE：`GET /v1/jobs/{job_id}/events` |
| 进程隔离 | `dual` 模式 2 个 API 入口 + 4 个资源 Worker + 7 个 MCP 进程 + 共享 OCR/Plottracer 服务 |
| 当前 MCP 口径 | 7 个 Server / 41 个工具 |
| 当前测试结果 | 仓库全量 `755 passed, 5 warnings, 21 subtests passed`，`agent/tests` `624 passed, 4 warnings`；含 GPU 安全门禁、三模式、隧道守护、曲线追踪 next-layer 和训练数据置信度分流 |

### 2.2 四个资源 Worker

| Worker | 资源类 | 典型任务 | 隔离目的 |
| --- | --- | --- | --- |
| `agent-worker-cpu` | `cpu` | 组成解析、校验、结构构建、曲线计算、文档检索 | 重型 GPU/VLM 任务不阻塞纯计算 |
| `agent-worker-model` | `model` | 文本对话、论文组织、通用问答 | 文本请求不排在图像任务后面 |
| `agent-worker-vision` | `vision` | 图谱分析、PDF 图表工作流、VLM 前后处理 | OCR/图像解析与文本队列分离 |
| `agent-worker-gpu` | `gpu` | 曲线提取、训练/评测等显式 GPU 操作 | 控制 GPU 任务的独立并发边界 |

交互任务的优先级高于批处理：`/v1/chat` 使用高优先级，批量任务使用较低优先级，避免大 PDF 或大批量图片把实时问答堵死。

### 2.3 常驻共享服务

| 服务 | 通信 | 解决的问题 |
| --- | --- | --- |
| `ocr-paddle` | Unix socket `data/runtime/ocr-paddle.sock` | 避免每个请求重新启动 PaddleOCR、重复加载 PP-OCRv5 |
| `plottracer` | Unix socket `data/runtime/plottracer.sock` | 固定 CPU 亲和性与线程数，避免追踪器冷启动和 CPU 抢占 |
| `mcp-matcurvs` | `127.0.0.1:8105/mcp` | 复用 MatCurvs 模型、缓存和 VLM 准入控制 |
| `mcp-materials-literature` | `127.0.0.1:8106/mcp` | 复用 BM25、embedding、dense index、reranker 与结果 LRU |
| 其他 MCP Server | `8103`、`8104`、`8107`、`8108`、`8109` | 保留边界清晰且可独立启动的领域能力 |

共享服务的收益是“每台主机只加载一次模型”，代价是会成为并发争用点，因此必须保留并发上限、队列、超时、准入检查和明确的降级原因。

---

## 3. 总架构：从浏览器到证据与附件

```text
浏览器 / Studio / 手机 / API 客户端
  │  HTTP + SSE（X-API-Key / X-User-Id / Session）
  ▼
FastAPI（agent/api.py）
  ├─ 上传、ZIP 安全解压、认证、限流、错误脱敏
  ├─ 创建 Job，选择资源类与优先级
  └─ SSE 推送状态、重试、阶段、完成和取消
        │
        ▼
SQLite Job Store（agent/job_store.py）
  ├─ queued / running / needs_review / succeeded / failed / cancelled
  ├─ attempt_count、retry_at、heartbeat、总时限
  └─ durable events + trace 关联
        │
        ▼
按资源类运行的 Worker（agent/worker.py）
  ├─ 普通文档/计算任务
  ├─ 图谱与 PDF 工作流
  └─ MaterialsAgent（agent/core.py）
        ├─ 确定性请求路由（agent/request_router.py）
        ├─ 有界 Planner + 工具结果校验 + 引用整理
        └─ LazyTool（agent/tool_registry.py）
              ├─ in-process 直接调用
              ├─ MCP stdio
              └─ MCP Streamable HTTP
                    │
                    ▼
7 个 MCP Server / 41 个工具
  ├─ 文献、结构、属性、计算
  ├─ 图谱/曲线
  ├─ PDF/文档
  └─ ELN
        │
        ▼
结构化结果 + trace + Artifact（JSON/CSV/XLSX/PNG/ZIP）
        │
        ├─ SSE 回传前端
        └─ SQLite / 本地文件 / 可选 PostgreSQL+Redis+对象存储
```

核心闭环：

```text
输入 → 路由 → 工具执行 → 结构化证据 → 验证/引用 → 展示 → Artifact 下载 → 复核/留档
```

---

## 4. 关键概念：Agent、Workflow、Tool、MCP、Skill、Artifact

### 4.1 Agent

Agent 是 `agent/core.py` 中的 `MaterialsAgent`。它负责：

1. 理解输入中是否含图片、PDF、化学式、计算意图或知识扩展意图；
2. 在必要时调用 Qwen 生成受约束的工具计划；
3. 执行确定性工具，并把结果规范化；
4. 对数值做来源验证，防止模型编造；
5. 组织中文答案、引用、限制说明和后续操作。

Agent 不等于大模型。它是“路由 + 规划 + 执行 + 校验 + 组织”的编排层，模型只是其中一个可调用组件。

### 4.2 Workflow

Workflow 是固定顺序的多步业务流水线。例如 PDF 图表工作流：

```text
页码检索 → 图注绑定 → panel 切分 → 图型识别 → 曲线提取 → 坐标标定 → 峰/QA → 打包
```

Workflow 适合步骤明确、顺序稳定、需要中间产物可审计的任务；它不依赖大模型自由决定下一步。

### 4.3 Tool

Tool 是可调用的原子能力，例如 `parse_composition`、`predict_xrd_peaks`、`extract_curves`。它有：

- 输入/输出 JSON Schema；
- 类别、只读/写属性、幂等性；
- 超时、重试上限和回退语义；
- 结构化 envelope：`status`、`data`、`caveat`、`error`、`provenance`、`review_required`。

### 4.4 MCP Server

MCP Server 是工具的服务边界。它把一组领域相关工具通过标准协议暴露出来，让 Agent 可以用同一种方式发现和调用。

本项目有 7 个 Server。Server 之间不直接共享内部状态；同一工具在进程内、stdio 或 HTTP 传输下保持相同输入输出契约。

### 4.5 Skill

本项目的“Skill”是面向任务的操作规程/能力包，说明某类问题应该如何提示、路由、调用工具和验收；它不是新的推理模型。当前核心能力已固化在确定性路由、Workflow 和 Agent 规则中，以降低随机性。

### 4.6 Artifact

Artifact 是可下载、可复用的结构化产物：`extraction.json`、逐曲线 CSV/XLSX、overlay 图、PDF panel 原图、`paper.md/json`、`workflow_summary.json`、`document.json` 和 ZIP bundle。它们形成训练数据、复核记录和审计证据链。

### 4.7 Trace

Trace 记录一次 Agent 运行中每个步骤的工具名、输入摘要、耗时、状态、重试原因、结果摘要和引用。用于回答三个问题：

1. 答案由哪个工具和哪份数据支持？
2. 为什么走了降级或复核？
3. 慢在模型、工具、队列还是文件 IO？

---

## 5. 请求如何流转

### 5.1 普通对话

```text
POST /v1/chat
→ route_request 先按输入类型/模式选资源类
→ 创建 job（SQLite）
→ 对应 Worker claim
→ MaterialsAgent 执行
   ├─ 清晰公式/结构化问题直接走确定性工具
   ├─ 图片/PDF 走专用工作流
   └─ 开放问题调用 Qwen，必要时使用本地 RAG
→ 规范化答案与来源
→ 保存 result/events/trace
→ SSE 推送完成
```

### 5.2 图片请求

```text
上传图片 → /v1/chat 或 /v1/tools/run
→ 图型识别/路由
→ extract_curves / analyze_image / analyze_xrd_image
→ 坐标空间与质量门禁
→ 专用 Analyzer（XRD/Raman/XPS/EIS/GCD/UV-Vis/Micrograph/Generic）
→ 图表卡片 + 结论 + 可靠性 + CSV/XLSX/JSON/overlay
```

### 5.3 PDF 请求

```text
上传 PDF → /v1/chat 或 /v1/chat/batch
→ PyMuPDF 文本/图片抽取，必要时 MinerU/Docling
→ 页码检索和图注绑定
→ Figure / panel 候选排序
→ 每个 panel 进行分类与曲线工作流
→ 论文摘要 + 中英结构化信息 + 曲线坐标/峰位 + ZIP
```

### 5.4 批量文件

```text
POST /v1/chat/batch 或 /v1/upload/archive
→ 单批限制（20 个附件；ZIP 最多 50 个成员且仅 PDF/图片）
→ 每个文件独立创建子任务和结果
→ 服务端限流/队列控并发
→ 汇总 success/degraded/failed 清单和 bundle ZIP
```

单文件失败不会抹掉同批其他结果。

### 5.5 Tool Lab 调用

```text
GET /v1/mcp/registry 获取实时 schema 和 policy
→ 前端动态生成表单
→ POST /v1/tools/run
→ 创建 tool.run job
→ 通过统一 LazyTool 调用任意注册工具
→ SSE 返回 envelope 与 artifact
```

---

## 6. 7 个 MCP Server 与 41 个工具

### 6.1 总览

| MCP Server | 默认地址 | 工具数 | 主要职责 |
| --- | --- | ---: | --- |
| `materials-calc` | `127.0.0.1:8103/mcp` | 13 | 结构、单位、价态、XRD、图像、曲线计算、DFT/MD 模板 |
| `materials-document` | `127.0.0.1:8104/mcp` | 10 | PDF 解析、配方抽取、图注/Figure、Panel、论文工作流 |
| `matcurvs` | `127.0.0.1:8105/mcp` | 6 | 曲线提取、精提取、VLM 计数、CV 计数、Panel 分类 |
| `materials-literature` | `127.0.0.1:8106/mcp` | 2 | 本地文献检索、显式在线文献检索 |
| `materials-property` | `127.0.0.1:8107/mcp` | 3 | 性质预测、材料发现、多材料对比（含 MP provider） |
| `materials-structure` | `127.0.0.1:8108/mcp` | 3 | 组成解析、材料解析、成分可行性筛查 |
| `materials-eln` | `127.0.0.1:8109/mcp` | 4 | 实验记录、查询、审批留痕 |
| **合计** |  | **41** | 7 个边界清晰的 Server |

注意：Materials Project 是 `materials-property` 背后的可选 provider，不是独立 MCP Server；系统没有 8110 端口。

### 6.2 `materials-calc`（13）

| 工具 | 作用 | 输入/输出重点 | 边界 |
| --- | --- | --- | --- |
| `analyze_structure` | pymatgen 解析化学式 | 元素、原子数、质量分数、摩尔质量 | 组成计算不等于物相存在 |
| `validate_units` | Pint 量纲校验/换算 | 数值、单位、预期量纲、目标单位 | 量纲正确不代表数据正确 |
| `validate_charge` | 氧化态与电荷中性检查 | 化学式、价态表、容差 | 依赖显式价态假设 |
| `validate_recipe_record` | 配方/ELN draft 合同校验 | 化学式、温度、时长、步骤结构 | 合同校验不替代实验评估 |
| `build_crystal` | ASE 构建常见晶体 | 元素、结构名、晶格常数 | 仅内置结构族 |
| `predict_xrd_peaks` | 从本地 CIF / 可选结构计算 Cu Kα XRD | 峰位 2θ、相对强度、物相来源 | 计算 XRD 不等于实验强度；无 Amorphous/仪器展宽 |
| `match_xrd_phases` | 观测峰与本地已审核 CIF 比对 | 候选物相、匹配误差、覆盖度 | 只能匹配本地已审核库 |
| `analyze_image` | 显微图颗粒/晶界分析 | 粒度代理、边缘、比例尺状态 | 无可靠比例尺不能给 μm |
| `detect_image_type` | 判定 line chart / spectrum / micrograph | 图型、置信度、理由 | 启发式分类，可进人工复核 |
| `analyze_xrd_image` | 从 XRD 图提取峰位 | 像素/标定后的 2θ、峰表 | 无轴标定时只有像素域 |
| `dft_interface` | 生成 VASP/DFT 任务模板 | 化学式、泛函、任务、参数模板 | 只生成模板，本机不跑 DFT |
| `md_interface` | 生成 MD 任务模板 | 化学式、系综、温度、参数模板 | 本机不跑大体系长时间 MD |
| `analyze_curve_file` | 解析已数字化曲线并计算专业指标 | XRD/Raman/XPS/EIS/GCD 等契约化结果 | 不做原始仪器格式解析 |

### 6.3 `materials-document`（10）

| 工具 | 作用 | 输出重点 |
| --- | --- | --- |
| `extract_pdf_document` | PyMuPDF 提取文本与嵌入图 | 页文本、图片、来源页码 |
| `extract_pdf_document_mineru` | MinerU 可选解析 | 结构化 Markdown/图 |
| `extract_pdf_document_docling` | Docling 可选解析 | 结构化文本/figures |
| `search_pdf_document` | 已解析文档的 BM25 页检索 | 命中页与片段 |
| `find_pdf_figures` | 查找带图注 Figure 和候选 panel | Figure、图注、页码、图片绑定 |
| `extract_pdf_figure_curves` | 单 Figure 的 panel 切分、分类和曲线提取 | panel、曲线、坐标、artifact |
| `process_pdf_chart_workflow` | 页码检索→图注→panel→曲线→QA 全链路 | 选中 Figure、panel 结果、ZIP |
| `process_pdf_document_figures` | 批量处理整篇论文所有 Figure | 汇总清单、逐 panel artifact |
| `extract_pdf_recipe` | 从实验部分抽取配方/工艺 draft | 配方、步骤、证据页码、ELN preview |
| `process_paper` | 统一论文工作流 | 摘要、Figure 目录、曲线、配方 draft、bundle |

### 6.4 `matcurvs`（6）

| 工具 | 作用 | 备注 |
| --- | --- | --- |
| `extract_curves` | 主曲线提取链路 | Plottracer / lite / CV / hybrid / 坐标标定 / 专业后处理 |
| `extract_curves_precision` | 精度优先的 seeded foreground 配置 | 更重，适合可等价的复杂图 |
| `count_chart_curves` | 本地 Qwen-VL 曲线计数 | GPU 不安全时安全降级 |
| `count_chart_curves_consensus` | 双 VLM 保守共识计数 | 不一致时标记复核 |
| `count_chart_curves_cv` | 独立 CV 计数信号 | 图例、长跨度和颜色簇，不依赖 VLM |
| `classify_chart_panel` | 图型和材料数据 taxonomy 分类 | 把 XRD/Raman/XPS/EIS/GCD 等路由到专用 Analyzer |

### 6.5 `materials-literature`（2）

| 工具 | 作用 | 默认策略 |
| --- | --- | --- |
| `search_literature` | 本地文献检索 | BM25；配置可用时叠加 dense/RRF/rerank；结果 `meta` 必须显示真实路径 |
| `search_online_literature` | 在线开放源检索 | 显式触发，逐 provider 隔离；网络/超时失败不会冒充本地结果 |

### 6.6 `materials-property`（3）

| 工具 | 作用 | 说明 |
| --- | --- | --- |
| `predict_property` | 预测给定公式的目标属性 | 返回预测值、模型来源和误差边界 |
| `discover_materials` | 按元素、带隙、稳定性、晶系、hull energy 等筛选 | Materials Project / 本地 provider |
| `compare_materials` | 2–10 个材料多性质矩阵对比 | 明确缺失值、权衡和来源 |

### 6.7 `materials-structure`（3）

| 工具 | 作用 |
| --- | --- |
| `parse_composition` | 化学式元素、计量、质量分数和摩尔质量 |
| `resolve_material` | 从公式/名称解析组成与本地物相证据 |
| `check_composition_feasibility` | SMACT 电荷与电负性可行组合筛查；不是稳定性或可合成性证明 |

### 6.8 `materials-eln`（4）

| 工具 | 作用 | 写入约束 |
| --- | --- | --- |
| `record_experiment` | 持久化规范化实验、样品、测量和证据 | 写操作；建议幂等键 |
| `get_experiment` | 读取单个实验、测量与审批 | 只读 |
| `search_experiments` | 按标题、样品、配方、结果搜索 | 只读 |
| `record_approval` | 记录 accept/reject/changes_requested | 写操作；需审批身份和幂等键 |

---

## 7. 八个 Studio 入口与端到端逻辑

### 7.1 对话

**用户动作**：输入文字，上传图片/PDF，选择自动、确定性或知识扩展模式。  
**逻辑**：`submit_chat` → `route_request` → Worker → `MaterialsAgent` → 确定性工具或 Qwen → 验证/引用 → SSE → artifact。

核心原则是“先省后贵”：

1. 能由公式、校验、曲线工具直接回答的问题，不先问大模型；
2. 只有开放问题、复杂计划和答案组织才调用 Qwen；
3. 知识扩展按需触发本地 RAG，不把所有问题都塞进检索；
4. 本地库不足时明确说明“服务器暂不支持/本地未收录”，再用通用知识时加未经本地文献核验的标识。

### 7.2 MP 材料库（材料发现 / 材料档案）

**入口**：一个导航入口，两个业务页签。

- 材料发现：调用 `discover_materials`；
- 材料档案：调用 `resolve_material` / `parse_composition` / `predict_property`；
- 多材料并排比较：调用 `compare_materials`。

输出包含 `material_id`、化学式、晶体系统、带隙、稳定性/形成能等字段及 provider 来源。当 Materials Project 不可用时，界面必须明确显示 provider 错误，不能把本地静态数据标成实时 MP 数据。

### 7.3 批量文件

**入口**：一次上传多张图、多个 PDF 或一个 ZIP。  
**链路**：上传/安全解压 → `submit_chat_batch` 或 `submit_paper_batch` → 逐文件 job → 汇总 → bundle。

设计要点：

- 每个文件独立结果，单文件失败不影响整批；
- 图片做曲线/峰位/可靠性，PDF 做摘要/图注/图表；
- 下载包只放必要结果：`summary`、逐项 JSON/CSV/XLSX、overlay/panel 和总 manifest；
- 单批上限和 ZIP 成员白名单用于控制内存、队列和攻击面。

### 7.4 图谱分析

**入口**：选择普通曲线、XRD、Rietveld、Raman、XPS、FTIR、UV-Vis 或显微图模板。  
**链路**：

```text
上传 → 图型识别/指定模板 → extract_curves 或 analyze_image
→ 坐标空间判断 → 专业 Analyzer → 质量门禁 → 卡片/文字/文件
```

展示顺序是“先核心图表与峰指标，后简洁结论与边界”，避免大段重复说明淹没结果。

### 7.5 XRD 模拟

**两个功能**：

1. 本地已审核 CIF 的 Cu Kα 模拟衍射峰；
2. 基于结构/MP `material_id` 的可选计算源。

链路：`GET /v1/xrd/phases` → 选择物相 → `predict_xrd_peaks` → 峰位/强度表/图。

上传 CIF 会先进入待审核区，经人工 `accept` 后才进入默认物相库。这是为了防止未经来源/许可核验的 CIF 污染模拟结果。

### 7.6 文献检索

**链路**：`search_literature` → BM25 / 可选 dense retrieval → RRF → 可选 reranker → 证据片段与来源。

关键接口字段是 `meta`：

```json
{
  "algorithm": "hybrid/rrf/bm25...",
  "dense_available": true,
  "reranker": true,
  "degraded": false
}
```

界面必须展示真实模式。若只跑 BM25，不能宣传成完整向量检索 + reranker。在线检索是单独显式动作，不与本地常态检索混淆。

### 7.7 曲线计算

**输入**：MatCurvs 导出的 CSV/JSON，而不是原始仪器二进制文件。  
**链路**：解析曲线 → 选择任务（XRD/Raman/XPS/EIS/GCD/UV-Vis）→ `analyze_curve_file` → 指标与契约。

典型计算：

- XRD：峰位、FWHM、Bragg d-spacing、Scherrer 估算；
- Raman：D/G 峰位、峰高比/面积比、基线方法；
- XPS：峰拟合、面积占比与背景方法；
- EIS：Nyquist 几何近似、可选 Randles-CPE 拟合；
- GCD：比容量、能量密度、库仑效率（依赖真实质量/电流/时间/支路）。

### 7.8 工具实验室

通过 `/v1/mcp/registry` 动态生成全部 41 个工具表单。适合：

- 演示某个工具的原始合同；
- 调试 MCP 输入输出；
- 在不改前端的情况下发现全部工具；
- 验证超时、重试、降级、trace 和 artifact。

写工具和共享 GPU 服务不会在 HTTP 失败后静默回退到另一条通道执行，避免双写和重复占显存。

更细的入口说明见 [STUDIO_ENTRY_LOGIC_AND_TOOLS_CN.md](STUDIO_ENTRY_LOGIC_AND_TOOLS_CN.md)。

---

## 8. MatCurvs 图谱提取链路

### 8.1 总体流程

```text
图片
→ 图型/面板识别
→ 坐标轴/图例/材料标注 OCR
→ 曲线数量估计（指定 K / VLM / CV / 历史策略）
→ 曲线追踪（Plottracer / lite / foreground / instance router）
→ 颜色、图例、标记、尖峰、虚线、散点、堆叠等修复
→ 坐标标定与方向判断
→ 专业 Analyzer 寻峰和物理计算
→ 证据融合、质量门禁、overlay 与导出
```

### 8.2 图型与特殊形态

当前已覆盖并持续回归的形态包括：

- 普通多曲线 line chart；
- XRD / Rietveld（Sim、Exp、Difference、Bragg ticks）；
- Raman、XPS survey、XPS 分峰；
- FTIR 透过率/吸收、UV-Vis；
- EIS Nyquist、GCD 充放电曲线；
- marker/散点图、堆叠曲线、同色曲线、交叉线；
- 虚线、尖峰、近重合曲线；
- SEM/TEM/纤维显微图（独立显微分析路径，不冒充曲线图）。

### 8.3 坐标空间——绝对不能混淆

| 坐标空间 | 含义 | 允许的结论 |
| --- | --- | --- |
| `real` | x、y 都有可验证物理刻度 | 可做依赖 x/y 单位的物理计算 |
| `x_real_y_pixel` | x 有物理刻度，y 只有像素/相对位置 | 可报峰位、x 范围；不可报绝对强度、积分面积 |
| `pixel` | 没有可靠轴标定 | 只可做像素几何/趋势，不可冒充 eV/degree/nm |
| `normalized_manual` | 归一化手工/模板坐标 | 只用于形状/相对趋势，不能直接物理解释 |

x 轴方向由 OCR 刻度推断：XPS 常从高结合能到低结合能递减，不能默认递增。没有可靠 y 刻度时，输出会明确 `y_axis_real=false`。

### 8.4 专业输出

| 图型 | 确定性输出 | 硬边界 |
| --- | --- | --- |
| XRD | 2θ 峰位、相对强度、可选 d-spacing、Bragg 反射、Scherrer 参数提示 | 无真实 2θ 不报物理峰位；Scherrer 仅近似；不能冒充 Rietveld Rwp/相含量 |
| Raman | 峰位、相对峰高/面积、D/G 比、基线方法 | 只有碳材料窗口才谈 D/G；需要声明高度比还是面积比 |
| XPS | 峰位、相对峰高；可选分峰拟合/面积占比 | 峰高不是元素含量或价态比例；定量需背景、灵敏度因子和拟合假设 |
| EIS | Nyquist 几何 Rs/Rct 估计；有频率时 Randles-CPE 候选拟合 | 无频率不能做真实阻抗拟合；候选模型不唯一 |
| GCD | 容量、能量密度、库仑效率 | 必须有真实电流、活性物质质量、时间/电压单位和明确充放电区间 |
| UV-Vis | 吸收/透过特征与峰位 | 无光子能量/厚度/浓度信息不做带隙/定量结论 |
| SEM/TEM | 颗粒/边缘/纤维统计 | 没有可靠比例尺只给像素代理，不报真实粒径 |

专业规则集中说明见 [MATERIALS_ANALYSIS_CONTRACT.md](MATERIALS_ANALYSIS_CONTRACT.md)。

### 8.5 相对官方 MatCurvs 的优化

官方链路提供了骨干算法、权重和数据规范，但本项目围绕科研可用性增加了以下工程层：

1. **入口与闭环**：REST、SQLite job、SSE、artifact、review queue 和 trace；
2. **确定性图型与分析器路由**：XRD/Raman/XPS/EIS/GCD/UV-Vis/显微图各有输出契约；
3. **坐标安全门禁**：OCR/轴定位/方向/刻度一致性/无 y 轴边界；
4. **多引擎融合**：官方风格模型、Plottracer、lite CV、foreground/instance router 与证据排序；
5. **SR 与长尾图像修复**：marker、散点、虚线、尖峰、交叉、堆叠、图例绑定；
6. **共享常驻服务**：OCR/Plottracer/VLM 模型一次加载，跨 Worker 复用；
7. **质量与评测规范**：冷缓存隔离、五段评测、图型/坐标/曲线/峰位不混报；
8. **安全降级**：模型/坐标/GPU 不可用时明确退回确定性路径或拒绝计算。

已有记录包括：冷缓存隔离评测、Hold-90 五段评测、Test100 批量验证和若干真实样本回归。历史数字必须连同 K 策略、缓存条件和 GT 范围一起引用，不能只摘一个“LR”当自动准确率。详见 [interview/06_MATCURVS_OPTIMIZATION_CN.md](interview/06_MATCURVS_OPTIMIZATION_CN.md) 和 [P0_P1_P2_OPTIMIZATION_20261220.md](P0_P1_P2_OPTIMIZATION_20261220.md)。

### 8.6 遮挡端点、相切交叉、自动 K 与图例全局绑定

2026-12-21 新增的 next-layer 规则全部由几何/证据条件触发，不依赖文件名、样本
hash 或固定坐标：

1. **长遮挡桥接**：同色片段只有在右片段开头与左片段末端外推一致、局部斜率兼容，
   且桥接走廊内没有第三条活跃轨迹时才合并；缺失列只做线性插值，并把缺口像素数、
   残差、斜率和置信度写入 `occlusion_bridges`，不冒充原始观测。
2. **相切/交叉身份修复**：重叠窗口前后分别估计延续方向，只有交换后尾部明显降低
   双侧外推误差，且两条尾部本身确实分开时才交换；每次事件写入
   `tangent_identity_repairs`。
3. **自动 K 仲裁**：不传 K 的独立 lite 像素轨迹仍为主证据；图例 OCR、颜色组、
   XPS survey 规则和结构容量只作辅助。只有至少两个非主来源一致、且分数裕量足够
   时才允许覆盖独立像素 K，结果写入 `count_evidence` 和 `auto_k_arbiter`。
4. **图例标签全局一一绑定**：OCR 标签与曲线候选构造完整代价矩阵，用带显式
   unmatched dummy 的 Hungarian 求全局最优，避免两个标签抢占同一曲线或强绑到不相
   关轨迹；每条绑定保留 `assignment_margin_px` 和第二候选。

这些规则通过合成边界测试、对抗片段测试和单曲线审计字段验证；当前没有新增带人工
真值的全量 LR/IoU 结果，不能把单元测试或旧 v95 oracle-K 指标写成新规则的准确率。

### 8.7 模型与数据工程经验

- 合成数据解决样式和遮挡多样性，但真实论文图仍是外观锚点；
- seed 派生必须用稳定哈希，避免 RNG 碰撞导致样本重复；
- 训练/验证按论文或 Figure 分组，避免同一图风格泄漏；
- 前景模型只给 union foreground，实例分离仍需路由与后处理；
- 负结果必须保留：未过门槛的 centerline、embedding、segmenter 等不能包装成上线收益；
- 缓存必须带语义版本，规则/提示词/模型/输出契约变化后旧缓存失效。

真实抽取结果转训练数据时，使用 `scripts/select_training_data.py` 按
`foreground_mask / x_axis / curve_count / label_binding / instance_identity`
五个任务分别分级，不把 `overall_confidence` 当概率，也不把遮挡桥接插值点当真实
可见像素。详细门槛、输出格式和无需标注/必须标注的能力边界见
[TRAINING_DATA_CONFIDENCE_POLICY_CN.md](TRAINING_DATA_CONFIDENCE_POLICY_CN.md)。

---

## 9. GPU 显存完整性门禁与 VLM 安全降级（重要）

### 9.1 真实根因

本轮先用代码检查确认 Qwen3-VL 的占位 mask 校验存在一次可避免的大布尔索引，最初看似是模型/transformers 兼容问题。继续做硬件级读写回环后得到更本质、可复现的证据：

1. CPU 向 256 MiB 缓冲写入全 `0x00`；
2. H2D 复制到 GPU，同步后再 D2H 复制回 CPU；
3. 至少 171 个字节返回 `0x55`；
4. 512 MiB 时出现 342 个 `0x55`；
5. 改为写入 `0xAA`，相同位置返回 `0xFF`；
6. CUDA warm-up 和时钟调整后仍复现，GPU 没有可用 ECC 报告。

结论：当前主机 RTX 3090 存在 **显存数据完整性故障**。损坏会波及模型权重、布尔 mask、`nonzero` 索引和中间张量，表现为 CUDA illegal memory access、模型加载失败，或不报错但结果算错。它不是提示词、图片、模型权重版本、OOM 或高温问题。2026-12-22 冷重启后的最新复测中，空载 256 MiB 回环 5/5 通过；加载 `llama-server` 和 GPU MCP、占用 `12832 MiB` 后，探针第一次就出现 171 个字节从 `0x00` 变为 `0x55`；停止全部 GPU 服务后，单进程占用 16 GiB 的测试在第 1 轮失败，在全局偏移 `12,541,366,300` 字节（约 11.68 GiB）处出现 `0x00 → 0x04`。因此单次空载通过不能视为健康，重启也不能修复；详细记录见 [GPU 显存完整性与新节点验收](GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)。

同样的故障还会影响跑在该卡上的 `llama-server`（Qwen3-14B），所以当前主机上的文本推理也需要硬件健康验证后才能用于正式结论。

### 9.2 软件修复

新增：

- `matcurvs_patch/vision_compat.py`
- `scripts/check_gpu_memory_integrity.py`
- `agent/tests/test_gpu_memory_integrity.py`

修改：

- `mcp_servers/matcurvs_tool.py`
- `agent/tests/test_vision_runtime_guards.py`

修复包含两层：

1. **Qwen-VL 占位校验兼容**：不再为了 `.numel()` 做 `inputs_embeds[mask]` 的大型布尔索引，直接用 `placeholder_count * hidden_size` 校验，mask 转 contiguous 后再进入 forward。
2. **加载前 GPU 完整性预检**：256 MiB / 两种字节模式回环；失败时立即阻断 VLM 加载，记录清晰 `gpu_memory_integrity_failed`，转入 OpenCV/CV 降级，避免损坏扩散到 CUDA 上下文并拖垮后续工具。

验证命令：

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/check_gpu_memory_integrity.py --json
```

故障节点在完整 GPU 服务加载后复测得到 `status=failed`、`mismatch_count=171`、
`expected=0x00`、`observed=0x55`，退出码为 1；单进程 16 GiB 隔离测试还在
`global_offset=12541366300` 得到 `expected=0x00`、`observed=0x04`。损坏字节数和
读回值会随执行略有变化。空载 5/5 通过只说明低占用区域暂时正常，不能当作整卡健康。

### 9.3 当前行为与最终建议

- 当前主机已停止 Agent、`llama-server` 和隧道，等待迁移到健康 GPU；代码中的安全降级逻辑保留，用于未通过门禁的节点避免继续污染 CUDA 状态。
- 当前主机不能宣称 VLM 推理已验证成功；这必须等健康 GPU。
- 降低显存占用可能暂时避开故障区域，但 CUDA 分配位置不受控制，不能作为修复，也不能用于正式结果。
- 更换 GPU 或迁移节点后，必须依次通过空载 16 GiB/256 MiB、加载文本模型、加载全部 Agent GPU 服务、加载完整 Qwen-VL 四道门禁，才可重新对外提供链接。

---

## 10. 文献 RAG 与事实边界

### 10.1 实际检索链路

配置上的目标是：

```text
BM25 + Qwen3-Embedding dense + RRF + BGE reranker
```

实际执行必须以返回 `meta` 为准。例如 `algorithm=tfidf-bm25-v1`、`dense_available=false`、`reranker=false` 表示本次只走了 BM25，不能描述成完整 hybrid。

### 10.2 两种文献库不要混淆

1. **本地静态文献/术语快照**：由 Agent 服务器提供，不自动代表实时最新进展，也不代表使用者机器上的数据；应直白说明“Agent 服务器当前本地库未收录/暂不支持在线最新检索”。
2. **显式在线开放源检索**：用户明确选择 `search_online_literature` 时，逐 provider 请求并隔离失败；可返回 live 标记，但不与本地快照混作同一来源。

### 10.3 实体校验

对人物、团队、机构、化学式和图谱标签做实体校验：

- 问题中的实体必须与证据中的实体一致；
- 不能把相近名字、相近化学式或同主题论文硬归给目标实体；
- 没有依据就明确“未找到”，不编造；
- 本地库无结果但需要常识时，回答标记为“通用知识，未经本地文献核验”。

### 10.4 为什么 Agent 会“想调两次 search_literature”

旧问题来自不同 stage/answer mode 走了两套决策，对同一工具重复规划。修复方向是：

1. 确定性路由先处理明确的公式/图谱/文献问题；
2. Planner 只拿到允许工具和当前上下文；
3. 同一 trace 内对相同参数/相同工具做调用去重；
4. `auto` 与 `deterministic` 共享稳定早路径，不因模式名造成重复调用；
5. trace 中保留“为何跳过重复调用”，避免静默消失。

---

## 11. PDF、图表与论文批处理

### 11.1 为什么以前 PDF 会失败

典型原因：

1. PDF 没有文本层，纯 PyMuPDF 抽不出足够上下文；
2. 图注/Figure 绑定失败，只抽到正文；
3. 图像型曲线进入 VLM/MatCurvs，遇到模型/GPU/坐标门禁；
4. 路径不存在、不是 PDF、文件损坏或权限错误；
5. 多图排版中 panel 切分异常；
6. 超时/队列拥塞或模型显存不足。

### 11.2 当前策略

- 先本地轻量解析，必要时才启用 MinerU/Docling；
- 先按图注检索相关页面，避免整篇全图盲跑；
- 单 panel 失败不会污染其他 panel；
- panel 切分异常可退回整图；
- 图表结果必须标明坐标空间和可靠性；
- 配方抽取只生成 ELN draft，不自动写 ELN；
- 写 ELN 必须另走 `record_experiment`，并保留人工审批路径。

### 11.3 中英结构化输出

单篇 PDF 输出按层级组织：

```text
论文概览
一句话结论
关键结论（中英对照）
材料与元素
实验条件与量化信息
方法与表征
图表与曲线
可靠性与限制
```

英文结论先由确定性抽取得到，再在自动模式下对有限字段进行源文约束的中文译述；禁止补充原文不存在的材料、数字或机理。前端将标题、材料/元素、实验条件、限制、来源和指标做语义配色，正文使用安全文本节点渲染。

### 11.4 产物精简原则

默认只保留：

- 每篇/每图必要 JSON 与 CSV/XLSX；
- 1 张 panel 原图与 1 张 overlay（需要时）；
- 汇总 `document.json` / `workflow_summary.json` / `paper.md`；
- 最终 ZIP。

不把临时日志、重复中间图或每一个调试文件都塞进下载列表。

---

## 12. 异步任务、SSE、重试、降级与取消

### 12.1 任务状态

```text
queued → running → succeeded
                 ├→ needs_review
                 ├→ failed
                 └→ cancelled
```

每次执行记录 `attempt_count`、`heartbeat_at`、`timeout_seconds`、`retry_at`、错误类别与持久化事件。Worker 崩溃后，过期 lease 可回到队列；后端不是只靠内存字典保存任务。

### 12.2 为什么会“轮询 13 次”

旧页面通过定时查询 job result/status，因此一个 15–30 秒任务会产生多次 HTTP 轮询。现在改为 SSE 长连接，由服务端在状态/阶段变化时推送 `status`、`retry_scheduled`、`completed` 等事件，并保留心跳和断线重连。`/v1/jobs/{id}` 仍可用于调试，但前端正常流程不再依赖轮询。

### 12.3 重试与 Max Try

重试不是“任何错误都再试三次”。当前分两层：

1. **工具 envelope policy**：依据工具类别、只读/幂等、可重试 outcome 决定工具级尝试；
2. **Job policy**：依据资源类型、任务类型、总 deadline、剩余时间和错误类别决定是否重新入队。

例如：

- 只读模型类工具可在 `model_failure` 时有限重试；
- `matcurvs.extract` 的 job policy 允许最多 2 次，针对 `timeout`/`model_unavailable`；
- 普通确定性校验通常 `max_attempts=1`，避免无意义重试；
- 写操作只有显式幂等保障时才可重试；
- 如果重试等待会超过总 deadline，则直接失败并说明原因，不拖延到永不结束。

### 12.4 降级不是统一“失败”，而是能力边界变化

典型降级：

| 场景 | 降级动作 | 必须展示 |
| --- | --- | --- |
| Dense embedding/reranker 不可用 | 退回 BM25 | 实际 `algorithm/meta` |
| PaddleOCR 不可用 | RapidOCR/其他轴标定回退 | 标定来源与置信度 |
| Plottracer 不可用 | lite/CV/foreground 或像素峰提取 | 提取来源与坐标空间 |
| Qwen-VL 不可用/GPU 不完整 | `count_chart_curves_cv` 或规则计数 | 计数来源、是否需复核 |
| y 轴无刻度 | `x_real_y_pixel` | 不报绝对强度 |
| 无真实轴 | `pixel`/`normalized_manual` | 不做物理计算 |
| 移动端/网络不稳 | SSE 重连、单文件独立失败 | 错误码与 `retryable` |

### 12.5 取消与心跳

前端“取消”写入 `cancel_requested`，Worker 在安全点终止并写入 `cancelled`。心跳用于识别 Worker 僵死；过期的 running job 可恢复到队列，避免任务永久卡住。

### 12.6 失败分类

常见错误类型：

- `insufficient_input`：缺电流、质量、时间单位、真实坐标等；
- `pdf_not_found` / `pdf_parse_failed`：文档问题；
- `model_unavailable` / `model_failure`：模型问题；
- `timeout`：单次或总 deadline；
- `gpu_memory_integrity_failed`：硬件完整性门禁；
- `cancelled`：用户取消；
- `internal`：未归类的服务端错误。

API 错误必须脱敏，只返回稳定错误码、`request_id`、是否可重试，不泄露密钥、环境变量或完整堆栈。

---

## 13. 性能、缓存与常驻服务

### 13.1 为什么慢

图谱任务的耗时主要来自：

1. 首次加载 OCR/VLM/Plottracer/embedding/reranker；
2. VLM 计数或图型识别；
3. 多曲线追踪与后处理；
4. PDF 页面渲染/文本层缺失；
5. 多曲线/多面板串行或 GPU 争用；
6. 旧版前端轮询造成的“看起来慢”；
7. 硬件故障后反复 CUDA 报错/重启；
8. 不必要的 LLM 调用和重复工具调用。

### 13.2 已经做的优化

- OCR/Plottracer/VLM 常驻共享，避免每请求冷加载；
- 请求按资源类分 Worker，交互优先级高于批处理；
- 确定性快速路径，能算就不问 LLM；
- Lazy Registry，首次真正调用才导入可调用工具；
- 工具结果、模型状态、语义结果分层缓存，并带语义版本；
- 只读工具优先 HTTP，必要时按策略回退；写/共享服务不静默双执行；
- SSE 替代轮询，降低页面开销和任务状态延迟；
- 静态资源 gzip、图片延迟加载、artifact 折叠、trace 按需展开；
- 文档/结果精简，减少磁盘和下载负担；
- GPU 预检快速失败，避免反复 CUDA 故障拖慢整个 Worker。

### 13.3 缓存治理

缓存不是越多越好，必须满足：

1. key 包含输入哈希、工具版本、规则版本、模型/权重版本和关键参数；
2. 冷启动评测必须开启禁用历史轨迹缓存或使用独立空目录；
3. 评估报告区分“历史暖缓存命中”和“同请求内复用刚写入的语义结果”；
4. 规则/提示词/模型/输出结构变化时淘汰旧缓存；
5. 评测时检查 `trajectory_cache_hits=0`，否则不能声称冷启动。

### 13.4 当前主机上的预期性能边界

健康服务、无重任务争用时，短任务应走确定性路径；VLM/长 PDF 会更慢。当前 GPU 存在间歇性显存损坏，Qwen-VL 会在完整性预检阶段快速退出并降级，而不是在加载后反复触发 CUDA 错误。当前主机不具备给出可靠 VLM 性能基准的前提，必须换健康 GPU 后重测。

---

## 14. 通信、部署、认证与安全

### 14.1 三种工具传输

| 模式 | 适用场景 | 特点 |
| --- | --- | --- |
| `inprocess` | 本机简单、低延迟调用 | 直接 Python 调用；默认 |
| `mcp_http` | Worker 与独立 MCP 进程分离 | Streamable HTTP；可接入远程/容器 MCP |
| `auto` | 优先 HTTP、按策略回退 | 普通只读工具可回退；写工具与共享 GPU Server 禁止静默双执行 |

另有 stdio MCP 供 Codex/Claude/CLI 启动本地 Server，与 Web 的 HTTP/SSE 不是同一种通信。

### 14.2 local、api 与 dual 三种部署模式

**local 模式**：只启动 8090，本机免 API Key。

```bash
scripts/local_stack.sh restart local
```

- 默认 loopback 开发，不强制 API Key；
- 仍会加载外部数据源所需的环境密钥；
- 适合本地演示和调试，不应直接暴露公网。

**api 模式**：只启动 8090，但业务 API 与 MCP 都强制 API Key。

```bash
export MATERIAL_AGENT_API_KEY='replace-with-long-random-token'
export MATERIAL_AGENT_REQUIRE_AUTH=true
scripts/local_stack.sh restart api
```

- 除公开健康页/静态壳外，业务 API 要求 `X-API-Key`；
- Session ID 只是会话关联，不是认证；
- 远程暴露应放在 HTTPS 反向代理后，并限制来源、速率和上传大小。

**dual 模式**（当前）：同时保留本机体验和远程鉴权入口。

```bash
$PY scripts/init_api_key.py
scripts/local_stack.sh restart dual
```

```text
127.0.0.1:8090   agent-api         local 免 Key，仅本机使用，不能映射公网
127.0.0.1:8091   agent-api-public  API Key 强制鉴权，外网只映射这个端口
```

- 两个入口共享同一 SQLite job 数据库、四个 Worker 和 artifact/trace/review/ELN；
- 8091 的凭据由独立启动器从 `data/runtime/security.env` 读取，不出现在进程命令行；
- `dual` 模式下 8103–8109 的 MCP 仍只监听 loopback；外网只映射 8091；
- 若外部 MCP client 要直连 Server，应改用 `api` 模式并单独设计受控网络，不能在
  `dual` 中暴露 MCP 端口；
- 验证矩阵：8090 无 Key `200`；8091 无 Key `401`；8091 带 Key `200`。

密钥放在环境变量或受控密钥文件（例如 `data/runtime/security.env` 的运行时配置），不写进源码、文档或日志。Materials Project、在线文献等 provider 凭据也是同样的 secret 路径管理。

### 14.2.1 一键外网分享与无感 API Key

为了做临时外部演示，同时避免让接收方手工复制 API Key，项目提供
`scripts/share_studio.sh`。它把当前部署通过 Tunnelmole 暴露出去，并在 `dual`
模式下把隧道指向受鉴权的 `8091`：

```bash
scripts/share_studio.sh share
# 可选：只输出基础地址，不输出自动附带令牌的完整链接
scripts/share_studio.sh share --base-only
scripts/share_studio.sh status
scripts/share_studio.sh url
scripts/share_studio.sh resume
scripts/share_studio.sh stop
```

脚本输出 `public_base_url`、`public_studio_url` 和
`one_click_studio_url`。其中 `one_click_studio_url` 采用 URL fragment：
`https://<public>/studio#access_token=<token>`。浏览器请求页面时不会把 `#` 后面的
内容发给服务器，因此 token 不进入 HTTP 访问日志；页面加载业务脚本前先执行
`/assets/mat-ai-access-bootstrap.js`，把 token 写入 Studio/Chat 各自使用的
`localStorage` 键，再调用 `history.replaceState` 把 fragment 从地址栏清除。后续
API、上传、SSE 推送和 artifact 下载都从本地存储读取 `X-API-Key`，用户不需要填写
任何 API Key 输入框。

这并不是关闭鉴权：`8091` 的无令牌请求仍返回 `401`，one-click 链接只是对首次
本地保存 token 的自动化。隧道由独立常驻 `scripts/tunnelmole_daemon.py` 管理，
`local_stack.sh restart` 不会停止它，因此普通更新不会主动换地址；客户端退出时
守护按有界指数退避重连。免费 Tunnelmole 仍只提供随机域名，主机重启、显式停止或
底层随机会话重建后仍可能变化。真正固定地址应使用付费预订子域
（`MATERIAL_AGENT_TMOLE_SUBDOMAIN`）、Cloudflare Named Tunnel，或固定公网主机
反向代理。由于 one-click 链接等价于持有有效凭据，应只私下发送；使用
`scripts/init_api_key.py --force` 并重启 `dual` 可以轮换密钥、使旧链接失效。
外部隧道不得指向免鉴权的 `8090`。

验收时应同时确认 `/studio` 为 `200`、引导脚本为 `200`、
`/v1/operations` 无令牌为 `401`、带令牌为 `200`。本机 `local_stack.sh`、
`share_studio.sh` 和页面静态外壳都不保存用户私钥到源码或日志；运行时密钥仅位于
权限为 `0600` 的 `data/runtime/security.env` 或进程环境变量。

### 14.3 安全基线

- 上传文件名随机化，限制类型/大小/数量；
- ZIP 防路径穿越、成员数量和白名单；
- 速率限制、身份校验和 `request_id`；
- 日志与错误响应做 secret redaction；
- HTML 内容通过 `textContent` 类安全渲染，避免工具文本注入 HTML；
- 写操作区分只读/非只读和幂等；
- 外部来源必须保留来源、时间和可用性边界。

### 14.4 本地、容器与生产迁移

单机 SQLite 适合本地演示与轻量并发。生产迁移路径已预留：

- SQLite → PostgreSQL；
- 进程内队列/Worker → Redis/任务队列；
- 本地 artifact → 对象存储；
- 本地 llama-server/MCP → 独立模型服务/MCP 服务；
- 一套反向代理处理 TLS、域名、限流与静态资源。

迁移细节见 [SQL_AND_STORAGE_DEPLOYMENT.md](SQL_AND_STORAGE_DEPLOYMENT.md) 与 [PRODUCTION_MIGRATION_PLAIN_LANGUAGE.md](PRODUCTION_MIGRATION_PLAIN_LANGUAGE.md)。

---

## 15. 常用启动、检查与使用命令

### 15.1 定义路径

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python
```

### 15.2 启停与健康检查

```bash
scripts/local_stack.sh start
scripts/local_stack.sh restart local
scripts/local_stack.sh restart api
scripts/local_stack.sh restart dual
scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready | $PY -m json.tool
curl -fsS http://127.0.0.1:8090/version | $PY -m json.tool
```

`dual` 模式下额外检查 `http://127.0.0.1:8091/ready`；外网隧道、AutoDL 自定义
服务或公网反代必须指向 8091，不能指向无认证的 8090。

关键页面：

```text
http://127.0.0.1:8090/studio
http://127.0.0.1:8090/chat
http://127.0.0.1:8090/demo/tools
http://127.0.0.1:8090/docs
```

### 15.3 文本 CLI 示例

```bash
$PY scripts/demo_cli.py \
  --question "NaCl的结构和配位数是什么" \
  --answer-mode auto \
  --show-trace
```

```bash
$PY scripts/demo_cli.py \
  --question "LiFePO4的组成电荷中性吗" \
  --answer-mode deterministic \
  --json \
  --show-trace
```

### 15.4 图片 CLI 示例

```bash
$PY scripts/demo_cli.py \
  --question "分析上传的图谱，提取曲线、峰值和可靠性" \
  --image data/uploads/web-chat-user/upload_example.jpg \
  --answer-mode auto \
  --show-trace
```

### 15.5 PDF CLI 示例

```bash
$PY scripts/demo_cli.py \
  --question "简要概述论文，提取有价值的图表与曲线" \
  --pdf data/uploads/web-chat-user/upload_paper.pdf \
  --answer-mode auto \
  --show-trace
```

### 15.6 REST + SSE 示例

提交：

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: web-chat-user' \
  -d '{"message":"NaCl是什么","answer_mode":"auto","session_id":"local-test"}' \
  | $PY -m json.tool
```

记下返回的 `job_id`，订阅：

```bash
curl -N -H 'X-User-Id: web-chat-user' \
  http://127.0.0.1:8090/v1/jobs/JOB_ID/events
```

预期事件顺序包含 `status`、阶段/重试信息、最终 `result` 和 `done`。

### 15.7 工具直调

```bash
curl -sS http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: web-chat-user' \
  -d '{
    "tool_name": "resolve_material",
    "arguments": {"query": "氯化钠", "max_candidates": 3},
    "session_id": "tool-test"
  }' | $PY -m json.tool
```

### 15.8 MCP 与注册表

```bash
curl -sS -H 'X-User-Id: web-chat-user' \
  http://127.0.0.1:8090/v1/mcp/registry | $PY -m json.tool

$PY scripts/mcp_client_demo.py
```

### 15.9 健康 GPU 的显存检查

```bash
$PY scripts/check_gpu_memory_integrity.py --json
```

只有退出码 0 且 `ok=true`，才适合继续验证 Qwen-VL 加载和推理。

---

## 16. 测试体系与验收口径

### 16.1 回归测试

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
/root/autodl-tmp/local-llama/venv/bin/python -m pytest agent/tests -q
```

当前全量结果：

```text
755 passed, 5 warnings, 21 subtests passed
```

覆盖重点：

- Agent 路由、工具计划、去重、引用与数值验证；
- REST、认证、错误码、限流、SSE、取消；
- SQLite job、重试、deadline、heartbeat、幂等；
- MCP 注册表、传输、fallback 与 max try；
- MatCurvs 坐标、颜色、legend、marker、虚线、尖峰、同色/交叉、峰后处理；
- XRD/Raman/XPS/EIS/GCD/UV-Vis/显微图专业边界；
- PDF 图注、panel、批量、bilingual brief、recipe draft；
- RAG、实体 grounding、在线/本地边界；
- GPU 内存完整性与 Qwen-VL 安全拦截；
- Studio 静态资源和语义渲染。

### 16.2 运行状态验收

`/ready` 应显示：

- `ready=true`；
- 7 个 MCP Server ready；
- `worker_cpu/model/vision/gpu` alive；
- uploads/outputs/artifacts/jobs 目录可写；
- 模型和 checkpoint 状态明确。

### 16.3 功能 smoke 矩阵

```bash
$PY scripts/agent_smoke_matrix.py
```

在故意包含重型工具的测试中，也可执行：

```bash
$PY scripts/agent_smoke_matrix.py --include-heavy \
  --tools extract_curves extract_curves_precision \
          count_chart_curves count_chart_curves_consensus \
          classify_chart_panel
```

当前主机上的合理结果是：确定性 `extract_curves=ok`；VLM 工具在完整性门禁失败时返回 `degraded`，而不是 CUDA 崩溃。健康 GPU 节点应进一步验证完整 VLM 成功路径。

### 16.4 图谱质量评测要分五段

不要把不同对象混成一个总分：

1. 自动 K：是否不靠人工给曲线数；
2. 坐标轴：x/y 是否真实、置信度与刻度误差；
3. 图例绑定：覆盖与绑定置信；
4. 曲线结构：在 oracle-K 条件下的轨迹 LR/IoU（若引用，必须写清 oracle-K）；
5. 峰位/QA：有 GT 时才算准确率，无 GT 只能写“有输出”。

同时记录严格冷启动条件：`preexisting_cache_panels=0`、`trajectory_cache_hits=0`、每个 panel 使用独立空缓存目录。

---

## 17. 代码结构、解耦与项目专属标记

### 17.1 关键目录

| 路径 | 职责 |
| --- | --- |
| `agent/api.py` | FastAPI 路由、认证、上传、job 提交、SSE、错误边界 |
| `agent/core.py` | `MaterialsAgent` 规划、执行、校验和回答组织 |
| `agent/request_router.py` | 入口级资源分类和确定性早路由 |
| `agent/job_store.py` | SQLite 状态机、策略、重试、心跳、取消 |
| `agent/worker.py` | 资源 Worker、job 执行与失败/重试处理 |
| `agent/tool_registry.py` | 读取注册表、LazyTool、MCP/in-process/HTTP 传输 |
| `agent/tool_contracts.py` | 统一 envelope、policy、哈希与结果规范化 |
| `agent/llm_provider.py` | LLM provider 抽象与 Qwen 实现 |
| `agent/analyzers/` | XRD/Raman/XPS/EIS/GCD/UV-Vis/显微图等专业分析器 |
| `agent/paper_brief.py` | PDF 摘要与中英结构化输出 |
| `agent/paper_processor.py` | 论文与批量处理 |
| `agent/artifacts.py` | artifact 持久化与下载元数据 |
| `agent/trace_store.py` | trace 存储和查询 |
| `agent/retriever.py`、`semantic_retrieval.py` | 本地 RAG、dense/RRF/rerank |
| `agent/entity_grounding.py` | 实体与证据一致性校验 |
| `mcp_servers/` | 7 个领域 MCP 接口层 |
| `matcurvs_patch/` | 对官方 MatCurvs 的融合、标定、后处理、兼容与安全层 |
| `scripts/` | 启动、验收、评测、迁移、smoke、CLI |
| `deploy/mcp_registry.json` | 7 个 Server / 41 个工具的权威注册表 |
| `web/` | Studio、chat、主题、富文本和研究可靠性 JS |
| `docs/` | 架构、契约、评测、部署、问题总账与操作手册 |

### 17.2 解耦边界

1. **模型与业务**：Agent 只依赖 `ChatProvider`，替换 llama.cpp/Ollama/远程模型不改变工具层。
2. **Agent 与工具**：Agent 通过注册表和统一 envelope 调工具，不依赖具体模块路径。
3. **工具与传输**：同一工具可 in-process、MCP stdio 或 HTTP 暴露。
4. **业务与存储**：API 通过 job/artifact/review store 操作状态，SQLite 可替换 PostgreSQL。
5. **工作流与图型分析**：PDF 负责定位 panel，MatCurvs 负责曲线，Analyzer 负责专业指标。
6. **确定性计算与 LLM**：数值由工具产生，LLM 只解释和组织。

### 17.3 注释标记

项目中和官方 MatCurvs 不同的实现带有可检索标记：

```text
# ##YYYYMMDD qing.zhou [PROJECT-ONLY] [BUGFIX | HARD-PATH | OFFICIAL-DIFF]
```

用途：

- 快速找到项目自研边界；
- 区分上游算法与工程补丁；
- 面试展示时能定位“为什么偏离官方”；
- 避免重构时误删关键安全逻辑。

详见 [CODEBASE_SIMPLIFICATION_AND_MARKERS.md](CODEBASE_SIMPLIFICATION_AND_MARKERS.md)。

---

## 18. 当前局限与下一阶段路线

### 18.1 当前真实局限

1. **当前主机 GPU 物理故障**：在换卡/换机前不能宣称可靠 VLM 和完整硬件验证；同卡上的 Qwen 文本推理也需谨慎。
2. **坐标依赖原图可读性**：轴刻度缺失、反向轴、重叠 OCR 或低分辨率扫描件仍可能只能给像素坐标。
3. **复杂图布局**：高度重叠的同色线、marker 与线粘连、跨 panel 曲线、多轴图仍需更多真实样本评测。
4. **PDF 扫描/排版差异**：无文本层、复杂双栏、跨页图注和无图注 Figure 是长期难点。
5. **RAG 是静态本地快照 + 显式在线检索**：不能把本地快照说成实时全网最新。
6. **专业计算只给候选/估计**：Scherrer、EIS 几何估计、XPS 分峰都不能替代完整实验分析和 Rietveld。
7. **SQLite/单机服务**：本地演示可靠，但高并发/多租户需要 PostgreSQL、Redis、对象存储和独立 GPU 服务。
8. **真实峰位 GT 仍不足**：无 GT 时不报告“峰位准确率”，只报告输出覆盖和一致性。

### 18.2 建议路线

**P0：硬件与恢复**

- 更换健康 GPU/迁移节点，执行 256/512 MiB 回环与 VLM smoke；
- 在健康节点重新测 Qwen3-14B、Qwen-VL、OCR、Plottracer 的延迟/成功率；
- 把 `gpu_memory_integrity_failed` 纳入启动检查和监控告警。

**P1：科研闭环**

- 扩大真实论文图的坐标/图例/峰位 GT；
- 完善 XRD 本地 CIF 审核、候选物相匹配和 uncertainty 展示；
- 加强 PDF 扫描版、多 panel、跨页图和配方证据定位；
- 继续压缩 artifact，提供一键复算与 human correction。

**P2：工程化**

- 高并发迁移 PostgreSQL/Redis/对象存储；
- 模型服务独立部署、显式 GPU semaphore、按模型分卡；
- OpenTelemetry/结构化日志/指标面板；
- 多租户权限、审计、数据保留策略与部署自动化。

---

## 19. 面试 8–10 分钟演示脚本

### 0–1 分钟：问题与定位

“材料研究里，论文、谱图、模拟和数据库分散，通用大模型容易编数字。所以我做一个本地可审计的科研 Agent：能读图、读 PDF、调用确定性工具、标出可靠性，并把结果留档。”

### 1–2 分钟：架构

展示本文第 3 节图：前端/REST/SSE → SQLite job → 4 类 Worker → Agent → 7 个 MCP / 41 工具 → artifact/trace。强调“确定性优先，LLM 按需”。

### 2–3 分钟：结构化问答

运行“NaCl 的摩尔质量和配位数是什么”。展示：

- 摩尔质量来自 `parse_composition`；
- 配位数/结构依据来自文献或结构工具；
- 每个数值都有来源；
- 本地未收录时明确边界。

### 3–5 分钟：图谱分析

上传一张 XRD 或 Raman 图：

- 展示图型、曲线数、x 轴标定、峰位卡；
- 展开 overlay 和 CSV；
- 指出坐标空间是 `real`、`x_real_y_pixel` 还是 `pixel`；
- 说明没有 y 刻度时为什么不报绝对强度。

如果演示机就是当前故障 GPU：主动说明 4 个 VLM 工具被硬件门禁快速降级，确定性曲线链路仍可用；再展示显存完整性脚本结果。这比隐藏故障更有说服力。

### 5–6 分钟：PDF 工作流

上传短论文：

- 自动定位 Figure；
- 展示中英摘要、实验条件、图表目录；
- 下载精简 ZIP；
- 说明配方只生成 draft，不直接写 ELN。

### 6–7 分钟：材料库与计算

展示 Materials Project 筛选/对比或本地 CIF XRD 模拟；强调来源、可选 provider 和审核机制。

### 7–8 分钟：可靠性与性能

展示：

- SSE 阶段推送而非轮询；
- 资源 Worker 隔离；
- shared OCR/Plottracer；
- max try/fallback/总 deadline；
- trace 中真实 RAG 路径和降级原因；
- 冷缓存评测口径。

### 8–10 分钟：故障闭环

讲本轮 GPU 故障：

1. 先看到 Qwen-VL CUDA 异常；
2. 定位到占位 mask 的大布尔索引并做兼容修复；
3. 继续做 H2D/D2H 字节回环，证明显存 stuck-at-1；
4. 加加载前完整性门禁与 CV 降级；
5. 542 个测试通过，服务恢复 ready；
6. 明确硬件根治方案而不是用软件掩盖。

---

## 20. 高频面试问题与回答要点

### Q1：这和直接调 ChatGPT/Qwen 有什么区别？

核心不是聊天壳，而是科研任务系统：确定性工具计算、MCP 解耦、异步任务、坐标与物理边界、artifact、trace、人工复核和评测闭环。模型只负责它擅长的语言与规划。

### Q2：为什么不让 LLM 直接算 XRD/Raman？

LLM 对数值和物理约束不可靠，且不可复现。峰位、坐标、d-spacing、容量和价态比例必须由算法按明确输入计算。LLM 可以解释结果，但不能伪造计算依据。

### Q3：Agent、Tool、MCP、Workflow、Skill 分别是什么？

- Agent：编排、规划、执行、校验；
- Tool：原子能力；
- MCP：工具的标准服务/通信边界；
- Workflow：固定多步流程；
- Skill：某类任务的操作规程/能力包。这里 Skill 不是另一个模型。

### Q4：为什么用 MCP，不是直接函数调用？

本机简单场景默认 in-process，MCP 的价值是统一 schema、独立进程/服务、语言边界、复用和远程部署。项目同时支持三种传输，按延迟与可靠性选择，而不是为了架构而架构。

### Q5：为什么不用一个大模型包打天下？

成本、延迟、可复现性和幻觉风险都不可接受。确定性路由先处理明确任务，LLM 只在模糊意图、开放问答、归纳和翻译时出现。

### Q6：如何防幻觉？

多层：确定性工具产出数值；统一 evidence envelope；实体 grounding；trace 验证数值来源；本地/在线文献明确边界；无证据时承认未找到；单位/坐标/假设缺失时拒绝物理计算。

### Q7：为什么要资源分类 Worker？

防止长 PDF/视觉任务阻塞短文本问答，也避免不同 GPU 模型在同一进程反复换入换出。CPU、model、vision、gpu 分队列，交互优先。

### Q8：重试怎么设计？什么叫 Max Try？

按错误是否可重试、工具是否只读/幂等、当前 attempt 是否达上限、剩余总 deadline 是否足够决定。写操作不能随便重试；共享 GPU/写工具禁止传输层静默双执行。超过上限进入明确失败或 needs_review。

### Q9：降级会不会让结果不可信？

会改变可宣称的能力，所以降级必须暴露原因与坐标空间。例如退回 BM25 就展示 BM25；退回像素峰就禁止报 eV/degree；退回 CV 计数就展示计数来源并建议复核。

### Q10：SSE 和 WebSocket 为什么选 SSE？

当前是单向服务端推送任务进度/结果，SSE 足够、基于 HTTP、易穿透代理、断线可重连，复杂度低于双向 WebSocket。用户取消等操作仍用普通 POST 即可。

### Q11：SQLite 会不会成为瓶颈？

本地单机演示足够，并能验证状态机、重试、心跳和取消。生产要换 PostgreSQL，队列换 Redis/任务系统，artifact 换对象存储；代码已把 store/API 边界拆出来。

### Q12：为什么实际 RAG 有时只走 BM25？

因为 embedding/reranker 模型或索引可能未加载、缺 GPU 或配置关闭。系统必须如实报告 `meta`，不能把降级路径宣传为 hybrid。配置是否生效要通过真实查询验证，而不是看配置文件名。

### Q13：本地文献为什么说“暂不支持最新”？

本地静态快照只代表 Agent 服务器上已有的资料，不是实时全网检索，也不是用户设备的数据。要查最新动态必须显式走在线源，并承担网络/来源可用性边界。

### Q14：重复调用工具怎么处理？

确定性早路由减少重复；Planner 只提供当前可用工具；同 trace 相同调用做去重；并记录 skip 原因。旧版 auto/deterministic 分流不一致造成“想调两次”，现在应通过统一早路径解决。

### Q15：Qwen-VL 为什么被拦住？算不算没修好？

软件兼容问题修了，加载前完整性门禁也修了。2026-12-22 冷重启后空载 5/5 虽通过，但加载约 `12832 MiB` 后立即复现 `171` 字节 `0x00 → 0x55`，单进程 16 GiB 测试也在约 11.68 GiB 处出现 `0x00 → 0x04`，因此软件不应冒险加载模型。安全降级是正确修复；真正恢复 VLM 需要迁移到健康 GPU。

### Q16：MatCurvs 比官方优化了什么？

不是改一两个模型权重，而是补了从科研输入到可审计输出的工程闭环：确定性图型/坐标门禁、多引擎融合、图例/颜色/标记/尖峰修复、专业 Analyzer、共享服务、五段评测、缓存语义版本和 GPU 安全预检。所有偏离官方之处都有标记与测试。

### Q17：评测数字怎么保证不虚高？

严格冷测：每 panel 独立空缓存，检查无历史轨迹缓存命中；区分自动 K 与 oracle-K；五段分开汇报；没有 GT 不编准确率；历史数字不冒充当前版本。

### Q18：系统现在算生产就绪吗？

算“本地可用、可演示、可扩展的科研工作台”，不是直接面向公网的高并发 SaaS。还需健康 GPU、PostgreSQL/Redis/对象存储、独立模型服务、监控、权限审计和大规模 GT 评测。

### Q19：最难的工程问题是什么？

不是接 API，而是定义“可信边界”：什么时候可以计算，什么时候只能给像素趋势，哪些错误能重试，降级后哪些结论必须撤回，以及如何把这些边界贯穿工具、Agent、UI、评测和审计。

### Q20：如果用一句话总结你的工程能力？

我能把一个算法原型做成可运行、可观测、可降级、可测试、可解释的科研系统，并用真实故障闭环验证它，而不是只停留在 Demo 页面。

---

## 21. 一页速查

```text
API:            /v1/chat, /v1/chat/batch, /v1/tools/run, /v1/jobs/{id}/events
UI:             /studio, /chat, /demo, /demo/tools, /docs
模型边界:       ChatProvider → QwenProvider → llama-server
MCP:            7 servers / 41 tools
Workers:        cpu / model / vision / gpu
Shared:         PaddleOCR UDS / Plottracer UDS / MatCurvs / Literature
State:          SQLite job + events + trace + review + ELN
Streaming:      SSE
Artifacts:      JSON / CSV / XLSX / PNG / ZIP
坐标:           real / x_real_y_pixel / pixel / normalized_manual
原则:           确定性优先、LLM 按需、无依据不算、降级要说明、硬件故障要封锁
当前结果:       755 passed（agent/tests 624）；deployment=dual；ready=true；当前 GPU 显存完整性失败，VLM 安全降级
```

相关权威文档：

- [CURRENT_DOCUMENTATION_INDEX.md](CURRENT_DOCUMENTATION_INDEX.md)
- [STUDIO_ENTRY_LOGIC_AND_TOOLS_CN.md](STUDIO_ENTRY_LOGIC_AND_TOOLS_CN.md)
- [LOCAL_AGENT_TESTING_AND_TOOL_MATRIX.md](LOCAL_AGENT_TESTING_AND_TOOL_MATRIX.md)
- [KNOWN_ISSUES_AND_FIX_REGISTER.md](KNOWN_ISSUES_AND_FIX_REGISTER.md)
- [MATERIALS_ANALYSIS_CONTRACT.md](MATERIALS_ANALYSIS_CONTRACT.md)
- [P0_P1_P2_OPTIMIZATION_20261220.md](P0_P1_P2_OPTIMIZATION_20261220.md)
- [interview/06_MATCURVS_OPTIMIZATION_CN.md](interview/06_MATCURVS_OPTIMIZATION_CN.md)

