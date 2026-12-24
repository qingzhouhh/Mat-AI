# Mat-AI 系统架构

Mat-AI 把“Agent 编排、确定性科学工具、模型推理、任务持久化和可复核产物”拆成不同层。架构目标不是让单个模型承担全部步骤，而是在需要模型时使用模型，在需要公式、文件解析、数据库或坐标追踪时使用可验证工具。

![Mat-AI 横向系统架构](assets/architecture.svg)

## 1. 三条入口路径

### 1.1 网页版 / REST 完整任务路径

适用于 Studio、Chat 和 REST 调用：

```text
Studio / Chat / REST
  -> FastAPI：鉴权、文件提交、REST/SSE、请求校验
  -> SQLite Job Store：状态、幂等、重试、心跳、取消
  -> 4 类资源 Worker：cpu / model / vision / gpu
  -> Agent Core + Request Router + Tool Registry
  -> 7 个 MCP Server / 41 个工具
  -> 模型、OCR/Plottracer、科学计算库和本地数据
  -> Trace / Provenance / Review / Artifact
```

这条路径由 Mat-AI 自己决定资源队列、执行顺序、降级策略、证据检查和产物保存。

### 1.2 命令版 / Python 进程内路径

适用于 `scripts/demo_cli.py` 和直接调用 `MaterialsAgent`：

```text
CLI / Python
  -> 进程内 MaterialsAgent
  -> Request Router + Tool Registry
  -> 同一批 41 个工具与模型适配层
  -> 同一份 status / source / fallback / caveat / artifact 契约
```

这条路径不经过 FastAPI、SQLite Job Store 或 Worker，适合本机单次问答、交互式会话、脚本调用和回归验证。它复用与网页版相同的 Agent Core、工具实现和结果契约；需要持久化任务、SSE 进度、取消/恢复或复核队列时，应使用网页版或 REST `/v1/chat`。

### 1.3 Codex/MCP 直连工具路径

适用于 Codex、Claude Code 或其他支持 MCP 的客户端：

```text
Codex / MCP Harness
  -> Streamable HTTP 或 stdio
  -> 7 个 MCP Server / 41 个工具
  -> 与完整 Agent 路径相同的工具实现
```

在这条路径里，Codex 自己负责规划和答案组织，Mat-AI 提供工具层。它不经过 Mat-AI 的 `MaterialsAgent`、SQLite Job 和 Worker。若需要复用完整 Agent，Codex 应通过终端调用 REST `/v1/chat`，或使用一个把请求转发到 `/v1/chat` 的薄 MCP bridge。

## 2. 分层职责

### 2.1 使用入口

| 入口 | 作用 |
| --- | --- |
| Studio / Chat / 工具实验室 | 浏览器选择并提交文件、进度展示、结果卡片、artifact 下载 |
| CLI / Python | 本机进程内运行完整 Agent，支持单次与交互式验证，不经过 API/Job/Worker |
| REST / OpenAPI / SSE | 自动化、外部系统和自定义客户端接入 |
| Codex / MCP Harness | 由外部 Agent 直接调用 7 个 MCP Server |

### 2.2 API 与任务层

| 模块 | 职责 |
| --- | --- |
| `agent/api.py` | FastAPI 路由、鉴权、文件提交、Job 提交、SSE、Artifact 下载 |
| `agent/request_router.py` | 不打开附件、不调用模型的保守资源路由提示 |
| `agent/job_store.py` | SQLite Job 状态机、幂等、重试、心跳、取消和事件 |
| `agent/worker.py` | 按 `cpu/model/vision/gpu` 领取并执行任务 |
| `agent/agent_service.py` | 常驻执行上下文，减少重复导入和模型加载 |

重要边界：API 中的 `request_router.py` 只给出队列提示；Worker 领取任务后，Agent 仍会做权威判断，避免仅凭文件名或问题关键词误路由。

#### 2.2.1 化学式、材料缩写与文献证据边界

- 三个及以上全大写字母且没有化学计量数字的裸缩写（如 `YAG`、`YSZ`）先按材料/术语缩写处理，不能仅因可拆成元素符号就当成化学式；`YAG` 不会变成 `YAg`。
- 受控别名先解析为规范材料，例如 `YAG → Y3Al5O12`。组成、摩尔质量、电荷等精确事实走确定性 `resolve_material`；开放定义和用途说明只把规范化事实交给通用模型，并分别标注结构化事实与通用知识来源。
- 未知缩写定义默认走通用模型；只有用户明确请求本地文献、原文或证据时才进入本地检索。显式 XRD、Raman、XPS、PDF 或图谱任务仍由专用工具处理。
- `resolve_material` 将 `phase_candidates` 与 `literature_candidates` 分开：前者只包含本地已验证 CIF 物相，后者仅为区分大小写、词边界匹配后的文献线索，不参与物相判定。

#### 2.2.2 本地与公开入口共用一条执行链

本地入口和公开入口可以处于不同进程，但不能维护不同版本的业务实现：

```text
local launcher  --profile local  --> :8090 ─┐
                                            ├─> agent.api:app
public launcher --profile public --> :8091 ─┘
       -> 同一请求模型与校验器
       -> 同一路由、Request Router、错误 envelope
       -> 同一 SQLite Job DB、Worker 池、MCP 注册表
       -> 同一 uploads / outputs / artifacts
```

`scripts/run_api.py` 是两个 profile 的唯一启动器；`scripts/run_public_api.py` 仅保留兼容入口。`agent/runtime_contract.py` 负责解析 profile、清理或加载 API 凭据，并在进程导入应用时锁定源码、网页资源、配置和 OpenAPI 指纹。`agent/security.py` 只根据显式 profile 决定是否开放鉴权边界，业务路由不按部署模式分叉。

| 维度 | 必须一致 | 允许的边界差异 |
| --- | --- | --- |
| API 实现 | FastAPI 应用、路由、请求模型、错误协议、OpenAPI | 无 |
| 运行配置 | `config.json`、MCP 注册表、工具策略、资源类 | 无 |
| 状态与产物 | Job DB、事件、Worker、uploads、outputs、artifacts | 无 |
| 确定性结果 | 查询、校验、工具结果、降级字段 | 由 API Key 身份和角色决定的授权过滤 |
| 网络边界 | 内部 MCP 地址、模型和 OCR 地址 | 监听端口、TLS/隧道和是否要求 API Key |
| 进程状态 | 运行版本指纹、启动时间对应同一发布快照 | `process_id`、独立限流计数 |

`/version.runtime_contract` 暴露非敏感指纹：`source_fingerprint`、`configuration_fingerprint` 和 `openapi_fingerprint`。`scripts/check_api_consistency.py` 读取两个入口的指纹，与当前工作区的源码和配置指纹比较，并比较 `/health`、`/ready`、业务版本信息、完整 OpenAPI、网页/静态资源、确定性接口和 422 错误 envelope。`dual` 模式的 `start` 与 `status` 都执行该门禁；两个入口彼此不同，或二者都停留在旧工作区快照时，部署状态失败。

### 2.3 Agent 与工具注册层

| 模块 | 职责 |
| --- | --- |
| `agent/core.py` | 有界规划、工具选择、调用、证据校验和答案组织 |
| `agent/tool_registry.py` | 从 `deploy/mcp_registry.json` 加载 41 个工具，支持 HTTP MCP 和进程内回退 |
| `agent/contracts.py` | TaskContext、ArtifactEnvelope、路径限制、哈希和通用契约 |
| `agent/tool_contracts.py` | 工具超时、重试、错误归一化、输入/输出哈希和 provenance |
| `agent/chart_analyzer.py`、`agent/analyzers/` | 图型判定与 XRD/Raman/XPS/EIS/GCD/CV/UV-Vis/显微图分析 |
| `agent/paper_processor.py` | PDF 正文、Figure/panel、曲线、摘要和结果包 |

`Skill` 在本项目中是策略与领域先验层，不是绕过 Tool 的数值计算层。它分布在 `agent/request_router.py`（保守资源提示）、`agent/core.py`（`answer_mode`、确定性快路径、规划与证据校验）、`agent/chart_analyzer.py` 与 `agent/analyzers/`（图型和表征规则）、`matcurvs_patch/characterization_priors.py`（XPS/EIS 等领域先验）以及 `AGENTS.md` / `SKILLS.md`（代码 Agent 协作约束、任务→工具映射和边界目录）。真正的公式、解析、曲线追踪和数据库查询仍由 Tool 完成。

### 2.4 MCP 工具平台

统一注册表是 `deploy/mcp_registry.json`。当前有 7 个 MCP Server、41 个工具：

| Server | 端口 | 工具数 | 领域 |
| --- | ---: | ---: | --- |
| `materials-calc` | `8103` | 13 | pymatgen/ASE、单位/电荷/配方、XRD、图像和曲线计算 |
| `materials-document` | `8104` | 10 | PDF、Figure/panel、论文摘要和批处理 |
| `matcurvs` | `8105` | 6 | 曲线提取、精提取、计数和图型分类 |
| `materials-literature` | `8106` | 2 | 本地文献检索和显式在线检索 |
| `materials-property` | `8107` | 3 | 性质预测、Materials Project 查询/筛选、材料对比 |
| `materials-structure` | `8108` | 3 | 成分解析、材料解析和化学计量可行性 |
| `materials-eln` | `8109` | 4 | 实验记录、查询和审批 |

每个 Server 是独立进程。Streamable HTTP 适合常驻和共享；stdio 由 Harness 按会话启动子进程。两种 transport 调用同一批工具实现，不复制科学计算代码。

MatCurvs 平台由三层组成：外部 `matcurvs_repo/` checkout（不进入 Git）、公开的 `matcurvs_patch/` 生产适配与规则层，以及 `mcp_servers/matcurvs_tool.py` 的 6 个 Agent/MCP 工具入口。运行时可选的 Plottracer/OCR 由常驻服务提供，缺权重或服务失败时沿登记好的路由显式降级，并保留原坐标空间和 caveat。

### 2.5 模型与数据适配

| 类型 | 示例 | 缺失时行为 |
| --- | --- | --- |
| 科学计算库 | pymatgen、ASE、Pint、SciPy、OpenCV | 对应工具报错或明确不可用 |
| 对话模型 | `llama-server` 或 Ollama 中的 Qwen | 对话/规划能力降级，`/ready` 标明状态 |
| vLLM | 当前未内置独立 backend；需新增并验证兼容适配或网关 | 不应配置为已验证能力；`/ready` 不能宣称可用 |
| 视觉模型 | Qwen-VL、Axis/Legend YOLO、前景/实例 checkpoint | 视觉链路降级，走已登记的替代路径 |
| OCR 与轨迹服务 | PaddleOCR、Plottracer | 常驻 socket 不可用时按策略回退 |
| 本地数据 | 文献静态快照、CIF/相库、ELN、用户文件目录 | 检索不到时明确报告，不编造来源 |
| 可选外部源 | Materials Project、开放在线文献 | 仅显式调用时联网，并保留来源 |

### 2.6 追溯与产物层

| 产物 | 内容 |
| --- | --- |
| Tool trace | 工具名、参数摘要、尝试次数、耗时、状态、错误、输入/输出哈希 |
| Provenance | 工具、库、模型、数据源、坐标空间、单位和假设 |
| Review | `needs_review`、复核原因和人工决策 |
| Artifact | JSON、CSV、XLSX、PNG、ZIP 及 SHA-256 |

`status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、`review_required` 和 `provenance` 是结果的一部分，不是可选装饰。

## 3. 典型请求流程

### 3.1 图片分析

```text
文件提交 -> /v1/chat -> Job -> vision/model Worker
  -> 图型判定 -> MatCurvs 或确定性分析器
  -> 曲线/峰位/单位/可靠性 -> Trace -> Artifact -> 答案
```

### 3.2 PDF 处理

```text
提交 PDF -> paper.process -> 正文/页码解析
  -> Figure caption 与 panel 切分
  -> 图型识别 -> 曲线提取或视觉降级
  -> 摘要、实验条件、配方草稿 -> JSON/Markdown/CSV/XLSX/ZIP
```

### 3.3 材料计算与问答

```text
问题 -> Request Router
  -> 公式/结构/单位/电荷/XRD 等结构化任务走确定性工具
  -> 开放问答先查本地文献并做实体校验
  -> 证据不足时标注通用知识或未找到本地证据
```

当当前问题明确要求“典型/示例/示意/模板”形式的 XPS、XRD 或 EELS 图时，
Agent Core 生成带 `ILLUSTRATIVE TEMPLATE - NOT MEASURED DATA` 标识的 PNG
模板并注册为 Artifact。即使消息中误带了附件，只要没有明确要求分析该附件，
示意模板仍按模板意图执行；真正的实测分析仍走图片/PDF 工具。若请求同时明确
要求分析附件并生成典型示意图，两类结果会分别保留证据与边界，不把模板混入
实测结论。模板只用于坐标轴、峰形和排版示意，不进入定量分析、价态判断或物相鉴定。

## 4. 可信性与数据边界

- 所有坐标空间必须显式：`pixel`、`normalized_manual`、`x_real_y_pixel`、`real`、`x_real_y_real`。
- y 轴没有真实刻度时，不能报告绝对强度、面积或元素含量。
- `confidence`/规则质量分不是统计意义上的“正确概率”。
- 官方 MatCurvs 权重缺失时，当前替代链路必须标记为替代路径，不能宣称复现官方精度。
- GPU 完整性检查失败时，视觉能力必须降级或停用。
- 模型权重、checkpoint、训练数据、用户文件、SQLite 和运行缓存都不进入 Git。
- 论文图片、数据库和第三方模型的许可证需要分别确认，项目 Apache-2.0 许可证不自动覆盖第三方资产。

## 5. 降级、Max Try 与通讯的总关系

```text
网页版 / REST
  -> HTTP REST、SSE
  -> FastAPI + SQLite Job Store + 资源 Worker
  -> Agent Core + 按工具 policy 重试
  -> 7 个 MCP Server / 同一批工具实现
  -> 常驻 OCR / Plottracer（Unix socket）、对话模型（HTTP）、科学计算库
  -> status / source / fallback / attempts / review / artifact

命令版 CLI / Python
  -> 进程内 MaterialsAgent + Tool Registry
  -> 同一批工具实现与模型适配层
  -> status / source / fallback / caveat / artifact（不创建 Job）

Codex / MCP Harness
  -> Streamable HTTP 或 stdio
  -> 7 个 MCP Server / 41 个工具
  -> 同一批工具实现
```

- **降级**分为能力就绪、路由、工具内部、作业恢复和证据复核五层；降级结果必须保留 `source`、`fallback`、`degradation_reasons` 和 caveat。网页版/REST 中 Job 的 `succeeded` 不等于证据 `ok`；命令版没有 Job，直接检查结果的 `status` 和 `review_required`。
- **Max Try** 分为四层：`agent.max_tries` 管对话模型；`deploy/mcp_registry.json` 的 ToolPolicy 管单工具；`agent/job_store.py` 的 JobPolicy 管 Worker 作业；`matcurvs.max_tries` 管官方 `run_chart.py` 子进程。各层只重试明确可重试的短暂错误。
- **通讯**以 FastAPI 为网页/REST 边界：REST 文件提交与查询、SSE 推送任务进度；命令版通过本机 Python 调用进程内 Agent；MCP 工具使用 Streamable HTTP 或 stdio；Worker 通过 SQLite 共享队列；OCR/Plottracer 走 Unix socket；外部数据源仅在显式请求时走 HTTPS。

完整规则、当前数值、退避/截止时间和验证命令见 [降级策略、Max Try 与通讯策略](RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。
