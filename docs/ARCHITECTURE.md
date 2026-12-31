# Mat-AI 系统架构

Mat-AI 把 Agent 编排、确定性科学工具、模型推理、任务保存和结果文件拆成不同层。不是让一个模型做完全部步骤：需要理解时用模型，需要公式、文件解析、数据库或坐标追踪时用确定性工具。

![Mat-AI 横向系统架构](assets/architecture.svg)

这张图描述**默认运行链**，不把默认关闭的可选 Agent Memory（Worker 上下文集成与受限 REST 管理入口）或实时能力总账画成现状主链。Agent Memory 的初版实现、opt-in 开关、目标边界和接入缺口见 [Agent Memory 架构与 Opt-in 集成初版](AGENT_MEMORY_ARCHITECTURE.md)；能力状态和验收证据的多维口径见下文 2.7。

## 1. 三种使用方式

### 1.1 网页版 / REST 完整任务路径

适用于 Studio、Chat 和 REST 调用：

```text
Studio / Chat / REST
  -> FastAPI：鉴权、文件提交、REST/SSE、请求校验
  -> SQLite Job Store：状态、幂等、重试、心跳、取消
  -> 4 类资源 Worker：cpu / model / vision / gpu
  -> Agent Core + Request Router + Tool Registry
  -> 7 个 MCP Server / 44 个工具
  -> 模型、OCR/Plottracer、科学计算库和本地数据
  -> Trace / Provenance / Review / Artifact
```

这条路径由 Mat-AI 自己决定队列、执行顺序、降级策略、证据检查和产物保存。

### 1.2 命令版 / Python 进程内路径

适用于 `scripts/demo_cli.py` 和直接调用 `MaterialsAgent`：

```text
CLI / Python
  -> 进程内 MaterialsAgent
  -> Request Router + Tool Registry
  -> 同一批 44 个工具与模型适配层
  -> 同样的 status / source / fallback / caveat / artifact 字段
```

这条路径不经过 FastAPI、SQLite Job Store 或 Worker，适合本机单次问答、交互式会话、脚本调用和回归验证。它复用网页版同一套 Agent Core、工具和结果字段；需要保存任务、SSE 进度、取消/恢复或复核队列时，用网页版或 REST `/v1/chat`。

### 1.3 Codex/MCP 直连工具路径

适用于 Codex、Claude Code 或其他支持 MCP 的客户端：

```text
Codex / MCP Harness
  -> Streamable HTTP 或 stdio
  -> 7 个 MCP Server / 44 个工具
  -> 与完整 Agent 路径相同的工具实现
```

这条路径里，Codex 自己负责规划和组织答案，Mat-AI 只提供工具。它不经过 Mat-AI 的 `MaterialsAgent`、SQLite Job 和 Worker。如果需要完整 Agent 的流程，Codex 应通过终端调用 REST `/v1/chat`，或使用一个只负责转发到 `/v1/chat` 的简单 MCP bridge。

## 2. 各层做什么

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

注意：API 里的 `request_router.py` 只给队列建议；Worker 领到任务后，Agent 还会再判断一次，避免只凭文件名或关键词分错队列。

#### 2.2.1 化学式、材料缩写和文献证据怎么区分

- 三个及以上全大写字母且没有化学计量数字的缩写（如 `YAG`、`YSZ`）先按材料或术语缩写处理，不能因为能拆成元素符号就当化学式；`YAG` 不会被拆成 `YAg`。
- 已知别名先转成标准材料，例如 `YAG → Y3Al5O12`。组成、摩尔质量、电荷等精确信息走确定性 `resolve_material`；开放定义和用途说明只把标准信息交给模型，并分别标注结构化事实和模型通用知识。
- 未知缩写的定义默认走通用模型；只有用户明确要求本地文献、原文或证据时才查本地库。明确的 XRD、Raman、XPS、PDF 或图谱任务仍由专用工具处理。
- `resolve_material` 把 `phase_candidates` 和 `literature_candidates` 分开：前者只包含本地已验证的 CIF 物相，后者只是按大小写和词边界匹配到的文献线索，不参与物相判定。

#### 2.2.2 本地与公开入口共用一条执行链

本地入口和公开入口可以跑在不同进程里，但不能维护两套不同版本的业务实现：

```text
local launcher  --profile local  --> :8090 ─┐
                                            ├─> agent.api:app
public launcher --profile public --> :8091 ─┘
       -> 同一请求模型与校验器
       -> 同一路由、Request Router、错误格式
       -> 同一 SQLite Job DB、Worker 池、MCP 注册表
       -> 同一 uploads / outputs / artifacts
```

`scripts/run_api.py` 是两个 profile 的唯一启动器；`scripts/run_public_api.py` 只作为兼容入口保留。`agent/runtime_contract.py` 负责解析 profile、清理或加载 API 凭据，并在进程导入应用时锁定源码、网页资源、配置和 OpenAPI 指纹。`agent/security.py` 根据所选 profile 决定是否开启鉴权，业务路由不按部署模式分叉。

| 维度 | 必须一致 | 允许的边界差异 |
| --- | --- | --- |
| API 实现 | FastAPI 应用、路由、请求模型、错误协议、OpenAPI | 无 |
| 运行配置 | `config.json`、MCP 注册表、工具策略、资源类 | 无 |
| 状态与产物 | Job DB、事件、Worker、uploads、outputs、artifacts | 无 |
| 确定性结果 | 查询、校验、工具结果、降级字段 | 由 API Key 身份和角色决定的授权过滤 |
| 网络边界 | 内部 MCP 地址、模型和 OCR 地址 | 监听端口、TLS/隧道和是否要求 API Key |
| 进程状态 | 运行版本指纹、启动时间对应同一发布快照 | `process_id`、独立限流计数 |

`/version.runtime_contract` 暴露非敏感指纹：`source_fingerprint`、`configuration_fingerprint` 和 `openapi_fingerprint`。`scripts/check_api_consistency.py` 读取两个入口的指纹，与当前工作区的源码和配置指纹比较，并比较 `/health`、`/ready`、版本信息、完整 OpenAPI、网页/静态资源、确定性接口和 422 错误格式。`dual` 模式的 `start` 和 `status` 都会做这个检查；两个入口不一致，或都停留在旧代码上，部署状态就会报失败。

#### 2.2.3 文献检索：BM25、Dense 与 Reranker

- **BM25** 按词面匹配候选 Chunk，擅长精确术语、化学式和编号，也是 Dense 不可用时保留的确定性检索路径。
- **Dense** 用 Embedding 模型计算语义相似度，用于补足同义表达和自然语言问法；它只负责召回，不负责生成答案，也不能单独充当科学事实证据。
- **Reranker** 对融合后的候选重新排序；缺失时保留原融合顺序并明确标记降级，不能把未重排结果说成已重排结果。

Dense 索引在构建和加载时统一检查二维数组形状、维度、非有限值、零向量、Metadata 数量、Chunk ID 唯一性和来源数量。构建结果通过校验后才以原子替换提交；校验失败不会覆盖已有索引。运行加载失败时，文献检索不会继续做向量乘加或加载 Embedding 模型，而是记录 `dense_index_integrity_failed` 及具体原因，并降级到 BM25。索引文件大小、修改时间和 inode 纳入缓存身份，修复后的索引不会继续命中旧的失败缓存。

### 2.3 Agent 与工具注册层

| 模块 | 职责 |
| --- | --- |
| `agent/core.py` | `MaterialsAgent` 兼容入口、确定性附件路由、旧私有接口和领域回答组织 |
| `agent/planning/`、`agent/routing/` | 结构化计划、参数与依赖校验、前置结果引用和语义路由 |
| `agent/execution/` | 工具超时、重试、统一结果外壳和逐次尝试事件 |
| `agent/verification/` | 数值溯源、证据类别、来源缺口和单位字段结构检查 |
| `agent/orchestration/` | 组装 Planner、Plan Validator、ToolExecutor 与 EvidenceVerifier |
| `agent/tool_registry.py` | 从 `deploy/mcp_registry.json` 加载 44 个工具，发布完整契约并支持 HTTP MCP 和进程内回退 |
| `agent/contracts.py` | TaskContext、ArtifactEnvelope、路径限制、哈希和通用约定 |
| `agent/tool_contracts.py` | 工具契约、超时、重试、错误归一化、输入/输出哈希和 provenance |
| `agent/chart_analyzer.py`、`agent/analyzers/` | 图型判定与 XRD/Raman/XPS/EIS/GCD/CV/UV-Vis/显微图分析 |
| `agent/paper_processor.py` | PDF 正文、Figure/panel、曲线、摘要和结果包 |

`Skill` 在本项目里是策略和领域先验，不是独立运行时 Skill Engine，也不是绕过 Tool 的数值计算层。`SKILLS.md` 是供人和代码 Agent 阅读的任务分类、工具对照与证据边界，运行时代码中不存在由该 Markdown 文件动态装载的调度器。相关策略实际分布在 `agent/request_router.py`（保守的队列提示）、`agent/planning/` 与 `agent/routing/`（语义规划、参数校验和路由边界）、`agent/core.py`（`answer_mode`、确定性快路径和领域回答）、`agent/chart_analyzer.py` 和 `agent/analyzers/`（图型和表征规则）、`matcurvs_patch/characterization_priors.py`（XPS/EIS 等领域先验），以及 `AGENTS.md` / `SKILLS.md`（协作约定、任务到工具的对照和限制）。真正的公式、解析、曲线追踪和数据库查询仍由 Tool 完成。

阶段五后，ReAct 中的语义选工具走 `StructuredPlanner -> PlanValidator -> PlannerRouter`。显式附件路径、写操作确认、超时和权限仍由确定性规则控制。Planner 不执行工具，也不能在输出中自行批准写操作。标记 `requires_confirmation` 或风险等级为 `high` / `critical` 的工具必须在 API 和 Worker 两层显式确认：未确认的 `/v1/tools/run` 返回 `409 confirmation_required`，不会创建 Job；直接提交 `tool.run` Job 也不能绕过 Worker 复核。完整说明见 [阶段五：单 Agent 编排与工具体系](STAGE5_AGENT_CORE_CN.md) 与 [工具契约与 Trace](TOOL_CONTRACTS_AND_TRACING.md)。

### 2.4 MCP 工具平台

注册表是 `deploy/mcp_registry.json`。当前有 7 个 MCP Server、44 个工具：

| Server | 端口 | 工具数 | 领域 |
| --- | ---: | ---: | --- |
| `materials-calc` | `8103` | 13 | pymatgen/ASE、单位/电荷/配方、XRD、图像和曲线计算 |
| `materials-document` | `8104` | 10 | PDF、Figure/panel、论文摘要和批处理 |
| `matcurvs` | `8105` | 6 | 曲线提取、精提取、计数和图型分类 |
| `materials-literature` | `8106` | 2 | 本地文献检索和在线检索 |
| `materials-property` | `8107` | 6 | 性质预测、在线 Materials Project、本地 MP/JARVIS/Starrydata2 查询和材料对比 |
| `materials-structure` | `8108` | 3 | 成分解析、材料解析和化学计量可行性 |
| `materials-eln` | `8109` | 4 | 实验记录、查询和审批 |

每个 Server 是独立进程。Streamable HTTP 适合常驻和共享；stdio 由 Harness 按会话启动子进程。两种传输方式调用同一批工具，不复制科学计算代码。

MatCurvs 平台分三层：外部 `matcurvs_repo/` 源码（不进 Git）、公开的 `matcurvs_patch/` 适配和规则层，以及 `mcp_servers/matcurvs_tool.py` 的 6 个 Agent/MCP 工具入口。Plottracer/OCR 由常驻服务提供，缺权重或服务失败时按预设路由降级，并保留原坐标空间和提示。

### 2.5 模型与数据适配

| 类型 | 示例 | 缺失时怎么办 |
| --- | --- | --- |
| 科学计算库 | pymatgen、ASE、Pint、SciPy、OpenCV | 对应工具报错或明确不可用 |
| 对话模型 | `llama-server` 或 Ollama 中的 Qwen | 对话/规划能力降级，`/ready` 标明状态 |
| vLLM | 当前没有内置独立 backend；需要新增并验证适配或网关 | 不应配置成已验证能力；`/ready` 不能显示可用 |
| 视觉模型 | Qwen-VL、Axis/Legend YOLO、前景/实例 checkpoint | 视觉链路降级，走已登记的替代路径 |
| OCR 与轨迹服务 | PaddleOCR、Plottracer | 常驻 socket 不可用时按策略回退 |
| 本地数据 | 文献静态快照、CIF/相库、ELN、用户文件目录、隔离审计的 MP/JARVIS/Starrydata2 数据 | 检索不到时明确报告，不编造来源；未获授权的数据源默认 fail-closed |
| 可选外部源 | 在线 Materials Project、开放在线文献 | 只在调用对应工具时联网，并保留来源 |

在线模型统一经过 `ModelServingRuntime`：模型清单先解析路径并校验文件大小与 SHA-256，加载记录写到 `ModelRuntime`，输出经 `normalize_model_output` 转成稳定 JSON 契约。多个模型的证据交给独立的 `EvidenceArbitrator`，同一来源或相同权重只算一份证据；主模型失败后的 fallback 会保留原错误、调整置信度并标为 `degraded`。GPU 不可用、显存不足和 CUDA context 污染分别返回明确错误码，详见 [阶段六：统一模型推理服务](STAGE6_MODEL_SERVING_CN.md)。

发布前由阶段七验收入口把工具契约、公开样例、复杂图表场景、关键模型 Holdout 报告、Tool/Model Trace、性能指标、发布清单和回滚计划汇总到一份报告。状态为 `verified`、`contract_verified`、`requires_live_dataset` 或 `unavailable`；缺少真实模型、部署或数据时保留待实测项，不用合成结果代替 Holdout 精度。详见 [阶段七：端到端验收与发布](STAGE7_END_TO_END_RELEASE_CN.md)。

### 2.6 追溯与产物层

| 产物 | 内容 |
| --- | --- |
| Tool trace | 工具名、参数摘要、尝试次数、耗时、状态、错误、输入/输出哈希 |
| Model trace | 模型 ID、版本、权重 SHA-256、输入/输出哈希、冷热缓存、延迟、设备、fallback 和错误 |
| Provenance | 工具、库、模型、数据源、坐标空间、单位和假设 |
| Review | `needs_review`、复核原因和人工决策 |
| Artifact | JSON、CSV、XLSX、PNG、ZIP 及 SHA-256 |

`status`、`coordinate_space`、`confidence`、`warnings`、`caveat`、`review_required` 和 `provenance` 都是结果的一部分，不是可有可无的装饰。

### 2.7 Agent Memory、能力状态与文档边界

当前默认运行链**不会自动启用跨会话 Agent Memory**。仓库中已有通过测试的 `agent/memory/` Service、默认关闭的 Worker 集成和受现有鉴权保护的 opt-in REST 管理入口：只有显式设置隔离开关与数据库路径后，召回上下文才会注入 Agent，调用方才能通过 `/v1/memory/*` 提交候选、查看 Memory 侧审核队列、显式审核或预览召回；召回项始终标记 `context_only`，不进入 Evidence。通常启用的运行时组件仍承担不同职责：

- 对话历史和 `TaskContext` 只构成当前任务的工作上下文；
- `Job Store` 保存当前任务的队列、状态、重试和事件；
- `Trace Store` 保存工具和模型的调用证据；
- `Artifact` 保存结果文件和哈希；
- `Review` 保存人工复核和不可变修订；
- `ELN` 和外部数据服务是业务事实的权威来源。

这些组件都可以被 Memory Service 引用，但不能直接当作“长期记忆”。五类逻辑记忆、写入准入、冲突、权限、opt-in 配置和验收边界见 [Agent Memory 架构与 Opt-in 集成初版](AGENT_MEMORY_ARCHITECTURE.md)；不设置开关时，现有默认运行链保持不变。

能力成熟度不能用一个“已支持”布尔值表示。为了避免把代码存在误写成科学有效，后续统一能力总账至少在以下维度分别记录状态和证据：

| 维度 | 典型状态 | 回答的问题 |
| --- | --- | --- |
| 实现 | `implemented` / `partial` / `planned` / `absent` | 是否有代码入口 |
| 测试 | `verified` / `contract_verified` / `failed` / `not_verified` | 契约或行为是否经过测试 |
| 集成 | `live_verified` / `local_limited` / `local_audit_only` / `not_verified` | 是否完成受控的真实服务链路 |
| 科学 | `verified` / `benchmark_built_not_evaluated` / `not_verified` / `not_applicable` | 是否有独立参考和科学验证 |
| 发布 | `eligible` / `blocked` / `not_release_ready` | 是否允许进入发布或生产切换 |

仓库当前的 [`MAT_AI_CAPABILITY_MATRIX.json`](roadmap/phase0/MAT_AI_CAPABILITY_MATRIX.json) 是阶段 0 的 19 项历史快照，用于追溯，不应被当成实时能力总账。后续需要从工具注册表、就绪检查、测试和审计报告生成并校验一份带 `evidence_refs` 的 current registry；在各入口尚未自动汇总前，任何单页数字都不能替代实际运行证据。

## 3. 常见请求怎么走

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

当问题明确要求“典型/示例/示意/模板”形式的 XPS、XRD 或 EELS 图时，
Agent Core 会生成带 `ILLUSTRATIVE TEMPLATE - NOT MEASURED DATA` 标识的 PNG
模板，并存为 Artifact。即使消息里误带了附件，只要没有要求分析这个附件，
仍按画示意的意图执行；真正要分析实测数据时仍走图片/PDF 工具。如果同一句话里
既要求分析附件又要示意图，两类结果会分别保留依据和限制，不把模板混进实测结论。模板只用于坐标轴、峰形和排版示意，不用于定量分析、价态判断或物相鉴定。

## 4. 哪些能信、哪些不能

- 每个结果都要写明坐标空间：`pixel`、`normalized_manual`、`x_real_y_pixel`、`real`、`x_real_y_real`。
- y 轴没有真实刻度时，不能报告绝对强度、面积或元素含量。
- `confidence`/规则质量分不是统计意义上的“正确概率”。
- 缺少官方 MatCurvs 权重时，当前链路要标成替代路径，不能说复现了官方精度。
- GPU 完整性检查失败时，视觉能力必须降级或停用。
- 模型权重、checkpoint、训练数据、用户文件、SQLite 和运行缓存都不进 Git。
- 论文图片、数据库和第三方模型的许可证要分别确认，项目的 Apache-2.0 许可证不会自动覆盖这些内容。

## 5. 降级、重试和通信的关系

```text
网页版 / REST
  -> HTTP REST、SSE
  -> FastAPI + SQLite Job Store + 资源 Worker
  -> Agent Core + 按工具配置重试
  -> 7 个 MCP Server / 同一批工具实现
  -> 常驻 OCR / Plottracer（Unix socket）、对话模型（HTTP）、科学计算库
  -> status / source / fallback / attempts / review / artifact

命令版 CLI / Python
  -> 进程内 MaterialsAgent + Tool Registry
  -> 同一批工具实现与模型适配层
  -> status / source / fallback / caveat / artifact（没有 Job）

Codex / MCP Harness
  -> Streamable HTTP 或 stdio
  -> 7 个 MCP Server / 44 个工具
  -> 同一批工具实现
```

- **降级**分五层：能力缺失、路由、工具内部、任务重试和结果复核；降级结果要保留 `source`、`fallback`、`degradation_reasons` 和提示。网页版/REST 里 Job 的 `succeeded` 不等于结果 `ok`；命令版没有 Job，直接看结果的 `status` 和 `review_required`。
- **Max Try** 分四层：`agent.max_tries` 管对话模型；`deploy/mcp_registry.json` 的 ToolPolicy 管单个工具；`agent/job_store.py` 的 JobPolicy 管 Worker 任务；`matcurvs.max_tries` 管官方 `run_chart.py` 子进程。各层只重试已明确的短暂错误。
- **通信**以 FastAPI 为网页/REST 边界：REST 提交文件与查询，SSE 推送进度；命令版用本机 Python 调用进程内 Agent；MCP 工具走 Streamable HTTP 或 stdio；Worker 通过 SQLite 共享队列；OCR/Plottracer 走 Unix socket；外部数据源只在需要时走 HTTPS。

完整规则、具体数值、退避/截止时间和验证命令见 [降级、重试和通信怎么工作](RELIABILITY_RETRY_AND_TRANSPORT_CN.md)。
