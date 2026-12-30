# WP8 能力地图

生成时间：`2026-12-29T07:28:37Z`

## 1. 状态定义

| 状态 | 含义 |
| --- | --- |
| `verified` | 本轮直接核验到文件、摘要、契约或运行事实，且验收范围明确 |
| `partially_verified` | 当前实现、文件和部分证据已核对，但未完成本轮完整运行/科学验收 |
| `implemented_not_verified` | 代码或接口存在，但本轮没有足够证据验证实际行为 |
| `unavailable` | 当前不可用或当前环境未启动 |
| `requires_live_dependency` | 需要额外服务、模型、授权或外部资源 |
| `not_applicable` | 不适用于当前范围 |

“代码存在”“历史测试通过”“当前运行通过”“科学准确率通过”是四个不同层级，不能互相替代。

## 2. 总览

| 领域 | 当前状态 | 结论 |
| --- | --- | --- |
| Frontend | `partially_verified` | 现有 Studio 能承载有限 Demo，但不是统一科研工作台 |
| Agent | `partially_verified` | 单 Agent、Planner、Validator、ToolExecutor、Verifier 和 Trace 已实现；本轮未重跑自然语言推理和全链路 |
| MCP | `partially_verified` | 7 Servers / 44 Tools 全部登记且有实现；部分工具测试覆盖薄弱 |
| Models | `partially_verified` | 11/13 资产存在，9 个固定单文件摘要匹配；2 个 RAG 缺失，许可和生产准入未闭合 |
| Data | `partially_verified` | MP/JARVIS/Starrydata2 本地数据与 Registry 存在；仅 `local_audit` 可用，生产 fail-closed |
| Research Tools | `partially_verified` | 论文、图表、曲线、材料、文献和电化学工具存在；MatCurvs 是 Partial |
| Trace | `partially_verified` | API、SQLite Trace 和 Trace Bundle 已实现；Studio 缺少统一 Trace 查询页 |
| Review | `partially_verified` | 后端队列、不可变修订和内嵌修正已实现；缺少独立 Review 队列页 |
| Artifacts | `partially_verified` | 上传、登记、下载和结果卡预览已实现；缺少全局 Artifact 管理器和 job 过滤 |
| Jobs | `partially_verified` | SQLite 状态机、SSE、polling 回退和恢复已实现；当前 API 未启动 |
| Runtime | `partially_verified` | PaddleOCR/Plottracer 外部环境存在；Agent 共享环境有 `sse-starlette` 偏差，项目内 `.venv*` 不存在 |

## 3. Frontend

### 页面与路由

| 路由 | 文件 | 状态 | 说明 |
| --- | --- | --- | --- |
| `/studio` | `web/studio.html` | `partially_verified` | 当前主工作区，8 个顶层 Tab，5394 行 |
| `/chat` | `web/chat.html` | `partially_verified` | 输入、附件、结果、Trace 展开和 Review 内嵌 |
| `/demo` | `web/demo.html` | `partially_verified` | 旧控制台，非统一科研工作台 |
| `/demo/tools` | `web/tool_registry.html` | `partially_verified` | 工具目录 |
| `/docs` | FastAPI OpenAPI | `implemented_not_verified` | 当前 API 未启动，未做浏览器 live 检查 |

### 能力状态

| 能力 | 当前状态 | 已有实现 | 主要缺口 |
| --- | --- | --- | --- |
| 文件上传 | `partially_verified` | `/v1/uploads`、`/v1/uploads/archive`；图片/PDF/ZIP 输入 | 当前 API 未启动，未做本轮上传冒烟 |
| 任务输入 | `partially_verified` | 对话、批量、图谱、XRD、文献、曲线、工具实验室 | 缺少统一参数卡和任务模板 |
| 任务状态 | `partially_verified` | SSE + HTTP polling，失败/超时回退 | 没有统一任务中心 |
| Agent 执行过程 | `implemented_not_verified` | 计划与工具事件由后端生成 | 前端没有完整 Plan → Tool → Verify 时间线 |
| MCP 工具调用 | `partially_verified` | 工具实验室、状态栏、结果证据 | 缺少统一调用详情与参数视图 |
| Trace 展示 | `implemented_not_verified` | `/v1/traces/{trace_id}`；`chat.html` 可展开 | `studio.html` 无完整 Trace 入口 |
| Artifact 展示 | `partially_verified` | 结果卡下载、图片预览、CSV/XLSX/JSON | 无全局 Artifact 管理，无 `job_id` 过滤 |
| 科研结果展示 | `partially_verified` | Research Readiness 卡片、评价边界、降级提示 | 模型版本、数据版本和参数未统一展示 |
| Human Review | `partially_verified` | 结果卡内复核、结构化 correction、修订展示 | 无独立 Review 队列页 |
| 错误与降级 | `partially_verified` | SSE/轮询错误格式化、degraded/needs_review 展示 | 不同页面行为尚未统一 |
| 系统状态 | `partially_verified` | `/ready`、`/version`、`/v1/mcp/registry` | 无独立 Model & System Status 页面 |
| 统一 Research Agent 工作台 | `unavailable` | 当前不存在 | WP8.1 的核心产品化目标 |

## 4. Agent

| 组件 | 真实文件 | 当前状态 | 已确认行为 | 边界 |
| --- | --- | --- | --- | --- |
| Intent Recognition / Request Router | `agent/request_router.py`、`agent/routing/planner_router.py` | `partially_verified` | 确定性提示优先，显式附件/参数约束可走 hard tool | 本轮未重跑路由全量测试 |
| Planner | `agent/planning/planner.py` | `partially_verified` | 模型只产出结构化计划，不直接执行工具 | 本轮未运行自然语言规划模型 |
| Plan Validator | `agent/planning/plan_validator.py` | `partially_verified` | 校验工具、参数、依赖和确认要求 | 依赖输入 Schema 的完整性 |
| Orchestrator | `agent/core.py`、`agent/orchestration/runtime.py` | `partially_verified` | 单 Agent 编排工具调用与验证 | 未发现 Multi-Agent 在线调度 |
| Tool Registry | `agent/tool_registry.py` | `verified` | 能从注册表生成 44 个延迟调用工具和策略 | 完整 JSON Schema 依赖运行时 MCP |
| Tool Executor | `agent/execution/tool_executor.py` | `partially_verified` | 统一超时、重试、envelope、attempt 事件 | 同步超时只停止等待，不能终止后台线程 |
| Retry / Fallback | `retry_policy.py`、`timeout_policy.py` | `partially_verified` | 写操作默认不重试，只读/幂等受策略限制 | 需要 WP8.2 验证超时后副作用 |
| Verifier / Result Gate | `agent/verification/` | `partially_verified` | 数值证据、来源分类、单位、置信度和 arbitration gate | 规则自检不是科学正确率 |
| State / Job | `agent/job_store.py`、`worker.py` | `partially_verified` | 持久任务状态、租约、取消、重试、恢复 | 历史只在临时 SQLite 验证 |
| Trace | `agent/trace_store.py`、`agent/workflows/trace_bundle.py` | `partially_verified` | 每次工具尝试记录输入/输出摘要、状态和错误 | 不证明模型答案科学正确 |
| Human Review | `review_store.py`、`review_revision.py` | `partially_verified` | 决策、不可变修订和训练清单产物 | 结果尚未由领域专家确认 |
| Skill | `SKILLS.md`、仓库内规则 | `not_applicable` | 本项目未使用在线 Multi-Agent Skill 调度 | WP8 不引入 Multi-Agent |

## 5. MCP

### 注册与运行

- 当前静态注册表：7 Servers / 44 Tools。
- 39 个工具在对应 Server 模块本地定义，5 个通过导入实现。
- 当前 7 个 MCP stdio 进程在运行。
- 所有工具均定义 `read_only` 策略并与统一 ToolCallPolicy 兼容；未观察到无超时入口。
- 统一 Trace 由 ToolExecutor/调用层记录，不由每个 MCP 函数自行写数据库。

### 输入/输出 Schema 状态

静态 `deploy/mcp_registry.json` 提供描述和 `example_args`，`ToolRegistryContract` 提供 `input_schema`/`output_schema` 字段，但当前静态注册表没有给全部 44 个工具固化完整 Schema。运行中的 `build_runtime_registry()` 通过 FastMCP `list_tools()` 动态补齐。因此：

- 运行时 Schema 可以审计，但依赖 MCP Server 启动；
- 前端和离线发布无法仅凭静态文件完整校验 44 个工具参数；
- 这是 WP8.1/后续治理的 P1 可维护性缺口，不是当前 Demo 阻断。

### 44 个工具清单

| Server | Tool | 实现 | 策略摘要 | 主要依赖 | 直接测试名引用 | WP8.0 状态 | 已知风险 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| materials-literature | `search_literature` | `mcp_servers/literature.py` | 只读，检索类，允许受控重试 | 本地静态文献；可选 embedding/reranker | 有 | `partially_verified` | 两个 RAG 模型缺失；历史检索不等于实时在线 |
| materials-literature | `search_online_literature` | `mcp_servers/literature.py` | 只读，max_attempts=1 | OpenAlex/Crossref/arXiv/Europe PMC | 有 | `requires_live_dependency` | 依赖网络与外部服务 |
| materials-property | `predict_property` | `mcp_servers/property.py` | 只读，property 类 | `models/band_gap_rf.pkl` + meta | 有 | `partially_verified` | 仅成分特征，非通用材料模型 |
| materials-property | `discover_materials` | `agent/materials_capabilities.py`（property 导入） | 只读，property，timeout=60 | Materials Project 适配器/本地数据 | 有 | `partially_verified` | API key/许可；本地数据非生产授权 |
| materials-property | `compare_materials` | `agent/materials_capabilities.py`（property 导入） | 只读，property | Materials Project/本地数据 | 有 | `partially_verified` | 输入标识和来源一致性需校验 |
| materials-property | `query_materials_data` | `mcp_servers/materials_data_tools.py`（property 导入） | 只读，fail-closed | Registry + MP 本地/适配器 | 有 | `partially_verified` | 默认 production 阻断 |
| materials-property | `query_jarvis_material` | `mcp_servers/materials_data_tools.py`（property 导入） | 只读，fail-closed | Registry + JARVIS 本地/适配器 | 有 | `partially_verified` | 子数据许可不同；ehull 单位待复核 |
| materials-property | `query_starrydata2_curves` | `mcp_servers/materials_data_tools.py`（property 导入） | 只读，fail-closed | Registry + Starrydata2 快照 | 有 | `partially_verified` | 曲线数量不等于训练样本；图片权利未覆盖 |
| materials-structure | `parse_composition` | `mcp_servers/structure.py` | 只读，structure，timeout=30 | pymatgen | 有 | `partially_verified` | 化学式语法错误需显式返回 |
| materials-structure | `resolve_material` | `mcp_servers/structure.py` | 只读，structure | pymatgen、SMACT、本地物相/文献 | 有 | `partially_verified` | 实体歧义、低可信候选需人工复核 |
| materials-structure | `check_composition_feasibility` | `mcp_servers/structure.py` | 只读，structure | SMACT | 有 | `partially_verified` | 不是热力学稳定性/可合成性证明 |
| materials-calc | `analyze_structure` | `mcp_servers/materials_calc.py` | 只读，calculation | pymatgen | 有 | `partially_verified` | 仅组成/基础结构信息 |
| materials-calc | `validate_units` | `mcp_servers/materials_calc.py` | 只读，validation，timeout=30 | Pint | 有 | `partially_verified` | 未知单位应返回明确错误 |
| materials-calc | `validate_charge` | `mcp_servers/materials_calc.py` | 只读，validation | 组成与氧化态规则 | 无直接引用 | `implemented_not_verified` | 氧化态规则和边界缺少直接覆盖 |
| materials-calc | `validate_recipe_record` | `mcp_servers/materials_calc.py` | 只读，validation | 配方 Schema | 有 | `partially_verified` | 非物理真实性验证 |
| materials-calc | `build_crystal` | `mcp_servers/materials_calc.py` | 只读，calculation | ASE | 有 | `partially_verified` | 仅常见结构模板 |
| materials-calc | `predict_xrd_peaks` | `mcp_servers/materials_calc.py` | 只读，simulation | pymatgen/本地 CIF/MP 可选 | 有 | `partially_verified` | 理想运动学谱，不是 Rietveld |
| materials-calc | `match_xrd_phases` | `mcp_servers/materials_calc.py` | 只读，simulation | 本地已验证 CIF 物相库 | 有 | `partially_verified` | 候选排序不等于唯一物相鉴定 |
| materials-calc | `analyze_image` | `mcp_servers/materials_calc.py` | 只读，image | OpenCV | 有 | `partially_verified` | 图像缺乏比例尺时必须不标定 |
| materials-calc | `detect_image_type` | `mcp_servers/materials_calc.py` | 只读，image | OpenCV/规则 | 有 | `partially_verified` | 图型识别错误需被下游复核 |
| materials-calc | `analyze_xrd_image` | `mcp_servers/materials_calc.py` | 只读，image | OpenCV | 有 | `partially_verified` | 不做 2θ 物理标定 |
| materials-calc | `dft_interface` | `mcp_servers/materials_calc.py` | 只读，simulation | 任务模板 | 无直接引用 | `requires_live_dependency` | 不实际执行 VASP/DFT |
| materials-calc | `md_interface` | `mcp_servers/materials_calc.py` | 只读，simulation | 任务模板 | 无直接引用 | `requires_live_dependency` | 不实际执行 MD/MLIP |
| materials-calc | `analyze_curve_file` | `mcp_servers/materials_calc.py` | 只读，calculation | 曲线解析/峰/面积/电化学契约 | 有 | `partially_verified` | 依赖采样密度、显式单位和参数 |
| materials-document | `extract_pdf_document` | `mcp_servers/document_tool.py` | 只读，document | PyMuPDF | 有 | `partially_verified` | 扫描 PDF 与复杂版式可能降级 |
| materials-document | `extract_pdf_recipe` | `mcp_servers/document_tool.py` | 只读，document | PyMuPDF + 规则提取 | 有 | `partially_verified` | 草稿必须人工复核，不自动写 ELN |
| materials-document | `extract_pdf_document_mineru` | `mcp_servers/document_tool.py` | 只读，document | 外部 MinerU 服务/隔离环境 | 无直接引用 | `requires_live_dependency` | 服务未启动或不可用时需降级 |
| materials-document | `extract_pdf_document_docling` | `mcp_servers/document_tool.py` | 只读，document | Docling 运行依赖 | 无直接引用 | `requires_live_dependency` | 本轮未验证运行依赖 |
| materials-document | `search_pdf_document` | `mcp_servers/document_tool.py` | 只读，document | 提取后的文档 JSON | 有 | `partially_verified` | 依赖前序文档提取 |
| materials-document | `find_pdf_figures` | `mcp_servers/document_tool.py` | 只读，document | PyMuPDF、Panel geometry | 有 | `partially_verified` | 复合 Figure 可能错分 |
| materials-document | `extract_pdf_figure_curves` | `mcp_servers/document_tool.py` | 只读，document | PDF + MatCurvs | 有 | `partially_verified` | 继承 MatCurvs 质量边界 |
| materials-document | `process_pdf_chart_workflow` | `mcp_servers/document_tool.py` | 非只读，写产物；工作流 3600s | PDF + MatCurvs/OCR/模型 | 有 | `partially_verified` | 长任务、产物写入与超时副作用 |
| materials-document | `process_pdf_document_figures` | `mcp_servers/document_tool.py` | 非只读，写产物；工作流 | PDF + Figure/Panel + MatCurvs | 有 | `partially_verified` | 同上；大批量任务耗时 |
| materials-document | `process_paper` | `mcp_servers/document_tool.py` | 非只读，写产物；工作流 | PDF + 图表/曲线/配方 | 有 | `partially_verified` | 通常为 degraded，必须保留复核 |
| matcurvs | `extract_curves` | `mcp_servers/matcurvs_tool.py` | 非只读，写产物；chart | Axis YOLO、legend YOLO、foreground/instance、Plottracer/OCR | 有 | `partially_verified` | 图例绑定/曲线计数可能不确定 |
| matcurvs | `extract_curves_precision` | `mcp_servers/matcurvs_tool.py` | 非只读，写产物；chart | 种子前景提取 | 有 | `partially_verified` | 需显式 curve_count |
| matcurvs | `count_chart_curves` | `mcp_servers/matcurvs_tool.py` | 只读，chart | 语义/视觉/确定性计数 | 有 | `partially_verified` | 低置信度必须保留 |
| matcurvs | `count_chart_curves_consensus` | `mcp_servers/matcurvs_tool.py` | 只读，chart | 双模型/一致性 | 有 | `partially_verified` | 依赖运行中的模型服务 |
| matcurvs | `count_chart_curves_cv` | `mcp_servers/matcurvs_tool.py` | 只读，chart | OpenCV + axis/legend YOLO | 有 | `partially_verified` | 颜色/重叠曲线误差 |
| matcurvs | `classify_chart_panel` | `mcp_servers/matcurvs_tool.py` | 只读，chart | 规则/视觉分类 | 有 | `partially_verified` | 图型误分会影响下游 |
| materials-eln | `record_experiment` | `mcp_servers/eln.py` | 写操作，幂等，需确认策略 | SQLite ELN | 有 | `partially_verified` | 只在隔离数据库验证，不能写生产 |
| materials-eln | `get_experiment` | `mcp_servers/eln.py` | 只读，timeout=30 | SQLite ELN | 无直接引用 | `implemented_not_verified` | 权限、缺失记录和审计字段需直接测试 |
| materials-eln | `search_experiments` | `mcp_servers/eln.py` | 只读，timeout=30 | SQLite ELN | 无直接引用 | `implemented_not_verified` | 检索排序与边界需直接测试 |
| materials-eln | `record_approval` | `mcp_servers/eln.py` | 写操作，需确认策略 | SQLite ELN | 有 | `partially_verified` | 与 Review/Revision 的职责需明确 |

## 6. Models

| 资产类别 | 当前状态 | 证据 |
| --- | --- | --- |
| Qwen3-14B GGUF | `partially_verified` | 文件存在，SHA-256 当前匹配；未重跑推理 |
| Qwen3-VL-4B / Qwen2.5-VL-7B | `partially_verified` | 目录存在；无统一树摘要，本轮未加载 |
| Qwen3-Embedding / BGE reranker | `unavailable` | 两个 RAG 目录缺失，属于可选能力 |
| Axis / Legend YOLO | `partially_verified` | 文件存在且摘要匹配；当前未加载 |
| Foreground / Instance checkpoint | `partially_verified` | 规范路径缺失，回退路径存在且摘要匹配 |
| Evidence ranker / Curve connection scorer | `partially_verified` | JSON 模型存在且摘要匹配 |
| BandGap RF + metadata | `partially_verified` | 文件存在且摘要匹配；仅有成分特征 |
| PaddleOCR / Plottracer 运行组件 | `partially_verified` | 隔离环境与版本当前存在；本轮未执行模型推理 |
| MLIP | `requires_live_dependency` | 无真实权重、推理和物理一致性验收 |

模型发布风险：模型许可、训练数据谱系、目录摘要和外部符号链接仍未满足正式发布准入。

## 7. Data

| 数据层 | 当前状态 | 说明 |
| --- | --- | --- |
| Raw external data | `partially_verified` | 46 个文件、约 8.81 GiB；本轮未全量重哈希 |
| Structured data | `partially_verified` | MP Summary 转换完成、163,211 行；JARVIS/Starry 快照存在 |
| Knowledge / Evidence | `partially_verified` | 本地文献与检索入口存在；可选 RAG 模型缺失 |
| MatCurvs training/governance | `verified`（治理完整性） | 204 样本、455 曲线；5/5 治理文件摘要匹配；Holdout 锁定 |
| Evaluation benchmark | `partially_verified` | 现有 MatCurvs Holdout 不是独立外部人工真值；WP7 未运行它 |
| Production data access | `unavailable` | 三类外部源均为 local_audit；production fail-closed |

## 8. Research Tools

| 能力 | 主要实现 | 当前状态 | 边界 |
| --- | --- | --- | --- |
| Paper Processing | `agent/paper_processor.py`、`recipe_extractor.py`、`document_tool.py` | `partially_verified` | 提取草稿需复核 |
| Figure / Panel | `document_tool.py`、`pdf_panel_geometry.py` | `partially_verified` | 复杂复合图可能错分 |
| Paper Curve Extraction | `document_tool.py`、`matcurvs_tool.py` | `partially_verified` | 继承图例绑定与曲线计数风险 |
| Graph Recognition | `materials_calc.py`、`matcurvs_tool.py` | `partially_verified` | 不替代原图审查 |
| Curve Tracking | `matcurvs_patch/`、`curve_tracking_utils.py` | `partially_verified` | MatCurvs 是核心 Partial |
| Curve Quantification | `materials_calc.py`、`electrochem_metrics.py` | `partially_verified` | 依赖采样、基线和显式单位 |
| Formula / Material / Stoichiometry | `structure.py`、`materials_calc.py` | `partially_verified` | 物相/氧化态存在不确定性 |
| Materials DB | `property.py`、`materials_data_tools.py`、`materials_data_service/` | `partially_verified` | 只限 local_audit；production blocked |
| Literature | `literature.py`、`semantic_retrieval.py` | `partially_verified` | 本地快照非实时；RAG 可选模型缺失 |
| Experiment Records | `eln.py` | `partially_verified` | 写操作只在隔离库验证 |
| Batch Jobs | `api.py`、`job_store.py`、`worker.py` | `partially_verified` | 当前服务未运行 |
| Human Review | `review_store.py`、`review_revision.py` | `partially_verified` | 无独立队列 UI；无领域专家结论 |

## 9. Trace、Review、Artifacts、Jobs

| 能力 | 状态 | 后端 | 前端 | 缺口 |
| --- | --- | --- | --- | --- |
| Trace | `partially_verified` | `/v1/traces/{trace_id}`、SQLite、模型 Trace、Trace Bundle | `chat.html` 可展开；`studio.html` 不完整 | 统一 Trace 页、模型/数据版本关联 |
| Review | `partially_verified` | `/v1/reviews`、决策、Revision | 结果卡内嵌 | 独立队列、筛选、Job 关联 |
| Artifacts | `partially_verified` | `/v1/artifacts`、下载、上传 | 结果卡预览/下载 | 全局目录、按 Job 过滤、版本图 |
| Jobs | `partially_verified` | `/v1/jobs`、events SSE、取消、SQLite | Studio 批量/图型任务流 | 全局任务中心、详情页、重连恢复说明 |

## 10. Runtime

| 项 | 状态 | 说明 |
| --- | --- | --- |
| GPU 硬件/CUDA | `partially_verified` | RTX 3090、CUDA 可用；未做完整性和推理复验 |
| Agent CUDA 环境 | `requires_live_dependency` | 使用外部共享环境，`sse-starlette` 与锁不一致 |
| Agent CPU 环境 | `unavailable` | 无现成隔离环境，仅有锁文件 |
| PaddleOCR 环境 | `partially_verified` | 独立环境存在，版本符合目标 |
| Plottracer 环境 | `partially_verified` | 独立环境存在，版本符合目标 |
| Clean rebuild | `partially_verified` | 历史 WP6.6.2 有证据，本轮未重跑 |
| 本地 API/MCP 服务栈 | `unavailable` | 7 MCP stdio 存在；无 Agent HTTP 监听 |

## 11. 结论

能力地图不支持把当前系统称为“正式可用生产平台”。它支持“受限 Demo 平台”的定位：核心 Agent/MCP/工具链存在，四类 WP7 行为链有历史验收；WP8 的重点是把这些能力集中到统一工作台，通过四类真实 Demo、MatCurvs Partial 闭环和完整 Trace/Review/Artifact 证据完成产品化验收。
