# WP8.0 只读基线审计

生成时间：`2026-12-29T07:28:37Z`

## 1. 审计结论

- 阶段结论：WP8.0 基线审计完成，`audit_completed=true`。
- 当前产品目标仍是 `demo_ready_with_restrictions`，不是正式发布。
- 正式发布状态保持：`release_ready=false`、`release_manifest=false`。
- WP8.1–WP8.4 均未启动。
- 本轮只在 `docs/audit/wp8_0_baseline_20261229T072837Z/` 新增审计文件；未修改源码、配置、依赖、模型、数据、Holdout、服务、数据库或既有验收报告。

## 2. 项目与 Git 基线

| 项目 | 当前值 |
| --- | --- |
| Repository root | `/root/autodl-tmp/mat-ai/projects/material-agent` |
| Branch | `main` |
| HEAD | `f2dc0b77d924e49d132d635d701bba7d9723b3c2` |
| 已暂存改动 | 0 |
| 已跟踪未提交改动 | 55 |
| 未跟踪文件（`--untracked-files=all`） | 589 |
| 工作区是否干净 | 否 |
| 本轮 Git 写入 | 无 |

工作区在本轮开始前已经处于大规模未提交状态。该状态只能说明当前代码与 HEAD 不同，不能把未提交内容直接当作正式发布候选。

本轮启动时不存在 `docs/audit/wp8_0_baseline_*` 目录。仓库中已有的 `docs/release/stage20/wp8/` 和 `matcurvs_patch/runtime/stage20_wp8_release_closure.py` 属于之前的历史发布收口文件；本轮未覆盖它们，也没有把它们当作 WP8.0 Demo 基线证据。

## 3. WP7 历史状态复核

WP7 的真实报告目录为 `docs/release/stage20/wp7/`。本轮重新读取了最终报告、验收 JSON、能力 JSON、Demo JSON、最终回归 JSON、Stage 8 门禁 JSON、候选清单和产物清单。

### 3.1 历史指标

| 指标 | WP7 历史值 | 本轮复核 |
| --- | --- | --- |
| WP7 状态 | `demo_ready_with_restrictions` | JSON、MD 与最终报告一致 |
| `demo_ready` / `release_ready` | `true` / `false` | 一致 |
| 四类 Demo | 4/4 `ready_with_restrictions` | 与 `wp7_demo_acceptance.json` 一致 |
| 12 项核心能力 | 11 `implemented_real`，1 `partially_implemented` | `matcurvs` 是唯一 Partial |
| MCP | 7 Servers / 44 Tools | 与当前静态注册表一致 |
| Live probes | 历史 11/11 通过 | 本轮未重跑 |
| Stage 18 行为链 | 历史 7/7、28 次工具调用 | 本轮只读取历史证据 |
| Final regression | 历史 6/6；完整测试记录为 1200 passed | 本轮未重跑 |
| Candidate assets | 73 | 与候选清单一致 |
| WP6 blockers | 18 项，3 项已解决，15 项未关闭 | 与 WP6.6.5 阻断矩阵一致 |
| 正式发布阻断 | 13 | 一致 |
| 核心 Agent 交付阻断 | 1 | 一致 |
| Stage 8 Gates | 0/3 可关闭 | 三项仍为 `needs_review`/`requires_live_dataset` |

WP7 的 16 个登记产物全部真实存在；本轮逐一重算 SHA-256，16/16 与 `wp7_artifact_manifest.json` 一致。

### 3.2 需要保持区分的历史标志

| 标志 | WP7 结论 | 历史补充证据 | WP8.0 判断 |
| --- | --- | --- | --- |
| `actual_rollback_verified` | `false` | 未发现真实生产回滚证据 | 仍未验证 |
| `clean_rebuild_verified` | `false` | WP6.6.2 有隔离重建验收和指纹记录 | WP7 未重跑；WP8.0 未重跑，不能改写为当前实测 |
| `gpu_integrity_reverified` | `false` | WP6.6.3 有历史 GPU 完整性验收 | WP7 未重跑；WP8.0 仅确认 GPU/CUDA 可用，不等同完整性复验 |
| `scientific_accuracy_independently_verified` | `false` | 没有独立、授权的领域专家或人工真值验收 | 仍未验证 |

当前仓库没有正式 Release Manifest，不能把候选清单、WP7 报告或 WP8.0 基线报告当作 Release Manifest。

## 4. 当前环境与运行状态

### 4.1 主机与 GPU

| 项目 | 本轮直接观察 |
| --- | --- |
| OS | Ubuntu 22.04.4 LTS |
| Kernel | `5.15.0-136-generic x86_64` |
| glibc | `2.35` |
| GPU | NVIDIA GeForce RTX 3090，24576 MiB |
| Driver | `595.71.05` |
| PyTorch | `2.5.1+cu124` |
| CUDA build / `torch.cuda.is_available()` | `12.4` / `true` |
| GPU capability | `8.6` |
| 当前显存 | 约 1 MiB used，约 23.6 GiB free，GPU 利用率 0% |
| 磁盘 | `/root/autodl-tmp` 180 GiB，剩余约 40 GiB；根文件系统 30 GiB，剩余约 3.5 GiB |

这组结果只证明 GPU 当前可见、CUDA 可初始化且显存空闲。它不等同于 WP6.6.3 的 GPU 完整性复验，也不包含模型推理或显存压力测试。

### 4.2 Python 环境

项目根目录下 `.venv`、`.venv-paddle`、`.venv-plottracer` 当前都不存在。实际存在的环境位于项目外部：

| Profile | 实际解释器 | Python | 状态 |
| --- | --- | --- | --- |
| Agent CUDA | `/root/autodl-tmp/local-llama/venv/bin/python` | 3.12.4 | 存在，启用了 `system-site-packages` |
| PaddleOCR | `/root/autodl-tmp/mat-ai/envs/paddleocr/bin/python` | 3.12.4 | 存在，隔离环境，PaddleOCR 3.8.0 / PaddlePaddle 3.2.1 / PaddleX 3.8.0 |
| Plottracer | `/root/autodl-tmp/mat-ai/envs/uv-tools/plottracer/bin/python` | 3.14.10 | 存在，隔离环境，Plottracer 0.2.0 / RapidOCR 3.9.2 |
| Agent CPU | 无独立现成环境 | — | 未创建 |

Agent CUDA 环境中实际为 `sse-starlette==3.7.1`，而 CPU/CUDA 锁文件都要求 `3.0.2`。该环境还继承了 `/root/miniconda3/lib/python3.12/site-packages`，因此不能把导入成功当作依赖闭包完全一致。这是未关闭的 `WP6_5-BLK-011`。

四份锁文件的本轮统计如下：

| 锁文件 | 包条目 | 哈希行 | SHA-256 |
| --- | ---: | ---: | --- |
| `requirements-agent-cpu.lock.txt` | 126 | 140 | `201d6ed636ad30de4d9e6ab7749e563b74a1779cdced2f766c538a35eaecd337` |
| `requirements-agent-cu124.lock.txt` | 139 | 153 | `2d4f0d14fba8f327ef51eb1d05cae213cf7ed3519a6bd4c05fe32f81abd6c9d9` |
| `requirements-paddle.lock.txt` | 72 | 88 | `5af6889742ebd49a8b2d6b717ba9dae9462d53a697cf80b56aa0f430c6cc013b` |
| `requirements-plottracer.lock.txt` | 22 | 26 | `a6f1087d0df2e15565aae5196abc3f63d10dfa766c4e78ab53e74c0da26d8eab` |

合计 359 个包条目、407 条哈希记录。四份锁文件均为精确 `==` 版本，全部条目都有至少一条 SHA-256 哈希，未发现重复包名。

### 4.3 当前进程和端口

- 7 个 MCP Server 进程当前以 stdio 子进程形式存在，解释器均为 `/root/autodl-tmp/local-llama/venv/bin/python`。
- 当前没有监听 Agent HTTP API 的端口；本地 `/ready`、`/version` 无法作为本轮 live probe 使用。
- 当前监听端口只有 Jupyter、TensorBoard、SSH、AutoPanel 及 Codex 自身端口，不能视为 Mat-AI API 或完整服务栈已启动。
- 本轮没有启动、停止或重启任何服务。

因此，历史 Demo 是“代码与历史验收可演示”，当前即时环境是“服务未运行、无法直接打开本地 Demo”。WP8.4 前必须重新启动并验收真实服务栈。

## 5. 前端与 Demo UI

真实页面路由定义在 `agent/api.py`：

| 路由 | 文件 | 用途 |
| --- | --- | --- |
| `/studio` | `web/studio.html` | 主工作区，5394 行 |
| `/chat` | `web/chat.html` | 聊天与附件页面，2130 行 |
| `/demo` | `web/demo.html` | 旧演示控制台，474 行 |
| `/demo/tools` | `web/tool_registry.html` | 工具注册表，225 行 |
| `/docs` | FastAPI 自动文档 | API 文档 |

共享前端文件包括主题 CSS、富文本、任务流、Research Readiness/Review 和访问令牌引导脚本，共 9 个 Web 文件。

Studio 当前顶层导航为：对话、MP 材料库、批量文件、图谱分析、XRD 模拟、文献检索、曲线计算、工具实验室。已有能力包括：

- 统一对话输入和图片/PDF 附件上传；
- 批量上传、ZIP 展开和任务流式状态；
- 曲线、峰位、XRD、材料筛选、材料对比、文献检索和工具实验室；
- 结果 Artifact 卡片、下载和图片预览；
- 内嵌人工复核、结构化修正和修订版本展示；
- 底部或状态区展示 Planner、RAG、MCP 和 `/ready`、`/version` 的部分信息；
- `mat-ai-job-stream.js` 提供 SSE 主路径、HTTP polling 回退、超时和错误格式化。

当前 UI 缺口：

- 没有统一 Research Agent 工作台，四类科研任务仍分散在对话、批量、图型和计算 Tab；
- 没有独立 Human Review 队列页，也没有独立 Trace 查询页；
- 没有统一 Jobs / Artifacts 管理页，Artifact 只能从结果卡片访问；
- 没有单任务详情页完整聚合 Input、Parameters、Plan、Tool Calls、Model Version、Data Version、Evidence、Trace、Artifact、Error 和 Review Status；
- `chat.html` 可展开 Trace，`studio.html` 未观察到同等 Trace 展示；
- `/v1/artifacts` 不支持按 `job_id` 过滤，任务与产物的反向追溯需要客户端二次关联；
- 页面没有统一模型与数据版本卡，只展示部分健康信息。

## 6. Agent 架构

当前实现符合单 Agent Orchestrator 路线，未发现在线 Multi-Agent 调度。

主要组件：

| 层 | 真实实现 |
| --- | --- |
| Intent / Request Routing | `agent/request_router.py`、`agent/routing/planner_router.py` |
| Planner | `agent/planning/planner.py`，只生成结构化计划，不直接执行工具 |
| Plan Validation | `agent/planning/plan_validator.py`，校验工具、参数 Schema、依赖引用和确认要求 |
| Orchestrator | `agent/core.py`、`agent/orchestration/runtime.py` |
| Tool Registry | `agent/tool_registry.py`、`deploy/mcp_registry.json` |
| Tool Execution | `agent/execution/tool_executor.py`、`retry_policy.py`、`timeout_policy.py` |
| Verification | `agent/verification/evidence_verifier.py`、`result_gate.py`、`unit_validator.py` |
| Workflows | `agent/workflows/` |
| State / Job | `agent/job_store.py`、`job_runner.py`、`worker.py` |
| Trace | `agent/trace_store.py`、`agent/workflows/trace_bundle.py` |
| Review / Revision | `agent/review_store.py`、`agent/review_revision.py` |

已确认的工程边界：

- 确定性任务优先；LLM 只处理自由理解和歧义规划。
- Tool 结果统一进入 envelope，保留 `status`、`source`、`caveat`、`review_required`、fallback 和错误字段。
- `needs_review`、`degraded` 和证据不足不会在正常链路中被静默改成 `ok`。
- `ToolExecutor` 的同步超时是“停止等待”，不是安全终止线程；Python 线程超时后仍可能继续执行。涉及写操作或长任务时必须在 WP8.2/WP8.4 专门验证副作用边界。
- 本轮未重新执行自然语言规划模型推理、完整 Agent 回归或 Trace Store 写入测试。

## 7. MCP Server 与 Tools

`deploy/mcp_registry.json` 当前登记 7 个 Server、44 个工具。44 个工具均有实际实现：39 个在对应 Server 模块中本地定义，5 个通过从 `agent/materials_capabilities.py` 或 `mcp_servers/materials_data_tools.py` 导入后注册。

完整的 44 行能力、依赖、测试和风险表见 `WP8_CAPABILITY_MAP.md`。

需要保留的边界：

- 全部工具统一通过 `ToolCallPolicy`、超时、重试和 envelope 机制执行；Trace 由调用层记录。
- 静态注册表包含 `example_args` 和描述，但完整输入/输出 JSON Schema 由运行中的 FastMCP `list_tools()` 动态提供；静态文件本身没有为 44 个工具固定完整 Schema，这是离线审计和前端工具目录的一个可维护性缺口。
- 以下 7 个工具在 `agent/tests/` 中未直接出现工具名：`validate_charge`、`dft_interface`、`md_interface`、`extract_pdf_document_mineru`、`extract_pdf_document_docling`、`get_experiment`、`search_experiments`。这是覆盖薄弱信号，不等同于证明完全无间接测试。
- `dft_interface`、`md_interface` 只是任务模板接口，不是实际 DFT/MD 执行引擎。

## 8. 模型系统

### 8.1 资产状态

`deploy/model_assets.manifest.json` 登记 13 个模型资产：

- 11 个至少有一个可用路径；
- 2 个可选 RAG 模型目录缺失：`models/Qwen3-Embedding-0.6B`、`models/BAAI-bge-reranker-v2-m3`；
- 2 个项目 checkpoint 的规范路径不存在，当前依赖 `training_runs/` 回退路径；
- 2 个目录型视觉模型存在，但 Manifest 没有统一目录树摘要；
- 仓库内 `models` 是指向 `/root/for_SICCAS/local-llama/models` 的符号链接，属于外部管理路径。

### 8.2 本轮摘要复核

对 Manifest 中 9 个固定单文件资产重新计算了 SHA-256，全部与 Manifest 一致：

- `Qwen3-14B-Q4_K_M.gguf`：`500a8806...b81f0`
- `axisLine.pt`：`cfec499d...2569`
- `legend.pt`：`9e1bbdfc...3310`
- foreground 回退 checkpoint：`747ce0d4...f354`
- instance router 回退 checkpoint：`0bef8266...8dcd`
- `evidence_fusion_ranker_v3.json`：`d0e8a704...3b4b`
- `curve_connection_scorer_v1.json`：`10b46679...84b4`
- `band_gap_rf.pkl`：`f00bc69c...2285`
- `band_gap_meta.json`：`fe6f8244...c907`

目录型视觉模型本轮只核对存在性和文件清单，没有声称已完成目录级内容摘要验证。

### 8.3 当前能力与历史验收

- `registered`：13 个 Manifest 资产。
- `loaded` / `inference_verified`：本轮没有重新加载模型或执行推理。
- 历史 WP6.6.3 记录：10 个模型资产 + PaddleOCR + Plottracer 真实推理通过，2 个 RAG 可选资产缺失，1 个 MLIP 能力标记 `requires_live_model`。
- 模型许可仍不完整：聊天模型、MatCurvs 权重、项目训练模型和 BandGap 模型均含 `UNVERIFIED`；目录型视觉模型有 Apache-2.0 记录但缺少批准摘要。
- 科学准确率独立验证仍为 0；WP6.6.3 的模型推理通过不是领域准确率验收。

## 9. 数据系统

### 9.1 本地数据文件

`data/external/raw/` 当前有 46 个文件，约 8.81 GiB：

- Materials Project：`expanded_20261225` 含转换完成的 Summary 数据，`output_rows=163211`；另有 energy 和 mp_ceramics 数据；存在 `summary.jsonl.interrupted` 残留文件。
- JARVIS：`energy_20261225` 下有多个 JDFT-3D、D3、CFID 压缩包或 JSON 文件。
- Starrydata2：存在 2026-12-19、12-24、12-25 多个快照；2026-12-19 manifest 记录 17,666 篇论文、107,567 个 Sample、242,070 条曲线。

材料注册表 `data/external/registry/stage9_2_3_external_dataset_registry.json` 当前记录 17 项，`download_enabled=false`：

- Materials Project：API key/条款仍需审查；训练、评估、商业和再分发为 `pending_review`。
- JARVIS：JARVIS-DFT 3D 的 Figshare 数据有 CC BY 4.0 记录；STM、原始计算归档和派生物仍需分别审查。
- Starrydata2：官方 Paper/Sample/Curve CSV 有 CC BY 4.0 记录；原始论文图片和独立标注为 `pending_review`。

本轮未批量重算 8.81 GiB raw 数据的全部 SHA-256；已核对其 Manifest 版本、字段和转换记录。不能把 Manifest 中存在哈希等同于本轮完整重哈希通过。

### 9.2 访问与许可边界

- 三类外部数据的服务默认模式是 `production`，并保持 fail-closed。
- 本地演示可在显式 `local_audit` 模式读取，但始终返回审计边界告警。
- 生产暴露、训练、再分发和外部服务授权均未批准；`production_exposure=false`。
- 不把减速/实验数据直接混合。方法、单位、版本和实验条件不一致时必须分开呈现。

### 9.3 MatCurvs 数据治理

`data/governance/matcurvs_l1_stage4_v1/` 存在 204 个样本、455 条曲线，划分为 train 91、val 23、holdout 90。Holdout 锁定 72 个 paper group，`holdout_locked=true`、`publication_eligible=false`。

本轮重新核对 `dataset_manifest.json` 声明的 5 个文件 SHA-256，5/5 与当前文件一致。Holdout 未被读取、解锁、修改或执行。

## 10. 科研工具链

静态代码显示以下链路均已实现，并有 WP7 历史行为证据：

- Paper Processing：`agent/paper_processor.py`、`agent/recipe_extractor.py`、`mcp_servers/document_tool.py`
- Figure / Panel：`mcp_servers/document_tool.py`、`mcp_servers/pdf_panel_geometry.py`
- Curve Digitization：`mcp_servers/matcurvs_tool.py`、`matcurvs_patch/`、`mcp_servers/curve_tracking_utils.py`
- Curve Analysis：`mcp_servers/materials_calc.py`、`agent/electrochem_metrics.py`
- Formula / Material / Stoichiometry：`mcp_servers/structure.py`、`mcp_servers/materials_calc.py`
- Materials DB：`mcp_servers/property.py`、`mcp_servers/materials_data_tools.py`、`materials_data_service/`
- Literature：`mcp_servers/literature.py`、`agent/semantic_retrieval.py`
- ELN / Review / Revision：`mcp_servers/eln.py`、`agent/review_store.py`、`agent/review_revision.py`
- Job / Trace：`agent/api.py`、`agent/job_store.py`、`agent/worker.py`、`agent/trace_store.py`

当前不能据此声称所有科研任务已经由领域专家确认。MatCurvs 仍是唯一 Partial 核心能力，图例绑定、曲线计数置信度和部分复杂谱图仍有降级边界。

## 11. WP8.0 证据分级

### 本轮直接验证

- Git HEAD、分支、暂存/未暂存/未跟踪状态；
- WP7 16 个产物的存在性与 SHA-256；
- 当前解释器、关键包版本、四份锁文件的格式和摘要；
- 当前 GPU 可见性、驱动、CUDA 可用性和显存状态；
- 7 个 MCP stdio 进程与监听端口；
- 7 Servers / 44 Tools 的注册、实现位置和测试名引用；
- 9 个模型单文件与 MatCurvs 5 个治理文件的当前 SHA-256；
- 前端路由、Tab、API 调用点、Review/Trace/Artifact 入口；
- Agent/MCP 核心模块和关键函数定义。

### 引用历史证据、但本轮未重跑

- 完整 pytest 1,200 项通过；
- Stage 18 七条真实端到端链和 28 次工具调用；
- WP7 四类 Demo 全量执行；
- 模型加载和真实推理；
- GPU 完整性验收、干净重建、Holdout 锁定后的不执行检查；
- 在线文献检索和实时 Materials Project 外部 API。

因此，本报告的状态是“当前代码/环境基线 + WP7 历史证据复核”，不是“WP8 全量回归通过”。

## 12. 结论

Mat-AI 当前具备可演示的单 Agent、MCP、工具、模型、数据与 Trace/Review 基础，但产品化工作台、任务详情聚合、独立 Review/Trace/Jobs 界面和 MatCurvs Partial 闭环仍不完整。当前运行环境没有启动 API，且存在已知依赖偏差。WP8.1 应从复用现有 `studio.html` 和现有 API 开始，先补齐统一工作台，再开展四类真实 Demo 和 Partial 能力闭环。
