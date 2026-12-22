# Mat-AI

面向材料科研的多模态分析 Agent：支持材料问答、XRD/Raman/XPS/EIS/GCD/CV/UV-Vis/显微图分析、论文 PDF 图表与曲线提取、Materials Project 查询、本地 CIF/相数据库计算、文献检索和实验记录。

项目的核心原则是：**确定性工具优先，LLM 按需参与，结果带来源、坐标空间、能力边界和复核状态**。目标不是让模型“猜一个材料答案”，而是把图谱、文献、数据库和计算过程变成可追溯的研究证据。

> 本 README 同时作为 GitHub 项目总入口、架构概览、操作与 Harness 接入说明、已知问题和验证记录。更完整的操作步骤见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## 1. 当前能做什么

- **对话与材料问答**：本地文献检索、通用知识回答、实体校验、证据引用和回答边界提示。
- **图谱分析**：上传 XRD、Raman、XPS、EIS、GCD、CV、UV-Vis、显微图等，路由到对应分析器；输出曲线、候选峰、单位、置信度、限制和 artifact。
- **PDF 工作流**：解析论文、定位 Figure、切分 panel、提取曲线、中英结构化摘要、配方草稿和 ZIP 结果包。
- **曲线计算**：在确认真实坐标后计算峰位、Bragg d-spacing、Scherrer 尺寸、Raman D/G、XPS 分峰、EIS 几何指标、电化学容量等。
- **材料数据库**：本地 CIF/相数据库、pymatgen/ASE 结构计算、可选 Materials Project 发现/档案/对比。
- **实验记录**：ELN 记录、审批、复核队列和可追溯 revision。
- **工程能力**：FastAPI REST/SSE、SQLite 持久化任务、4 类资源 Worker、7 个 MCP Server、41 个工具、常驻 OCR/Plottracer 服务、local/api/dual 三种部署模式。

## 2. 架构总览

```mermaid
flowchart LR
    U[浏览器 Studio / Chat / CLI] --> API[FastAPI REST + SSE]
    API --> DB[(SQLite Job / Trace / Review / ELN)]
    API --> Q[持久化任务队列]
    Q --> WC[Worker: cpu]
    Q --> WM[Worker: model]
    Q --> WV[Worker: vision]
    Q --> WG[Worker: gpu]

    WC --> AG[Agent Core / Request Router]
    WM --> AG
    WV --> AG
    WG --> AG

    AG --> REG[MCP Registry: 7 servers / 41 tools]
    REG --> LIT[materials-literature]
    REG --> PROP[materials-property]
    REG --> STRUCT[materials-structure]
    REG --> CALC[materials-calc]
    REG --> DOC[materials-document]
    REG --> PLOT[matcurvs]
    REG --> ELN[materials-eln]

    CALC --> LOCAL[(本地 CIF / 相库 / pymatgen / ASE)]
    LIT --> LITDB[(本地文献快照 / 可选在线源)]
    PLOT --> RESIDENT[PaddleOCR / Plottracer 常驻服务]
    DOC --> RESIDENT

    AG --> EVID[Trace / Provenance / Research Readiness]
    AG --> ART[Artifacts: JSON / CSV / XLSX / PNG / ZIP]
    EVID --> DB
    ART --> API
```

### 2.1 一次请求的真实链路

```text
浏览器 / CLI
  -> agent/api.py                 提交任务、鉴权、上传、SSE、artifact 下载
  -> agent/job_store.py           SQLite 持久化任务状态、重试次数、事件
  -> agent/worker.py              按 cpu/model/vision/gpu 资源类领取任务
  -> agent/core.py                编排、工具选择、答案组织、证据校验
  -> agent/request_router.py      明确任务走确定性快路径；模糊任务才交给规划
  -> mcp_servers/ + matcurvs_patch/ 执行 41 个 MCP 工具
  -> ToolResultEnvelope + materials-analysis/v1
  -> trace + provenance + readiness + artifacts
  -> SSE / 短连接轮询读取 status/result，前端渲染可审计结果
```

浏览器任务读取统一由 `web/assets/mat-ai-job-stream.js` 处理：本地优先 SSE
推送阶段事件；Tunnelmole 或网络不稳定时自动切换到短连接轮询，任务终态后再读取
结果。长连接断开不会被误判为任务失败，因为 SQLite 中的 job、事件和 artifact
始终保留。

### 2.2 模块边界

| 层 | 主要目录/文件 | 职责 | 可解释性判断 |
| --- | --- | --- | --- |
| 界面层 | `web/studio.html`, `web/chat.html`, `web/demo.html`, `web/assets/` | 工作台、对话、工具页、主题和结果渲染 | 边界清楚；页面不承担科学计算 |
| API 与任务层 | `agent/api.py`, `agent/worker.py`, `agent/job_store.py` | 权限、任务、队列、持久化、SSE、重试、取消 | 状态机清晰，任务可恢复；个别文件偏大 |
| 编排层 | `agent/core.py`, `agent/request_router.py`, `agent/tool_registry.py`, `agent/llm_provider.py` | 工具选择、确定性路由、模型调用、答案校验 | 确定性路由优先，避免所有问题都交给 LLM |
| MCP 工具层 | `mcp_servers/`, `deploy/mcp_registry.json` | 7 个 MCP Server、41 个工具适配 | 工具集中注册、懒加载，便于审计 |
| 软件科学分析层 | `agent/analyzers/`, `agent/materials_metrics.py`, `agent/electrochem_metrics.py`, `agent/xps_analysis.py`, `agent/micrograph_fibers.py` | 8 类图型、物理公式、单位、拒绝条件 | 公式和分析器分离，能明确说明“能不能算” |
| MatCurvs 适配层 | `matcurvs_patch/` | 轨迹追踪、中心线、交叉修复、前景、计数、证据排序 | 已从单体中拆出主要算法模块 |
| 契约与治理 | `agent/contracts.py`, `agent/tool_contracts.py`, `agent/research_readiness.py`, `agent/review_store.py` | 来源、置信度、复核、降级、人工修订 | 项目最有价值的可信性基础 |
| 部署与脚本 | `deploy/`, `scripts/`, `cloud/` | 注册表、Compose、启动、评测、训练、维护 | 功能齐全但脚本数量多，需要索引和分批迁移 |

### 2.3 Agent、Workflow、Tool、MCP、Skill、Artifact 的关系

| 概念 | 在本项目中的含义 | 典型位置 |
| --- | --- | --- |
| Agent | 负责理解请求、选择路径、组织答案和说明限制 | `agent/core.py` |
| Workflow | 一次任务内固定的多步骤流程，例如 PDF 解析→切图→曲线→QA | `agent/paper_processor.py` 等 |
| Tool | 可调用、可验证的原子能力，例如解析成分、预测 XRD、提取曲线 | `mcp_servers/` |
| MCP Server | 把一组 Tool 以统一协议暴露给 Agent 的进程边界 | `mcp_servers/*.py` + `deploy/mcp_registry.json` |
| Skill | 面向某一类任务的操作知识/提示策略，不是独立计算结果本身 | 路由规则、分析器先验、文档和提示模板 |
| Artifact | 可下载结果：JSON、CSV、XLSX、overlay PNG、ZIP 包 | `agent/artifacts.py`, `data/artifacts/` |
| Trace | 记录调用了什么工具、参数、耗时、错误和证据，供复核与问题定位 | `agent/trace_store.py` |

## 3. 7 个 MCP Server 与 41 个工具

| MCP Server | 数量 | 工具 |
| --- | ---: | --- |
| `materials-literature` | 2 | `search_literature`, `search_online_literature` |
| `materials-property` | 3 | `predict_property`, `discover_materials`, `compare_materials` |
| `materials-structure` | 3 | `parse_composition`, `resolve_material`, `check_composition_feasibility` |
| `materials-calc` | 13 | `analyze_structure`, `validate_units`, `validate_charge`, `validate_recipe_record`, `build_crystal`, `predict_xrd_peaks`, `match_xrd_phases`, `analyze_image`, `detect_image_type`, `analyze_xrd_image`, `dft_interface`, `md_interface`, `analyze_curve_file` |
| `materials-document` | 10 | `extract_pdf_document`, `extract_pdf_recipe`, `extract_pdf_document_mineru`, `extract_pdf_document_docling`, `search_pdf_document`, `find_pdf_figures`, `extract_pdf_figure_curves`, `process_pdf_chart_workflow`, `process_pdf_document_figures`, `process_paper` |
| `matcurvs` | 6 | `extract_curves`, `extract_curves_precision`, `count_chart_curves`, `count_chart_curves_consensus`, `count_chart_curves_cv`, `classify_chart_panel` |
| `materials-eln` | 4 | `record_experiment`, `get_experiment`, `search_experiments`, `record_approval` |

工具统一在 [deploy/mcp_registry.json](deploy/mcp_registry.json) 中声明名称、超时、重试、只读属性和描述；Agent 通过 `agent/tool_registry.py` 懒加载，避免启动时加载所有模型。

## 4. 结果可信性：为什么不是“调一次 LLM 就结束”

每条分析结果尽量同时包含：

1. `provenance`：数据来源、工具、文件、坐标空间、是否完成 x 轴标定；
2. `analysis_contract`：统一 `materials-analysis/v1` 契约，明确输入、单位、公式、假设和警告；
3. `research_readiness`：`usable_with_limits`、`needs_review`、`trend_only`、`insufficient_input` 等研究可用性等级；
4. `confidence` 与 caveat：规则自检分不是统计准确率，不等于“结果正确概率”；
5. `review_required`：物理冲突、缺坐标、峰/角色不一致时主动进入复核，不把推测包装成定量结论；
6. `trace/artifact`：保留逐峰、逐点 CSV/XLSX、overlay 和 JSON，便于复查。

坐标空间尤其重要：

```text
pixel / normalized_manual       只能做形状、峰候选或相对比较
x_real_y_pixel                  x 轴已恢复真实物理量，y 仍是像素/相对值
x_real_y_real                   才允许做需要真实 x、y 的物理计算
```

## 5. 代码结构与可解释性评估

### 5.1 总体结论

当前分层是合理的：**展示、API、任务、编排、工具、算法和部署已经分开**，不需要为了“看起来整齐”做大搬家。真正需要解决的是发布边界、若干超大模块、绝对路径依赖和脚本/文档索引，而不是重写架构。

### 5.2 目前做得好的地方

- 确定性与模型计算分离：已知任务优先走固定工具，不让 LLM 直接编造 XRD/Raman/XPS 数值；
- 工具集中注册：`deploy/mcp_registry.json` 是工具能力、重试和策略的单一来源；
- 结果契约统一：`ToolResultEnvelope` 与 `materials-analysis/v1` 让前端和评测可复用；
- 失败可见：降级、失败、缺输入和复核原因会进入结构化字段，不静默返回假定量；
- 可追溯：job、trace、artifact 和人工复核有独立存储；
- 资源隔离：`cpu/model/vision/gpu` 四类 Worker 降低互相阻塞和模型重复加载；
- 代码注释可定位：`[PROJECT-ONLY]`、`[HARD-PATH]`、`[FALLBACK]`、`[PROMOTION-GATED]` 等标记能快速区分官方差异和实验路径。

### 5.3 仍然存在的代码债

| 问题 | 影响 | 建议 |
| --- | --- | --- |
| `mcp_servers/matcurvs_tool.py` 仍是超大单体 | 修改风险高、理解成本高 | 先保留 facade，按提取/标定/计数/导出逐步拆，不做一次性机械搬迁 |
| `agent/core.py`, `agent/worker.py`, `mcp_servers/document_tool.py` 偏大 | 规划、执行、格式化逻辑耦合 | 以已有测试为边界，优先抽纯函数和可独立测试的策略模块 |
| 多处直接读取 `config.json`，部分路径写死主机绝对路径 | 克隆后不能直接运行，配置难审计 | 统一配置入口，环境变量覆盖本地机器路径；先做单点兼容层 |
| `scripts/` 与 `docs/` 数量多，历史文档和新文档并存 | 新用户不知道从哪里开始 | 以本 README 和 `docs/CURRENT_DOCUMENTATION_INDEX.md` 为入口，按“架构/评测/运维/历史”分类 |
| 缺少 Git 发布边界 | 容易把数据、模型、日志和密钥一起推到 GitHub | 使用严格 `.gitignore`，运行产物永不入库 |

## 6. 推荐 GitHub 目录

保持现有可运行目录不变，先建立“源码进仓库、运行面留在本地”的发布边界：

```text
Mat-AI/
├─ README.md                    # 本文件：架构、操作、问题、修复、收益
├─ config.example.json          # 可移植配置模板；复制为 config.json 使用
├─ .gitignore                   # 隔离数据、模型、密钥、日志和缓存
├─ agent/                       # API、Worker、编排、契约、分析器
├─ mcp_servers/                 # 7 个 MCP Server 与工具实现
├─ matcurvs_patch/              # 项目专属轨迹与视觉算法
├─ web/                         # Studio / Chat / Demo / 主题
├─ deploy/                      # 注册表、Docker skeleton、依赖文件
├─ scripts/                     # 启动、评测、训练、数据准备、诊断
├─ cloud/                       # 云主机辅助启动脚本
├─ docs/                        # 架构、评测、故障、操作与历史记录
└─ ui/                          # 旧 Streamlit 入口（保留但不在主链路）
```

**不提交到仓库，也不要把它们 `git add -f`：**

```text
data/                 用户上传、文献、索引、数据库、artifact、运行日志
training_runs/        训练 checkpoint 和实验记录
eval/                 本地评测产物和 cache
outputs/, blobs/      运行生成物
dist/                 历史打包结果
models, matcurvs_repo 外部权重/代码 checkout 或符号链接
config.json           本机路径配置（由 config.example.json 复制）
his.md                个人历史记录；当前版本含敏感令牌，禁止入库
node-*                下载的 Node runtime/tar 包
security.env, *.key   任何真实密钥
```

未来如果希望提供开箱即用示例，另建 `examples/`，只放**自制或明确允许再分发**的小型合成样本，不把论文 PDF、用户上传图片和私有文献放进公开仓库。

## 7. 可执行操作

### 7.1 环境准备

```bash
git clone <your-repo-url> Mat-AI
cd Mat-AI

python3 -m venv .venv
source .venv/bin/activate
pip install -r deploy/requirements-api.txt
pip install -r deploy/requirements-agent.txt

cp config.example.json config.json
export MATERIAL_AGENT_PYTHON="$PWD/.venv/bin/python"
```

完整演示还依赖本地文献索引、模型文件、PaddleOCR/Plottracer 服务；没有这些资产时，部分图谱和视觉能力会明确降级，而不是伪造结果。模型、权重、私有文献和训练数据不随 Git 仓库分发。

### 7.2 启动与健康检查

当前开发节点曾出现 RTX 3090 高段显存完整性故障。没有完成健康检查前，先使用 CPU 安全模式：

```bash
CUDA_VISIBLE_DEVICES='' ./scripts/local_stack.sh start local
./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

`/ready` 现在只返回最小的能力合同：`ready`、`core_ready`、`capabilities` 和 `gpu_integrity`，不暴露内部 MCP 端口和工具拓扑。需要查看 7 个 MCP、工具数和各探针详情时，使用鉴权接口：

```bash
curl -fsS http://127.0.0.1:8090/v1/diagnostics/readiness \
  -H "X-API-Key: $MATERIAL_AGENT_API_KEY"
```

健康探针会实时检查 `llama-server`、OCR、Plottracer、7 个 MCP 和 Worker；聊天模型不可用时仍可运行确定性分析路径，但会明确显示 `chat=unavailable` 且 `ready=false`，不会伪装成完整就绪。

`gpu_integrity` 是独立的显存安全状态：`passed` 表示当前系统启动周期内有通过的探针报告；`failed/error/allocation_failed` 会把视觉能力标记为 `degraded`；`not_checked/stale/unknown` 会在界面显示“待核验”，不会被当成已通过。`vision=ok` 只表示视觉 Worker、模型文件和服务接口在线，不等于显存已通过完整性认证。

在健康 GPU 节点上，先通过完整性门禁，再启动完整模式：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_memory_integrity.py --json \
  --report data/runtime/gpu_integrity.json
./scripts/local_stack.sh start local

# 加载模型和 GPU MCP 后再做一次带模型的复核
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_memory_integrity.py --json \
  --report data/runtime/gpu_integrity.json

# 需要大显存门禁时可用；结果同样可写入报告
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_full_vram.py \
  --total-gib 16 --chunk-mib 256 --rounds 3 --json \
  --report data/runtime/gpu_integrity.json
```

报告文件权限固定为 `0600`，并带当前 Linux `boot_id`。主机重启后旧报告会自动变为 `stale`，必须重新检查，避免沿用重启前的通过状态。

`local`、`api`、`dual` 三种模式：

```text
local  8090 无鉴权，适合本机体验
api     8090 强制 API Key，适合单一受控入口
dual    8090 本机无鉴权 + 8091 强制 API Key，公网只转发 8091
```

生成/启用鉴权和双入口：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/init_api_key.py
./scripts/local_stack.sh restart dual
```

外部演示可使用隧道脚本；它只转发受鉴权入口，地址和 token 属于临时凭据，不应提交到仓库或长期公开：

```bash
./scripts/share_studio.sh share
./scripts/share_studio.sh status
./scripts/share_studio.sh stop
```

### 7.3 页面与测试命令

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话页
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

```bash
# 单元/契约回归
"$MATERIAL_AGENT_PYTHON" -m pytest agent/tests -q

# Agent 就绪检查
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py

# MCP HTTP 检查
./scripts/local_stack.sh check-http

# 单图 CLI 示例
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "分析上传的 XRD 谱图，提取曲线、峰值和可靠性" \
  --image /path/to/sample_xrd.png
```

2026-12-22 的本地验收快照为：`755 passed, 5 warnings, 21 subtests passed, 0 failed`；具体结果应以当前提交和当前主机重新运行的结果为准。

### 7.4 Codex 与其他 MCP Harness 接入

项目同时支持两种 MCP 接入方式，工具逻辑和 `deploy/mcp_registry.json` 不复制：

| 方式 | 适用场景 | 端点/启动方式 |
| --- | --- | --- |
| Streamable HTTP MCP | Codex、其他远程 MCP 客户端、同机长驻复用 | `http://127.0.0.1:8103/mcp` 到 `8109/mcp` |
| stdio MCP | 单用户本地 Harness、子进程隔离、调试 | `python -m mcp_servers.<server_module>` |

#### 方式 A：Codex 使用本机 Streamable HTTP MCP（推荐）

先启动服务栈，再生成项目级 `.codex/config.toml`。`local` 模式只监听 loopback，可使用 `--no-auth`：

```bash
export MATERIAL_AGENT_PYTHON="$PWD/.venv/bin/python"
./scripts/local_stack.sh start local
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --no-auth --output .codex/config.toml
codex
```

如果服务以 `api` 模式启用鉴权，把运行中的 API Key 放入环境变量，不要写进仓库或 `.codex/config.toml`：

```bash
export MATERIAL_AGENT_MCP_TOKEN='<与 API 相同的 token>'
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 --token-env MATERIAL_AGENT_MCP_TOKEN \
  --output .codex/config.toml
```

生成后的配置为 7 个 `[mcp_servers.*]` 条目，每个条目指向对应端口。Codex 需从可信的项目根目录启动；若 Harness 只读取全局配置，把生成的段落合并到它自己的配置中。`.codex/` 已加入 `.gitignore`，不要提交。

#### 方式 B：stdio MCP 或直接协议验收

```bash
# 真实启动独立 MCP 子进程，执行 initialize -> list_tools -> call_tool
"$MATERIAL_AGENT_PYTHON" scripts/mcp_client_demo.py

# 通讯 / 降级 / Max Try 三项工程验证
"$MATERIAL_AGENT_PYTHON" scripts/mcp_reliability_demo.py

# 本机服务栈的 stdio 验收
./scripts/local_stack.sh check-stdio
```

编写其他 Harness 的 stdio 配置时，每个 server 使用下面形式，替换为自己的 Python 和绝对项目路径：

```toml
[mcp_servers.materials-calc]
command = "/ABS/PATH/Mat-AI/.venv/bin/python"
args = ["-m", "mcp_servers.materials_calc"]
cwd = "/ABS/PATH/Mat-AI"
```

#### 用 Codex 直接验证工具复用

启动 Codex 后可以直接发送以下任务；它应通过 MCP 调用工具并返回结构化证据，而不是自行编造数值：

```text
请列出你当前可见的 MCP server 和工具，确认是否是 7 个 server、41 个工具。
调用 parse_composition_tool 计算 SiO2 的元素、原子分数和摩尔质量。
调用 predict_xrd_peaks(formula="SiO2", source="local", max_two_theta=80)；
只报告 source、status、caveat 和峰位，不要把预测谱当成实验谱。
```

注意：Agent 公共工具名和 MCP 对客户端暴露的名称有少量差异：`search_literature` 对应 MCP 的 `search_literature_tool`，`predict_property` 对应 `predict_property_tool`，`parse_composition` 对应 `parse_composition_tool`，`resolve_material` 对应 `resolve_material_tool`；其余工具同名。完整名称以 `deploy/mcp_registry.json` 和 `scripts/check_mcp_stack.py` 的实际输出为准。

需要直接验证 MCP 栈时运行：

```bash
./scripts/local_stack.sh check-http
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
curl -fsS http://127.0.0.1:8090/ready
```

预期：7 个 HTTP MCP 均返回 `ok=true`，41 个工具可由客户端发现并调用；业务 API `/ready` 返回 `ready=true`。完整 Codex/Harness 操作、REST/SSE 示例、Python 复用和故障排查见 [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## 8. 当前问题、已完成修复与收益

### 8.1 当前仍需注意的问题

1. **GPU 硬件风险**：当前节点加载 12.8 GB 后会出现显存位翻转；16 GiB 单进程测试在约 11.68 GiB 偏移处复现 `0x00→0x04`。这是节点硬件风险，不是提示词问题。换健康 GPU 前不要把该节点结果当作完整 VLM 准确率。
2. **算法边界**：重合/相切曲线、长遮挡端点、密集 marker/散点、个别 PDF 子图切分和峰重合场景仍可能出错，结果会标记 `degraded` 或需要复核。
3. **RAG 降级语义**：本地检索是 BM25 + 可选 dense embedding + RRF + reranker；dense/reranker 权重或索引不可用时会明确走 `bm25_only`，不能把未启用说成已启用。
4. **外部数据边界**：Materials Project 是可选数据源，不是所有材料问题和 XRD 预测的默认数据来源；本地 CIF/相库和 pymatgen 计算必须标明来源与假设。
5. **软件工程债**：少数超大模块、主机绝对路径、配置读取分散和脚本/文档数量偏多；采用渐进式拆分，不在发布前一次性重构。
6. **发布安全基线**：已补 Apache-2.0 `LICENSE`、`SECURITY.md`、`THIRD_PARTY_NOTICES.md`、最小 CI 和 `scripts/release_security_check.py`；仍需项目作者在外部平台吊销历史 Token/API Key，并完成一次干净 clone 验收以及第三方数据/模型许可证复核。
7. **凭据处理**：`his.md` 和 `config.json` 已被 `.gitignore` 排除并使用 `0600` 权限，但历史文件中出现过的 Hugging Face Token、Materials Project API Key 必须立即在对应平台轮换，不能继续使用。

### 8.2 已完成的修复和直接收益

| 问题 | 已做修复 | 实际收益 |
| --- | --- | --- |
| LLM 容易编造数值、重复调工具 | 确定性路由 + 工具注册表 + schema 校验 + 重复调用跳过 | 简单任务更快、更稳定，工具调用可审计 |
| 刷新或服务重启后任务丢失，公网长连接中断误报失败 | SQLite 持久化 job/事件/结果；共享任务传输层在 SSE 中断或隧道环境下自动轮询 | 任务状态可恢复，长任务不再把断流显示成“SSE 连接失败” |
| 不同图谱都按同一种方式解释 | 八类独立分析器 + `materials-analysis/v1` 契约 + 拒绝条件 | 缺单位/缺标定会拒绝伪定量，输出能区分“计算值”和“趋势” |
| 所有模型挤在一个进程里，启动慢 | 4 类资源 Worker、工具懒加载、OCR/Plottracer 常驻服务 | 减少重复加载和资源互相阻塞，冷/热路径可控 |
| PDF 只给一段文字，没有可复核产物 | 论文解析、Figure 定位、panel 切分、曲线提取、ZIP/CSV/XLSX | 结果可下载、可定位、可人工复核 |
| 重合轨迹、交叉和端点丢失 | 中心线/轨迹修复、颜色组、自动 K、图例全局绑定、range-aligned overlay | 降低曲线身份混淆和 overlay 坐标范围不一致 |
| CUDA 故障会拖垮整个工具进程 | 加载前显存完整性探针 + 安全降级 + CUDA 状态隔离 | 硬件异常不伪装成模型结果，其他工具仍可工作 |
| 公网入口有效期和鉴权不清 | dual 模式、API Key、Tunnel 守护、公开地址状态管理 | 本机体验和外部演示隔离，临时分享可回收 |

更完整的逐项问题编号、复现实验和修复证据见 [docs/KNOWN_ISSUES_AND_FIX_REGISTER.md](docs/KNOWN_ISSUES_AND_FIX_REGISTER.md)。

## 9. 同步到 GitHub 的推荐步骤

如果目录尚未初始化 Git，先创建 `main` 分支并检查会进入仓库的文件：

```bash
cd Mat-AI
git init -b main
git add .
git status --short
git diff --cached --stat
```

提交前人工确认三件事：

1. `git status` 中没有 `data/`、`training_runs/`、`config.json`、`his.md`、模型权重或 `security.env`；
2. 运行密钥扫描并检查所有报告项；测试 fixture、示例占位符可以保留，但真实 Token/API Key 必须移除并轮换；
3. 作者确认 `LICENSE`（当前为 Apache-2.0）、README 中外部链接和第三方数据/模型许可。

```bash
"$MATERIAL_AGENT_PYTHON" scripts/release_security_check.py
"$MATERIAL_AGENT_PYTHON" scripts/scan_secrets.py \
  README.md agent mcp_servers matcurvs_patch scripts deploy docs web cloud \
  --exclude 'agent/tests/*' \
  --fail-on-findings

git commit -m "chore: prepare Mat-AI agent project for GitHub"
git remote add origin git@github.com:<your-account>/<repo-name>.git
git push -u origin main
```

如果需要把大数据集、评测报告或模型 checkpoint 对外分享，优先放在 GitHub Release、对象存储或单独的数据仓库，不要把大文件直接塞回主分支。

## 10. 延伸文档

- [安全策略与凭据处理](SECURITY.md)
- [第三方软件、模型与数据声明](THIRD_PARTY_NOTICES.md)
- [操作与 Harness 接入指南](docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)
- [系统架构说明](docs/ARCHITECTURE.md)
- [Studio 八个入口与工具调用链](docs/STUDIO_ENTRY_LOGIC_AND_TOOLS_CN.md)
- [本地 Agent 命令与 41 工具矩阵](docs/LOCAL_AGENT_TESTING_AND_TOOL_MATRIX.md)
- [MatCurvs 回归门禁与评测](docs/MATCURVS_REGRESSION_GATE_AND_ABLATION_CN.md)
- [材料分析与可靠性契约](docs/MATERIALS_ANALYSIS_CONTRACT.md)
- [GPU 显存完整性与新节点验收](docs/GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)
- [真实抽取数据置信度筛选与训练策略](docs/TRAINING_DATA_CONFIDENCE_POLICY_CN.md)

如果你只想用一句话介绍这个项目：**它把材料图谱和论文工作流拆成可验证的工具链，用 Agent 负责路由与解释，用确定性计算和专业契约负责数值可信性。**
