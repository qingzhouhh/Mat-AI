# Mat-AI 操作与 Harness 接入指南

本文面向三类使用者：

1. **浏览器使用者**：通过 Studio/Chat 页面直接使用，不需要 SSH 或编程环境。
2. **本机开发者**：通过 CLI、REST API、Python 或 Streamable HTTP MCP 调用。
3. **Harness / Agent 使用者**：让 Codex、Claude Code 或其他支持 MCP 的客户端复用本项目的 41 个工具。

核心原则只有一条：**Agent、CLI、网页和 Harness 共用 `deploy/mcp_registry.json` 这一份工具契约，不复制工具逻辑。**

## 1. 最短可用路径

### 1.1 浏览器/订阅链接

收到项目方提供的 `one_click_studio_url` 后，直接在浏览器打开即可。页面会从 URL fragment 读取临时访问令牌并写入浏览器本地存储，然后移除地址栏中的令牌；不需要手工填写 API Key。

本地开发地址：

```text
http://127.0.0.1:8090/studio      总工作台
http://127.0.0.1:8090/chat        对话
http://127.0.0.1:8090/demo/tools  工具实验室
http://127.0.0.1:8090/docs        OpenAPI
```

### 1.2 本机服务启动

以下命令在项目根目录执行。先准备可移植配置：

```bash
cp config.example.json config.json
export MATERIAL_AGENT_PYTHON="${MATERIAL_AGENT_PYTHON:-$PWD/.venv/bin/python}"
```

CPU 安全模式（当前有显卡完整性风险的节点必须使用）：

```bash
CUDA_VISIBLE_DEVICES='' ./scripts/local_stack.sh start local
./scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
```

健康 GPU 节点先完成显存门禁，再启动：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_memory_integrity.py --json
./scripts/local_stack.sh start local
```

`local_stack.sh` 支持三种模式：

| 模式 | 8090 | 8091 | 用途 |
| --- | --- | --- | --- |
| `local` | 无鉴权 | 不启动 | 本机开发、CLI、Codex 同机接入 |
| `api` | 强制 API Key | 不启动 | 单一受控入口 |
| `dual` | 本机无鉴权 | 强制 API Key | 本机体验 + 外部受鉴权访问 |

`dual` 模式生成凭据和重启：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/init_api_key.py
./scripts/local_stack.sh restart dual
```

`init_api_key.py` 会写入 `data/runtime/security.env`。该文件已在 `.gitignore` 中，禁止提交；不要把真实 Key 写进 README、脚本或截图。

### 1.3 一次性验收命令

按顺序执行，全部通过后再让 Harness 或外部用户调用：

```bash
# 1. 业务 API 就绪
curl -fsS http://127.0.0.1:8090/ready

# 2. 进程与部署模式
./scripts/local_stack.sh status

# 3. 7 个 Streamable HTTP MCP 服务初始化并列出工具
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1

# 4. MCP HTTP 协议验收（local_stack 入口）
./scripts/local_stack.sh check-http

# 5. MCP stdio 独立进程验收
./scripts/local_stack.sh check-stdio

# 6. Agent 依赖、模型路径、数据目录和 worker 检查
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

预期结果：

```text
/ready 返回 ready=true、core_ready=true 和 capabilities 状态
7 个 MCP server 均 ok=true，共 41 个工具（鉴权接口 /v1/diagnostics/readiness）
8103-8109 均可初始化和列出工具
stdio 模式可启动独立 MCP 进程
agent-readiness=ready
```

公网 `/ready` 只返回最小能力状态，不暴露端口和工具拓扑；详细探针结果通过鉴权的 `/v1/diagnostics/readiness` 获取。聊天模型不可用时会出现 `chat=unavailable`、`ready=false`，但 `core_ready=true` 可以保留确定性分析路径说明。

GPU 显存完整性通过 `gpu_integrity` 单独表达，不与视觉进程存活混为一谈：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_memory_integrity.py --json \
  --report data/runtime/gpu_integrity.json
```

- `passed`：当前启动周期内检查通过；
- `failed/error/allocation_failed`：视觉能力降级为 `degraded`，完整 `ready=false`；
- `not_checked/stale/unknown`：界面明确显示待核验；其中 `stale` 表示报告来自上一次系统启动；
- `vision=ok`：仅表示模型文件、Worker 和服务接口存在，不等同于 GPU 显存安全认证。

MCP 工具名称以客户端实际看到的 schema 为准。少数公共名与 MCP 名不同：

| Agent 公共名 | MCP 客户端可见名 |
| --- | --- |
| `search_literature` | `search_literature_tool` |
| `predict_property` | `predict_property_tool` |
| `parse_composition` | `parse_composition_tool` |
| `resolve_material` | `resolve_material_tool` |

其余工具同名。

## 2. 三种直接调用方式

### 2.1 CLI

文本问答：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "LiCoO2 的摩尔质量是多少？" \
  --answer-mode auto \
  --show-trace
```

图片分析：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "分析上传的图谱，提取曲线、峰值和可靠性" \
  --image /path/to/sample.png \
  --answer-mode auto
```

PDF 分析：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "概述这篇 PDF，并提取图表与曲线" \
  --pdf /path/to/paper.pdf \
  --answer-mode auto
```

### 2.2 REST + SSE

提交对话任务：

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-user' \
  -d '{
    "message": "NaCl 的组成是什么？",
    "answer_mode": "auto",
    "session_id": "smoke-test"
  }'
```

返回中的 `job_id` 用于读取结果和 SSE：

```bash
curl -sS -H 'X-User-Id: local-user' \
  http://127.0.0.1:8090/v1/jobs/JOB_ID

curl -N -H 'X-User-Id: local-user' \
  http://127.0.0.1:8090/v1/jobs/JOB_ID/events
```

SSE 事件顺序通常为 `status`、`result`、`done`。长任务还包括进度事件和心跳。

浏览器端使用共享脚本 `/assets/mat-ai-job-stream.js` 读取任务：本地优先使用
SSE；经 Tunnelmole 或遇到流中断时，自动切换到 `GET /v1/jobs/{job_id}` 状态轮询，
到达终态后调用 `GET /v1/jobs/{job_id}/result`。因此 SSE 连接断开只代表传输层
降级，不代表后台任务失败；结果仍以 SQLite 中的 job 状态为准。

直接调用工具实验室：

```bash
curl -sS http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-user' \
  -d '{
    "tool_name": "parse_composition",
    "arguments": {"formula": "SiO2"},
    "session_id": "tool-smoke"
  }'
```

### 2.3 Python 直接复用工具

适合脚本、批处理和自动化测试。先设置 `MATERIAL_AGENT_TOOL_TRANSPORT=inprocess` 可避免依赖 HTTP MCP：

```bash
MATERIAL_AGENT_TOOL_TRANSPORT=inprocess \
"$MATERIAL_AGENT_PYTHON" - <<'PY'
from agent.tool_registry import load_callable_tools

tools = load_callable_tools()
result = tools["parse_composition"](formula="SiO2")
print(result.result)
PY
```

生产交互或重模型任务优先使用 REST/MCP 的常驻服务，避免在每个脚本进程里重复加载模型和 checkpoint。

## 3. MCP 通讯方式与端点

| Server | Streamable HTTP 地址 | stdio 模块 |
| --- | --- | --- |
| `materials-calc` | `http://127.0.0.1:8103/mcp` | `python -m mcp_servers.materials_calc` |
| `materials-document` | `http://127.0.0.1:8104/mcp` | `python -m mcp_servers.document_tool` |
| `matcurvs` | `http://127.0.0.1:8105/mcp` | `python -m mcp_servers.matcurvs_tool` |
| `materials-literature` | `http://127.0.0.1:8106/mcp` | `python -m mcp_servers.literature` |
| `materials-property` | `http://127.0.0.1:8107/mcp` | `python -m mcp_servers.property` |
| `materials-structure` | `http://127.0.0.1:8108/mcp` | `python -m mcp_servers.structure` |
| `materials-eln` | `http://127.0.0.1:8109/mcp` | `python -m mcp_servers.eln` |

两种通讯方式的边界：

- **Streamable HTTP**：长驻、可共享、便于同机多个 Harness 复用，统一经过超时、限流和可选 API Key 中间件；
- **stdio**：由 Harness 为每次会话启动独立子进程，不监听端口；适合本地调试和强进程隔离。

## 4. Codex 接入

### 4.1 推荐：本机 Streamable HTTP MCP

`local` 模式只监听回环地址，可用 `--no-auth` 生成不带令牌环境变量的配置：

```bash
cd /ABS/PATH/Mat-AI
export MATERIAL_AGENT_PYTHON="$PWD/.venv/bin/python"

./scripts/local_stack.sh start local

"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 \
  --no-auth \
  --output .codex/config.toml

codex
```

生成的 `.codex/config.toml` 包含 7 个 `[mcp_servers.<name>]` 段，每段指向对应端口的 `/mcp`。Codex 只应在可信项目目录中加载项目级配置；`.codex/` 已被 `.gitignore` 排除。

Agent 行为不需要 JSONL 配置文件：仓库根目录的 `AGENTS.md` 会向 Codex 说明
“遇到材料图谱、PDF 曲线、数据库或材料计算问题时优先调用 MCP 工具，并报告
证据与限制”。`.jsonl` 在本项目中只用于训练数据、任务清单或运行日志。

如果服务以 `api` 模式运行，使用环境变量传递令牌，不要写入 TOML：

```bash
export MATERIAL_AGENT_MCP_TOKEN='<same-token-as-api-key>'
"$MATERIAL_AGENT_PYTHON" scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 \
  --token-env MATERIAL_AGENT_MCP_TOKEN \
  --output .codex/config.toml
```

### 4.2 本机 Harness 使用 stdio

若 Harness 希望自行启动 MCP 子进程，将下面内容加入 Harness 配置并把路径替换为绝对路径：

```toml
[mcp_servers.materials-calc]
command = "/ABS/PATH/Mat-AI/.venv/bin/python"
args = ["-m", "mcp_servers.materials_calc"]
cwd = "/ABS/PATH/Mat-AI"
startup_timeout_sec = 30
tool_timeout_sec = 900
```

七个 server 的完整模板见 [mcp-config.example.toml](mcp-config.example.toml)。`matcurvs` 如使用外部 MatCurvs checkout，可通过 `PYTHONPATH` 把外部 `src` 和项目根目录传入，具体配置见模板注释。

### 4.3 Codex 复用验证提示词

打开 Codex 后，直接发送以下提示词验证工具是否真正通过 MCP 调用：

```text
请先列出你看到的 MCP server 和工具，确认是否为 7 个 server、41 个工具。
然后调用 parse_composition_tool 计算 SiO2，并原样报告 status、elements、
atom_fractions、mass_fractions 和 molar_mass_g_mol。
```

```text
调用 predict_xrd_peaks，参数为 formula="SiO2"、source="local"、
max_two_theta=80。只报告 source、status、caveat 和计算得到的 2θ 峰位；
明确说明这是理想粉末衍射计算，不是实验图谱或 Rietveld 精修。
```

```text
调用 matcurvs 的 extract_curves 分析 /ABS/PATH/sample.png；
报告 curve_count、coordinate_space、status、confidence 和 caveat。
如果返回 degraded，说明哪些量不能当作真实物理量使用。
```

如果 Codex 能列出并调用工具，但回答中出现未出现在工具输出里的数值，应优先检查 Harness 是否把工具结果正确传回模型，而不是修改科学计算代码。

## 5. 其他 Harness 与客户端

### 5.1 支持 MCP 的客户端

任何支持 MCP 的客户端都可以复用：

- 远程/常驻模式：填写 `http://127.0.0.1:8103/mcp` 到 `8109/mcp`；
- 本地子进程模式：使用 `python -m mcp_servers.<module>`；
- 工具发现：以 `deploy/mcp_registry.json` 为单一描述来源；
- 鉴权：`api` 模式下使用 `Authorization: Bearer <token>`，或发送 `X-API-Key`。

### 5.2 不支持 MCP 的 Harness

直接使用 REST API 即可获得同一套任务队列、Worker、trace 和 artifact：

```text
POST /v1/chat            普通对话
POST /v1/tools/run       调用单个工具
POST /v1/papers/process  PDF 工作流
GET  /v1/jobs/{id}       查询任务
GET  /v1/jobs/{id}/events SSE 事件
GET  /v1/artifacts/{id}/download 下载产物
```

不要绕过任务层直接复制工具内部实现；否则会丢失重试、超时、证据、trace 和 artifact。

### 5.3 给使用者的最小验证模板

每个订阅者拿到环境后，先运行这 5 条即可确认可复用：

```bash
export MATERIAL_AGENT_PYTHON="${MATERIAL_AGENT_PYTHON:-$PWD/.venv/bin/python}"
curl -fsS http://127.0.0.1:8090/ready
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
"$MATERIAL_AGENT_PYTHON" scripts/mcp_client_demo.py
"$MATERIAL_AGENT_PYTHON" scripts/demo_cli.py \
  --question "SiO2 的摩尔质量是多少？" --answer-mode deterministic --json
```

前三条验证服务与协议，第四条验证真实 MCP stdio 子进程，第五条验证 Agent 端到端输出。

## 6. 常驻服务、性能与缓存

生产体验优先使用常驻服务，而不是每次重新启动 Python：

```text
agent-api                FastAPI REST/SSE
4 个 worker               cpu / model / vision / gpu
PaddleOCR                Unix socket 常驻 OCR
Plottracer               Unix socket 常驻轨迹提取
7 个 MCP server          Streamable HTTP
llama-server             本地 OpenAI-compatible 模型服务（健康 GPU 上）
```

默认 transport 可用环境变量切换：

```bash
export MATERIAL_AGENT_TOOL_TRANSPORT=auto       # 默认：优先可用 HTTP MCP，可回退
export MATERIAL_AGENT_TOOL_TRANSPORT=mcp_http   # 强制 HTTP MCP
export MATERIAL_AGENT_TOOL_TRANSPORT=inprocess  # 进程内，适合单测/脚本
```

`materials-literature` 和 `matcurvs` 默认作为共享常驻服务，不应在每个 worker 进程重复加载。需要限制共享服务回退时使用：

```bash
export MATERIAL_AGENT_SHARED_ONLY_SERVERS=materials-literature,matcurvs
```

日志与运行状态：

```text
data/logs/               各服务日志
data/runtime/            pid、socket、部署模式、隧道状态
data/jobs/               SQLite 任务状态
data/artifacts/          可下载结果
agent/trace_store.py     trace 存储
```

## 7. 故障排查

| 现象 | 常见原因 | 处理 |
| --- | --- | --- |
| `connection refused` | 服务栈未启动或端口不是 8103-8109 | `local_stack.sh status`；查看 `data/logs/mcp-*.log` |
| HTTP 401 | 以 `api` 模式运行但客户端没有带正确 Key | 设置 `MATERIAL_AGENT_API_KEY` 或 `MATERIAL_AGENT_MCP_TOKEN`；Codex 配置不要写死真实 Key |
| Codex 看不到工具 | 配置文件位置不对、cwd 不是项目根目录、MCP 未就绪 | 先从项目根目录运行 `check_mcp_stack.py`；确认 `.codex/config.toml` 或 Harness 配置被加载 |
| stdio server 退出 | 依赖缺失、stdout 被业务日志污染、Python 路径错误 | 使用 `$MATERIAL_AGENT_PYTHON`；不要把调试 `print` 写到 stdio 协议流 |
| 工具返回 `insufficient_input` | 缺少真实坐标、单位、比例尺或必要参数 | 补输入；不要把 `pixel`/`normalized_manual` 当真实物理量 |
| 工具返回 `degraded` | 主模型/权重不可用或坐标标定不完整 | 查看 `warnings`、`provenance`、`caveat`；需要定量结论时补模型或人工复核 |
| GPU 工具失败或整栈异常 | 显存不足或硬件显存完整性故障 | 先停 GPU 服务并运行 `scripts/check_gpu_memory_integrity.py`；未通过前用 `CUDA_VISIBLE_DEVICES=''` |
| 409 / 重复任务异常 | `request_id` 或 `idempotency` 冲突 | 更换请求 ID，或查询已有 job，不要用新 ID 重放同一提交 |
| PDF 结果 `partial` | 扫描件、缺目录、无 Figure caption 或图表不可解析 | 下载 JSON/CSV/XLSX 核查，必要时指定 `page`、`figure_label`、`requested_family` |

## 8. 安全与发布边界

- 运行密钥只放在 `data/runtime/security.env` 或当前进程环境变量，权限建议 `600`；
- `config.json`、私有历史记录、`.codex/`、`data/`、`training_runs/`、`eval/`、模型权重和下载 runtime 均不入 Git；
- 临时分享地址和 `access_token` 属于短期凭据，不写入文档、截图或 Git 历史；
- MCP HTTP 只应在 loopback 或有认证的反向代理后暴露；不要直接把 8103-8109 暴露到公网；
- 如果曾把 Token、API Key 或私钥发进公开渠道，先撤销并轮换，再清理历史；仅删除文件不能使已泄露的密钥失效。

## 9. 相关文档

- [系统架构说明](ARCHITECTURE.md)
- [材料分析可靠性与拒绝条件](MATERIALS_ANALYSIS_CONTRACT.md)
- [工具契约、策略与追踪](TOOL_CONTRACTS_AND_TRACING.md)
- [MatCurvs 生产链路、补丁与收益](MATCURVS_PATCH_AND_OPTIMIZATION_CN.md)
- [模型资产与发布说明](MODEL_ASSETS_AND_RELEASE_CN.md)
- [配置示例](../config.example.json)
