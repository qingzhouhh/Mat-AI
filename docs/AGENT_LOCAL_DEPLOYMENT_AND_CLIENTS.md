# Materials Agent 本地部署、Codex、HTML 与各环境使用指南

> 当前推荐入口为 [操作与 Harness 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)。本文保留详细的历史环境与部署背景；如果测试数字、工具数量或运行状态与 README/操作指南不一致，以后者为准。

本文是统一入口，覆盖：

- 本地启动 Agent、worker 和 7 个 MCP server；
- HTML 交互页面的 API Key 登录和附件分析；
- REST API 调用；
- Codex 通过 stdio 或 Streamable HTTP MCP 调用；
- Python 直接调用 Agent/tool；
- 命令行 demo；
- 本地、SSH 隧道、私有网络和 Docker Compose 环境；
- 稳定样例、测试方法、常见故障和安全边界。

三份深度材料：

- [MatCurvs 数据、模型与链路](../interview/01_MATCURVS_OPTIMIZATION.md)
- [Agent 与 MCP Workflow](../interview/02_AGENT_MCP_WORKFLOW.md)
- [框架代码与使用手册](../interview/03_FRAMEWORK_CODE_AND_USAGE.md)

## 1. 当前状态

当前验证环境：

```text
Linux
Python 3.12
NVIDIA RTX 3090 24 GiB
Qwen3-14B llama-server
7 个 MCP server / 41 个工具
Materials Project：materials-property:8107 的内部数据 Provider（无 8110 端口）
CPU/model/vision/GPU 四个资源 worker
SQLite job/trace/ELN
本地 content-addressed artifact
```

已验证：

```text
agent/tests: 526 passed (2026-12-18)
MCP: 7/7 initialize + tools/list
tools: 41/41 callable + typed schema + policy
readiness: ready
deployment mode: local / api 可切换，stdio MCP 两种模式下均可用
Hold-90 v70: 90/90 valid, exact K 100%, panel LR0.5/0.6/0.7 = 68.52/49.30/23.87%, mean IoU 0.5504
Test100 HTTP: 100/100, curve count match 100, family match 95, verification 100/100, problem samples 6
```

`local` 模式用于本机开发，`api` 模式统一要求 HTTP 业务接口和 7 个
Streamable HTTP MCP 的 API Key；两种模式共享代码和端口，不改变 stdio MCP
的启动方式。当前主机只监听 loopback，没有公网 HTTPS 反向代理，远程体验优先
使用 SSH 隧道，不能直接暴露到公网。

## 2. 目录和关键文件

项目根目录：

```text
/root/autodl-tmp/mat-ai/projects/material-agent
```

主要文件：

| 文件 | 用途 |
| --- | --- |
| `config.json` | 模型、路径、检索和 MatCurvs 配置 |
| `scripts/local_stack.sh` | 启动/停止 API、worker、MCP |
| `agent/api.py` | REST 和 HTML 入口 |
| `agent/worker.py` | durable job worker |
| `agent/agent_service.py` | 常驻 Agent 服务 |
| `deploy/mcp_registry.json` | 7 server/38 tool 单一注册表 |
| `deploy/security.env.example` | 认证和配额示例 |
| `web/chat.html` | 自然语言聊天页面 |
| `web/studio.html` | Mat-AI 分区工作台 |
| `web/demo.html` | 任务与可靠性控制台 |
| `web/tool_registry.html` | 工具契约页面 |
| `data/demo_samples/` | 稳定演示输入 |

## 3. 前置条件

### 3.1 Python 与运行环境

当前默认：

```text
/root/autodl-tmp/local-llama/venv/bin/python
```

可通过环境变量覆盖：

```bash
export MATERIAL_AGENT_PYTHON=/path/to/python
```

### 3.2 llama-server

默认地址：

```text
http://127.0.0.1:8080
```

快速检查：

```bash
curl http://127.0.0.1:8080/health
```

`local_stack.sh` 不负责启动 llama-server。它需要提前运行。

确认 8080 未监听后，可按当前生产参数启动：

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
LLAMA_BIN=/root/for_SICCAS/local-llama/src/build/bin/llama-server
LLAMA_MODEL=/root/autodl-tmp/local-llama/models/Qwen3-14B-Q4_K_M.gguf
LLAMA_LOG="$PWD/data/logs/llama-server.log"
LLAMA_PID_FILE="$PWD/data/runtime/llama-server.pid"

mkdir -p data/logs data/runtime
nohup "$LLAMA_BIN" \
  -m "$LLAMA_MODEL" \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -b 1024 -ub 512 -ngl 99 \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --parallel 1 --temp 0.6 --top-p 0.95 --top-k 20 \
  >"$LLAMA_LOG" 2>&1 </dev/null &
echo $! > "$LLAMA_PID_FILE"
```

等待就绪：

```bash
for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1; then
    echo "llama-server ready after ${i}s"
    break
  fi
  sleep 1
done
curl -fsS http://127.0.0.1:8080/health
```

`local_stack.sh stop` 不会停止单独启动的 `llama-server`；需要按
`data/runtime/llama-server.pid` 校验命令行后发送 `SIGTERM`。完整门禁顺序和失败
回滚见 [GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md](GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md)。

### 3.3 模型和数据

确认：

- `data/` 可写；
- `training_runs/` 和 MatCurvs checkpoint 路径存在；
- Qwen 模型路径与 `config.json` 一致；
- 磁盘至少有足够空间保存 jobs、artifacts、uploads 和 outputs。

### 3.4 GPU 节点健康门禁

**不要先用 `llama-server` 或 Agent 测试一张未知 GPU。** 当前节点 2026-12-22 的
冷重启复测已经证明：空载 256 MiB 探针 5/5 通过并不代表整卡健康；加载约
`12832 MiB` 后会出现 171 字节 `0x00 → 0x55`，单进程 16 GiB 分配在约 11.68 GiB
偏移处也会出现 `0x00 → 0x04`。当前主机因此保持停止，等待迁移。

迁移或换卡后必须在空载状态先执行：

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
PY=/root/autodl-tmp/local-llama/venv/bin/python

for i in $(seq 1 5); do
  "$PY" scripts/check_gpu_memory_integrity.py --json || exit 1
done
```

还必须执行 16 GiB 单进程三轮隔离测试；启动 `llama-server` 后 5 次探针、启动完整
Agent GPU 服务后 5 次探针以及 Qwen-VL 推理后的 3～5 次探针也全部通过，才可对外
提供链接。完整命令和输出见
[GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md](GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)。

降低显存占用可能暂时避开故障区域，但分配地址不受保证，不能作为正式修复或正式
结果依据。

## 4. 五分钟快速启动

以下启动流程只适用于已通过 GPU 门禁的健康节点；当前故障节点不得继续启动。

完整启动顺序不能跳过门禁：

1. Gate A：空卡执行 16 GiB 三轮测试和 256 MiB 探针 5 次；
2. 按 3.2 节启动 `llama-server`，等待 `/health` 正常，再跑 256 MiB 探针 5 次；
3. 启动 Agent `dual`：`scripts/local_stack.sh start dual`；
4. 检查 `scripts/local_stack.sh status`、`scripts/local_stack.sh check-http` 与
   `http://127.0.0.1:8090/ready`、`http://127.0.0.1:8091/ready`；
5. 完成一次 Qwen3-VL 分类和计数后再跑显存探针 3～5 次，全部通过才可开公网隧道。

上述每一步的完整命令、等待逻辑和失败回滚见
[GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md](GPU_NODE_ACCEPTANCE_TEST_COMMANDS_CN.md)。

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent

scripts/local_stack.sh start
scripts/local_stack.sh status
```

`local_stack.sh` 支持 `local`、`api`、`dual` 三种显式部署模式，共用同一套 API
代码、worker、SQLite 任务库和 7 个 MCP server，不复制代码，也不影响 stdio MCP：

```bash
# 本机开发：HTTP/Studio/MCP 不要求 API Key，stdio 也可直接使用
scripts/local_stack.sh start local
scripts/local_stack.sh restart local

# 受控远程体验：HTTP API、Studio 内业务接口和 MCP 统一要求 API Key
scripts/local_stack.sh restart api

# 双入口：8090 本机免 Key；8091 强制 API Key，供外网映射
$PY scripts/init_api_key.py
scripts/local_stack.sh restart dual

# 分别做协议级验收
scripts/local_stack.sh check-stdio
scripts/local_stack.sh check-http
```

`api` 模式会在启动前强制设置 `MATERIAL_AGENT_REQUIRE_AUTH=true`，并从环境变量或
`data/runtime/security.env` 读取 token。缺少 token 时命令直接失败，且不会先停掉
现有服务。`status` 会显示 `deployment-mode`，实际模式记录在
`data/runtime/stack.mode`。当前主机保留 `dual` 模式，因此本机与受鉴权远程入口
可以同时使用。

### 4.1 双模式（`dual`）

`dual` 适合“本机方便自己用，同时给面试官或远程用户一个受鉴权入口”：

```text
127.0.0.1:8090   agent-api         local 免 Key，不映射到外网
127.0.0.1:8091   agent-api-public  API Key 强制鉴权，只映射这个端口
```

两个 API 入口共享同一 SQLite job 数据库、四个 Worker、artifact、trace、review
queue 和 ELN，不会形成两套割裂的数据。`dual` 模式下 8103–8109 的 MCP 服务仍只
监听回环地址；公网只应映射 8091。若确实需要外部直连 MCP，应使用 `api` 模式并
单独配置受控网络与鉴权，而不是在 `dual` 中暴露 MCP 端口。

首次生成随机 Key：

```bash
$PY scripts/init_api_key.py
```

脚本把 Key 写入 `data/runtime/security.env`，不打印值，并把权限设为 `0600`。需要
取出以私下发送给演示对象时：

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
set -a; source data/runtime/security.env; set +a
printf '%s\n' "$MATERIAL_AGENT_API_KEY"
```

双入口验收：

```bash
# 本机入口：免 Key 200
curl -s -o /dev/null -w '%{http_code}\n' \
  http://127.0.0.1:8090/v1/operations

# 鉴权入口：无 Key 401
curl -s -o /dev/null -w '%{http_code}\n' \
  http://127.0.0.1:8091/v1/operations

# 鉴权入口：带 Key 200
set -a; source data/runtime/security.env; set +a
curl -s -o /dev/null -w '%{http_code}\n' \
  -H "X-API-Key: $MATERIAL_AGENT_API_KEY" \
  http://127.0.0.1:8091/v1/operations
```

外网隧道、AutoDL 自定义服务或公网反向代理必须指向 `8091`，不能指向 `8090`。

正常状态：

```text
agent-api-public     running
agent-api            running
agent-worker-cpu     running
agent-worker-model   running
agent-worker-vision  running
agent-worker-gpu     running
mcp-materials-calc   running
mcp-document         running
mcp-matcurvs         running
mcp-literature       running
mcp-property         running
mcp-structure        running
mcp-eln              running
agent-readiness      ready
public-api-readiness ready
```

打开：

```text
Chat:         http://127.0.0.1:8090/chat
Task console: http://127.0.0.1:8090/demo
Tool registry:http://127.0.0.1:8090/demo/tools
OpenAPI:      http://127.0.0.1:8090/docs
Studio:       http://127.0.0.1:8090/studio
```

停止：

```bash
scripts/local_stack.sh stop
```

重启：

```bash
scripts/local_stack.sh restart
```

## 5. 端口

| 服务 | 地址 |
| --- | --- |
| Agent API / HTML | `127.0.0.1:8090` |
| Agent 鉴权入口（dual） | `127.0.0.1:8091` |
| llama-server | `127.0.0.1:8080` |
| materials-calc MCP | `127.0.0.1:8103/mcp` |
| document MCP | `127.0.0.1:8104/mcp` |
| matcurvs MCP | `127.0.0.1:8105/mcp` |
| literature MCP | `127.0.0.1:8106/mcp` |
| property MCP | `127.0.0.1:8107/mcp` |
| structure MCP | `127.0.0.1:8108/mcp` |
| ELN MCP | `127.0.0.1:8109/mcp` |

普通 HTML 用户只需要 `8090`。

只有 Codex/MCP client 直连远端 MCP 时才需要 `8103-8109`。

## 6. HTML 登录和交互使用

### 6.1 当前登录方式

当前没有用户名/密码、邮箱验证码或 OIDC 登录页。

HTML 使用的是 API Key：

```text
API Key 输入框 -> X-API-Key 请求头
```

API Key 会保存在浏览器 localStorage。

Session ID 不是认证信息，只用于关联同一段对话。

### 6.2 本地无认证模式

默认 loopback 开发环境可以不配置 API Key：

```text
Material Agent Chat 页面
API Key 留空
Session ID 自动生成或手动填写
```

此时仅适合本机开发。

### 6.3 启用 API Key

服务端启动前：

```bash
export MATERIAL_AGENT_API_KEY='long-random-token'
export MATERIAL_AGENT_API_KEY_USER='local-user'
export MATERIAL_AGENT_API_KEY_ROLE='admin'
export MATERIAL_AGENT_REQUIRE_AUTH=true

scripts/local_stack.sh restart
```

更推荐使用部署切换入口和独立环境文件，避免把 token 留在 shell 历史里：

```bash
cp deploy/security.env.example data/runtime/security.env
chmod 600 data/runtime/security.env
# 编辑 security.env，替换为至少 32 字节随机 token
scripts/local_stack.sh restart api
```

`api` 模式只公开 `/studio`、`/chat` 等静态外壳和健康检查；页面内调用的
`/v1/*`、`/mcp` 仍必须携带 `X-API-Key` 或 `Authorization: Bearer ...`。Studio
设置菜单提供 API Key 输入框，token 仅保存在浏览器 `localStorage`，不会写入
Session ID 或页面 URL。

浏览器打开 `/chat`，在 API Key 输入框填入：

```text
long-random-token
```

### 6.4 多用户 API Key

```bash
export MATERIAL_AGENT_API_KEYS_JSON='{
  "alice-token": {
    "user": "alice",
    "role": "user",
    "requests_per_minute": 60
  },
  "admin-token": {
    "user": "admin",
    "role": "admin",
    "requests_per_minute": 300
  }
}'
export MATERIAL_AGENT_REQUIRE_AUTH=true

scripts/local_stack.sh restart
```

认证后：

- `X-User-Id` 不能覆盖 token 对应的用户；
- 用户上传、输出和 artifact 按身份隔离；
- 普通 user 不能运行 debug 和模型训练 operation；
- 配额和限流按身份生效。

### 6.5 浏览器操作流程

1. 打开 `/chat`。
2. 输入 API Key，本地开发可留空。
3. 确认 Session ID。
4. 输入文字，或选择一个/多个图片/PDF。
5. 点击发送。
6. 页面显示 elapsed time、进度条和取消按钮。
7. 完成后先显示图表卡片和答案。
8. 展开后查看工具证据、trace 和完整 artifact。

多文件：

- 最多 20 个；
- 最多 3 个并行上传；
- 分析按 batch job 逐项执行；
- 单个文件失败不会清除其他结果。

### 6.6 HTML 页面

`/chat`：

- 自然语言 Agent；
- 图片、PDF 和多文件；
- 图表、置信度、cancel、trace、artifact。

`/demo`：

- 直接提交 PDF/图片 workflow；
- Jobs、Registry、可靠性约束、Cluster health。

`/demo/tools`：

- 41 个工具；
- schema、timeout、Max Try、read-only；
- JSON Schema 展开。

`/docs`：

- FastAPI OpenAPI；
- 可直接测试 REST 请求。

## 7. REST API 使用方法

### 7.1 健康检查

```bash
curl http://127.0.0.1:8090/health
curl http://127.0.0.1:8090/ready
```

### 7.2 上传

```bash
curl -X POST http://127.0.0.1:8090/v1/uploads \
  -H 'X-User-Id: demo-user' \
  -F 'file=@data/demo_samples/03_al2p_xps.jpg'
```

返回示例：

```json
{
  "filename": "upload_xxx.jpg",
  "original_filename": "03_al2p_xps.jpg",
  "path": "upload_xxx.jpg",
  "size": 40338
}
```

### 7.3 提交自然语言任务

```bash
curl -X POST http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: demo-user' \
  -H 'X-Session-Id: demo-session' \
  -H 'X-Request-ID: client-request-001' \
  -d '{
    "message": "分析这张图，说明材料、峰位、坐标和可靠性",
    "attachment_path": "upload_xxx.jpg",
    "conversation": [],
    "session_id": "demo-session"
  }'
```

如果配置了 API Key，增加：

```http
X-API-Key: <token>
```

### 7.4 SSE 实时事件

```bash
curl -N -H 'X-User-Id: demo-user' \
  'http://127.0.0.1:8090/v1/jobs/<job_id>/events'
```

事件状态：

```text
succeeded
failed
cancelled
```

### 7.5 获取结果

```bash
curl -H 'X-User-Id: demo-user' \
  http://127.0.0.1:8090/v1/jobs/<job_id>/result
```

### 7.6 取消

```bash
curl -X POST \
  -H 'X-User-Id: demo-user' \
  http://127.0.0.1:8090/v1/jobs/<job_id>/cancel
```

### 7.7 查询 trace

```bash
curl -H 'X-User-Id: demo-user' \
  http://127.0.0.1:8090/v1/traces/<trace_id>
```

### 7.8 下载 artifact

```bash
curl -L \
  -H 'X-User-Id: demo-user' \
  -o result.xlsx \
  http://127.0.0.1:8090/v1/artifacts/<artifact_id>/download
```

### 7.9 直接提交 operation

```bash
curl -X POST http://127.0.0.1:8090/v1/jobs \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: demo-user' \
  -d '{
    "operation": "matcurvs.extract",
    "input": {
      "image_path": "upload_xxx.jpg",
      "curve_count": 3
    }
  }'
```

查看 operation policy：

```bash
curl -H 'X-User-Id: demo-user' \
  http://127.0.0.1:8090/v1/operations
```

## 8. Codex 调用

### 8.1 推荐方式：远程 Streamable HTTP MCP

先启动本地栈：

```bash
scripts/local_stack.sh restart
```

若远程客户端需要鉴权，先以 `api` 模式启动，并让客户端发送与 API 相同的 token：

```bash
scripts/local_stack.sh restart api
export MATERIAL_AGENT_MCP_TOKEN='same-token-as-api-key'
```

stdio 与 Streamable HTTP 可以同时存在：stdio 不监听端口，不受 HTTP 认证中间件
影响；HTTP MCP 监听 `127.0.0.1:8103-8109`，统一经过认证、限流和工具超时中间件。

生成项目级 Codex 配置：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/generate_codex_mcp_config.py \
  --host 127.0.0.1 \
  --output .codex/config.toml
```

如果服务配置了 token：

```bash
export MATERIAL_AGENT_MCP_TOKEN='same-token-as-api-key'
```

配置示例：

```toml
[mcp_servers.matcurvs]
url = "http://127.0.0.1:8105/mcp"
bearer_token_env_var = "MATERIAL_AGENT_MCP_TOKEN"
startup_timeout_sec = 30
tool_timeout_sec = 900
```

然后从可信项目目录启动 Codex：

```bash
codex
```

Codex 中可以要求：

```text
用 materials-calc 计算 LiCoO2 的摩尔质量
用 materials-document 找这篇 PDF 的 Figure 3 并提取曲线
用 matcurvs 分析 data/demo_samples/03_al2p_xps.jpg
用 materials-eln 查询最近的烧结实验
```

### 8.2 stdio MCP

每个 server 也可以独立通过 stdio 启动，例如：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  -m mcp_servers.matcurvs_tool
```

Codex 配置示例：

```toml
[mcp_servers.matcurvs]
command = "/root/autodl-tmp/local-llama/venv/bin/python"
args = ["-m", "mcp_servers.matcurvs_tool"]
cwd = "/root/autodl-tmp/mat-ai/projects/material-agent"
startup_timeout_sec = 30
tool_timeout_sec = 900
```

stdio 更适合本机单用户；远程团队建议 HTTP MCP。

### 8.3 检查 Codex 看到的工具

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/check_mcp_stack.py
```

预期：

```text
7 个 server 全部 ok
41 个 tool 全部可见
```

## 9. Python 直接调用

### 9.1 直接调用 Agent

```python
from agent.core import MaterialsAgent
from agent.tool_registry import register_all

agent = MaterialsAgent()
register_all(agent)

result = agent.run("LiCoO2 的摩尔质量是多少？")
print(result["answer"])
print(result["evidence"])
```

### 9.2 直接调用工具

```python
from agent.tool_registry import load_callable_tools

tools = load_callable_tools()
result = tools["parse_composition"](formula="LiCoO2")
print(result.result)
```

默认使用 `MATERIAL_AGENT_TOOL_TRANSPORT`：

```text
inprocess
mcp_http
auto
```

本地栈默认使用 `auto`。`materials-literature` 和 `matcurvs` 还受以下配置保护，
HTTP MCP 不可用时不会回退到 worker 进程重复加载重模型：

```bash
export MATERIAL_AGENT_SHARED_ONLY_SERVERS=materials-literature,matcurvs
```

四个 worker 只领取各自的 `cpu / model / vision / gpu` 队列；交互式 `/v1/chat`
优先级为 200，批量 `/v1/chat/batch` 优先级为 60。

## 10. 命令行 demo

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/demo_cli.py
```

输入：

```text
LiCoO2 的摩尔质量是多少？
```

预期：

```text
97.873 g/mol
```

## 11. 样例

稳定样例位于：

```text
data/demo_samples/
```

| 文件 | 类型 | 推荐问题 |
| --- | --- | --- |
| `01_micrograph.png` | 显微图 | 分析这张显微图 |
| `02_xrd_pattern.png` | XRD | 提取曲线和峰位 |
| `03_al2p_xps.jpg` | Al 2p XPS | 分析材料和坐标 |
| `04_si2p_xps.jpg` | Si 2p XPS | 分析并导出坐标 |
| `05_p06_wang_li_ion.pdf` | Li-ion paper | 自动寻找候选曲线图 |
| `06_li_s_bht_curves.pdf` | Li-S paper | 提取 Figure 3 曲线 |
| `07_vs4_raman.jpg` | Raman | 分析 Raman 峰和 ID/IG |

更多说明：

- [Demo Samples](DEMO_SAMPLES.md)

## 12. 各环境部署

### 12.1 本机开发

```text
Browser -> 127.0.0.1:8090
Worker -> localhost MCP
Models -> local GPU
```

适合：

- 开发；
- 单用户调试；
- 面试演示。

安全：

- 只绑定 loopback；
- 可以暂时不启用 token；
- 不要暴露公网。

### 12.2 本机启用认证

```bash
export MATERIAL_AGENT_API_KEYS_JSON='{
  "demo-token":{"user":"demo","role":"user"}
}'
export MATERIAL_AGENT_REQUIRE_AUTH=true
scripts/local_stack.sh restart
```

等价的部署模式命令是 `scripts/local_stack.sh restart api`。验收应确认：

```text
/studio 无 key                  -> 200（只返回静态外壳）
/v1/operations 无 key           -> 401
/v1/operations 带 key           -> 200
/mcp 无 key                     -> 401
7 个 /mcp 带 key initialize     -> 全部成功
check-stdio                     -> stdio 不受 HTTP 认证影响
```

浏览器 API Key 填 `demo-token`。

### 12.2.1 一键外网分享（无感 API Key）

临时给外部人员演示时，推荐保持 `dual` 模式并运行：

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python
scripts/local_stack.sh restart dual
bash scripts/share_studio.sh share
bash scripts/share_studio.sh status
bash scripts/share_studio.sh url
```

脚本会依次输出三项信息：

```text
public_base_url=https://<temporary-domain>.tunnelmole.net
public_studio_url=https://<temporary-domain>.tunnelmole.net/studio
one_click_studio_url=https://<temporary-domain>.tunnelmole.net/studio#access_token=<token>
```

把 `one_click_studio_url` 发给演示对象即可。对方第一次打开时，页面会在业务脚本
之前加载 `/assets/mat-ai-access-bootstrap.js`，读取 `#access_token=`，自动写入
浏览器 `localStorage`（`materialsAgentStudioApiKey` 和
`materialsChatApiKey`），随后立即从地址栏移除 fragment。之后 Studio 的普通请求、
SSE 事件流、文件上传、artifact 下载以及 Chat 请求都会自动带 `X-API-Key`，不需要
用户在设置里手动粘贴密钥。

行为与边界：

- `dual` 模式：Tunnelmole 指向 `8091`，带服务端 API Key 鉴权，附带一键链接；
- `api` 模式：Tunnelmole 指向受鉴权的 `8090`，结果相同；
- `local` 模式：只适合临时体验，隧道指向免鉴权 `8090`，脚本不附带令牌；
- URL fragment 按浏览器规范不会出现在 HTTP 请求行、服务端访问日志或 Referer 中；
- 一键链接本身仍是访问凭据，泄露后持有者可以直接使用，不要放进公开群聊或公开仓库；
- 分享由独立常驻 `tunnelmole_daemon.py` 管理；`local_stack.sh restart` 只更新
  业务进程，不会停止隧道，守护会复用同一端口上的现有隧道；
- 客户端意外退出时守护按 1 秒起、1.6 倍增长的退避自动重连，上限 30 秒；状态写入
  `data/runtime/tunnel/state.json`，当前地址写入 `public-url.txt`；
- 免费隧道 12 小时到期时客户端不一定立即退出；守护会识别
  `connection has timed out` / `Free tunnels time out` 日志，终止旧客户端并自动
  重连，避免进程仍显示 running 但公网地址已经失效；
- 免费 Tunnelmole 的随机域名仍不是永久地址：主机重启、守护被显式停止或底层随机
  会话重建后仍可能变化。需要固定地址时，应使用 Tunnelmole 付费预订子域、自有域名
  + Cloudflare Named Tunnel，或带固定域名的公网反向代理；
- 已购买 Tunnelmole 预订子域并完成客户端授权后，可执行
  `MATERIAL_AGENT_TMOLE_SUBDOMAIN=mat-ai-demo bash scripts/share_studio.sh share`
  使用固定子域；授权密钥只按 Tunnelmole 控制台说明保存在本机客户端配置中，不写进
  仓库、脚本、日志或本文件；
- 官方仪表盘当前（2026-12-21 页面）Starter 套餐含 2 个预订子域，月付
  `$3.99/月`、年付折合 `$2.99/月`；订阅在
  `https://dashboard.tunnelmole.com` 通过结算页面购买，价格和额度以结算页为准；
- 旧链接需要失效时，运行 `$PY scripts/init_api_key.py --force`，再执行
  `scripts/local_stack.sh restart dual`，旧密钥会立即失效；
- 停止分享使用 `bash scripts/share_studio.sh stop`，服务本身仍保留在本机。

验收命令：

```bash
PUBLIC_URL='https://<temporary-domain>.tunnelmole.net'
curl -fsS "$PUBLIC_URL/studio" >/dev/null
curl -fsS "$PUBLIC_URL/assets/mat-ai-access-bootstrap.js" >/dev/null
curl -sS -o /dev/null -w '%{http_code}\n' "$PUBLIC_URL/v1/operations"  # 401
```

### 12.3 SSH 隧道

远端 AutoDL/Linux 主机：

```bash
ssh -N -p <port> \
  -L 8090:127.0.0.1:8090 \
  -L 8103:127.0.0.1:8103 \
  -L 8104:127.0.0.1:8104 \
  -L 8105:127.0.0.1:8105 \
  -L 8106:127.0.0.1:8106 \
  -L 8107:127.0.0.1:8107 \
  -L 8108:127.0.0.1:8108 \
  -L 8109:127.0.0.1:8109 \
  user@host
```

只使用 HTML 时：

```bash
ssh -N -p <port> \
  -L 8090:127.0.0.1:8090 \
  user@host
```

本地访问：

```text
http://127.0.0.1:8090/chat
```

远程体验建议同时开启 `api` 模式，这样即使 SSH 转发到本机的其他程序占用端口，
业务 API 和 MCP 仍有独立的 API Key 边界。当前主机只监听 `127.0.0.1`；没有
nginx/Caddy/Cloudflare 等公网 TLS 入口，因此不能把当前方案描述成公网 HTTPS
部署。需要直接公网访问时，必须额外配置 TLS 反向代理、认证、限流和审计。

### 12.4 团队私有网络

推荐：

```text
HTTPS reverse proxy
-> Agent API
-> private MCP network
```

最低安全要求：

- API Key/OIDC；
- TLS；
- 用户/任务配额；
- MCP allowlist；
- 上传大小限制；
- artifact 权限校验；
- 日志和备份。

### 12.5 Docker Compose

当前 Compose 是部署骨架，不是已在当前主机实际构建的生产环境：

```bash
docker compose -f deploy/docker-compose.yml up --build
```

仅 API 回放：

```bash
docker compose -f deploy/docker-compose.demo.yml up -d
```

当前限制：

- 本机未安装 Docker；
- SQLite/本地 artifact 仍是单机实现；
- PostgreSQL/Redis/MinIO 只是 profile-gated 迁移目标；
- 模型和数据需要 volume 或 bundle。

### 12.6 生产集群

尚未完成：

- PostgreSQL job/audit；
- Redis distributed lease/rate limit；
- MinIO/S3 artifact；
- 多主机共享存储；
- GPU admission control；
- OIDC/RBAC；
- backup/retention/DR。

## 13. 环境变量

### Agent

```bash
MATERIAL_AGENT_PYTHON
MATERIAL_AGENT_TOOL_TRANSPORT=auto
MATERIAL_AGENT_MCP_HOST=127.0.0.1
```

### 认证

```bash
MATERIAL_AGENT_API_KEY
MATERIAL_AGENT_API_KEY_USER
MATERIAL_AGENT_API_KEY_ROLE
MATERIAL_AGENT_API_KEYS_JSON
MATERIAL_AGENT_REQUIRE_AUTH
MATERIAL_AGENT_MCP_TOKEN
```

### Quotas

```bash
MATERIAL_AGENT_RATE_LIMIT_PER_MIN=120
MATERIAL_AGENT_MAX_ACTIVE_JOBS=4
MATERIAL_AGENT_MAX_INPUT_BYTES=65536
MATERIAL_AGENT_MAX_UPLOAD_BYTES=268435456
MATERIAL_AGENT_MAX_ARTIFACTS_PER_USER=1000
```

### Runtime

```bash
MATERIAL_AGENT_JOB_DB
MATERIAL_AGENT_TRACE_DB
MATERIAL_AGENT_ELN_DB
MATERIAL_AGENT_WORKER_POLL_SECONDS=0.25
MATERIAL_AGENT_SERVICE_MAX_REQUESTS=100
MATERIAL_AGENT_SQLITE_TIMEOUT_SECONDS=5
```

示例文件：

```text
deploy/security.env.example
```

## 14. 故障排查

### HTML 打不开

```bash
scripts/local_stack.sh status
curl http://127.0.0.1:8090/health
```

### 401

- 浏览器 API Key 与服务端 token 不一致；
- remote MCP 的 `MATERIAL_AGENT_MCP_TOKEN` 未设置；
- `MATERIAL_AGENT_REQUIRE_AUTH=true` 但请求没有 token。

### `/ready` 失败

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/check_mcp_stack.py
```

检查：

- token；
- port；
- module import；
- MCP initialize；
- tools/list。

### Job 一直 running

```bash
curl -H 'X-User-Id: demo-user' \
  'http://127.0.0.1:8090/v1/jobs/<job_id>?include_result=false'
```

查看：

```text
heartbeat_age_seconds
stale
deadline_remaining_seconds
error_code
```

### 500

看：

```text
response.request_id
data/logs/agent-api.log
```

当前约定：

- SQLite 暂时故障 -> `503 database_unavailable`；
- 未知异常 -> 结构化 `500`；
- GET 可有限重试；
- POST 不自动重试。

### 分析慢

先区分：

```text
首次图片：Plottracer + OCR + 模型加载
缓存图片：Agent 服务/worker/SSE 连接开销
PDF：文档解析 + 多 panel 提取
```

资源检查：

```bash
free -h
nvidia-smi
df -h
```

同图缓存：

```text
count cache
calibration cache
semantic OCR cache
trajectory cache
```

### Worker 活着但不处理

```bash
tail -f data/logs/agent-worker-cpu.log
tail -f data/logs/agent-worker-model.log
tail -f data/logs/agent-worker-vision.log
tail -f data/logs/agent-worker-gpu.log
```

曾经出现过磁盘满时：

```text
OperationalError: unable to open database file
```

此时需要释放磁盘并重启 worker。

## 15. 测试与验收

### Agent

```bash
PYTHONPATH=. \
  /root/autodl-tmp/local-llama/venv/bin/python \
  -m pytest agent/tests -q
```

### MCP

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/check_mcp_stack.py
```

### 单机

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/verify_single_host_runtime.py
```

### HTML JS

```bash
node -e '
const fs=require("fs");
const h=fs.readFileSync("web/chat.html","utf8");
for(const m of h.matchAll(/<script>([\s\S]*?)<\/script>/g))
  new Function(m[1]);
console.log("ok");
'
```

## 16. 面试演示最短路径

1. `scripts/local_stack.sh status`
2. 打开 `/chat`
3. 问 `LiCoO2 的摩尔质量是多少？`
4. 上传 `03_al2p_xps.jpg`
5. 展示峰表、置信度、坐标和 artifact
6. 展开 trace
7. 上传 `05_p06_wang_li_ion.pdf`
8. 展示自动排除结构图、选择 Figure 3
9. 打开 `/demo/tools`
10. 展示 41 tools、timeout、Max Try、schema

## 17. 重要边界

- 当前 HTML 没有用户名密码登录，只用 API Key；
- loopback 无认证只适合开发；
- 远程 MCP 不应直接裸暴露；
- SQLite/本地文件仍是单机 MVP；
- Docker Compose 尚未在当前主机实际构建；
- official MatCurvs 完整 checkpoint 不可得；
- DFT/MD 工具只生成接口模板；
- `degraded` 和 fallback 不能当成 official 完整复现。
