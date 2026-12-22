# GPU 新节点验收、llama-server 与 Agent dual 启动命令（2026-12-22）

本文是可直接复制执行的验收命令。当前故障 RTX 3090 节点不要执行启动命令；
迁移到新 GPU 后按 Gate A → Gate B → Gate C → Gate D 顺序执行。任何一步失败都
停在当前步骤，不要跳过门禁继续加载模型。

完整故障证据见 [GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md](GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)。

## 0. 公共变量

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent

export ROOT="$PWD"
export PY=/root/autodl-tmp/local-llama/venv/bin/python
export AGENT_URL=http://127.0.0.1:8090
export PUBLIC_API_URL=http://127.0.0.1:8091
export LLAMA_URL=http://127.0.0.1:8080
export LLAMA_BIN=/root/for_SICCAS/local-llama/src/build/bin/llama-server
export LLAMA_MODEL=/root/autodl-tmp/local-llama/models/Qwen3-14B-Q4_K_M.gguf
export LLAMA_LOG="$ROOT/data/logs/llama-server.log"
export LLAMA_PID_FILE="$ROOT/data/runtime/llama-server.pid"
```

确认关键路径存在：

```bash
ls -lh "$LLAMA_BIN" "$LLAMA_MODEL"
test -f "$ROOT/data/runtime/security.env" && echo "security.env exists"
```

## 1. 验收前清理旧进程

### 1.1 停止 Agent dual、Worker、MCP、OCR、Plottracer、隧道

```bash
./scripts/local_stack.sh stop
```

`local_stack.sh stop` 不会停止单独启动的 `llama-server`。

### 1.2 停止旧 llama-server

只在 PID 文件存在、进程存活，且 `/proc/<pid>/cmdline` 确实是对应的
`llama-server` 时发送 `SIGTERM`：

```bash
if [ -f "$LLAMA_PID_FILE" ]; then
  pid="$(tr -d '[:space:]' < "$LLAMA_PID_FILE")"
  if [ -n "$pid" ] && [ -r "/proc/$pid/cmdline" ] \
    && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'llama-server.*Qwen3-14B-Q4_K_M'; then
    kill -TERM "$pid"
    for i in $(seq 1 150); do
      state="$(ps -o stat= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
      case "$state" in
        ""|Z*) echo "llama-server stopped ($pid)"; break ;;
      esac
      sleep 0.2
    done
  fi
fi
```

### 1.3 确认 GPU 和端口已清空

```bash
nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.free,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
ss -ltnp 2>/dev/null | grep -E ':(8080|8090|8091|810[3-9])\b' || true
```

通过条件：`nvidia-smi --query-compute-apps` 无任何输出；8080、8090、8091、
8103～8109 都未监听。此时才进入 Gate A。

## 2. Gate A：空卡显存完整性

### 2.1 单进程 16 GiB、三轮回环

```bash
"$PY" scripts/check_gpu_full_vram.py \
  --total-gib 16 \
  --chunk-mib 256 \
  --rounds 3 \
  --device cuda:0 \
  --json
```

通过条件：退出码 `0`，输出 `"ok": true`、`"status": "passed"`、
`"allocated_gib": 16.0`、`"completed_rounds": 3`。

退出码含义：

```text
0  passed：全部块和轮次通过
1  failed：写入后回读不一致，节点不可用于推理
2  error/allocation_failed：环境、CUDA 初始化或显存分配失败，不是完整性通过
```

### 2.2 256 MiB、两种字节模式、连续 5 次

```bash
for i in $(seq 1 5); do
  echo "=== empty GPU 256 MiB probe $i/5 ==="
  "$PY" scripts/check_gpu_memory_integrity.py --json || exit 1
done
```

通过条件：5 次全部 `"ok": true`、`"status": "passed"`，退出码 0。

**Gate A 任意一次失败：停止测试，申请更换 GPU 节点。不要继续启动
`llama-server` 或 Agent。**

## 3. Gate B：启动并验证 llama-server

### 3.1 启动 llama-server

确认 8080 未监听后启动：

```bash
mkdir -p "$ROOT/data/logs" "$ROOT/data/runtime"

nohup "$LLAMA_BIN" \
  -m "$LLAMA_MODEL" \
  --host 127.0.0.1 \
  --port 8080 \
  -c 8192 \
  -b 1024 \
  -ub 512 \
  -ngl 99 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --parallel 1 \
  --temp 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  >"$LLAMA_LOG" 2>&1 </dev/null &

echo $! > "$LLAMA_PID_FILE"
echo "llama-server pid=$(cat "$LLAMA_PID_FILE")"
```

### 3.2 等待模型就绪

```bash
ready=0
for i in $(seq 1 180); do
  if curl -fsS "$LLAMA_URL/health" >/dev/null 2>&1; then
    echo "llama-server ready after ${i}s"
    ready=1
    break
  fi
  sleep 1
done

if [ "$ready" -ne 1 ]; then
  echo "llama-server did not become ready" >&2
  tail -n 120 "$LLAMA_LOG" >&2
  exit 1
fi

curl -fsS "$LLAMA_URL/health"
curl -fsS "$LLAMA_URL/v1/models" | "$PY" -m json.tool
```

通过条件：`/health` 返回 `{"status":"ok"}`，`/v1/models` 正常返回，日志包含
`model loaded` 和 `listening on http://127.0.0.1:8080`。

### 3.3 检查文本模型显存占用

```bash
nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.free,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
ps -o pid,ppid,stat,etime,cmd -p "$(cat "$LLAMA_PID_FILE")"
```

正常参考：`llama-server` 约占用 `9.3 GiB`，模型加载完成后 GPU 空闲等待请求。

### 3.4 文本模型加载后再次做 5 次显存回环

```bash
for i in $(seq 1 5); do
  echo "=== llama-server loaded probe $i/5 ==="
  "$PY" scripts/check_gpu_memory_integrity.py --json || exit 1
done
```

**Gate B 失败时先停止 llama-server：**

```bash
pid="$(cat "$LLAMA_PID_FILE")"
test -r "/proc/$pid/cmdline" && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'llama-server.*Qwen3-14B-Q4_K_M' \
  && kill -TERM "$pid"
```

然后更换 GPU 节点；不要在已失败的 GPU 上继续启动 Agent。

## 4. Gate C：启动并验证 Agent dual

### 4.1 启动 dual 模式

`dual` 模式提供两个入口：

```text
127.0.0.1:8090  本机免 API Key，用于本机验收和 Studio 本机访问
127.0.0.1:8091  强制 API Key，用于公网隧道或反向代理
```

执行：

```bash
./scripts/local_stack.sh start dual
./scripts/local_stack.sh status
```

通过条件：`deployment-mode dual`；`agent-api`、`agent-api-public`、4 个 Worker、
7 个 MCP、OCR、Plottracer 全部 running；`agent-readiness ready`；
`public-api-readiness ready`。

### 4.2 协议级检查 7 个 MCP

```bash
CHECK_OUTPUT="$(./scripts/local_stack.sh check-http)"
printf '%s\n' "$CHECK_OUTPUT"

printf '%s\n' "$CHECK_OUTPUT" | "$PY" -c '
import json, sys
rows = [json.loads(line) for line in sys.stdin if line.strip()]
print("mcp_count=", len(rows), "all_ok=", all(row.get("ok") is True for row in rows))
assert len(rows) == 7
assert all(row.get("ok") is True for row in rows)
assert all(len(row.get("tools", [])) > 0 for row in rows)
'
```

### 4.3 检查 readiness、MCP registry 和工具数

```bash
curl -fsS "$AGENT_URL/ready" | "$PY" -m json.tool
curl -fsS "$PUBLIC_API_URL/ready" | "$PY" -m json.tool

curl -fsS \
  -H 'X-User-Id: gpu-acceptance' \
  "$AGENT_URL/v1/mcp/registry" \
  | "$PY" -c '
import json, sys
payload = json.load(sys.stdin)
servers = payload.get("servers", [])
tools = sum(len(server.get("tools", [])) for server in servers)
print("servers=", len(servers), "tools=", tools)
assert len(servers) == 7
assert tools == 41
'
```

通过条件：`/ready` 的 `ready` 和 `checks.mcp_servers` 为 true；registry 为
`7 servers / 41 tools`。

### 4.4 完整 Agent GPU 服务加载后再次做 5 次显存回环

```bash
nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.free,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader

for i in $(seq 1 5); do
  echo "=== full Agent stack probe $i/5 ==="
  "$PY" scripts/check_gpu_memory_integrity.py --json || exit 1
done
```

**Gate C 失败：停止 Agent 和 llama-server，不再做 VLM 验收，迁移节点。**

## 5. Gate D：完整 Qwen-VL 加载与推理验收

本章固定使用 `model=qwen3-vl-4b`，因为该模型要与 `llama-server`、文献 MCP 和
MatCurvs MCP 共用 24 GB GPU。`qwen2.5-vl-7b` 的峰值显存需求更高，不作为同卡
共享场景的基线门禁；如需验收它，应单独停止其他 GPU 模型、确认足够空闲显存后再测，
不能把“显存不足”误判成硬件损坏。

### 5.1 上传一张真实测试图

通过正式上传入口把图片放入当前验收用户目录：

```bash
UPLOAD_JSON="$(
  curl -fsS -X POST "$AGENT_URL/v1/uploads" \
    -H 'X-User-Id: gpu-acceptance' \
    -F 'file=@data/demo_samples/02_xrd_pattern.png'
)"
printf '%s\n' "$UPLOAD_JSON" | "$PY" -m json.tool

VLM_IMAGE="$(
  printf '%s\n' "$UPLOAD_JSON" \
    | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["path"])'
)"
echo "VLM_IMAGE=$VLM_IMAGE"
```

### 5.2 调用 Qwen3-VL 分类和曲线计数，并等待任务完成

下面脚本依次调用：

1. `classify_chart_panel`：首次调用负责真正加载 Qwen3-VL；
2. `count_chart_curves`：复用已加载模型并检查计数解析。

```bash
VLM_IMAGE="$VLM_IMAGE" "$PY" - <<'PY'
import json
import os
import time
import urllib.request

BASE = "http://127.0.0.1:8090"
USER = "gpu-acceptance"
IMAGE = os.environ["VLM_IMAGE"]


def request_json(method: str, path: str, body=None, timeout: float = 30.0):
    data = None
    headers = {"X-User-Id": USER}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        BASE + path,
        data=data,
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def run_tool(tool_name: str, arguments: dict, timeout: float = 300.0) -> dict:
    submitted = request_json(
        "POST",
        "/v1/tools/run",
        {"tool_name": tool_name, "arguments": arguments, "session_id": "gpu-acceptance"},
    )
    job_id = submitted["job"]["job_id"]
    deadline = time.monotonic() + timeout
    while True:
        document = request_json("GET", f"/v1/jobs/{job_id}")
        job = document["job"]
        status = job["status"]
        if status in {"succeeded", "failed", "cancelled"}:
            if status != "succeeded":
                raise RuntimeError(f"{tool_name} job {job_id} {status}: {job.get('error_detail')}")
            envelope = job["result_json"]
            if isinstance(envelope, str):
                envelope = json.loads(envelope)
            return {"job_id": job_id, "envelope": envelope}
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{tool_name} job {job_id} did not finish")
        time.sleep(0.5)


def require_vlm_ok(tool_name: str, arguments: dict) -> dict:
    result = run_tool(tool_name, arguments)
    envelope = result["envelope"]
    data = envelope.get("result") or {}
    source = str(envelope.get("source") or "")
    reasons = data.get("degradation_reasons") or []
    vision_error = data.get("vision_error")

    if envelope.get("status") != "ok":
        raise AssertionError(f"{tool_name}: expected ok, got {envelope.get('status')}")
    if not source.startswith("local_engine:"):
        raise AssertionError(f"{tool_name}: not served by local VLM: {source}")
    if reasons:
        raise AssertionError(f"{tool_name}: degraded reasons: {reasons}")
    if vision_error:
        raise AssertionError(f"{tool_name}: vision_error={vision_error}")
    if "gpu_memory_integrity_failed" in json.dumps(result, ensure_ascii=False):
        raise AssertionError(f"{tool_name}: GPU integrity guard triggered")

    print(json.dumps({
        "tool": tool_name,
        "job_id": result["job_id"],
        "status": envelope.get("status"),
        "source": source,
        "result": data,
    }, ensure_ascii=False, indent=2))
    return data


classification = require_vlm_ok(
    "classify_chart_panel",
    {"image_path": IMAGE, "model": "qwen3-vl-4b"},
)
count = require_vlm_ok(
    "count_chart_curves",
    {"image_path": IMAGE, "model": "qwen3-vl-4b"},
)

if not isinstance(classification.get("chart_type"), str):
    raise AssertionError("classify_chart_panel did not return chart_type")
if not isinstance(count.get("curve_count"), int):
    raise AssertionError("count_chart_curves did not return integer curve_count")

print("VLM_ACCEPTANCE_OK")
PY
```

通过条件：

- 两个工具 job 都是 `succeeded`；
- 工具信封 `status=ok`；
- `source` 为 `local_engine:qwen3-vl-4b`；
- 没有 `gpu_memory_integrity_failed`、`vision_error` 或 `degradation_reasons`；
- 分类结果包含 `chart_type`，计数结果为整数 `curve_count`；
- 最终输出 `VLM_ACCEPTANCE_OK`。

### 5.3 Qwen-VL 加载后再次做 5 次显存回环

```bash
nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.free,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader

for i in $(seq 1 5); do
  echo "=== post-VLM probe $i/5 ==="
  "$PY" scripts/check_gpu_memory_integrity.py --json || exit 1
done
```

**Gate D 失败：立即停止 Agent 和 `llama-server`，不要宣称 VLM 路径验收通过，
也不要在同一节点重试加载第二个视觉模型。**

## 6. 验收通过后生成公网入口（可选）

只有 Gate A～D 全部通过才执行：

```bash
./scripts/share_studio.sh share
./scripts/share_studio.sh status
```

终端输出的当前 `one_click_studio_url` 才是有效地址。免费 Tunnelmole 地址可能因
重启、满 12 小时或重连变化；不要把历史链接当固定地址，也不要把带
`access_token` 的链接转发到公开群组。

## 7. 验收结束或失败后的停止命令

停止 Agent、Worker、MCP、OCR、Plottracer 和隧道：

```bash
./scripts/local_stack.sh stop
```

`local_stack.sh stop` 不包含 `llama-server`，需要再执行：

```bash
if [ -f "$LLAMA_PID_FILE" ]; then
  pid="$(tr -d '[:space:]' < "$LLAMA_PID_FILE")"
  if [ -n "$pid" ] && [ -r "/proc/$pid/cmdline" ] \
    && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'llama-server.*Qwen3-14B-Q4_K_M'; then
    kill -TERM "$pid"
    for i in $(seq 1 150); do
      state="$(ps -o stat= -p "$pid" 2>/dev/null | tr -d '[:space:]')"
      case "$state" in
        ""|Z*) echo "llama-server stopped ($pid)"; break ;;
      esac
      sleep 0.2
    done
  fi
fi
```

最后确认 GPU 已释放：

```bash
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
```

## 8. 日志定位

```bash
tail -n 120 data/logs/llama-server.log
tail -n 120 data/logs/agent-api.log
tail -n 120 data/logs/agent-worker-vision.log
tail -n 120 data/logs/mcp-matcurvs.log
tail -n 120 data/logs/mcp-literature.log
```

常用诊断字段：

```text
gpu_memory_integrity_failed  显存回环门禁失败
mismatch_count               坏字节数
first_offset                 当前测试缓冲内的首个坏字节偏移
global_offset                16 GiB 大块测试中的全局偏移
degradation_reasons          工具降级原因
vision_error                 视觉模型加载或推理错误
```

