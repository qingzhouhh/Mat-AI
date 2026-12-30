#!/usr/bin/env bash
set -euo pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${MATERIAL_AGENT_STACK_ROOT:-$SCRIPT_ROOT}"
# 让 config.json 中的相对路径和 Worker/MCP 子进程始终以项目根目录为工作目录，
# 这样从任意目录调用脚本或把仓库克隆到其他路径都能得到一致结果。
cd "$ROOT"
ACTION="${1:-start}"
REQUESTED_MODE="${2:-local}"
# A checkout does not contain .venv.  Resolve an explicit interpreter first,
# then a local .venv, a previously recorded runtime, or the interpreter used by
# an already-running project service.  Runtime dependencies are verified
# before starting the stack so a bare system Python fails with a clear message.
# shellcheck source=scripts/lib_runtime_python.sh
source "$ROOT/scripts/lib_runtime_python.sh"
require_runtime_deps=1
case "$ACTION" in
  status|stop) require_runtime_deps=0 ;;
esac
PYTHON="$(mat_ai_resolve_python "$ROOT" "$require_runtime_deps")"
RUNTIME_DIR="${MATERIAL_AGENT_RUNTIME_DIR:-$ROOT/data/runtime}"
PID_DIR="${MATERIAL_AGENT_PID_DIR:-$RUNTIME_DIR/pids}"
LOG_DIR="${MATERIAL_AGENT_LOG_DIR:-$ROOT/data/logs}"
SOCKET_DIR="${MATERIAL_AGENT_SOCKET_DIR:-$RUNTIME_DIR}"
if [[ "$require_runtime_deps" == "1" ]]; then
  mkdir -p "$RUNTIME_DIR" "$PID_DIR" "$LOG_DIR" "$SOCKET_DIR"
  printf '%s\n' "$PYTHON" >"$RUNTIME_DIR/python.path"
fi

configured_matcurvs_python() {
  local key="$1"
  [[ -f "$ROOT/config.json" ]] || return 0
  "$PYTHON" - "$ROOT" "$key" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
key = sys.argv[2]
try:
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
except (OSError, ValueError):
    raise SystemExit(0)
value = str((config.get("matcurvs") or {}).get(key) or "").strip()
if not value:
    raise SystemExit(0)
path = Path(value).expanduser()
print(path if path.is_absolute() else (root / path))
PY
}

configured_paddle_python="$(configured_matcurvs_python paddle_ocr_python 2>/dev/null || true)"
configured_plottracer_python="$(configured_matcurvs_python plottracer_python 2>/dev/null || true)"
if [[ -z "$configured_plottracer_python" ]]; then
  configured_plottracer_python="$(configured_matcurvs_python rapid_ocr_python 2>/dev/null || true)"
fi
PADDLE_PYTHON="$(mat_ai_resolve_paddle_python \
  "$ROOT" "${MATERIAL_AGENT_PADDLE_PYTHON:-$configured_paddle_python}")"
PLOTTRACER_PYTHON="$(mat_ai_resolve_plottracer_python \
  "$ROOT" "${MATERIAL_AGENT_PLOTTRACER_PYTHON:-$configured_plottracer_python}")"
PLOTTRACER_CPUS="${MATERIAL_AGENT_PLOTTRACER_CPUS:-0-3}"
PLOTTRACER_THREADS="${MATERIAL_AGENT_PLOTTRACER_THREADS:-4}"
CPU_THREADS="${MATERIAL_AGENT_CPU_THREADS:-8}"
WORKER_POLL_SECONDS="${MATERIAL_AGENT_WORKER_POLL_SECONDS:-0.1}"
MODE_FILE="$RUNTIME_DIR/stack.mode"
ENV_FILE="${MATERIAL_AGENT_ENV_FILE:-$ROOT/data/runtime/security.env}"
AGENT_PORT="${MATERIAL_AGENT_AGENT_PORT:-8090}"
PUBLIC_API_PORT="${MATERIAL_AGENT_PUBLIC_API_PORT:-8091}"
ALLOW_DEGRADED_START="${MATERIAL_AGENT_ALLOW_DEGRADED:-0}"
DISABLE_TUNNEL="${MATERIAL_AGENT_DISABLE_TUNNEL:-0}"
SKIP_CHAT_MODEL="${MATERIAL_AGENT_SKIP_CHAT_MODEL:-0}"
SKIP_AUX_SERVICES="${MATERIAL_AGENT_SKIP_AUX_SERVICES:-0}"
export MATERIAL_AGENT_TOOL_TRANSPORT="${MATERIAL_AGENT_TOOL_TRANSPORT:-auto}"

mkdir -p "$RUNTIME_DIR" "$PID_DIR" "$LOG_DIR" "$SOCKET_DIR"

mcp_port() {
  local name="$1"
  local default_port="$2"
  local key="MATERIAL_AGENT_MCP_${name^^}_PORT"
  key="${key//-/_}"
  local configured="${!key:-}"
  printf '%s\n' "${configured:-$default_port}"
}

runtime_mcp_ports_json() {
  "$PYTHON" - "$(mcp_port literature 8106)" \
    "$(mcp_port property 8107)" "$(mcp_port structure 8108)" \
    "$(mcp_port materials-calc 8103)" "$(mcp_port matcurvs 8105)" \
    "$(mcp_port document 8104)" "$(mcp_port eln 8109)" <<'PY'
import json
import sys

names = (
    "materials-literature",
    "materials-property",
    "materials-structure",
    "materials-calc",
    "matcurvs",
    "materials-document",
    "materials-eln",
)
print(json.dumps({name: int(port) for name, port in zip(names, sys.argv[1:])}))
PY
}

MCP_PORTS_JSON="${MATERIAL_AGENT_MCP_PORTS_JSON:-$(runtime_mcp_ports_json)}"
export MATERIAL_AGENT_MCP_PORTS_JSON="$MCP_PORTS_JSON"
export MATERIAL_AGENT_RUNTIME_DIR="$RUNTIME_DIR"
export MATERIAL_AGENT_PID_DIR="$PID_DIR"
export MATERIAL_AGENT_LOG_DIR="$LOG_DIR"
export MATERIAL_AGENT_SOCKET_DIR="$SOCKET_DIR"
export MATERIAL_AGENT_AGENT_PORT="$AGENT_PORT"
export MATERIAL_AGENT_PUBLIC_API_PORT="$PUBLIC_API_PORT"
export MATERIAL_AGENT_OCR_SOCKET="${MATERIAL_AGENT_OCR_SOCKET:-$SOCKET_DIR/ocr-paddle.sock}"
export MATERIAL_AGENT_PLOTTRACER_SOCKET="${MATERIAL_AGENT_PLOTTRACER_SOCKET:-$SOCKET_DIR/plottracer.sock}"
export MATERIAL_AGENT_PADDLE_CACHE_HOME="${MATERIAL_AGENT_PADDLE_CACHE_HOME:-$ROOT/data/cache/paddlex}"

normalize_mode() {
  local requested="${1:-local}"
  case "$requested" in
    local|api|dual) printf '%s\n' "$requested" ;;
    *)
      printf 'unsupported deployment mode: %s (expected local, api or dual)\n' \
        "$requested" >&2
      return 2
      ;;
  esac
}

load_api_environment() {
  if [[ -f "$ENV_FILE" ]]; then
    # shellcheck disable=SC1090
    set -a
    source "$ENV_FILE"
    set +a
  fi
  if [[ -z "${MATERIAL_AGENT_API_KEYS_JSON:-}" \
    && -z "${MATERIAL_AGENT_API_KEY:-}" ]]; then
    printf '%s\n' \
      "api mode requires MATERIAL_AGENT_API_KEY or MATERIAL_AGENT_API_KEYS_JSON." \
      "Set them in the shell or in $ENV_FILE (see deploy/security.env.example)." \
      "Nothing was restarted." >&2
    return 1
  fi
  export MATERIAL_AGENT_REQUIRE_AUTH=true
  export MATERIAL_AGENT_DEPLOYMENT_MODE=api
  export MATERIAL_AGENT_RUNTIME_PROFILE=public
}

load_runtime_secrets() {
  if [[ -f "$ENV_FILE" ]]; then
    # shellcheck disable=SC1090
    set -a
    source "$ENV_FILE"
    set +a
  fi
}

validate_dual_environment() {
  # dual 模式的 8090 必须保持无认证，因此不能把 Agent 凭据留在父进程环境里。
  # 由独立 8091 启动器直接读取 runtime env，避免凭据出现在命令行参数中。
  if ! "$PYTHON" "$ROOT/scripts/run_public_api.py" \
    --check --env-file "$ENV_FILE" >/dev/null; then
    printf '%s\n' \
      "dual mode requires an authenticated runtime env file at $ENV_FILE." \
      "Create one with: $PYTHON scripts/init_api_key.py" \
      "Nothing was restarted." >&2
    return 1
  fi
}

configure_mode() {
  local mode="$1"
  case "$mode" in
    api)
      load_api_environment
      return
      ;;
    dual)
      validate_dual_environment || return 1
      load_runtime_secrets
      unset MATERIAL_AGENT_REQUIRE_AUTH \
        MATERIAL_AGENT_API_KEY \
        MATERIAL_AGENT_API_KEYS_JSON \
        MATERIAL_AGENT_API_KEY_USER \
        MATERIAL_AGENT_API_KEY_ROLE
      export MATERIAL_AGENT_DEPLOYMENT_MODE=local
      export MATERIAL_AGENT_RUNTIME_PROFILE=local
      return
      ;;
  esac
  # local 模式显式清掉可能从父 shell 继承的认证变量，避免本地体验被意外锁住。
  # 外部只读数据源的 API key（如 Materials Project）仍需加载，但不影响本地认证。
  load_runtime_secrets
  unset MATERIAL_AGENT_REQUIRE_AUTH \
    MATERIAL_AGENT_API_KEY \
    MATERIAL_AGENT_API_KEYS_JSON \
    MATERIAL_AGENT_API_KEY_USER \
    MATERIAL_AGENT_API_KEY_ROLE
  export MATERIAL_AGENT_DEPLOYMENT_MODE=local
  export MATERIAL_AGENT_RUNTIME_PROFILE=local
}

start_ocr_service() {
  local name="ocr-paddle"
  local pid_file="$PID_DIR/$name.pid"
  local socket_path="$SOCKET_DIR/ocr-paddle.sock"
  local pid=""
  if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null && [[ -S "$socket_path" ]]; then
      printf '%-20s already running (%s)\n' "$name" "$pid"
      return
    fi
  fi
  if [[ ! -x "$PADDLE_PYTHON" ]]; then
    printf '%-20s unavailable (%s)\n' "$name" "$PADDLE_PYTHON" >&2
    return 1
  fi
  socket_path="$(dirname "$socket_path")/ocr-paddle.sock"
  mkdir -p "$(dirname "$socket_path")"
  setsid "$PADDLE_PYTHON" "$ROOT/scripts/ocr_calibration_service.py" \
    --socket "$socket_path" \
    --det-model "${MATERIAL_AGENT_PADDLE_DET_MODEL:-PP-OCRv5_server_det}" \
    --rec-model "${MATERIAL_AGENT_PADDLE_REC_MODEL:-PP-OCRv5_server_rec}" \
    --device "${MATERIAL_AGENT_PADDLE_DEVICE:-cpu}" \
    --cache-home "${MATERIAL_AGENT_PADDLE_CACHE_HOME:-$ROOT/data/cache/paddlex}" \
    >"$LOG_DIR/$name.log" 2>&1 &
  pid="$!"
  printf '%s\n' "$pid" >"$pid_file"
  for _ in {1..120}; do
    if [[ -S "$socket_path" ]]; then
      printf '%-20s listening on %s\n' "$name" "$socket_path"
      return
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      printf '%-20s failed; inspect %s\n' "$name" "$LOG_DIR/$name.log" >&2
      return 1
    fi
    sleep 0.5
  done
  printf '%-20s socket timeout: %s\n' "$name" "$socket_path" >&2
  return 1
}

start_plottracer_service() {
  local name="plottracer"
  local pid_file="$PID_DIR/$name.pid"
  local socket_path="$SOCKET_DIR/plottracer.sock"
  local pid=""
  if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null && [[ -S "$socket_path" ]]; then
      printf '%-20s already running (%s)\n' "$name" "$pid"
      return
    fi
  fi
  if [[ ! -x "$PLOTTRACER_PYTHON" ]]; then
    printf '%-20s unavailable (%s)\n' "$name" "$PLOTTRACER_PYTHON" >&2
    return 1
  fi
  mkdir -p "$(dirname "$socket_path")"
  if command -v taskset >/dev/null 2>&1; then
    setsid env \
      OMP_NUM_THREADS="$PLOTTRACER_THREADS" \
      MKL_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 \
      taskset -c "$PLOTTRACER_CPUS" \
      "$PLOTTRACER_PYTHON" "$ROOT/scripts/plottracer_service.py" \
      --socket "$socket_path" \
      >"$LOG_DIR/$name.log" 2>&1 &
  else
    setsid env \
      OMP_NUM_THREADS="$PLOTTRACER_THREADS" \
      MKL_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 \
      "$PLOTTRACER_PYTHON" "$ROOT/scripts/plottracer_service.py" \
      --socket "$socket_path" \
      >"$LOG_DIR/$name.log" 2>&1 &
  fi
  pid="$!"
  printf '%s\n' "$pid" >"$pid_file"
  for _ in {1..60}; do
    if [[ -S "$socket_path" ]]; then
      printf '%-20s listening on %s\n' "$name" "$socket_path"
      return
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      printf '%-20s failed; inspect %s\n' "$name" "$LOG_DIR/$name.log" >&2
      return 1
    fi
    sleep 0.2
  done
  printf '%-20s socket timeout: %s\n' "$name" "$socket_path" >&2
  return 1
}

discover_pid() {
  local name="$1"
  local pattern=""
  case "$name" in
    agent-api)
      pattern="^${PYTHON} -m uvicorn agent\\.api:app .*--port ${AGENT_PORT}$"
      ;;
    agent-api-public)
      pattern="^${PYTHON} -m uvicorn agent\\.api:app .*--port ${PUBLIC_API_PORT}$"
      ;;
    agent-worker-cpu)
      pattern="^${PYTHON} -m agent\\.worker .*--resource-class cpu$"
      ;;
    agent-worker-model)
      pattern="^${PYTHON} -m agent\\.worker .*--resource-class model$"
      ;;
    agent-worker-vision)
      pattern="^${PYTHON} -m agent\\.worker .*--resource-class vision$"
      ;;
    agent-worker-gpu)
      pattern="^${PYTHON} -m agent\\.worker .*--resource-class gpu$"
      ;;
    mcp-*)
      pattern="^${PYTHON} scripts/run_mcp_http\\.py --server ${name#mcp-} "
      ;;
    llama-server)
      pattern="^${PYTHON} ${ROOT}/scripts/llama_server_manager\\.py run "
      ;;
  esac
  [[ -n "$pattern" ]] || return 0
  local pid resolved_cwd
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    resolved_cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
    if [[ "$resolved_cwd" == "$ROOT" || "$resolved_cwd" == "$ROOT/"* ]]; then
      printf '%s\n' "$pid"
      return 0
    fi
  done < <(pgrep -f "$pattern" 2>/dev/null || true)
}

resolve_pid() {
  local name="$1"
  local pid_file="$PID_DIR/$name.pid"
  local pid=""
  if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null; then
      printf '%s\n' "$pid"
      return 0
    fi
  fi
  pid="$(discover_pid "$name")"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    printf '%s\n' "$pid" >"$pid_file"
    printf '%s\n' "$pid"
  fi
}

start_process() {
  local name="$1"
  shift
  local pid_file="$PID_DIR/$name.pid"
  local existing
  existing="$(resolve_pid "$name")"
  if [[ -n "$existing" ]]; then
    printf '%-20s already running (%s)\n' "$name" "$existing"
    return
  fi
  # NumPy/OpenCV/OpenBLAS can spawn one thread per host CPU. On 128-core hosts
  # that exceeds some prebuilt OpenBLAS limits and can abort a worker with
  # SIGSEGV, while also causing heavy contention between concurrent panels.
  # Keep a bounded default and allow explicit override for dedicated hosts.
  setsid env \
    OMP_NUM_THREADS="$CPU_THREADS" \
    OPENBLAS_NUM_THREADS="$CPU_THREADS" \
    MKL_NUM_THREADS="$CPU_THREADS" \
    NUMEXPR_NUM_THREADS="$CPU_THREADS" \
    "$PYTHON" "$@" >"$LOG_DIR/$name.log" 2>&1 &
  local pid
  pid="$!"
  sleep 0.4
  if ! kill -0 "$pid" 2>/dev/null; then
    printf '%-20s failed; inspect %s\n' "$name" "$LOG_DIR/$name.log" >&2
    return 1
  fi
  printf '%s\n' "$pid" >"$pid_file"
  printf '%-20s started (%s)\n' "$name" "$pid"
}

start_mcp() {
  local name="$1"
  local port="$2"
  start_process "mcp-$name" \
    scripts/run_mcp_http.py \
    --server "$name" \
    --host 127.0.0.1 \
    --port "$port" \
    --path /mcp
  for _ in {1..60}; do
    code="$(curl -sS -o /dev/null -w '%{http_code}' \
      "http://127.0.0.1:$port/mcp" 2>/dev/null || true)"
    if [[ "$code" != "000" ]]; then
      printf '%-20s listening on %s\n' "mcp-$name" "$port"
      return
    fi
    sleep 0.5
  done
  printf '%-20s did not open port %s\n' "mcp-$name" "$port" >&2
  return 1
}

llama_server_setting() {
  local key="$1"
  local payload=""
  payload="$("$PYTHON" "$ROOT/scripts/llama_server_manager.py" inspect --json 2>/dev/null || true)"
  [[ -n "$payload" ]] || return 0
  printf '%s' "$payload" | "$PYTHON" -c '
import json, sys
key = sys.argv[1]
try:
    value = json.load(sys.stdin).get(key)
except Exception:
    value = None
if value is not None:
    print(value)
' "$key"
}

llama_health_url() {
  local base_url
  base_url="$(llama_server_setting base_url)"
  printf '%s/health\n' "${base_url%/}"
}

llama_server_healthy() {
  local health_url
  health_url="$(llama_health_url)"
  [[ -n "$health_url" ]] || return 1
  curl -fsS --max-time 3 "$health_url" >/dev/null 2>&1
}

start_llama_server() {
  local name="llama-server"
  local pid_file="$PID_DIR/$name.pid"
  local backend
  backend="$(llama_server_setting backend)"
  if [[ -z "$backend" ]]; then
    printf '%-20s unavailable (configuration unavailable)\n' "$name" >&2
    return 1
  fi
  if [[ "$backend" != "llama-server" ]]; then
    printf '%-20s skipped (backend=%s)\n' "$name" "$backend"
    return 0
  fi
  if [[ "$SKIP_CHAT_MODEL" == "1" ]]; then
    printf '%-20s skipped (isolated deterministic profile)\n' "$name"
    return 0
  fi
  if llama_server_healthy; then
    local existing
    existing="$(resolve_pid "$name")"
    if [[ -n "$existing" ]]; then
      printf '%-20s already running (%s)\n' "$name" "$existing"
    else
      printf '%-20s already healthy (external process)\n' "$name"
    fi
    return 0
  fi
  local existing
  existing="$(resolve_pid "$name")"
  if [[ -n "$existing" ]]; then
    printf '%-20s supervisor already running (%s), waiting for health\n' "$name" "$existing"
  else
    setsid "$PYTHON" "$ROOT/scripts/llama_server_manager.py" run \
      --pid-file "$pid_file" \
      --child-log "$LOG_DIR/$name.log" \
      --supervisor-log "$LOG_DIR/$name-supervisor.log" \
      >"$LOG_DIR/$name-supervisor.console.log" 2>&1 </dev/null &
    local pid="$!"
    printf '%s\n' "$pid" >"$pid_file"
    printf '%-20s started (%s)\n' "$name" "$pid"
  fi
  for _ in {1..240}; do
    if llama_server_healthy; then
      printf '%-20s healthy\n' "$name"
      return 0
    fi
    local current
    current="$(resolve_pid "$name")"
    if [[ -z "$current" ]]; then
      printf '%-20s failed; inspect %s/%s-supervisor.log\n' \
        "$name" "$LOG_DIR" "$name" >&2
      return 1
    fi
    sleep 0.5
  done
  printf '%-20s health timeout; inspect %s/%s.log\n' \
    "$name" "$LOG_DIR" "$name" >&2
  return 1
}

readiness_summary() {
  local payload="$1"
  printf '%s' "$payload" | "$PYTHON" -c '
import json, sys
data = json.load(sys.stdin)
ready = bool(data.get("ready"))
core = bool(data.get("core_ready", ready))
caps = data.get("capabilities") or {}
bad = [
    f"{key}={caps[key]}"
    for key in ("chat", "ocr", "plottracer", "vision", "mcp")
    if caps.get(key) not in {"ok", "passed"}
]
if ready:
    print("ready")
elif core:
    print("partial" + (" (" + ", ".join(bad) + ")" if bad else ""))
else:
    print("not ready" + (" (" + ", ".join(bad) + ")" if bad else ""))
'
}

readiness_gpu_summary() {
  local payload="$1"
  printf '%s' "$payload" | "$PYTHON" -c '
import json, sys
data = json.load(sys.stdin)
print(str(data.get("gpu_integrity") or "not_checked"))
'
}

wait_for_core_readiness() {
  local payload=""
  for _ in {1..60}; do
    payload="$(curl -fsS --max-time 20 "http://127.0.0.1:${AGENT_PORT}/ready" 2>/dev/null || true)"
    [[ -n "$payload" ]] || {
      sleep 0.5
      continue
    }
    if printf '%s' "$payload" | "$PYTHON" -c '
import json, sys
data = json.load(sys.stdin)
raise SystemExit(0 if data.get("core_ready") or data.get("ready") else 1)
'; then
      printf '%-20s %s\n' "agent-readiness" "$(readiness_summary "$payload")"
      return 0
    fi
    if [[ "$ALLOW_DEGRADED_START" == "1" ]]; then
      printf '%-20s %s\n' "agent-readiness" "$(readiness_summary "$payload")"
      return 0
    fi
    sleep 0.5
  done
  printf '%-20s not ready after 30s\n' "agent-readiness" >&2
  return 1
}

check_api_consistency() {
  local summary=""
  if summary="$("$PYTHON" "$ROOT/scripts/check_api_consistency.py" \
    --local-url "http://127.0.0.1:${AGENT_PORT}" \
    --public-url "http://127.0.0.1:${PUBLIC_API_PORT}" \
    --env-file "$ENV_FILE" \
    --summary 2>/dev/null)"; then
    printf '%-20s %s\n' "api-consistency" "$summary"
    return 0
  fi
  printf '%-20s mismatch\n' "api-consistency" >&2
  "$PYTHON" "$ROOT/scripts/check_api_consistency.py" \
    --local-url "http://127.0.0.1:${AGENT_PORT}" \
    --public-url "http://127.0.0.1:${PUBLIC_API_PORT}" \
    --env-file "$ENV_FILE" >&2 || true
  return 1
}

start_stack() {
  local mode="$1"
  local require_chat_model="${MATERIAL_AGENT_REQUIRE_CHAT_MODEL:-auto}"
  local chat_model_required=0
  if [[ "$require_chat_model" == "1" \
    || "$require_chat_model" == "true" \
    || "$require_chat_model" == "yes" ]]; then
    chat_model_required=1
  elif [[ "$require_chat_model" == "auto" && "$mode" != "local" ]]; then
    chat_model_required=1
  fi
  printf '%s\n' "$mode" >"$MODE_FILE"
  if [[ "$SKIP_CHAT_MODEL" == "1" ]]; then
    printf '%-20s skipped (isolated deterministic profile)\n' "llama-server"
  elif ! start_llama_server; then
      if [[ "$chat_model_required" == "1" ]]; then
        return 1
      fi
      printf '%-20s unavailable (deterministic mode continues)\n' "llama-server"
  fi
  case "$mode" in
    dual)
      start_process agent-api \
        "$ROOT/scripts/run_api.py" \
        --profile local \
        --host 127.0.0.1 \
        --port "$AGENT_PORT"
      start_process agent-api-public \
        "$ROOT/scripts/run_api.py" \
        --profile public \
        --require-env-file \
        --env-file "$ENV_FILE" \
        --host 127.0.0.1 \
        --port "$PUBLIC_API_PORT"
      ;;
    api)
      start_process agent-api \
        "$ROOT/scripts/run_api.py" \
        --profile public \
        --env-file "$ENV_FILE" \
        --host 127.0.0.1 \
        --port "$AGENT_PORT"
      ;;
    *)
      start_process agent-api \
        "$ROOT/scripts/run_api.py" \
        --profile local \
        --host 127.0.0.1 \
        --port "$AGENT_PORT"
      ;;
  esac
  start_process agent-worker-cpu \
    -m agent.worker --poll-seconds "$WORKER_POLL_SECONDS" --resource-class cpu
  start_process agent-worker-model \
    -m agent.worker --poll-seconds "$WORKER_POLL_SECONDS" --resource-class model
  start_process agent-worker-vision \
    -m agent.worker --poll-seconds "$WORKER_POLL_SECONDS" --resource-class vision
  start_process agent-worker-gpu \
    -m agent.worker --poll-seconds "$WORKER_POLL_SECONDS" --resource-class gpu
  if [[ "$SKIP_AUX_SERVICES" == "1" ]]; then
    printf '%-20s skipped (isolated minimal profile)\n' "ocr-paddle"
    printf '%-20s skipped (isolated minimal profile)\n' "plottracer"
  else
    if ! start_ocr_service; then
      if [[ "$ALLOW_DEGRADED_START" != "1" ]]; then
        return 1
      fi
      printf '%-20s unavailable (minimal/degraded mode)\n' "ocr-paddle"
    fi
    if ! start_plottracer_service; then
      if [[ "$ALLOW_DEGRADED_START" != "1" ]]; then
        return 1
      fi
      printf '%-20s unavailable (minimal/degraded mode)\n' "plottracer"
    fi
  fi
  start_mcp literature "$(mcp_port literature 8106)"
  start_mcp property "$(mcp_port property 8107)"
  start_mcp structure "$(mcp_port structure 8108)"
  start_mcp materials-calc "$(mcp_port materials-calc 8103)"
  start_mcp matcurvs "$(mcp_port matcurvs 8105)"
  start_mcp document "$(mcp_port document 8104)"
  start_mcp eln "$(mcp_port eln 8109)"
  wait_for_core_readiness
  if [[ "$mode" == "dual" ]]; then
    check_api_consistency || return 1
  fi

  # A shared demo tunnel is intentionally decoupled from the local stack.  If a
  # tunnel was previously enabled, resume it only after the application is up;
  # restarting uvicorn/MCP services must not destroy the public URL.
  if [[ "$DISABLE_TUNNEL" != "1" \
    && -f "$RUNTIME_DIR/tunnel/enabled" \
    && -x "$ROOT/scripts/share_studio.sh" ]]; then
    nohup "$ROOT/scripts/share_studio.sh" resume \
      >/dev/null 2>&1 </dev/null &
  fi
}

status_stack() {
  local failed=0
  local mode="unknown"
  if [[ -f "$MODE_FILE" ]]; then
    mode="$(cat "$MODE_FILE")"
  fi
  printf '%-20s %s\n' "deployment-mode" "$mode"
  for pid_file in "$PID_DIR"/*.pid; do
    [[ -e "$pid_file" ]] || continue
    local name
    name="$(basename "$pid_file" .pid)"
    # Legacy tunnel PID files are managed by share_studio.sh, not by the
    # application stack lifecycle.
    if [[ "$name" == "tunnelmole" || "$name" == tunnelmole-* ]]; then
      continue
    fi
    local pid
    pid="$(resolve_pid "$name")"
    if [[ -n "$pid" ]]; then
      printf '%-20s running (%s)\n' "$name" "$pid"
    else
      printf '%-20s stopped\n' "$name"
      failed=1
    fi
  done
  local payload=""
  local summary=""
  local gpu_state=""
  if llama_server_healthy; then
    printf '%-20s healthy\n' "llama-server"
  else
    local backend
    backend="$(llama_server_setting backend)"
    if [[ "$backend" == "llama-server" ]]; then
      printf '%-20s unavailable\n' "llama-server"
      failed=1
    else
      printf '%-20s not used (backend=%s)\n' "llama-server" "${backend:-unknown}"
    fi
  fi
  if payload="$(curl -fsS --max-time 20 "http://127.0.0.1:${AGENT_PORT}/ready" 2>/dev/null)"; then
    summary="$(readiness_summary "$payload")"
    printf '%-20s %s\n' "agent-readiness" "$summary"
    [[ "$summary" == "ready" ]] || failed=1
    gpu_state="$(readiness_gpu_summary "$payload")"
    printf '%-20s %s\n' "agent-gpu-integrity" "$gpu_state"
    case "$gpu_state" in
      failed|error|allocation_failed) failed=1 ;;
    esac
  else
    printf '%-20s unreachable\n' "agent-readiness"
    failed=1
  fi
  if [[ "$mode" == "dual" ]]; then
    if payload="$(curl -fsS --max-time 20 "http://127.0.0.1:${PUBLIC_API_PORT}/ready" 2>/dev/null)"; then
      summary="$(readiness_summary "$payload")"
      printf '%-20s %s\n' "public-api-readiness" "$summary"
      [[ "$summary" == "ready" ]] || failed=1
    else
      printf '%-20s unreachable\n' "public-api-readiness"
      failed=1
    fi
    check_api_consistency || failed=1
  fi
  return "$failed"
}

stop_stack() {
  local pids=()
  for pid_file in "$PID_DIR"/*.pid; do
    [[ -e "$pid_file" ]] || continue
    local name
    name="$(basename "$pid_file" .pid)"
    if [[ "$name" == "tunnelmole" || "$name" == tunnelmole-* ]]; then
      continue
    fi
    local pid
    pid="$(resolve_pid "$name")"
    if [[ -n "$pid" ]]; then
      kill "$pid"
      pids+=("$pid")
      printf '%-20s stopped (%s)\n' "$name" "$pid"
    fi
    rm -f "$pid_file"
  done
  for _ in {1..50}; do
    local alive=0
    for pid in "${pids[@]:-}"; do
      if kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    if [[ "$alive" -eq 0 ]]; then return; fi
    sleep 0.2
  done
  for pid in "${pids[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid"; fi
  done
  rm -f "$MODE_FILE"
}

case "$ACTION" in
  start)
    MODE="$(normalize_mode "$REQUESTED_MODE")"
    configure_mode "$MODE"
    start_stack "$MODE"
    ;;
  status) status_stack ;;
  stop)
    stop_stack
    if [[ "$DISABLE_TUNNEL" != "1" \
      && -x "$ROOT/scripts/share_studio.sh" ]]; then
      "$ROOT/scripts/share_studio.sh" stop || true
    fi
    ;;
  restart)
    MODE="$(normalize_mode "$REQUESTED_MODE")"
    configure_mode "$MODE"
    stop_stack
    sleep 1
    start_stack "$MODE"
    ;;
  check-stdio)
    "$PYTHON" "$ROOT/scripts/mcp_client_demo.py"
    ;;
  check-http)
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # api 模式的 MCP 服务强制认证；自动加载部署凭据，避免同一套验收命令
    # 在 local 模式通过、切到 api 模式后因调用方漏带 token 而误报失败。
    if [[ -f "$MODE_FILE" && "$(cat "$MODE_FILE")" == "api" ]]; then
      load_api_environment
    fi
    "$PYTHON" "$ROOT/scripts/check_mcp_stack.py" --host 127.0.0.1
    ;;
  diagnose)
    if [[ "${2:-}" == "--json" ]]; then
      "$PYTHON" "$ROOT/scripts/runtime_diagnostic_report.py" --json
    else
      "$PYTHON" "$ROOT/scripts/runtime_diagnostic_report.py"
    fi
    ;;
  *)
    printf '%s\n' \
      "usage: $0 {start [local|api|dual]|status|stop|restart [local|api|dual]|check-stdio|check-http|diagnose [--json]}" >&2
    exit 2
    ;;
esac
