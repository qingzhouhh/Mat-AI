#!/usr/bin/env bash
set -euo pipefail

# ##20261221 qing.zhou [PROJECT-ONLY] [REMOTE-DEMO]
# 通过 Tunnelmole 暴露当前部署的 Studio。dual 模式只转发 8091 鉴权入口，
# api 模式转发 8090，local 模式不附带 token。完整演示链接使用 URL fragment，
# token 不会发送给服务端或出现在 HTTP 日志中。

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Tunnelmole helpers only need the Python standard library.  Prefer the
# explicitly configured project interpreter, then a local .venv, a previously
# recorded runtime, or the system Python 3 instead of assuming .venv exists.
# shellcheck source=scripts/lib_runtime_python.sh
source "$ROOT/scripts/lib_runtime_python.sh"
PYTHON="$(mat_ai_resolve_python "$ROOT" 0)"
PID_DIR="$ROOT/data/runtime/pids"
TUNNEL_DIR="$ROOT/data/runtime/tunnel"
LOG_DIR="$ROOT/data/logs"
TUNNEL_SCRIPT="$ROOT/scripts/tunnelmole_daemon.py"
PID_FILE="$TUNNEL_DIR/tunnelmole-daemon.pid"
URL_FILE="$TUNNEL_DIR/public-url.txt"
STATE_FILE="$TUNNEL_DIR/state.json"
ENABLED_FILE="$TUNNEL_DIR/enabled"
LEGACY_PID_FILE="$PID_DIR/tunnelmole.pid"
SHARE_LOCK_FILE="$TUNNEL_DIR/share.lock"
LOG_FILE="$LOG_DIR/tunnelmole.log"
ENV_FILE="${MATERIAL_AGENT_ENV_FILE:-$ROOT/data/runtime/security.env}"
MODE_FILE="$ROOT/data/runtime/stack.mode"

mkdir -p "$PID_DIR" "$TUNNEL_DIR" "$LOG_DIR"

ACTION="${1:-share}"
BASE_ONLY=0
if [[ "$ACTION" == "--base-only" ]]; then
  ACTION="share"
  BASE_ONLY=1
fi
if [[ $# -gt 0 ]]; then shift; fi
for argument in "$@"; do
  case "$argument" in
    --base-only) BASE_ONLY=1 ;;
    *)
      printf 'unsupported argument: %s\n' "$argument" >&2
      exit 2
      ;;
  esac
done

acquire_share_lock() {
  if ! command -v flock >/dev/null 2>&1; then
    printf 'warning: flock is unavailable; concurrent share operations are not serialized\n' >&2
    return 0
  fi
  exec 9>"$SHARE_LOCK_FILE"
  if ! flock -w 75 9; then
    printf 'timed out waiting for another tunnel operation to finish\n' >&2
    exit 1
  fi
}

project_tunnel_pids() {
  local port_filter="${1:-}" proc pid cmdline
  for proc in /proc/[0-9]*/cmdline; do
    [[ -r "$proc" ]] || continue
    pid="${proc#/proc/}"
    pid="${pid%/cmdline}"
    cmdline="$(tr '\0' ' ' <"$proc" 2>/dev/null || true)"
    [[ "$cmdline" == *"$TUNNEL_SCRIPT"* ]] || continue
    if [[ -n "$port_filter" && "$cmdline" != *"--port $port_filter "* ]]; then
      continue
    fi
    printf '%s\n' "$pid"
  done
}

stop_tunnel() {
  local stopped=0
  local pid_file pid child_pid candidate cmdline
  local -a candidates=()
  local -A seen=()

  if [[ -f "$STATE_FILE" ]]; then
    child_pid="$("$PYTHON" -c \
      'import json,sys; p=sys.argv[1]; d=json.load(open(p)); print(d.get("child_pid") or "")' \
      "$STATE_FILE" 2>/dev/null || true)"
    [[ "$child_pid" =~ ^[0-9]+$ ]] && candidates+=("$child_pid")
  fi
  for pid_file in "$PID_FILE" "$LEGACY_PID_FILE"; do
    [[ -f "$pid_file" ]] || continue
    pid="$(tr -d '[:space:]' <"$pid_file" 2>/dev/null || true)"
    [[ "$pid" =~ ^[0-9]+$ ]] && candidates+=("$pid")
  done
  while IFS= read -r pid; do
    [[ "$pid" =~ ^[0-9]+$ ]] && candidates+=("$pid")
  done < <(project_tunnel_pids)

  for candidate in "${candidates[@]}"; do
    [[ -n "${seen[$candidate]:-}" ]] && continue
    seen["$candidate"]=1
    kill -0 "$candidate" 2>/dev/null || continue
    cmdline="$(tr '\0' ' ' <"/proc/$candidate/cmdline" 2>/dev/null || true)"
    if [[ "$cmdline" == *tunnelmole_daemon.py* || "$cmdline" == *tmole* ]]; then
      kill "$candidate" 2>/dev/null || true
      stopped=1
    fi
  done
  for candidate in "${!seen[@]}"; do
    for _ in {1..30}; do
      kill -0 "$candidate" 2>/dev/null || break
      sleep 0.1
    done
    if kill -0 "$candidate" 2>/dev/null; then
      kill -KILL "$candidate" 2>/dev/null || true
    fi
  done
  for pid_file in "$PID_FILE" "$LEGACY_PID_FILE"; do
    rm -f "$pid_file"
  done
  if [[ "$stopped" -eq 1 ]]; then
    printf 'tunnelmole stopped\n'
  fi
  # Old daemon snapshots must not leak into the next share attempt (for
  # example restart_count=15 or an already-dead public URL).  Keep the lock
  # itself; only remove per-run state after all tunnel processes are gone.
  rm -f "$URL_FILE" "$STATE_FILE"
}

case "$ACTION" in
  stop|share|resume) acquire_share_lock ;;
esac

if [[ "$ACTION" == "stop" ]]; then
  stop_tunnel
  rm -f "$ENABLED_FILE"
  exit 0
fi

read_url() {
  if [[ -s "$URL_FILE" ]]; then
    tr -d '[:space:]' <"$URL_FILE"
  fi
}

public_endpoint_ready() {
  local public_base="${1%/}" payload=""
  [[ -n "$public_base" ]] || return 1
  for _ in 1 2; do
    if payload="$(curl -fsS --max-time 8 "${public_base}/ready" 2>/dev/null)" \
      && printf '%s' "$payload" | "$PYTHON" -c '
import json, sys
data = json.load(sys.stdin)
raise SystemExit(0 if data.get("core_ready") or data.get("ready") else 1)
' 2>/dev/null; then
      return 0
    fi
    sleep 1
  done
  return 1
}

daemon_pid() {
  local pid_file pid
  for pid_file in "$PID_FILE" "$LEGACY_PID_FILE"; do
    [[ -f "$pid_file" ]] || continue
    pid="$(tr -d '[:space:]' <"$pid_file" 2>/dev/null || true)"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      local cmdline=""
      cmdline="$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)"
      if [[ "$cmdline" == *tunnelmole_daemon.py* || "$cmdline" == *tmole* ]]; then
        printf '%s\n' "$pid"
        return 0
      fi
    fi
  done
  local discovered=""
  discovered="$(project_tunnel_pids "${SHARE_PORT:-}" | head -n 1 || true)"
  if [[ -n "$discovered" ]]; then
    printf '%s\n' "$discovered"
    return 0
  fi
  return 1
}

show_status() {
  local pid="" url=""
  pid="$(daemon_pid || true)"
  url="$(read_url || true)"
  if [[ -z "$pid" ]]; then
    printf 'status=stopped\n'
    return 0
  fi
  local port="unknown" restarts="0" state_status="unknown"
  if [[ -f "$STATE_FILE" ]]; then
    local state_line
    state_line="$("$PYTHON" -c \
      'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status","unknown"), d.get("port","unknown"), d.get("restart_count",0))' \
      "$STATE_FILE" 2>/dev/null || true)"
    if [[ -n "$state_line" ]]; then
      read -r state_status port restarts <<<"$state_line"
    fi
  fi
  printf 'status=%s\n' "$state_status"
  printf 'pid=%s\n' "$pid"
  printf 'port=%s\n' "$port"
  printf 'restart_count=%s\n' "$restarts"
  if [[ -n "$url" ]]; then
    printf 'public_base_url=%s\n' "$url"
    printf 'public_studio_url=%s/studio\n' "$url"
  else
    printf 'public_base_url=\n'
    printf 'public_studio_url=\n'
  fi
}

if [[ "$ACTION" == "status" ]]; then
  show_status
  exit 0
fi
if [[ "$ACTION" == "url" ]]; then
  url="$(read_url || true)"
  [[ -n "$url" ]] || exit 1
  printf '%s\n' "$url"
  exit 0
fi
if [[ "$ACTION" == "resume" ]]; then
  if [[ ! -f "$ENABLED_FILE" ]]; then
    exit 0
  fi
  ACTION="share"
  BASE_ONLY=1
fi
if [[ "$ACTION" != "share" ]]; then
  printf 'usage: %s [share [--base-only] | resume | status | url | stop]\n' "$0" >&2
  exit 2
fi
if [[ ! -f "$MODE_FILE" ]]; then
  printf 'stack mode is unavailable; start the stack first.\n' >&2
  exit 1
fi

MODE="$(cat "$MODE_FILE")"
case "$MODE" in
  local)
    SHARE_PORT=8090
    ATTACH_TOKEN=0
    ;;
  api)
    SHARE_PORT=8090
    ATTACH_TOKEN=1
    ;;
  dual)
    SHARE_PORT=8091
    ATTACH_TOKEN=1
    ;;
  *)
    printf 'unsupported stack mode: %s\n' "$MODE" >&2
    exit 1
    ;;
esac
SHARE_PORT="${MATERIAL_AGENT_SHARE_PORT:-$SHARE_PORT}"

if ! READY_PAYLOAD="$(curl -fsS --max-time 20 "http://127.0.0.1:${SHARE_PORT}/ready")"; then
  printf 'Studio port %s is not ready; refusing to share it.\n' "$SHARE_PORT" >&2
  exit 1
fi
if ! printf '%s' "$READY_PAYLOAD" | "$PYTHON" -c '
import json, sys
data = json.load(sys.stdin)
raise SystemExit(0 if data.get("core_ready") or data.get("ready") else 1)
'; then
  printf 'Studio port %s core services are not ready; refusing to share it.\n' "$SHARE_PORT" >&2
  exit 1
fi
if ! command -v npx >/dev/null 2>&1; then
  printf 'npx is required to run Tunnelmole.\n' >&2
  exit 1
fi

reuse=0
existing_pid="$(daemon_pid || true)"
duplicate_count=0
while IFS= read -r discovered_pid; do
  [[ "$discovered_pid" =~ ^[0-9]+$ ]] && duplicate_count=$((duplicate_count + 1))
done < <(project_tunnel_pids "$SHARE_PORT")
if [[ "$duplicate_count" -gt 1 ]]; then
  printf 'detected %s project tunnel daemons on port %s; cleaning duplicates\n' \
    "$duplicate_count" "$SHARE_PORT" >&2
  stop_tunnel
  existing_pid=""
fi
requested_subdomain="${MATERIAL_AGENT_TMOLE_SUBDOMAIN:-}"
requested_subdomain="${requested_subdomain,,}"
requested_subdomain="${requested_subdomain%.tunnelmole.net}"
if [[ -n "$requested_subdomain" \
  && ! "$requested_subdomain" =~ ^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$ ]]; then
  printf 'MATERIAL_AGENT_TMOLE_SUBDOMAIN must be one DNS label, such as mat-ai-demo.\n' >&2
  exit 2
fi
if [[ -n "$existing_pid" ]]; then
  state_info="$("$PYTHON" -c \
    'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("port") or ""); print(d.get("subdomain") or "")' \
    "$STATE_FILE" 2>/dev/null || true)"
  state_port=""
  state_subdomain=""
  {
    IFS= read -r state_port || true
    IFS= read -r state_subdomain || true
  } <<<"$state_info"
  if [[ "$state_port" == "$SHARE_PORT" \
    && "$state_subdomain" == "$requested_subdomain" ]]; then
    existing_public_url="$(read_url || true)"
    if public_endpoint_ready "$existing_public_url"; then
      reuse=1
    else
      printf 'existing public endpoint is no longer reachable; creating a new tunnel\n' >&2
      stop_tunnel
      existing_pid=""
    fi
  else
    stop_tunnel
  fi
fi

if [[ "$reuse" -eq 0 ]]; then
  rm -f "$LEGACY_PID_FILE"
  [[ -f "$LOG_FILE" ]] && mv -f "$LOG_FILE" "$LOG_FILE.prev"
  setsid "$PYTHON" "$TUNNEL_SCRIPT" \
    --port "$SHARE_PORT" \
    --url-file "$URL_FILE" \
    --state-file "$STATE_FILE" \
    --pid-file "$PID_FILE" \
    --log-file "$LOG_FILE" \
    >>"$LOG_FILE" 2>&1 </dev/null 9>&- &
  pid="$!"
  printf '%s\n' "$pid" >"$PID_FILE"
  : >"$ENABLED_FILE"
fi

PUBLIC_URL="$(read_url || true)"
for _ in {1..90}; do
  PUBLIC_URL="$(read_url || true)"
  if [[ -n "$PUBLIC_URL" ]]; then break; fi
  if [[ -f "$PID_FILE" ]] && ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    break
  fi
  sleep 0.5
done
if [[ -z "$PUBLIC_URL" ]]; then
  printf 'Tunnelmole did not publish a URL; inspect %s\n' "$LOG_FILE" >&2
  exit 1
fi

printf 'deployment_mode=%s\n' "$MODE"
printf 'public_base_url=%s\n' "$PUBLIC_URL"
printf 'public_studio_url=%s/studio\n' "$PUBLIC_URL"
printf 'tunnel_state=%s\n' "$([[ "$reuse" -eq 1 ]] && printf reused || printf started)"
if [[ "$ATTACH_TOKEN" -eq 1 && "$BASE_ONLY" -eq 0 ]]; then
  if [[ ! -f "$ENV_FILE" ]]; then
    printf 'runtime env file not found: %s\n' "$ENV_FILE" >&2
    exit 1
  fi
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
  if [[ -z "${MATERIAL_AGENT_API_KEY:-}" \
    && -n "${MATERIAL_AGENT_API_KEYS_JSON:-}" ]]; then
    MATERIAL_AGENT_API_KEY="$("$PYTHON" -c \
      'import json,os; print(next(iter(json.loads(os.environ["MATERIAL_AGENT_API_KEYS_JSON"]))))')"
  fi
  if [[ -z "${MATERIAL_AGENT_API_KEY:-}" ]]; then
    printf 'no API key is configured for the one-click link.\n' >&2
    exit 1
  fi
  ENCODED_TOKEN="$("$PYTHON" -c \
    'import os,urllib.parse; print(urllib.parse.quote(os.environ["MATERIAL_AGENT_API_KEY"], safe=""))')"
  printf 'one_click_studio_url=%s/studio#access_token=%s\n' \
    "$PUBLIC_URL" "$ENCODED_TOKEN"
fi

