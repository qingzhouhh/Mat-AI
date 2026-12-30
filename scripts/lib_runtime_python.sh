#!/usr/bin/env bash
# Shared Python interpreter discovery for local shell entrypoints.
#
# The repository intentionally does not ship .venv/. Deployments may use a
# project-local virtual environment, an external environment, or a runtime
# interpreter recorded by a previous local_stack.sh invocation. Source this
# file; do not execute it directly.

mat_ai_python_is_usable() {
  local candidate="${1:-}"
  [[ -n "$candidate" && -x "$candidate" && ! -d "$candidate" ]] || return 1
  "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' \
    >/dev/null 2>&1
}

mat_ai_python_has_agent_deps() {
  local candidate="${1:-}"
  mat_ai_python_is_usable "$candidate" || return 1
  "$candidate" -c 'import fastapi, mcp, pydantic' >/dev/null 2>&1
}

# Resolve an optional component interpreter without searching PATH.  A runtime
# override or explicit config value wins; otherwise the project-controlled
# environment is the only accepted default.  Callers check executability and
# report the component as unavailable when the selected interpreter is absent.
mat_ai_component_python() {
  local root="$1"
  local override="${2:-}"
  local default_relative="$3"
  if [[ -n "$override" ]]; then
    printf '%s\n' "$override"
  else
    printf '%s\n' "$root/$default_relative"
  fi
}

mat_ai_resolve_paddle_python() {
  local root="$1"
  local override="${2:-}"
  mat_ai_component_python "$root" "$override" ".venv-paddle/bin/python"
}

mat_ai_resolve_plottracer_python() {
  local root="$1"
  local override="${2:-}"
  mat_ai_component_python "$root" "$override" ".venv-plottracer/bin/python"
}

mat_ai_running_stack_python() {
  local root="$1"
  local pid_file pid argv0 executable cmdline
  for pid_file in \
    "$root/data/runtime/pids/agent-api.pid" \
    "$root/data/runtime/pids/agent-api-public.pid" \
    "$root/data/runtime/pids/agent-worker-model.pid" \
    "$root/data/runtime/pids/agent-worker-vision.pid" \
    "$root/data/runtime/pids/agent-worker-gpu.pid"; do
    [[ -f "$pid_file" ]] || continue
    pid="$(tr -d '[:space:]' <"$pid_file" 2>/dev/null || true)"
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    cmdline="$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)"
    [[ -n "$cmdline" ]] || continue
    # Do not trust a stale PID file whose number has been reused by an unrelated
    # process after a reboot.
    [[ "$cmdline" == *"$root"* || "$cmdline" == *"agent.api"* \
      || "$cmdline" == *"agent.agent_service"* || "$cmdline" == *"run_mcp_http.py"* ]] \
      || continue
    if IFS= read -r -d '' argv0 <"/proc/$pid/cmdline" 2>/dev/null; then
      :
    else
      argv0=""
    fi
    # Keep the virtualenv path from argv[0]. /proc/<pid>/exe resolves the
    # symlink to the base interpreter and would lose the environment.
    if [[ "$argv0" == /* && -x "$argv0" ]]; then
      printf '%s\n' "$argv0"
      return 0
    fi
    [[ -r "/proc/$pid/exe" ]] || continue
    executable="$(readlink -f "/proc/$pid/exe" 2>/dev/null || true)"
    [[ -n "$executable" ]] || continue
    printf '%s\n' "$executable"
    return 0
  done
  return 1
}

mat_ai_resolve_python() {
  local root="$1"
  local require_runtime_deps="${2:-0}"
  local explicit="${MATERIAL_AGENT_PYTHON:-}"
  local candidate running recorded path_python
  local -a candidates=()

  if [[ -n "$explicit" ]]; then
    if ! mat_ai_python_is_usable "$explicit"; then
      printf 'MATERIAL_AGENT_PYTHON is not a usable Python 3.10+ executable: %s\n' \
        "$explicit" >&2
      return 1
    fi
    if [[ "$require_runtime_deps" == "1" ]] \
      && ! mat_ai_python_has_agent_deps "$explicit"; then
      printf 'MATERIAL_AGENT_PYTHON is missing Mat-AI dependencies: %s\n' "$explicit" >&2
      printf 'Install deploy/requirements-agent.txt in that environment.\n' >&2
      return 1
    fi
    printf '%s\n' "$explicit"
    return 0
  fi

  candidates+=("$root/.venv/bin/python" "$root/.venv/bin/python3")

  if [[ -f "$root/data/runtime/python.path" ]]; then
    recorded="$(tr -d '[:space:]' <"$root/data/runtime/python.path" 2>/dev/null || true)"
    [[ -n "$recorded" ]] && candidates+=("$recorded")
  fi

  if running="$(mat_ai_running_stack_python "$root" 2>/dev/null || true)"; then
    [[ -n "$running" ]] && candidates+=("$running")
  fi

  for path_python in python3 python; do
    if command -v "$path_python" >/dev/null 2>&1; then
      candidates+=("$(command -v "$path_python")")
    fi
  done

  for candidate in "${candidates[@]}"; do
    if [[ "$require_runtime_deps" == "1" ]]; then
      if mat_ai_python_has_agent_deps "$candidate"; then
        printf '%s\n' "$candidate"
        return 0
      fi
    elif mat_ai_python_is_usable "$candidate"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done

  if [[ "$require_runtime_deps" == "1" ]]; then
    printf 'No Python environment with Mat-AI runtime dependencies was found.\n' >&2
  else
    printf 'No usable Python 3.10+ interpreter was found.\n' >&2
  fi
  printf 'Create .venv (see README) or set MATERIAL_AGENT_PYTHON=/path/to/python.\n' >&2
  return 1
}
