#!/usr/bin/env python3
"""Resolve, supervise and recover the local llama-server process."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]


def _load_config() -> dict[str, Any]:
    path = ROOT / "config.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _resolve(root: Path, value: Any) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    return root / path


def _first_existing(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _configured_url(config: dict[str, Any]) -> str:
    ollama = config.get("ollama") if isinstance(config.get("ollama"), dict) else {}
    return str(
        os.environ.get("MAT_AI_BASE_URL")
        or ollama.get("base_url")
        or "http://127.0.0.1:8080"
    ).strip().rstrip("/")


def _server_address(config: dict[str, Any]) -> tuple[str, int]:
    server = (
        config.get("llama_server")
        if isinstance(config.get("llama_server"), dict)
        else {}
    )
    parsed = urlparse(_configured_url(config))
    host = str(
        os.environ.get("MATERIAL_AGENT_LLAMA_HOST")
        or server.get("host")
        or parsed.hostname
        or "127.0.0.1"
    ).strip()
    raw_port = (
        os.environ.get("MATERIAL_AGENT_LLAMA_PORT")
        or server.get("port")
        or parsed.port
        or 8080
    )
    return host, int(raw_port)


def resolve_server_config(
    config: dict[str, Any] | None = None,
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Resolve a portable llama-server command from env and project config."""
    cfg = config if config is not None else _load_config()
    server = cfg.get("llama_server") if isinstance(cfg.get("llama_server"), dict) else {}
    ollama = cfg.get("ollama") if isinstance(cfg.get("ollama"), dict) else {}
    host, port = _server_address(cfg)

    raw_binary = (
        os.environ.get("MATERIAL_AGENT_LLAMA_BIN")
        or os.environ.get("LLAMA_BIN")
        or server.get("bin")
        or ollama.get("server_bin")
        or "llama-server"
    )
    binary_path = _resolve(root, raw_binary)
    if binary_path and (
        binary_path.is_file()
        or len(Path(str(raw_binary)).parts) > 1
    ):
        binary = binary_path if binary_path.is_file() else None
    else:
        found = shutil.which(str(raw_binary))
        binary = Path(found).resolve() if found else None

    configured_model = (
        os.environ.get("MATERIAL_AGENT_LLAMA_MODEL")
        or os.environ.get("MODEL")
        or server.get("model")
        or ollama.get("model")
        or "Qwen3-14B-Q4_K_M.gguf"
    )
    model_candidates: list[Path] = []
    for value in (
        configured_model,
        f"models/{configured_model}",
        f"models/{Path(str(configured_model)).name}",
    ):
        path = _resolve(root, value)
        if path is not None and path not in model_candidates:
            model_candidates.append(path)
    if not str(configured_model).lower().endswith(".gguf"):
        model_name = Path(str(configured_model)).name
        model_candidates.append(root / "models" / f"{model_name}.gguf")
    model = _first_existing(model_candidates)

    def env_int(name: str, config_key: str, default: int) -> int:
        raw = os.environ.get(name)
        value = raw if raw not in {None, ""} else server.get(config_key, default)
        try:
            return int(value)
        except (TypeError, ValueError):
            return int(default)

    context_size = env_int("MATERIAL_AGENT_LLAMA_CONTEXT", "context_size", 8192)
    batch_size = env_int("MATERIAL_AGENT_LLAMA_BATCH", "batch_size", 1024)
    ubatch_size = env_int("MATERIAL_AGENT_LLAMA_UBATCH", "ubatch_size", 512)
    gpu_layers = env_int("MATERIAL_AGENT_LLAMA_GPU_LAYERS", "gpu_layers", 0)
    threads = env_int("MATERIAL_AGENT_LLAMA_THREADS", "threads", 0)

    raw_args = (
        os.environ.get("MATERIAL_AGENT_LLAMA_ARGS")
        or os.environ.get("LLAMA_ARGS")
        or ""
    )
    extra_args = shlex.split(raw_args) if raw_args else list(
        server.get("extra_args") or []
    )

    command: list[str] = []
    if binary is not None and model is not None:
        command = [
            str(binary),
            "-m",
            str(model),
            "--alias",
            model.name,
            "--host",
            host,
            "--port",
            str(port),
            "-c",
            str(max(512, context_size)),
            "-b",
            str(max(128, batch_size)),
            "-ub",
            str(max(64, ubatch_size)),
            "-ngl",
            str(max(0, gpu_layers)),
            "--parallel",
            "1",
        ]
        if threads > 0:
            command.extend(["-t", str(threads)])
        command.extend(str(item) for item in extra_args)

    return {
        "backend": str(ollama.get("backend") or "llama-server"),
        "base_url": _configured_url(cfg),
        "host": host,
        "port": port,
        "binary": str(binary) if binary else None,
        "binary_configured": str(raw_binary),
        "model": str(model) if model else None,
        "model_configured": str(configured_model),
        "command": command,
    }


def _healthy(base_url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(
            f"{base_url.rstrip('/')}/health",
            timeout=timeout,
        ) as response:
            return 200 <= response.status < 300
    except Exception:
        return False


class Supervisor:
    def __init__(
        self,
        *,
        command: list[str],
        base_url: str,
        child_log: Path,
        supervisor_log: Path,
        pid_file: Path | None,
        max_restarts: int,
        max_backoff_seconds: float,
        stable_after_seconds: float,
    ) -> None:
        self.command = command
        self.base_url = base_url
        self.child_log = child_log
        self.supervisor_log = supervisor_log
        self.pid_file = pid_file
        self.max_restarts = max(0, int(max_restarts))
        self.max_backoff_seconds = max(1.0, float(max_backoff_seconds))
        self.stable_after_seconds = max(10.0, float(stable_after_seconds))
        self.child: subprocess.Popen[bytes] | None = None
        self.stopping = False

    def log(self, event: str, **fields: Any) -> None:
        payload = {
            "event": event,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **fields,
        }
        self.supervisor_log.parent.mkdir(parents=True, exist_ok=True)
        with self.supervisor_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _terminate_child(self) -> None:
        child = self.child
        if child is None or child.poll() is not None:
            return
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=3)

    def _request_stop(self, signum: int, _frame: Any) -> None:
        self.log("stop_requested", signal=signum)
        self.stopping = True
        self._terminate_child()

    def _claim_pid_file(self) -> None:
        if self.pid_file is None:
            return
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        self.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    def _release_pid_file(self) -> None:
        if self.pid_file is None:
            return
        try:
            current = self.pid_file.read_text(encoding="utf-8").strip()
            if current == str(os.getpid()):
                self.pid_file.unlink(missing_ok=True)
        except OSError:
            pass

    def _sleep(self, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while not self.stopping and time.monotonic() < deadline:
            time.sleep(min(0.25, max(0.01, deadline - time.monotonic())))
        return not self.stopping

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self._request_stop)
        signal.signal(signal.SIGINT, self._request_stop)
        self.child_log.parent.mkdir(parents=True, exist_ok=True)
        self._claim_pid_file()
        restarts = 0
        try:
            while not self.stopping:
                started_at = time.monotonic()
                with self.child_log.open("ab") as log_handle:
                    self.child = subprocess.Popen(
                        self.command,
                        cwd=str(ROOT),
                        stdin=subprocess.DEVNULL,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                self.log(
                    "child_started",
                    pid=self.child.pid,
                    restart_index=restarts,
                )
                while not self.stopping and self.child.poll() is None:
                    time.sleep(0.25)
                if self.stopping:
                    self._terminate_child()
                    return 0
                exit_code = self.child.returncode
                uptime = time.monotonic() - started_at
                self.log(
                    "child_exited",
                    pid=self.child.pid,
                    exit_code=exit_code,
                    uptime_seconds=round(uptime, 3),
                )
                if uptime >= self.stable_after_seconds:
                    restarts = 0
                restarts += 1
                if restarts > self.max_restarts:
                    self.log("restart_limit_reached", restarts=restarts)
                    return 1
                backoff = min(
                    self.max_backoff_seconds,
                    2.0 ** min(restarts, 5),
                )
                self.log("restart_scheduled", restart_index=restarts, backoff_seconds=backoff)
                if not self._sleep(backoff):
                    return 0
            return 0
        finally:
            self._terminate_child()
            self._release_pid_file()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subparsers.add_parser("inspect", help="print resolved server settings")
    inspect_parser.add_argument("--json", action="store_true", dest="as_json")
    run_parser = subparsers.add_parser("run", help="supervise llama-server")
    run_parser.add_argument("--pid-file", type=Path)
    run_parser.add_argument("--child-log", type=Path, default=ROOT / "data/logs/llama-server.log")
    run_parser.add_argument("--supervisor-log", type=Path, default=ROOT / "data/logs/llama-server-supervisor.log")
    run_parser.add_argument("--max-restarts", type=int, default=10)
    run_parser.add_argument("--max-backoff-seconds", type=float, default=30.0)
    run_parser.add_argument("--stable-after-seconds", type=float, default=120.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    resolved = resolve_server_config()
    if args.command == "inspect":
        if args.as_json:
            print(json.dumps(resolved, ensure_ascii=False, indent=2))
        else:
            print(f"backend={resolved['backend']}")
            print(f"url={resolved['base_url']}")
            print(f"binary={resolved['binary'] or 'unavailable'}")
            print(f"model={resolved['model'] or 'unavailable'}")
        return 0 if resolved.get("binary") and resolved.get("model") else 1

    if resolved.get("backend") != "llama-server":
        print(
            "llama-server supervision skipped: ollama.backend is "
            f"{resolved.get('backend')!r}",
            file=sys.stderr,
        )
        return 3
    if not resolved.get("binary"):
        print(
            "llama-server binary not found; set MATERIAL_AGENT_LLAMA_BIN "
            "or llama_server.bin in config.json",
            file=sys.stderr,
        )
        return 2
    if not resolved.get("model"):
        print(
            "chat model not found; set MATERIAL_AGENT_LLAMA_MODEL or "
            "llama_server.model in config.json",
            file=sys.stderr,
        )
        return 2
    if _healthy(str(resolved["base_url"])):
        print("llama-server is already healthy; no second instance started")
        return 0

    supervisor = Supervisor(
        command=list(resolved["command"]),
        base_url=str(resolved["base_url"]),
        child_log=args.child_log,
        supervisor_log=args.supervisor_log,
        pid_file=args.pid_file,
        max_restarts=args.max_restarts,
        max_backoff_seconds=args.max_backoff_seconds,
        stable_after_seconds=args.stable_after_seconds,
    )
    return supervisor.run()


if __name__ == "__main__":
    raise SystemExit(main())
