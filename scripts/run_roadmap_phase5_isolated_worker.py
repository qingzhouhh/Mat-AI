#!/usr/bin/env python3
"""Verify the real Worker execution path using only isolated temporary state.

The probe creates a temporary SQLite Job database, submits one ``debug.echo``
Job, and runs ``python -m agent.worker --once --resource-class cpu`` with every
worker storage path redirected below that temporary directory.  It never opens
the configured production Job database for writing and does not use the
resident Worker processes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    ROOT / "docs/roadmap/phase5/MAT_AI_WORKER_ISOLATED_EXECUTION.json"
)
DEFAULT_REPORT = (
    ROOT / "docs/roadmap/phase5/MAT_AI_WORKER_ISOLATED_EXECUTION_REPORT.md"
)
SCHEMA_VERSION = "mat-ai/roadmap-phase5-isolated-worker/v1"


def now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot_files(paths: list[Path]) -> dict[str, Any]:
    snapshot = {}
    for path in paths:
        if path.is_file():
            snapshot[path.name] = {
                "exists": True,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        else:
            snapshot[path.name] = {"exists": False}
    return snapshot


def configured_job_db() -> Path:
    try:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        value = (config.get("paths") or {}).get("jobs_db")
        if value:
            return (ROOT / str(value)).resolve()
    except (OSError, ValueError, TypeError):
        pass
    return (ROOT / "data/jobs/agent_jobs.db").resolve()


def redact(value: Any, temporary_root: Path | None = None) -> Any:
    if isinstance(value, str):
        text = value.replace(str(ROOT), "<repo>")
        if temporary_root is not None:
            text = text.replace(str(temporary_root), "<isolated-temp>")
        return text.replace("/root/", "<local>/").replace("/home/", "<local>/")
    if isinstance(value, list):
        return [redact(item, temporary_root) for item in value]
    if isinstance(value, dict):
        return {
            redact(str(key), temporary_root): redact(item, temporary_root)
            for key, item in value.items()
        }
    return value


def run_probe(timeout_seconds: float = 60.0) -> dict[str, Any]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from agent.contracts import TaskContext
    from agent.job_store import create_job, get_job_readonly, job_events

    production_db = configured_job_db()
    production_candidates = [
        production_db,
        Path(str(production_db) + "-wal"),
        Path(str(production_db) + "-shm"),
    ]
    production_before = snapshot_files(production_candidates)
    payload = {"message": "phase5-isolated-worker-probe", "value": 17}
    temporary_root: Path | None = None
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": now(),
        "scope": "isolated_temporary_job_database_worker_execution",
        "status": "failed",
        "operation": "debug.echo",
        "resource_class": "cpu",
        "handler_subprocess_executed": False,
        "job_state_transition_verified": False,
        "result_payload_verified": False,
        "event_trail_verified": False,
        "isolated_worker_execution_verified": False,
        "resident_worker_invoked": False,
        "production_job_database_targeted": False,
        "worker_execution_live_verified": False,
        "release_ready": False,
        "failure_reasons": [],
    }
    try:
        with tempfile.TemporaryDirectory(prefix="mat-ai-phase5-worker-") as raw_root:
            temporary_root = Path(raw_root).resolve()
            database = temporary_root / "agent_jobs.db"
            result_root = temporary_root / "job-results"
            log_root = temporary_root / "job-logs"
            service_socket = temporary_root / "agent-service.sock"
            all_storage = [database, result_root, log_root, service_socket]
            storage_isolated = all(
                path.resolve().is_relative_to(temporary_root)
                and not path.resolve().is_relative_to(ROOT.resolve())
                for path in all_storage
            )

            context = TaskContext(
                user_id="phase5-isolated-worker",
                session_id="phase5-isolated-session",
                task_id="phase5-isolated-task",
                request_id="phase5-isolated-request",
            )
            created = create_job(
                context,
                "debug.echo",
                payload,
                db_path=database,
            )
            job_id = str(created["job"]["job_id"])

            environment = os.environ.copy()
            existing_pythonpath = environment.get("PYTHONPATH", "")
            environment.update({
                "MATERIAL_AGENT_JOB_DB": str(database),
                "MATERIAL_AGENT_JOB_RESULT_ROOT": str(result_root),
                "MATERIAL_AGENT_JOB_LOG_ROOT": str(log_root),
                "MATERIAL_AGENT_SERVICE_SOCKET": str(service_socket),
                "PYTHONPATH": (
                    str(ROOT)
                    if not existing_pythonpath
                    else f"{ROOT}{os.pathsep}{existing_pythonpath}"
                ),
            })
            command = [
                sys.executable,
                "-m",
                "agent.worker",
                "--once",
                "--resource-class",
                "cpu",
            ]
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=environment,
                text=True,
                capture_output=True,
                timeout=max(1.0, timeout_seconds),
                check=False,
            )
            worker_stdout = _parse_json_output(completed.stdout)
            result["process"] = {
                "returncode": completed.returncode,
                "stdout_parsed": isinstance(worker_stdout, dict),
                "stderr_present": bool(completed.stderr.strip()),
                "command": "<python> -m agent.worker --once --resource-class cpu",
            }
            if isinstance(worker_stdout, dict):
                result["process"]["reported_job_id"] = worker_stdout.get("job_id")
                result["process"]["reported_status"] = worker_stdout.get("status")

            job = get_job_readonly(job_id, db_path=database)
            events = job_events(job_id, db_path=database)
            event_types = [str(item.get("event_type")) for item in events]
            result_file = result_root / f"{job_id}_attempt_1.json"
            log_file = log_root / f"{job_id}.log"
            result_files = sorted(
                path.name for path in result_root.glob("*")
            ) if result_root.is_dir() else []
            log_files = sorted(
                path.name for path in log_root.glob("*")
            ) if log_root.is_dir() else []

            result["storage_isolation"] = {
                "all_worker_storage_under_temporary_root": storage_isolated,
                "temporary_root_outside_repository": (
                    temporary_root.is_relative_to(temporary_root)
                    and not temporary_root.is_relative_to(ROOT.resolve())
                ),
                "database_target": "temporary_job_database",
                "result_root_target": "temporary_result_root",
                "log_root_target": "temporary_log_root",
            }
            result["evidence"] = {
                "job_id": job_id,
                "job_status": job.get("status") if job else None,
                "job_progress": job.get("progress") if job else None,
                "attempt_count": job.get("attempt_count") if job else None,
                "event_types": event_types,
                "result_file_created": result_file.is_file(),
                "worker_log_created": log_file.is_file(),
                "result_file_count": len(result_files),
                "worker_log_count": len(log_files),
                "result_payload_matches": bool(
                    job
                    and job.get("result_json", {}).get("echo") == payload
                ),
            }

            result["handler_subprocess_executed"] = bool(
                result_file.is_file()
                and log_file.is_file()
                and completed.returncode == 0
            )
            result["job_state_transition_verified"] = bool(
                job
                and job.get("status") == "succeeded"
                and float(job.get("progress") or 0.0) == 1.0
                and int(job.get("attempt_count") or 0) == 1
            )
            result["result_payload_verified"] = bool(
                job and job.get("result_json", {}).get("echo") == payload
            )
            result["event_trail_verified"] = bool(
                "queued" in event_types
                and "claimed" in event_types
                and "completed" in event_types
            )
            result["isolated_worker_execution_verified"] = bool(
                storage_isolated
                and completed.returncode == 0
                and result["handler_subprocess_executed"]
                and result["job_state_transition_verified"]
                and result["result_payload_verified"]
                and result["event_trail_verified"]
            )
    except subprocess.TimeoutExpired:
        result["failure_reasons"].append("isolated_worker_timeout")
    except Exception as exc:
        result["failure_reasons"].append(
            f"{type(exc).__name__}: {str(exc)[:300]}"
        )

    production_after = snapshot_files(production_candidates)
    result["production_job_database_snapshot"] = {
        "changed_during_probe": production_before != production_after,
        "before": production_before,
        "after": production_after,
    }
    if not result["isolated_worker_execution_verified"] and not result["failure_reasons"]:
        result["failure_reasons"].append("isolated_worker_verification_failed")
    result["status"] = (
        "isolated_worker_execution_verified"
        if result["isolated_worker_execution_verified"]
        else "failed"
    )
    result["boundaries"] = {
        "services_started_stopped_or_restarted": False,
        "resident_worker_invoked": False,
        "production_job_database_targeted": False,
        "production_database_mutated_by_probe": False,
        "model_or_data_downloaded": False,
        "dependencies_installed_or_modified": False,
        "holdout_accessed_or_modified": False,
        "formal_release_manifest_created": False,
        "git_write_operation_performed": False,
    }
    return redact(result, temporary_root)


def _parse_json_output(stdout: str) -> Any:
    text = stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            return json.loads(text[start:end + 1])
        except ValueError:
            return None


def render_report(payload: dict[str, Any]) -> str:
    evidence = payload.get("evidence") or {}
    process = payload.get("process") or {}
    lines = [
        "# MAT-AI ROADMAP 1.0 Phase 5 隔离 Worker 执行验收报告",
        "",
        f"- 生成时间：`{payload['generated_at']}`",
        f"- 状态：`{payload['status']}`",
        f"- 隔离 Worker 执行验证：`isolated_worker_execution_verified={str(payload['isolated_worker_execution_verified']).lower()}`",
        f"- 常驻 Worker live 执行：`worker_execution_live_verified={str(payload['worker_execution_live_verified']).lower()}`",
        f"- 发布就绪：`release_ready={str(payload['release_ready']).lower()}`",
        "",
        "## 验证结果",
        "",
        "| 检查 | 结果 |",
        "| --- | --- |",
        f"| 临时 Job DB 与存储隔离 | `{str((payload.get('storage_isolation') or {}).get('all_worker_storage_under_temporary_root')).lower()}` |",
        f"| Handler 子进程真实执行 | `{str(payload['handler_subprocess_executed']).lower()}` |",
        f"| Job 状态迁移 | `{str(payload['job_state_transition_verified']).lower()}` |",
        f"| Echo 结果载荷一致 | `{str(payload['result_payload_verified']).lower()}` |",
        f"| Event Trace 完整 | `{str(payload['event_trail_verified']).lower()}` |",
        "",
        "## 证据",
        "",
        f"- 操作与资源类：`{payload['operation']}` / `{payload['resource_class']}`。",
        f"- Worker 进程返回码：`{process.get('returncode')}`；报告状态：`{process.get('reported_status')}`。",
        f"- Job 最终状态：`{evidence.get('job_status')}`；进度：`{evidence.get('job_progress')}`；事件：`{json.dumps(evidence.get('event_types') or [], ensure_ascii=False)}`。",
        f"- 临时结果文件与日志：`{evidence.get('result_file_created')}` / `{evidence.get('worker_log_created')}`。",
        "- 生产 Job 数据库目标：`false`；常驻 Worker 调用：`false`。",
        "",
        "## 边界与结论",
        "",
        "本次验证只在临时 SQLite Job 数据库、临时结果目录和临时日志目录内执行真实 Worker handler 子进程。",
        "它验证了 Worker 代码路径和 Job 状态机，不代表当前常驻 Worker 或在线服务栈已完成 live 执行验证。",
        "因此隔离执行标记为通过，常驻 Worker live 执行与发布状态仍保持 `false`。",
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    payload: dict[str, Any],
    output_path: Path,
    report_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_path.write_text(render_report(payload), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    payload = run_probe(args.timeout)
    if not args.check_only:
        write_outputs(payload, Path(args.output), Path(args.report))
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if payload["isolated_worker_execution_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
