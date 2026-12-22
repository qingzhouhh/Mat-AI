"""Cross-process admission control and timing for shared local services.

##20261220 qing.zhou [PROJECT-ONLY] [PERFORMANCE]
PaddleOCR, Plottracer and local VLM inference are expensive shared resources.
Multiple worker processes otherwise queue implicitly inside sockets or GPU
locks and become impossible to diagnose.  This lightweight file-slot gate is
process-safe, has no third-party dependency, records wait/run timings in a
small SQLite table, and fails with a retryable timeout instead of piling up
unbounded requests.
"""
from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUEUE_ROOT = ROOT / "data" / "runtime" / "service_queues"
DEFAULT_EVENT_DB = ROOT / "data" / "runtime" / "service_queue.db"
_LOCAL_LOCK = threading.Lock()

_DEFAULT_SLOTS = {
    "ocr": 1,
    "plottracer": 1,
    "retrieval": 1,
    "vlm": 1,
}
_DEFAULT_TIMEOUTS = {
    "ocr": 48.0,
    "plottracer": 120.0,
    "retrieval": 120.0,
    "vlm": 180.0,
}


class ServiceQueueTimeout(TimeoutError):
    def __init__(self, service: str, waited_seconds: float, capacity: int) -> None:
        self.service = service
        self.waited_seconds = round(waited_seconds, 3)
        self.capacity = capacity
        super().__init__(
            f"service_queue_timeout: {service} waited {self.waited_seconds:.2f}s "
            f"for {capacity} slot(s)"
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env_number(service: str, suffix: str, default: float) -> float:
    raw = os.environ.get(
        f"MATERIAL_AGENT_{service.upper()}_{suffix}",
        "",
    ).strip()
    try:
        return max(0.0, float(raw)) if raw else float(default)
    except ValueError:
        return float(default)


def service_capacity(service: str) -> int:
    value = _env_number(service, "SLOTS", _DEFAULT_SLOTS.get(service, 1))
    return max(1, min(16, int(value)))


def service_timeout(service: str, requested: float | None = None) -> float:
    if requested is not None:
        return max(0.05, min(900.0, float(requested)))
    return max(
        0.05,
        min(
            900.0,
            _env_number(service, "QUEUE_TIMEOUT_SECONDS", _DEFAULT_TIMEOUTS.get(service, 60.0)),
        ),
    )


def queue_root() -> Path:
    configured = os.environ.get("MATERIAL_AGENT_SERVICE_QUEUE_ROOT", "").strip()
    root = Path(configured).expanduser() if configured else DEFAULT_QUEUE_ROOT
    root.mkdir(parents=True, exist_ok=True)
    return root


def event_db_path() -> Path:
    configured = os.environ.get("MATERIAL_AGENT_SERVICE_QUEUE_DB", "").strip()
    path = Path(configured).expanduser() if configured else DEFAULT_EVENT_DB
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect_events() -> sqlite3.Connection:
    connection = sqlite3.connect(event_db_path(), timeout=5.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS service_queue_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            service TEXT NOT NULL,
            started_at TEXT NOT NULL,
            wait_ms REAL NOT NULL,
            run_ms REAL NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            slot_count INTEGER NOT NULL,
            wait_concurrency INTEGER NOT NULL DEFAULT 1,
            request_id TEXT,
            error_code TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_service_queue_time
            ON service_queue_events(service, started_at);
        """
    )
    return connection


def _record_event(
    *,
    service: str,
    started_at: str,
    wait_ms: float,
    run_ms: float,
    status: str,
    slot_count: int,
    wait_concurrency: int,
    request_id: str | None,
    error_code: str | None,
) -> None:
    try:
        connection = _connect_events()
        try:
            connection.execute(
                """
                INSERT INTO service_queue_events(
                    service, started_at, wait_ms, run_ms, status, slot_count,
                    wait_concurrency, request_id, error_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    service,
                    started_at,
                    round(float(wait_ms), 3),
                    round(float(run_ms), 3),
                    status,
                    int(slot_count),
                    int(wait_concurrency),
                    str(request_id)[:160] if request_id else None,
                    str(error_code)[:160] if error_code else None,
                ),
            )
            connection.commit()
        finally:
            connection.close()
    except Exception:
        # Telemetry must never break the underlying scientific tool.
        return


def _try_lock_slot(service: str, slot: int) -> Any | None:
    service_dir = queue_root() / service
    service_dir.mkdir(parents=True, exist_ok=True)
    handle = (service_dir / f"slot_{slot}.lock").open("a+b")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        handle.close()
        return None


def _release_slot(handle: Any) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


@contextmanager
def service_slot(
    service: str,
    *,
    timeout_seconds: float | None = None,
    request_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Acquire one shared service slot and record wait/execution telemetry."""
    normalized = str(service or "").strip().lower()
    if normalized not in _DEFAULT_SLOTS:
        raise ValueError(f"unknown service queue: {service}")
    capacity = service_capacity(normalized)
    deadline = time.monotonic() + service_timeout(normalized, timeout_seconds)
    started_at = _now()
    wait_started = time.monotonic()
    handle = None
    next_slot = 0
    while handle is None:
        for offset in range(capacity):
            slot = (next_slot + offset) % capacity
            handle = _try_lock_slot(normalized, slot)
            if handle is not None:
                next_slot = (slot + 1) % capacity
                break
        if handle is not None:
            break
        if time.monotonic() >= deadline:
            waited = time.monotonic() - wait_started
            _record_event(
                service=normalized,
                started_at=started_at,
                wait_ms=waited * 1000.0,
                run_ms=0.0,
                status="queue_timeout",
                slot_count=capacity,
                wait_concurrency=capacity,
                request_id=request_id,
                error_code="service_queue_timeout",
            )
            raise ServiceQueueTimeout(normalized, waited, capacity)
        time.sleep(0.025)
    waited = time.monotonic() - wait_started
    run_started = time.monotonic()
    status = "error"
    error_code: str | None = None
    try:
        yield {
            "service": normalized,
            "slot_count": capacity,
            "wait_ms": round(waited * 1000.0, 3),
        }
        status = "ok"
    except BaseException as exc:
        error_code = type(exc).__name__
        raise
    finally:
        if handle is not None:
            _release_slot(handle)
        _record_event(
            service=normalized,
            started_at=started_at,
            wait_ms=waited * 1000.0,
            run_ms=(time.monotonic() - run_started) * 1000.0,
            status=status,
            slot_count=capacity,
            wait_concurrency=capacity,
            request_id=request_id,
            error_code=error_code,
        )


def queue_summary(*, since_hours: float = 24.0) -> dict[str, Any]:
    """Return bounded P50/P95 wait and timeout rates per service."""
    path = event_db_path()
    if not path.is_file():
        return {"window_hours": since_hours, "services": {}}
    cutoff = datetime.fromtimestamp(
        time.time() - max(0.1, float(since_hours)) * 3600.0,
        tz=timezone.utc,
    ).isoformat()
    connection = _connect_events()
    try:
        rows = connection.execute(
            "SELECT * FROM service_queue_events WHERE started_at >= ?",
            (cutoff,),
        ).fetchall()
    finally:
        connection.close()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["service"]), []).append(dict(row))

    def pct(values: list[float], fraction: float) -> float | None:
        if not values:
            return None
        values = sorted(values)
        index = min(len(values) - 1, int(round((len(values) - 1) * fraction)))
        return round(values[index], 3)

    services: dict[str, Any] = {}
    for service, items in sorted(grouped.items()):
        waits = [float(item["wait_ms"]) for item in items]
        runs = [float(item["run_ms"]) for item in items if float(item["run_ms"]) > 0]
        total = len(items)
        services[service] = {
            "events": total,
            "slots": max(int(item["slot_count"]) for item in items),
            "wait_ms_p50": pct(waits, 0.50),
            "wait_ms_p95": pct(waits, 0.95),
            "run_ms_p50": pct(runs, 0.50),
            "run_ms_p95": pct(runs, 0.95),
            "queue_timeout_count": sum(
                item["status"] == "queue_timeout" for item in items
            ),
            "queue_timeout_rate": round(
                sum(item["status"] == "queue_timeout" for item in items) / total,
                4,
            ) if total else 0.0,
            "error_count": sum(item["status"] == "error" for item in items),
        }
    return {
        "schema_version": "materials-agent/service-queue/v1",
        "window_hours": float(since_hours),
        "services": services,
    }

