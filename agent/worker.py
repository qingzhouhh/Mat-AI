"""Minimal durable worker for queued Agent jobs."""
# ##20261211 qing.zhou [PROJECT-ONLY]
# worker 负责领取/重试/取消/超时和 artifact；官方 MatCurvs 不包含该运行时。
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from agent.agent_service import PersistentAgentService
from agent.artifacts import LocalArtifactStore
from agent.contracts import TaskContext, resolve_within_root, sha256_file
from agent.context_governance import (
    context_checkpoint,
    govern_conversation,
    render_context_prompt,
    verify_context_checkpoint,
)
from agent.errors import classify_exception
from agent.job_store import (
    append_job_answer_delta,
    cancel_requested,
    claim_next_job,
    get_job,
    get_total_deadline_seconds,
    get_job_policy,
    heartbeat_job,
    requeue_stale_jobs,
    set_job_progress,
    update_job,
)
from agent.memory.runtime import (
    load_memory_context,
    merge_memory_context_prompt,
)
from agent.secret_safety import sanitize_value

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
DB_PATH = Path(
    os.environ.get(
        "MATERIAL_AGENT_JOB_DB",
        str(ROOT / CONFIG["paths"]["jobs_db"]),
    )
)
RESULT_ROOT = Path(
    os.environ.get(
        "MATERIAL_AGENT_JOB_RESULT_ROOT",
        str(ROOT / "data/runtime/job-results"),
    )
)
JOB_LOG_ROOT = Path(
    os.environ.get(
        "MATERIAL_AGENT_JOB_LOG_ROOT",
        str(ROOT / "data/logs/jobs"),
    )
)
ACTIVE_CHILD: subprocess.Popen | None = None
PERSISTENT_AGENT = PersistentAgentService()
PERSISTENT_AGENT_OPERATIONS = frozenset(
    {"agent.chat", "agent.batch", "tool.run"}
)


def _matcurvs_root() -> Path:
    """Resolve the optional external MatCurvs research-data root."""
    for name in ("MATCURVS_ROOT", "MATCURVS_DATA_ROOT"):
        raw = os.environ.get(name, "").strip()
        if raw:
            return Path(raw).expanduser()
    return ROOT / "data" / "matcurvs"


def _matcurvs_l1_root() -> Path:
    """Resolve the L1 dataset root used by protected training operations."""
    raw = os.environ.get("MATCURVS_DATA_ROOT", "").strip()
    if raw:
        return Path(raw).expanduser()
    base = os.environ.get("MATCURVS_ROOT", "").strip()
    root = Path(base).expanduser() if base else ROOT / "data" / "matcurvs"
    return root / "datasets" / "matcurvs" / "train" / "l1"


def _matcurvs_input_roots() -> tuple[Path, ...]:
    roots = [ROOT / "data", _matcurvs_root()]
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return tuple(unique)


def _json_safe(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep tool responses serializable by the durable SQLite store."""
    serializable = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
    return sanitize_value(serializable)


_CURVE_POINT_KEYS = frozenset({
    "pixel_points",
    "real_points",
    "x_real_y_pixel_points",
    "points",
    "x_real_y_points",
    "normalized_points",
})


def _compact_curve(curve: dict[str, Any]) -> dict[str, Any]:
    """Remove duplicated point arrays while preserving curve metadata."""
    return {
        key: value
        for key, value in curve.items()
        if key not in _CURVE_POINT_KEYS
    }


def _compact_panels(panels: Any) -> list[dict[str, Any]]:
    compacted = []
    for panel in panels if isinstance(panels, list) else []:
        if not isinstance(panel, dict):
            continue
        panel = dict(panel)
        curves = panel.get("curves")
        if isinstance(curves, list):
            panel["curves"] = [
                _compact_curve(curve)
                for curve in curves
                if isinstance(curve, dict)
            ]
        compacted.append(panel)
    return compacted


def _compact_figures(figures: Any) -> list[dict[str, Any]]:
    compacted = []
    for figure in figures if isinstance(figures, list) else []:
        if not isinstance(figure, dict):
            continue
        figure = dict(figure)
        if isinstance(figure.get("panels"), list):
            figure["panels"] = _compact_panels(figure["panels"])
        compacted.append(figure)
    return compacted


def _compact_tool_data(data: dict[str, Any]) -> dict[str, Any]:
    """Remove full point arrays that are already persisted in artifacts."""
    compact = dict(data)
    if isinstance(compact.get("curves"), list):
        compact["curves"] = [
            _compact_curve(curve)
            for curve in compact["curves"]
            if isinstance(curve, dict)
        ]
        compact["detail_available"] = True
    if isinstance(compact.get("panels"), list):
        compact["panels"] = _compact_panels(compact["panels"])
        compact["detail_available"] = True
    extraction = compact.get("extraction")
    if isinstance(extraction, dict):
        extraction = dict(extraction)
        if isinstance(extraction.get("panels"), list):
            extraction["panels"] = _compact_panels(extraction["panels"])
        compact["extraction"] = extraction
        compact["detail_available"] = True
    if isinstance(compact.get("figures"), list):
        compact["figures"] = _compact_figures(compact["figures"])
        compact["detail_available"] = True
    return compact


def _compact_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    compact = dict(result)
    data = compact.get("result")
    if isinstance(data, dict):
        compact["result"] = _compact_tool_data(data)
    return compact


def _compact_agent_result(result: dict[str, Any]) -> dict[str, Any]:
    """Keep the job response small; full point arrays stay in artifacts."""
    compact = dict(result)
    evidence = []
    for item in result.get("evidence", []):
        evidence_item = dict(item)
        envelope = evidence_item.get("result")
        if isinstance(envelope, dict):
            envelope = dict(envelope)
            data = envelope.get("result")
            if isinstance(data, dict):
                envelope["result"] = _compact_tool_data(data)
            evidence_item["result"] = envelope
        evidence.append(evidence_item)
    compact["evidence"] = evidence
    return compact


_ARTIFACT_REF_KEYS = (
    "schema_version",
    "artifact_id",
    "artifact_type",
    "producer",
    "status",
    "coordinate_space",
    "units",
    "confidence",
    "caveats",
    "sha256",
)


def _compact_artifact_ref(artifact: dict[str, Any]) -> dict[str, Any]:
    """Keep delivery references compact; full envelopes stay in the store."""
    compact = {
        key: artifact[key]
        for key in _ARTIFACT_REF_KEYS
        if key in artifact
    }
    metadata = artifact.get("metadata")
    if isinstance(metadata, dict):
        delivery_metadata = {
            key: metadata[key]
            for key in ("filename", "operation")
            if key in metadata
        }
        if delivery_metadata:
            compact["metadata"] = delivery_metadata
    return compact


def _evidence_outcome(result: dict[str, Any]) -> dict[str, Any]:
    """Aggregate tool outcomes instead of hiding tool failures behind an answer.

    ##20261214 qing.zhou [PROJECT-ONLY]
    Evidence is the source of truth. A Job may complete its worker lifecycle,
    but `result.status` must still say whether the material tools succeeded,
    degraded, or failed.
    """
    statuses: list[str] = []
    errors: list[dict[str, Any]] = []
    degradation_reasons: list[str] = []
    review_required = False
    fallback_used = False

    for item in result.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        envelope = item.get("result")
        envelope = envelope if isinstance(envelope, dict) else {}
        inner = envelope.get("result")
        inner = inner if isinstance(inner, dict) else {}

        status = str(
            envelope.get("status")
            or inner.get("status")
            or ("error" if envelope.get("error") or inner.get("error") else "ok")
        ).lower()
        statuses.append(status)
        review_required = review_required or bool(
            envelope.get("review_required")
            or inner.get("review_required")
            or status in {"degraded", "partial", "needs_review", "needs_selection"}
        )
        fallback_used = fallback_used or bool(
            envelope.get("fallback")
            or envelope.get("fallback_used")
            or inner.get("fallback")
            or inner.get("fallback_used")
        )
        fallback = envelope.get("fallback")
        fallback_reason = (
            fallback.get("reason")
            if isinstance(fallback, dict)
            else None
        ) or inner.get("fallback_reason")
        candidates: list[Any] = [
            envelope.get("degradation_reasons"),
            inner.get("degradation_reasons"),
            (inner.get("meta") or {}).get("degradation_reasons"),
            (inner.get("extraction") or {}).get("degradation_reasons"),
        ]
        for panel in inner.get("panels") or []:
            if isinstance(panel, dict):
                candidates.append(panel.get("degradation_reasons"))
        if isinstance(fallback_reason, str):
            candidates.append([
                item.strip()
                for item in fallback_reason.split(",")
                if re.fullmatch(r"[A-Za-z0-9_.:-]{2,80}", item.strip())
            ])
        for candidate in candidates:
            values = candidate if isinstance(candidate, (list, tuple)) else []
            for value in values:
                reason = str(value).strip()
                if (
                    re.fullmatch(r"[a-z][a-z0-9_.:-]{1,79}", reason)
                    and reason not in degradation_reasons
                ):
                    degradation_reasons.append(reason)
        error = envelope.get("error") or inner.get("error")
        if status == "error" or error:
            errors.append({
                "tool": item.get("tool"),
                "status": status,
                "error": error,
            })

    verification = result.get("verification")
    verification = verification if isinstance(verification, dict) else {}
    quality = verification.get("quality_contract")
    quality = quality if isinstance(quality, dict) else {}
    verification_review = bool(
        verification.get("review_required")
        or quality.get("review_required")
        or verification.get("answer_allowed") is False
        or quality.get("answer_allowed") is False
    )
    if verification_review:
        review_required = True
        if "verification_review_required" not in degradation_reasons:
            degradation_reasons.append("verification_review_required")

    usable = [status for status in statuses if status != "error"]
    if statuses and not usable:
        status = "error"
        outcome_class = "internal_failure"
    elif any(
        value in {"degraded", "partial", "needs_review", "needs_selection"}
        or value != "ok"
        for value in statuses
    ) or review_required or fallback_used:
        status = "degraded"
        outcome_class = "degraded"
    else:
        status = "ok"
        outcome_class = "success"

    return {
        "status": status,
        "outcome_class": outcome_class,
        "review_required": bool(review_required or status == "degraded"),
        "fallback_used": fallback_used,
        "degradation_reasons": degradation_reasons,
        "errors": errors,
        "evidence_summary": {
            "total": len(statuses),
            "ok": statuses.count("ok"),
            "degraded": sum(
                value in {"degraded", "partial", "needs_review", "needs_selection"}
                for value in statuses
            ),
            "error": statuses.count("error"),
        },
    }


def _task_context(job: dict[str, Any]) -> TaskContext:
    return TaskContext(
        user_id=str(job["user_id"]),
        session_id=str(job["session_id"]),
        task_id=str(job["workflow_id"] or job["job_id"]),
        request_id=str(job["request_id"]),
    )


def _job_progress_callback(
    job: dict[str, Any],
    *,
    base_checkpoint: dict[str, Any] | None = None,
) -> Callable[[dict[str, Any]], None]:
    """Persist user-facing Agent stages without changing tool contracts."""
    job_id = str(job["job_id"])

    def report(event: dict[str, Any]) -> None:
        stage = str(event.get("stage") or "working")
        label = str(
            event.get("label")
            or event.get("detail")
            or "正在分析"
        )
        checkpoint = dict(base_checkpoint or {})
        checkpoint.update({
            "stage": stage,
            "detail": label,
        })
        for key in (
            "tool",
            "detected_type",
            "effective_family",
            "curve_count",
            "technique",
            "figures_completed",
            "figures_total",
            "panels_completed",
            "panels_total",
        ):
            if event.get(key) not in {None, ""}:
                checkpoint[key] = event[key]
        set_job_progress(
            job_id,
            progress=float(event.get("progress") or 0.0),
            checkpoint=checkpoint,
            db_path=DB_PATH,
        )

    return report


def _job_answer_delta_callback(
    job: dict[str, Any],
    *,
    flush_interval_seconds: float = 0.08,
) -> tuple[Callable[[str], None], Callable[[], None]]:
    """Batch visible answer deltas while keeping first-token latency low."""
    job_id = str(job["job_id"])
    buffer: list[str] = []
    lock = threading.Lock()
    last_flush = 0.0
    sequence = 0

    def flush(*, force: bool = False) -> None:
        nonlocal last_flush, sequence
        now = time.monotonic()
        with lock:
            if not buffer:
                return
            if not force and now - last_flush < flush_interval_seconds:
                return
            delta = "".join(buffer)
            buffer.clear()
            sequence += 1
            last_flush = now
            try:
                append_job_answer_delta(
                    job_id,
                    delta=delta,
                    sequence=sequence,
                    db_path=DB_PATH,
                )
            except Exception:
                # Streaming is an experience enhancement; a transient SQLite
                # lock must not abort the scientific answer generation.
                return

    def report(chunk: str) -> None:
        text = str(chunk or "")
        if not text:
            return
        with lock:
            buffer.append(text)
        flush()

    def finish() -> None:
        flush(force=True)

    return report, finish


def _user_root(job: dict[str, Any]) -> Path:
    context = _task_context(job)
    user_root = ROOT / CONFIG["paths"]["uploads_dir"] / context.user_id
    user_root.mkdir(parents=True, exist_ok=True)
    return user_root


def _input_path(
    input_payload: dict[str, Any],
    job: dict[str, Any],
    field: str,
) -> Path:
    """Resolve user-provided input without allowing host path traversal."""
    path = resolve_within_root(
        _user_root(job),
        str(input_payload[field]),
        must_exist=True,
    )
    if path.is_file():
        max_bytes = int(
            os.environ.get("MATERIAL_AGENT_MAX_UPLOAD_BYTES", str(256 * 1024 * 1024))
        )
        if path.stat().st_size > max_bytes:
            raise ValueError(f"upload exceeds {max_bytes} bytes")
    return path


def _output_dir(job: dict[str, Any], name: str) -> Path:
    context = _task_context(job)
    root = (
        ROOT
        / CONFIG["paths"]["outputs_dir"]
        / context.user_id
        / context.task_id
        / str(job["job_id"])
        / name
    )
    output = resolve_within_root(
        ROOT / CONFIG["paths"]["outputs_dir"] / context.user_id,
        root,
    )
    output.mkdir(parents=True, exist_ok=True)
    return output


def _operator_path(
    value: str | Path,
    *,
    roots: tuple[Path, ...],
    must_exist: bool = False,
) -> Path:
    """Resolve an operator-only path against one explicit allowlisted root."""
    path = Path(value).expanduser()
    candidates: list[tuple[Path, Path]] = []
    if path.is_absolute():
        candidates.extend((root, path.resolve()) for root in roots)
    else:
        project_candidate = (ROOT / path).resolve()
        candidates.extend((root, project_candidate) for root in roots)
        candidates.extend(
            (root, (root / path).resolve()) for root in roots
        )
    errors = []
    for root, candidate in candidates:
        try:
            resolved_root = root.resolve()
            candidate.relative_to(resolved_root)
            if must_exist and not candidate.exists():
                raise FileNotFoundError(candidate)
            return candidate
        except (FileNotFoundError, ValueError) as exc:
            errors.append(str(exc))
    raise ValueError(
        "path is outside allowlisted operator roots: "
        + " | ".join(errors[-3:])
    )


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = int(default)
    return max(minimum, min(maximum, parsed))


def _output_candidates(payload: Any, *, key: str = "") -> list[Path]:
    found: list[Path] = []
    if isinstance(payload, dict):
        for child_key, value in payload.items():
            found.extend(_output_candidates(value, key=str(child_key)))
    elif isinstance(payload, list):
        for value in payload[:100]:
            found.extend(_output_candidates(value, key=key))
    elif isinstance(payload, str) and (
        key.endswith("_file")
        or key.endswith("_files")
        or key.endswith("_path")
        or key.endswith("_checkpoint")
        or key in {"file", "report", "manifest"}
    ):
        candidate = Path(payload)
        if candidate.is_file():
            found.append(candidate)
    return found


def _register_job_outputs(
    result: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    context = _task_context(job)
    output_root = ROOT / CONFIG["paths"]["outputs_dir"] / context.user_id
    artifact_roots = [output_root]
    if job["operation"] in {
        "model.finetune", "model.instance.embedding.train"
    }:
        artifact_roots.append(ROOT / "training_runs")
    if job["operation"] in {
        "agent.chat",
        "matcurvs.extract",
        "tool.run",
    }:
        artifact_roots.append(ROOT / "data/matcurvs_outputs")
    if job["operation"] in {
        "agent.chat",
        "tool.run",
        "pdf.chart.workflow",
        "pdf.document.figures",
    }:
        artifact_roots.append(ROOT / "data/documents")
    if job["operation"] in {
        "agent.chat",
        "tool.run",
        "paper.process",
        "paper.batch",
    }:
        artifact_roots.append(ROOT / "data/papers")
    if job["operation"] == "model.instance.dataset.build":
        artifact_roots.append(ROOT / "data/model_datasets")
    if job["operation"] == "model.union.dataset.build":
        artifact_roots.append(ROOT / "data/model_datasets")
    if job["operation"] == "model.instance.evaluate":
        artifact_roots.append(ROOT / "eval/model_evals")
    if not any(root.is_dir() for root in artifact_roots):
        return result
    store = LocalArtifactStore()
    artifacts = []
    seen = set()
    seen_hashes = set()
    result_status = str(result.get("status") or "ok")
    artifact_status = (
        result_status
        if result_status in {
            "ok", "degraded", "partial", "needs_review", "error"
        }
        else "ok"
    )
    caveats = [str(result["caveat"])] if result.get("caveat") else []
    if job["operation"] in {"paper.process", "paper.batch"}:
        keys = (
            ("bundle_file", "summary_file", "training_manifest_file")
            if job["operation"] == "paper.batch"
            else ("bundle_file", "paper_json_file", "paper_markdown_file")
        )
        candidates = [
            Path(str(result[key]))
            for key in keys
            if result.get(key)
        ]
    elif (
        job["operation"] == "agent.batch"
        and result.get("bundle_file")
    ):
        candidates = [
            Path(str(result[key]))
            for key in (
                "bundle_file",
                "summary_file",
                "training_manifest_file",
            )
            if result.get(key)
        ]
    else:
        candidates = _output_candidates(result)
    for candidate in candidates:
        if len(artifacts) >= 50:
            break
        candidate = candidate.resolve()
        path = None
        source_root = None
        for root in artifact_roots:
            try:
                path = resolve_within_root(
                    root, candidate, must_exist=True
                )
                source_root = root
                break
            except (FileNotFoundError, ValueError):
                continue
        if path is None or source_root is None:
            continue
        if path in seen:
            continue
        seen.add(path)
        digest = sha256_file(path)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        suffix = path.suffix.lower().lstrip(".") or "file"
        artifacts.append(store.register(
            path,
            artifact_type=f"job_output.{suffix}",
            producer=str(job["operation"]),
            context=context,
            user_root=source_root,
            expected_sha256=digest,
            status=artifact_status,
            caveats=caveats,
            metadata={
                "job_id": str(job["job_id"]),
                "operation": str(job["operation"]),
                "filename": path.name,
                "relative_path": str(path),
            },
        ))
    if artifacts:
        result = dict(result)
        result["artifact_ids"] = [
            str(artifact["artifact_id"]) for artifact in artifacts
        ]
        result["artifacts"] = [
            _compact_artifact_ref(artifact)
            for artifact in artifacts
        ]
    return result


def _register_pending_reviews(
    result: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    """Register explicit/degraded outputs in the local human-review queue.

    Review persistence is auxiliary to job completion. A review-store failure
    must be visible in the result but must not turn a valid extraction into an
    internal job failure.
    """
    try:
        from agent.review_store import register_from_worker_result

        registered = register_from_worker_result(result, job)
    except Exception as exc:
        print(
            json.dumps({
                "event": "review_registration_failed",
                "job_id": job.get("job_id"),
                "error": f"{type(exc).__name__}: {exc}",
            }, ensure_ascii=False),
            file=sys.stderr,
        )
        return result
    if registered:
        result = dict(result)
        result["review_ids"] = [
            str(item.get("review_id"))
            for item in registered
            if item.get("review_id")
        ]
    return result


def _literature_search(input_payload: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    from mcp_servers.literature import search_literature

    query = str(input_payload.get("query") or "").strip()
    if not query:
        raise ValueError("query is required")
    return search_literature(
        query,
        top_k=_bounded_int(input_payload.get("top_k"), 5, 1, 50),
    )


def _echo(input_payload: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    return {"echo": input_payload}


def _sleep(input_payload: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    seconds = min(60.0, max(0.0, float(input_payload.get("seconds", 1))))
    time.sleep(seconds)
    return {"slept_seconds": seconds}


def _transient(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    fail_attempts = max(0, int(input_payload.get("fail_attempts", 1)))
    if int(job.get("attempt_count") or 1) <= fail_attempts:
        raise ConnectionError("temporary model unavailable")
    return {
        "attempt_count": int(job.get("attempt_count") or 1),
        "recovered": True,
    }


def _artifact_register(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    context = _task_context(job)
    user_root = _user_root(job)
    raw_metadata = input_payload.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    # A registered artifact must be discoverable through the immutable Job
    # relationship.  Callers may attach descriptive metadata, but cannot
    # relabel the artifact as belonging to a different Job.
    metadata["job_id"] = str(job["job_id"])
    return LocalArtifactStore().register(
        resolve_within_root(
            user_root,
            str(input_payload["source_path"]),
            must_exist=True,
        ),
        artifact_type=str(input_payload.get("artifact_type", "file")),
        producer=str(input_payload.get("producer", "worker")),
        context=context,
        user_root=user_root,
        coordinate_space=input_payload.get("coordinate_space"),
        units=input_payload.get("units", {}),
        confidence=input_payload.get("confidence"),
        caveats=input_payload.get("caveats", []),
        metadata=metadata,
    )


def _extract_document(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from mcp_servers.document_tool import extract_pdf_document

    source = _input_path(input_payload, job, "pdf_path")
    result = extract_pdf_document(
        str(source),
        output_dir=str(_output_dir(job, "document")),
        min_image_width=_bounded_int(
            input_payload.get("min_image_width"), 120, 1, 4096
        ),
        min_image_height=_bounded_int(
            input_payload.get("min_image_height"), 80, 1, 4096
        ),
        max_images=_bounded_int(
            input_payload.get("max_images"), 500, 1, 1000
        ),
    )
    return _json_safe(result)


def _extract_curves(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from mcp_servers.matcurvs_tool import extract_curves

    source = _input_path(input_payload, job, "image_path")
    curve_count = input_payload.get("curve_count")
    result = extract_curves(
        str(source),
        curve_count_source=input_payload.get("curve_count_source"),
        pixel_only=bool(input_payload.get("pixel_only", False)),
        output_id=str(job["job_id"]),
        curve_count=(
            None
            if curve_count in (None, "", 0)
            else _bounded_int(curve_count, 1, 1, 50)
        ),
    )
    return _json_safe(result)


def _extract_curves_precision(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from mcp_servers.matcurvs_tool import extract_curves_precision

    source = _input_path(input_payload, job, "image_path")
    checkpoint = input_payload.get("checkpoint")
    if checkpoint:
        checkpoint = str(_operator_path(
            checkpoint,
            roots=(ROOT / "training_runs",),
            must_exist=True,
        ))
    result = extract_curves_precision(
        str(source),
        curve_count=_bounded_int(input_payload.get("curve_count"), 1, 1, 50),
        checkpoint=checkpoint,
        seed_ratio=max(
            0.1, min(1.0, float(input_payload.get("seed_ratio", 0.5)))
        ),
        low_threshold=max(
            0.05,
            min(0.9, float(input_payload.get("low_threshold", 0.2))),
        ),
    )
    return _json_safe(result)


def _vision_image_analyze(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from mcp_servers.matcurvs_tool import extract_curves
    from mcp_servers.materials_calc import (
        analyze_image,
        analyze_xrd_image,
        detect_image_type,
    )

    source = _input_path(input_payload, job, "image_path")
    mode = str(input_payload.get("mode") or "auto")
    if mode not in {"auto", "extract", "xrd", "micrograph"}:
        raise ValueError("unsupported image mode")
    detected = detect_image_type(image_path=str(source))
    if mode == "auto":
        mode = (
            "xrd"
            if detected.get("result", {}).get("type") == "xrd_or_spectrum"
            else "micrograph"
        )
    if mode == "extract":
        result = extract_curves(
            image_path=str(source),
            curve_count_source="explicit",
            curve_count=_bounded_int(
                input_payload.get("curve_count"),
                1,
                1,
                50,
            ),
        )
    elif mode == "xrd":
        result = analyze_xrd_image(
            image_path=str(source),
            top_n=_bounded_int(input_payload.get("top_n"), 8, 1, 30),
        )
    else:
        result = analyze_image(
            image_path=str(source),
            mode=str(input_payload.get("micrograph_mode", "grain")),
        )
    return _json_safe({
        "mode": mode,
        "detected": detected,
        "analysis": result,
    })


def _pdf_chart_workflow(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from mcp_servers.document_tool import process_pdf_chart_workflow

    source = _input_path(input_payload, job, "pdf_path")
    query = str(input_payload.get("query") or "").strip()
    if not query:
        raise ValueError("query is required")
    curve_count = _bounded_int(
        input_payload.get("curve_count"), 0, 0, 50
    )
    analysis_args = input_payload.get("analysis_args") or {}
    if not isinstance(analysis_args, dict):
        raise ValueError("analysis_args must be an object")
    result = process_pdf_chart_workflow(
        str(source),
        query=query,
        figure_label=input_payload.get("figure_label"),
        page=(
            None
            if input_payload.get("page") in (None, "")
            else _bounded_int(input_payload["page"], 1, 1, 10000)
        ),
        curve_count=max(0, curve_count),
        count_model=str(input_payload.get("count_model", "qwen3-vl-4b")),
        count_verifier_model=str(input_payload.get(
            "count_verifier_model",
            "qwen3-vl-4b",
        )),
        classifier_model=input_payload.get("classifier_model"),
        prefer_vector_pdf=bool(input_payload.get("prefer_vector_pdf", True)),
        count_policy=str(input_payload.get("count_policy", "interactive")),
        top_k=_bounded_int(input_payload.get("top_k"), 5, 1, 50),
        material_task=input_payload.get("material_task"),
        analysis_args=analysis_args,
        peak_model=str(input_payload.get("peak_model", "pseudo_voigt")),
        series_index=_bounded_int(
            input_payload.get("series_index"), 0, -1, 50
        ),
        output_dir=str(_output_dir(job, "pdf_chart")),
        pdf_backend=str(input_payload.get("pdf_backend", "pymupdf")),
        requested_family=input_payload.get("requested_family"),
    )
    return _json_safe(result)


def _pdf_document_figures(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from mcp_servers.document_tool import process_pdf_document_figures

    source = _input_path(input_payload, job, "pdf_path")
    output_dir = _output_dir(job, "pdf_document_figures")
    progress_file = output_dir / "progress.json"
    result = process_pdf_document_figures(
        str(source),
        pdf_backend=str(input_payload.get("pdf_backend", "pymupdf")),
        curve_count=_bounded_int(
            input_payload.get("curve_count"), 0, 0, 50
        ),
        count_model=str(input_payload.get("count_model", "qwen3-vl-4b")),
        classifier_model=input_payload.get("classifier_model"),
        max_figures=_bounded_int(
            input_payload.get("max_figures"), 12, 1, 50
        ),
        output_dir=str(output_dir),
        progress_file=str(progress_file),
        max_workers=_bounded_int(
            input_payload.get("max_workers"), 2, 1, 4
        ),
        panel_workers=_bounded_int(
            input_payload.get("panel_workers"), 2, 1, 4
        ),
        requested_family=input_payload.get("requested_family"),
    )
    result["progress_file"] = str(progress_file)
    return _json_safe(result)


def _watch_progress_file(
    job: dict[str, Any],
    progress_file: Path,
    *,
    start: float = 0.0,
    end: float = 1.0,
) -> tuple[threading.Event, threading.Thread, Callable[[], None]]:
    """Bridge synchronous workflow stage files to durable Job SSE progress."""
    stopped = threading.Event()
    job_id = str(job["job_id"])
    emitted_signatures: set[tuple[Any, ...]] = set()
    last_progress = float(start)

    def _checkpoint_extra(item: dict[str, Any]) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        for key in (
            "figures_completed",
            "figures_total",
            "panels_completed",
            "panels_total",
            "tool",
        ):
            value = item.get(key)
            if value not in {None, ""}:
                extra[key] = value
        return extra

    def consume() -> None:
        nonlocal last_progress
        if not progress_file.is_file():
            return
        try:
            payload = json.loads(progress_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        history = payload.get("stage_history")
        entries = history if isinstance(history, list) and history else [payload]
        for item in entries[-24:]:
            if not isinstance(item, dict):
                continue
            detail = str(
                item.get("detail")
                or item.get("label")
                or "正在处理论文"
            )
            internal = max(0.0, min(1.0, float(item.get("progress") or 0.0)))
            extra = _checkpoint_extra(item)
            signature = (item.get("stage"), detail, internal, *extra.items())
            if signature in emitted_signatures:
                continue
            emitted_signatures.add(signature)
            progress = start + (end - start) * internal
            progress = max(last_progress, progress)
            last_progress = progress
            set_job_progress(
                job_id,
                progress=progress,
                checkpoint={
                    "stage": str(item.get("stage") or "paper_processing"),
                    "detail": detail,
                    **extra,
                },
                db_path=DB_PATH,
                emit_event=True,
            )

    def watch() -> None:
        while not stopped.is_set():
            consume()
            stopped.wait(0.2)

    thread = threading.Thread(
        target=watch,
        name=f"paper-progress-{job_id}",
        daemon=True,
    )
    thread.start()
    return stopped, thread, consume


def _paper_process(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from agent.paper_processor import process_paper

    field = "pdf_path" if input_payload.get("pdf_path") else "attachment_path"
    if not input_payload.get(field):
        raise ValueError("pdf_path or attachment_path is required")
    source = _input_path(input_payload, job, field)
    if source.suffix.lower() != ".pdf":
        raise ValueError("paper.process requires a PDF file")
    output_dir = _output_dir(job, "paper_workflow")
    progress_file = output_dir / "progress.json"
    stopped, thread, consume_progress = _watch_progress_file(job, progress_file)
    try:
        result = process_paper(
            str(source),
            output_dir=str(output_dir),
            mode=str(input_payload.get("mode") or "auto"),
            figure_label=input_payload.get("figure_label"),
            page=(
                None
                if input_payload.get("page") in (None, "")
                else _bounded_int(input_payload["page"], 1, 1, 10000)
            ),
            requested_family=input_payload.get("requested_family"),
            material_task=input_payload.get("material_task"),
            max_figures=_bounded_int(
                input_payload.get("max_figures"), 12, 1, 50
            ),
            extract_recipe=(
                input_payload.get("extract_recipe")
                if isinstance(input_payload.get("extract_recipe"), bool)
                else None
            ),
            pdf_backend=str(input_payload.get("pdf_backend") or "pymupdf"),
            max_workers=_bounded_int(
                input_payload.get("max_workers"), 1, 1, 4
            ),
            panel_workers=_bounded_int(
                input_payload.get("panel_workers"), 1, 1, 4
            ),
            progress_file=str(progress_file),
        )
    finally:
        stopped.set()
        thread.join(timeout=1.0)
        consume_progress()
    result["progress_file"] = str(progress_file)
    return _json_safe(result)


def _paper_batch_item_answer(paper: dict[str, Any]) -> str:
    metadata = paper.get("metadata") or {}
    reliability = paper.get("reliability") or {}
    figures = paper.get("figures") or []
    catalog = paper.get("figure_catalog") or []
    brief = paper.get("paper_brief") if isinstance(paper.get("paper_brief"), dict) else {}
    abstract = brief.get("abstract") if isinstance(brief.get("abstract"), dict) else {}
    digest_zh = str(abstract.get("zh") or "").strip()
    curves = sum(int(item.get("n_curves") or 0) for item in figures)
    title = str(metadata.get("title") or paper.get("paper_id") or "未命名论文")
    page_text = f"共 {metadata.get('pages')} 页" if metadata.get("pages") else "页数未知"
    figure_text = (
        f"定位 {len(catalog)} 个 Figure，分析 {len(figures)} 个曲线图，共 {curves} 条曲线"
        if figures
        else f"定位 {len(catalog)} 个 Figure，未执行曲线提取"
    )
    digest_part = f"{digest_zh[:180]}；" if digest_zh else ""
    return (
        f"{title}（{page_text}）：{digest_part}{figure_text}；"
        f"状态 {reliability.get('status') or paper.get('status')}。"
    )


def _paper_batch(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from agent.paper_processor import process_paper

    items = input_payload.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("items must be a non-empty list")
    if len(items) > 20:
        raise ValueError("paper batch supports at most 20 items")
    batch_root = _output_dir(job, "paper_batch")
    papers_root = batch_root / "papers"
    papers_root.mkdir(parents=True, exist_ok=True)

    mode = str(input_payload.get("mode") or "full")
    figure_label = input_payload.get("figure_label")
    requested_family = input_payload.get("requested_family")
    material_task = input_payload.get("material_task")
    extract_recipe = (
        input_payload.get("extract_recipe")
        if isinstance(input_payload.get("extract_recipe"), bool)
        else None
    )
    max_figures = _bounded_int(input_payload.get("max_figures"), 12, 1, 50)
    pdf_backend = str(input_payload.get("pdf_backend") or "pymupdf")
    max_workers = _bounded_int(input_payload.get("max_workers"), 1, 1, 4)
    panel_workers = _bounded_int(input_payload.get("panel_workers"), 1, 1, 4)

    results: list[dict[str, Any]] = []
    training_records: list[dict[str, Any]] = []
    processed_by_digest: dict[str, dict[str, Any]] = {}
    total = len(items)

    for index, item in enumerate(items, 1):
        display_name = f"paper_{index}.pdf"
        if not isinstance(item, dict):
            result = {
                "index": index,
                "display_name": display_name,
                "status": "error",
                "error": "invalid_item",
            }
            results.append(result)
            continue
        display_name = str(item.get("display_name") or f"paper_{index}.pdf")
        attachment = item.get("attachment_path")
        if not attachment:
            results.append({
                "index": index,
                "display_name": display_name,
                "status": "error",
                "error": "attachment_path_required",
            })
            continue
        try:
            source = _input_path(
                {"attachment_path": attachment},
                job,
                "attachment_path",
            )
            if source.suffix.lower() != ".pdf":
                raise ValueError("paper.batch only accepts PDF files")
            digest = sha256_file(source)
            reused = digest in processed_by_digest
            paper_dir = papers_root / digest[:16]
            if reused:
                original = processed_by_digest[digest]
                paper = original["paper"]
                status = original["status"]
                paper_dir = Path(original["paper_dir"])
                error_detail = original.get("error_detail") or "论文处理失败"
            else:
                set_job_progress(
                    str(job["job_id"]),
                    progress=min(0.95, 0.02 + 0.90 * (index - 1) / total),
                    checkpoint={
                        "stage": "paper_batch",
                        "detail": f"正在处理 {index}/{total}：{display_name}",
                        "file_index": index,
                        "files_total": total,
                    },
                    db_path=DB_PATH,
                )
                progress_file = paper_dir / "progress.json"
                stopped, thread, consume_progress = _watch_progress_file(
                    job,
                    progress_file,
                    start=0.02 + 0.90 * (index - 1) / total,
                    end=0.02 + 0.90 * index / total,
                )
                try:
                    raw = process_paper(
                        str(source),
                        output_dir=str(paper_dir),
                        mode=mode,
                        figure_label=figure_label,
                        requested_family=requested_family,
                        material_task=material_task,
                        max_figures=max_figures,
                        extract_recipe=extract_recipe,
                        pdf_backend=pdf_backend,
                        max_workers=max_workers,
                        panel_workers=panel_workers,
                        progress_file=str(progress_file),
                    )
                finally:
                    stopped.set()
                    thread.join(timeout=1.0)
                    consume_progress()
                status = str(raw.get("status") or "error")
                envelope_result = raw.get("result") if isinstance(raw.get("result"), dict) else {}
                paper = envelope_result if status != "error" else {
                    "schema_version": "materials-agent/paper/v1",
                    "paper_id": digest[:16],
                    "status": "error",
                    "source": {"path": str(source), "filename": display_name, "sha256": digest},
                    "metadata": {"title": source.stem, "pages": None},
                    "summary": {},
                    "document": {},
                    "figures": [],
                    "figure_catalog": [],
                    "recipe": None,
                    "reliability": {
                        "status": "error",
                        "stages": {},
                        "usable_for": [],
                        "not_usable_for": [],
                        "review_reasons": [str(raw.get("error") or "paper_processing_failed")],
                    },
                    "review_items": [],
                }
                processed_by_digest[digest] = {
                    "paper": paper,
                    "status": status,
                    "paper_dir": paper_dir,
                    "error_detail": (
                        str(raw.get("detail") or raw.get("error") or "论文处理失败")
                        if status == "error" else None
                    ),
                }
                error_detail = processed_by_digest[digest].get("error_detail")
            answer = _paper_batch_item_answer(paper) if status != "error" else str(
                error_detail or "论文处理失败"
            )
            paper_figures = [
                figure for figure in (paper.get("figures") or [])
                if isinstance(figure, dict)
            ]
            chart_families = sorted({
                str(figure.get("chart_family") or "").strip()
                for figure in paper_figures
                if str(figure.get("chart_family") or "").strip()
            })
            item_result = {
                "index": index,
                "display_name": display_name,
                "paper_id": paper.get("paper_id") or digest[:16],
                "status": status,
                "title": (paper.get("metadata") or {}).get("title"),
                "pages": (paper.get("metadata") or {}).get("pages"),
                "figures": len(paper.get("figure_catalog") or []),
                "analyzed_figures": len(paper.get("figures") or []),
                "curves": sum(
                    int(figure.get("n_curves") or 0)
                    for figure in paper.get("figures") or []
                ),
                "coordinate_spaces": sorted({
                    str(space)
                    for figure in paper.get("figures") or []
                    for space in (figure.get("coordinate_spaces") or [])
                    if space
                }),
                "reused": reused,
                "answer": answer,
                "result": {"answer": answer, "delivery": {
                    "pages": (paper.get("metadata") or {}).get("pages"),
                    "figures": len(paper.get("figure_catalog") or []),
                    "analyzed_figures": len(paper_figures),
                    "chart_family": " / ".join(chart_families) or None,
                    "n_curves": sum(
                        int(figure.get("n_curves") or 0)
                        for figure in paper_figures
                    ),
                    "coordinate_space": ", ".join(sorted({
                        str(space)
                        for figure in paper_figures
                        for space in (figure.get("coordinate_spaces") or [])
                        if space
                    })) or None,
                    "reliability_status": (paper.get("reliability") or {}).get("status"),
                    "figures_summary": [
                        {
                            "label": figure.get("label"),
                            "page": figure.get("page"),
                            "chart_family": figure.get("chart_family"),
                            "n_curves": figure.get("n_curves"),
                            "coordinate_spaces": figure.get("coordinate_spaces") or [],
                            "status": figure.get("status"),
                        }
                        for figure in paper_figures[:50]
                    ],
                }},
                "result_file": str(paper_dir / "paper.json") if (paper_dir / "paper.json").is_file() else None,
                "bundle_file": str(paper_dir / "paper_bundle.zip") if (paper_dir / "paper_bundle.zip").is_file() else None,
            }
            results.append(item_result)
            training_records.append({
                "schema_version": "materials-agent/paper-training-record/v1",
                "display_name": display_name,
                "paper_id": item_result["paper_id"],
                "paper_file": item_result["result_file"],
                "status": status,
                "title": item_result["title"],
                "pages": item_result["pages"],
                "figures": item_result["figures"],
                "analyzed_figures": item_result["analyzed_figures"],
                "curves": item_result["curves"],
                "coordinate_spaces": item_result["coordinate_spaces"],
                "reliability": paper.get("reliability"),
                "figures_summary": [
                    {
                        "label": figure.get("label"),
                        "page": figure.get("page"),
                        "chart_family": figure.get("chart_family"),
                        "n_curves": figure.get("n_curves"),
                        "coordinate_spaces": figure.get("coordinate_spaces"),
                        "status": figure.get("status"),
                    }
                    for figure in paper.get("figures") or []
                ],
            })
        except Exception as exc:
            results.append({
                "index": index,
                "display_name": display_name,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "answer": "论文处理失败。",
            })

    succeeded = sum(1 for item in results if item.get("status") == "ok")
    partial = sum(
        1 for item in results
        if item.get("status") in {"partial", "needs_review", "degraded"}
    )
    failed = sum(1 for item in results if item.get("status") == "error")
    if failed == len(results):
        batch_status = "error"
    elif partial or failed:
        batch_status = "partial"
    else:
        batch_status = "ok"

    summary_file = batch_root / "batch_summary.json"
    manifest_file = batch_root / "training_manifest.jsonl"
    bundle_file = batch_root / "paper_batch_bundle.zip"
    answer_lines = [
        f"论文批处理完成：共 {len(results)} 篇，成功 {succeeded} 篇，"
        f"部分完成/需复核 {partial} 篇，失败 {failed} 篇。"
    ]
    for item in results[:20]:
        answer_lines.append(
            f"- {item.get('display_name')}：{item.get('answer') or item.get('error') or '无摘要'}"
        )
    summary_payload = {
        "schema_version": "materials-agent/paper-batch/v1",
        "job_id": job["job_id"],
        "status": batch_status,
        "total": len(results),
        "succeeded": succeeded,
        "partial": partial,
        "failed": failed,
        "items": results,
        "summary_file": str(summary_file),
        "training_manifest_file": str(manifest_file),
        "bundle_file": str(bundle_file),
    }
    _atomic_json_file(summary_file, summary_payload)
    manifest_file.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in training_records),
        encoding="utf-8",
    )
    included = set()
    total_bytes = 0
    with zipfile.ZipFile(bundle_file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(batch_root.rglob("*")):
            if not path.is_file() or path.resolve() == bundle_file.resolve():
                continue
            if path.name.endswith(".tmp") or path.name.endswith(".zip"):
                continue
            if path.name in {"progress.json", "figure_workflow_progress.json"}:
                continue
            size = path.stat().st_size
            if total_bytes + size > 300 * 1024 * 1024:
                continue
            resolved = path.resolve()
            if resolved in included:
                continue
            included.add(resolved)
            total_bytes += size
            archive.write(resolved, arcname=str(resolved.relative_to(batch_root.resolve())))
    return _json_safe({
        "status": batch_status,
        "answer": "\n".join(answer_lines),
        "items": results,
        "total": len(results),
        "succeeded": succeeded,
        "partial": partial,
        "failed": failed,
        "review_required": bool(partial or failed),
        "summary_file": str(summary_file),
        "training_manifest_file": str(manifest_file),
        "bundle_file": str(bundle_file),
    })


def _run_script(
    arguments: list[str],
    *,
    timeout_seconds: int = 1800,
) -> dict[str, Any]:
    process = subprocess.run(
        [sys.executable, *arguments],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if process.returncode != 0:
        raise RuntimeError(
            (process.stderr or process.stdout or "worker subprocess failed")[-2000:]
        )
    return {
        "stdout": process.stdout[-4000:],
        "stderr": process.stderr[-1000:],
    }


def _document_manifest(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    data_root = ROOT / "data"
    batch_root = _operator_path(
        input_payload["batch_root"],
        roots=(data_root,),
        must_exist=True,
    )
    output = _operator_path(
        input_payload.get("output", batch_root / "batch_manifest.json"),
        roots=(data_root,),
    )
    result = _run_script([
        "scripts/build_document_batch_manifest.py",
        str(batch_root),
        "--output",
        str(output),
    ], timeout_seconds=get_job_policy("document.batch.manifest").timeout_seconds)
    manifest = json.loads(output.read_text())
    result.update({
        "manifest_file": str(output),
        "files": manifest.get("files"),
        "route_counts": manifest.get("route_counts"),
        "anomalies": len(manifest.get("anomalies", [])),
    })
    return result


def _document_ingest(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    batch_root = _operator_path(
        input_payload["batch_root"],
        roots=(ROOT / "data",),
        must_exist=True,
    )
    result = _run_script([
        "scripts/ingest_document_batch.py",
        str(batch_root),
    ], timeout_seconds=get_job_policy("document.batch.ingest").timeout_seconds)
    manifest = (
        ROOT
        / "data/literature/paper_batches"
        / batch_root.name
        / "ingestion_manifest.json"
    )
    payload = json.loads(manifest.read_text())
    result.update({
        "ingestion_manifest": str(manifest),
        "counts": payload.get("counts"),
    })
    return result


def _rebuild_bm25(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    result = _run_script(
        ["scripts/build_index.py"],
        timeout_seconds=get_job_policy("retrieval.index.build").timeout_seconds,
    )
    index = json.loads((ROOT / CONFIG["paths"]["index_file"]).read_text())
    result.update({
        "chunks": len(index.get("chunks", [])),
        "algorithm": index.get("algorithm"),
    })
    return result


def _rebuild_dense(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    output_path = _operator_path(
        input_payload.get(
            "semantic_index_dir",
            CONFIG["retrieval"]["semantic_index_dir"],
        ),
        roots=(ROOT / "data",),
    )
    output = str(output_path.relative_to(ROOT))
    result = _run_script([
        "scripts/build_semantic_index.py",
        "--output",
        output,
    ], timeout_seconds=get_job_policy("retrieval.semantic.build").timeout_seconds)
    metadata = json.loads((output_path / "metadata.json").read_text())
    result.update({
        "semantic_index_dir": output,
        "count": metadata.get("count"),
        "dimension": metadata.get("dimension"),
    })
    return result


def _quality_attribute(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    output = _operator_path(
        input_payload.get(
            "output",
            "eval/l1_failure_attribution_hold90.json",
        ),
        roots=(ROOT / "eval",),
    )
    allowed_inputs = (
        ROOT / "eval",
        *_matcurvs_input_roots(),
    )
    plottracer = _operator_path(
        input_payload["plottracer"], roots=allowed_inputs, must_exist=True
    )
    rescue = _operator_path(
        input_payload["rescue"], roots=allowed_inputs, must_exist=True
    )
    adaptive = _operator_path(
        input_payload["adaptive"], roots=allowed_inputs, must_exist=True
    )
    data_root = _operator_path(
        input_payload["data_root"], roots=allowed_inputs, must_exist=True
    )
    result = _run_script([
        "scripts/analyze_extraction_failures.py",
        "--plottracer",
        str(plottracer),
        "--rescue",
        str(rescue),
        "--adaptive",
        str(adaptive),
        "--data-root",
        str(data_root),
        "--output",
        str(output),
    ], timeout_seconds=get_job_policy("quality.attribute").timeout_seconds)
    payload = json.loads(output.read_text())
    result.update({
        "output": str(output),
        "failure_counts": payload.get("failure_counts"),
        "source_counts": payload.get("source_counts"),
    })
    return result


def _mine_mn_pseudo(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    allowed_inputs = _matcurvs_input_roots()
    batch_root = _operator_path(
        input_payload["batch_root"], roots=allowed_inputs, must_exist=True
    )
    output = _operator_path(
        input_payload["output"], roots=(ROOT / "data",)
    )
    arguments = [
        "scripts/mine_mn_pseudolabels.py",
        "--batch-root",
        str(batch_root),
        "--output",
        str(output),
        "--max-figures",
        str(_bounded_int(input_payload.get("max_figures"), 1, 1, 10)),
        "--count-model",
        str(input_payload.get("count_model", "qwen3-vl-4b")),
        "--max-pdfs",
        str(_bounded_int(input_payload.get("max_pdfs"), 20, 1, 100)),
        "--seed",
        str(input_payload.get("seed", 20261211)),
    ]
    if input_payload.get("all_pdfs"):
        arguments.append("--all-pdfs")
    else:
        arguments.extend(["--pdf-list", str(input_payload["pdf_list"])])
    result = _run_script(
        arguments,
        timeout_seconds=get_job_policy("pseudo.mn.mine").timeout_seconds,
    )
    manifest = output / "manifest.jsonl"
    rows = [
        json.loads(line)
        for line in manifest.read_text().splitlines()
        if line.strip()
    ] if manifest.is_file() else []
    result.update({
        "manifest_file": str(manifest),
        "panels": len(rows),
        "grades": {
            grade: sum(row.get("grade") == grade for row in rows)
            for grade in ("A_union", "B", "C")
        },
    })
    return result


def _finetune_foreground(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    training_root = ROOT / "training_runs"
    matcurvs_root = _matcurvs_root()
    output = _operator_path(
        input_payload["output"],
        roots=(training_root,),
    )
    init_checkpoint = _operator_path(
        input_payload["init_checkpoint"],
        roots=(training_root,),
        must_exist=True,
    )
    pseudo_manifest = _operator_path(
        input_payload["pseudo_manifest"],
        roots=(ROOT / "data",),
        must_exist=True,
    )
    data_root = _operator_path(
        input_payload.get(
            "data_root",
            _matcurvs_l1_root(),
        ),
        roots=_matcurvs_input_roots(),
        must_exist=True,
    )
    synthetic_dirs = input_payload.get("synthetic_dirs", [])
    if not isinstance(synthetic_dirs, list):
        raise ValueError("synthetic_dirs must be a list")
    resolved_synthetic = [
        _operator_path(
            value,
            roots=(matcurvs_root / "synthetic",),
            must_exist=True,
        )
        for value in synthetic_dirs[:8]
    ]
    arguments = [
        "scripts/train_l1_foreground.py",
        "--data-root",
        str(data_root),
        "--output",
        str(output),
        "--epochs",
        str(_bounded_int(input_payload.get("epochs"), 3, 1, 10)),
        "--batch-size",
        str(_bounded_int(input_payload.get("batch_size"), 2, 1, 8)),
        "--image-size",
        str(_bounded_int(input_payload.get("image_size"), 640, 320, 1024)),
        "--workers",
        str(_bounded_int(input_payload.get("workers"), 4, 0, 16)),
        "--centerline-width",
        str(_bounded_int(input_payload.get("centerline_width"), 64, 32, 256)),
        "--real-repeats",
        str(_bounded_int(input_payload.get("real_repeats"), 8, 1, 32)),
        "--lr",
        str(max(1e-6, min(1e-3, float(input_payload.get("lr", 2e-5))))),
        "--warmup-epochs",
        str(_bounded_int(input_payload.get("warmup_epochs"), 1, 0, 5)),
        "--patience",
        str(_bounded_int(input_payload.get("patience"), 2, 1, 10)),
        "--min-epochs",
        str(_bounded_int(input_payload.get("min_epochs"), 2, 1, 10)),
        "--init-checkpoint",
        str(init_checkpoint),
        "--pseudo-manifest",
        str(pseudo_manifest),
        "--pseudo-grades",
        str(input_payload.get("pseudo_grades", "A_union")),
        "--pseudo-repeats",
        str(_bounded_int(input_payload.get("pseudo_repeats"), 4, 1, 16)),
        "--seed",
        str(_bounded_int(input_payload.get("seed"), 42, 0, 2**31 - 1)),
    ]
    for synthetic_dir in resolved_synthetic:
        arguments.extend(["--synthetic-dir", str(synthetic_dir)])
    result = _run_script(
        arguments,
        timeout_seconds=get_job_policy("model.finetune").timeout_seconds,
    )
    metrics_file = output / "metrics.csv"
    best_checkpoint = output / "mask2foremer_l1_q12_d3_h256_best.pt"
    rows = []
    if metrics_file.is_file():
        import csv

        with metrics_file.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    result.update({
        "output_dir": str(output),
        "metrics_file": str(metrics_file) if metrics_file.is_file() else None,
        "best_checkpoint": (
            str(best_checkpoint) if best_checkpoint.is_file() else None
        ),
        "epochs_completed": len(rows),
        "last_metrics": rows[-1] if rows else None,
        "best_metrics": max(
            rows,
            key=lambda row: (
                float(row.get("val_oracle_lr05") or 0),
                float(row.get("iou") or 0),
            ),
        ) if rows else None,
    })
    return result


def _build_instance_dataset(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    output = _operator_path(
        input_payload["output"],
        roots=(ROOT / "data/model_datasets",),
    )
    data_root = _operator_path(
        input_payload.get(
            "data_root",
            _matcurvs_l1_root(),
        ),
        roots=_matcurvs_input_roots(),
        must_exist=True,
    )
    result = _run_script([
        "scripts/build_instance_dataset.py",
        "--data-root",
        str(data_root),
        "--output",
        str(output),
        "--seed",
        str(_bounded_int(input_payload.get("seed"), 42, 0, 2**31 - 1)),
    ], timeout_seconds=get_job_policy(
        "model.instance.dataset.build"
    ).timeout_seconds)
    report_file = output / "dataset_report.json"
    report = json.loads(report_file.read_text())
    result.update({
        "report_file": str(report_file),
        "summary": report.get("summary"),
        "paper_overlap": report.get("paper_overlap"),
        "gate": report.get("gate"),
    })
    return result


def _train_instance_embedding(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    training_root = ROOT / "training_runs"
    dataset_root = ROOT / "data/model_datasets"
    matcurvs_root = _matcurvs_root()
    output = _operator_path(
        input_payload["output"], roots=(training_root,)
    )
    init_checkpoint = _operator_path(
        input_payload["init_checkpoint"],
        roots=(training_root,),
        must_exist=True,
    )
    train_manifest = _operator_path(
        input_payload["train_manifest"],
        roots=(dataset_root,),
        must_exist=True,
    )
    val_manifest = _operator_path(
        input_payload["val_manifest"],
        roots=(dataset_root,),
        must_exist=True,
    )
    synthetic_dirs = input_payload.get("synthetic_dirs", [])
    if not isinstance(synthetic_dirs, list):
        raise ValueError("synthetic_dirs must be a list")
    resolved_synthetic = [
        _operator_path(
            value,
            roots=(matcurvs_root / "synthetic",),
            must_exist=True,
        )
        for value in synthetic_dirs[:8]
    ]
    foreground_mode = str(input_payload.get("foreground_mode", "query"))
    if foreground_mode not in {"query", "aux", "fused", "precision"}:
        raise ValueError("unsupported foreground_mode")
    arguments = [
        "scripts/train_l1_embedding.py",
        "--init-checkpoint",
        str(init_checkpoint),
        "--output",
        str(output),
        "--train-manifest",
        str(train_manifest),
        "--val-manifest",
        str(val_manifest),
        "--epochs",
        str(_bounded_int(input_payload.get("epochs"), 10, 1, 20)),
        "--patience",
        str(_bounded_int(input_payload.get("patience"), 3, 1, 10)),
        "--min-epochs",
        str(_bounded_int(input_payload.get("min_epochs"), 4, 1, 20)),
        "--batch-size",
        str(_bounded_int(input_payload.get("batch_size"), 2, 1, 8)),
        "--image-size",
        str(_bounded_int(input_payload.get("image_size"), 640, 320, 1024)),
        "--workers",
        str(_bounded_int(input_payload.get("workers"), 4, 0, 16)),
        "--real-repeats",
        str(_bounded_int(input_payload.get("real_repeats"), 4, 1, 32)),
        "--embedding-dim",
        str(_bounded_int(input_payload.get("embedding_dim"), 16, 4, 64)),
        "--embedding-weight",
        str(max(0.01, min(5.0, float(input_payload.get("embedding_weight", 0.5))))),
        "--centerline-weight",
        str(max(0.01, min(5.0, float(input_payload.get("centerline_weight", 0.5))))),
        "--margin",
        str(max(0.1, min(10.0, float(input_payload.get("margin", 1.5))))),
        "--val-threshold",
        str(max(0.05, min(0.95, float(input_payload.get("val_threshold", 0.7))))),
        "--foreground-mode",
        foreground_mode,
        "--aux-weight",
        str(max(0.0, min(1.0, float(input_payload.get("aux_weight", 0.1))))),
        "--precision-weight",
        str(max(0.0, min(5.0, float(input_payload.get("precision_weight", 0.0))))),
        "--precision-alpha",
        str(max(0.05, min(0.95, float(input_payload.get("precision_alpha", 0.7))))),
        "--precision-beta",
        str(max(0.05, min(0.95, float(input_payload.get("precision_beta", 0.3))))),
        "--lr",
        str(max(1e-6, min(1e-3, float(input_payload.get("lr", 2e-5))))),
        "--synthetic-limit",
        str(_bounded_int(input_payload.get("synthetic_limit"), 500, 0, 5000)),
        "--seed",
        str(_bounded_int(input_payload.get("seed"), 42, 0, 2**31 - 1)),
    ]
    if input_payload.get("independent_decoder", True):
        arguments.append("--independent-decoder")
    if input_payload.get("precision_decoder", False):
        arguments.append("--precision-decoder")
    if input_payload.get("precision_only", False):
        arguments.append("--precision-only")
    for extra_manifest in input_payload.get("extra_train_manifests", []):
        extra = _operator_path(
            extra_manifest,
            roots=(dataset_root,),
            must_exist=True,
        )
        arguments.extend(["--extra-train-manifest", str(extra)])
    if input_payload.get("freeze_base", True):
        arguments.append("--freeze-base")
    for synthetic_dir in resolved_synthetic:
        arguments.extend(["--synthetic-dir", str(synthetic_dir)])
    result = _run_script(
        arguments,
        timeout_seconds=get_job_policy(
            "model.instance.embedding.train"
        ).timeout_seconds,
    )
    metrics_file = output / "metrics.csv"
    best_checkpoint = output / "embedding_best.pt"
    rows = []
    if metrics_file.is_file():
        import csv

        with metrics_file.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    result.update({
        "output_dir": str(output),
        "metrics_file": str(metrics_file),
        "best_checkpoint": str(best_checkpoint),
        "epochs_completed": len(rows),
        "best_metrics": max(
            rows,
            key=lambda row: (
                float(row.get("val_embedding_lr05") or 0),
                float(row.get("val_embedding_purity") or 0),
            ),
        ) if rows else None,
    })
    return result


def _evaluate_instance_checkpoint(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    checkpoint = _operator_path(
        input_payload["checkpoint"],
        roots=(ROOT / "training_runs",),
        must_exist=True,
    )
    manifest = _operator_path(
        input_payload["manifest"],
        roots=(ROOT / "data/model_datasets",),
        must_exist=True,
    )
    output = _operator_path(
        input_payload.get(
            "output", f"eval/model_evals/{job['job_id']}.json"
        ),
        roots=(ROOT / "eval/model_evals",),
    )
    foreground_mode = str(input_payload.get("foreground_mode", "query"))
    if foreground_mode not in {"query", "aux", "fused", "precision"}:
        raise ValueError("unsupported foreground_mode")
    result = _run_script([
        "scripts/evaluate_instance_checkpoint.py",
        "--checkpoint",
        str(checkpoint),
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        "--threshold",
        str(max(0.05, min(0.95, float(input_payload.get("threshold", 0.5))))),
        "--foreground-mode",
        foreground_mode,
        "--image-size",
        str(_bounded_int(input_payload.get("image_size"), 640, 320, 1024)),
    ], timeout_seconds=get_job_policy("model.instance.evaluate").timeout_seconds)
    payload = json.loads(output.read_text())
    result.update({
        "output_file": str(output),
        "metrics": payload.get("metrics"),
        "threshold": payload.get("threshold"),
        "foreground_mode": payload.get("foreground_mode"),
    })
    return result


def _build_union_dataset(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    pseudo_manifest = _operator_path(
        input_payload["pseudo_manifest"],
        roots=(ROOT / "data/pseudo_labels",),
        must_exist=True,
    )
    output = _operator_path(
        input_payload["output"],
        roots=(ROOT / "data/model_datasets",),
    )
    result = _run_script([
        "scripts/build_union_dataset.py",
        "--pseudo-manifest",
        str(pseudo_manifest),
        "--output",
        str(output),
        "--grades",
        str(input_payload.get("grades", "A_union")),
    ], timeout_seconds=get_job_policy("model.union.dataset.build").timeout_seconds)
    report_file = output / "dataset_report.json"
    report = json.loads(report_file.read_text())
    result.update({
        "report_file": str(report_file),
        "manifest_file": str(output / "train_manifest.json"),
        "panels": report.get("panels"),
        "curves": report.get("curves"),
        "curve_distribution": report.get("curve_distribution"),
        "rejects": report.get("rejects"),
    })
    return result


def _build_instance_review_queue(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    manifest = _operator_path(
        input_payload["manifest"],
        roots=(ROOT / "data/model_datasets",),
        must_exist=True,
    )
    output = _operator_path(
        input_payload.get(
            "output",
            f"data/annotation_queues/{job['job_id']}",
        ),
        roots=(ROOT / "data/annotation_queues",),
    )
    result = _run_script([
        "scripts/build_instance_review_queue.py",
        "--manifest",
        str(manifest),
        "--output",
        str(output),
        "--limit",
        str(_bounded_int(input_payload.get("limit"), 50, 1, 200)),
    ], timeout_seconds=get_job_policy(
        "model.instance.review_queue.build"
    ).timeout_seconds)
    result.update({
        "queue_file": str(output / "queue.json"),
        "preview_dir": str(output / "previews"),
    })
    return result


def _train_instance_auxiliary(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    dataset_root = ROOT / "data/model_datasets"
    training_root = ROOT / "training_runs"
    synthetic_root = _matcurvs_root() / "synthetic"
    train_manifest = _operator_path(
        input_payload["train_manifest"],
        roots=(dataset_root,),
        must_exist=True,
    )
    val_manifest = _operator_path(
        input_payload["val_manifest"],
        roots=(dataset_root,),
        must_exist=True,
    )
    init_checkpoint = _operator_path(
        input_payload["init_checkpoint"],
        roots=(training_root,),
        must_exist=True,
    )
    output = _operator_path(
        input_payload.get(
            "output",
            f"training_runs/instance_aux_{job['job_id']}",
        ),
        roots=(training_root,),
    )
    stage = str(input_payload.get("stage", "joint"))
    architecture = str(input_payload.get("model_architecture", "highres"))
    if stage not in {"joint", "centerline", "query"}:
        raise ValueError("unsupported instance auxiliary stage")
    if architecture not in {"highres", "embedding"}:
        raise ValueError("unsupported model architecture")
    arguments = [
        "scripts/train_instance_aux.py",
        "--train-manifest",
        str(train_manifest),
        "--val-manifest",
        str(val_manifest),
        "--init-checkpoint",
        str(init_checkpoint),
        "--output",
        str(output),
        "--stage",
        stage,
        "--model-architecture",
        architecture,
        "--epochs",
        str(_bounded_int(input_payload.get("epochs"), 3, 1, 20)),
        "--batch-size",
        str(_bounded_int(input_payload.get("batch_size"), 2, 1, 8)),
        "--image-size",
        str(_bounded_int(input_payload.get("image_size"), 640, 320, 1024)),
        "--workers",
        str(_bounded_int(input_payload.get("workers"), 4, 0, 16)),
        "--real-repeats",
        str(_bounded_int(input_payload.get("real_repeats"), 6, 1, 32)),
        "--synthetic-limit",
        str(_bounded_int(input_payload.get("synthetic_limit"), 1000, 0, 10000)),
        "--lr",
        str(max(1e-7, min(1e-3, float(input_payload.get("lr", 5e-6))))),
        "--centerline-weight",
        str(max(0.0, min(2.0, float(input_payload.get(
            "centerline_weight", 0.2
        ))))),
        "--seed",
        str(_bounded_int(input_payload.get("seed"), 42, 0, 2**31 - 1)),
    ]
    for value in input_payload.get("synthetic_dirs", [])[:16]:
        synthetic = _operator_path(
            value,
            roots=(synthetic_root,),
            must_exist=True,
        )
        arguments.extend(["--synthetic-dir", str(synthetic)])
    for value in input_payload.get("aux_manifests", [])[:16]:
        manifest = _operator_path(
            value,
            roots=(dataset_root,),
            must_exist=True,
        )
        arguments.extend(["--aux-manifest", str(manifest)])
    result = _run_script(
        arguments,
        timeout_seconds=get_job_policy(
            "model.instance.auxiliary.train"
        ).timeout_seconds,
    )
    metrics_file = output / "metrics.csv"
    rows = []
    if metrics_file.is_file():
        import csv

        with metrics_file.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    result.update({
        "output_dir": str(output),
        "metrics_file": str(metrics_file),
        "best_checkpoint": str(output / "instance_aux_best.pt"),
        "epochs_completed": len(rows),
        "best_metrics": max(
            rows,
            key=lambda row: (
                float(row.get("val_centerline_f1") or 0)
                if stage == "centerline"
                else float(row.get("val_instance_lr05") or 0)
            ),
        ) if rows else None,
    })
    return result


def _train_candidate_router(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    eval_root = ROOT / "eval"

    def eval_file(key: str, required: bool = False) -> Path | None:
        value = input_payload.get(key)
        if value is None:
            if required:
                raise ValueError(f"{key} is required")
            return None
        return _operator_path(
            value,
            roots=(eval_root,),
            must_exist=True,
        )

    arguments = ["scripts/train_candidate_router.py"]
    for prefix in ("train", "eval"):
        for key in (
            "plottracer",
            "axis_rescue",
            "adaptive",
            "centerline",
            "instance",
        ):
            argument = f"--{prefix}-{key.replace('_', '-')}"
            required = (
                prefix == "train"
                and key in {"plottracer", "adaptive", "centerline"}
            )
            path = eval_file(f"{prefix}_{key}", required)
            if path is not None:
                arguments.extend([argument, str(path)])
    output = _operator_path(
        input_payload.get(
            "output",
            f"eval/model_evals/candidate_router_{job['job_id']}.json",
        ),
        roots=(ROOT / "eval/model_evals",),
    )
    arguments.extend(["--output", str(output)])
    result = _run_script(
        arguments,
        timeout_seconds=get_job_policy(
            "model.candidate.router.train"
        ).timeout_seconds,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    result.update({
        "output_file": str(output),
        "router_metrics": payload.get("router", {}).get("metrics"),
        "production_metrics": payload.get("production", {}).get("metrics"),
        "gain_over_production": payload.get("gain_over_production"),
        "promotion_gate": payload.get("promotion_gate"),
    })
    return result


def _agent_prompt(
    agent: Any,
    input_payload: dict[str, Any],
    job: dict[str, Any],
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    question = str(input_payload.get("message") or "").strip()
    attachment_path = input_payload.get("attachment_path")
    answer_mode = str(input_payload.get("answer_mode") or "auto")
    if answer_mode not in {"auto", "deterministic", "knowledge"}:
        raise ValueError("answer_mode must be auto, deterministic, or knowledge")
    if not question and not attachment_path:
        raise ValueError("message or attachment_path is required")

    history = input_payload.get("conversation") or []
    if not isinstance(history, list):
        raise ValueError("conversation must be a list")
    base_question = question or "请分析上传的附件，并说明结果、坐标空间和可靠性。"
    governed_context = govern_conversation(
        base_question,
        history,
        max_history_turns=8,
        max_chars=6400,
        max_turn_chars=1200,
    )
    checkpoint_state = verify_context_checkpoint(
        governed_context,
        job.get("checkpoint_json")
        if isinstance(job.get("checkpoint_json"), dict)
        else None,
    )
    if governed_context.get("requires_review"):
        conflicts = governed_context.get("conflicts") or []
        rendered_conflicts = []
        for conflict in conflicts:
            attribute = str(conflict.get("attribute") or "unknown")
            values = [
                str(candidate.get("value") or "")
                for candidate in (conflict.get("candidates") or [])
                if isinstance(candidate, dict) and candidate.get("value")
            ]
            rendered_conflicts.append(
                f"{attribute}: {' vs '.join(values)}"
            )
        return _json_safe({
            "status": "needs_review",
            "answer": (
                "检测到多轮上下文约束冲突，本次不执行工具或模型。"
                "请明确要采用的约束后再提交："
                + "；".join(rendered_conflicts)
            ),
            "review_required": True,
            "warnings": ["context_constraint_conflict"],
            "evidence": [],
            "conflicts": conflicts,
            "context_governance": {
                **governed_context["summary"],
                "checkpoint_status": checkpoint_state["status"],
                "resumed_from_checkpoint": checkpoint_state["resumed"],
            },
        })
    prompt = render_context_prompt(base_question, governed_context)
    memory_project_id = input_payload.get("project_id")
    if memory_project_id is None:
        memory_project_id = job.get("project_id")
    memory_context = load_memory_context(
        base_question,
        user_id=str(job.get("user_id") or ""),
        session_id=str(job.get("session_id") or ""),
        project_id=memory_project_id,
    )
    if memory_context.prompt:
        prompt = merge_memory_context_prompt(prompt, memory_context.prompt)
    if attachment_path:
        source = _input_path(
            {"attachment_path": attachment_path},
            job,
            "attachment_path",
        )
        prompt += f"\n附件路径：{source}"

    context_checkpoint_value = context_checkpoint(governed_context)
    if progress_callback is None and job.get("operation") == "agent.chat":
        progress_callback = _job_progress_callback(
            job,
            base_checkpoint={"context_governance": context_checkpoint_value},
        )
    run_kwargs = {
        "context": _task_context(job),
        "answer_mode": answer_mode,
    }
    if "progress_callback" in inspect.signature(agent.run).parameters:
        run_kwargs["progress_callback"] = progress_callback
    finish_answer_delta: Callable[[], None] | None = None
    if (
        job.get("operation") == "agent.chat"
        and "answer_delta_callback" in inspect.signature(agent.run).parameters
    ):
        answer_delta_callback, finish_answer_delta = (
            _job_answer_delta_callback(job)
        )
        run_kwargs["answer_delta_callback"] = answer_delta_callback
    try:
        result = _compact_agent_result(
            agent.run(
                prompt,
                **run_kwargs,
            )
        )
    finally:
        if finish_answer_delta is not None:
            finish_answer_delta()
    result.update(_evidence_outcome(result))
    if memory_context.status != "disabled":
        result["memory_integration"] = memory_context.audit
        memory_warnings = list(result.get("warnings") or [])
        if memory_context.status == "degraded":
            if "memory_context_degraded" not in memory_warnings:
                memory_warnings.append("memory_context_degraded")
        elif memory_context.audit.get("contains_contested"):
            if "memory_context_contains_contested" not in memory_warnings:
                memory_warnings.append("memory_context_contains_contested")
        if memory_warnings:
            result["warnings"] = memory_warnings
    result["context_governance"] = {
        **governed_context["summary"],
        "checkpoint_status": checkpoint_state["status"],
        "resumed_from_checkpoint": checkpoint_state["resumed"],
    }
    if result["status"] == "error":
        details = "; ".join(
            f"{item.get('tool') or 'unknown'}: {item.get('error') or 'tool error'}"
            for item in result.get("errors", [])[:4]
        )
        result["error"] = f"tool_evidence_failed: {details}"[:2000]
        result["error_class"] = "internal"
    return _json_safe(result)


def _agent_chat(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    from agent.core import MaterialsAgent
    from agent.tool_registry import register_all

    agent = MaterialsAgent()
    register_all(agent)
    return _agent_prompt(agent, input_payload, job)


def _atomic_json_file(path: Path, payload: dict[str, Any]) -> None:
    """Write runtime state without exposing a half-written JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _batch_input_digest(
    job: dict[str, Any],
    attachment_path: str | None,
) -> str | None:
    if not attachment_path:
        return None
    try:
        path = _input_path(
            {"attachment_path": attachment_path},
            job,
            "attachment_path",
        )
        return sha256_file(path)
    except Exception:
        return None


def _previous_batch_index(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Load completed-item state from an owned previous batch job."""
    resume_from = str(input_payload.get("resume_from_job_id") or "").strip()
    if not resume_from:
        return {}, None
    previous_job = get_job(
        resume_from,
        db_path=DB_PATH,
        include_result=False,
    )
    if (
        previous_job is None
        or str(previous_job.get("user_id")) != str(job.get("user_id"))
        or previous_job.get("operation") != "agent.batch"
    ):
        raise ValueError("resume_from_job_id is not an accessible batch job")
    previous_root = _output_dir(previous_job, "batch_delivery")
    state_path = previous_root / "batch_state.json"
    summary_path = previous_root / "batch_summary.json"
    payload: dict[str, Any] = {}
    if state_path.is_file():
        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
    if not payload and summary_path.is_file():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
    previous_items = payload.get("items") if isinstance(payload, dict) else []
    index: dict[str, dict[str, Any]] = {}
    if isinstance(previous_items, list):
        for item in previous_items:
            if not isinstance(item, dict):
                continue
            fingerprint = _batch_item_fingerprint(
                display_name=str(item.get("display_name") or ""),
                input_sha256=item.get("input_sha256"),
                message=str(input_payload.get("message") or ""),
                answer_mode=str(
                    input_payload.get("answer_mode") or "deterministic"
                ),
            )
            if fingerprint:
                index[fingerprint] = item
    return index, resume_from


def _batch_item_fingerprint(
    *,
    display_name: str,
    input_sha256: str | None,
    message: str,
    answer_mode: str,
) -> str | None:
    if not input_sha256:
        return None
    value = json.dumps(
        {
            "display_name": display_name,
            "input_sha256": str(input_sha256),
            "message": message,
            "answer_mode": answer_mode,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _agent_batch(
    input_payload: dict[str, Any],
    job: dict[str, Any],
    *,
    agent: Any | None = None,
) -> dict[str, Any]:
    from agent.core import MaterialsAgent
    from agent.tool_registry import register_all

    items = input_payload.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("items must be a non-empty list")
    if len(items) > 20:
        raise ValueError("batch supports at most 20 items")
    if agent is None:
        agent = MaterialsAgent()
        register_all(agent)
    batch_root = _output_dir(job, "batch_delivery")
    previous_index, resumed_from_job_id = _previous_batch_index(
        input_payload,
        job,
    )
    state_path = batch_root / "batch_state.json"
    state_items: list[dict[str, Any]] = []
    state_created_at = datetime.now(timezone.utc).isoformat()

    def _persist_batch_state(status_value: str = "running") -> None:
        _atomic_json_file(state_path, {
            "schema_version": "materials-agent/batch-state/v1",
            "job_id": job["job_id"],
            "status": status_value,
            "resumed_from_job_id": resumed_from_job_id,
            "message": input_payload.get("message", ""),
            "answer_mode": input_payload.get(
                "answer_mode",
                "deterministic",
            ),
            "created_at": state_created_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "items": state_items,
        })

    results = []
    trace_ids = []
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict):
            invalid = {
                "index": index,
                "status": "error",
                "error": "invalid_item",
                "error_code": "invalid_item",
                "display_name": f"item_{index}",
                "attachment_path": None,
                "input_sha256": None,
                "reused": False,
                "attempts": 0,
            }
            results.append(invalid)
            state_items.append({
                **invalid,
                "result_file": None,
                "trace_id": None,
            })
            _persist_batch_state()
            continue
        display_name = str(item.get("display_name") or f"item_{index}")
        attachment_path = item.get("attachment_path")
        attachment_sha256 = _batch_input_digest(job, attachment_path)
        fingerprint = _batch_item_fingerprint(
            display_name=display_name,
            input_sha256=attachment_sha256,
            message=str(input_payload.get("message") or ""),
            answer_mode=str(
                input_payload.get("answer_mode") or "deterministic"
            ),
        )
        previous_item = previous_index.get(fingerprint) if fingerprint else None
        reused_result = None
        if (
            isinstance(previous_item, dict)
            and previous_item.get("status") == "ok"
            and previous_item.get("result_file")
        ):
            previous_file = Path(str(previous_item["result_file"]))
            if previous_file.is_file():
                try:
                    previous_document = json.loads(
                        previous_file.read_text(encoding="utf-8")
                    )
                    candidate = previous_document.get("result")
                    if (
                        isinstance(candidate, dict)
                        and str(candidate.get("status") or "ok") == "ok"
                    ):
                        reused_result = candidate
                except (OSError, json.JSONDecodeError, AttributeError):
                    reused_result = None
        set_job_progress(
            str(job["job_id"]),
            progress=0.05 + 0.85 * ((index - 1) / len(items)),
            checkpoint={
                "stage": "batch_item",
                "detail": (
                    f"复用已完成项 {display_name}"
                    if reused_result is not None
                    else f"正在处理 {display_name}"
                ),
                "item_index": index,
                "items_total": len(items),
            },
            db_path=DB_PATH,
        )
        try:
            if reused_result is not None:
                result = reused_result
                reused = True
            else:
                item_input = {
                    "message": input_payload.get("message", ""),
                    "attachment_path": attachment_path,
                    "conversation": [],
                    "answer_mode": input_payload.get(
                        "answer_mode",
                        "deterministic",
                    ),
                }
                if input_payload.get("project_id") is not None:
                    item_input["project_id"] = input_payload.get("project_id")
                result = _agent_prompt(agent, item_input, job)
                reused = False
            if result.get("trace_id"):
                trace_ids.append(result["trace_id"])
            item_status = str(result.get("status") or "ok")
            if item_status == "error":
                item_status = "error"
                item_error_code = "tool_evidence_failed"
                item_error = result.get("error") or "tool evidence failed"
            elif item_status == "degraded":
                item_status = "degraded"
                item_error_code = None
                item_error = None
            else:
                item_status = "ok"
                item_error_code = None
                item_error = None
            item_result = {
                "index": index,
                "display_name": display_name,
                "attachment_path": attachment_path,
                "input_sha256": attachment_sha256,
                "status": item_status,
                "error_code": item_error_code,
                "error": item_error,
                "reused": reused,
                "attempts": 0 if reused else 1,
                "result": result,
            }
            results.append(item_result)
        except Exception as exc:
            item_result = {
                "index": index,
                "display_name": display_name,
                "attachment_path": attachment_path,
                "input_sha256": attachment_sha256,
                "status": "error",
                "error_code": type(exc).__name__,
                "error": str(exc)[:2000],
                "reused": False,
                "attempts": 1,
            }
            results.append(item_result)
        state_items.append({
            key: item_result.get(key)
            for key in (
                "index",
                "display_name",
                "attachment_path",
                "input_sha256",
                "status",
                "error_code",
                "error",
                "reused",
                "attempts",
            )
        } | {
            "result_file": None,
            "trace_id": (
                item_result.get("result", {}).get("trace_id")
                if isinstance(item_result.get("result"), dict)
                else None
            ),
        })
        _persist_batch_state()
        set_job_progress(
            str(job["job_id"]),
            progress=0.05 + 0.85 * (index / len(items)),
            checkpoint={
                "stage": "batch_item_completed",
                "detail": f"已完成 {display_name}",
                "item_index": index,
                "items_total": len(items),
            },
            db_path=DB_PATH,
        )
    reused_items = sum(bool(item.get("reused")) for item in results)
    executed_items = len(results) - reused_items
    succeeded = sum(item["status"] == "ok" for item in results)
    degraded = sum(item["status"] == "degraded" for item in results)
    failed = sum(item["status"] == "error" for item in results)
    lines = [
        f"批量分析完成：{succeeded}/{len(results)} 成功，"
        f"{degraded} 个降级，{failed} 个失败。"
    ]
    for item in results:
        if item["status"] == "ok":
            answer = str(
                item["result"].get("answer") or ""
            ).strip().splitlines()
            summary = answer[0] if answer else "已完成"
            lines.append(f"- {item['display_name']}：{summary}")
        elif item["status"] == "degraded":
            answer = str(
                item["result"].get("answer") or ""
            ).strip().splitlines()
            summary = answer[0] if answer else "已完成，但需要复核"
            lines.append(
                f"- {item['display_name']}：降级/需复核；{summary}"
            )
        else:
            lines.append(
                f"- {item['display_name']}：失败 {item.get('error_code')}"
            )
    batch_status = (
        "error"
        if succeeded == 0 and degraded == 0
        else "degraded"
        if degraded or failed
        else "ok"
    )
    training_records = []
    item_result_files = []
    raw_output_files = []
    for item in results:
        full_result = item.get("result") if isinstance(item.get("result"), dict) else {}
        stem = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            str(item.get("display_name") or f"item_{item['index']}"),
        )[:80]
        result_file = batch_root / f"{item['index']:02d}_{stem}.json"
        item_document = {
            "schema_version": "materials-agent/batch-item/v1",
            "job_id": job["job_id"],
            "display_name": item.get("display_name"),
            "attachment_path": item.get("attachment_path"),
            "status": item.get("status"),
            "result": full_result,
        }
        result_file.write_text(
            json.dumps(item_document, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        item["result_file"] = str(result_file)
        state_item = next(
            (
                value
                for value in state_items
                if int(value.get("index") or 0) == int(item["index"])
            ),
            None,
        )
        if state_item is not None:
            state_item["result_file"] = str(result_file)
            state_item["status"] = item.get("status")
            state_item["updated_at"] = datetime.now(timezone.utc).isoformat()
        item_result_files.append(result_file)
        training_record = _batch_training_record(
            item,
            full_result,
            job_id=str(job["job_id"]),
        )
        training_records.append(training_record)
        raw_output_files.extend(
            path
            for path in _output_candidates(full_result)
            if path.is_file()
            and path.stat().st_size <= 30 * 1024 * 1024
        )
        item["result"] = {
            key: full_result.get(key)
            for key in (
                "status",
                "outcome_class",
                "review_required",
                "answer",
                "evidence_summary",
                "knowledge_expansion",
                "trace_id",
            )
            if key in full_result
        }
        item["result"]["delivery"] = training_record.get("analysis")

    summary_path = batch_root / "batch_summary.json"
    manifest_path = batch_root / "training_manifest.jsonl"
    bundle_path = batch_root / "batch_delivery.zip"
    summary_payload = {
        "schema_version": "materials-agent/batch-summary/v1",
        "job_id": job["job_id"],
        "status": batch_status,
        "resumed_from_job_id": resumed_from_job_id,
        "reused_items": reused_items,
        "executed_items": executed_items,
        "succeeded": succeeded,
        "degraded": degraded,
        "failed": failed,
        "items": results,
        "state_file": str(state_path),
        "training_manifest_file": str(manifest_path),
        "bundle_file": str(bundle_path),
    }
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in training_records
        ),
        encoding="utf-8",
    )
    _persist_batch_state(batch_status)
    final_state = json.loads(state_path.read_text(encoding="utf-8"))
    final_state.update({
        "summary_file": str(summary_path),
        "training_manifest_file": str(manifest_path),
        "bundle_file": str(bundle_path),
        "succeeded": succeeded,
        "degraded": degraded,
        "failed": failed,
        "reused_items": reused_items,
        "executed_items": executed_items,
    })
    _atomic_json_file(state_path, final_state)
    included = set()
    archive_names = set()
    archive_bytes = 0
    with zipfile.ZipFile(
        bundle_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in [
            summary_path,
            manifest_path,
            state_path,
            *item_result_files,
            *raw_output_files,
        ]:
            resolved = path.resolve()
            if resolved in included or not resolved.is_file():
                continue
            size = resolved.stat().st_size
            if archive_bytes + size > 300 * 1024 * 1024:
                continue
            included.add(resolved)
            archive_bytes += size
            try:
                arcname = resolved.relative_to(batch_root.resolve())
            except ValueError:
                arcname = (
                    Path("outputs")
                    / resolved.parent.name
                    / resolved.name
                )
            if str(arcname) in archive_names:
                arcname = arcname.with_name(
                    f"{arcname.stem}_{len(archive_names)}{arcname.suffix}"
                )
            archive_names.add(str(arcname))
            archive.write(resolved, arcname=str(arcname))

    return {
        "status": batch_status,
        "outcome_class": (
            "success"
            if batch_status == "ok"
            else "degraded"
            if batch_status == "degraded"
            else "internal_failure"
        ),
        "review_required": bool(degraded),
        "answer": "\n".join(lines),
        "items": results,
        "resumed_from_job_id": resumed_from_job_id,
        "reused_items": reused_items,
        "executed_items": executed_items,
        "succeeded": succeeded,
        "degraded": degraded,
        "failed": failed,
        "trace_ids": trace_ids,
        "state_file": str(state_path),
        "summary_file": str(summary_path),
        "training_manifest_file": str(manifest_path),
        "bundle_file": str(bundle_path),
        "compact_output": True,
    }


def _batch_training_record(
    item: dict[str, Any],
    full_result: dict[str, Any],
    *,
    job_id: str,
) -> dict[str, Any]:
    """Keep one compact, provenance-aware record per batch input."""
    evidence = full_result.get("evidence") or []
    first_data = {}
    first_envelope = {}
    for evidence_item in evidence:
        envelope = evidence_item.get("result") or {}
        if not isinstance(envelope, dict):
            continue
        data = envelope.get("result")
        if isinstance(data, dict):
            first_envelope = envelope
            first_data = data
            break
    chart_analysis = first_data.get("chart_analysis") or {}
    readiness = (
        first_data.get("research_readiness")
        or chart_analysis.get("research_readiness")
        or {}
    )
    from agent.research_readiness import summarize_readiness

    readiness_summary = summarize_readiness(first_data)
    if readiness_summary is None and isinstance(readiness, dict) and readiness:
        readiness_summary = {
            "level": readiness.get("level"),
            "label": readiness.get("label"),
            "count": 1,
            "levels": (
                {readiness.get("level"): 1}
                if readiness.get("level") else {}
            ),
            "issues": [
                item.get("code")
                for item in (readiness.get("issues") or [])
                if isinstance(item, dict) and item.get("code")
            ],
            "next_actions": list(readiness.get("next_actions") or [])[:3],
        }
    curves = [
        {
            "label": curve.get("label"),
            "coordinate_space": curve.get("coordinate_space"),
            "stats": curve.get("stats"),
        }
        for curve in first_data.get("curves") or []
        if isinstance(curve, dict)
    ]
    figure_summary = []
    for figure in first_data.get("figures") or []:
        if not isinstance(figure, dict):
            continue
        figure_summary.append({
            "label": figure.get("figure_label") or figure.get("label"),
            "page": figure.get("page"),
            "status": figure.get("status"),
            "panels": figure.get("panels_extracted")
            or len(figure.get("panels") or []),
        })
    return {
        "schema_version": "materials-agent/training-record/v1",
        "job_id": job_id,
        "display_name": item.get("display_name"),
        "attachment_path": item.get("attachment_path"),
        "status": item.get("status"),
        "outcome_class": full_result.get("outcome_class"),
        "review_required": bool(full_result.get("review_required")),
        "trace_id": full_result.get("trace_id"),
        "analysis": {
            "tool": evidence[0].get("tool") if evidence else None,
            "source": first_envelope.get("source"),
            "chart_family": chart_analysis.get("chart_family"),
            "n_curves": first_data.get("n_curves"),
            "coordinate_space": first_data.get("coordinate_space")
            or (first_data.get("calibration") or {}).get(
                "coordinate_space"
            ),
            "curves": curves[:50],
            "figures": figure_summary[:50],
            "rietveld_refinement": first_data.get("rietveld_refinement"),
            "extraction_file": first_data.get("extraction_file"),
            "confidence": first_envelope.get("confidence"),
            "research_readiness": readiness_summary,
        },
        "summary": str(full_result.get("answer") or "")[:1200],
    }


def _tool_run(
    input_payload: dict[str, Any],
    job: dict[str, Any],
) -> dict[str, Any]:
    """Run one registered MCP tool from the dynamic Tool Lab."""
    from agent.tool_contracts import (
        normalize_tool_result,
        requires_explicit_confirmation,
    )
    from agent.tool_registry import load_callable_tools, load_tool_contracts

    tool_name = str(input_payload.get("tool_name") or "").strip()
    arguments = input_payload.get("arguments") or {}
    if not tool_name:
        raise ValueError("tool_name is required")
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    tools = load_callable_tools()
    tool = tools.get(tool_name)
    if tool is None:
        raise ValueError(f"unknown tool: {tool_name}")
    contract = load_tool_contracts().get(tool_name)
    if contract is None:
        envelope = normalize_tool_result(
            tool_name,
            {
                "status": "error",
                "error_code": "tool_contract_missing",
                "error_class": "input_invalid",
                "retryable": False,
                "error": "工具缺少受治理的 Registry Contract，拒绝执行。",
                "review_required": True,
                "result": {
                    "status": "needs_review",
                    "reason_codes": ["tool_contract_missing"],
                },
            },
        ).model_dump()
        return _json_safe(_compact_tool_result(envelope))
    if (
        requires_explicit_confirmation(contract)
        and input_payload.get("confirmed") is not True
    ):
        envelope = normalize_tool_result(
            tool_name,
            {
                "status": "error",
                "error_code": "confirmation_required",
                "error_class": "input_invalid",
                "retryable": False,
                "error": "该工具需要显式确认，未调用工具实现。",
                "review_required": True,
                "result": {
                    "status": "needs_review",
                    "reason_codes": ["confirmation_required"],
                    "requires_confirmation": True,
                    "read_only": contract.read_only,
                    "risk_level": contract.risk_level,
                },
            },
        ).model_dump()
        return _json_safe(_compact_tool_result(envelope))
    resolved = dict(arguments)
    user_root = _user_root(job)
    for key, value in list(resolved.items()):
        if key == "output_dir":
            resolved.pop(key)
            continue
        if not (
            key.endswith("_file")
            or key.endswith("_path")
            # Tool Lab treats document_json as an uploaded-file field; resolve
            # it through the per-user upload root just like *_file/*_path.
            or key in {"file", "manifest", "document_json"}
        ):
            continue
        if value in (None, ""):
            continue
        candidate = Path(str(value)).expanduser()
        roots = (user_root, ROOT / "data" / "documents")
        selected = None
        for root in roots:
            for option in (
                (root / candidate) if not candidate.is_absolute() else candidate,
                candidate,
            ):
                try:
                    selected = resolve_within_root(
                        root,
                        option,
                        must_exist=True,
                    )
                    break
                except (FileNotFoundError, ValueError):
                    continue
            if selected is not None:
                break
        if selected is None:
            raise ValueError(f"{key} is not an accessible input file")
        resolved[key] = str(selected)
    result = tool(**resolved)
    if hasattr(result, "model_dump"):
        result = result.model_dump()
    normalized = _compact_tool_result(
        result if isinstance(result, dict) else {"result": result}
    )
    return _json_safe(normalized)


HANDLERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]] = {
    "agent.batch": _agent_batch,
    "agent.chat": _agent_chat,
    "literature.search": _literature_search,
    "debug.echo": _echo,
    "debug.sleep": _sleep,
    "debug.transient": _transient,
    "artifact.register": _artifact_register,
    "tool.run": _tool_run,
    "document.extract": _extract_document,
    "document.batch.manifest": _document_manifest,
    "document.batch.ingest": _document_ingest,
    "matcurvs.extract": _extract_curves,
    "matcurvs.extract.precision": _extract_curves_precision,
    "vision.image.analyze": _vision_image_analyze,
    "pdf.chart.workflow": _pdf_chart_workflow,
    "pdf.document.figures": _pdf_document_figures,
    "paper.process": _paper_process,
    "paper.batch": _paper_batch,
    "retrieval.index.build": _rebuild_bm25,
    "retrieval.semantic.build": _rebuild_dense,
    "quality.attribute": _quality_attribute,
    "pseudo.mn.mine": _mine_mn_pseudo,
    "model.finetune": _finetune_foreground,
    "model.instance.review_queue.build": _build_instance_review_queue,
    "model.instance.auxiliary.train": _train_instance_auxiliary,
    "model.candidate.router.train": _train_candidate_router,
    "model.instance.dataset.build": _build_instance_dataset,
    "model.instance.embedding.train": _train_instance_embedding,
    "model.instance.evaluate": _evaluate_instance_checkpoint,
    "model.union.dataset.build": _build_union_dataset,
}


def _terminate_process_group(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def _execute_isolated_handler_child(
    job: dict[str, Any],
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Run a handler in a killable process while heartbeating and polling cancel."""
    global ACTIVE_CHILD
    job_id = str(job["job_id"])
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    JOB_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    result_file = RESULT_ROOT / f"{job_id}_attempt_{job['attempt_count']}.json"
    result_file.unlink(missing_ok=True)
    log_file = JOB_LOG_ROOT / f"{job_id}.log"
    progress_file = None
    if job["operation"] in {
        "model.finetune", "model.instance.embedding.train"
    }:
        try:
            training_output = _operator_path(
                job["input_json"]["output"],
                roots=(ROOT / "training_runs",),
            )
            progress_file = training_output / "progress.json"
        except Exception:
            progress_file = None
    elif job["operation"] == "pdf.document.figures":
        progress_file = (
            _output_dir(job, "pdf_document_figures")
            / "progress.json"
        )
        progress_file.unlink(missing_ok=True)
    payload = {
        **job["input_json"],
        "_job": job,
    }
    with log_file.open("ab") as log_handle:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "agent.job_runner",
                "--operation",
                str(job["operation"]),
                "--result-file",
                str(result_file),
            ],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=log_handle,
            stderr=log_handle,
            start_new_session=True,
        )
        ACTIVE_CHILD = process
        try:
            assert process.stdin is not None
            process.stdin.write(
                json.dumps(
                    payload, ensure_ascii=False, default=str
                ).encode("utf-8")
            )
            process.stdin.close()
            started = time.monotonic()
            next_heartbeat = 0.0
            while process.poll() is None:
                now = time.monotonic()
                if now - started > max(1, int(timeout_seconds)):
                    _terminate_process_group(process)
                    return {
                        "ok": False,
                        "cancelled": False,
                        "timed_out": True,
                        "error": {
                            "error_code": "timeout",
                            "error_class": "timeout",
                            "retryable": True,
                            "error_detail": (
                                "handler exceeded "
                                f"{int(timeout_seconds)} seconds"
                            ),
                        },
                    }
                if cancel_requested(job_id, db_path=DB_PATH):
                    _terminate_process_group(process)
                    return {
                        "ok": False,
                        "cancelled": True,
                        "timed_out": False,
                    }
                if now >= next_heartbeat:
                    heartbeat_job(job_id, db_path=DB_PATH)
                    if progress_file is not None and progress_file.is_file():
                        try:
                            progress_payload = json.loads(
                                progress_file.read_text(encoding="utf-8")
                            )
                            set_job_progress(
                                job_id,
                                progress=float(
                                    progress_payload.get("progress", 0.0)
                                ),
                                checkpoint=progress_payload,
                                db_path=DB_PATH,
                            )
                        except (OSError, ValueError, json.JSONDecodeError):
                            pass
                    next_heartbeat = now + 2.0
                time.sleep(0.25)
        except BaseException:
            _terminate_process_group(process)
            raise
        finally:
            ACTIVE_CHILD = None
    if not result_file.is_file():
        return {
            "ok": False,
            "cancelled": False,
            "timed_out": False,
            "error": {
                "error_code": "handler_crashed",
                "error_class": "internal",
                "retryable": True,
                "error_detail": (
                    f"handler child exited {process.returncode} without a result; "
                    f"see {log_file}"
                ),
            },
        }
    result = json.loads(result_file.read_text(encoding="utf-8"))
    return result


def _execute_persistent_agent(
    job: dict[str, Any],
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Run chat work in the reusable Agent service while preserving control."""
    # ##20261212 qing.zhou [HARD-PATH]
    # 常驻服务只优化 chat/batch；训练、PDF 和写任务仍用一次性隔离子进程。
    # 父 worker 在等待响应时继续 heartbeat 和检查 cancel。
    job_id = str(job["job_id"])
    JOB_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_file = JOB_LOG_ROOT / f"{job_id}.log"
    started = time.monotonic()
    set_job_progress(
        job_id,
        progress=0.05,
        checkpoint={
            "stage": "starting",
            "detail": "正在启动常驻 Agent 服务",
        },
        db_path=DB_PATH,
    )

    def persistent_heartbeat() -> None:
        # Maintain the lease only. Real stage progress is written by Agent;
        # elapsed-time interpolation is intentionally forbidden because it
        # looks like progress while a long OCR/tracing call is still running.
        heartbeat_job(
            job_id,
            db_path=DB_PATH,
        )

    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "event": "persistent_agent_start",
            "operation": job["operation"],
            "attempt": job.get("attempt_count"),
        }, ensure_ascii=False) + "\n")
        handle.flush()

    outcome = PERSISTENT_AGENT.request(
        {
            "operation": str(job["operation"]),
            "input": job["input_json"],
            "job": job,
        },
        timeout_seconds=timeout_seconds,
        cancelled=lambda: cancel_requested(job_id, db_path=DB_PATH),
        heartbeat=persistent_heartbeat,
    )
    set_job_progress(
        job_id,
        progress=0.96,
        checkpoint={
            "stage": "result_finalizing",
            "detail": "正在整理结果和下载文件",
        },
        db_path=DB_PATH,
    )
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "event": "persistent_agent_finish",
            "ok": bool(outcome.get("ok")),
            "cancelled": bool(outcome.get("cancelled")),
            "timed_out": bool(outcome.get("timed_out")),
            "duration_seconds": round(time.monotonic() - started, 3),
        }, ensure_ascii=False) + "\n")
    return outcome


def _execute_handler_child(
    job: dict[str, Any],
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    if job["operation"] in PERSISTENT_AGENT_OPERATIONS:
        try:
            return _execute_persistent_agent(
                job,
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:
            log_file = JOB_LOG_ROOT / f"{str(job['job_id'])}.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "event": "persistent_agent_fallback",
                    "error": f"{type(exc).__name__}: {exc}",
                }, ensure_ascii=False) + "\n")
            PERSISTENT_AGENT.close()
    return _execute_isolated_handler_child(
        job,
        timeout_seconds=timeout_seconds,
    )


def _total_deadline_remaining_seconds(
    job: dict[str, Any],
    policy: Any,
) -> float | None:
    started = job.get("started_at") or job.get("created_at")
    if not started:
        return None
    try:
        started_at = datetime.fromisoformat(str(started))
    except ValueError:
        return None
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    elapsed = (
        datetime.now(timezone.utc) - started_at
    ).total_seconds()
    return float(get_total_deadline_seconds(policy)) - elapsed


def _fail_or_retry(
    job: dict[str, Any],
    policy: Any,
    error: dict[str, Any],
) -> dict[str, Any]:
    job_id = str(job["job_id"])
    error_class = str(error.get("error_class") or "internal")
    attempt = int(job.get("attempt_count") or 1)
    max_attempts = int(job.get("max_attempts") or policy.max_attempts)
    can_retry = (
        bool(error.get("retryable"))
        and error_class in policy.retryable_classes
        and attempt < max_attempts
    )
    if can_retry:
        base_delay = max(1.0, float(policy.retry_backoff_seconds))
        delay = base_delay + random.uniform(
            0.0,
            min(2.0, base_delay * 0.25),
        )
        remaining = _total_deadline_remaining_seconds(job, policy)
        if remaining is not None and remaining <= delay:
            return update_job(
                job_id,
                status="failed",
                error_code="total_deadline_exceeded",
                error_class="timeout",
                error_detail=(
                    "not enough total deadline remains for retry: "
                    f"remaining={remaining:.3f}s retry_delay={delay:.3f}s"
                ),
                event_type="failed",
                db_path=DB_PATH,
            )
        retry_at = (
            datetime.now(timezone.utc) + timedelta(seconds=delay)
        ).isoformat()
        return update_job(
            job_id,
            status="queued",
            error_code=str(error.get("error_code") or "retryable_error"),
            error_class=error_class,
            error_detail=(
                f"{str(error.get('error_detail') or '')}; "
                f"retry_in={delay:.3f}s"
            ).strip("; "),
            retry_at=retry_at,
            event_type="retry_scheduled",
            db_path=DB_PATH,
        )
    return update_job(
        job_id,
        status="failed",
        error_code=str(error.get("error_code") or "handler_error"),
        error_class=error_class,
        error_detail=str(error.get("error_detail") or ""),
        event_type="failed",
        db_path=DB_PATH,
    )


def _total_deadline_exceeded(job: dict[str, Any], policy: Any) -> bool:
    remaining = _total_deadline_remaining_seconds(job, policy)
    return remaining is not None and remaining <= 0


def execute_job(job: dict[str, Any]) -> dict[str, Any]:
    job_id = job["job_id"]
    operation = job["operation"]
    policy = get_job_policy(operation)
    handler = HANDLERS.get(operation)
    if handler is None:
        return update_job(
            job_id,
            status="failed",
            error_code="unsupported_operation",
            error_class="input_invalid",
            error_detail=operation,
            db_path=DB_PATH,
        )
    if cancel_requested(job_id, db_path=DB_PATH):
        return update_job(
            job_id,
            status="cancelled",
            event_type="cancelled",
            db_path=DB_PATH,
        )
    if _total_deadline_exceeded(job, policy):
        return update_job(
            job_id,
            status="failed",
            error_code="total_deadline_exceeded",
            error_class="timeout",
            error_detail=(
                "job exceeded total deadline of "
                f"{get_total_deadline_seconds(policy)} seconds"
            ),
            event_type="failed",
            db_path=DB_PATH,
        )
    attempt_timeout = int(
        job.get("timeout_seconds") or policy.timeout_seconds
    )
    remaining = _total_deadline_remaining_seconds(job, policy)
    if remaining is not None:
        attempt_timeout = max(1, min(attempt_timeout, int(remaining)))
    outcome = _execute_handler_child(
        job,
        timeout_seconds=attempt_timeout,
    )
    if outcome.get("cancelled"):
        return update_job(
            job_id,
            status="cancelled",
            event_type="cancelled",
            db_path=DB_PATH,
        )
    if not outcome.get("ok"):
        error = outcome.get("error") or {
            "error_code": "handler_error",
            "error_class": "internal",
            "retryable": False,
            "error_detail": "handler failed without structured detail",
        }
        return _fail_or_retry(job, policy, error)
    if cancel_requested(job_id, db_path=DB_PATH):
        return update_job(
            job_id,
            status="cancelled",
            event_type="cancelled",
            db_path=DB_PATH,
        )
    try:
        raw_result = outcome.get("result", {})
        if not isinstance(raw_result, dict):
            raw_result = {"result": raw_result}
        # A tool.run Job has completed when the tool returns a validated
        # envelope. A tool-level status=error is a business outcome (for
        # example unsupported_input) and must remain visible in result_json;
        # only handler crashes/timeouts should mark the Job itself failed.
        if (
            job.get("operation") != "tool.run"
            and isinstance(raw_result, dict)
            and raw_result.get("status") == "error"
        ):
            detail = json.dumps(raw_result, ensure_ascii=False)
            lowered = detail.lower()
            retryable = any(token in lowered for token in (
                "timeout",
                "timed out",
                "connection",
                "temporarily unavailable",
                "out of memory",
                "cuda error",
            ))
            return _fail_or_retry(job, policy, {
                "error_code": str(
                    (raw_result.get("result") or {}).get("error")
                    or raw_result.get("error")
                    or "tool_error"
                )[:160],
                "error_class": (
                    "model_unavailable" if retryable else "internal"
                ),
                "retryable": retryable,
                "error_detail": detail[-2000:],
            })
        result = _register_job_outputs(raw_result, job)
        result = _register_pending_reviews(result, job)
    except Exception as exc:
        error = classify_exception(exc)
        return update_job(
            job_id,
            status="failed",
            error_code=error.code,
            error_class=error.error_class,
            error_detail=error.detail,
            event_type="failed",
            db_path=DB_PATH,
        )
    return update_job(
        job_id,
        status="succeeded",
        progress=1.0,
        result=result,
        event_type="completed",
        include_result=False,
        db_path=DB_PATH,
    )


def run_once(resource_classes: set[str] | None = None) -> dict[str, Any] | None:
    job = claim_next_job(
        resource_classes=resource_classes,
        db_path=DB_PATH,
    )
    if job is None:
        return None
    return execute_job(job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument(
        "--stale-after-seconds",
        type=int,
        default=None,
        help="override per-operation stale recovery seconds",
    )
    parser.add_argument(
        "--resource-class",
        action="append",
        choices=["cpu", "gpu", "vision", "model"],
        help="only claim the listed resource classes; default claims all",
    )
    args = parser.parse_args()
    def handle_shutdown(signum, frame):
        del signum, frame
        if ACTIVE_CHILD is not None:
            _terminate_process_group(ACTIVE_CHILD)
        PERSISTENT_AGENT.close()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)
    resource_classes = set(args.resource_class or [])
    if args.once:
        result = run_once(resource_classes or None)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(json.dumps({
        "worker": "agent.worker",
        "handlers": sorted(HANDLERS),
        "db": str(DB_PATH),
        "resource_classes": sorted(resource_classes) or ["all"],
    }), flush=True)
    recovered = requeue_stale_jobs(
        stale_after_seconds=args.stale_after_seconds,
        db_path=DB_PATH,
    )
    if recovered:
        print(json.dumps({
            "recovered_stale_jobs": recovered,
        }), flush=True)
    if (
        not args.once
        and (
            not resource_classes
            or "model" in resource_classes
            or "cpu" in resource_classes
        )
        and os.environ.get(
            "MATERIAL_AGENT_PREWARM_SERVICE",
            "true",
        ).lower() in {"1", "true", "yes"}
    ):
        try:
            PERSISTENT_AGENT.warm()
            print(json.dumps({
                "event": "persistent_agent_prewarmed",
            }), flush=True)
        except Exception as exc:
            # The normal first-request path still retries service startup and
            # has an isolated-handler fallback, so warmup must not kill a worker.
            print(json.dumps({
                "event": "persistent_agent_prewarm_failed",
                "error": f"{type(exc).__name__}: {exc}",
            }), flush=True)
    last_stale_check = time.monotonic()
    while True:
        try:
            if time.monotonic() - last_stale_check >= 60:
                recovered = requeue_stale_jobs(
                    stale_after_seconds=args.stale_after_seconds,
                    db_path=DB_PATH,
                )
                if recovered:
                    print(json.dumps({
                        "recovered_stale_jobs": recovered,
                    }), flush=True)
                last_stale_check = time.monotonic()
            result = run_once(resource_classes or None)
            if result is None:
                time.sleep(max(0.1, args.poll_seconds))
            else:
                print(json.dumps({
                    "job_id": result["job_id"],
                    "operation": result["operation"],
                    "status": result["status"],
                }), flush=True)
        except Exception as exc:
            print(json.dumps({
                "worker_loop_error": f"{type(exc).__name__}: {exc}",
            }), flush=True)
            time.sleep(max(1.0, args.poll_seconds))


if __name__ == "__main__":
    main()
