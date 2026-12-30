"""Unified read-only runtime metrics for evaluation and cost accounting.

This module joins the existing persisted tool/model traces, Job counts,
context-governance counters and optional in-process response-cache stats.
Runtime evidence is strictly separated from scientific validation: no metric
here may mark a model scientifically verified or authorize promotion.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from agent.context_governance import CONTEXT_METRICS


RUNTIME_METRICS_SCHEMA = "materials-agent/runtime-metrics/v1"
SCIENTIFIC_BOUNDARY_SCHEMA = "materials-agent/scientific-evidence-boundary/v1"


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _job_metrics(jobs_db: str | Path | None) -> dict[str, Any]:
    from agent.job_store import (
        error_counts,
        job_counts,
        stale_running_count,
        _db_path,
    )

    path = _db_path(jobs_db)
    if not Path(path).is_file():
        return {
            "available": False,
            "reason": "job_database_not_found",
            "counts": {},
            "error_classes": {},
            "stale_running": None,
        }
    try:
        return {
            "available": True,
            "counts": job_counts(db_path=path),
            "error_classes": error_counts(db_path=path),
            "stale_running": stale_running_count(db_path=path),
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"job_metrics_unavailable:{type(exc).__name__}",
            "counts": {},
            "error_classes": {},
            "stale_running": None,
        }


def _cache_metrics(response_cache: Any | None) -> dict[str, Any]:
    if response_cache is None:
        return {
            "available": False,
            "reason": "process_local_cache_not_provided",
            "stats": None,
        }
    stats = getattr(response_cache, "stats", None)
    if not callable(stats):
        return {
            "available": False,
            "reason": "response_cache_stats_unavailable",
            "stats": None,
        }
    try:
        payload = stats()
        return {
            "available": True,
            "stats": dict(payload) if isinstance(payload, Mapping) else payload,
        }
    except Exception as exc:
        return {
            "available": False,
            "reason": f"response_cache_stats_failed:{type(exc).__name__}",
            "stats": None,
        }


def scientific_evidence_boundary() -> dict[str, Any]:
    """Return the non-negotiable boundary between runtime and science evidence."""
    return {
        "schema_version": SCIENTIFIC_BOUNDARY_SCHEMA,
        "engineering_runtime_observed": True,
        "scientific_accuracy_verified": False,
        "scientifically_evaluated": False,
        "human_gold_claimed": False,
        "production_promotion_allowed": False,
        "unmeasured_fields_fail_closed": True,
        "note": (
            "统一运行指标、Token 用量和缓存收益只属于工程可观测性证据；"
            "不能替代独立真值、科学准确性评审、模型准入或生产授权。"
        ),
    }


def build_runtime_metrics_snapshot(
    trace_store: Any | None = None,
    *,
    jobs_db: str | Path | None = None,
    response_cache: Any | None = None,
    tool_governance: Mapping[str, Any] | None = None,
    since_hours: float = 24.0,
    limit: int = 10000,
    include_jobs: bool = True,
) -> dict[str, Any]:
    """Build one read-only operational snapshot without inventing missing data."""
    tools: dict[str, Any] | None = None
    models: dict[str, Any] | None = None
    trace_available = trace_store is not None
    trace_error: str | None = None
    if trace_store is not None:
        try:
            summary_fn = getattr(trace_store, "summary", None)
            if callable(summary_fn):
                tools = summary_fn(since_hours=since_hours, limit=limit)
            model_fn = getattr(trace_store, "model_summary", None)
            if callable(model_fn):
                models = model_fn(since_hours=since_hours, limit=limit)
        except Exception as exc:
            trace_error = f"trace_summary_failed:{type(exc).__name__}"
            trace_available = False

    jobs = _job_metrics(jobs_db) if include_jobs else {
        "available": False,
        "reason": "job_metrics_not_requested",
        "counts": {},
        "error_classes": {},
        "stale_running": None,
    }
    context = CONTEXT_METRICS.snapshot()
    cache = _cache_metrics(response_cache)
    snapshot = {
        "schema_version": RUNTIME_METRICS_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window_hours": float(since_hours),
        "sources": {
            "trace_store": {
                "available": trace_available,
                "error": trace_error,
            },
            "jobs": jobs.get("available"),
            "response_cache": cache.get("available"),
            "context_governance": "process_local",
            "tool_governance": tool_governance is not None,
        },
        "jobs": jobs,
        "tools_24h": tools,
        "models_24h": models,
        "context_governance": context,
        "tool_governance": _mapping(tool_governance) if tool_governance else None,
        "response_cache": cache,
        "scientific_boundary": scientific_evidence_boundary(),
    }
    return snapshot


def render_prometheus(snapshot: Mapping[str, Any]) -> str:
    """Render a small deterministic Prometheus exposition without inventing data."""
    lines = [
        "# HELP mat_ai_runtime_snapshot_info Runtime metrics schema marker.",
        "# TYPE mat_ai_runtime_snapshot_info gauge",
        'mat_ai_runtime_snapshot_info{version="v1"} 1',
        "# HELP mat_ai_scientific_accuracy_verified Whether scientific accuracy is verified.",
        "# TYPE mat_ai_scientific_accuracy_verified gauge",
        "mat_ai_scientific_accuracy_verified 0",
    ]
    tools = snapshot.get("tools_24h") or {}
    overall = tools.get("overall") if isinstance(tools, Mapping) else None
    if isinstance(overall, Mapping):
        for key, metric in (
            ("invocations", "mat_ai_tool_invocations_total"),
            ("failure_rate", "mat_ai_tool_failure_rate"),
            ("degraded_rate", "mat_ai_tool_degraded_rate"),
            ("review_rate", "mat_ai_tool_review_rate"),
            ("cache_hit_rate", "mat_ai_tool_cache_hit_rate"),
            ("retry_count", "mat_ai_tool_retry_count"),
            ("idempotency_replay_count", "mat_ai_tool_idempotency_replay_count"),
            ("idempotency_conflict_count", "mat_ai_tool_idempotency_conflict_count"),
        ):
            value = overall.get(key)
            if value is not None:
                lines.append(f"{metric} {value}")
    models = snapshot.get("models_24h") or {}
    if isinstance(models, Mapping):
        if models.get("inference_calls") is not None:
            lines.append(
                f"mat_ai_model_inference_calls_total {models.get('inference_calls')}"
            )
        usage = models.get("token_usage") if isinstance(models.get("token_usage"), Mapping) else {}
        for key, metric in (
            ("input_tokens", "mat_ai_model_input_tokens_total"),
            ("output_tokens", "mat_ai_model_output_tokens_total"),
            ("total_tokens", "mat_ai_model_total_tokens_total"),
        ):
            value = usage.get(key)
            if value is not None:
                lines.append(f"{metric} {value}")
        cost = models.get("cost_accounting") if isinstance(models.get("cost_accounting"), Mapping) else {}
        if cost.get("estimated_cost") is not None:
            lines.append(
                f"mat_ai_model_estimated_cost {cost.get('estimated_cost')}"
            )
    cache_stats = (
        (snapshot.get("response_cache") or {}).get("stats")
        if isinstance(snapshot.get("response_cache"), Mapping)
        else None
    )
    if isinstance(cache_stats, Mapping):
        for key, metric in (
            ("hits", "mat_ai_response_cache_hits_total"),
            ("skipped_model_calls", "mat_ai_response_cache_skipped_model_calls_total"),
            ("saved_latency_ms", "mat_ai_response_cache_saved_latency_ms_total"),
            ("saved_input_tokens", "mat_ai_response_cache_saved_input_tokens_total"),
            ("saved_output_tokens", "mat_ai_response_cache_saved_output_tokens_total"),
            ("saved_total_tokens", "mat_ai_response_cache_saved_total_tokens_total"),
        ):
            value = cache_stats.get(key)
            if value is None and key.startswith("saved_"):
                saved_usage = cache_stats.get("saved_token_usage")
                if isinstance(saved_usage, Mapping):
                    value = saved_usage.get(
                        {
                            "saved_input_tokens": "input_tokens",
                            "saved_output_tokens": "output_tokens",
                            "saved_total_tokens": "total_tokens",
                        }[key]
                    )
            if value is not None:
                lines.append(f"{metric} {value}")
    tool_metrics = (
        (snapshot.get("tool_governance") or {}).get("metrics")
        if isinstance(snapshot.get("tool_governance"), Mapping)
        else None
    )
    if isinstance(tool_metrics, Mapping):
        for key, metric in (
            ("retry_exhausted", "mat_ai_tool_retry_exhausted_total"),
            ("retry_budget_exhausted", "mat_ai_tool_retry_budget_exhausted_total"),
            ("idempotency_conflicts", "mat_ai_tool_idempotency_conflicts_total"),
            ("idempotency_in_progress", "mat_ai_tool_idempotency_in_progress_total"),
        ):
            value = tool_metrics.get(key)
            if value is not None:
                lines.append(f"{metric} {value}")
    context_metrics = snapshot.get("context_governance")
    if isinstance(context_metrics, Mapping):
        for key, metric in (
            ("compressed_calls", "mat_ai_context_compressed_calls_total"),
            ("conflicts_detected", "mat_ai_context_conflicts_total"),
            ("superseded_constraints", "mat_ai_context_superseded_total"),
            ("needs_review_calls", "mat_ai_context_needs_review_calls_total"),
            ("checkpoint_resumed", "mat_ai_context_checkpoint_resumed_total"),
            ("checkpoint_mismatch", "mat_ai_context_checkpoint_mismatch_total"),
        ):
            value = context_metrics.get(key)
            if value is not None:
                lines.append(f"{metric} {value}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-db", default=None)
    parser.add_argument("--jobs-db", default=None)
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--prometheus", action="store_true")
    args = parser.parse_args(argv)
    from agent.trace_store import ToolTraceStore

    store = ToolTraceStore(args.trace_db) if args.trace_db else ToolTraceStore()
    snapshot = build_runtime_metrics_snapshot(
        store,
        jobs_db=args.jobs_db,
        since_hours=args.hours,
        limit=args.limit,
    )
    if args.prometheus:
        print(render_prometheus(snapshot), end="")
    else:
        print(json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "RUNTIME_METRICS_SCHEMA",
    "SCIENTIFIC_BOUNDARY_SCHEMA",
    "build_runtime_metrics_snapshot",
    "main",
    "render_prometheus",
    "scientific_evidence_boundary",
]
