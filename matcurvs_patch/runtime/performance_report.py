"""Measured runtime metrics with explicit ``null`` for missing observations."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any


def percentile(values: list[float], fraction: float) -> float | None:
    """Return a linearly interpolated percentile for finite observations."""
    finite = sorted(
        float(value)
        for value in values
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )
    if not finite:
        return None
    fraction = min(1.0, max(0.0, float(fraction)))
    position = (len(finite) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return round(finite[lower], 3)
    weight = position - lower
    return round(finite[lower] * (1.0 - weight) + finite[upper] * weight, 3)


def _rate(part: float, total: float) -> float | None:
    if total <= 0:
        return None
    return round(float(part) / float(total), 4)


def _finite_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def _cache_hit_from_invocation(item: Mapping[str, Any]) -> bool:
    payload = item.get("result_json")
    if not isinstance(payload, Mapping):
        return False
    result = payload.get("result") if isinstance(payload.get("result"), Mapping) else payload
    inner = (
        result.get("result")
        if isinstance(result, Mapping) and isinstance(result.get("result"), Mapping)
        else result
    )
    return any(
        isinstance(candidate, Mapping)
        and bool(
            candidate.get("trajectory_cache_hit")
            or candidate.get("cache_hit")
            or (candidate.get("semantic_context") or {}).get("cache_hit")
        )
        for candidate in (inner, result)
        if isinstance(candidate, Mapping)
    )


def summarize_tool_invocations(invocations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute latency and rates from one exact invocation set."""
    items = [item for item in invocations if isinstance(item, Mapping)]
    total = len(items)
    durations = [float(item.get("duration_ms") or 0.0) for item in items]
    errors = sum(
        item.get("status") == "error"
        or item.get("outcome_class") == "internal_failure"
        for item in items
    )
    reviews = sum(bool(item.get("review_required")) for item in items)
    cache_hits = sum(_cache_hit_from_invocation(item) for item in items)
    return {
        "schema_version": "materials-agent/tool-metrics/v1",
        "overall": {
            "invocations": total,
            "duration_ms_p50": percentile(durations, 0.50),
            "duration_ms_p95": percentile(durations, 0.95),
            "duration_ms_max": round(max(durations), 3) if durations else None,
            "failure_rate": _rate(errors, total),
            "review_rate": _rate(reviews, total),
            "cache_hit_rate": _rate(cache_hits, total),
        },
    }


def probe_cpu_memory() -> dict[str, Any]:
    """Read current process RSS from Linux procfs without optional packages."""
    status_path = Path("/proc/self/status")
    try:
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                fields = line.split()
                rss_kib = float(fields[1])
                return {
                    "status": "measured",
                    "rss_mib": round(rss_kib / 1024.0, 3),
                    "source": "procfs:/proc/self/status",
                }
    except (OSError, ValueError, IndexError):
        pass
    return {
        "status": "not_measured",
        "rss_mib": None,
        "source": "procfs:/proc/self/status",
        "reason": "process_memory_unavailable",
    }


def probe_gpu_memory() -> dict[str, Any]:
    """Measure CUDA memory when an initialized healthy runtime is available."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "status": "not_measured",
                "reason": "cuda_unavailable",
                "allocated_mib": None,
                "reserved_mib": None,
                "free_mib": None,
                "total_mib": None,
                "source": "torch.cuda",
            }
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        allocated = torch.cuda.memory_allocated()
        reserved_fn = getattr(torch.cuda, "memory_reserved", None)
        reserved = reserved_fn() if callable(reserved_fn) else allocated
        gib = 1024.0 ** 3
        return {
            "status": "measured",
            "allocated_mib": round(float(allocated) / gib * 1024.0, 3),
            "reserved_mib": round(float(reserved) / gib * 1024.0, 3),
            "free_mib": round(float(free_bytes) / gib * 1024.0, 3),
            "total_mib": round(float(total_bytes) / gib * 1024.0, 3),
            "source": "torch.cuda",
        }
    except Exception as exc:
        return {
            "status": "not_measured",
            "reason": f"{type(exc).__name__}:{exc}"[:160],
            "allocated_mib": None,
            "reserved_mib": None,
            "free_mib": None,
            "total_mib": None,
            "source": "torch.cuda",
        }


def collect_performance_metrics(
    *,
    tool_summary: Mapping[str, Any] | None = None,
    model_summary: Mapping[str, Any] | None = None,
    tool_invocations: Sequence[Mapping[str, Any]] | None = None,
    scope: str = "acceptance_run",
    gpu_probe: Callable[[], Mapping[str, Any]] = probe_gpu_memory,
    cpu_probe: Callable[[], Mapping[str, Any]] = probe_cpu_memory,
) -> dict[str, Any]:
    """Build the Stage 7 performance report from measured counter sources."""
    source_tool_summary = (
        dict(tool_summary.get("overall") or {})
        if isinstance(tool_summary, Mapping)
        else {}
    )
    if tool_invocations is not None:
        source_tool_summary = summarize_tool_invocations(tool_invocations)["overall"]
    tool_overall = source_tool_summary
    model = dict(model_summary or {}) if isinstance(model_summary, Mapping) else {}
    tool_calls = int(tool_overall.get("invocations") or 0)
    model_calls = int(model.get("inference_calls") or 0)

    tool_latency = {
        "p50": _finite_or_none(tool_overall.get("duration_ms_p50")),
        "p95": _finite_or_none(tool_overall.get("duration_ms_p95")),
        "sample_count": tool_calls,
        "status": "measured" if tool_calls else "not_measured",
    }
    model_latency = {
        "p50": _finite_or_none(model.get("latency_ms_p50")),
        "p95": _finite_or_none(model.get("latency_ms_p95")),
        "sample_count": model_calls,
        "status": "measured" if model_calls else "not_measured",
    }
    latency = model_latency if model_calls else tool_latency
    cache_rate = (
        _finite_or_none(model.get("cache_hit_rate"))
        if model_calls
        else _finite_or_none(tool_overall.get("cache_hit_rate"))
        if tool_calls
        else None
    )
    error_rate = (
        _finite_or_none(model.get("error_rate"))
        if model_calls
        else _finite_or_none(tool_overall.get("failure_rate"))
        if tool_calls
        else None
    )
    review_rate = (
        _finite_or_none(model.get("review_rate"))
        if model_calls
        else _finite_or_none(tool_overall.get("review_rate"))
        if tool_calls
        else None
    )
    try:
        gpu_memory = dict(gpu_probe())
    except Exception as exc:
        gpu_memory = {
            "status": "not_measured",
            "reason": f"{type(exc).__name__}:{exc}"[:160],
            "allocated_mib": None,
            "reserved_mib": None,
            "free_mib": None,
            "total_mib": None,
        }
    try:
        cpu_memory = dict(cpu_probe())
    except Exception as exc:
        cpu_memory = {
            "status": "not_measured",
            "reason": f"{type(exc).__name__}:{exc}"[:160],
            "rss_mib": None,
        }

    return {
        "schema_version": "materials-agent/performance-report/v1",
        "measured_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "scope": str(scope),
        "latency_ms": latency,
        "tool_latency_ms": tool_latency,
        "model_inference_latency_ms": model_latency,
        "gpu_memory": gpu_memory,
        "cpu_memory": cpu_memory,
        "cache_hit_rate": cache_rate,
        "model_load_time_ms": {
            "p50": _finite_or_none(model.get("load_ms_p50")),
            "p95": _finite_or_none(model.get("load_ms_p95")),
            "sample_count": model_calls,
            "status": "measured" if model_calls else "not_measured",
        },
        "inference_time_ms": model_latency,
        "fallback_rate": (
            _finite_or_none(model.get("fallback_rate"))
            if model_calls
            else None
        ),
        "error_rate": error_rate,
        "review_rate": review_rate,
        "sample_counts": {
            "tool_invocations": tool_calls,
            "model_invocations": model_calls,
        },
    }
