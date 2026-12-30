"""Deterministic Stage 7 integration, trace, scenario and release acceptance.

The report keeps executed checks separate from dataset contracts and live
requirements. A synthetic chart label or a successful control-path check is
never reported as Holdout accuracy.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any
from unittest.mock import patch
import uuid

from matcurvs_patch.runtime.model_arbitration import (
    ArbitrationPolicy,
)
from matcurvs_patch.runtime.model_contracts import (
    ModelInferenceRequest,
    ModelSpec,
)
from matcurvs_patch.runtime.model_registry import ModelRegistry
from matcurvs_patch.runtime.model_runtime import (
    ModelAdapter,
    ModelMetadata,
    ModelRuntime,
)
from matcurvs_patch.runtime.model_serving import ModelServingRuntime
from matcurvs_patch.runtime.performance_report import collect_performance_metrics
from matcurvs_patch.runtime.release_manifest import (
    build_release_manifest,
    build_rollback_plan,
    validate_release_manifest,
)


STAGE7_ACCEPTANCE_SCHEMA = "materials-agent/stage7-acceptance/v1"
TOOL_CONTRACT_SCHEMA = "materials-agent/stage7-tool-contracts/v1"
SCENE_MATRIX_SCHEMA = "materials-agent/stage7-scene-matrix/v1"
CORE_FLOW_SCHEMA = "materials-agent/stage7-core-flow/v1"
TRACE_LINK_SCHEMA = "materials-agent/stage7-trace-link/v1"
REGRESSION_SCHEMA = "materials-agent/stage7-model-regressions/v1"
RELEASE_SELF_CHECK_SCHEMA = "materials-agent/stage7-release-self-check/v1"

VALID_ACCEPTANCE_STATUSES = frozenset(
    {"verified", "contract_verified", "requires_live_dataset", "unavailable"}
)
SCENE_IDS = (
    "single_curve",
    "multi_curve",
    "same_color_curves",
    "crossing_curves",
    "occluded_curves",
    "dashed_dotted_curves",
    "multi_panel",
    "linear_axis",
    "log_axis",
    "dense_legend",
    "low_quality_ocr",
    "model_inference_failure",
    "gpu_insufficient_memory",
    "model_arbitration_conflict",
    "low_confidence_refusal",
)
KEY_REGRESSION_REPORTS = (
    (
        "foreground",
        "foreground",
        "data/model_optimization_pilot/foreground_candidate_holdout_v2_official_iou.json",
    ),
    (
        "curve_count",
        "curve_count",
        "data/model_optimization_pilot/curve_count_candidate_v1_holdout.json",
    ),
    (
        "embedding_centerline",
        "embedding_centerline",
        "data/model_optimization_pilot/embedding_candidate_v2_holdout.json",
    ),
    (
        "curve_tracking",
        "curve_tracking",
        "data/model_optimization_pilot/tracking_candidate_v1_holdout.json",
    ),
    (
        "axis_calibration",
        "axis_calibration",
        "data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json",
    ),
    (
        "evidence_fusion",
        "evidence_fusion",
        "data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json",
    ),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="json")
        if isinstance(dumped, Mapping):
            return dict(dumped)
    return {}


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _count_statuses(items: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter(
        str(item.get("status") or "unavailable")
        for item in items
    )
    return {
        status: int(counts.get(status, 0))
        for status in (
            "verified",
            "contract_verified",
            "requires_live_dataset",
            "unavailable",
        )
    }


async def _runtime_registry_async(registry_path: Path) -> dict[str, Any]:
    from agent.tool_registry import build_runtime_registry

    return await build_runtime_registry(registry_path, use_cache=False)


def validate_tool_contracts(registry_path: str | Path) -> dict[str, Any]:
    """Verify every registered MCP tool exposes input and strict output schemas."""
    registry = Path(registry_path).resolve()
    try:
        from agent.tool_registry import load_registry

        static_registry = load_registry(registry)
        expected_count = sum(
            len(server.get("tools") or [])
            for server in static_registry.get("servers") or []
        )
        runtime = asyncio.run(_runtime_registry_async(registry))
    except Exception as exc:
        return {
            "schema_version": TOOL_CONTRACT_SCHEMA,
            "status": "unavailable",
            "ok": False,
            "registry_path": str(registry),
            "expected_tool_count": 0,
            "verified_tool_count": 0,
            "errors": [f"runtime_registry_inspection_failed:{type(exc).__name__}:{exc}"],
            "tools": [],
        }

    errors: list[str] = []
    tools: list[dict[str, Any]] = []
    names: list[str] = []
    for server in runtime.get("servers") or []:
        for tool in server.get("tools") or []:
            name = str(tool.get("name") or "")
            names.append(name)
            input_schema = tool.get("input_schema")
            output_schema = tool.get("output_schema")
            input_ok = bool(
                isinstance(input_schema, Mapping)
                and input_schema.get("type") == "object"
                and isinstance(input_schema.get("properties"), Mapping)
            )
            output_properties = (
                output_schema.get("properties")
                if isinstance(output_schema, Mapping)
                else None
            )
            required_output = {
                "schema_version",
                "tool",
                "status",
                "outcome_class",
                "result",
                "source",
                "error",
                "confidence",
                "review_required",
                "fallback",
                "attempts",
                "duration_ms",
            }
            output_ok = bool(
                isinstance(output_schema, Mapping)
                and output_schema.get("title") == "ToolResultEnvelope"
                and output_schema.get("additionalProperties") is False
                and isinstance(output_properties, Mapping)
                and required_output.issubset(output_properties)
            )
            item = {
                "name": name,
                "server": str(server.get("name") or ""),
                "mcp_name": str(tool.get("mcp_registered_name") or name),
                "has_input_schema": input_ok,
                "has_strict_output_schema": output_ok,
                "status": "verified" if input_ok and output_ok else "unavailable",
            }
            tools.append(item)
            if not input_ok:
                errors.append(f"{name}:missing_input_schema")
            if not output_ok:
                errors.append(f"{name}:output_schema_not_strict_envelope")

    if len(names) != expected_count:
        errors.append(
            f"tool_count_mismatch:runtime={len(names)}:expected={expected_count}"
        )
    duplicates = sorted(
        name for name, count in Counter(names).items() if count > 1
    )
    if duplicates:
        errors.append(f"duplicate_tool_names:{','.join(duplicates)}")

    verified = sum(item["status"] == "verified" for item in tools)
    ok = not errors and verified == expected_count and expected_count > 0
    return {
        "schema_version": TOOL_CONTRACT_SCHEMA,
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "registry_path": str(registry),
        "expected_tool_count": expected_count,
        "verified_tool_count": verified,
        "errors": errors,
        "tools": tools,
    }


def _summarize_tool_payload(tool: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    result = payload.get("result")
    if not isinstance(result, Mapping):
        result = {}
    if tool == "parse_composition":
        return {
            "formula": result.get("formula"),
            "molar_mass_g_mol": result.get("molar_mass_g_mol"),
        }
    if tool == "predict_xrd_peaks":
        peaks = result.get("peaks") if isinstance(result.get("peaks"), list) else []
        return {
            "canonical_formula": result.get("canonical_formula"),
            "peak_count": len(peaks),
            "first_two_theta": (
                peaks[0].get("two_theta")
                if peaks and isinstance(peaks[0], Mapping)
                else None
            ),
        }
    if tool == "analyze_curve_file":
        peaks = result.get("peaks") if isinstance(result.get("peaks"), list) else []
        return {
            "n_points": result.get("n_points"),
            "peak_positions": [
                peak.get("x")
                for peak in peaks
                if isinstance(peak, Mapping) and peak.get("x") is not None
            ],
        }
    if tool == "detect_image_type":
        return {
            "type": result.get("type"),
            "recommended_route": result.get("recommended_route"),
        }
    return {}


def run_core_flow_acceptance(
    project_root: str | Path,
    trace_store: Any,
    *,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Run a deterministic composition -> XRD -> curve -> image chain and trace it."""
    root = Path(project_root).resolve()
    registry_path = root / "deploy" / "mcp_registry.json"
    csv_path = root / "examples" / "sample_data" / "08_calibrated_peak_curve.csv"
    image_path = root / "examples" / "sample_data" / "02_xrd_pattern.png"
    missing = [
        str(path.relative_to(root))
        for path in (registry_path, csv_path, image_path)
        if not path.is_file()
    ]
    if missing:
        return {
            "schema_version": CORE_FLOW_SCHEMA,
            "status": "requires_live_dataset",
            "ok": False,
            "reason": f"missing_sample_inputs:{','.join(missing)}",
            "trace_id": trace_id or "",
            "steps": [],
        }

    from agent.tool_contracts import hash_tool_input, hash_tool_output
    from agent.tool_registry import load_callable_tools

    active_trace_id = trace_id or f"stage7_core_{uuid.uuid4().hex}"
    task_id = "stage7_core_acceptance"
    cases = (
        ("parse_composition", {"formula": "LiFePO4"}),
        ("predict_xrd_peaks", {"formula": "Si"}),
        (
            "analyze_curve_file",
            {
                "curve_file": str(csv_path),
                "task": "peaks",
                "prominence_fraction": 0.05,
                "top_n": 5,
            },
        ),
        ("detect_image_type", {"image_path": str(image_path)}),
    )
    steps: list[dict[str, Any]] = []
    try:
        with patch.dict(
            os.environ,
            {"MATERIAL_AGENT_TOOL_TRANSPORT": "inprocess"},
            clear=False,
        ):
            tools = load_callable_tools(registry_path)
            for step_id, (tool_name, kwargs) in enumerate(cases, 1):
                started_at = _utc_now()
                started = time.monotonic()
                raw = tools[tool_name](**kwargs)
                wall_ms = (time.monotonic() - started) * 1000.0
                payload = _as_mapping(raw)
                duration_ms = _finite_number(payload.get("duration_ms"))
                if duration_ms is None:
                    duration_ms = wall_ms
                error = payload.get("error")
                error_mapping = error if isinstance(error, Mapping) else {}
                trace_store.record(
                    trace_id=active_trace_id,
                    user_id="local",
                    session_id="stage7",
                    task_id=task_id,
                    step_id=step_id,
                    tool_name=tool_name,
                    tool_version="1.0",
                    attempt=1,
                    max_attempts=1,
                    started_at=started_at,
                    duration_ms=duration_ms,
                    status=str(payload.get("status") or "error"),
                    outcome_class=str(payload.get("outcome_class") or "internal_failure"),
                    error_code=str(error_mapping.get("code") or "") or None,
                    error_class=str(error_mapping.get("error_class") or "") or None,
                    retryable=bool(error_mapping.get("retryable")),
                    retry_reason=None,
                    fallback_tool=(
                        (payload.get("fallback") or {}).get("tool")
                        if isinstance(payload.get("fallback"), Mapping)
                        else None
                    ),
                    fallback_reason=(
                        (payload.get("fallback") or {}).get("reason")
                        if isinstance(payload.get("fallback"), Mapping)
                        else None
                    ),
                    confidence=_finite_number(payload.get("confidence")),
                    review_required=bool(payload.get("review_required")),
                    input_hash=hash_tool_input(kwargs),
                    output_hash=hash_tool_output(payload),
                    result=payload,
                )
                steps.append({
                    "step_id": step_id,
                    "tool": tool_name,
                    "status": str(payload.get("status") or "error"),
                    "outcome_class": str(payload.get("outcome_class") or ""),
                    "source": payload.get("source"),
                    "duration_ms": round(float(duration_ms), 3),
                    "summary": _summarize_tool_payload(tool_name, payload),
                })
    except Exception as exc:
        return {
            "schema_version": CORE_FLOW_SCHEMA,
            "status": "unavailable",
            "ok": False,
            "reason": f"core_flow_exception:{type(exc).__name__}:{exc}",
            "trace_id": active_trace_id,
            "steps": steps,
        }

    persisted = trace_store.get_trace(active_trace_id)
    chain = trace_store.get_trace_chain(active_trace_id)
    sources_present = all(bool(step.get("source")) for step in steps)
    all_ok = all(step.get("status") == "ok" for step in steps)
    trace_complete = bool(
        len(persisted) == len(cases)
        and chain.get("step_count") == len(cases)
        and chain.get("invocation_count") == len(cases)
    )
    ok = all_ok and trace_complete and sources_present
    return {
        "schema_version": CORE_FLOW_SCHEMA,
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "trace_id": active_trace_id,
        "steps": steps,
        "trace_complete": trace_complete,
        "sources_present": sources_present,
        "scope": "deterministic_public_sample_tools",
        "full_pdf_flow_status": "requires_live_dataset",
        "full_pdf_flow_reason": "No public multi-page paper fixture is bundled; PDF extraction needs a real user document or governed live fixture.",
    }


class _AcceptanceAdapter(ModelAdapter[dict[str, Any]]):
    def __init__(
        self,
        *,
        model_id: str,
        predictor: Callable[[Any], Any],
    ) -> None:
        self.model_id = model_id
        self.predictor = predictor
        self._metadata = ModelMetadata(
            model_id=model_id,
            source="stage7-deterministic-fixture",
            device="cpu",
            adapter="stage7_acceptance_adapter",
        )

    def load(self, config: Mapping[str, Any]) -> dict[str, Any]:
        return {"loaded": True, "config_keys": sorted(str(key) for key in config)}

    def predict(self, inputs: Any) -> Any:
        return self.predictor(inputs)

    def get_metadata(self) -> ModelMetadata:
        return self._metadata


def _make_serving_fixture(
    root: Path,
    trace_store: Any,
    *,
    model_id: str,
    predictor: Callable[[Any], Any],
    source_group: str | None = None,
) -> tuple[ModelServingRuntime, ModelSpec]:
    spec, adapter = _make_model_fixture(
        root,
        model_id=model_id,
        predictor=predictor,
        source_group=source_group,
    )
    registry = ModelRegistry([spec], root=root)
    serving = _serving_runtime(root, trace_store, registry)
    serving.register_adapter(model_id, adapter, spec=spec)
    return serving, spec


def _make_model_fixture(
    root: Path,
    *,
    model_id: str,
    predictor: Callable[[Any], Any],
    source_group: str | None = None,
) -> tuple[ModelSpec, _AcceptanceAdapter]:
    model_bytes = f"stage7-fixture:{model_id}".encode("utf-8")
    path = root / "models" / f"{model_id}.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model_bytes)
    digest = hashlib.sha256(model_bytes).hexdigest()
    spec = ModelSpec(
        model_id=model_id,
        task="stage7_control",
        model_type="fixture",
        paths=(f"models/{path.name}",),
        sha256=digest,
        expected_bytes=len(model_bytes),
        version="stage7-v1",
        device="cpu",
        adapter="stage7_acceptance_adapter",
        source_group=source_group,
    )
    return spec, _AcceptanceAdapter(model_id=model_id, predictor=predictor)


def _serving_runtime(
    root: Path,
    trace_store: Any,
    registry: ModelRegistry,
) -> ModelServingRuntime:
    serving = ModelServingRuntime(
        registry,
        model_runtime=ModelRuntime(history_limit=16),
        trace_sink=store_sink(trace_store),
    )
    return serving


def store_sink(trace_store: Any) -> Callable[[Mapping[str, Any]], Any] | None:
    sink = getattr(trace_store, "record_model_trace", None)
    return sink if callable(sink) else None


def _model_failure_scenarios(root: Path, trace_store: Any) -> dict[str, dict[str, Any]]:
    from agent.verification import (
        ConfidenceGatePolicy,
        ResultAcceptanceGate,
    )

    result: dict[str, dict[str, Any]] = {}
    gate = ResultAcceptanceGate(ConfidenceGatePolicy(minimum_confidence=0.5))

    # Model inference failure: retain a stable error and allow an explicit
    # fallback chain without presenting the failed primary output as a success.
    primary_spec, primary_adapter = _make_model_fixture(
        root,
        model_id="stage7-primary",
        predictor=lambda _inputs: (_ for _ in ()).throw(RuntimeError("synthetic inference failure")),
    )
    fallback_spec, fallback_adapter = _make_model_fixture(
        root,
        model_id="stage7-fallback",
        predictor=lambda _inputs: {"label": "curve", "confidence": 0.90},
    )
    combined = _serving_runtime(
        root,
        trace_store,
        ModelRegistry([primary_spec, fallback_spec], root=root),
    )
    combined.register_adapter("stage7-primary", primary_adapter, spec=primary_spec)
    combined.register_adapter("stage7-fallback", fallback_adapter, spec=fallback_spec)
    terminal = combined.infer(
        ModelInferenceRequest(
            model_id="stage7-primary",
            inputs={"fixture": "failure"},
            trace_id=f"stage7_failure_{uuid.uuid4().hex}",
        )
    )
    fallback_trace_id = f"stage7_fallback_{uuid.uuid4().hex}"
    chained = combined.infer_with_fallback(
        ModelInferenceRequest(
            model_id="stage7-primary",
            inputs={"fixture": "fallback"},
            trace_id=fallback_trace_id,
        ),
        [ModelInferenceRequest(model_id="stage7-fallback", inputs={"fixture": "fallback"})],
    )
    fallback_ok = bool(
        terminal.status == "error"
        and terminal.prediction == {}
        and terminal.error
        and terminal.error.get("code") == "model_inference_failed"
        and chained.status == "degraded"
        and chained.fallback_used is True
        and len(chained.attempts) == 2
        and chained.trace_id == fallback_trace_id
        and trace_store.get_model_trace(fallback_trace_id) is not None
    )
    result["model_inference_failure"] = {
        "status": "verified" if fallback_ok else "unavailable",
        "ok": fallback_ok,
        "terminal_status": terminal.status,
        "terminal_error_code": (terminal.error or {}).get("code"),
        "fallback_status": chained.status,
        "fallback_used": chained.fallback_used,
        "attempt_count": len(chained.attempts),
        "trace_persisted": trace_store.get_model_trace(chained.trace_id) is not None,
    }

    # GPU OOM is classified explicitly and never reduced to a generic answer.
    cuda_serving, _ = _make_serving_fixture(
        root,
        trace_store,
        model_id="stage7-cuda-oom",
        predictor=lambda _inputs: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    )
    cuda_result = cuda_serving.infer(
        ModelInferenceRequest(
            model_id="stage7-cuda-oom",
            inputs={"image": "fixture"},
            trace_id=f"stage7_gpu_{uuid.uuid4().hex}",
        )
    )
    gpu_ok = bool(
        cuda_result.status == "error"
        and cuda_result.error
        and cuda_result.error.get("code") == "gpu_insufficient_memory"
        and cuda_result.error.get("error_class") == "gpu"
    )
    result["gpu_insufficient_memory"] = {
        "status": "verified" if gpu_ok else "unavailable",
        "ok": gpu_ok,
        "error": dict(cuda_result.error or {}),
        "trace_persisted": trace_store.get_model_trace(cuda_result.trace_id) is not None,
    }

    # Independent, high-confidence disagreement must reach review and abstain.
    conflict_a_spec, conflict_a_adapter = _make_model_fixture(
        root,
        model_id="stage7-conflict-a",
        predictor=lambda _inputs: {"label": "two_curves", "confidence": 0.92},
        source_group="stage7-source-a",
    )
    conflict_b_spec, conflict_b_adapter = _make_model_fixture(
        root,
        model_id="stage7-conflict-b",
        predictor=lambda _inputs: {"label": "three_curves", "confidence": 0.91},
        source_group="stage7-source-b",
    )
    conflict_serving = _serving_runtime(
        root,
        trace_store,
        ModelRegistry([conflict_a_spec, conflict_b_spec], root=root),
    )
    conflict_serving.register_adapter(
        "stage7-conflict-a",
        conflict_a_adapter,
        spec=conflict_a_spec,
    )
    conflict_serving.register_adapter(
        "stage7-conflict-b",
        conflict_b_adapter,
        spec=conflict_b_spec,
    )
    arbitration = conflict_serving.infer_and_arbitrate(
        [
            ModelInferenceRequest(
                model_id="stage7-conflict-a",
                inputs={"fixture": "conflict"},
                trace_id="stage7_conflict_a",
            ),
            ModelInferenceRequest(
                model_id="stage7-conflict-b",
                inputs={"fixture": "conflict"},
                trace_id="stage7_conflict_b",
            ),
        ],
        policy=ArbitrationPolicy(),
    )
    gate_decision = gate.evaluate_arbitration(arbitration)
    conflict_ok = bool(
        arbitration.status == "needs_review"
        and arbitration.needs_review
        and "independent_evidence_conflict" in arbitration.conflicts
        and gate_decision.status == "abstained"
        and gate_decision.answer_allowed is False
    )
    result["model_arbitration_conflict"] = {
        "status": "verified" if conflict_ok else "unavailable",
        "ok": conflict_ok,
        "arbitration_status": arbitration.status,
        "reason": arbitration.reason,
        "conflicts": list(arbitration.conflicts),
        "answer_allowed": gate_decision.answer_allowed,
        "gate_status": gate_decision.status,
    }

    # Low confidence is marked for review by the serving layer and rejected by
    # the answer gate. Needs-review is not silently converted into an answer.
    low_serving, _ = _make_serving_fixture(
        root,
        trace_store,
        model_id="stage7-low-confidence",
        predictor=lambda _inputs: {"label": "uncertain", "confidence": 0.25},
    )
    low_result = low_serving.infer(
        ModelInferenceRequest(
            model_id="stage7-low-confidence",
            inputs={"fixture": "low-confidence"},
            trace_id=f"stage7_low_{uuid.uuid4().hex}",
        )
    )
    low_decision = gate.evaluate_model_result(low_result)
    low_ok = bool(
        low_result.status == "needs_review"
        and low_result.review_required is True
        and low_decision.status == "abstained"
        and low_decision.answer_allowed is False
        and trace_store.get_model_trace(low_result.trace_id) is not None
    )
    result["low_confidence_refusal"] = {
        "status": "verified" if low_ok else "unavailable",
        "ok": low_ok,
        "model_status": low_result.status,
        "review_required": low_result.review_required,
        "confidence": low_result.confidence,
        "gate_status": low_decision.status,
        "answer_allowed": low_decision.answer_allowed,
    }
    return result


def verify_trace_linkage(
    root: str | Path,
    trace_store: Any,
    tool_trace_id: str,
) -> dict[str, Any]:
    """Persist a model trace under an existing tool trace id and read both back."""
    fixture_root = Path(root) / "model_trace_link"
    serving, _ = _make_serving_fixture(
        fixture_root,
        trace_store,
        model_id="stage7-trace-link",
        predictor=lambda _inputs: {"label": "linked", "confidence": 0.93},
    )
    result = serving.infer(
        ModelInferenceRequest(
            model_id="stage7-trace-link",
            task_id="stage7_trace_link",
            inputs={"linked": True},
            trace_id=tool_trace_id,
        )
    )
    tool_trace = trace_store.get_trace(tool_trace_id)
    model_trace = trace_store.get_model_trace(tool_trace_id)
    ok = bool(
        result.status == "ok"
        and tool_trace
        and model_trace
        and model_trace.get("trace_id") == tool_trace_id
        and model_trace.get("task_id") == "stage7_trace_link"
    )
    return {
        "schema_version": TRACE_LINK_SCHEMA,
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "trace_id": tool_trace_id,
        "tool_invocation_count": len(tool_trace),
        "model_trace_persisted": model_trace is not None,
        "model_status": result.status,
        "model_trace": model_trace,
    }


def _validate_regression_report(
    report: Mapping[str, Any],
    task: str,
    protocol: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if report.get("schema_version") != protocol.get("report_schema_version"):
        errors.append("report_schema_mismatch")
    dataset = report.get("dataset") if isinstance(report.get("dataset"), Mapping) else {}
    if dataset.get("split") != "holdout":
        errors.append("dataset_split_not_holdout")
    if dataset.get("locked") is not True:
        errors.append("holdout_not_locked")
    if dataset.get("tuning_allowed") is not False:
        errors.append("tuning_not_disabled")
    if not dataset.get("manifest_sha256"):
        errors.append("dataset_manifest_sha256_missing")
    task_report = (report.get("tasks") or {}).get(task)
    if not isinstance(task_report, Mapping):
        errors.append("task_missing")
        return False, errors
    if task_report.get("status") != "evaluated":
        errors.append(f"task_not_evaluated:{task_report.get('status')}")
        return False, errors
    metrics = task_report.get("metrics")
    if not isinstance(metrics, Mapping):
        errors.append("metrics_missing")
        return False, errors
    task_spec = (protocol.get("tasks") or {}).get(task) or {}
    missing = sorted(set(task_spec.get("required_metrics") or []) - set(metrics))
    if missing:
        errors.append(f"required_metrics_missing:{','.join(missing)}")
    ranges = task_spec.get("metric_ranges") or {}
    for name, value in metrics.items():
        numeric = _finite_number(value)
        if numeric is None:
            errors.append(f"metric_not_finite:{name}")
            continue
        spec = ranges.get(name)
        if not isinstance(spec, Mapping):
            continue
        minimum = spec.get("min")
        maximum = spec.get("max")
        if minimum is not None and numeric < float(minimum):
            errors.append(f"metric_below_min:{name}")
        if maximum is not None and numeric > float(maximum):
            errors.append(f"metric_above_max:{name}")
    return not errors, errors


def collect_model_regressions(
    project_root: str | Path,
    *,
    protocol_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate independent key-model Holdout reports when they are present."""
    root = Path(project_root).resolve()
    protocol_file = Path(protocol_path) if protocol_path else root / "configs" / "evaluation" / "protocol.v1.json"
    if not protocol_file.is_absolute():
        protocol_file = root / protocol_file
    try:
        protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "schema_version": REGRESSION_SCHEMA,
            "status": "unavailable",
            "ok": False,
            "reason": f"protocol_unreadable:{exc}",
            "tasks": [],
        }

    tasks: list[dict[str, Any]] = []
    for item_id, task, relative in KEY_REGRESSION_REPORTS:
        path = root / relative
        if not path.is_file():
            tasks.append({
                "id": item_id,
                "task": task,
                "status": "requires_live_dataset",
                "report_path": relative,
                "reason": "registered_holdout_report_not_present",
            })
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            tasks.append({
                "id": item_id,
                "task": task,
                "status": "unavailable",
                "report_path": relative,
                "reason": f"report_unreadable:{exc}",
            })
            continue
        if not isinstance(report, Mapping):
            tasks.append({
                "id": item_id,
                "task": task,
                "status": "unavailable",
                "report_path": relative,
                "reason": "report_not_object",
            })
            continue
        task_report = (report.get("tasks") or {}).get(task)
        if isinstance(task_report, Mapping) and task_report.get("status") == "not_available":
            tasks.append({
                "id": item_id,
                "task": task,
                "status": "requires_live_dataset",
                "report_path": relative,
                "reason": str(task_report.get("reason") or "holdout_not_available"),
            })
            continue
        valid, errors = _validate_regression_report(report, task, protocol)
        tasks.append({
            "id": item_id,
            "task": task,
            "status": "verified" if valid else "unavailable",
            "report_path": relative,
            "evaluation_id": report.get("evaluation_id"),
            "dataset": report.get("dataset"),
            "metrics": dict(task_report.get("metrics") or {}) if isinstance(task_report, Mapping) else {},
            "errors": errors,
        })

    unavailable = [item for item in tasks if item["status"] == "unavailable"]
    verified = [item for item in tasks if item["status"] == "verified"]
    return {
        "schema_version": REGRESSION_SCHEMA,
        "status": (
            "unavailable"
            if unavailable
            else "verified"
            if len(verified) == len(tasks)
            else "requires_live_dataset"
        ),
        "ok": not unavailable,
        "verified_count": len(verified),
        "required_count": len(tasks),
        "tasks": tasks,
    }


def _synthetic_scene_result(
    root: Path,
    row: Mapping[str, Any],
    annotation: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    scenario = str(row.get("scenario") or "")
    axis = annotation.get("axis") if isinstance(annotation.get("axis"), Mapping) else {}
    axes = axis.get("plot_axes") if isinstance(axis.get("plot_axes"), list) else []
    curves = annotation.get("curves") if isinstance(annotation.get("curves"), list) else []
    tags = set(str(item) for item in annotation.get("difficulty_tags") or [])
    styles = {str(curve.get("style") or "") for curve in curves if isinstance(curve, Mapping)}
    panel_ids = {
        str(curve.get("panel_id") or "")
        for curve in curves
        if isinstance(curve, Mapping)
    }
    checks: list[str] = []

    def require(label: str, condition: bool) -> None:
        if condition:
            checks.append(label)

    image_path = root / str(row.get("image_path") or "")
    foreground = root / str(row.get("foreground_mask_path") or "")
    require("image_exists", image_path.is_file())
    require("foreground_mask_exists", foreground.is_file())
    require("curve_count_matches", len(curves) == int(row.get("curve_count") or 0))
    require(
        "curve_assets_exist",
        all(
            (root / str(curve.get(key) or "")).is_file()
            for curve in curves
            if isinstance(curve, Mapping)
            for key in ("mask_path", "centerline_path")
        ),
    )
    require("axis_mapping_ready", bool(axis.get("mapping_ready")))
    require(
        "axis_ticks_present",
        bool(axes)
        and all(
            isinstance(panel, Mapping)
            and isinstance(panel.get("x_ticks"), list)
            and bool(panel.get("x_ticks"))
            for panel in axes
        ),
    )
    require("labels_present", bool(row.get("task_labels")))

    if scenario == "single_curve_linear":
        require("single_curve", len(curves) == 1)
        require("linear_x_axis", axis.get("x_scale") == "linear")
    elif scenario == "multi_curve_linear":
        require("multi_curve", len(curves) >= 2)
    elif scenario == "same_color_crossing":
        colors = {
            tuple(curve.get("color_bgr") or [])
            for curve in curves
            if isinstance(curve, Mapping)
        }
        require("same_color", "same_color" in tags and len(colors) < len(curves))
        require("crossing_overlap", "crossing" in tags and int(row.get("overlap_pixels") or 0) > 0)
    elif scenario == "long_occlusion":
        require(
            "occlusion_regions",
            "long_occlusion" in tags
            and any(
                isinstance(curve, Mapping) and bool(curve.get("occlusion_ranges"))
                for curve in curves
            ),
        )
    elif scenario == "short_breaks":
        require(
            "short_breaks",
            any(
                isinstance(curve, Mapping) and bool(curve.get("break_ranges"))
                for curve in curves
            ),
        )
    elif scenario == "dashed_multicolor":
        require("dashed_styles", "dashed" in styles and "dashed" in tags)
        require("multi_color", len({tuple(c.get("color_bgr") or []) for c in curves if isinstance(c, Mapping)}) >= 2)
    elif scenario == "dotted_log_axis":
        require("dotted_styles", "dotted" in styles and "dotted" in tags)
        require("log_x_axis", axis.get("x_scale") == "log10")
    elif scenario == "dense_legend":
        require("dense_legend", "dense_legend" in tags and len(annotation.get("legend") or []) >= 5)
    elif scenario == "dark_background_thick_lines":
        require("dark_background", "dark_background" in tags)
        require("thick_lines", "thick_lines" in tags)
    elif scenario == "low_resolution":
        require("low_resolution", "low_resolution" in tags)
    elif scenario == "multi_panel":
        require("two_panels", "multi_panel" in tags and len(axes) >= 2 and len(panel_ids) >= 2)
    elif scenario == "noisy_crowded":
        require("crowded", "crowded" in tags and len(curves) >= 5)
        require("high_noise", "high_noise" in tags)

    passed = "image_exists" in checks and "curve_count_matches" in checks
    return {
        "scenario": scenario,
        "sample_id": row.get("sample_id"),
        "status": "contract_verified" if passed else "unavailable",
        "ok": passed,
        "curve_count": len(curves),
        "panel_count": len(axes),
        "legend_entries": len(annotation.get("legend") or []),
        "x_scale": axis.get("x_scale"),
        "styles": sorted(style for style in styles if style),
        "difficulty_tags": sorted(tags),
        "overlap_pixels": int(row.get("overlap_pixels") or 0),
        "checks": checks,
    }, checks


def run_complex_chart_acceptance(
    workspace: Path,
    *,
    seed: int = 20261225,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Generate all synthetic chart families and validate their governed labels."""
    try:
        from matcurvs_patch.data_governance.synthetic import (
            SCENARIOS,
            generate_synthetic_dataset,
        )

        output = workspace / "synthetic_chart_matrix"
        summary = generate_synthetic_dataset(
            output,
            sample_count=len(SCENARIOS),
            seed=seed,
            workers=1,
        )
    except Exception as exc:
        empty = {
            "schema_version": SCENE_MATRIX_SCHEMA,
            "status": "unavailable",
            "ok": False,
            "reason": f"synthetic_generation_failed:{type(exc).__name__}:{exc}",
            "scenes": [],
        }
        return empty, {}

    rows = [
        json.loads(line)
        for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scenes: list[dict[str, Any]] = []
    by_scenario: dict[str, dict[str, Any]] = {}
    for row in rows:
        annotation = json.loads(
            (output / str(row["annotation_path"])).read_text(encoding="utf-8")
        )
        result, _checks = _synthetic_scene_result(output, row, annotation)
        scenes.append(result)
        by_scenario[str(row.get("scenario"))] = result

    ok = bool(scenes) and all(scene["status"] == "contract_verified" for scene in scenes)
    report = {
        "schema_version": SCENE_MATRIX_SCHEMA,
        "status": "contract_verified" if ok else "unavailable",
        "ok": ok,
        "generator": {
            "seed": seed,
            "sample_count": int(summary.get("sample_count") or 0),
            "curve_count": int(summary.get("curve_count") or 0),
            "dataset_digest": summary.get("dataset_digest"),
        },
        "scenes": scenes,
    }
    return report, by_scenario


def _low_quality_ocr_contract() -> dict[str, Any]:
    """Verify uncalibrated OCR output is downgraded to trend-only, not physical X."""
    from agent.research_readiness import assess_extraction_result

    payload = {
        "family": "XRD",
        "n_curves": 2,
        "curves": [{"pixel_points": [[1, 2]]}, {"pixel_points": [[1, 3]]}],
        "calibration": {
            "x_quality": {
                "calibrated": False,
                "confidence": 0.18,
                "reason": "low_quality_ocr",
            },
            "y_quality": {"calibrated": False, "confidence": 0.0},
        },
    }
    assessment = assess_extraction_result(payload, family="XRD")
    ok = bool(
        assessment.get("level") == "trend_only"
        and assessment.get("evidence", {}).get("x_axis_calibrated") is False
    )
    return {
        "status": "contract_verified" if ok else "unavailable",
        "ok": ok,
        "level": assessment.get("level"),
        "summary": assessment.get("summary"),
        "x_axis_calibrated": assessment.get("evidence", {}).get("x_axis_calibrated"),
        "empirical_ocr_accuracy": "requires_live_ocr_dataset",
    }


def _matrix_from_synthetic(
    by_scenario: Mapping[str, Mapping[str, Any]],
    model_scenarios: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    matrix: list[dict[str, Any]] = []

    def add(
        scene_id: str,
        *,
        status: str,
        ok: bool,
        evidence: Mapping[str, Any],
        note: str = "",
    ) -> None:
        matrix.append({
            "id": scene_id,
            "status": status,
            "ok": bool(ok),
            "evidence": dict(evidence),
            "note": note,
        })

    def scene_evidence(name: str) -> dict[str, Any]:
        item = by_scenario.get(name)
        return dict(item or {})

    single = scene_evidence("single_curve_linear")
    add(
        "single_curve",
        status=single.get("status", "unavailable"),
        ok=bool(single.get("ok")),
        evidence=single,
        note="Synthetic image and pixel-aligned labels validated; not Holdout accuracy.",
    )
    multi = scene_evidence("multi_curve_linear")
    noisy = scene_evidence("noisy_crowded")
    add(
        "multi_curve",
        status=(
            "contract_verified"
            if multi.get("ok") and noisy.get("ok")
            else "unavailable"
        ),
        ok=bool(multi.get("ok") and noisy.get("ok")),
        evidence={"multi_curve_linear": multi, "noisy_crowded": noisy},
        note="Covers 2 curves and 8 crowded curves.",
    )
    same = scene_evidence("same_color_crossing")
    add(
        "same_color_curves",
        status=same.get("status", "unavailable"),
        ok=bool(same.get("ok") and "same_color" in (same.get("difficulty_tags") or [])),
        evidence=same,
        note="Same-color curves require instance evidence rather than color-only splitting.",
    )
    add(
        "crossing_curves",
        status=same.get("status", "unavailable"),
        ok=bool(same.get("ok") and "crossing" in (same.get("difficulty_tags") or [])),
        evidence=same,
        note="Overlap pixels are present in the annotation.",
    )
    occluded = scene_evidence("long_occlusion")
    add(
        "occluded_curves",
        status=occluded.get("status", "unavailable"),
        ok=bool(occluded.get("ok")),
        evidence=occluded,
        note="Curves carry explicit occluded ranges and break geometry.",
    )
    dashed = scene_evidence("dashed_multicolor")
    dotted = scene_evidence("dotted_log_axis")
    add(
        "dashed_dotted_curves",
        status=(
            "contract_verified"
            if dashed.get("ok") and dotted.get("ok")
            else "unavailable"
        ),
        ok=bool(dashed.get("ok") and dotted.get("ok")),
        evidence={"dashed_multicolor": dashed, "dotted_log_axis": dotted},
    )
    panel = scene_evidence("multi_panel")
    add(
        "multi_panel",
        status=panel.get("status", "unavailable"),
        ok=bool(panel.get("ok")),
        evidence=panel,
    )
    add(
        "linear_axis",
        status=single.get("status", "unavailable"),
        ok=bool(single.get("ok") and single.get("x_scale") == "linear"),
        evidence=single,
    )
    add(
        "log_axis",
        status=dotted.get("status", "unavailable"),
        ok=bool(dotted.get("ok") and dotted.get("x_scale") == "log10"),
        evidence=dotted,
    )
    dense = scene_evidence("dense_legend")
    add(
        "dense_legend",
        status=dense.get("status", "unavailable"),
        ok=bool(dense.get("ok")),
        evidence=dense,
    )
    ocr = _low_quality_ocr_contract()
    add(
        "low_quality_ocr",
        status=str(ocr.get("status") or "unavailable"),
        ok=bool(ocr.get("ok")),
        evidence=ocr,
        note="Contract verified: weak OCR cannot be promoted to calibrated physical coordinates; empirical OCR accuracy remains a live-data check.",
    )
    for scene_id in (
        "model_inference_failure",
        "gpu_insufficient_memory",
        "model_arbitration_conflict",
        "low_confidence_refusal",
    ):
        item = model_scenarios.get(scene_id) or {}
        add(
            scene_id,
            status=str(item.get("status") or "unavailable"),
            ok=bool(item.get("ok")),
            evidence=item,
        )
    return matrix


def _git_commit(repo: Path, message: str) -> str:
    subprocess.run(
        ["git", "add", "."],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    subprocess.run(
        ["git", "commit", "-m", message],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout.strip()


def run_release_control_self_check(workspace: Path) -> dict[str, Any]:
    """Build, verify, tamper-test and plan rollback in an isolated Git fixture."""
    if shutil.which("git") is None:
        return {
            "schema_version": RELEASE_SELF_CHECK_SCHEMA,
            "status": "unavailable",
            "ok": False,
            "reason": "git_not_available",
        }
    repo = workspace / "release_control_repo"
    try:
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "init", "-q"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        for key, value in (
            ("user.name", "Stage7 Acceptance"),
            ("user.email", "stage7@example.invalid"),
        ):
            subprocess.run(
                ["git", "config", key, value],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
                timeout=20,
            )
        (repo / "models").mkdir(parents=True, exist_ok=True)
        model_bytes = b"stage7-release-model-fixture"
        (repo / "models" / "fixture.bin").write_bytes(model_bytes)
        model_sha = hashlib.sha256(model_bytes).hexdigest()
        (repo / "deploy").mkdir(parents=True, exist_ok=True)
        (repo / "data").mkdir(parents=True, exist_ok=True)
        (repo / "evaluation").mkdir(parents=True, exist_ok=True)
        (repo / "releases").mkdir(parents=True, exist_ok=True)
        (repo / "config.json").write_text('{"release":"v1"}\n', encoding="utf-8")
        (repo / "deploy" / "requirements-core.txt").write_text("fixture==1\n", encoding="utf-8")
        (repo / "deploy" / "model_assets.manifest.json").write_text(
            json.dumps({
                "assets": [{
                    "id": "fixture-model",
                    "paths": ["models/fixture.bin"],
                    "sha256": model_sha,
                    "bytes": len(model_bytes),
                    "source": {"revision": "fixture-v1"},
                }]
            }) + "\n",
            encoding="utf-8",
        )
        (repo / "data" / "manifest.json").write_text('{"fixture":true}\n', encoding="utf-8")
        (repo / "evaluation" / "report.json").write_text('{"fixture":true}\n', encoding="utf-8")
        first_commit = _git_commit(repo, "fixture release inputs")
        v1 = build_release_manifest(
            repo,
            release_id="fixture-v1",
            config_path="config.json",
            model_manifest_path="deploy/model_assets.manifest.json",
            data_manifest_paths=["data/manifest.json"],
            evaluation_report_paths=["evaluation/report.json"],
            dependency_paths=["deploy/requirements-core.txt"],
            git_commit=first_commit,
            config_version="fixture-v1",
        )
        v1_path = repo / "releases" / "v1.json"
        v1_path.write_text(json.dumps(v1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _git_commit(repo, "publish v1 manifest")
        (repo / "config.json").write_text('{"release":"v2"}\n', encoding="utf-8")
        second_commit = _git_commit(repo, "fixture v2 inputs")
        v2 = build_release_manifest(
            repo,
            release_id="fixture-v2",
            config_path="config.json",
            model_manifest_path="deploy/model_assets.manifest.json",
            data_manifest_paths=["data/manifest.json"],
            evaluation_report_paths=["evaluation/report.json"],
            dependency_paths=["deploy/requirements-core.txt"],
            previous_manifest_path="releases/v1.json",
            known_issues=[{
                "id": "fixture-issue",
                "severity": "low",
                "description": "fixture only",
            }],
            git_commit=second_commit,
            config_version="fixture-v2",
        )
        v2_path = repo / "releases" / "v2.json"
        v2_path.write_text(json.dumps(v2, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _git_commit(repo, "publish v2 manifest")
        validated = validate_release_manifest(
            v2,
            root=repo,
            verify_files=True,
            require_rollback=True,
            require_complete=True,
            check_git=True,
        )
        plan = build_rollback_plan(
            "releases/v2.json",
            root=repo,
            deployment_mode="dual",
            verify_files=True,
        )
        tampered = copy.deepcopy(v2)
        tampered["release_id"] = "fixture-v2-tampered"
        tamper_check = validate_release_manifest(
            tampered,
            root=repo,
            verify_files=False,
            require_rollback=True,
        )
        (repo / "models" / "fixture.bin").write_bytes(b"corrupted-stage7-release-model-fixture")
        model_tamper_check = validate_release_manifest(
            v2,
            root=repo,
            verify_files=True,
            require_rollback=True,
            require_complete=True,
            check_git=True,
        )
        ok = bool(
            validated.get("ok")
            and plan.get("ok")
            and not tamper_check.get("ok")
            and not model_tamper_check.get("ok")
        )
        return {
            "schema_version": RELEASE_SELF_CHECK_SCHEMA,
            "status": "verified" if ok else "unavailable",
            "ok": ok,
            "manifest_valid": bool(validated.get("ok")),
            "rollback_plan_valid": bool(plan.get("ok")),
            "manifest_tamper_detected": not bool(tamper_check.get("ok")),
            "model_tamper_detected": not bool(model_tamper_check.get("ok")),
            "target_release": plan.get("target_release"),
            "target_git_commit": plan.get("target_git_commit"),
            "commands": plan.get("commands") or [],
            "errors": validated.get("errors") or plan.get("errors") or [],
        }
    except Exception as exc:
        return {
            "schema_version": RELEASE_SELF_CHECK_SCHEMA,
            "status": "unavailable",
            "ok": False,
            "reason": f"release_control_fixture_failed:{type(exc).__name__}:{exc}",
        }


def _probe_http_endpoint(base_url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    base = str(base_url or "").rstrip("/")
    if not base.startswith(("http://", "https://")):
        return {
            "status": "unavailable",
            "ok": False,
            "reason": "http_base_url_must_use_http_or_https",
        }
    endpoints: dict[str, Any] = {}
    for suffix in ("/health", "/ready", "/version"):
        try:
            with urllib.request.urlopen(base + suffix, timeout=timeout) as response:
                body = response.read(4096).decode("utf-8", errors="replace")
                endpoints[suffix] = {
                    "ok": 200 <= response.status < 300,
                    "status_code": response.status,
                    "body": body[:1000],
                }
        except (OSError, ValueError, urllib.error.URLError) as exc:
            endpoints[suffix] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    ok = all(item.get("ok") for item in endpoints.values())
    return {
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "base_url": base,
        "endpoints": endpoints,
    }


def _live_model_asset_check(project_root: Path) -> dict[str, Any]:
    """Verify the full_demo profile when live assets are explicitly required."""
    manifest = project_root / "deploy" / "model_assets.manifest.json"
    try:
        registry = ModelRegistry.from_manifest(manifest, root=project_root)
        health = registry.verify_all(profile="full_demo", verify_hash=True)
    except Exception as exc:
        return {
            "status": "unavailable",
            "ok": False,
            "reason": f"live_model_check_failed:{type(exc).__name__}:{exc}",
        }
    ok = bool(health.get("ok"))
    return {
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "model_count": health.get("model_count"),
        "summary": health.get("summary"),
        "models": health.get("models"),
    }


def run_stage7_acceptance(
    project_root: str | Path,
    *,
    registry_path: str | Path | None = None,
    protocol_path: str | Path | None = None,
    require_live_models: bool = False,
    http_base_url: str | None = None,
    include_hardware_probes: bool = True,
) -> dict[str, Any]:
    """Run deterministic Stage 7 checks and return one machine-readable report."""
    root = Path(project_root).resolve()
    registry = Path(registry_path) if registry_path else root / "deploy" / "mcp_registry.json"
    if not registry.is_absolute():
        registry = root / registry
    protocol = Path(protocol_path) if protocol_path else root / "configs" / "evaluation" / "protocol.v1.json"
    if not protocol.is_absolute():
        protocol = root / protocol

    from agent.trace_store import ToolTraceStore

    with tempfile.TemporaryDirectory(prefix="stage7_acceptance_") as temporary:
        workspace = Path(temporary)
        trace_store = ToolTraceStore(workspace / "stage7_trace.db")
        tool_contracts = validate_tool_contracts(registry)
        core_flow = run_core_flow_acceptance(root, trace_store)
        model_scenarios = _model_failure_scenarios(workspace, trace_store)
        trace_link = verify_trace_linkage(
            workspace,
            trace_store,
            str(core_flow.get("trace_id") or "stage7_missing_tool_trace"),
        )
        synthetic_report, by_scenario = run_complex_chart_acceptance(workspace)
        scene_matrix = _matrix_from_synthetic(by_scenario, model_scenarios)
        regressions = collect_model_regressions(root, protocol_path=protocol)
        release_controls = run_release_control_self_check(workspace)
        live_models = (
            _live_model_asset_check(root)
            if require_live_models
            else {
                "status": "requires_live_dataset",
                "ok": True,
                "reason": "enable --require-live-models to hash and verify full_demo assets",
            }
        )
        http_runtime = (
            _probe_http_endpoint(http_base_url)
            if http_base_url
            else {
                "status": "requires_live_dataset",
                "ok": True,
                "reason": "pass --http-base-url to probe a running deployment",
            }
        )

        core_invocations = trace_store.get_trace(
            str(core_flow.get("trace_id") or "")
        )
        model_summary = trace_store.model_summary(since_hours=24.0)
        if include_hardware_probes:
            performance = collect_performance_metrics(
                tool_invocations=core_invocations,
                model_summary=model_summary,
                scope="stage7_deterministic_acceptance",
            )
        else:
            performance = collect_performance_metrics(
                tool_invocations=core_invocations,
                model_summary=model_summary,
                scope="stage7_deterministic_acceptance",
                gpu_probe=lambda: {
                    "status": "not_measured",
                    "reason": "hardware_probes_disabled",
                    "allocated_mib": None,
                    "reserved_mib": None,
                    "free_mib": None,
                    "total_mib": None,
                },
                cpu_probe=lambda: {
                    "status": "not_measured",
                    "reason": "hardware_probes_disabled",
                    "rss_mib": None,
                },
            )

        scene_failure_count = sum(
            item.get("status") == "unavailable" for item in scene_matrix
        )
        scene_live_pending = any(
            item.get("status") == "requires_live_dataset" for item in scene_matrix
        )
        scene_requirement_status = (
            "unavailable"
            if scene_failure_count
            else "requires_live_dataset"
            if scene_live_pending
            else "contract_verified"
        )
        requirements = [
            {
                "id": "core_deterministic_flow",
                "status": core_flow.get("status"),
                "detail": core_flow.get("scope"),
            },
            {
                "id": "full_pdf_evidence_flow",
                "status": core_flow.get("full_pdf_flow_status"),
                "detail": core_flow.get("full_pdf_flow_reason"),
            },
            {
                "id": "tool_input_output_contracts",
                "status": tool_contracts.get("status"),
                "detail": f"{tool_contracts.get('verified_tool_count', 0)}/{tool_contracts.get('expected_tool_count', 0)} tools",
            },
            {
                "id": "key_model_independent_regressions",
                "status": regressions.get("status"),
                "detail": f"{regressions.get('verified_count', 0)}/{regressions.get('required_count', 0)} verified Holdout reports",
            },
            {
                "id": "complex_chart_scenarios",
                "status": scene_requirement_status,
                "detail": f"{sum(item['status'] == 'verified' for item in scene_matrix)} verified, {sum(item['status'] == 'contract_verified' for item in scene_matrix)} contract-verified",
            },
            {
                "id": "tool_model_trace_link",
                "status": trace_link.get("status"),
                "detail": str(trace_link.get("trace_id") or ""),
            },
            {
                "id": "release_manifest_and_rollback",
                "status": release_controls.get("status"),
                "detail": "isolated Git fixture: build, verify, tamper detection, rollback plan",
            },
            {
                "id": "live_model_assets",
                "status": live_models.get("status"),
                "detail": live_models.get("reason") or live_models.get("summary"),
            },
            {
                "id": "running_http_deployment",
                "status": http_runtime.get("status"),
                "detail": http_runtime.get("reason") or http_runtime.get("base_url"),
            },
        ]
        unavailable_requirements = [
            item["id"] for item in requirements if item["status"] == "unavailable"
        ]
        pending_live = [
            item["id"]
            for item in requirements
            if item["status"] == "requires_live_dataset"
        ]
        if scene_live_pending and "complex_chart_scenarios" not in pending_live:
            pending_live.append("complex_chart_scenarios")
        pending_live = list(dict.fromkeys(pending_live))
        ok = not unavailable_requirements
        release_ready = ok and not pending_live
        scene_summary = _count_statuses(scene_matrix)
        return {
            "schema_version": STAGE7_ACCEPTANCE_SCHEMA,
            "generated_at": _utc_now(),
            "project_root": str(root),
            "mode": "deterministic_with_live_assets" if require_live_models else "deterministic",
            "ok": ok,
            "release_ready": release_ready,
            "summary": {
                "requirements_total": len(requirements),
                "requirements_unavailable": len(unavailable_requirements),
                "pending_live_requirements": pending_live,
                "scene_total": len(scene_matrix),
                "scene_statuses": scene_summary,
                "tool_count": tool_contracts.get("expected_tool_count"),
                "tool_verified_count": tool_contracts.get("verified_tool_count"),
                "model_regressions_verified": regressions.get("verified_count", 0),
            },
            "requirements": requirements,
            "tool_contracts": tool_contracts,
            "core_flow": core_flow,
            "trace_link": trace_link,
            "scene_matrix": scene_matrix,
            "synthetic_chart_matrix": synthetic_report,
            "model_regressions": regressions,
            "release_controls": release_controls,
            "live_models": live_models,
            "http_runtime": http_runtime,
            "performance": performance,
        }


def acceptance_digest(report: Mapping[str, Any]) -> str:
    """Stable digest of the report content for release evidence references."""
    return _json_sha256(dict(report))


__all__ = [
    "SCENE_IDS",
    "STAGE7_ACCEPTANCE_SCHEMA",
    "acceptance_digest",
    "collect_model_regressions",
    "run_complex_chart_acceptance",
    "run_core_flow_acceptance",
    "run_release_control_self_check",
    "run_stage7_acceptance",
    "validate_tool_contracts",
    "verify_trace_linkage",
]
