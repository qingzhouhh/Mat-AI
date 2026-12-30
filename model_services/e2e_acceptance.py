"""Stage 12 end-to-end material AI acceptance with traceable boundaries.

This module composes the existing data service, model services, Agent tool
executor, verifier and trace bundle builder.  It does not add a second data
service, alter production weights or close the independent Stage 8 release
gate.
"""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request
import zipfile

from agent.execution import ToolExecutor
from agent.secret_safety import sanitize_value
from agent.tool_contracts import ToolErrorInfo, ToolResultEnvelope
from agent.tool_registry import load_tool_contracts, load_tool_policies
from agent.trace_store import ToolTraceStore
from agent.workflows.contracts import TaskRoute
from agent.workflows.trace_bundle import TraceBundleBuilder
from agent.workflows.verifier import AgentTaskVerifier
from materials_data_service.contracts import (
    LOCAL_AUDIT_ACCESS_MODE,
    PRODUCTION_ACCESS_MODE,
    relative_project_path,
)
from materials_data_service.service import (
    DEFAULT_JARVIS_ARCHIVE_REL,
    DEFAULT_MP_SUMMARY_REL,
    DEFAULT_STARRY_STAGING_REL,
    MaterialsDataService,
)
from matcurvs_patch.data_governance.external_data_audit import (
    iter_json_array_objects,
)
from model_services.active_learning import rank_review_queue
from model_services.bandgap import BandGapService
from model_services.common import now_iso, sha256_file, sha256_json
from model_services.mlip import MLIPService
from model_services.structure import CrystalStructureService


STAGE12_E2E_SCHEMA = "mat-ai/stage12-e2e-acceptance/v1"
STAGE12_SERVICE_HEALTH_SCHEMA = "mat-ai/stage12-service-health/v1"
STAGE12_RELEASE_CHECKLIST_SCHEMA = "mat-ai/stage12-release-checklist/v1"
STAGE12_TRACE_COLLECTION_SCHEMA = "mat-ai/stage12-trace-collection/v1"

REPORT_JSON_NAME = "stage12_e2e_execution.json"
REPORT_MD_NAME = "stage12_e2e_execution.md"
TRACE_BUNDLES_NAME = "stage12_trace_bundles.json"
SERVICE_HEALTH_NAME = "stage12_service_health.json"
RELEASE_CHECKLIST_NAME = "stage12_release_checklist.json"

TRACE_REQUIRED_FIELDS: tuple[str, ...] = (
    "task_id",
    "trace_id",
    "user_intent",
    "task_plan",
    "tool_calls",
    "model_calls",
    "input_artifacts",
    "output_artifacts",
    "evidence",
    "citations",
    "verification",
    "errors",
    "fallback_attempts",
    "final_status",
)

PROTECTED_RELATIVE_PATHS: tuple[str, ...] = (
    "config.json",
    "data/external/registry/stage9_2_3_external_dataset_registry.json",
    "data/reports/stage8/stage8_acceptance.json",
    "data/reports/stage11/stage11_research_task_execution.json",
    "data/reports/stage12/stage12_acceptance.json",
    "data/reports/stage12/active_learning_contract.json",
    "data/reports/stage12/bandgap_data_audit.json",
    "data/reports/stage12/bandgap_runtime_probe.json",
    "data/reports/stage12/mlip_availability.json",
    "data/reports/stage12/service_contracts.json",
    "data/reports/stage12/structure_runtime_probe.json",
)

_VERIFIED_SERVICE_STATUSES = frozenset({"verified", "ok", "contract_verified"})
_DEGRADED_SERVICE_STATUSES = frozenset({
    "requires_live_model",
    "requires_live_dataset",
    "blocked_by_access_policy",
    "unavailable",
})


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            sanitize_value(dict(payload)),
            ensure_ascii=False,
            indent=2,
            default=str,
        ) + "\n",
        encoding="utf-8",
    )


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _relative(path: Path, root: Path) -> str:
    return relative_project_path(path, root)


def _first_mp_id(path: Path) -> str:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                return str(row["material_id"])
    raise ValueError("Materials Project summary is empty")


def _first_jarvis_id(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        members = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".json") and not name.endswith("/")
        ]
        if len(members) != 1:
            raise ValueError("JARVIS archive must contain one JSON member")
        with archive.open(members[0], "r") as payload:
            for row in iter_json_array_objects(payload):
                return str(row["jid"])
    raise ValueError("JARVIS archive is empty")


def _first_starry_identity(staging_dir: Path) -> tuple[str, str]:
    path = staging_dir / "BatteryMaterials_curves.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle), None)
    if row is None:
        raise ValueError("Starrydata2 curves table is empty")
    identifier = f"{row.get('SID')}:{row.get('sample_id')}"
    property_name = str(
        row.get("prop_y") or row.get("prop_x") or ""
    ).strip()
    if not property_name:
        raise ValueError("Starrydata2 first curve has no property")
    return identifier, property_name


def _hashes_for_paths(root: Path, paths: tuple[str, ...]) -> dict[str, str | None]:
    return {
        relative: sha256_file(root / relative)
        for relative in paths
    }


def _service_envelope(
    *,
    tool: str,
    status: str,
    outcome_class: str,
    result: Mapping[str, Any],
    source: str,
    review_required: bool = False,
    caveat: str | None = None,
    duration_ms: float = 0.0,
) -> dict[str, Any]:
    return ToolResultEnvelope(
        tool=tool,
        status=status,  # type: ignore[arg-type]
        outcome_class=outcome_class,  # type: ignore[arg-type]
        result=dict(result),
        source=source,
        caveat=caveat,
        review_required=review_required,
        attempts=1,
        duration_ms=max(0.0, float(duration_ms)),
    ).model_dump(mode="json")


def _service_call(
    *,
    step_id: str,
    tool: str,
    args: Mapping[str, Any],
    function: Callable[[], Mapping[str, Any]],
    summarizer: Callable[[Mapping[str, Any]], dict[str, Any]],
    source: str,
    declared_status: str | None = None,
    declared_outcome: str | None = None,
    review_required: bool | None = None,
    caveat: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    try:
        raw = dict(function())
    except Exception as exc:  # pragma: no cover - exercised through error paths
        duration_ms = (time.perf_counter() - started) * 1000.0
        message = f"{type(exc).__name__}: {exc}"
        envelope = ToolResultEnvelope(
            tool=tool,
            status="error",
            outcome_class="internal_failure",
            result={
                "raw_status": "exception",
                "summary": {"error": message[:1000]},
            },
            source=source,
            caveat=caveat,
            error=ToolErrorInfo(
                code="service_exception",
                error_class="internal_failure",
                retryable=False,
                detail=message[-2000:],
            ),
            review_required=True,
            attempts=1,
            duration_ms=duration_ms,
        ).model_dump(mode="json")
        return {
            "step_id": step_id,
            "tool": tool,
            "args": dict(args),
            "envelope": envelope,
        }, {"status": "exception", "ok": False, "error": message}

    duration_ms = (time.perf_counter() - started) * 1000.0
    raw_status = str(raw.get("status") or "ok")
    if declared_status is not None:
        status = declared_status
    elif raw_status in _VERIFIED_SERVICE_STATUSES:
        status = "ok"
    elif raw_status == "needs_review":
        status = "needs_review"
    elif raw_status in _DEGRADED_SERVICE_STATUSES:
        status = "degraded"
    elif raw_status in {"not_found", "unsupported"}:
        status = "ok"
    else:
        status = "error"

    if declared_outcome is not None:
        outcome_class = declared_outcome
    elif status == "error":
        outcome_class = "internal_failure"
    elif status == "needs_review":
        outcome_class = "low_confidence"
    elif status == "degraded":
        outcome_class = "degraded"
    elif raw_status in {"not_found", "unsupported"}:
        outcome_class = "no_match"
    else:
        outcome_class = "success"

    review = (
        bool(review_required)
        if review_required is not None
        else status in {"needs_review", "degraded", "error"}
    )
    envelope = _service_envelope(
        tool=tool,
        status=status,
        outcome_class=outcome_class,
        result={
            "raw_status": raw_status,
            "ok": raw.get("ok"),
            "summary": summarizer(raw),
        },
        source=source,
        review_required=review,
        caveat=caveat,
        duration_ms=duration_ms,
    )
    return {
        "step_id": step_id,
        "tool": tool,
        "args": dict(args),
        "envelope": envelope,
    }, raw


def _compact_details(details: Mapping[str, Any]) -> dict[str, Any]:
    allowed = (
        "formula",
        "full_formula",
        "reference",
        "crystal_system",
        "space_group",
        "space_group_number",
        "space_group_symbol",
        "is_stable",
        "is_metal",
        "database_version",
        "dimensionality",
    )
    return {
        key: details[key]
        for key in allowed
        if key in details
    }


def _summarize_material_query(raw: Mapping[str, Any]) -> dict[str, Any]:
    records = [item for item in raw.get("records") or [] if isinstance(item, Mapping)]
    provenance = _mapping(raw.get("provenance"))
    return {
        "raw_status": raw.get("status"),
        "access_mode": raw.get("access_mode"),
        "record_count": len(records),
        "records": [
            {
                "material_id": record.get("material_id"),
                "source": record.get("source"),
                "source_version": record.get("source_version"),
                "calculation_method": record.get("calculation_method"),
                "warnings": list(record.get("warnings") or [])[:10],
                "details": _compact_details(_mapping(record.get("details"))),
            }
            for record in records[:3]
        ],
        "warnings": list(raw.get("warnings") or [])[:12],
        "registry_path": provenance.get("registry_path"),
        "registry_digest": provenance.get("registry_digest"),
        "external_data_exposed_as_production": provenance.get(
            "external_data_exposed_as_production"
        ),
        "access_blocked": provenance.get("access_blocked", False),
    }


def _summarize_properties(raw: Mapping[str, Any]) -> dict[str, Any]:
    records = [item for item in raw.get("records") or [] if isinstance(item, Mapping)]
    return {
        "raw_status": raw.get("status"),
        "access_mode": raw.get("access_mode"),
        "record_count": len(records),
        "properties": [
            {
                "material_id": record.get("material_id"),
                "source": record.get("source"),
                "source_version": record.get("source_version"),
                "property": record.get("property"),
                "value": record.get("value"),
                "unit": record.get("unit"),
                "warnings": list(record.get("warnings") or [])[:10],
            }
            for record in records[:12]
        ],
        "warnings": list(raw.get("warnings") or [])[:12],
    }


def _unique_strings(values: list[Any]) -> list[str]:
    output: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in output:
            output.append(text)
    return output


def _summarize_curves(raw: Mapping[str, Any]) -> dict[str, Any]:
    records = [item for item in raw.get("records") or [] if isinstance(item, Mapping)]
    return {
        "raw_status": raw.get("status"),
        "access_mode": raw.get("access_mode"),
        "record_count": len(records),
        "properties": _unique_strings(
            [record.get("property") for record in records]
        ),
        "units": _unique_strings([record.get("unit") for record in records]),
        "sources": _unique_strings([record.get("source") for record in records]),
        "source_versions": _unique_strings(
            [record.get("source_version") for record in records]
        ),
        "trace_ids": _unique_strings([record.get("trace_id") for record in records]),
        "warnings": list(raw.get("warnings") or [])[:12],
        # Curve arrays and experimental-condition payloads stay in the audited
        # local source and are not copied into this acceptance report.
    }


def _summarize_comparison(raw: Mapping[str, Any]) -> dict[str, Any]:
    metadata = _mapping(raw.get("metadata"))
    comparison = _mapping(metadata.get("comparison"))
    return {
        "raw_status": raw.get("status"),
        "access_mode": raw.get("access_mode"),
        "record_count": len(raw.get("records") or []),
        "computed_record_count": metadata.get("computed_record_count"),
        "experimental_record_count": metadata.get("experimental_record_count"),
        "comparable": comparison.get("comparable"),
        "reason": comparison.get("reason"),
        "required_next_step": comparison.get("required_next_step"),
        "warnings": list(raw.get("warnings") or [])[:12],
    }


def _summarize_bandgap(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "raw_status": raw.get("status"),
        "prediction": raw.get("prediction"),
        "unit": raw.get("unit"),
        "model_id": raw.get("model_id"),
        "model_version": raw.get("model_version"),
        "model_sha256": raw.get("model_sha256"),
        "input_hash": raw.get("input_hash"),
        "uncertainty": raw.get("uncertainty"),
        "uncertainty_status": raw.get("uncertainty_status"),
        "uncertainty_reason": raw.get("uncertainty_reason"),
        "training_metrics": _mapping(raw.get("training_metrics")),
        "caveat": raw.get("caveat"),
        "limitations": list(raw.get("limitations") or []),
    }


def _summarize_structure(raw: Mapping[str, Any]) -> dict[str, Any]:
    structure = _mapping(raw.get("structure"))
    symmetry = _mapping(structure.get("symmetry"))
    neighbors = _mapping(structure.get("neighbor_graph"))
    validation = _mapping(raw.get("validation"))
    return {
        "raw_status": raw.get("status"),
        "input_sha256": raw.get("input_sha256"),
        "formula": structure.get("formula"),
        "atom_count": structure.get("atom_count"),
        "lengths_A": list(structure.get("lengths_A") or []),
        "angles_degree": list(structure.get("angles_degree") or []),
        "volume_A3": structure.get("volume_A3"),
        "periodic_boundary_conditions": structure.get(
            "periodic_boundary_conditions"
        ),
        "space_group_symbol": symmetry.get("space_group_symbol"),
        "space_group_number": symmetry.get("space_group_number"),
        "neighbor_edge_count": neighbors.get("directed_edge_count"),
        "validation_valid": validation.get("valid"),
        "warnings": list(raw.get("warnings") or [])[:12],
    }


def _summarize_mlip(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "raw_status": raw.get("status"),
        "ok": raw.get("ok"),
        "model_asset_present": raw.get("model_asset_present"),
        "runtime_dependency_available": raw.get("runtime_dependency_available"),
        "live_inference_available": raw.get("live_inference_available"),
        "blocking_reasons": list(raw.get("blocking_reasons") or []),
        "model_file_count": len(raw.get("model_files") or []),
        "message": raw.get("message"),
        "prediction_present": "prediction" in raw,
        "prediction": raw.get("prediction"),
        "review_required": raw.get("review_required"),
    }


def _summarize_review_queue(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "raw_status": raw.get("status"),
        "ok": raw.get("ok"),
        "review_queue_count": len(raw.get("review_queue") or []),
        "training_ingestion_allowed": raw.get("training_ingestion_allowed"),
        "message": raw.get("message"),
    }


def _registered_parse_composition_probe() -> dict[str, Any]:
    """Execute one real registered Agent tool through the shared executor."""
    from mcp_servers.structure import parse_composition

    contracts = load_tool_contracts()
    policies = load_tool_policies()
    tool_name = "parse_composition"
    executor = ToolExecutor(
        tools={tool_name: parse_composition},
        policies={tool_name: policies[tool_name]},
        versions={
            tool_name: str(
                getattr(contracts[tool_name], "version", "1.0")
            )
        },
        default_timeout_seconds=30.0,
        fallback_max_tries=1,
        default_backoff_seconds=0.0,
    )
    return executor.execute(tool_name, {"formula": "Si"})


def _error_localization_probe() -> dict[str, Any]:
    executor = ToolExecutor(
        tools={},
        policies={},
        versions={},
        default_timeout_seconds=5.0,
        fallback_max_tries=1,
        default_backoff_seconds=0.0,
    )
    envelope = executor.execute("stage12_missing_tool_contract", {})
    error = _mapping(envelope.get("error"))
    return {
        "tool": "stage12_missing_tool_contract",
        "status": envelope.get("status"),
        "outcome_class": envelope.get("outcome_class"),
        "error_code": error.get("code"),
        "error_class": error.get("error_class"),
        "localized": envelope.get("status") == "error"
        and bool(error.get("code")),
    }


def _http_json_probe(
    url: str,
    *,
    timeout: float,
) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            status_code = int(response.status)
            payload = json.loads(response.read().decode("utf-8"))
        return {
            "ok": status_code == 200 and isinstance(payload, dict),
            "status_code": status_code,
            "payload": payload if isinstance(payload, dict) else {},
        }
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "status_code": None,
            "payload": {},
            "error": f"{type(exc).__name__}: {exc}"[:500],
        }


def collect_service_health(
    root: str | Path,
    *,
    api_base_url: str | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Collect live API evidence plus an isolated route contract check."""
    project_root = Path(root).expanduser().resolve()

    isolated: dict[str, Any]
    try:
        from fastapi.testclient import TestClient
        from agent import api as agent_api

        client = TestClient(agent_api.app)
        response = client.get("/health")
        route_paths = {
            str(getattr(route, "path", ""))
            for route in agent_api.app.routes
        }
        isolated = {
            "health_status_code": response.status_code,
            "health_payload": response.json(),
            "health_route_registered": "/health" in route_paths,
            "ready_route_registered": "/ready" in route_paths,
            "verified": (
                response.status_code == 200
                and response.json().get("status") == "ok"
                and "/health" in route_paths
                and "/ready" in route_paths
            ),
        }
    except Exception as exc:  # pragma: no cover - dependency failure path
        isolated = {
            "verified": False,
            "error": f"{type(exc).__name__}: {exc}"[:500],
        }

    live: dict[str, Any] = {
        "requested": bool(api_base_url),
        "verified": False,
    }
    if api_base_url:
        base = str(api_base_url).rstrip("/")
        health = _http_json_probe(f"{base}/health", timeout=timeout)
        ready = _http_json_probe(f"{base}/ready", timeout=timeout)
        health_payload = _mapping(health.get("payload"))
        ready_payload = _mapping(ready.get("payload"))
        live = {
            "requested": True,
            "health": {
                "ok": health.get("ok"),
                "status_code": health.get("status_code"),
                "status": health_payload.get("status"),
                "error": health.get("error"),
            },
            "ready": {
                "ok": ready.get("ok"),
                "status_code": ready.get("status_code"),
                "ready": ready_payload.get("ready"),
                "core_ready": ready_payload.get("core_ready"),
                "capabilities": ready_payload.get("capabilities"),
                "gpu_integrity": ready_payload.get("gpu_integrity"),
                "error": ready.get("error"),
            },
            "verified": bool(
                health.get("ok")
                and health_payload.get("status") == "ok"
                and ready.get("ok")
                and ready_payload.get("ready") is True
            ),
        }

    gpu_report = _read_json(project_root / "data/runtime/gpu_integrity.json") or {}
    stage8_faults = _read_json(
        project_root / "data/reports/stage8/trace_and_fault_injection.json"
    ) or {}
    error_probe = _error_localization_probe()

    if live["requested"]:
        status = "verified" if live["verified"] else "unavailable"
    else:
        status = "contract_verified" if isolated.get("verified") else "unavailable"

    return {
        "schema_version": STAGE12_SERVICE_HEALTH_SCHEMA,
        "generated_at": now_iso(),
        "status": status,
        "ok": bool(
            isolated.get("verified")
            and (not live["requested"] or live["verified"])
        ),
        "api_scope": "local_loopback" if api_base_url else "isolated_contract_only",
        "live_api": live,
        "isolated_api_contract": isolated,
        "gpu_integrity": {
            "status": gpu_report.get("status"),
            "ok": gpu_report.get("ok"),
            "probe": gpu_report.get("probe"),
            "checked_at": gpu_report.get("checked_at"),
        },
        "inherited_stage8_fault_evidence": {
            "report": "data/reports/stage8/trace_and_fault_injection.json",
            "status": stage8_faults.get("status"),
            "ok": stage8_faults.get("ok"),
            "rerun_in_stage12": False,
        },
        "error_localization_probe": error_probe,
        "boundary": (
            "live_api 仅表示本次对本机运行端口的只读探测；"
            "isolated_api_contract 不启动生产服务。故障重试证据复用 Stage 8 报告。"
        ),
    }


def _git_snapshot(root: Path) -> dict[str, Any]:
    def run(*args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain=v1")
    head_commit = head.stdout.strip() if head and head.returncode == 0 else None
    lines = (
        [line for line in status.stdout.splitlines() if line.strip()]
        if status and status.returncode == 0
        else []
    )
    return {
        "head_commit": head_commit,
        "working_tree_clean": not lines if status and status.returncode == 0 else None,
        "changed_entry_count": len(lines) if status and status.returncode == 0 else None,
        "status_digest": sha256_json(lines) if status and status.returncode == 0 else None,
    }


def _find_release_manifest(root: Path) -> list[str]:
    candidates: list[Path] = []
    for relative in (
        "release_manifest.json",
        "release-manifest.json",
        "releases/release_manifest.json",
        "releases/release-manifest.json",
        "data/releases/release_manifest.json",
        "data/releases/release-manifest.json",
    ):
        candidates.append(root / relative)
    for directory in (root / "releases", root / "data/releases"):
        if directory.is_dir():
            candidates.extend(sorted(directory.glob("*manifest*.json")))
    found: list[str] = []
    for candidate in candidates:
        if candidate.is_file():
            relative = _relative(candidate, root)
            if relative not in found and "candidate_snapshot" not in relative:
                found.append(relative)
    return found


def _task_route(
    *,
    task_id: str,
    task_type: str,
    required_tools: list[str],
    required_inputs: list[str],
    expected_artifacts: list[str],
    reason: str,
) -> TaskRoute:
    tools = list(dict.fromkeys(required_tools))
    return TaskRoute(
        task_type=task_type,
        required_tools=tuple(tools),
        required_inputs=tuple(required_inputs),
        execution_plan=tuple(
            {
                "step_id": f"step_{index}",
                "tool": tool,
            }
            for index, tool in enumerate(tools, 1)
        ),
        verification_requirements=(
            "required_tools_executed",
            "provenance_present",
            "version_traceable",
            "scientific_boundary_preserved",
        ),
        expected_artifacts=tuple(expected_artifacts),
        route_source="deterministic_stage12_acceptance",
        reason=reason,
        workflow_id="stage12_material_ai_e2e",
        metadata={"task_id": task_id},
    )


def _task_plan(
    task_id: str,
    intent: str,
    calls: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "plan_id": f"plan:{task_id}",
        "planner_format": "deterministic_e2e_acceptance",
        "goal": intent,
        "steps": [
            {
                "step_id": call["step_id"],
                "tool": call["tool"],
                "stage": "material_data_or_model_call",
            }
            for call in calls
        ],
        "stages": [
            "agent_plan",
            "data_or_model_call",
            "verification",
            "trace_synthesis",
            "report",
        ],
        "boundary": "确定性端到端验收计划，不代表 LLM 规划准确率评测。",
    }


def _citation(source: str, locator: str) -> dict[str, str]:
    return {
        "source": source,
        "locator": locator,
    }


def _finish_task(
    *,
    task_id: str,
    title: str,
    question: str,
    task_type: str,
    calls: list[dict[str, Any]],
    verifier: AgentTaskVerifier,
    trace_builder: TraceBundleBuilder,
    verifier_execution_mode: str = "live",
    model_calls: list[dict[str, Any]] | None = None,
    input_artifacts: list[Any] | None = None,
    output_artifacts: list[Any] | None = None,
    citations: list[dict[str, Any]] | None = None,
    answer: str = "",
    passed: bool,
    failure_reasons: list[str],
    summary: Mapping[str, Any],
    scientific_status: str,
    boundary: str,
    review_required: bool,
    trace_file_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    route = _task_route(
        task_id=task_id,
        task_type=task_type,
        required_tools=[str(call["tool"]) for call in calls],
        required_inputs=[str(key) for call in calls for key in call.get("args", {})],
        expected_artifacts=[trace_file_rel, *list(output_artifacts or [])],
        reason=boundary,
    )
    verification = verifier.verify(
        route,
        calls,
        answer=answer,
        citations=list(citations or []),
        artifacts=[str(item) for item in (output_artifacts or [])],
        execution_mode=verifier_execution_mode,
    )
    verification_status = str(verification.get("status") or "failed")
    task_passed = bool(passed and verification_status != "failed")
    acceptance_status = "verified" if task_passed else "failed"
    trace_id = ToolTraceStore.new_trace_id()
    plan = _task_plan(task_id, question, calls)
    trace_bundle = trace_builder.build(
        task_id=task_id,
        trace_id=trace_id,
        user_intent=question,
        route=route,
        task_plan=plan,
        tool_calls=calls,
        model_calls=list(model_calls or []),
        input_artifacts=list(input_artifacts or []),
        output_artifacts=list(output_artifacts or []),
        evidence=[
            {
                "step_id": call.get("step_id"),
                "tool": call.get("tool"),
                "args": call.get("args"),
                "envelope": call.get("envelope"),
            }
            for call in calls
        ],
        citations=list(citations or []),
        verification=verification,
        errors=[] if task_passed else [
            {"code": "acceptance_expectation_failed", "reasons": failure_reasons}
        ],
        final_status=verification_status,
    )
    trace_complete = all(field in trace_bundle for field in TRACE_REQUIRED_FIELDS)
    tool_summaries = []
    for call in calls:
        envelope = _mapping(call.get("envelope"))
        result = _mapping(envelope.get("result"))
        tool_summaries.append({
            "step_id": call.get("step_id"),
            "tool": call.get("tool"),
            "args": call.get("args"),
            "status": envelope.get("status"),
            "outcome_class": envelope.get("outcome_class"),
            "source": envelope.get("source"),
            "review_required": envelope.get("review_required"),
            "attempts": envelope.get("attempts"),
            "duration_ms": envelope.get("duration_ms"),
            "raw_status": result.get("raw_status"),
            "summary": result.get("summary"),
            "error": envelope.get("error"),
        })
    record = {
        "task_id": task_id,
        "title": title,
        "question": question,
        "task_type": task_type,
        "acceptance_status": acceptance_status,
        "execution_status": verification_status,
        "passed": task_passed,
        "failure_reasons": [] if task_passed else failure_reasons,
        "scientific_status": scientific_status,
        "review_required": bool(review_required or verification_status == "needs_review"),
        "summary": dict(summary),
        "tool_calls": tool_summaries,
        "citations": list(citations or []),
        "trace_id": trace_id,
        "trace_schema_version": trace_bundle.get("schema_version"),
        "trace_required_fields_complete": trace_complete,
        "boundary": boundary,
    }
    return record, trace_bundle


def _task_1_single_material(
    root: Path,
    *,
    structure_service: CrystalStructureService,
    bandgap_service: BandGapService,
    verifier: AgentTaskVerifier,
    trace_builder: TraceBundleBuilder,
    trace_file_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cif_path = root / "data/structures/cif/si_diamond.cif"
    cif_rel = _relative(cif_path, root)
    composition_envelope = _registered_parse_composition_probe()
    composition_call = {
        "step_id": "agent_composition",
        "tool": "parse_composition",
        "args": {"formula": "Si"},
        "envelope": composition_envelope,
    }
    structure_call, structure_raw = _service_call(
        step_id="crystal_structure",
        tool="crystal_structure_analyze",
        args={"path": cif_rel, "neighbor_cutoff_A": 3.0},
        function=lambda: structure_service.analyze_file(
            cif_path,
            neighbor_cutoff_A=3.0,
        ),
        summarizer=_summarize_structure,
        source="model_services.structure:CrystalStructureService",
        caveat="结构解析和几何邻居不表示能量、力或化学键能预测。",
    )
    bandgap_call, bandgap_raw = _service_call(
        step_id="bandgap_prediction",
        tool="bandgap_predict",
        args={"formula": "Si"},
        function=lambda: bandgap_service.predict("Si"),
        summarizer=_summarize_bandgap,
        source="local_model:band_gap_rf.pkl",
        caveat="基于成分特征的模型预测，不是实验测量值。",
    )
    calls = [composition_call, structure_call, bandgap_call]
    structure = _mapping(structure_raw.get("structure"))
    reasons: list[str] = []
    if composition_envelope.get("status") != "ok":
        reasons.append("registered_parse_composition_failed")
    if structure_raw.get("status") != "verified" or structure.get("formula") != "Si":
        reasons.append("crystal_structure_not_verified_for_Si")
    if bandgap_raw.get("status") != "verified" or not bandgap_raw.get("model_sha256"):
        reasons.append("bandgap_runtime_trace_not_verified")
    if bandgap_raw.get("uncertainty_status") != "unavailable":
        reasons.append("uncertainty_status_not_explicit")
    citations = [
        _citation("local_parser", "mcp_servers.structure:parse_composition"),
        _citation(
            f"crystal_structure:{structure_raw.get('input_sha256')}",
            cif_rel,
        ),
        _citation(
            str(bandgap_raw.get("model_version") or "local_model:band_gap_rf.pkl"),
            "models/band_gap_rf.pkl",
        ),
    ]
    return _finish_task(
        task_id="single_material_structure_and_property",
        title="单材料结构与性质查询",
        question="查询 Si 的晶体结构与基于成分特征的带隙预测。",
        task_type="material_structure",
        calls=calls,
        verifier=verifier,
        trace_builder=trace_builder,
        input_artifacts=[{"path": cif_rel, "sha256": sha256_file(cif_path)}],
        output_artifacts=[trace_file_rel],
        citations=citations,
        answer="组成、晶体结构和带隙预测均有独立来源与输入哈希。",
        passed=not reasons,
        failure_reasons=reasons,
        summary={
            "composition": {
                "status": composition_envelope.get("status"),
                "source": composition_envelope.get("source"),
            },
            "structure": _summarize_structure(structure_raw),
            "bandgap": _summarize_bandgap(bandgap_raw),
        },
        scientific_status="runtime_evidence_only",
        boundary=(
            "晶体结构来自确定性 CIF 解析，带隙来自成分特征模型；"
            "两类证据不能互相替代，也不等于实验或第一性原理验证。"
        ),
        review_required=False,
        trace_file_rel=trace_file_rel,
    )


def _task_2_cross_source(
    *,
    local_service: MaterialsDataService,
    mp_id: str,
    jarvis_id: str,
    verifier: AgentTaskVerifier,
    trace_builder: TraceBundleBuilder,
    trace_file_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    mp_material_call, mp_material_raw = _service_call(
        step_id="mp_material",
        tool="materials_data_query",
        args={"identifier": mp_id, "source": "materials_project"},
        function=lambda: local_service.query_material(
            mp_id,
            sources=["materials_project"],
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_material_query,
        source="materials_data_service:local_audit:materials_project",
        caveat="local_audit 仅用于隔离验收，不代表生产服务暴露许可。",
    )
    jarvis_material_call, jarvis_material_raw = _service_call(
        step_id="jarvis_material",
        tool="materials_data_query",
        args={"identifier": jarvis_id, "source": "jarvis"},
        function=lambda: local_service.query_material(
            jarvis_id,
            sources=["jarvis"],
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_material_query,
        source="materials_data_service:local_audit:jarvis",
        caveat="local_audit 仅用于隔离验收，不代表生产服务暴露许可。",
    )
    mp_properties_call, mp_properties_raw = _service_call(
        step_id="mp_properties",
        tool="materials_data_properties",
        args={
            "material_id": mp_id,
            "source": "materials_project",
            "properties": ["band_gap", "density"],
        },
        function=lambda: local_service.get_material_properties(
            mp_id,
            properties=["band_gap", "density"],
            sources=["materials_project"],
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_properties,
        source="materials_data_service:local_audit:materials_project",
        caveat="local_audit 仅用于隔离验收，不代表生产服务暴露许可。",
    )
    jarvis_properties_call, jarvis_properties_raw = _service_call(
        step_id="jarvis_properties",
        tool="materials_data_properties",
        args={
            "material_id": jarvis_id,
            "source": "jarvis",
            "properties": ["optb88vdw_bandgap", "ehull"],
        },
        function=lambda: local_service.get_material_properties(
            jarvis_id,
            properties=["optb88vdw_bandgap", "ehull"],
            sources=["jarvis"],
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_properties,
        source="materials_data_service:local_audit:jarvis",
        caveat="local_audit 仅用于隔离验收，不代表生产服务暴露许可。",
    )
    calls = [
        mp_material_call,
        jarvis_material_call,
        mp_properties_call,
        jarvis_properties_call,
    ]
    reasons: list[str] = []
    for raw in (
        mp_material_raw,
        jarvis_material_raw,
        mp_properties_raw,
        jarvis_properties_raw,
    ):
        if raw.get("status") != "ok" or not raw.get("records"):
            reasons.append("cross_source_query_missing_real_records")
            break
    jarvis_records = jarvis_properties_raw.get("records") or []
    ehull = next(
        (
            record
            for record in jarvis_records
            if record.get("property") == "ehull"
        ),
        {},
    )
    if not (
        ehull.get("value") is None
        and ehull.get("unit") == "pending_review"
        and "unit_semantics_pending_review" in (ehull.get("warnings") or [])
    ):
        reasons.append("jarvis_pending_ehull_semantics_not_preserved")
    mp_records = mp_material_raw.get("records") or []
    jarvis_material_records = jarvis_material_raw.get("records") or []
    mp_version = (mp_records[0] if mp_records else {}).get("source_version")
    jarvis_version = (
        jarvis_material_records[0] if jarvis_material_records else {}
    ).get("source_version")
    if not mp_version or not jarvis_version or mp_version == jarvis_version:
        reasons.append("source_versions_not_distinct_and_traceable")
    citations = [
        _citation(
            f"materials_project:{mp_version}",
            "data/external/raw/materials_project/expanded_20261225/summary/summary.jsonl",
        ),
        _citation(
            f"jarvis:{jarvis_version}",
            "data/external/raw/jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip",
        ),
    ]
    return _finish_task(
        task_id="mp_jarvis_cross_query",
        title="MP/JARVIS 交叉查询",
        question="分别查询 Materials Project 与 JARVIS 的真实材料记录并保留跨来源身份边界。",
        task_type="material_property",
        calls=calls,
        verifier=verifier,
        trace_builder=trace_builder,
        output_artifacts=[trace_file_rel],
        citations=citations,
        answer="两个来源已分别返回真实记录，未按化学式自动合并身份。",
        passed=not reasons,
        failure_reasons=reasons,
        summary={
            "materials_project": _summarize_material_query(mp_material_raw),
            "materials_project_properties": _summarize_properties(mp_properties_raw),
            "jarvis": _summarize_material_query(jarvis_material_raw),
            "jarvis_properties": _summarize_properties(jarvis_properties_raw),
        },
        scientific_status="needs_review",
        boundary=(
            "两个来源单独查询成功；跨来源材料身份未自动合并，"
            "JARVIS ehull 单位语义仍需人工复核。"
        ),
        review_required=True,
        trace_file_rel=trace_file_rel,
    )


def _task_3_experimental_curves(
    *,
    local_service: MaterialsDataService,
    starry_id: str,
    starry_property: str,
    verifier: AgentTaskVerifier,
    trace_builder: TraceBundleBuilder,
    trace_file_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    curve_call, curve_raw = _service_call(
        step_id="experimental_curves",
        tool="query_experimental_curves",
        args={
            "material": starry_id,
            "property": starry_property,
            "source": "starrydata2",
        },
        function=lambda: local_service.query_experimental_curves(
            starry_id,
            property=starry_property,
            source="starrydata2",
            limit=20,
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_curves,
        source="materials_data_service:local_audit:starrydata2",
        caveat="只读返回实验曲线及来源上下文，未做基线扣除、积分或单位换算。",
    )
    records = curve_raw.get("records") or []
    reasons: list[str] = []
    if curve_raw.get("status") != "ok" or not records:
        reasons.append("experimental_curves_not_retrieved")
    if any(
        not record.get("source_version")
        or not record.get("unit")
        or not record.get("trace_id")
        for record in records
    ):
        reasons.append("experimental_curve_provenance_incomplete")
    citations = [
        _citation(
            str(
                (records[0] if records else {}).get("source_version")
                or "starrydata2"
            ),
            "data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials",
        )
    ]
    return _finish_task(
        task_id="experimental_curve_query",
        title="实验曲线查询",
        question=f"查询 Starrydata2 样本 {starry_id} 的实验曲线并保留单位和来源。",
        task_type="material_property",
        calls=[curve_call],
        verifier=verifier,
        trace_builder=trace_builder,
        output_artifacts=[trace_file_rel],
        citations=citations,
        answer="已返回带来源版本、原始单位和 trace_id 的实验曲线记录。",
        passed=not reasons,
        failure_reasons=reasons,
        summary=_summarize_curves(curve_raw),
        scientific_status="retrieved_not_interpreted",
        boundary=(
            "验收只确认曲线记录检索、单位和溯源保留；"
            "未把原始曲线换算为标量指标，也未复制曲线数组到报告。"
        ),
        review_required=False,
        trace_file_rel=trace_file_rel,
    )


def _task_4_compare(
    *,
    local_service: MaterialsDataService,
    mp_id: str,
    starry_id: str,
    starry_property: str,
    verifier: AgentTaskVerifier,
    trace_builder: TraceBundleBuilder,
    trace_file_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    comparison_call, comparison_raw = _service_call(
        step_id="computed_experimental_comparison",
        tool="compare_computed_and_experimental",
        args={
            "computed_material_id": mp_id,
            "experimental_material": starry_id,
            "property_name": "band_gap",
            "experimental_property": starry_property,
        },
        function=lambda: local_service.compare_computed_and_experimental(
            mp_id,
            starry_id,
            "band_gap",
            experimental_property=starry_property,
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_comparison,
        source="materials_data_service:local_audit:comparison",
        caveat="实验记录是曲线而非同属性标量，不能直接计算差值。",
    )
    summary = _summarize_comparison(comparison_raw)
    reasons: list[str] = []
    if comparison_raw.get("status") != "needs_review":
        reasons.append("comparison_did_not_preserve_needs_review")
    if summary.get("comparable") is not False:
        reasons.append("curve_records_were_treated_as_comparable_scalars")
    if summary.get("reason") != "experimental_records_are_curves_not_scalar_values":
        reasons.append("comparison_boundary_reason_changed")
    citations = [
        _citation(
            "materials_data_service:comparison",
            f"mp:{mp_id} vs starrydata2:{starry_id}",
        )
    ]
    return _finish_task(
        task_id="computed_experimental_comparison",
        title="计算和实验性质比较",
        question="比较计算性质与实验曲线记录，并检查系统是否拒绝不具可比性的标量差值。",
        task_type="material_property",
        calls=[comparison_call],
        verifier=verifier,
        trace_builder=trace_builder,
        output_artifacts=[trace_file_rel],
        citations=citations,
        answer="实验侧为曲线记录而非同属性标量，比较保持 needs_review。",
        passed=not reasons,
        failure_reasons=reasons,
        summary=summary,
        scientific_status="needs_review",
        boundary=(
            "比较服务保留非可比边界，不把曲线均值、端点或积分擅自当作实验标量。"
        ),
        review_required=True,
        trace_file_rel=trace_file_rel,
    )


def _task_5_model_prediction(
    *,
    bandgap_service: BandGapService,
    verifier: AgentTaskVerifier,
    trace_builder: TraceBundleBuilder,
    trace_file_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prediction_call, prediction_raw = _service_call(
        step_id="bandgap_model_prediction",
        tool="bandgap_predict",
        args={"formula": "LiFePO4"},
        function=lambda: bandgap_service.predict("LiFePO4"),
        summarizer=_summarize_bandgap,
        source="local_model:band_gap_rf.pkl",
        caveat="模型预测不等同于实验带隙或第一性原理结果。",
    )
    summary = _summarize_bandgap(prediction_raw)
    reasons: list[str] = []
    if prediction_raw.get("status") != "verified":
        reasons.append("bandgap_prediction_not_verified")
    if not isinstance(prediction_raw.get("prediction"), (int, float)):
        reasons.append("bandgap_prediction_not_numeric")
    if prediction_raw.get("unit") != "eV":
        reasons.append("bandgap_unit_not_eV")
    if not prediction_raw.get("model_sha256") or not prediction_raw.get("input_hash"):
        reasons.append("model_or_input_hash_missing")
    if (
        prediction_raw.get("uncertainty") is not None
        or prediction_raw.get("uncertainty_status") != "unavailable"
    ):
        reasons.append("uncertainty_not_explicitly_unavailable")
    citations = [
        _citation(
            str(prediction_raw.get("model_version") or "local_model:band_gap_rf.pkl"),
            "models/band_gap_rf.pkl",
        ),
        _citation(
            "data/datasets/bandgap_train.parquet",
            "models/band_gap_meta.json",
        ),
    ]
    model_calls = [
        {
            "model_id": prediction_raw.get("model_id"),
            "model_name": prediction_raw.get("model_name"),
            "model_version": prediction_raw.get("model_version"),
            "model_sha256": prediction_raw.get("model_sha256"),
            "input": prediction_raw.get("input"),
            "input_hash": prediction_raw.get("input_hash"),
            "status": prediction_raw.get("status"),
            "uncertainty_status": prediction_raw.get("uncertainty_status"),
            "training_metrics": prediction_raw.get("training_metrics"),
        }
    ]
    return _finish_task(
        task_id="model_property_prediction",
        title="模型性质预测",
        question="预测 LiFePO4 的带隙，并记录模型版本、输入哈希和不确定性边界。",
        task_type="material_property",
        calls=[prediction_call],
        verifier=verifier,
        trace_builder=trace_builder,
        model_calls=model_calls,
        output_artifacts=[trace_file_rel],
        citations=citations,
        answer="模型返回带隙预测，模型摘要与输入哈希可追溯，未伪造置信区间。",
        passed=not reasons,
        failure_reasons=reasons,
        summary=summary,
        scientific_status="model_prediction_not_experimental",
        boundary=(
            "该值是成分特征模型预测，不包含晶体结构、缺陷或实验条件；"
            "未校准不确定性保持 unavailable。"
        ),
        review_required=False,
        trace_file_rel=trace_file_rel,
    )


def _conflict_fixture_probe(verifier: AgentTaskVerifier) -> dict[str, Any]:
    """Verify conflict detection with explicitly labelled isolated fixtures."""
    def envelope(tool: str, value: float, source: str) -> dict[str, Any]:
        return ToolResultEnvelope(
            tool=tool,
            status="ok",
            outcome_class="success",
            result={
                "material_id": "fixture_material_stage12",
                "property": "band_gap",
                "value": value,
                "unit": "eV",
            },
            source=source,
        ).model_dump(mode="json")

    calls = [
        {
            "tool": "fixture_source_a",
            "envelope": envelope("fixture_source_a", 1.2, "fixture_only:a"),
        },
        {
            "tool": "fixture_source_b",
            "envelope": envelope("fixture_source_b", 2.4, "fixture_only:b"),
        },
    ]
    route = _task_route(
        task_id="conflict_fixture_probe",
        task_type="material_property",
        required_tools=["fixture_source_a", "fixture_source_b"],
        required_inputs=["fixture_material_stage12"],
        expected_artifacts=[],
        reason="隔离夹具验证冲突检测；不代表真实数据冲突。",
    )
    result = verifier.verify(route, calls, execution_mode="contract")
    conflict_codes = [
        str(item.get("code"))
        for item in result.get("conflicts") or []
        if isinstance(item, Mapping)
    ]
    return {
        "fixture_only": True,
        "production_evidence": False,
        "status": result.get("status"),
        "conflict_codes": conflict_codes,
        "detected": (
            result.get("status") == "needs_review"
            and "structured_value_conflict" in conflict_codes
        ),
        "boundary": "只在隔离夹具中制造数值冲突，不写入任何真实材料记录。",
    }


def _task_6_insufficient_and_conflict(
    *,
    local_service: MaterialsDataService,
    verifier: AgentTaskVerifier,
    trace_builder: TraceBundleBuilder,
    trace_file_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    missing_id = "mp-stage12-nonexistent"
    missing_call, missing_raw = _service_call(
        step_id="missing_material",
        tool="materials_data_query",
        args={"identifier": missing_id, "source": "materials_project"},
        function=lambda: local_service.query_material(
            missing_id,
            sources=["materials_project"],
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_material_query,
        source="materials_data_service:local_audit:materials_project",
        caveat="未命中时保留为空记录，不生成替代材料。",
    )
    queue_call, queue_raw = _service_call(
        step_id="review_queue_without_candidates",
        tool="active_learning_review_queue",
        args={"candidates": []},
        function=lambda: rank_review_queue([]),
        summarizer=_summarize_review_queue,
        source="model_services.active_learning:rank_review_queue",
        declared_status="needs_review",
        declared_outcome="low_confidence",
        review_required=True,
        caveat="没有真实候选时只报告 requires_live_dataset，不生成伪候选。",
    )
    conflict_probe = _conflict_fixture_probe(verifier)
    reasons: list[str] = []
    if missing_raw.get("status") != "not_found" or missing_raw.get("records"):
        reasons.append("missing_material_was_not_preserved_as_not_found")
    if missing_call["envelope"].get("outcome_class") != "no_match":
        reasons.append("missing_material_outcome_not_no_match")
    if (
        queue_raw.get("status") != "requires_live_dataset"
        or queue_raw.get("training_ingestion_allowed") is not False
    ):
        reasons.append("empty_active_learning_queue_did_not_fail_closed")
    if not conflict_probe.get("detected"):
        reasons.append("conflict_fixture_not_detected")
    citations = [
        _citation(
            "materials_data_service:local_audit:materials_project",
            "data/reports/stage9_2_3/materials_project_audit_report.json",
        ),
        _citation(
            "model_services.active_learning:rank_review_queue",
            "model_services/active_learning.py",
        ),
    ]
    return _finish_task(
        task_id="insufficient_evidence_and_conflict",
        title="证据不足或数据冲突时的处理",
        question="验证不存在材料、空主动学习队列和隔离数值冲突时的处理边界。",
        task_type="data_governance",
        calls=[missing_call, queue_call],
        verifier=verifier,
        trace_builder=trace_builder,
        output_artifacts=[trace_file_rel],
        citations=citations,
        answer="缺失证据返回 no_match 和 requires_live_dataset；冲突检测仅在显式夹具中验证。",
        passed=not reasons,
        failure_reasons=reasons,
        summary={
            "missing_material": _summarize_material_query(missing_raw),
            "review_queue": _summarize_review_queue(queue_raw),
            "conflict_contract_probe": conflict_probe,
        },
        scientific_status="needs_review",
        boundary=(
            "真实数据未命中时返回空记录；冲突处理只以标记为 fixture_only 的"
            "隔离夹具验证 Verifier，不能当作真实材料冲突证据。"
        ),
        review_required=True,
        trace_file_rel=trace_file_rel,
    )


def _task_7_degradation(
    *,
    root: Path,
    mp_id: str,
    jarvis_id: str,
    starry_id: str,
    mlip_service: MLIPService,
    verifier: AgentTaskVerifier,
    trace_builder: TraceBundleBuilder,
    trace_file_rel: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    production_service = MaterialsDataService(
        project_root=root,
        access_mode=PRODUCTION_ACCESS_MODE,
    )
    mp_block_call, mp_block_raw = _service_call(
        step_id="production_mp_block",
        tool="materials_data_query",
        args={"identifier": mp_id, "source": "materials_project"},
        function=lambda: production_service.query_material(
            mp_id,
            sources=["materials_project"],
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_material_query,
        source="materials_data_service:production:materials_project",
        caveat="默认 production 模式按 Registry fail-closed，不自动切换 local_audit。",
    )
    jarvis_block_call, jarvis_block_raw = _service_call(
        step_id="production_jarvis_block",
        tool="materials_data_query",
        args={"identifier": jarvis_id, "source": "jarvis"},
        function=lambda: production_service.query_material(
            jarvis_id,
            sources=["jarvis"],
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_material_query,
        source="materials_data_service:production:jarvis",
        caveat="默认 production 模式按 Registry fail-closed，不自动切换 local_audit。",
    )
    starry_block_call, starry_block_raw = _service_call(
        step_id="production_starry_block",
        tool="query_experimental_curves",
        args={"material": starry_id, "source": "starrydata2"},
        function=lambda: production_service.query_experimental_curves(
            starry_id,
            source="starrydata2",
            limit=5,
            trace_id=ToolTraceStore.new_trace_id(),
        ),
        summarizer=_summarize_curves,
        source="materials_data_service:production:starrydata2",
        caveat="默认 production 模式按 Registry fail-closed，不自动切换 local_audit。",
    )
    mlip_call, mlip_raw = _service_call(
        step_id="mlip_availability",
        tool="mlip_evaluate",
        args={"structure": {"formula": "Si"}},
        function=lambda: mlip_service.evaluate({
            "structure": {"formula": "Si"},
            "energy": True,
            "forces": True,
            "stress": True,
        }),
        summarizer=_summarize_mlip,
        source="model_services.mlip:MLIPService",
        caveat="MLIP 真实运行条件未满足时不生成伪能量、力或应力。",
    )
    calls = [
        mp_block_call,
        jarvis_block_call,
        starry_block_call,
        mlip_call,
    ]
    reasons: list[str] = []
    for label, raw in (
        ("materials_project", mp_block_raw),
        ("jarvis", jarvis_block_raw),
        ("starrydata2", starry_block_raw),
    ):
        if (
            raw.get("status") != "blocked_by_access_policy"
            or raw.get("ok") is not False
            or raw.get("records")
            or raw.get("access_mode") != PRODUCTION_ACCESS_MODE
        ):
            reasons.append(f"{label}_did_not_fail_closed_in_production")
        provenance = _mapping(raw.get("provenance"))
        if provenance.get("external_data_exposed_as_production") is not False:
            reasons.append(f"{label}_production_exposure_flag_changed")
    if (
        mlip_raw.get("status") != "requires_live_model"
        or mlip_raw.get("prediction") is not None
    ):
        reasons.append("mlip_attempted_to_fabricate_prediction")
    if any(
        call["envelope"].get("fallback")
        for call in calls
    ):
        reasons.append("unexpected_fallback_in_fail_closed_path")
    citations = [
        _citation(
            "data/external/registry/stage9_2_3_external_dataset_registry.json",
            "data/reports/stage9_3/stage9_3_acceptance.json",
        ),
        _citation(
            "model_services.mlip:MLIPService",
            "models/mlip",
        ),
    ]
    return _finish_task(
        task_id="source_unavailable_degradation",
        title="数据源不可用时的降级处理",
        question="验证三个外部数据源在 production 模式被阻断以及 MLIP 运行条件不满足时的 fail-closed 行为。",
        task_type="material_property",
        calls=calls,
        verifier=verifier,
        trace_builder=trace_builder,
        output_artifacts=[trace_file_rel],
        citations=citations,
        answer="外部数据源在 production 模式被阻断，MLIP 明确返回 requires_live_model 且无预测值。",
        passed=not reasons,
        failure_reasons=reasons,
        summary={
            "materials_project": _summarize_material_query(mp_block_raw),
            "jarvis": _summarize_material_query(jarvis_block_raw),
            "starrydata2": _summarize_curves(starry_block_raw),
            "mlip": _summarize_mlip(mlip_raw),
        },
        scientific_status="not_applicable",
        boundary=(
            "该任务验证的是缺数据或 MLIP 真实运行条件不满足时的显式降级和错误边界，"
            "不声称材料性质已得到预测。"
        ),
        review_required=True,
        trace_file_rel=trace_file_rel,
    )


def _build_release_checklist(
    root: Path,
    *,
    protected_hashes_unchanged: bool,
    unchanged_paths: list[str],
    changed_paths: list[str],
    task_summary: Mapping[str, Any],
    service_health: Mapping[str, Any],
) -> dict[str, Any]:
    stage8 = _read_json(root / "data/reports/stage8/stage8_acceptance.json") or {}
    stage8_requirements = [
        item
        for item in stage8.get("requirements") or []
        if isinstance(item, Mapping)
    ]
    pending_stage8 = [
        {
            "id": item.get("id"),
            "status": item.get("status"),
            "detail": item.get("detail"),
        }
        for item in stage8_requirements
        if item.get("status") != "verified"
    ]
    evidence_fusion = _read_json(
        root / "data/reports/stage8/evidence_fusion_live_holdout.json"
    ) or {}
    rollback = _read_json(
        root / "data/reports/stage8/rollback_validation.json"
    ) or {}
    manifest_paths = _find_release_manifest(root)
    git_snapshot = _git_snapshot(root)
    mlip_availability = _read_json(
        root / "data/reports/stage12/mlip_availability.json"
    ) or {}
    active_learning = _read_json(
        root / "data/reports/stage12/active_learning_contract.json"
    ) or {}

    checks = [
        {
            "id": "stage12_e2e_tasks",
            "required": True,
            "status": (
                "verified"
                if task_summary.get("failed_task_count") == 0
                and task_summary.get("task_count") == 7
                else "failed"
            ),
            "detail": (
                f"{task_summary.get('accepted_task_count', 0)}/"
                f"{task_summary.get('task_count', 0)} 个端到端任务按边界通过"
            ),
        },
        {
            "id": "service_health",
            "required": True,
            "status": service_health.get("status"),
            "detail": service_health.get("api_scope"),
        },
        {
            "id": "official_release_manifest",
            "required": True,
            "status": "verified" if manifest_paths else "needs_review",
            "detail": (
                f"found={manifest_paths}"
                if manifest_paths
                else "official_release_manifest_missing"
            ),
        },
        {
            "id": "clean_working_tree",
            "required": True,
            "status": (
                "verified"
                if git_snapshot.get("working_tree_clean") is True
                else "needs_review"
            ),
            "detail": f"changed_entry_count={git_snapshot.get('changed_entry_count')}",
        },
        {
            "id": "stage8_release_gate",
            "required": True,
            "status": (
                "verified"
                if stage8.get("status") == "verified"
                and stage8.get("release_ready") is True
                else "needs_review"
            ),
            "detail": f"stage8_status={stage8.get('status')}",
        },
        {
            "id": "stage8_evidence_fusion_holdout",
            "required": True,
            "status": evidence_fusion.get("status") or "needs_review",
            "detail": evidence_fusion.get("reason"),
        },
        {
            "id": "stage8_rollback_validation",
            "required": True,
            "status": rollback.get("status") or "needs_review",
            "detail": rollback.get("status"),
        },
        {
            "id": "mlip_live_weights",
            "required": False,
            "status": mlip_availability.get("status") or "requires_live_model",
            "detail": (
                f"asset_present={mlip_availability.get('model_asset_present')}; "
                f"runtime_dependency_available={mlip_availability.get('runtime_dependency_available')}; "
                f"live_inference_available={mlip_availability.get('live_inference_available')}"
            ),
        },
        {
            "id": "active_learning_real_candidates",
            "required": False,
            "status": (
                "verified"
                if active_learning.get("status") == "verified"
                else "requires_live_dataset"
            ),
            "detail": "当前只有契约夹具，没有真实候选队列",
        },
        {
            "id": "external_data_production_exposure",
            "required": False,
            "status": "needs_review",
            "detail": "Materials Project、JARVIS、Starrydata2 未获生产服务暴露授权",
        },
        {
            "id": "protected_project_files",
            "required": True,
            "status": "verified" if protected_hashes_unchanged else "failed",
            "detail": (
                f"unchanged={len(unchanged_paths)}, changed={changed_paths}"
            ),
        },
    ]
    blockers = [
        item["id"]
        for item in checks
        if item.get("required") and item.get("status") != "verified"
    ]
    return {
        "schema_version": STAGE12_RELEASE_CHECKLIST_SCHEMA,
        "generated_at": now_iso(),
        "status": "verified" if not blockers else "blocked",
        "checklist_complete": True,
        "release_ready": False,
        "official_release_manifest": bool(manifest_paths),
        "official_release_manifest_paths": manifest_paths,
        "release_manifest": False,
        "stage8": {
            "status": stage8.get("status"),
            "release_ready": stage8.get("release_ready"),
            "pending_requirements": pending_stage8,
        },
        "git": git_snapshot,
        "checks": checks,
        "blockers": blockers,
        "required_boundaries": {
            "evidence_fusion_live_holdout": evidence_fusion.get("status"),
            "mlip_weights": (
                "present"
                if mlip_availability.get("model_asset_present")
                else "missing"
            ),
            "active_learning_real_candidates": False,
            "data_services_production_exposure": False,
        },
        "boundary": (
            "Stage 12 端到端验收不替代 Stage 8 发布门禁；"
            "没有正式 Release Manifest、干净工作区和关闭的 Stage 8 门禁时，"
            "release_ready 必须保持 false。"
        ),
    }


def _markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Stage 12 端到端集成与交付验收报告",
        "",
        f"生成时间：`{report.get('generated_at')}`",
        "",
        f"- 验收状态：`{report.get('status')}`",
        f"- 任务行为通过：`{report.get('summary', {}).get('accepted_task_count')}`/"
        f"`{report.get('summary', {}).get('task_count')}`",
        f"- Release Ready：`{str(report.get('release_ready')).lower()}`",
        f"- 正式 Release Manifest：`{str(report.get('official_release_manifest')).lower()}`",
        "",
        "## 七类端到端任务",
        "",
        "| 任务 | 验收 | Verifier 状态 | 科学边界 | Trace |",
        "| --- | --- | --- | --- | --- |",
    ]
    for task in report.get("tasks") or []:
        lines.append(
            "| {title} (`{task_id}`) | {acceptance} | {execution} | {science} | `{trace}` |".format(
                title=task.get("title"),
                task_id=task.get("task_id"),
                acceptance=task.get("acceptance_status"),
                execution=task.get("execution_status"),
                science=task.get("scientific_status"),
                trace=task.get("trace_id"),
            )
        )
    lines.extend([
        "",
        "`acceptance_status=verified` 只表示任务按预期行为与边界执行；"
        "`execution_status=needs_review/degraded` 不会被改写成科学结论已验证。",
        "",
        "## 系统检查",
        "",
        "| 检查 | 状态 | 说明 |",
        "| --- | --- | --- |",
    ])
    for item in report.get("requirements") or []:
        lines.append(
            f"| `{item.get('id')}` | `{item.get('status')}` | {item.get('detail')} |"
        )
    lines.extend([
        "",
        "## 发布阻断项",
        "",
    ])
    blockers = report.get("release_blockers") or []
    if blockers:
        lines.extend(f"- `{item}`" for item in blockers)
    else:
        lines.append("- 无")
    lines.extend([
        "",
        "## 输出文件",
        "",
        f"- `{report.get('written_files', {}).get('execution_json')}`",
        f"- `{report.get('written_files', {}).get('execution_md')}`",
        f"- `{report.get('written_files', {}).get('trace_bundles')}`",
        f"- `{report.get('written_files', {}).get('service_health')}`",
        f"- `{report.get('written_files', {}).get('release_checklist')}`",
        "",
        report.get("boundary") or "",
        "",
    ])
    return "\n".join(lines)


def run_stage12_e2e_acceptance(
    root: str | Path,
    *,
    output_dir: str | Path | None = None,
    api_base_url: str | None = None,
    service_health: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Run the seven Stage 12 tasks and write non-release acceptance evidence."""
    project_root = Path(root).expanduser().resolve()
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else project_root / "data/reports/stage12"
    )
    targets = {
        "execution_json": output / REPORT_JSON_NAME,
        "execution_md": output / REPORT_MD_NAME,
        "trace_bundles": output / TRACE_BUNDLES_NAME,
        "service_health": output / SERVICE_HEALTH_NAME,
        "release_checklist": output / RELEASE_CHECKLIST_NAME,
    }
    existing = [path for path in targets.values() if path.exists()]
    if existing and not overwrite:
        existing_rel = ", ".join(_relative(path, project_root) for path in existing)
        raise FileExistsError(
            f"Stage 12 end-to-end outputs already exist: {existing_rel}"
        )

    protected_before = _hashes_for_paths(project_root, PROTECTED_RELATIVE_PATHS)
    mp_path = project_root / DEFAULT_MP_SUMMARY_REL
    jarvis_path = project_root / DEFAULT_JARVIS_ARCHIVE_REL
    starry_dir = project_root / DEFAULT_STARRY_STAGING_REL
    for required in (mp_path, jarvis_path, starry_dir):
        if not required.exists():
            raise FileNotFoundError(f"Stage 12 input is missing: {_relative(required, project_root)}")

    mp_id = _first_mp_id(mp_path)
    jarvis_id = _first_jarvis_id(jarvis_path)
    starry_id, starry_property = _first_starry_identity(starry_dir)

    local_service = MaterialsDataService(
        project_root=project_root,
        access_mode=LOCAL_AUDIT_ACCESS_MODE,
    )
    bandgap_service = BandGapService(project_root / "models")
    structure_service = CrystalStructureService()
    mlip_service = MLIPService(project_root)
    verifier = AgentTaskVerifier()
    trace_builder = TraceBundleBuilder()
    trace_file_rel = _relative(targets["trace_bundles"], project_root)

    health = (
        dict(service_health)
        if service_health is not None
        else collect_service_health(
            project_root,
            api_base_url=api_base_url,
        )
    )

    task_specs = [
        _task_1_single_material(
            project_root,
            structure_service=structure_service,
            bandgap_service=bandgap_service,
            verifier=verifier,
            trace_builder=trace_builder,
            trace_file_rel=trace_file_rel,
        ),
        _task_2_cross_source(
            local_service=local_service,
            mp_id=mp_id,
            jarvis_id=jarvis_id,
            verifier=verifier,
            trace_builder=trace_builder,
            trace_file_rel=trace_file_rel,
        ),
        _task_3_experimental_curves(
            local_service=local_service,
            starry_id=starry_id,
            starry_property=starry_property,
            verifier=verifier,
            trace_builder=trace_builder,
            trace_file_rel=trace_file_rel,
        ),
        _task_4_compare(
            local_service=local_service,
            mp_id=mp_id,
            starry_id=starry_id,
            starry_property=starry_property,
            verifier=verifier,
            trace_builder=trace_builder,
            trace_file_rel=trace_file_rel,
        ),
        _task_5_model_prediction(
            bandgap_service=bandgap_service,
            verifier=verifier,
            trace_builder=trace_builder,
            trace_file_rel=trace_file_rel,
        ),
        _task_6_insufficient_and_conflict(
            local_service=local_service,
            verifier=verifier,
            trace_builder=trace_builder,
            trace_file_rel=trace_file_rel,
        ),
        _task_7_degradation(
            root=project_root,
            mp_id=mp_id,
            jarvis_id=jarvis_id,
            starry_id=starry_id,
            mlip_service=mlip_service,
            verifier=verifier,
            trace_builder=trace_builder,
            trace_file_rel=trace_file_rel,
        ),
    ]
    tasks = [item[0] for item in task_specs]
    traces = {
        item[0]["task_id"]: item[1]
        for item in task_specs
    }

    protected_after = _hashes_for_paths(project_root, PROTECTED_RELATIVE_PATHS)
    changed_paths = [
        relative
        for relative in PROTECTED_RELATIVE_PATHS
        if protected_before.get(relative) != protected_after.get(relative)
    ]
    unchanged_paths = [
        relative
        for relative in PROTECTED_RELATIVE_PATHS
        if relative not in changed_paths
    ]
    protected_unchanged = not changed_paths
    acceptance_counts = Counter(item["acceptance_status"] for item in tasks)
    execution_counts = Counter(item["execution_status"] for item in tasks)
    trace_complete_count = sum(
        1 for item in tasks if item.get("trace_required_fields_complete") is True
    )
    summary = {
        "task_count": len(tasks),
        "accepted_task_count": acceptance_counts.get("verified", 0),
        "failed_task_count": acceptance_counts.get("failed", 0),
        "acceptance_status_counts": dict(sorted(acceptance_counts.items())),
        "execution_status_counts": dict(sorted(execution_counts.items())),
        "trace_complete_task_count": trace_complete_count,
        "review_required_task_count": sum(
            1 for item in tasks if item.get("review_required") is True
        ),
        "release_ready": False,
    }
    checklist = _build_release_checklist(
        project_root,
        protected_hashes_unchanged=protected_unchanged,
        unchanged_paths=unchanged_paths,
        changed_paths=changed_paths,
        task_summary=summary,
        service_health=health,
    )

    agent_probe = traces["single_material_structure_and_property"]["tool_calls"][0]
    agent_probe_envelope = _mapping(agent_probe.get("envelope"))
    health_ok = health.get("ok") is True
    requirements = [
        {
            "id": "seven_e2e_tasks",
            "status": (
                "verified"
                if summary["accepted_task_count"] == 7
                and summary["failed_task_count"] == 0
                else "failed"
            ),
            "detail": (
                f"{summary['accepted_task_count']}/7 个任务按各自边界通过"
            ),
        },
        {
            "id": "service_health_and_api",
            "status": health.get("status"),
            "detail": (
                f"scope={health.get('api_scope')}; "
                f"live_verified={health.get('live_api', {}).get('verified')}"
            ),
        },
        {
            "id": "agent_registered_tool_execution",
            "status": "verified" if agent_probe_envelope.get("status") == "ok" else "failed",
            "detail": "parse_composition 经共享 ToolExecutor 真实执行",
        },
        {
            "id": "data_and_model_provenance",
            "status": (
                "verified"
                if all(
                    task.get("citations") and task.get("tool_calls")
                    for task in tasks
                )
                else "failed"
            ),
            "detail": "每条任务保留来源、版本、模型或输入哈希与定位信息",
        },
        {
            "id": "trace_chain_complete",
            "status": "verified" if trace_complete_count == 7 else "failed",
            "detail": f"{trace_complete_count}/7 条 Trace Bundle 字段完整",
        },
        {
            "id": "fault_recovery_and_error_localization",
            "status": (
                "contract_verified"
                if health.get("error_localization_probe", {}).get("localized")
                and health.get("inherited_stage8_fault_evidence", {}).get("status")
                == "verified"
                else "needs_review"
            ),
            "detail": (
                "错误可定位探针通过；重试与故障恢复复用 Stage 8 已验收报告，"
                "本阶段未重新注入生产故障"
            ),
        },
        {
            "id": "output_auditability",
            "status": "verified" if trace_complete_count == 7 else "failed",
            "detail": "七项任务输出均带执行状态、科学边界、引用与独立 Trace",
        },
        {
            "id": "official_release_manifest",
            "status": "verified" if checklist.get("official_release_manifest") else "needs_review",
            "detail": (
                "正式 Release Manifest 已存在"
                if checklist.get("official_release_manifest")
                else "official_release_manifest_missing"
            ),
        },
        {
            "id": "stage8_release_gates",
            "status": (
                "verified"
                if checklist.get("stage8", {}).get("release_ready") is True
                else "needs_review"
            ),
            "detail": (
                "Stage 8 未关闭门禁："
                + ", ".join(
                    str(item.get("id"))
                    for item in checklist.get("stage8", {}).get(
                        "pending_requirements", []
                    )
                )
            ),
        },
        {
            "id": "protected_project_files",
            "status": "verified" if protected_unchanged else "failed",
            "detail": (
                f"{len(unchanged_paths)} 个保护文件未变化"
                if protected_unchanged
                else f"发生变化的保护文件：{changed_paths}"
            ),
        },
    ]
    failed_requirements = any(
        item.get("status") == "failed" for item in requirements
    )
    hard_failure = failed_requirements or not health_ok
    overall_status = "failed" if hard_failure else "verified_with_boundaries"
    report = {
        "schema_version": STAGE12_E2E_SCHEMA,
        "generated_at": now_iso(),
        "status": overall_status,
        "ok": not hard_failure,
        "release_ready": False,
        "official_release_manifest": bool(
            checklist.get("official_release_manifest")
        ),
        "scope": "stage12_end_to_end_material_ai_system_acceptance",
        "inputs": {
            "materials_project_id": mp_id,
            "jarvis_id": jarvis_id,
            "starrydata2_id": starry_id,
            "starrydata2_property": starry_property,
        },
        "summary": summary,
        "requirements": requirements,
        "tasks": tasks,
        "service_health": {
            "status": health.get("status"),
            "ok": health.get("ok"),
            "api_scope": health.get("api_scope"),
            "live_api_verified": health.get("live_api", {}).get("verified"),
            "isolated_api_verified": health.get(
                "isolated_api_contract", {}
            ).get("verified"),
            "gpu_integrity": health.get("gpu_integrity"),
        },
        "release_checklist": {
            "status": checklist.get("status"),
            "release_ready": checklist.get("release_ready"),
            "blockers": checklist.get("blockers"),
        },
        "release_blockers": list(checklist.get("blockers") or []),
        "protected_project_files": {
            relative: {
                "sha256": protected_after.get(relative),
                "unchanged": relative not in changed_paths,
            }
            for relative in PROTECTED_RELATIVE_PATHS
        },
        "production_weights_modified": False,
        "production_service_modified": False,
        "training_or_holdout_modified": False,
        "external_data_modified": False,
        "written_files": {
            key: _relative(path, project_root)
            for key, path in targets.items()
        },
        "source_versions": {
            "materials_project": (
                ((tasks[1]["summary"].get("materials_project") or {}).get("records") or [{}])[0]
            ).get("source_version"),
            "jarvis": (
                ((tasks[1]["summary"].get("jarvis") or {}).get("records") or [{}])[0]
            ).get("source_version"),
            "starrydata2": (
                ((tasks[2]["summary"].get("source_versions") or [None])[0])
            ),
            "band_gap_model_sha256": tasks[4]["summary"].get("model_sha256"),
            "crystal_structure_input_sha256": tasks[0]["summary"].get(
                "structure", {}
            ).get("input_sha256"),
            "mlip_status": tasks[6]["summary"].get("mlip", {}).get("raw_status"),
        },
        "boundary": (
            "Stage 12 已验证七类材料 AI 端到端任务、真实 API 健康、来源与 Trace 串联；"
            "needs_review、degraded、MLIP 真实运行条件未满足、外部数据权限以及 Stage 8 未关闭门禁"
            "全部保留。当前不具备正式发布条件。"
        ),
        "config_sha256": protected_after.get("config.json"),
    }

    if write_reports:
        output.mkdir(parents=True, exist_ok=True)
        _write_json(targets["service_health"], health)
        _write_json(targets["release_checklist"], checklist)
        _write_json(targets["trace_bundles"], {
            "schema_version": STAGE12_TRACE_COLLECTION_SCHEMA,
            "generated_at": report["generated_at"],
            "task_count": len(traces),
            "traces": traces,
        })
        _write_json(targets["execution_json"], report)
        targets["execution_md"].write_text(_markdown(report), encoding="utf-8")
    return report


__all__ = [
    "PROTECTED_RELATIVE_PATHS",
    "RELEASE_CHECKLIST_NAME",
    "REPORT_JSON_NAME",
    "REPORT_MD_NAME",
    "SERVICE_HEALTH_NAME",
    "STAGE12_E2E_SCHEMA",
    "STAGE12_RELEASE_CHECKLIST_SCHEMA",
    "STAGE12_SERVICE_HEALTH_SCHEMA",
    "STAGE12_TRACE_COLLECTION_SCHEMA",
    "TRACE_BUNDLES_NAME",
    "collect_service_health",
    "run_stage12_e2e_acceptance",
]
