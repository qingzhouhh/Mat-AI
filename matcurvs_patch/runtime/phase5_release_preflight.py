"""Read-only ROADMAP Phase 5 release preflight view.

Phase 5 includes live service acceptance, isolated deployment and real
rollback verification, all of which need separate authorization.  This module
builds only the offline preflight layer.  It reuses the existing release,
model-admission and rollback evidence; it does not create a second release
gate, probe or start a service, create a formal release manifest, modify
production state or claim that an offline check is a live verification.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE5_VIEW_SCHEMA = "mat-ai/roadmap-phase5-release-preflight-view/v1"

PHASE0_ACCEPTANCE = "docs/roadmap/phase0/MAT_AI_ROADMAP_ACCEPTANCE.json"
PHASE3_ACCEPTANCE = "docs/roadmap/phase3/MAT_AI_PHASE3_ACCEPTANCE.json"
PHASE4_ACCEPTANCE = "docs/roadmap/phase4/MAT_AI_PHASE4_ACCEPTANCE.json"
PHASE4_MATRIX = "docs/roadmap/phase4/MAT_AI_MODEL_ADMISSION_MATRIX.json"
WP6_ACCEPTANCE = (
    "docs/release/stage20/wp6_model_dependencies/wp6_6_5_acceptance.json"
)
WP6_BLOCKER_MATRIX = (
    "docs/release/stage20/wp6_model_dependencies/wp6_6_5_blocker_matrix.json"
)
WP6_PROFILE_ADMISSION = (
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_6_5_profile_admission.json"
)
WP6_REBUILD_ACCEPTANCE = (
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_6_2_rebuild_acceptance.json"
)
WP6_GPU_ACCEPTANCE = (
    "docs/release/stage20/wp6_model_dependencies/wp6_6_3_acceptance.json"
)
WP6_GPU_PROBE = (
    "docs/release/stage20/wp6_model_dependencies/wp6_6_3_gpu_acceptance.json"
)
WP6_INFERENCE_ACCEPTANCE = (
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_6_3_inference_acceptance.json"
)
WP6_DATA_ACCEPTANCE = (
    "docs/release/stage20/wp6_model_dependencies/wp6_6_4_acceptance.json"
)
WP6_DATA_RIGHTS = (
    "docs/release/stage20/wp6_model_dependencies/wp6_6_4_data_rights_audit.json"
)
WP6_PERMISSION_MATRIX = (
    "docs/release/stage20/wp6_model_dependencies/wp6_6_4_permission_matrix.json"
)
WP6_PRODUCTION_APPROVALS = (
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_6_4_production_exposure_approvals.json"
)
WP4_ROLLBACK_RESULT = (
    "docs/release/stage20/wp4_rollback/wp4_execution_result.json"
)
WP4_ROLLBACK_PREFLIGHT = (
    "docs/release/stage20/wp4_rollback/wp4_isolation_preflight.json"
)
WP4_ROLLBACK_READINESS = (
    "docs/release/stage20/wp4_rollback/wp4_isolation_readiness_audit.json"
)
WP7_ACCEPTANCE = "docs/release/stage20/wp7/wp7_acceptance.json"
WP7_CANDIDATE = "docs/release/stage20/wp7/wp7_release_candidate_manifest.json"
WP7_STAGE8_GATES = (
    "docs/release/stage20/wp7/wp7_stage8_gate_reacceptance.json"
)
WP8_BASELINE = "docs/release/stage20/wp8/wp8_baseline.json"
WP8_ACTION_PLAN = "docs/release/stage20/wp8/wp8_blocker_action_plan.json"
WP9_G7_ACCEPTANCE = (
    "docs/audit/wp9_2_reference_benchmark_20261229T103059Z/"
    "WP9_2_ACCEPTANCE.json"
)
WP9_G7_RECOMMENDATION = (
    "docs/audit/wp9_2_reference_benchmark_20261229T103059Z/"
    "WP9_2_G7_UPDATE_RECOMMENDATION.json"
)
WP10_G9_ACCEPTANCE = (
    "docs/audit/wp10_12_candidate_acceptance_20261230T004432Z/"
    "WP10_CANDIDATE_ACCEPTANCE.json"
)
MCP_REGISTRY = "deploy/mcp_registry.json"
COMPOSE_FILE = "deploy/docker-compose.yml"
MODEL_MANIFEST = "deploy/model_assets.manifest.json"
LOCAL_STACK_SCRIPT = "scripts/local_stack.sh"
API_SOURCE = "agent/api.py"
WORKBENCH_GUIDE = "docs/WP8_RESEARCH_WORKBENCH_GUIDE.md"
LIVE_SERVICE_PROBE = "docs/roadmap/phase5/MAT_AI_LIVE_SERVICE_PROBE.json"

PHASE5_INPUT_FILES: tuple[tuple[str, str], ...] = (
    (PHASE0_ACCEPTANCE, "phase0_baseline"),
    (PHASE3_ACCEPTANCE, "phase3_data_governance"),
    (PHASE4_ACCEPTANCE, "phase4_model_admission_acceptance"),
    (PHASE4_MATRIX, "phase4_model_admission_matrix"),
    (WP6_ACCEPTANCE, "wp6_6_5_final_acceptance"),
    (WP6_BLOCKER_MATRIX, "wp6_6_5_blocker_matrix"),
    (WP6_PROFILE_ADMISSION, "wp6_6_5_profile_admission"),
    (WP6_REBUILD_ACCEPTANCE, "wp6_6_2_clean_rebuild"),
    (WP6_GPU_ACCEPTANCE, "wp6_6_3_runtime_acceptance"),
    (WP6_GPU_PROBE, "wp6_6_3_gpu_probe"),
    (WP6_INFERENCE_ACCEPTANCE, "wp6_6_3_model_inference"),
    (WP6_DATA_ACCEPTANCE, "wp6_6_4_data_governance_acceptance"),
    (WP6_DATA_RIGHTS, "wp6_6_4_data_rights"),
    (WP6_PERMISSION_MATRIX, "wp6_6_4_permission_matrix"),
    (WP6_PRODUCTION_APPROVALS, "wp6_6_4_production_approvals"),
    (WP4_ROLLBACK_RESULT, "wp4_rollback_execution"),
    (WP4_ROLLBACK_PREFLIGHT, "wp4_isolated_rollback_preflight"),
    (WP4_ROLLBACK_READINESS, "wp4_isolated_rollback_readiness"),
    (WP7_ACCEPTANCE, "wp7_acceptance"),
    (WP7_CANDIDATE, "wp7_release_candidate"),
    (WP7_STAGE8_GATES, "wp7_stage8_gate_reacceptance"),
    (WP8_BASELINE, "wp8_release_baseline"),
    (WP8_ACTION_PLAN, "wp8_blocker_action_plan"),
    (WP9_G7_ACCEPTANCE, "wp9_2_g7_acceptance"),
    (WP9_G7_RECOMMENDATION, "wp9_2_g7_recommendation"),
    (WP10_G9_ACCEPTANCE, "wp10_12_g9_acceptance"),
    (MCP_REGISTRY, "mcp_registry"),
    (COMPOSE_FILE, "compose_topology"),
    (MODEL_MANIFEST, "model_asset_manifest"),
    (LOCAL_STACK_SCRIPT, "local_stack_script"),
    (API_SOURCE, "api_route_source"),
    (WORKBENCH_GUIDE, "workbench_contract_guide"),
    (LIVE_SERVICE_PROBE, "phase5_live_service_presence_probe"),
)

GATE_STATUSES = (
    "contract_verified",
    "offline_tested",
    "requires_live_service",
    "requires_isolated_deployment_authorization",
    "requires_real_rollback_authorization",
    "blocked",
    "external_dependency",
)
PASSING_OFFLINE_STATUSES = ("contract_verified", "offline_tested")
REQUIRED_GATE_IDS = (
    "source_baseline_integrity",
    "mcp_and_workbench_contract",
    "historical_clean_rebuild",
    "historical_gpu_bounded_inference",
    "live_service_acceptance",
    "isolated_deployment_rehearsal",
    "real_rollback_verification",
    "g7_scientific_validation",
    "g9_candidate_acceptance",
    "data_production_authorization",
    "model_family_release_admission",
    "release_candidate_binding",
    "formal_release_manifest",
)
WORKBENCH_ROUTE_TOKENS = (
    "/v1/jobs/{job_id}/workbench",
    "/v1/artifacts",
    "/v1/traces/{trace_id}",
    "/v1/reviews/{review_id}",
    "/v1/reviews/{review_id}/revisions",
)


def _now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deduplicate(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(item for item in values if item))


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _string_list(value: Any) -> list[str]:
    return _deduplicate(
        str(item).strip()
        for item in _sequence(value)
        if str(item or "").strip()
    )


def _load_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"missing:{path.name}"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"invalid_json:{path.name}:{type(exc).__name__}"
    if not isinstance(payload, Mapping):
        return None, f"not_object:{path.name}"
    return dict(payload), None


def input_fingerprints(
    project_root: str | Path = PROJECT_ROOT,
    entries: Sequence[tuple[str, str]] = PHASE5_INPUT_FILES,
) -> list[dict[str, Any]]:
    """Return project-relative SHA-256 fingerprints for Phase 5 inputs."""
    root = Path(project_root).expanduser().resolve()
    records: list[dict[str, Any]] = []
    for relative, role in entries:
        path = root / relative
        exists = path.is_file()
        records.append({
            "path": relative,
            "role": role,
            "exists": exists,
            "bytes": path.stat().st_size if exists else None,
            "sha256": _file_digest(path) if exists else None,
        })
    return records


def _load_evidence(
    project_root: Path,
    entries: Sequence[tuple[str, str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str], list[str]]:
    payloads: dict[str, dict[str, Any]] = {}
    texts: dict[str, str] = {}
    errors: list[str] = []
    for relative, role in entries:
        path = project_root / relative
        if not path.is_file():
            errors.append(f"missing:{role}:{relative}")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            errors.append(f"unreadable:{role}:{type(exc).__name__}")
            continue
        texts[role] = text
        if path.suffix == ".json":
            payload, error = _load_json_object(path)
            if error:
                errors.append(f"{error}:{role}")
            elif payload is not None:
                payloads[role] = payload
    return payloads, texts, errors


def _make_gate(
    *,
    gate_id: str,
    title: str,
    status: str,
    passed: bool,
    blocking_reasons: Sequence[str],
    evidence_refs: Sequence[str],
    release_blocking: bool = True,
    required_authorization: Sequence[str] = (),
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in GATE_STATUSES:
        raise ValueError(f"unsupported gate status: {status}")
    if passed and status not in PASSING_OFFLINE_STATUSES:
        raise ValueError(f"gate cannot pass with non-offline status: {status}")
    reasons = _deduplicate(blocking_reasons)
    if not passed and not reasons:
        reasons = ["acceptance_criteria_not_satisfied"]
    return {
        "gate_id": gate_id,
        "title": title,
        "status": status,
        "passed": bool(passed),
        "release_blocking": bool(release_blocking),
        "blocking_reasons": reasons,
        "required_authorization": _string_list(required_authorization),
        "evidence_refs": _string_list(evidence_refs),
        "details": dict(details or {}),
    }


def _compose_service_names(text: str) -> list[str]:
    """Read-only extraction of top-level service names from Compose YAML."""
    names: list[str] = []
    in_services = False
    for line in text.splitlines():
        if line.strip() == "services:" and not line.startswith((" ", "\t")):
            in_services = True
            continue
        if not in_services:
            continue
        if line and not line.startswith((" ", "\t", "#")):
            break
        match = re.match(r"^  ([A-Za-z0-9_.-]+):\s*$", line)
        if match:
            names.append(match.group(1))
    return _deduplicate(names)


def _compact_mandatory_gates(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in _sequence(payload.get("mandatory_gates")):
        row = _mapping(item)
        rows.append({
            "mandatory_id": row.get("mandatory_id"),
            "mapped_blocker_id": row.get("mapped_blocker_id"),
            "title": row.get("title"),
            "current_status": row.get("current_status"),
            "mandatory_preserved": row.get("mandatory_preserved"),
            "resolved_in_wp6_6": row.get("resolved_in_wp6_6"),
            "evidence_refs": _string_list(row.get("evidence_refs")),
        })
    return rows


def _compact_profile_admission(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in _sequence(payload.get("profiles")):
        row = _mapping(item)
        rows.append({
            "profile": row.get("profile"),
            "admitted": row.get("admitted") is True,
            "blocked": row.get("blocked") is True,
            "excluded": row.get("excluded") is True,
            "scope_decision": row.get("scope_decision"),
            "residual_blockers": _string_list(row.get("residual_blockers")),
        })
    return rows


def _compact_open_actions(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected = (
        "blocker_id",
        "title",
        "current_status",
        "priority",
        "owner_work_package",
        "wp8_workstream",
        "blocks_formal_release",
        "blocks_core_agent_platform_delivery",
        "closure_requires_authorized_change",
        "approval_recorded",
        "local_read_only_next_step",
    )
    for item in _sequence(payload.get("actions")):
        row = _mapping(item)
        projected = {key: row.get(key) for key in selected}
        projected["required_evidence_count"] = len(
            _string_list(row.get("required_evidence"))
        )
        rows.append(projected)
    return rows


def build_phase5_release_preflight_view(
    project_root: str | Path = PROJECT_ROOT,
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the Phase 5 view, including recorded probe evidence only."""
    root = Path(project_root).expanduser().resolve()
    timestamp = generated_at or _now()
    fingerprints = input_fingerprints(root)
    payloads, texts, load_errors = _load_evidence(root, PHASE5_INPUT_FILES)

    phase0 = payloads.get("phase0_baseline", {})
    phase3 = payloads.get("phase3_data_governance", {})
    phase4 = payloads.get("phase4_model_admission_acceptance", {})
    phase4_matrix = payloads.get("phase4_model_admission_matrix", {})
    wp6_acceptance = payloads.get("wp6_6_5_final_acceptance", {})
    wp6_matrix = payloads.get("wp6_6_5_blocker_matrix", {})
    wp6_profiles = payloads.get("wp6_6_5_profile_admission", {})
    rebuild = payloads.get("wp6_6_2_clean_rebuild", {})
    gpu_acceptance = payloads.get("wp6_6_3_runtime_acceptance", {})
    gpu_probe = payloads.get("wp6_6_3_gpu_probe", {})
    inference = payloads.get("wp6_6_3_model_inference", {})
    data_acceptance = payloads.get("wp6_6_4_data_governance_acceptance", {})
    data_rights = payloads.get("wp6_6_4_data_rights", {})
    rollback_result = payloads.get("wp4_rollback_execution", {})
    rollback_preflight = payloads.get("wp4_isolated_rollback_preflight", {})
    rollback_readiness = payloads.get("wp4_isolated_rollback_readiness", {})
    wp7 = payloads.get("wp7_acceptance", {})
    wp7_candidate = payloads.get("wp7_release_candidate", {})
    wp7_gates = payloads.get("wp7_stage8_gate_reacceptance", {})
    wp8_baseline = payloads.get("wp8_release_baseline", {})
    wp8_actions = payloads.get("wp8_blocker_action_plan", {})
    g7_acceptance = payloads.get("wp9_2_g7_acceptance", {})
    g7_recommendation = payloads.get("wp9_2_g7_recommendation", {})
    g9_acceptance = payloads.get("wp10_12_g9_acceptance", {})
    mcp_registry = payloads.get("mcp_registry", {})
    live_probe = payloads.get("phase5_live_service_presence_probe", {})

    mcp_servers = [
        _mapping(item)
        for item in _sequence(mcp_registry.get("servers"))
    ]
    mcp_inventory = [
        {
            "name": item.get("name"),
            "module": item.get("module"),
            "port": item.get("port"),
            "http_path": item.get("http_path"),
            "tool_count": len(_sequence(item.get("tools"))),
            "live_verified": False,
        }
        for item in mcp_servers
    ]
    mcp_server_count = len(mcp_servers)
    mcp_tool_count = sum(row["tool_count"] for row in mcp_inventory)
    wp7_summary = _mapping(wp7.get("summary"))
    mcp_contract_matches_wp7 = (
        mcp_server_count == wp7_summary.get("mcp_server_count")
        and mcp_tool_count == wp7_summary.get("mcp_tool_count")
    )
    registry_contract_ok = (
        mcp_server_count == 7
        and mcp_tool_count == 44
        and len({row["name"] for row in mcp_inventory}) == mcp_server_count
        and mcp_contract_matches_wp7
    )

    compose_services = _compose_service_names(texts.get("compose_topology", ""))
    api_source = texts.get("api_route_source", "")
    workbench_guide = texts.get("workbench_contract_guide", "")
    workbench_routes_present = {
        route: route in api_source for route in WORKBENCH_ROUTE_TOKENS
    }
    workbench_contract_ok = (
        bool(workbench_guide)
        and all(workbench_routes_present.values())
    )
    live_presence_probe_executed = (
        live_probe.get("presence_probe_executed") is True
    )
    running_service_detected = live_probe.get("any_service_available") is True
    live_network_requests_executed = (
        live_probe.get("network_requests_executed") is True
    )
    live_probe_reported_verified = live_probe.get("live_verified") is True

    rebuild_checks = _mapping(rebuild.get("checks"))
    rebuild_verified = (
        rebuild.get("clean_rebuild_verified") is True
        and rebuild.get("wp6_6_2_complete") is True
        and rebuild_checks.get("four_profiles_verified") is True
        and len(_mapping(rebuild.get("profiles"))) == 4
    )
    gpu_acceptance_checks = _mapping(gpu_acceptance.get("checks"))
    inference_summary = _mapping(inference.get("summary"))
    gpu_bounded_verified = (
        gpu_acceptance.get("gpu_integrity_verified") is True
        and gpu_probe.get("gpu_integrity_verified") is True
        and gpu_acceptance_checks.get("bounded_probe_completed") is True
        and inference_summary.get("failed_model_count") == 0
        and gpu_acceptance.get("release_ready") is False
        and gpu_acceptance_checks.get("scientific_accuracy_not_overclaimed") is True
    )

    wp6_summary = _mapping(wp6_matrix.get("summary"))
    wp8_summary = _mapping(wp8_actions.get("summary"))
    phase4_summary = _mapping(phase4.get("summary"))
    phase4_decisions = _mapping(phase4.get("decision"))
    data_summary = _mapping(data_acceptance.get("summary"))
    wp7_candidate_summary = _mapping(wp7_candidate.get("summary"))
    rollback_payload = _mapping(rollback_result)
    rollback_preflight_blockers = _string_list(
        rollback_preflight.get("blockers")
    )
    rollback_readiness_status = rollback_readiness.get("status")
    stage8_summary = _mapping(wp7_gates.get("summary"))
    formal_manifest_exists = (root / "data/release_manifest.json").exists()

    gates: list[dict[str, Any]] = []
    gates.append(_make_gate(
        gate_id="source_baseline_integrity",
        title="Phase 5来源基线可读取且摘要可绑定",
        status="offline_tested" if not load_errors else "blocked",
        passed=not load_errors,
        blocking_reasons=[f"source_load_error:{item}" for item in load_errors],
        evidence_refs=[item[0] for item in PHASE5_INPUT_FILES],
        release_blocking=True,
        details={
            "source_file_count": len(PHASE5_INPUT_FILES),
            "source_load_error_count": len(load_errors),
            "formal_release_manifest_path_exists": formal_manifest_exists,
        },
    ))
    gates.append(_make_gate(
        gate_id="mcp_and_workbench_contract",
        title="MCP注册表与Workbench只读接口契约",
        status="contract_verified" if registry_contract_ok and workbench_contract_ok else "blocked",
        passed=registry_contract_ok and workbench_contract_ok,
        blocking_reasons=[
            reason
            for condition, reason in (
                (registry_contract_ok, "mcp_registry_contract_mismatch"),
                (workbench_contract_ok, "workbench_route_contract_incomplete"),
            )
            if not condition
        ],
        evidence_refs=(
            MCP_REGISTRY,
            API_SOURCE,
            WORKBENCH_GUIDE,
            WP7_CANDIDATE,
        ),
        release_blocking=True,
        details={
            "mcp_server_count": mcp_server_count,
            "mcp_tool_count": mcp_tool_count,
            "mcp_contract_matches_existing_7_44_baseline": (
                mcp_server_count == 7 and mcp_tool_count == 44
            ),
            "workbench_routes": workbench_routes_present,
            "live_service_probe_performed": False,
            "live_service_verified": False,
        },
    ))
    gates.append(_make_gate(
        gate_id="historical_clean_rebuild",
        title="四Profile历史干净重建证据",
        status="offline_tested" if rebuild_verified else "blocked",
        passed=rebuild_verified,
        blocking_reasons=(
            [] if rebuild_verified else ["historical_clean_rebuild_evidence_missing"]
        ),
        evidence_refs=(WP6_REBUILD_ACCEPTANCE,),
        release_blocking=True,
        details={
            "historical_clean_rebuild_verified": rebuild.get(
                "clean_rebuild_verified"
            )
            is True,
            "profile_count": len(_mapping(rebuild.get("profiles"))),
            "live_or_deployment_verified_in_phase5": False,
        },
    ))
    gates.append(_make_gate(
        gate_id="historical_gpu_bounded_inference",
        title="历史GPU完整性与有界模型推理证据",
        status="offline_tested" if gpu_bounded_verified else "blocked",
        passed=gpu_bounded_verified,
        blocking_reasons=(
            [] if gpu_bounded_verified else ["historical_gpu_or_inference_evidence_incomplete"]
        ),
        evidence_refs=(WP6_GPU_ACCEPTANCE, WP6_GPU_PROBE, WP6_INFERENCE_ACCEPTANCE),
        release_blocking=True,
        details={
            "historical_gpu_integrity_verified": gpu_acceptance.get(
                "gpu_integrity_verified"
            )
            is True,
            "verified_inference_count": inference_summary.get(
                "verified_inference_count"
            ),
            "scientifically_verified": False,
            "live_or_deployment_verified_in_phase5": False,
        },
    ))
    gates.append(_make_gate(
        gate_id="live_service_acceptance",
        title="当前API、Worker、MCP与Workbench实时验收",
        status="requires_live_service",
        passed=False,
        blocking_reasons=_deduplicate([
            *(
                _string_list(live_probe.get("blocking_reasons"))
                if live_presence_probe_executed
                else ["live_service_presence_probe_not_executed"]
            ),
            "live_service_acceptance_not_verified",
        ]),
        evidence_refs=(
            LIVE_SERVICE_PROBE,
            WP7_CANDIDATE,
            MCP_REGISTRY,
            COMPOSE_FILE,
            WORKBENCH_GUIDE,
            LOCAL_STACK_SCRIPT,
        ),
        release_blocking=True,
        required_authorization=["live_service_read_only_or_start_restart_authorization"],
        details={
            "mcp_server_count": mcp_server_count,
            "mcp_tool_count": mcp_tool_count,
            "compose_services": compose_services,
            "presence_probe_executed": live_presence_probe_executed,
            "running_service_detected": running_service_detected,
            "network_requests_executed": live_network_requests_executed,
            "protocol_level_live_acceptance_executed": live_network_requests_executed,
            "live_verified": live_probe_reported_verified,
        },
    ))
    gates.append(_make_gate(
        gate_id="isolated_deployment_rehearsal",
        title="隔离部署与环境重审演练",
        status="requires_isolated_deployment_authorization",
        passed=False,
        blocking_reasons=[
            "isolated_deployment_not_authorized_or_executed",
            "historical_clean_rebuild_is_not_current_deployment",
            "formal_release_manifest_missing",
        ],
        evidence_refs=(WP6_REBUILD_ACCEPTANCE, WP7_CANDIDATE, COMPOSE_FILE),
        release_blocking=True,
        required_authorization=["isolated_deployment_and_environment_reaudit_authorization"],
        details={
            "isolated_deployment_verified": False,
            "production_state_modified": False,
        },
    ))
    gates.append(_make_gate(
        gate_id="real_rollback_verification",
        title="真实制品回滚验证",
        status="requires_real_rollback_authorization",
        passed=False,
        blocking_reasons=[
            "real_rollback_not_executed",
            *[
                f"rollback_preflight:{item}"
                for item in rollback_preflight_blockers[:8]
            ],
            "rollback_prerequisites_not_met",
        ],
        evidence_refs=(WP4_ROLLBACK_RESULT, WP4_ROLLBACK_PREFLIGHT, WP4_ROLLBACK_READINESS),
        release_blocking=True,
        required_authorization=["real_rollback_with_previous_stable_release_authorization"],
        details={
            "executed": rollback_payload.get("executed") is True,
            "actual_rollback_verified": rollback_payload.get(
                "actual_rollback_verified"
            )
            is True,
            "rollback_prerequisites_met": rollback_preflight.get(
                "rollback_prerequisites_met"
            )
            is True,
            "readiness_status": rollback_readiness_status,
            "production_state_modified": rollback_payload.get(
                "production_state_modified"
            )
            is True,
        },
    ))

    g7_blockers = _string_list(
        _mapping(_mapping(g7_recommendation.get("assessment")).get("blocking_reasons_for_formal_g7"))
        or _mapping(g7_acceptance.get("g7")).get("note")
    )
    g7_ready = _mapping(g7_acceptance.get("g7")).get("g7_ready") is True
    g7_recommendation_ready = g7_recommendation.get("g7_ready") is True
    gates.append(_make_gate(
        gate_id="g7_scientific_validation",
        title="G7科学验证门禁",
        status="external_dependency",
        passed=False,
        blocking_reasons=[
            "g7_ready_false",
            *[f"g7:{item}" for item in g7_blockers[:8]],
            f"scientific_family_count:{phase4_summary.get('scientifically_evaluated_family_count', 0)}",
        ],
        evidence_refs=(WP9_G7_ACCEPTANCE, WP9_G7_RECOMMENDATION, PHASE4_ACCEPTANCE),
        release_blocking=True,
        required_authorization=["independent_scientific_validation_and_human_approval"],
        details={
            "g7_ready": g7_ready or g7_recommendation_ready,
            "scientifically_verified": wp7.get(
                "scientific_accuracy_independently_verified"
            )
            is True,
            "scientifically_evaluated_family_count": phase4_summary.get(
                "scientifically_evaluated_family_count"
            ),
        },
    ))

    g9_passed = g9_acceptance.get("g9_candidate_acceptance_passed") is True
    gates.append(_make_gate(
        gate_id="g9_candidate_acceptance",
        title="G9模型候选验收门禁",
        status="blocked",
        passed=False,
        blocking_reasons=[
            "g9_candidate_acceptance_failed",
            f"g9_accepted_candidate_count:{g9_acceptance.get('accepted_candidate_count', 0)}",
            *[f"g9:{item}" for item in _string_list(g9_acceptance.get("blocked_reasons"))[:8]],
        ],
        evidence_refs=(WP10_G9_ACCEPTANCE, PHASE4_ACCEPTANCE),
        release_blocking=True,
        required_authorization=["candidate_training_validation_and_human_g9_approval"],
        details={
            "g9_candidate_acceptance_passed": g9_passed,
            "decision": g9_acceptance.get("decision"),
            "candidate_promoted": g9_acceptance.get("candidate_promoted") is True,
            "wp11_release_candidate_allowed": g9_acceptance.get(
                "wp11_release_candidate_allowed"
            )
            is True,
        },
    ))

    data_production_count = data_summary.get(
        "approved_production_source_count"
    )
    gates.append(_make_gate(
        gate_id="data_production_authorization",
        title="外部数据生产使用与服务暴露授权",
        status="external_dependency",
        passed=False,
        blocking_reasons=[
            "production_data_authorization_missing",
            "service_exposure_approval_missing",
            "data_access_remains_local_only",
            f"approved_production_source_count:{data_production_count}",
        ],
        evidence_refs=(
            WP6_DATA_ACCEPTANCE,
            WP6_DATA_RIGHTS,
            WP6_PERMISSION_MATRIX,
            WP6_PRODUCTION_APPROVALS,
            PHASE3_ACCEPTANCE,
        ),
        release_blocking=True,
        required_authorization=["formal_data_license_and_service_exposure_approval"],
        details={
            "approved_production_source_count": data_production_count,
            "internal_production_allowed_count": data_summary.get(
                "internal_production_allowed_count"
            ),
            "external_exposure_allowed_count": data_summary.get(
                "external_exposure_allowed_count"
            ),
            "release_ready": data_rights.get("release_ready") is True,
        },
    ))

    production_family_count = phase4_summary.get(
        "production_approved_family_count"
    )
    gates.append(_make_gate(
        gate_id="model_family_release_admission",
        title="四类模型发布准入",
        status="blocked",
        passed=False,
        blocking_reasons=[
            "no_model_family_production_approved",
            f"production_approved_family_count:{production_family_count}",
            "production_promotion_allowed_false",
            f"phase4_full_complete:{phase4.get('phase4_full_complete')}",
        ],
        evidence_refs=(PHASE4_ACCEPTANCE, PHASE4_MATRIX),
        release_blocking=True,
        details={
            "family_count": phase4_summary.get("family_count"),
            "production_approved_family_count": production_family_count,
            "candidate_accepted_family_count": phase4_summary.get(
                "candidate_accepted_family_count"
            ),
            "production_promotion_allowed": phase4_decisions.get(
                "production_promotion_allowed"
            )
            is True,
        },
    ))

    candidate_blockers = _string_list(wp7_candidate.get("blockers"))
    required_missing = _string_list(
        wp7_candidate_summary.get("required_missing_asset_ids")
    )
    gates.append(_make_gate(
        gate_id="release_candidate_binding",
        title="发布候选资产、证据与工作区绑定",
        status="blocked",
        passed=False,
        blocking_reasons=[
            *[f"candidate_blocker:{item}" for item in candidate_blockers[:12]],
            *[f"required_asset_missing:{item}" for item in required_missing],
        ],
        evidence_refs=(WP7_CANDIDATE, WP7_ACCEPTANCE, WP7_STAGE8_GATES),
        release_blocking=True,
        details={
            "candidate_id": wp7_candidate.get("candidate_id"),
            "candidate_status": wp7_candidate.get("status"),
            "candidate_release_eligible_gate_count": wp7_candidate_summary.get(
                "candidate_release_eligible_gate_count"
            ),
            "release_eligible_asset_count": wp7_candidate_summary.get(
                "release_eligible_asset_count"
            ),
            "stage8_open_gate_ids": _string_list(
                stage8_summary.get("open_gate_ids")
            ),
            "working_tree_clean": _mapping(wp7_candidate.get("git")).get(
                "working_tree_clean"
            )
            is True,
        },
    ))

    all_release_gates = [
        gate for gate in gates if gate["gate_id"] != "formal_release_manifest"
    ]
    blocking_gates = [
        gate for gate in all_release_gates
        if gate["release_blocking"] and not gate["passed"]
    ]
    manifest_creation_allowed = (
        not blocking_gates
        and not formal_manifest_exists
        and wp6_summary.get("unresolved_blocker_count") == 0
        and wp8_summary.get("unresolved_action_count") == 0
    )
    manifest_reasons = [
        f"open_release_gate:{gate['gate_id']}" for gate in blocking_gates
    ]
    if wp6_summary.get("unresolved_blocker_count", 0):
        manifest_reasons.append(
            f"wp6_unresolved_blocker_count:{wp6_summary.get('unresolved_blocker_count')}"
        )
    if wp8_summary.get("unresolved_action_count", 0):
        manifest_reasons.append(
            f"wp8_unresolved_action_count:{wp8_summary.get('unresolved_action_count')}"
        )
    if formal_manifest_exists:
        manifest_reasons.append("formal_release_manifest_unexpectedly_exists")
    gates.append(_make_gate(
        gate_id="formal_release_manifest",
        title="正式Release Manifest创建许可",
        status="blocked",
        passed=False,
        blocking_reasons=manifest_reasons,
        evidence_refs=(WP6_ACCEPTANCE, WP7_ACCEPTANCE, WP8_ACTION_PLAN, WP7_CANDIDATE),
        release_blocking=True,
        required_authorization=["formal_release_manifest_authorization_after_gate_closure"],
        details={
            "creation_allowed": manifest_creation_allowed,
            "formal_release_manifest_created": formal_manifest_exists,
            "manifest_path": "data/release_manifest.json",
        },
    ))

    gate_by_id = {gate["gate_id"]: gate for gate in gates}
    release_gates = [gate_by_id[gate_id] for gate_id in REQUIRED_GATE_IDS]
    unresolved_gates = [gate for gate in release_gates if not gate["passed"]]
    gate_status_counts: dict[str, int] = {}
    for gate in release_gates:
        gate_status_counts[gate["status"]] = (
            gate_status_counts.get(gate["status"], 0) + 1
        )

    live_verified = gate_by_id["live_service_acceptance"]["passed"] is True
    deployment_verified = gate_by_id["isolated_deployment_rehearsal"]["passed"] is True
    rollback_verified = gate_by_id["real_rollback_verification"]["passed"] is True
    release_ready = all(gate["passed"] for gate in release_gates)

    authorization_requirements = [
        {
            "authorization_id": "AUTH-PHASE5-LIVE",
            "scope": "对当前已运行服务执行只读live验收；如服务未运行或需要重启，则另行申请启停授权",
            "required_for": ["live_service_acceptance"],
            "recorded": False,
            "executed_scope": (
                "read_only_service_presence_probe_only"
                if live_presence_probe_executed
                else "not_executed"
            ),
            "operations_not_executed": [
                "API健康与只读业务接口探测",
                "Worker队列与执行状态核验",
                "7个MCP Server初始化、工具清单和最小只读调用",
                "Workbench浏览器/接口链路核验",
            ],
            "preconditions": [
                "当前服务与端口快照",
                "操作前后不修改业务数据",
                "保留请求、响应、Trace和脱敏证据",
            ],
        },
        {
            "authorization_id": "AUTH-PHASE5-ISOLATED-DEPLOY",
            "scope": "在独立路径、端口和数据目录进行隔离部署与环境重审",
            "required_for": ["isolated_deployment_rehearsal"],
            "recorded": False,
            "operations_not_executed": [
                "隔离环境启动",
                "依赖可用性与运行环境复算",
                "部署冒烟与服务回退前检查",
            ],
            "preconditions": [
                "与生产路径、端口和数据完全隔离",
                "不覆盖既有虚拟环境和模型资产",
                "如需安装或下载依赖，另行列明后单独申请",
            ],
        },
        {
            "authorization_id": "AUTH-PHASE5-ROLLBACK",
            "scope": "使用真实上一稳定版本与当前候选在隔离环境执行部署和真实回滚",
            "required_for": ["real_rollback_verification"],
            "recorded": False,
            "operations_not_executed": [
                "真实制品回滚",
                "恢复后服务冒烟",
                "回滚前后资产与数据指纹核验",
            ],
            "preconditions": [
                "正式且有效的发布清单",
                "真实上一稳定版本制品",
                "隔离环境与完整恢复失败预案",
            ],
        },
        {
            "authorization_id": "AUTH-PHASE5-MANIFEST",
            "scope": "仅在G7、G9与全部强制发布门禁关闭后创建正式Release Manifest",
            "required_for": ["formal_release_manifest"],
            "recorded": False,
            "operations_not_executed": ["创建正式Release Manifest"],
            "preconditions": [
                "G7与G9通过",
                "18项阻断全部关闭或具备正式例外批准",
                "真实回滚与live验收通过",
            ],
        },
    ]

    external_dependencies = [
        {
            "dependency_id": "G7-INDEPENDENT-SCIENTIFIC-VALIDATION",
            "status": "open",
            "reason": "独立参考数据、人类Gold与科学验证批准未完成",
            "evidence_refs": [WP9_G7_ACCEPTANCE, WP9_G7_RECOMMENDATION],
        },
        {
            "dependency_id": "G9-CANDIDATE-AND-HUMAN-APPROVAL",
            "status": "open",
            "reason": "候选训练、独立评测、许可审查与人工G9批准未完成",
            "evidence_refs": [WP10_G9_ACCEPTANCE],
        },
        {
            "dependency_id": "DATA-LICENSE-AND-SERVICE-EXPOSURE",
            "status": "open",
            "reason": "外部数据研究/生产/再分发/对外暴露权限及正式service_exposure_approval未关闭",
            "evidence_refs": [WP6_DATA_ACCEPTANCE, WP6_PERMISSION_MATRIX],
        },
        {
            "dependency_id": "PREVIOUS-STABLE-RELEASE",
            "status": "open",
            "reason": "真实上一稳定版本制品不存在，真实回滚前置条件不满足",
            "evidence_refs": [WP4_ROLLBACK_PREFLIGHT, WP7_CANDIDATE],
        },
        {
            "dependency_id": "PRODUCTION-RELEASE-APPROVAL",
            "status": "open",
            "reason": "未获得G10/G11或正式生产Release批准",
            "evidence_refs": [WP6_ACCEPTANCE, WP7_ACCEPTANCE, WP8_ACTION_PLAN],
        },
    ]

    summary = {
        "source_ref_count": len(fingerprints),
        "source_load_error_count": len(load_errors),
        "gate_count": len(release_gates),
        "gate_status_counts": gate_status_counts,
        "passed_offline_gate_count": sum(
            1 for gate in release_gates if gate["passed"] is True
        ),
        "unresolved_gate_count": len(unresolved_gates),
        "wp6_blocker_count": wp6_summary.get("blocker_count"),
        "wp6_unresolved_blocker_count": wp6_summary.get(
            "unresolved_blocker_count"
        ),
        "wp6_formal_release_blocking_count": wp6_summary.get(
            "formal_release_blocking_count_current"
        ),
        "wp6_core_agent_blocking_count": wp6_summary.get(
            "core_agent_blocking_count_current"
        ),
        "mandatory_gate_count": wp6_summary.get("mandatory_gate_count"),
        "mandatory_gate_unresolved_count": wp6_summary.get(
            "mandatory_gate_unresolved_count"
        ),
        "wp8_unresolved_action_count": wp8_summary.get(
            "unresolved_action_count"
        ),
        "profile_count": len(_sequence(wp6_profiles.get("profiles"))),
        "profile_admitted_count": _mapping(wp6_profiles.get("summary")).get(
            "admitted_count"
        ),
        "profile_blocked_count": _mapping(wp6_profiles.get("summary")).get(
            "blocked_count"
        ),
        "profile_excluded_count": _mapping(wp6_profiles.get("summary")).get(
            "excluded_count"
        ),
        "model_family_count": phase4_summary.get("family_count"),
        "model_production_approved_family_count": production_family_count,
        "mcp_server_count": mcp_server_count,
        "mcp_tool_count": mcp_tool_count,
        "compose_service_count": len(compose_services),
        "live_presence_probe_executed": live_presence_probe_executed,
        "running_service_detected": running_service_detected,
        "live_network_requests_executed": live_network_requests_executed,
        "live_verified": live_verified,
        "isolated_deployment_verified": deployment_verified,
        "real_rollback_verified": rollback_verified,
        "formal_release_manifest_created": formal_manifest_exists,
        "formal_release_manifest_creation_allowed": manifest_creation_allowed,
        "release_ready": release_ready,
    }

    decision = {
        "phase5_preflight_complete": not load_errors and bool(release_gates),
        "phase5_full_complete": False,
        "live_presence_probe_executed": live_presence_probe_executed,
        "running_service_detected": running_service_detected,
        "live_network_requests_executed": live_network_requests_executed,
        "live_verified": live_verified,
        "isolated_deployment_verified": deployment_verified,
        "rollback_verified": rollback_verified,
        "release_manifest_creation_allowed": manifest_creation_allowed,
        "release_manifest_created": formal_manifest_exists,
        "release_ready": release_ready,
        "production_promotion_allowed": False,
        "wp11_allowed": False,
        "roadmap_complete": False,
        "next_step_authorized": False,
        "next_recommended_action": (
            "No running Mat-AI service was detected during the read-only "
            "presence probe. Separately authorize local-stack startup or an "
            "isolated deployment before live acceptance; do not create a "
            "release manifest or change production state."
            if live_presence_probe_executed and not running_service_detected
            else "Hold and request explicit authorization for the next "
            "live, deployment or rollback action without changing production state"
        ),
    }

    service_inventory = {
        "mcp_registry_contract_verified": registry_contract_ok,
        "mcp_servers": mcp_inventory,
        "compose_services": compose_services,
        "workbench_contract_verified": workbench_contract_ok,
        "workbench_routes": workbench_routes_present,
        "live_presence_probe_status": live_probe.get("status"),
        "presence_probe_executed": live_presence_probe_executed,
        "running_service_detected": running_service_detected,
        "network_requests_executed": live_network_requests_executed,
        "protocol_level_live_acceptance_executed": live_network_requests_executed,
        "live_verified": live_probe_reported_verified,
    }

    return {
        "schema_version": PHASE5_VIEW_SCHEMA,
        "generated_at": timestamp,
        "scope": "read_only_offline_phase5_release_preflight",
        "policy": {
            "second_release_gate_system_created": False,
            "offline_contract_is_not_live_verification": True,
            "presence_probe_is_not_protocol_live_acceptance": True,
            "historical_rebuild_is_not_current_deployment": True,
            "historical_gpu_probe_is_not_phase5_live_verification": True,
            "rollback_plan_is_not_real_rollback": True,
            "release_manifest_requires_closed_gates": True,
            "live_service_start_stop_or_restart_authorized": False,
            "production_state_change_authorized": False,
        },
        "input_fingerprints": fingerprints,
        "input_load_errors": load_errors,
        "summary": summary,
        "decision": decision,
        "gates": release_gates,
        "gate_by_id": gate_by_id,
        "service_inventory": service_inventory,
        "authorization_requirements": authorization_requirements,
        "external_dependencies": external_dependencies,
        "wp6_summary": wp6_summary,
        "mandatory_gates": _compact_mandatory_gates(wp6_matrix),
        "profile_admission": _compact_profile_admission(wp6_profiles),
        "open_blocker_actions": _compact_open_actions(wp8_actions),
        "stage8_gate_summary": stage8_summary,
        "rollback": {
            "status": rollback_payload.get("status"),
            "executed": rollback_payload.get("executed") is True,
            "actual_rollback_verified": rollback_payload.get(
                "actual_rollback_verified"
            )
            is True,
            "production_state_modified": rollback_payload.get(
                "production_state_modified"
            )
            is True,
            "preflight_blockers": rollback_preflight_blockers,
            "prerequisites_met": rollback_preflight.get(
                "rollback_prerequisites_met"
            )
            is True,
            "readiness_status": rollback_readiness_status,
        },
        "epistemic_boundaries": [
            "Phase 5离线预检不等于实时服务验收。",
            (
                f"Phase 5只读存在性探针已执行："
                f"presence_probe_executed={str(live_presence_probe_executed).lower()}，"
                f"running_service_detected={str(running_service_detected).lower()}，"
                f"live_verified={str(live_probe_reported_verified).lower()}；"
                "无运行服务时不对API、Worker、MCP或Workbench协议作通过结论。"
            ),
            "WP6.6.2历史干净重建不等于当前隔离部署通过。",
            "WP6.6.3历史GPU探针不等于Phase 5实时GPU或科学正确性复验。",
            "MCP注册表7/44和Workbench路由契约通过不等于服务已运行或调用成功。",
            "回滚方案、预检和就绪审计不等于真实回滚执行。",
            "G7/G9、数据授权和强制发布门禁未关闭时不得创建Release Manifest。",
        ],
    }


def view_signature(view: Mapping[str, Any]) -> dict[str, Any]:
    """Return the current-input-independent semantic signature for verification."""
    return {
        "summary": _mapping(view.get("summary")),
        "decision": _mapping(view.get("decision")),
        "gates": [
            {
                "gate_id": _mapping(gate).get("gate_id"),
                "status": _mapping(gate).get("status"),
                "passed": _mapping(gate).get("passed"),
                "blocking_reasons": _string_list(_mapping(gate).get("blocking_reasons")),
            }
            for gate in _sequence(view.get("gates"))
        ],
    }


def sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))
