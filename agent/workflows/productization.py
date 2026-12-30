"""Productization envelope for research workflows.

The envelope joins existing workflow execution with the Phase 1 registry,
quality contract, trace bundle, artifact references and a review handoff.  It
is deliberately stateless: authoritative Job, Trace, Artifact and Review stores
remain owned by their existing modules.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from agent.quality_contract import quality_from_verification
from agent.secret_safety import sanitize_value
from agent.trace_store import ToolTraceStore
from agent.workflows.catalog import WORKFLOW_CATALOG
from agent.workflows.contracts import WORKFLOW_IDS, WORKFLOW_SCHEMA, TaskRoute
from agent.workflows.executor import WorkflowExecutor
from agent.workflows.trace_bundle import TraceBundleBuilder, collect_artifacts
from matcurvs_patch.data_governance.unified_registry import (
    ACCESS_LEVELS,
    ENTITY_KINDS,
    contract as registry_contract,
    validate_logical_graph,
)


PRODUCT_SCHEMA = "mat-ai/research-workflow-product/v1"
PRODUCT_CONTRACT_SCHEMA = "mat-ai/research-workflow-product-contract/v1"
REGISTRY_BINDING_SCHEMA = "mat-ai/workflow-registry-binding/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/workflow-artifact-manifest/v1"
REVIEW_HANDOFF_SCHEMA = "mat-ai/workflow-review-handoff/v1"
RESEARCH_TASK_RESULT_SCHEMA = "mat-ai/research-task-execution/v1"

WORKFLOW_INPUT_CONTRACTS: dict[str, dict[str, Any]] = {
    "paper_to_knowledge": {
        "required_any": (("pdf_path",),),
        "optional": (
            "output_dir",
            "query",
            "goal",
            "render_dpi",
            "project_id",
            "sample_id",
            "max_pages",
            "max_images",
            "min_image_height",
            "min_image_width",
            "document_json",
            "top_k",
        ),
        "input_boundary": "只处理已获授权使用的本地 PDF；不自动写入 ELN。",
    },
    "paper_figures_to_curves": {
        "required_any": (("pdf_path",), ("image_path",)),
        "optional": (
            "query",
            "page",
            "figure_label",
            "panel_id",
            "output_dir",
            "curve_count",
            "render_dpi",
            "marker_hints",
            "output_id",
            "progress_file",
            "pixel_only",
            "goal",
        ),
        "input_boundary": "只接受本地授权论文或图像；像素坐标不得伪装为校准后物理量。",
    },
    "material_structure_xrd": {
        "required_any": (("formula", "observed_peaks"),),
        "optional": (
            "phase",
            "a",
            "max_two_theta",
            "source",
            "material_id",
            "candidate_formula",
            "peak_tolerance_deg",
            "min_relative_intensity",
            "top_k",
            "goal",
        ),
        "input_boundary": "理想 XRD 计算只使用本地 CIF 或显式材料源，不把接口模板当作计算结果。",
    },
    "multi_source_evidence_qa": {
        "required_any": (
            ("query",),
            ("question",),
            ("formula",),
            ("identifiers",),
        ),
        "optional": (
            "include_composition",
            "include_property",
            "properties",
            "top_k",
            "goal",
        ),
        "input_boundary": "外部数据继续受访问策略约束；缺少许可证据时 fail-closed。",
    },
}

DEMO_ROUTE_CONTRACTS: dict[str, dict[str, Any]] = {
    "D01": {
        "display_name": "论文研究与知识提取",
        "adapter": "WorkflowProductizer.execute",
        "workflow_id": "paper_to_knowledge",
        "allowed_result_schemas": (WORKFLOW_SCHEMA,),
        "related_workflow_ids": (),
        "boundary": "配方草稿、元数据和抽取结果均需复核，不代表科学结论正确。",
    },
    "D02": {
        "display_name": "图谱与曲线数字化",
        "adapter": "WorkflowProductizer.execute",
        "workflow_id": "paper_figures_to_curves",
        "allowed_result_schemas": (WORKFLOW_SCHEMA,),
        "related_workflow_ids": (),
        "boundary": "MatCurvs 保持 Partial；没有独立图像级真值时不得宣称科学准确性。",
    },
    "D03": {
        "display_name": "多源材料性质与结构研究",
        "adapter": "WorkflowProductizer.execute",
        "workflow_id": "multi_source_evidence_qa",
        "allowed_result_schemas": (WORKFLOW_SCHEMA,),
        "related_workflow_ids": ("material_structure_xrd",),
        "boundary": "MP/JARVIS/Starrydata2 仍以 local_audit 为限，生产与对外暴露未批准。",
    },
    "D04": {
        "display_name": "实验辅助、电化学分析与 ELN",
        "adapter": "WorkflowProductizer.adopt_research_task_result",
        "workflow_id": None,
        "allowed_result_schemas": (RESEARCH_TASK_RESULT_SCHEMA,),
        "allowed_task_types": ("spectrum_analysis", "eln"),
        "related_workflow_ids": (),
        "boundary": "仅采用现有 ResearchTaskRunner 结果；写操作仍需人工确认，默认不触碰生产 ELN。",
    },
}

OUTPUT_FIELDS: tuple[str, ...] = (
    "schema_version",
    "generated_at",
    "workflow_id",
    "demo_route",
    "task_id",
    "trace_id",
    "input_fingerprint",
    "status",
    "execution_state",
    "epistemic_state",
    "registry_binding",
    "stage_results",
    "verification",
    "quality",
    "artifact_manifest",
    "trace",
    "review_handoff",
    "boundaries",
)


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return dumped if isinstance(dumped, dict) else {}
    return {}


def _input_fingerprint(inputs: Mapping[str, Any]) -> str:
    safe = sanitize_value(dict(inputs))
    encoded = json.dumps(
        safe,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalized_status(value: Any) -> str:
    text = str(value or "needs_review").strip().lower()
    aliases = {
        "ok": "verified",
        "success": "verified",
        "partial": "degraded",
        "blocked": "needs_review",
    }
    return aliases.get(text, text or "needs_review")


def _artifact_basename(reference: str) -> str:
    posix_name = PurePosixPath(reference.replace("\\", "/")).name
    return PureWindowsPath(reference).name if "\\" in reference else posix_name


def _workflow_contract(workflow_id: str) -> dict[str, Any]:
    spec = WORKFLOW_CATALOG[workflow_id]
    inputs = WORKFLOW_INPUT_CONTRACTS[workflow_id]
    demo_routes = [
        route_id
        for route_id, route in DEMO_ROUTE_CONTRACTS.items()
        if route.get("workflow_id") == workflow_id
    ]
    return {
        "schema_version": PRODUCT_CONTRACT_SCHEMA,
        "workflow_id": workflow_id,
        "demo_routes": demo_routes,
        "input_schema": {
            "required_any_groups": [list(group) for group in inputs["required_any"]],
            "optional": list(inputs["optional"]),
            "registry_refs": {
                "optional": True,
                "entity_kinds": list(ENTITY_KINDS),
                "access_levels": list(ACCESS_LEVELS),
                "validation": "unified_registry.validate_logical_graph",
            },
            "boundary": inputs["input_boundary"],
        },
        "output_schema": {
            "schema_version": PRODUCT_SCHEMA,
            "required_fields": list(OUTPUT_FIELDS),
        },
        "task_types": list(spec.task_types),
        "input_modalities": list(spec.input_modalities),
        "tool_sequence": list(spec.tool_sequence),
        "verification_requirements": list(spec.verification_requirements),
        "expected_artifacts": list(spec.expected_artifacts),
        "live_requirements": list(spec.live_requirements),
        "degradation_policy": spec.degradation_policy,
        "integration_owners": {
            "registry": "matcurvs_patch.data_governance.unified_registry",
            "verifier": "agent.workflows.verifier.AgentTaskVerifier",
            "trace": "agent.workflows.trace_bundle.TraceBundleBuilder",
            "quality": "agent.quality_contract.quality_from_verification",
            "artifact_store": "agent.artifacts.LocalArtifactStore",
            "review_store": "agent.review_store.register_review",
        },
        "epistemic_boundaries": {
            "scientific_verified": False,
            "production_approved": False,
            "live_service_verified": False,
            "note": "产品化契约通过不等于科学有效性、实时服务或生产批准。",
        },
    }


def _demo_route_for_workflow(workflow_id: str | None) -> str | None:
    if not workflow_id:
        return None
    for route_id, route in DEMO_ROUTE_CONTRACTS.items():
        if route.get("workflow_id") == workflow_id:
            return route_id
    for route_id, route in DEMO_ROUTE_CONTRACTS.items():
        if workflow_id in tuple(route.get("related_workflow_ids") or ()):
            return route_id
    return None


def workflow_product_contracts() -> dict[str, Any]:
    """Return the read-only Phase 2 workflow product contract catalog."""
    return {
        "schema_version": "mat-ai/workflow-product-contract-catalog/v1",
        "workflow_contracts": [
            _workflow_contract(workflow_id) for workflow_id in WORKFLOW_IDS
        ],
        "demo_routes": deepcopy(DEMO_ROUTE_CONTRACTS),
        "registry_contract": registry_contract(),
        "product_envelope": {
            "schema_version": PRODUCT_SCHEMA,
            "required_fields": list(OUTPUT_FIELDS),
            "storage_policy": {
                "stateless_projection": True,
                "creates_job_state": False,
                "creates_trace_database": False,
                "creates_review_database": False,
                "copies_artifacts": False,
            },
        },
    }


def validate_workflow_contract_catalog() -> list[str]:
    """Check that the product catalog covers all supported workflows."""
    catalog = workflow_product_contracts()
    errors: list[str] = []
    seen: set[str] = set()
    for item in catalog["workflow_contracts"]:
        workflow_id = str(item.get("workflow_id") or "")
        if workflow_id in seen:
            errors.append(f"duplicate_workflow_contract:{workflow_id}")
        seen.add(workflow_id)
        if workflow_id not in WORKFLOW_CATALOG:
            errors.append(f"unknown_workflow:{workflow_id}")
        required_groups = item.get("input_schema", {}).get("required_any_groups") or []
        if not required_groups:
            errors.append(f"missing_input_contract:{workflow_id}")
    if seen != set(WORKFLOW_IDS):
        errors.append("workflow_contract_set_mismatch")
    mapped_routes = {
        route_id
        for route_id, route in catalog["demo_routes"].items()
        if route.get("adapter")
    }
    if mapped_routes != set(DEMO_ROUTE_CONTRACTS):
        errors.append("demo_route_mapping_incomplete")
    return errors


def _registry_binding(entity_refs: Sequence[Mapping[str, Any]] | None) -> dict[str, Any]:
    if entity_refs is None:
        return {
            "schema_version": REGISTRY_BINDING_SCHEMA,
            "status": "not_supplied",
            "accepted": True,
            "entity_count": 0,
            "entity_kinds": [],
            "validation": {
                "ok": True,
                "entity_count": 0,
                "errors": [],
            },
            "permission_state": "not_evaluated",
            "authorization_boundary": (
                "Registry preflight validates logical identity only; "
                "source_permission_ref must still be resolved by the authoritative policy."
            ),
            "storage_policy": "read_only_logical_refs_not_persisted",
        }
    refs = [deepcopy(dict(item)) if isinstance(item, Mapping) else item for item in entity_refs]
    validation = validate_logical_graph(refs)
    kinds = sorted({
        str(item.get("kind") or "")
        for item in refs
        if isinstance(item, Mapping) and item.get("kind")
    })
    return sanitize_value({
        "schema_version": REGISTRY_BINDING_SCHEMA,
        "status": "validated" if validation["ok"] else "rejected",
        "accepted": validation["ok"],
        "entity_count": validation["entity_count"],
        "entity_kinds": kinds,
        "validation": validation,
        "entity_refs": refs,
        "permission_state": "not_evaluated",
        "authorization_boundary": (
            "Logical graph validation is not an access or production authorization decision."
        ),
        "storage_policy": "read_only_logical_refs_not_persisted",
    })


def _artifact_manifest(
    raw_result: Mapping[str, Any],
    *,
    workflow_id: str | None,
) -> dict[str, Any]:
    entries: dict[str, dict[str, Any]] = {}

    def add(reference: Any, *, producer: str | None = None, origin: str) -> None:
        if isinstance(reference, Mapping):
            for nested in collect_artifacts([reference]):
                add(nested, producer=producer, origin=origin)
            return
        if isinstance(reference, (list, tuple)):
            for nested in reference:
                add(nested, producer=producer, origin=origin)
            return
        text = str(reference or "").strip()
        if not text:
            return
        entry = entries.setdefault(text, {
            "artifact_ref": text,
            "producer_tools": [],
            "origins": [],
            "integrity": {
                "state": "declared_reference_only",
                "sha256_reverified": False,
                "stored_by_productizer": False,
            },
        })
        if producer and producer not in entry["producer_tools"]:
            entry["producer_tools"].append(producer)
        if origin not in entry["origins"]:
            entry["origins"].append(origin)

    trace_bundle = _mapping(raw_result.get("trace_bundle"))
    calls = raw_result.get("tool_calls")
    if not isinstance(calls, list):
        calls = trace_bundle.get("tool_calls") if isinstance(trace_bundle, Mapping) else []
    for call in calls or []:
        if not isinstance(call, Mapping):
            continue
        tool = str(call.get("tool") or _mapping(call.get("envelope")).get("tool") or "")
        for reference in collect_artifacts(call):
            add(reference, producer=tool or None, origin="tool_call")
    for reference in raw_result.get("artifacts") or []:
        add(reference, origin="execution_result")
    for reference in trace_bundle.get("output_artifacts") or []:
        add(reference, origin="trace_bundle")

    expected = (
        list(WORKFLOW_CATALOG[workflow_id].expected_artifacts)
        if workflow_id in WORKFLOW_CATALOG
        else []
    )
    present_names = {
        _artifact_basename(item["artifact_ref"])
        for item in entries.values()
    }
    missing_expected = [name for name in expected if name not in present_names]
    for item in entries.values():
        name = _artifact_basename(item["artifact_ref"])
        item["expected_artifact_name"] = name if name in expected else None
    if not expected:
        completeness = "not_applicable"
    elif not missing_expected:
        completeness = "complete"
    elif len(missing_expected) == len(expected):
        completeness = "missing"
    else:
        completeness = "partial"
    return sanitize_value({
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "owner": "agent.artifacts.LocalArtifactStore",
        "reference_only": True,
        "items": list(entries.values()),
        "item_count": len(entries),
        "expected_artifacts": expected,
        "missing_expected_artifacts": missing_expected,
        "completeness": completeness,
        "integrity_policy": "Productizer 只建立引用清单，不复制文件、不把路径存在当作哈希验证。",
    })


def _review_reasons(
    *,
    status: str,
    quality: Mapping[str, Any],
    verification: Mapping[str, Any],
    artifact_manifest: Mapping[str, Any],
    trace_bundle: Mapping[str, Any],
    registry_binding: Mapping[str, Any],
) -> list[str]:
    reasons: list[str] = []

    def add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text not in reasons:
            reasons.append(text)

    for warning in quality.get("warnings") or []:
        add(warning)
    for issue in verification.get("issues") or []:
        if isinstance(issue, Mapping):
            add(issue.get("code") or issue.get("message"))
        else:
            add(issue)
    for attempt in verification.get("fallback_attempts") or []:
        if not isinstance(attempt, Mapping):
            continue
        fallback = attempt.get("fallback")
        if isinstance(fallback, Mapping):
            add(fallback.get("reason"))
    if status not in {"verified", "contract_verified"}:
        add(f"workflow_status:{status}")
    if artifact_manifest.get("missing_expected_artifacts"):
        add("expected_artifact_missing")
    if trace_bundle.get("review_required"):
        for error in trace_bundle.get("errors") or []:
            if isinstance(error, Mapping):
                add(error.get("code"))
    if not registry_binding.get("accepted", True):
        add("registry_refs_invalid")
    return reasons


def _stage_results(
    plan: Mapping[str, Any],
    tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    steps = plan.get("steps") if isinstance(plan.get("steps"), list) else []
    output: list[dict[str, Any]] = []
    for index, step in enumerate(steps, 1):
        if not isinstance(step, Mapping):
            continue
        step_id = str(step.get("step_id") or f"step_{index}")
        tool = str(step.get("tool") or "")
        matches = [
            call for call in tools
            if str(call.get("step_id") or "") == step_id
            or (not call.get("step_id") and str(call.get("tool") or "") == tool)
        ]
        call = matches[-1] if matches else {}
        envelope = _mapping(call.get("envelope"))
        output.append({
            "step_id": step_id,
            "tool": tool,
            "depends_on": list(step.get("depends_on") or []),
            "executed": bool(call),
            "status": str(
                call.get("status")
                or envelope.get("status")
                or "not_executed"
            ),
            "trace_id": call.get("trace_id"),
        })
    return output


class WorkflowProductizer:
    """Wrap existing workflow results without creating new persistent state."""

    def __init__(
        self,
        workflow_executor: WorkflowExecutor,
        *,
        trace_bundle_builder: TraceBundleBuilder | None = None,
    ) -> None:
        self.workflow_executor = workflow_executor
        self.trace_bundles = trace_bundle_builder or TraceBundleBuilder()

    @staticmethod
    def contracts() -> dict[str, Any]:
        return workflow_product_contracts()

    def execute(
        self,
        workflow_id: str,
        inputs: Mapping[str, Any],
        *,
        entity_refs: Sequence[Mapping[str, Any]] | None = None,
        route: TaskRoute | None = None,
        execution_mode: str = "contract",
        answer: str = "",
        citations: list[dict[str, Any]] | None = None,
        confirmed_steps: set[str] | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        effective_trace_id = trace_id or ToolTraceStore.new_trace_id()
        registry_binding = _registry_binding(entity_refs)
        if not registry_binding["accepted"]:
            return self._preflight_rejected(
                workflow_id=workflow_id,
                inputs=inputs,
                trace_id=effective_trace_id,
                registry_binding=registry_binding,
            )
        raw = self.workflow_executor.execute(
            workflow_id,
            inputs,
            route=route,
            execution_mode=execution_mode,
            answer=answer,
            citations=citations,
            confirmed_steps=confirmed_steps,
            trace_id=effective_trace_id,
        )
        demo_route = _demo_route_for_workflow(workflow_id)
        return self._package(
            raw,
            workflow_id=workflow_id,
            demo_route=demo_route,
            inputs=inputs,
            registry_binding=registry_binding,
            execution_origin="workflow_executor",
        )

    def adopt_workflow_result(
        self,
        result: Mapping[str, Any],
        *,
        entity_refs: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Adopt an already executed WorkflowExecutor result without rerunning."""
        raw = deepcopy(dict(result))
        if raw.get("schema_version") != WORKFLOW_SCHEMA:
            raise ValueError("result is not a mat-ai/workflow-result/v1 payload")
        workflow_id = str(raw.get("workflow_id") or "")
        if workflow_id not in WORKFLOW_IDS:
            raise ValueError(f"unsupported workflow_id: {workflow_id}")
        registry_binding = _registry_binding(entity_refs)
        if not registry_binding["accepted"]:
            return self._rejected_adopted_result(
                raw,
                workflow_id=workflow_id,
                registry_binding=registry_binding,
            )
        demo_route = _demo_route_for_workflow(workflow_id)
        return self._package(
            raw,
            workflow_id=workflow_id,
            demo_route=demo_route,
            inputs={},
            registry_binding=registry_binding,
            execution_origin="adopted_workflow_result",
        )

    def adopt_research_task_result(
        self,
        result: Mapping[str, Any],
        *,
        entity_refs: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Adopt the existing D04 ResearchTaskRunner envelope into the same schema."""
        raw = deepcopy(dict(result))
        if raw.get("schema_version") != RESEARCH_TASK_RESULT_SCHEMA:
            raise ValueError(
                "result is not a mat-ai/research-task-execution/v1 payload"
            )
        task_type = str(raw.get("task_type") or "")
        allowed = tuple(DEMO_ROUTE_CONTRACTS["D04"].get("allowed_task_types") or ())
        if task_type not in allowed:
            raise ValueError(f"task_type is outside D04 productization scope: {task_type}")
        registry_binding = _registry_binding(entity_refs)
        if not registry_binding["accepted"]:
            return self._rejected_adopted_result(
                raw,
                workflow_id=None,
                demo_route="D04",
                registry_binding=registry_binding,
            )
        return self._package(
            raw,
            workflow_id=None,
            demo_route="D04",
            inputs={},
            registry_binding=registry_binding,
            execution_origin="adopted_research_task_result",
        )

    def _preflight_rejected(
        self,
        *,
        workflow_id: str,
        inputs: Mapping[str, Any],
        trace_id: str,
        registry_binding: Mapping[str, Any],
    ) -> dict[str, Any]:
        verification = {
            "schema_version": "mat-ai/agent-verification/v1",
            "status": "needs_review",
            "passed": False,
            "execution_mode": "preflight",
            "required_tools": [],
            "executed_tools": [],
            "missing_tools": [],
            "issues": [
                {
                    "code": "registry_refs_invalid",
                    "errors": list(registry_binding.get("validation", {}).get("errors") or []),
                }
            ],
            "error_count": 0,
            "degraded_count": 0,
            "no_match_count": 0,
            "review_required": True,
            "review_items": [],
            "degraded_items": [],
            "no_match_items": [],
            "conflicts": [],
            "unit_issues": [],
            "provenance_issues": [],
            "unsupported_numbers": [],
            "citation_issues": [],
            "evidence_category_counts": {},
            "fallback_attempts": [],
            "artifact_count": 0,
            "boundary": "Registry 逻辑引用预检失败，未执行任何工具。",
        }
        bundle = self.trace_bundles.build(
            task_id=f"preflight_{workflow_id}",
            trace_id=trace_id,
            user_intent=f"{workflow_id} workflow preflight",
            tool_calls=[],
            verification=verification,
            errors=[{
                "code": "registry_refs_invalid",
                "errors": list(registry_binding.get("validation", {}).get("errors") or []),
            }],
            final_status="needs_review",
        )
        raw = {
            "schema_version": WORKFLOW_SCHEMA,
            "workflow_id": workflow_id,
            "task_id": f"preflight_{workflow_id}",
            "trace_id": trace_id,
            "status": "needs_review",
            "plan": {},
            "plan_validation": {"valid": False, "executable": False},
            "tool_calls": [],
            "evidence": [],
            "artifacts": [],
            "verification": verification,
            "trace_bundle": bundle,
        }
        return self._package(
            raw,
            workflow_id=workflow_id,
            demo_route=_demo_route_for_workflow(workflow_id),
            inputs=inputs,
            registry_binding=registry_binding,
            execution_origin="preflight_rejected",
        )

    def _rejected_adopted_result(
        self,
        raw: Mapping[str, Any],
        *,
        workflow_id: str | None,
        registry_binding: Mapping[str, Any],
        demo_route: str | None = None,
    ) -> dict[str, Any]:
        trace_id = str(
            raw.get("trace_id")
            or _mapping(raw.get("trace_bundle")).get("trace_id")
            or ToolTraceStore.new_trace_id()
        )
        verification = dict(_mapping(raw.get("verification")))
        verification["status"] = "needs_review"
        verification["passed"] = False
        verification["review_required"] = True
        issues = list(verification.get("issues") or [])
        issues.append({
            "code": "registry_refs_invalid",
            "errors": list(registry_binding.get("validation", {}).get("errors") or []),
        })
        verification["issues"] = issues
        adjusted = dict(raw)
        adjusted["verification"] = verification
        adjusted["status"] = "needs_review"
        return self._package(
            adjusted,
            workflow_id=workflow_id,
            demo_route=demo_route,
            inputs={},
            registry_binding=registry_binding,
            execution_origin="adopted_result_rejected",
        )

    def _package(
        self,
        raw: Mapping[str, Any],
        *,
        workflow_id: str | None,
        demo_route: str | None,
        inputs: Mapping[str, Any],
        registry_binding: Mapping[str, Any],
        execution_origin: str,
    ) -> dict[str, Any]:
        trace_bundle = _mapping(raw.get("trace_bundle"))
        trace_id = str(
            raw.get("trace_id")
            or trace_bundle.get("trace_id")
            or ToolTraceStore.new_trace_id()
        )
        verification = dict(_mapping(raw.get("verification")))
        status = _normalized_status(
            raw.get("status")
            or verification.get("status")
            or raw.get("execution_status")
        )
        quality = dict(_mapping(verification.get("quality_contract")))
        if not quality:
            quality = quality_from_verification(verification).as_dict()
        elif not quality.get("schema_version"):
            quality = quality_from_verification(verification).as_dict()
        quality["trace_id"] = trace_id

        plan = _mapping(raw.get("plan")) or _mapping(trace_bundle.get("task_plan"))
        calls = raw.get("tool_calls")
        if not isinstance(calls, list):
            calls = trace_bundle.get("tool_calls") if isinstance(trace_bundle, Mapping) else []
        calls = [dict(item) for item in calls or [] if isinstance(item, Mapping)]
        artifact_manifest = _artifact_manifest(raw, workflow_id=workflow_id)
        reasons = _review_reasons(
            status=status,
            quality=quality,
            verification=verification,
            artifact_manifest=artifact_manifest,
            trace_bundle=trace_bundle,
            registry_binding=registry_binding,
        )
        review_required = bool(reasons or quality.get("review_required"))
        plan_validation = _mapping(raw.get("plan_validation"))
        contract_verified = (
            bool(plan_validation.get("valid"))
            and bool(plan_validation.get("executable"))
            and registry_binding.get("accepted") is True
            and verification.get("passed") is True
        )
        if execution_origin in {
            "adopted_workflow_result",
            "adopted_research_task_result",
        }:
            contract_verified = (
                registry_binding.get("accepted") is True
                and verification.get("passed") is True
            )

        task_id = str(
            raw.get("task_id")
            or raw.get("case_id")
            or trace_bundle.get("task_id")
            or trace_id
        )
        result_workflow_id = workflow_id or raw.get("workflow_id")
        if not result_workflow_id and raw.get("task_type"):
            result_workflow_id = f"research_task:{raw.get('task_type')}"

        payload = {
            "schema_version": PRODUCT_SCHEMA,
            "generated_at": _now(),
            "workflow_id": result_workflow_id,
            "demo_route": demo_route,
            "task_id": task_id,
            "trace_id": trace_id,
            "execution_origin": execution_origin,
            "input_fingerprint": _input_fingerprint(inputs) if inputs else None,
            "input_keys": sorted(str(key) for key in inputs),
            "status": status,
            "execution_state": {
                "tool_call_count": len(calls),
                "any_tool_executed": bool(calls),
                "raw_schema_version": raw.get("schema_version"),
                "plan_validation": plan_validation or None,
                "verification_status": verification.get("status"),
            },
            "epistemic_state": {
                "implemented": True,
                "contract_verified": contract_verified,
                "live_service_verified": False,
                "scientifically_verified": False,
                "candidate_accepted": False,
                "production_approved": False,
                "evidence_scope": (
                    "isolated_or_contract_execution"
                    if execution_origin == "workflow_executor"
                    else "existing_result_adopted_read_only"
                ),
                "boundary": (
                    "产品化信封只证明执行与契约接线；不证明实时服务、"
                    "科学准确性、模型晋级或生产可用。"
                ),
            },
            "registry_binding": registry_binding,
            "stage_results": _stage_results(plan, calls),
            "verification": sanitize_value(verification),
            "quality": quality,
            "artifact_manifest": artifact_manifest,
            "trace": {
                "owner": "agent.workflows.trace_bundle.TraceBundleBuilder",
                "trace_id": trace_id,
                "bundle": sanitize_value(trace_bundle),
            },
            "review_handoff": {
                "schema_version": REVIEW_HANDOFF_SCHEMA,
                "required": review_required,
                "persisted": False,
                "owner": "agent.review_store.register_review",
                "reasons": reasons,
                "template": {
                    "operation": str(result_workflow_id or "research_workflow"),
                    "item_key": f"workflow:{task_id}",
                    "scope": "workflow_result",
                    "source": trace_id,
                    "review_trace_id": trace_id,
                } if review_required else None,
                "boundary": "仅生成审核交接单，不创建、修改或审批 Review 记录。",
            },
            "boundaries": {
                "job_state_created": False,
                "trace_database_created": False,
                "review_database_created": False,
                "artifact_copied": False,
                "artifact_hash_reverified": False,
                "external_data_downloaded": False,
                "model_or_holdout_modified": False,
                "production_state_changed": False,
                "scientific_claim_allowed": False,
            },
        }
        return sanitize_value(payload)


def validate_product_envelope(payload: Mapping[str, Any]) -> list[str]:
    """Validate a productized workflow result without changing its state."""
    errors = [
        field for field in OUTPUT_FIELDS
        if field not in payload
    ]
    if payload.get("schema_version") != PRODUCT_SCHEMA:
        errors.append("schema_version")
    if _mapping(payload.get("epistemic_state")).get("scientifically_verified") is not False:
        errors.append("scientifically_verified_must_remain_false")
    if _mapping(payload.get("epistemic_state")).get("production_approved") is not False:
        errors.append("production_approved_must_remain_false")
    if _mapping(payload.get("review_handoff")).get("persisted") is not False:
        errors.append("review_handoff_must_not_persist")
    if _mapping(payload.get("artifact_manifest")).get("reference_only") is not True:
        errors.append("artifact_manifest_must_be_reference_only")
    trace_id = payload.get("trace_id")
    if trace_id and _mapping(payload.get("trace")).get("trace_id") != trace_id:
        errors.append("trace_id_mismatch")
    return errors


__all__ = [
    "ARTIFACT_MANIFEST_SCHEMA",
    "DEMO_ROUTE_CONTRACTS",
    "OUTPUT_FIELDS",
    "PRODUCT_CONTRACT_SCHEMA",
    "PRODUCT_SCHEMA",
    "REGISTRY_BINDING_SCHEMA",
    "RESEARCH_TASK_RESULT_SCHEMA",
    "REVIEW_HANDOFF_SCHEMA",
    "WORKFLOW_INPUT_CONTRACTS",
    "WorkflowProductizer",
    "validate_product_envelope",
    "validate_workflow_contract_catalog",
    "workflow_product_contracts",
]
