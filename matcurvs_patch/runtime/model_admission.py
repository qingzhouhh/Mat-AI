"""Read-only model admission view over the existing ModelRegistry.

Runtime availability, scientific evaluation, candidate acceptance and
production approval are independent gates.  This module never upgrades one
gate from another and never mutates the model manifest or registry.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.runtime.model_contracts import ModelResolution, ModelSpec
from matcurvs_patch.runtime.model_registry import (
    DEFAULT_MANIFEST,
    ModelRegistry,
)


SCHEMA_VERSION = "mat-ai/model-admission/v1"
ADMISSION_STATES = (
    "implemented",
    "runtime_binding_verified",
    "scientifically_evaluated",
    "candidate_accepted",
    "production_approved",
)
_FALSE_SCIENTIFIC_KINDS = frozenset({
    "runtime_only",
    "smoke_test",
    "model_loading",
    "manual_inspection",
})
_APPROVAL_FIELDS = ("approver", "timestamp", "scope", "evidence_id")


@dataclass(frozen=True)
class AdmissionGateEvaluation:
    """One gate decision and the reasons that prevented promotion."""

    passed: bool
    evidence_refs: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _nonempty(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return value is not None


def _approval_valid(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    return all(_nonempty(value.get(field)) for field in _APPROVAL_FIELDS)


def _evidence_refs(value: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(value, Mapping):
        return ()
    raw = value.get("evidence_refs")
    if not isinstance(raw, (list, tuple, set)):
        return ()
    return tuple(
        dict.fromkeys(
            str(item).strip()
            for item in raw
            if isinstance(item, str) and item.strip()
        )
    )


def _manifest_assets(path: str | Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    assets = payload.get("assets") if isinstance(payload, Mapping) else None
    if not isinstance(assets, list):
        return {}
    return {
        str(item.get("id")): dict(item)
        for item in assets
        if isinstance(item, Mapping) and item.get("id")
    }


def _binding_status(value: Any) -> tuple[bool, str, str]:
    """Normalize a RuntimeModelBinding or a plain mapping without leaking paths."""
    if isinstance(value, Mapping):
        status = str(value.get("status") or "")
        source = str(value.get("resolution_source") or "runtime_binding")
        issue = str(value.get("issue") or "")
    else:
        status = str(getattr(value, "status", "") or "")
        source = str(
            getattr(value, "resolution_source", "")
            or "runtime_binding"
        )
        issue = str(getattr(value, "issue", "") or "")
    return status == "ok", source, issue


def evaluate_scientific_gate(evidence: Any) -> AdmissionGateEvaluation:
    """Accept only explicit, scoped validation evidence, never runtime smoke tests."""
    if not isinstance(evidence, Mapping):
        return AdmissionGateEvaluation(False, reasons=("scientific_evidence_missing",))
    refs = _evidence_refs(evidence)
    reasons: list[str] = []
    if str(evidence.get("status") or "") != "verified":
        reasons.append("scientific_status_not_verified")
    if str(evidence.get("verification_kind") or "") in _FALSE_SCIENTIFIC_KINDS:
        reasons.append("runtime_or_smoke_evidence_is_not_scientific_validation")
    if not _nonempty(evidence.get("scope")):
        reasons.append("scientific_scope_missing")
    if not refs:
        reasons.append("scientific_evidence_refs_missing")
    return AdmissionGateEvaluation(not reasons, refs, tuple(reasons))


def evaluate_candidate_gate(
    evidence: Any,
    *,
    scientific_passed: bool,
) -> AdmissionGateEvaluation:
    if not scientific_passed:
        return AdmissionGateEvaluation(
            False,
            reasons=("scientific_evaluation_not_verified",),
        )
    if not isinstance(evidence, Mapping):
        return AdmissionGateEvaluation(False, reasons=("candidate_evidence_missing",))
    refs = _evidence_refs(evidence)
    reasons: list[str] = []
    if str(evidence.get("status") or "") != "accepted":
        reasons.append("candidate_not_accepted")
    if not _approval_valid(evidence.get("approval")):
        reasons.append("candidate_approval_incomplete")
    if not refs:
        reasons.append("candidate_evidence_refs_missing")
    return AdmissionGateEvaluation(not reasons, refs, tuple(reasons))


def evaluate_production_gate(
    evidence: Any,
    *,
    candidate_passed: bool,
) -> AdmissionGateEvaluation:
    if not candidate_passed:
        return AdmissionGateEvaluation(
            False,
            reasons=("candidate_not_accepted",),
        )
    if not isinstance(evidence, Mapping):
        return AdmissionGateEvaluation(False, reasons=("production_evidence_missing",))
    refs = _evidence_refs(evidence)
    reasons: list[str] = []
    if str(evidence.get("status") or "") != "approved":
        reasons.append("production_not_approved")
    if not _approval_valid(evidence.get("approval")):
        reasons.append("production_approval_incomplete")
    if not refs:
        reasons.append("production_evidence_refs_missing")
    return AdmissionGateEvaluation(not reasons, refs, tuple(reasons))


def _deduplicate(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def evaluate_model_record(
    spec: ModelSpec,
    *,
    manifest_asset: Mapping[str, Any] | None,
    runtime_binding_verified: bool,
    runtime_binding_source: str,
    runtime_binding_issue: str = "",
    weight_integrity_verified: bool = False,
    admission_evidence: Mapping[str, Any] | None = None,
    manifest_path: str = "deploy/model_assets.manifest.json",
) -> dict[str, Any]:
    """Evaluate the five admission layers for one registered model."""
    evidence = admission_evidence if isinstance(admission_evidence, Mapping) else {}
    scientific = evaluate_scientific_gate(evidence.get("scientific_evaluation"))
    candidate_evidence = evaluate_candidate_gate(
        evidence.get("candidate_acceptance"),
        scientific_passed=scientific.passed,
    )
    licenses = (
        manifest_asset.get("license")
        if isinstance(manifest_asset, Mapping)
        and isinstance(manifest_asset.get("license"), Mapping)
        else {}
    )
    license_spdx = str(licenses.get("spdx") or "UNVERIFIED")
    source = (
        manifest_asset.get("source")
        if isinstance(manifest_asset, Mapping)
        and isinstance(manifest_asset.get("source"), Mapping)
        else {}
    )
    license_release_approved = _approval_valid(
        evidence.get("release_license_approval")
    )
    candidate_dependency_reasons: list[str] = []
    if not runtime_binding_verified:
        candidate_dependency_reasons.append("runtime_binding_not_verified")
    if not weight_integrity_verified:
        candidate_dependency_reasons.append("weight_integrity_not_verified")
    candidate_passed = bool(
        candidate_evidence.passed and not candidate_dependency_reasons
    )
    production_evidence = evaluate_production_gate(
        evidence.get("production_approval"),
        candidate_passed=candidate_passed,
    )
    production_dependency_reasons: list[str] = []
    if not license_release_approved:
        production_dependency_reasons.append("release_license_not_approved")
    production_passed = bool(
        production_evidence.passed and not production_dependency_reasons
    )
    runtime_issue = runtime_binding_issue or (
        "" if runtime_binding_verified else "runtime_binding_not_verified"
    )
    blocking: list[str] = []
    if not runtime_binding_verified:
        blocking.append("runtime_binding_not_verified")
    if not weight_integrity_verified:
        blocking.append("weight_integrity_not_verified")
    if license_spdx == "UNVERIFIED" or not license_release_approved:
        blocking.append("release_license_not_approved")
    blocking.extend(scientific.reasons)
    blocking.extend(candidate_evidence.reasons)
    blocking.extend(candidate_dependency_reasons)
    blocking.extend(production_evidence.reasons)
    blocking.extend(production_dependency_reasons)

    gates = {
        "implemented": True,
        "runtime_binding_verified": bool(runtime_binding_verified),
        "weight_integrity_verified": bool(weight_integrity_verified),
        "scientifically_evaluated": bool(scientific.passed),
        "candidate_accepted": candidate_passed,
        "production_approved": production_passed,
        "release_license_approved": bool(license_release_approved),
    }
    if gates["production_approved"]:
        state = "production_approved"
    elif gates["candidate_accepted"]:
        state = "candidate_accepted"
    elif gates["scientifically_evaluated"]:
        state = "scientifically_evaluated"
    elif gates["runtime_binding_verified"]:
        state = "runtime_binding_verified"
    else:
        state = "implemented"

    evidence_refs = _deduplicate([
        manifest_path,
        *_evidence_refs(evidence.get("scientific_evaluation")),
        *_evidence_refs(evidence.get("candidate_acceptance")),
        *_evidence_refs(evidence.get("production_approval")),
    ])
    return {
        "model_id": spec.model_id,
        "role": str(
            (manifest_asset or {}).get("role")
            or spec.task
            or spec.model_type
            or ""
        ),
        "version": spec.version,
        "registered": True,
        "source": {
            "kind": source.get("kind"),
            "repository": source.get("repository"),
            "revision": source.get("revision"),
        },
        "profiles": list(spec.metadata.get("profiles") or []),
        "manifest_paths": list(spec.paths),
        "runtime_binding": {
            "verified": bool(runtime_binding_verified),
            "source": runtime_binding_source,
            "issue": runtime_issue or None,
        },
        "weight_integrity": {
            "verified": bool(weight_integrity_verified),
            "declared_sha256": spec.sha256,
            "declared_bytes": spec.expected_bytes,
        },
        "license": {
            "spdx": license_spdx,
            "verification": str(licenses.get("verification") or ""),
            "release_approved": bool(license_release_approved),
        },
        "admission_state": state,
        "gates": gates,
        "evidence_refs": evidence_refs,
        "blocking_reasons": _deduplicate(blocking),
    }


def build_model_admission_table(
    registry: ModelRegistry,
    *,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    runtime_bindings: Mapping[str, Any] | None = None,
    admission_evidence: Mapping[str, Mapping[str, Any]] | None = None,
    observed_assets: Sequence[Mapping[str, Any]] = (),
    verify_hashes: bool = False,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build one fail-closed admission view without hashing or mutating weights."""
    manifest_file = Path(manifest_path)
    manifest_ref = (
        "deploy/model_assets.manifest.json"
        if manifest_file.resolve() == DEFAULT_MANIFEST.resolve()
        else manifest_file.name
    )
    assets = _manifest_assets(manifest_file)
    bindings = runtime_bindings or {}
    evidence_by_model = admission_evidence or {}
    models: list[dict[str, Any]] = []

    for spec in registry.specs():
        resolution: ModelResolution = registry.resolve(
            spec.model_id,
            verify_hash=verify_hashes,
            verify_size=True,
        )
        binding_verified = resolution.ok
        binding_source = "model_registry"
        binding_issue = "" if resolution.ok else resolution.status
        if spec.model_id in bindings:
            override_ok, override_source, override_issue = _binding_status(
                bindings[spec.model_id]
            )
            if override_ok:
                binding_verified = True
                binding_source = override_source
                binding_issue = ""
        models.append(
            evaluate_model_record(
                spec,
                manifest_asset=assets.get(spec.model_id),
                runtime_binding_verified=binding_verified,
                runtime_binding_source=binding_source,
                runtime_binding_issue=binding_issue,
                weight_integrity_verified=bool(resolution.verified),
                admission_evidence=evidence_by_model.get(spec.model_id),
                manifest_path=manifest_ref,
            )
        )

    for item in observed_assets:
        if not isinstance(item, Mapping) or not item.get("asset_id"):
            continue
        asset_id = str(item["asset_id"])
        if any(model.get("model_id") == asset_id for model in models):
            continue
        relative_path = str(item.get("path") or "")
        models.append({
            "model_id": asset_id,
            "role": str(item.get("role") or "Unregistered observed model asset"),
            "version": item.get("version"),
            "registered": False,
            "source": {},
            "profiles": [],
            "manifest_paths": [relative_path] if relative_path else [],
            "runtime_binding": {
                "verified": False,
                "source": "unregistered_observed_asset",
                "issue": "manifest_not_registered",
            },
            "weight_integrity": {
                "verified": False,
                "declared_sha256": item.get("sha256"),
                "declared_bytes": item.get("bytes"),
            },
            "license": {
                "spdx": "UNVERIFIED",
                "verification": "Not registered in the model manifest.",
                "release_approved": False,
            },
            "admission_state": "not_registered",
            "gates": {
                "implemented": False,
                "runtime_binding_verified": False,
                "weight_integrity_verified": False,
                "scientifically_evaluated": False,
                "candidate_accepted": False,
                "production_approved": False,
                "release_license_approved": False,
            },
            "evidence_refs": ["deploy/model_assets.manifest.json"],
            "blocking_reasons": [
                "manifest_not_registered",
                "runtime_binding_not_verified",
                "weight_integrity_not_verified",
                "release_license_not_approved",
                "scientific_evidence_missing",
                "candidate_evidence_missing",
                "production_evidence_missing",
            ],
        })

    summary = {
        "model_count": len(models),
        "registered_model_count": sum(1 for item in models if item["registered"]),
        "runtime_binding_verified_count": sum(
            1 for item in models if item["gates"]["runtime_binding_verified"]
        ),
        "weight_integrity_verified_count": sum(
            1 for item in models if item["gates"]["weight_integrity_verified"]
        ),
        "scientifically_evaluated_count": sum(
            1 for item in models if item["gates"]["scientifically_evaluated"]
        ),
        "candidate_accepted_count": sum(
            1 for item in models if item["gates"]["candidate_accepted"]
        ),
        "production_approved_count": sum(
            1 for item in models if item["gates"]["production_approved"]
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at or _utc_now(),
        "policy": {
            "source_registry": "matcurvs_patch.runtime.model_registry.ModelRegistry",
            "runtime_binding_is_not_scientific_validation": True,
            "scientific_evaluation_is_not_candidate_acceptance": True,
            "candidate_acceptance_is_not_production_approval": True,
            "missing_approval_is_fail_closed": True,
            "model_weights_modified": False,
        },
        "summary": summary,
        "promotion_allowed": summary["production_approved_count"] > 0,
        "approved_model_ids": [
            item["model_id"]
            for item in models
            if item["gates"]["production_approved"]
        ],
        "models": models,
    }


__all__ = [
    "ADMISSION_STATES",
    "AdmissionGateEvaluation",
    "SCHEMA_VERSION",
    "build_model_admission_table",
    "evaluate_candidate_gate",
    "evaluate_model_record",
    "evaluate_production_gate",
    "evaluate_scientific_gate",
]
