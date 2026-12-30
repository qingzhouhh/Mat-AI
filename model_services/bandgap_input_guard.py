"""Fail-closed input and model-admission guard for the legacy BandGap RF.

The historical ``agent.featurize.featurize`` implementation is intentionally
left unchanged so frozen experiments remain reproducible.  This module adds a
governed call path in front of the model: unsupported elements, missing noble
gas electronegativity values, malformed formulas, invalid feature vectors and
unsupported conditional contexts are rejected before model inference.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
import uuid

import numpy as np

from agent.featurize import ELEM
from matcurvs_patch.model_optimization.bandgap_data_governance import (
    ELEMENT_SYMBOLS,
    FEATURE_NAMES,
    NOBLE_GAS_MISSING_EN,
    SUPPORTED_ELEMENTS,
    UNSUPPORTED_ELEMENTS,
)
from model_services.common import sha256_file, sha256_json


ROOT = Path(__file__).resolve().parents[1]

GUARD_SCHEMA = "mat-ai/bandgap-input-guard/v1"
GUARDED_PREDICTION_SCHEMA = "mat-ai/bandgap-guarded-prediction/v1"
FEATURE_SCHEMA_VERSION = "mat-ai/bandgap-feature/v1-legacy-11d-governed-guard"
MODEL_ID = "band_gap_rf"
MODEL_TARGET = "band_gap"
MODEL_UNIT = "eV"
KNOWN_MODEL_SHA256 = (
    "f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e"
)

ALLOWED_GUARD_STATUSES = frozenset({
    "accepted",
    "unsupported_input",
    "invalid_formula",
    "missing_feature",
    "out_of_scope",
    "needs_review",
})
ALLOWED_PREDICTION_STATUSES = frozenset({
    "prediction_available",
    "prediction_degraded",
    "unsupported_input",
    "invalid_formula",
    "missing_feature",
    "out_of_scope",
    "needs_review",
    "model_unavailable",
    "prediction_failed",
})

EVIDENCE_REFS = (
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/"
    "WP10_9_2_ELEMENT_SUPPORT_SCHEMA.json",
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/"
    "WP10_9_4_SOURCE_COMPATIBILITY.json",
    "configs/model_optimization/bandgap_optimization_v1.json",
    "models/band_gap_meta.json",
    "model_services/bandgap_input_guard.py",
)

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d+)?|\.\d+)?")
_NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")
_UNSUPPORTED_CONTEXT_FIELDS = frozenset({
    "structure",
    "crystal_structure",
    "cif",
    "temperature_k",
    "temperature_c",
    "pressure_gpa",
    "pressure_pa",
    "calculation_method",
    "functional",
    "dft_method",
    "experimental_condition",
})


class FormulaParseError(ValueError):
    """Raised when a formula cannot be parsed without guessing."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _new_trace_id() -> str:
    return f"bandgap-trace-{uuid.uuid4().hex}"


def _as_nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (Mapping, list, tuple, set)):
        return bool(value)
    return True


def _round_number(value: Any, digits: int = 12) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return round(number, digits)


def _parse_group(
    formula: str,
    start: int,
    *,
    closing: bool,
) -> tuple[dict[str, float], int, bool]:
    counts: dict[str, float] = {}
    position = start
    has_item = False
    while position < len(formula):
        char = formula[position]
        if char == ")":
            if not closing:
                raise FormulaParseError("unexpected closing parenthesis")
            if not has_item:
                raise FormulaParseError("empty parenthesized group")
            return counts, position + 1, True
        if char == "(":
            nested, position, closed = _parse_group(
                formula, position + 1, closing=True
            )
            if not closed:
                raise FormulaParseError("unclosed parenthesized group")
            multiplier_match = _NUMBER.match(formula, position)
            multiplier = (
                float(multiplier_match.group(0)) if multiplier_match else 1.0
            )
            if multiplier_match:
                position = multiplier_match.end()
            if not math.isfinite(multiplier) or multiplier <= 0:
                raise FormulaParseError("group multiplier must be positive finite")
            for element, amount in nested.items():
                counts[element] = counts.get(element, 0.0) + amount * multiplier
            has_item = True
            continue
        match = _TOKEN.match(formula, position)
        if not match or match.start() != position or match.end() == position:
            raise FormulaParseError(f"invalid token at position {position}")
        element = match.group(1)
        if element not in ELEMENT_SYMBOLS:
            raise FormulaParseError(f"unknown element symbol: {element}")
        amount_text = match.group(2)
        amount = float(amount_text) if amount_text else 1.0
        if not math.isfinite(amount) or amount <= 0:
            raise FormulaParseError("element count must be positive finite")
        counts[element] = counts.get(element, 0.0) + amount
        has_item = True
        position = match.end()
    if closing:
        raise FormulaParseError("unclosed parenthesized group")
    if not has_item:
        raise FormulaParseError("formula is empty")
    return counts, position, False


def parse_formula_strict(formula: str) -> dict[str, float]:
    """Parse a complete formula, rejecting every unconsumed or ambiguous token."""
    text = str(formula or "").strip()
    if not text:
        raise FormulaParseError("formula is empty")
    if len(text) > 512:
        raise FormulaParseError("formula is too long")
    if any(character.isspace() for character in text):
        raise FormulaParseError("whitespace is not allowed inside a formula")
    counts, position, closing = _parse_group(text, 0, closing=False)
    if closing or position != len(text) or not counts:
        raise FormulaParseError("formula was not fully consumed")
    total = sum(counts.values())
    if not math.isfinite(total) or total <= 0:
        raise FormulaParseError("formula total atom count must be positive finite")
    return counts


def _governed_feature_vector(counts: Mapping[str, float]) -> np.ndarray:
    """Compute the exact legacy layout without silently repairing missing values."""
    if not counts:
        raise ValueError("empty composition")
    zs: list[float] = []
    ens: list[float] = []
    masses: list[float] = []
    weights: list[float] = []
    for element, amount in counts.items():
        if element not in ELEM:
            raise ValueError(f"unsupported element: {element}")
        atomic_number, electronegativity, atomic_mass = ELEM[element]
        values = (atomic_number, electronegativity, atomic_mass)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError(f"non-finite element feature: {element}")
        if float(atomic_number) <= 0 or float(atomic_mass) <= 0:
            raise ValueError(f"missing numeric element feature: {element}")
        if float(electronegativity) <= 0:
            raise ValueError(f"missing electronegativity feature: {element}")
        if not math.isfinite(float(amount)) or float(amount) <= 0:
            raise ValueError(f"invalid composition amount: {element}")
        zs.append(float(atomic_number))
        ens.append(float(electronegativity))
        masses.append(float(atomic_mass))
        weights.append(float(amount))
    weight_array = np.asarray(weights, dtype=float)
    features: list[float] = [float(len(counts)), float(sum(weights))]
    for values in (zs, ens, masses):
        array = np.asarray(values, dtype=float)
        average = float(np.average(array, weights=weight_array))
        features.extend([
            average,
            float(np.sqrt(np.average((array - average) ** 2, weights=weight_array))),
            float(np.min(array)),
            float(np.max(array)),
        ])  # type: ignore[arg-type]
    vector = np.asarray(features[: len(FEATURE_NAMES)], dtype=float)
    if vector.shape != (len(FEATURE_NAMES),):
        raise ValueError("governed feature dimension mismatch")
    if not bool(np.all(np.isfinite(vector))):
        raise ValueError("governed feature vector contains NaN or Inf")
    if not bool(np.any(vector != 0.0)):
        raise ValueError("governed feature vector is all zero")
    return vector


def _normalize_composition(value: Any) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping) or not value:
        raise ValueError("composition must be a non-empty mapping")
    result: dict[str, float] = {}
    for element, amount in value.items():
        symbol = str(element)
        number = float(amount)
        if symbol not in ELEMENT_SYMBOLS or not math.isfinite(number) or number <= 0:
            raise ValueError("composition contains an invalid element or count")
        result[symbol] = result.get(symbol, 0.0) + number
    return result


def _compositions_match(left: Mapping[str, float], right: Mapping[str, float]) -> bool:
    if set(left) != set(right):
        return False
    left_total = sum(left.values())
    right_total = sum(right.values())
    for element in left:
        if abs(left[element] / left_total - right[element] / right_total) > 1e-9:
            return False
    return True


def _evidence_hashes(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for relative in EVIDENCE_REFS:
        path = root / relative
        rows.append({
            "path": relative,
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
        })
    return rows


class BandGapInputGuard:
    """Validate composition-only BandGap inputs without invoking any model."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.root = Path(project_root or ROOT).expanduser().resolve()

    def evaluate(
        self,
        formula: str,
        *,
        feature_vector: Sequence[Any] | None = None,
        composition: Mapping[str, Any] | None = None,
        elements: Sequence[str] | None = None,
        context: Mapping[str, Any] | None = None,
        source: str | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        normalized_formula = str(formula or "").strip()
        trace = str(trace_id or _new_trace_id())
        reason_codes: list[str] = []
        warning_codes: list[str] = []
        parsed: dict[str, float] | None = None
        governed_vector: np.ndarray | None = None
        unsupported: list[str] = []
        status = "accepted"

        try:
            parsed = parse_formula_strict(normalized_formula)
        except FormulaParseError as exc:
            status = "invalid_formula"
            reason_codes.append("formula_parse_failed")
            warning_codes.append(str(exc))

        if parsed is not None:
            unsupported = sorted(set(parsed) & set(UNSUPPORTED_ELEMENTS))
            if unsupported:
                status = "unsupported_input"
                reason_codes.append("unsupported_elements_present")
            missing_electronegativity = sorted(
                set(parsed) & set(NOBLE_GAS_MISSING_EN)
            )
            if missing_electronegativity and status == "accepted":
                status = "missing_feature"
                reason_codes.append("noble_gas_electronegativity_not_applicable")

            if status == "accepted":
                try:
                    governed_vector = _governed_feature_vector(parsed)
                except (TypeError, ValueError) as exc:
                    status = "missing_feature"
                    reason_codes.append("governed_feature_generation_failed")
                    warning_codes.append(str(exc))
                else:
                    if not bool(np.all(np.isfinite(governed_vector))):
                        status = "missing_feature"
                        reason_codes.append("feature_not_finite")
        if status == "accepted" and composition is not None:
            try:
                supplied_composition = _normalize_composition(composition)
            except (TypeError, ValueError) as exc:
                status = "needs_review"
                reason_codes.append("composition_invalid")
                warning_codes.append(str(exc))
            else:
                if supplied_composition is None or parsed is None or not _compositions_match(
                    parsed, supplied_composition
                ):
                    status = "needs_review"
                    reason_codes.append("composition_formula_mismatch")

        if status == "accepted" and elements is not None:
            supplied_elements = [str(item) for item in elements]
            if len(supplied_elements) != len(set(supplied_elements)):
                status = "needs_review"
                reason_codes.append("elements_contains_duplicates")
            elif parsed is None or set(supplied_elements) != set(parsed):
                status = "needs_review"
                reason_codes.append("elements_formula_mismatch")

        if status == "accepted" and feature_vector is not None:
            try:
                supplied_vector = np.asarray(feature_vector, dtype=float)
            except (TypeError, ValueError):
                supplied_vector = np.asarray([], dtype=float)
                status = "missing_feature"
                reason_codes.append("feature_vector_not_numeric")
            if status == "accepted":
                if supplied_vector.ndim != 1 or supplied_vector.shape[0] != len(FEATURE_NAMES):
                    status = "out_of_scope"
                    reason_codes.append("feature_dimension_mismatch")
                elif not bool(np.all(np.isfinite(supplied_vector))):
                    status = "missing_feature"
                    reason_codes.append("feature_not_finite")
                elif governed_vector is None or not bool(
                    np.allclose(supplied_vector, governed_vector, rtol=1e-9, atol=1e-12)
                ):
                    status = "out_of_scope"
                    reason_codes.append("feature_vector_does_not_match_formula")

        if status == "accepted" and context is not None:
            if not isinstance(context, Mapping):
                status = "needs_review"
                reason_codes.append("context_not_mapping")
            else:
                unsupported_context = sorted(
                    key
                    for key in _UNSUPPORTED_CONTEXT_FIELDS
                    if key in context and _as_nonempty(context[key])
                )
                if unsupported_context:
                    status = "out_of_scope"
                    reason_codes.append("conditional_context_not_modeled")
                    warning_codes.extend(
                        f"unsupported_context:{key}" for key in unsupported_context
                    )
                property_kind = str(
                    context.get("property_kind")
                    or context.get("expected_property_type")
                    or ""
                ).strip().lower()
                if property_kind in {
                    "experimental", "measured", "experiment", "experimental_bandgap"
                }:
                    status = "out_of_scope"
                    reason_codes.append("experimental_label_scope_not_supported")

        if status == "accepted":
            warning_codes.extend([
                "historical_rf_baseline_only",
                "composition_only_no_structure_features",
                "scientific_validity_not_established",
            ])

        summary: dict[str, Any] = {
            "formula": normalized_formula,
            "source": str(source or "unspecified"),
            "parse_status": "parsed" if parsed is not None else "failed",
            "elements": sorted(parsed) if parsed else [],
            "unsupported_elements": unsupported,
            "missing_electronegativity_elements": sorted(
                (set(parsed or {}) & set(NOBLE_GAS_MISSING_EN))
            ),
            "composition": (
                {element: round(amount, 12) for element, amount in sorted(parsed.items())}
                if parsed else None
            ),
            "total_atoms": round(sum(parsed.values()), 12) if parsed else None,
            "feature_count": len(FEATURE_NAMES),
            "feature_names": list(FEATURE_NAMES),
            "context_supplied": bool(context),
        }
        result = {
            "schema_version": GUARD_SCHEMA,
            "generated_at": utc_now_iso(),
            "status": status,
            "ok": status == "accepted",
            "reason_codes": sorted(set(reason_codes)),
            "warning_codes": sorted(set(warning_codes)),
            "input_summary": summary,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_vector": (
                [float(value) for value in governed_vector]
                if governed_vector is not None and status == "accepted"
                else None
            ),
            "trace_id": trace,
            "model_eligibility": (
                "eligible_for_historical_baseline_prediction"
                if status == "accepted"
                else "not_eligible"
            ),
            "model_id": MODEL_ID,
            "model_call_permitted": status == "accepted",
            "evidence_refs": list(EVIDENCE_REFS),
            "evidence_ref_hashes": _evidence_hashes(self.root),
            "boundary": {
                "model_invoked": False,
                "scientific_validation_complete": False,
                "historical_feature_code_modified": False,
            },
        }
        if result["status"] not in ALLOWED_GUARD_STATUSES:
            raise AssertionError("invalid BandGap guard status")
        return result


ModelInvoker = Callable[..., Mapping[str, Any] | float | int]


def _default_legacy_invoker(
    formula: str,
    *,
    model_dir: Path,
    target: str = MODEL_TARGET,
) -> Mapping[str, Any]:
    from mcp_servers.property import _legacy_predict_property

    return _legacy_predict_property(
        formula,
        target=target,
        model_path=str(model_dir),
    )


class GuardedBandGapService:
    """Run the frozen RF only after input and model-asset admission checks."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        project_root: str | Path | None = None,
        expected_model_sha256: str | None = KNOWN_MODEL_SHA256,
        model_invoker: ModelInvoker | None = None,
    ) -> None:
        self.project_root = Path(project_root or ROOT).expanduser().resolve()
        self.model_dir = (
            Path(model_dir).expanduser().resolve()
            if model_dir is not None
            else (self.project_root / "models").resolve()
        )
        self.model_path = self.model_dir / "band_gap_rf.pkl"
        self.meta_path = self.model_dir / "band_gap_meta.json"
        self.expected_model_sha256 = expected_model_sha256
        self.model_invoker = model_invoker
        self.guard = BandGapInputGuard(self.project_root)
        self.inference_call_count = 0
        self.last_legacy_payload: dict[str, Any] | None = None

    def check_model_asset(self) -> dict[str, Any]:
        actual_hash = sha256_file(self.model_path)
        expected = (
            str(self.expected_model_sha256).strip().lower()
            if self.expected_model_sha256 is not None
            else None
        )
        metadata: dict[str, Any] | None = None
        metadata_error: str | None = None
        if self.meta_path.is_file():
            try:
                payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
                metadata = payload if isinstance(payload, dict) else None
                if metadata is None:
                    metadata_error = "metadata_not_object"
            except Exception as exc:
                metadata_error = type(exc).__name__
        else:
            metadata_error = "metadata_missing"

        reason: str | None = None
        if not self.model_path.is_file():
            reason = "model_file_missing"
        elif not expected or len(expected) != 64:
            reason = "expected_model_hash_invalid"
        elif actual_hash != expected:
            reason = "model_weight_hash_mismatch"
        elif metadata is None:
            reason = "model_metadata_unavailable"
        elif str(metadata.get("target") or MODEL_TARGET) not in {MODEL_TARGET, "bandgap"}:
            reason = "model_metadata_target_mismatch"
        elif str(metadata.get("unit") or MODEL_UNIT) != MODEL_UNIT:
            reason = "model_metadata_unit_mismatch"
        return {
            "status": "available" if reason is None else "model_unavailable",
            "ok": reason is None,
            "model_id": MODEL_ID,
            "model_path": "models/band_gap_rf.pkl",
            "model_present": self.model_path.is_file(),
            "model_weight_hash": actual_hash,
            "expected_model_weight_hash": expected,
            "weight_hash_matches": bool(actual_hash and expected and actual_hash == expected),
            "metadata_present": metadata is not None,
            "metadata_error": metadata_error,
            "metadata": metadata,
            "reason_code": reason,
        }

    def check_applicability(
        self,
        formula: str,
        *,
        composition: Mapping[str, Any] | None = None,
        elements: Sequence[str] | None = None,
        feature_vector: Sequence[Any] | None = None,
        context: Mapping[str, Any] | None = None,
        source: str | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        decision = self.guard.evaluate(
            formula,
            feature_vector=feature_vector,
            composition=composition,
            elements=elements,
            context=context,
            source=source,
            trace_id=trace_id,
        )
        asset = self.check_model_asset()
        decision["model_asset"] = asset
        if decision["status"] == "accepted" and not asset["ok"]:
            decision["status"] = "model_unavailable"
            decision["ok"] = False
            decision["model_call_permitted"] = False
            decision["model_eligibility"] = "model_unavailable"
            reason = str(asset.get("reason_code") or "model_unavailable")
            decision["reason_codes"] = sorted(set([
                *(decision.get("reason_codes") or []),
                reason,
            ]))
        return decision

    def _blocked_result(
        self,
        decision: Mapping[str, Any],
        *,
        status: str | None = None,
        warning_code: str | None = None,
    ) -> dict[str, Any]:
        final_status = str(status or decision["status"])
        if final_status not in ALLOWED_PREDICTION_STATUSES:
            final_status = "needs_review"
        warnings = sorted(set(decision.get("warning_codes") or []))
        if warning_code:
            warnings = sorted(set([*warnings, warning_code]))
        input_summary = decision.get("input_summary") or {}
        error_class = {
            "unsupported_input": "input_invalid",
            "invalid_formula": "input_invalid",
            "missing_feature": "input_incomplete",
            "out_of_scope": "out_of_scope",
            "needs_review": "review_required",
            "model_unavailable": "model_unavailable",
            "prediction_failed": "model_inference_failure",
        }.get(final_status, "internal")
        return {
            "schema_version": GUARDED_PREDICTION_SCHEMA,
            "generated_at": utc_now_iso(),
            "status": final_status,
            "ok": False,
            "prediction": None,
            "value": None,
            "unit": MODEL_UNIT,
            "model_id": MODEL_ID,
            "model_version": None,
            "model_weight_hash": None,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "input_fingerprint": sha256_json({
                "formula": input_summary.get("formula"),
                "composition": input_summary.get("composition"),
            }),
            "applicability_status": decision["status"],
            "review_required": final_status in {
                "missing_feature", "needs_review", "out_of_scope"
            },
            "error": final_status,
            "error_code": final_status,
            "error_class": error_class,
            "retryable": final_status in {
                "model_unavailable", "prediction_failed"
            },
            "message": final_status,
            "reason_codes": list(decision.get("reason_codes") or []),
            "warning_codes": warnings,
            "trace_id": decision["trace_id"],
            "evidence_refs": list(decision.get("evidence_refs") or []),
            "model_call_permitted": False,
            "model_invoked": False,
            "model_inference_attempted": False,
            "inference_call_count": self.inference_call_count,
            "scientific_validity_verified": False,
            "independent_validation": False,
            "uncertainty": None,
            "uncertainty_status": "unavailable",
            "limitations": [
                "历史 RandomForest 仅使用成分特征，不感知晶体结构、实验条件或缺陷。",
                "模型执行成功不等于科学正确或独立验证通过。",
                "当前模型没有经过校准的样本级不确定性估计。",
            ],
        }

    def predict(
        self,
        formula: str,
        *,
        composition: Mapping[str, Any] | None = None,
        elements: Sequence[str] | None = None,
        feature_vector: Sequence[Any] | None = None,
        context: Mapping[str, Any] | None = None,
        source: str | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        decision = self.guard.evaluate(
            formula,
            feature_vector=feature_vector,
            composition=composition,
            elements=elements,
            context=context,
            source=source,
            trace_id=trace_id,
        )
        if not decision["ok"]:
            return self._blocked_result(decision)

        asset = self.check_model_asset()
        if not asset["ok"]:
            return self._blocked_result(
                decision,
                status="model_unavailable",
                warning_code=str(asset.get("reason_code") or "model_unavailable"),
            )

        normalized_formula = str(formula or "").strip()
        self.inference_call_count += 1
        try:
            if self.model_invoker is not None:
                raw_invocation = self.model_invoker(normalized_formula)
                raw = (
                    dict(raw_invocation)
                    if isinstance(raw_invocation, Mapping)
                    else {"status": "ok", "value": raw_invocation}
                )
            else:
                raw = dict(_default_legacy_invoker(
                    normalized_formula,
                    model_dir=self.model_dir,
                ))
        except Exception as exc:
            blocked = self._blocked_result(
                decision,
                status="prediction_failed",
                warning_code=f"inference_exception:{type(exc).__name__}",
            )
            blocked["model_invoked"] = True
            blocked["model_inference_attempted"] = True
            blocked["inference_call_count"] = self.inference_call_count
            return blocked

        self.last_legacy_payload = dict(raw)
        raw_status = str(raw.get("status") or "error")
        try:
            prediction_value = float(raw.get("value"))
        except (TypeError, ValueError):
            prediction_value = float("nan")
        if raw_status != "ok" or not math.isfinite(prediction_value):
            failed = self._blocked_result(
                decision,
                status="prediction_failed",
                warning_code=f"legacy_model_status:{raw_status}",
            )
            failed["model_invoked"] = True
            failed["model_inference_attempted"] = True
            return failed

        input_fingerprint = sha256_json({
            "formula": normalized_formula,
            "composition": decision["input_summary"].get("composition"),
        })
        warnings = sorted(set([
            *(decision.get("warning_codes") or []),
            "historical_rf_baseline_only",
            "composition_only_no_structure_features",
            "independent_validation_absent",
        ]))
        result = {
            "schema_version": GUARDED_PREDICTION_SCHEMA,
            "generated_at": utc_now_iso(),
            "status": "prediction_available",
            "ok": True,
            "prediction": round(prediction_value, 6),
            "value": round(prediction_value, 6),
            "unit": str(raw.get("unit") or MODEL_UNIT),
            "model_id": MODEL_ID,
            "model_name": raw.get("model"),
            "model_version": f"sha256:{asset['model_weight_hash']}",
            "model_weight_hash": asset["model_weight_hash"],
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "input_fingerprint": input_fingerprint,
            "applicability_status": "accepted",
            "reason_codes": [],
            "warning_codes": warnings,
            "trace_id": decision["trace_id"],
            "evidence_refs": sorted(set([
                *(decision.get("evidence_refs") or []),
                "models/band_gap_rf.pkl",
                "models/band_gap_meta.json",
            ])),
            "model_call_permitted": True,
            "model_invoked": True,
            "model_inference_attempted": True,
            "inference_call_count": self.inference_call_count,
            "scientific_validity_verified": False,
            "independent_validation": False,
            "uncertainty": None,
            "uncertainty_status": "unavailable",
            "uncertainty_reason": (
                "当前 RandomForest 包装未提供校准置信区间；"
                "不得将训练 R² 或预测离散度改写为样本级置信度。"
            ),
            "legacy_model_payload": {
                key: raw.get(key)
                for key in (
                    "formula",
                    "target",
                    "source",
                    "source_data",
                    "test_r2",
                    "test_mae",
                    "caveat",
                )
            },
            "limitations": [
                "仅使用 11 维成分特征，不使用晶体结构、缺陷、温度、压力或实验条件。",
                "历史 R²/MAE/RMSE 来自存在化学体系重叠的旧切分，不是独立泛化证据。",
                "预测值不是 DFT 替代结果或实验测量值，必须保留人工复核边界。",
            ],
        }
        if result["status"] not in ALLOWED_PREDICTION_STATUSES:
            raise AssertionError("invalid guarded prediction status")
        return result


def guarded_predict_bandgap(
    formula: str,
    *,
    target: str = MODEL_TARGET,
    model_path: str | Path | None = None,
    model_invoker: ModelInvoker | None = None,
    expected_model_sha256: str | None = KNOWN_MODEL_SHA256,
    legacy_status: bool = False,
    check_only: bool = False,
    context: Mapping[str, Any] | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Compatibility entry point used by the MCP property tool."""
    if str(target) != MODEL_TARGET:
        raise ValueError("guarded_predict_bandgap only supports target=band_gap")
    service = GuardedBandGapService(
        model_dir=model_path,
        expected_model_sha256=expected_model_sha256,
        model_invoker=model_invoker,
    )
    if check_only:
        decision = service.check_applicability(
            formula,
            context=context,
            source="mcp_property_check_only",
            trace_id=trace_id,
        )
        compatibility_status = "ok" if decision["status"] == "accepted" else decision["status"]
        return {
            **decision,
            "compatibility_status": compatibility_status,
            "prediction": None,
            "value": None,
            "unit": MODEL_UNIT,
            "target": MODEL_TARGET,
            "formula": str(formula or "").strip(),
        }
    result = service.predict(
        formula,
        context=context,
        source="mcp_property",
        trace_id=trace_id,
    )
    if legacy_status and result["status"] == "prediction_available":
        result = dict(result)
        result["status"] = "ok"
        result["prediction_status"] = "prediction_available"
        legacy = result.get("legacy_model_payload") or {}
        for key in (
            "formula",
            "target",
            "source",
            "source_data",
            "test_r2",
            "test_mae",
            "caveat",
        ):
            result.setdefault(key, legacy.get(key))
        result["formula"] = str(formula or "").strip()
        result["target"] = MODEL_TARGET
        result["model"] = result.get("model_name")
    return result
