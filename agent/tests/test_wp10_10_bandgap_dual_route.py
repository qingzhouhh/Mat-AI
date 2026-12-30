from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from agent.featurize import featurize
from agent.tool_contracts import normalize_tool_result
from matcurvs_patch.model_optimization.bandgap_data_governance import (
    SUPPORTED_ELEMENTS,
    UNSUPPORTED_ELEMENTS,
    verify_wp10_9_audit,
)
from matcurvs_patch.model_optimization.bandgap_dual_route_readiness import (
    FINAL_ARTIFACT_FILES,
    _structure_fingerprint,
    verify_wp10_10_audit,
)
from model_services.bandgap_input_guard import (
    FEATURE_SCHEMA_VERSION,
    BandGapInputGuard,
    FormulaParseError,
    GuardedBandGapService,
    parse_formula_strict,
)


ROOT = Path(__file__).resolve().parents[2]
WP10_9_DIR = ROOT / (
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_model(tmp_path: Path) -> tuple[Path, str]:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_path = model_dir / "band_gap_rf.pkl"
    model_path.write_bytes(b"wp10-10-fixture-model")
    (model_dir / "band_gap_meta.json").write_text(
        json.dumps({
            "model": "fixture-rf",
            "target": "band_gap",
            "unit": "eV",
            "source": "fixture",
            "test_r2": 0.5,
            "test_mae": 0.8,
        }),
        encoding="utf-8",
    )
    return model_dir, _sha256(model_path)


def test_strict_formula_parser_rejects_ambiguous_or_incomplete_input() -> None:
    assert parse_formula_strict("Ca(OH)2") == {"Ca": 1.0, "O": 2.0, "H": 2.0}
    assert parse_formula_strict("CsPr(PO3)4")["O"] == 12.0
    for invalid in ("", "()", "Ca(OH2", "CaOH)2", "SiO2!", "Xx2", "H0"):
        with pytest.raises(FormulaParseError):
            parse_formula_strict(invalid)


def test_input_guard_fails_closed_for_supported_missing_and_invalid_cases() -> None:
    guard = BandGapInputGuard(ROOT)
    supported = guard.evaluate("SiO2")
    assert supported["status"] == "accepted"
    assert np.array_equal(
        np.asarray(supported["feature_vector"], dtype=float),
        featurize("SiO2"),
    )
    assert supported["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert supported["model_eligibility"] == "eligible_for_historical_baseline_prediction"
    assert supported["boundary"]["model_invoked"] is False
    assert len(SUPPORTED_ELEMENTS) == 85
    assert len(UNSUPPORTED_ELEMENTS) == 33

    unsupported = guard.evaluate("Ac2O3")
    assert unsupported["status"] == "unsupported_input"
    assert unsupported["model_call_permitted"] is False
    assert "unsupported_elements_present" in unsupported["reason_codes"]

    for formula in ("He", "Ne", "Ar"):
        result = guard.evaluate(formula)
        assert result["status"] == "missing_feature"
        assert result["model_call_permitted"] is False
        assert "noble_gas_electronegativity_not_applicable" in result["reason_codes"]

    assert guard.evaluate("NotAFormula!")["status"] == "invalid_formula"


def test_input_guard_checks_features_composition_and_unsupported_context() -> None:
    guard = BandGapInputGuard(ROOT)
    dimension = guard.evaluate("SiO2", feature_vector=[0.0] * 10)
    assert dimension["status"] == "out_of_scope"
    assert "feature_dimension_mismatch" in dimension["reason_codes"]

    nonfinite = guard.evaluate(
        "SiO2",
        feature_vector=[float("nan")] * 11,
    )
    assert nonfinite["status"] == "missing_feature"
    assert "feature_not_finite" in nonfinite["reason_codes"]

    mismatch = guard.evaluate(
        "SiO2",
        composition={"Al": 1.0, "O": 2.0},
    )
    assert mismatch["status"] == "needs_review"
    assert "composition_formula_mismatch" in mismatch["reason_codes"]

    conditional = guard.evaluate("SiO2", context={"temperature_k": 300.0})
    assert conditional["status"] == "out_of_scope"
    assert "conditional_context_not_modeled" in conditional["reason_codes"]


def test_guard_rejections_never_call_the_model(tmp_path: Path) -> None:
    model_dir, expected_hash = _fixture_model(tmp_path)
    calls = {"count": 0}

    def invoker(_: str) -> dict:
        calls["count"] += 1
        return {"status": "ok", "value": 1.0, "unit": "eV"}

    service = GuardedBandGapService(
        model_dir,
        expected_model_sha256=expected_hash,
        model_invoker=invoker,
    )
    before = service.inference_call_count
    unsupported = service.predict("Ac2O3")
    noble = service.predict("Ne")
    invalid = service.predict("BadFormula!")
    dimension = service.predict("SiO2", feature_vector=[0.0] * 10)

    assert unsupported["status"] == "unsupported_input"
    assert noble["status"] == "missing_feature"
    assert invalid["status"] == "invalid_formula"
    assert dimension["status"] == "out_of_scope"
    assert service.inference_call_count == before == 0
    assert calls["count"] == 0
    assert all(
        result["model_invoked"] is False
        for result in (unsupported, noble, invalid, dimension)
    )


def test_model_missing_and_hash_mismatch_fail_before_inference(tmp_path: Path) -> None:
    calls = {"count": 0}

    def invoker(_: str) -> dict:
        calls["count"] += 1
        return {"status": "ok", "value": 1.0, "unit": "eV"}

    missing = GuardedBandGapService(
        tmp_path / "missing",
        expected_model_sha256=_sha256(ROOT / "models/band_gap_rf.pkl"),
        model_invoker=invoker,
    )
    missing_result = missing.predict("SiO2")
    assert missing_result["status"] == "model_unavailable"
    assert missing_result["model_invoked"] is False
    assert missing.inference_call_count == 0

    model_dir, _ = _fixture_model(tmp_path)
    mismatch = GuardedBandGapService(
        model_dir,
        expected_model_sha256="0" * 64,
        model_invoker=invoker,
    )
    mismatch_result = mismatch.predict("SiO2")
    assert mismatch_result["status"] == "model_unavailable"
    assert mismatch_result["model_invoked"] is False
    assert mismatch_result["warning_codes"]
    assert "model_weight_hash_mismatch" in mismatch_result["warning_codes"]
    assert mismatch.inference_call_count == 0
    assert calls["count"] == 0


def test_normal_guarded_prediction_preserves_trace_and_scientific_boundary(
    tmp_path: Path,
) -> None:
    model_dir, expected_hash = _fixture_model(tmp_path)

    def invoker(formula: str) -> dict:
        assert formula == "SiO2"
        return {
            "status": "ok",
            "value": 3.1415926,
            "unit": "eV",
            "model": "fixture-rf",
            "source": "local_model:band_gap_rf.pkl",
        }

    service = GuardedBandGapService(
        model_dir,
        expected_model_sha256=expected_hash,
        model_invoker=invoker,
    )
    result = service.predict("SiO2", trace_id="trace-wp10-10-test")

    assert result["status"] == "prediction_available"
    assert result["ok"] is True
    assert result["prediction"] == pytest.approx(3.141593, abs=1e-6)
    assert result["model_weight_hash"] == expected_hash
    assert result["feature_schema_version"] == FEATURE_SCHEMA_VERSION
    assert result["input_fingerprint"]
    assert result["applicability_status"] == "accepted"
    assert result["trace_id"] == "trace-wp10-10-test"
    assert result["model_invoked"] is True
    assert result["inference_call_count"] == 1
    assert result["uncertainty"] is None
    assert result["uncertainty_status"] == "unavailable"
    assert result["independent_validation"] is False
    assert result["scientific_validity_verified"] is False
    assert "historical_rf_baseline_only" in result["warning_codes"]
    assert result["evidence_refs"]


def test_model_exception_returns_prediction_failed_without_fallback(
    tmp_path: Path,
) -> None:
    model_dir, expected_hash = _fixture_model(tmp_path)

    def failing(_: str) -> dict:
        raise RuntimeError("fixture inference failure")

    service = GuardedBandGapService(
        model_dir,
        expected_model_sha256=expected_hash,
        model_invoker=failing,
    )
    result = service.predict("SiO2")
    assert result["status"] == "prediction_failed"
    assert result["prediction"] is None
    assert result["model_invoked"] is True
    assert result["model_inference_attempted"] is True
    assert result["inference_call_count"] == 1
    assert result["scientific_validity_verified"] is False
    assert any("inference_exception" in value for value in result["warning_codes"])


def test_mcp_agent_statuses_are_explicit_and_do_not_claim_scientific_validation() -> None:
    from mcp_servers.property import predict_property

    supported = predict_property(
        "SiO2",
        target="band_gap",
        trace_id="trace-wp10-10-mcp-ok",
    )
    unsupported = predict_property("Ac2O3", target="band_gap")
    missing = predict_property("Ne", target="band_gap")

    assert supported["status"] == "ok"
    assert supported["prediction_status"] == "prediction_available"
    assert supported["applicability_status"] == "accepted"
    assert supported["scientific_validity_verified"] is False
    assert unsupported["status"] == "unsupported_input"
    assert missing["status"] == "missing_feature"

    ok_envelope = normalize_tool_result("predict_property_tool", supported)
    unsupported_envelope = normalize_tool_result(
        "predict_property_tool", unsupported
    )
    review_envelope = normalize_tool_result("predict_property_tool", missing)

    assert ok_envelope.status == "ok"
    assert ok_envelope.result["prediction_status"] == "prediction_available"
    assert ok_envelope.result["scientific_validity_verified"] is False
    assert unsupported_envelope.status == "error"
    assert unsupported_envelope.error is not None
    assert unsupported_envelope.error.code == "unsupported_input"
    assert review_envelope.status == "needs_review"
    assert review_envelope.review_required is True


def test_mcp_check_only_validates_custom_and_default_model_assets(
    tmp_path: Path,
) -> None:
    from mcp_servers.property import predict_property

    default_path_check = predict_property(
        "SiO2",
        target="band_gap",
        model_path="",
        check_only=True,
    )
    missing_custom = predict_property(
        "SiO2",
        target="band_gap",
        model_path=str(tmp_path / "missing-model-dir"),
        check_only=True,
    )
    rejected_custom = predict_property(
        "Ac2O3",
        target="band_gap",
        model_path=str(tmp_path / "missing-model-dir"),
        check_only=True,
    )

    assert default_path_check["status"] == "accepted"
    assert default_path_check["compatibility_status"] == "ok"
    assert default_path_check["model_asset"]["ok"] is True
    assert missing_custom["status"] == "model_unavailable"
    assert missing_custom["compatibility_status"] == "model_unavailable"
    assert missing_custom["model_call_permitted"] is False
    assert missing_custom["model_hash_pinned"] is False
    assert rejected_custom["status"] == "unsupported_input"
    assert rejected_custom["compatibility_status"] == "unsupported_input"
    assert rejected_custom["model_call_permitted"] is False


def test_historical_rf_feature_and_model_fingerprints_are_unchanged() -> None:
    assert _sha256(ROOT / "models/band_gap_rf.pkl") == (
        "f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e"
    )
    assert _sha256(ROOT / "models/band_gap_meta.json") == (
        "fe6f824454d8ab33941cb87e75f6accede96f29f238bf08c5a8bd49284a2c907"
    )
    assert _sha256(ROOT / "agent/featurize.py") == (
        "d1e1b871b237e84736d1531bad3edfe0978468d7a500a92f594a429b6c29a946"
    )
    assert _sha256(ROOT / "model_services/bandgap.py") == (
        "f204b83c6e81d95ab390aca4e9b49e8809a3d8c3703ddf4b5e8a4b6763b49430"
    )


def test_structure_coordinate_fingerprint_is_order_independent_and_exact() -> None:
    structure = {
        "lattice": {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "pbc": [True] * 3},
        "sites": [
            {
                "species": [{"element": "Si", "oxidation_state": None, "occu": 1.0}],
                "abc": [0.0, 0.0, 0.0],
            },
            {
                "species": [{"element": "O", "oxidation_state": None, "occu": 1.0}],
                "abc": [0.25, 0.25, 0.25],
            },
        ],
    }
    reordered = {**structure, "sites": list(reversed(structure["sites"]))}
    changed = {
        **structure,
        "sites": [
            structure["sites"][0],
            {
                **structure["sites"][1],
                "abc": [0.250001, 0.25, 0.25],
            },
        ],
    }
    assert _structure_fingerprint(structure) == _structure_fingerprint(reordered)
    assert _structure_fingerprint(structure) != _structure_fingerprint(changed)


def _latest_audit_dir() -> Path:
    candidates = sorted(
        (
            path
            for path in (ROOT / "docs/audit").glob(
                "wp10_10_bandgap_dual_route_*"
            )
            if path.is_dir()
        ),
        key=lambda path: path.stat().st_mtime,
    )
    assert candidates, "WP10.10 audit artifacts have not been generated"
    return candidates[-1]


def test_generated_wp10_10_artifacts_and_candidate_gates() -> None:
    audit_dir = _latest_audit_dir()
    assert {path.name for path in audit_dir.iterdir()} >= {
        *FINAL_ARTIFACT_FILES,
        "WP10_10_ARTIFACT_MANIFEST.json",
        "SHA256SUMS",
    }
    verification = verify_wp10_10_audit(ROOT, audit_dir)
    assert verification["verified"] is True
    assert verification["errors"] == []
    assert verification["training_authorized"] is False
    assert verification["training_readiness_state"] == "training_blocked"
    assert verification["structure_model_state"] == "structure_model_blocked"
    assert verification["verified_structure_pairing_count"] == 0
    assert verification["candidate_training_record_count"] == 0
    assert verification["release_ready"] is False

    candidate_schema = json.loads(
        (audit_dir / "WP10_10_7_STRUCTURE_CANDIDATE_SCHEMA.json").read_text(
            encoding="utf-8"
        )
    )
    assert candidate_schema["verified_count"] == 0
    assert candidate_schema["candidate_count"] == 13190
    assert candidate_schema["ambiguous_count"] == 3777
    assert candidate_schema["unmatched_count"] == 106
    assert candidate_schema["first_candidate_auto_selection_allowed"] is False
    assert sum(
        candidate_schema[key]
        for key in (
            "verified_count",
            "candidate_count",
            "ambiguous_count",
            "unmatched_count",
            "rejected_count",
        )
    ) == 17073

    dataset = json.loads(
        (audit_dir / "WP10_10_9_CANDIDATE_DATASET_MANIFEST.json").read_text(
            encoding="utf-8"
        )
    )
    assert dataset["input_label_record_count"] == 17073
    assert dataset["candidate_training_record_count"] == 0
    assert dataset["formal_dataset_created"] is False
    assert dataset["jarvis_record_count_retained_separately"] == 75993

    independent = json.loads(
        (
            audit_dir / "WP10_10_10_INDEPENDENT_EVALUATION_DESIGN.json"
        ).read_text(encoding="utf-8")
    )
    assert independent["status"] == "blocked"
    assert independent["independent_evaluation_ready"] is False

    with (audit_dir / "WP10_10_7_STRUCTURE_CANDIDATE_CATALOG.jsonl").open(
        encoding="utf-8"
    ) as handle:
        assert sum(1 for _ in handle) == 28013
    with (audit_dir / "WP10_10_7_STRUCTURE_LINK_MANIFEST.jsonl").open(
        encoding="utf-8"
    ) as handle:
        assert sum(1 for _ in handle) == 17073


def test_wp10_10_artifact_verifier_detects_tampering(tmp_path: Path) -> None:
    source = _latest_audit_dir()
    copied = tmp_path / "wp10_10_copy"
    shutil.copytree(source, copied)
    target = copied / "WP10_10_6_STRUCTURE_SOURCE_AUDIT.json"
    target.write_text(
        target.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    verification = verify_wp10_10_audit(ROOT, copied)
    assert verification["verified"] is False
    assert any("sha256 mismatch" in error for error in verification["errors"])


def test_wp10_9_and_historical_feature_contract_remain_verified() -> None:
    verification = verify_wp10_9_audit(ROOT, WP10_9_DIR)
    assert verification["verified"] is True
    assert verification["training_authorized"] is False
    assert verification["release_ready"] is False
