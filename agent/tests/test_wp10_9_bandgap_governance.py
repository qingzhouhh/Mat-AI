from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np

from agent.featurize import featurize, parse_formula
from matcurvs_patch.model_optimization.bandgap_data_governance import (
    NOBLE_GAS_MISSING_EN,
    REQUIRED_ARTIFACT_FILES,
    assign_chemical_system_groups,
    build_element_support_schema,
    build_wp10_9_1,
    governed_feature_result,
    verify_wp10_9_audit,
)


ROOT = Path(__file__).resolve().parents[2]


def _sample(
    split: str,
    index: int,
    formula: str,
    target: float,
) -> dict:
    return {
        "sample_id": f"{split}:{index}",
        "source_split": split,
        "row_index": index,
        "item_index": 0,
        "formula": formula,
        "target_ev": target,
        "mpid": str(index),
        "legacy_mpid_namespace": "numeric_legacy",
        "chemical_system": "-".join(sorted(parse_formula(formula))),
        "declared_range_ev": [0.0, 8.0],
        "row_prompt_declares_0_to_8": True,
        "read_only": True,
    }


def test_governed_feature_mode_preserves_supported_rows_and_fails_closed() -> None:
    governed = governed_feature_result("TiO2")
    assert governed["status"] == "complete"
    assert np.array_equal(np.asarray(governed["vector"]), featurize("TiO2"))

    unsupported = governed_feature_result("Ac2O3")
    assert unsupported["status"] == "unsupported"
    assert unsupported["vector"] is None
    assert unsupported["unsupported_elements"] == ["Ac"]

    noble_gas = governed_feature_result("Ne")
    assert noble_gas["status"] == "not_applicable"
    assert noble_gas["vector"] is None
    assert noble_gas["legacy_default_used"] is False


def test_element_support_schema_exposes_all_states() -> None:
    schema = build_element_support_schema()
    by_symbol = {item["symbol"]: item for item in schema["elements"]}
    assert schema["element_count"] == 118
    assert set(schema["allowed_statuses"]) == {
        "supported", "unsupported", "missing", "not_applicable"
    }
    assert by_symbol["Ac"]["support_status"] == "unsupported"
    assert by_symbol["Ne"]["properties"]["electronegativity"]["status"] == "not_applicable"
    assert by_symbol["O"]["properties"]["atomic_radius"]["status"] == "missing"
    assert by_symbol["Kr"]["properties"]["electronegativity"]["status"] == "supported"
    assert NOBLE_GAS_MISSING_EN == {"He", "Ne", "Ar"}


def test_label_audit_retains_original_values_and_creates_review_queue() -> None:
    train = [
        _sample("train", 1, "H2O", 2.0),
        _sample("train", 2, "Ac2O3", 3.0),
        _sample("train", 3, "Cl2", 9.0),
        _sample("train", 4, "Cl2", 2.0),
    ]
    test = [_sample("historical_test", 10, "MgO", 4.0)]
    splits = {
        "train": {"samples": train, "sha256": "train-sha"},
        "historical_test": {"samples": test, "sha256": "test-sha"},
    }
    original = [(row["formula"], row["target_ev"]) for row in train + test]
    result = build_wp10_9_1(splits)
    queue = result["label_review_queue"]
    assert queue["record_count"] == 2
    assert {row["sample_id"] for row in queue["records"]} == {
        "train:3", "train:4"
    }
    assert all(row["review_status"] == "needs_review" for row in queue["records"])
    assert any(
        row["anomaly_reason"] == "above_prompt_declared_maximum_8_ev"
        for row in queue["records"]
    )
    assert result["label_audit"]["boundary"]["labels_clipped"] is False
    assert result["label_audit"]["boundary"]["labels_deleted"] is False
    assert [(row["formula"], row["target_ev"]) for row in train + test] == original


def test_group_assignment_is_reproducible_and_leakage_free() -> None:
    groups = [
        {"chemical_system": "Li-O", "sample_count": 5, "target_sum": 10.0},
        {"chemical_system": "Fe-O", "sample_count": 4, "target_sum": 7.0},
        {"chemical_system": "Si-O", "sample_count": 3, "target_sum": 4.0},
        {"chemical_system": "Na-Cl", "sample_count": 2, "target_sum": 6.0},
        {"chemical_system": "C-O", "sample_count": 1, "target_sum": 1.0},
    ]
    first = assign_chemical_system_groups(
        groups,
        ["train", "validation", "internal_test"],
        [0.6, 0.2, 0.2],
        seed=20261230,
        slot_prefix="unit",
    )
    second = assign_chemical_system_groups(
        groups,
        ["train", "validation", "internal_test"],
        [0.6, 0.2, 0.2],
        seed=20261230,
        slot_prefix="unit",
    )
    assert first == second
    assignment = first["assignment"]
    assert set(assignment) == {group["chemical_system"] for group in groups}
    assert sum(first["slot_counts"].values()) == sum(group["sample_count"] for group in groups)


def _latest_audit_dir() -> Path:
    candidates = sorted(
        (path for path in (ROOT / "docs/audit").glob("wp10_9_bandgap_data_governance_*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
    )
    assert candidates, "WP10.9 audit artifacts have not been generated"
    return candidates[-1]


def test_generated_wp10_9_artifacts_satisfy_acceptance_invariants() -> None:
    audit_dir = _latest_audit_dir()
    assert {path.name for path in audit_dir.iterdir()} >= {
        *REQUIRED_ARTIFACT_FILES, "ARTIFACT_MANIFEST.json", "SHA256SUMS"
    }
    verification = verify_wp10_9_audit(ROOT, audit_dir)
    assert verification["verified"] is True
    assert verification["errors"] == []
    assert verification["training_readiness_state"] == "training_blocked"
    assert verification["training_authorized"] is False
    assert verification["release_ready"] is False

    baseline = json.loads(
        (audit_dir / "WP10_9_0_HISTORICAL_BASELINE.json").read_text(encoding="utf-8")
    )
    assert baseline["reproduction_matches_declared"] is True
    assert baseline["historical_split"]["train_count"] == 13658
    assert baseline["historical_split"]["historical_test_count"] == 3415
    assert baseline["leakage"]["shared_chemical_system_count"] == 1025

    labels = json.loads(
        (audit_dir / "WP10_9_1_LABEL_AUDIT.json").read_text(encoding="utf-8")
    )
    assert labels["anomalies"]["above_8_ev_count"] == 15
    assert labels["review_status"] == "pending_human_review"

    split_metrics = json.loads(
        (audit_dir / "WP10_9_3_GROUP_METRICS.json").read_text(encoding="utf-8")
    )
    assert split_metrics["chemical_system_group_count"] == 10798
    assert all(
        item["no_overlap"] for item in split_metrics["overlap_checks"].values()
    )
    assert all(
        item["no_overlap"] for item in split_metrics["cv_overlap_checks"].values()
    )

    structure = json.loads(
        (audit_dir / "WP10_9_4_STRUCTURE_LABEL_AUDIT.json").read_text(encoding="utf-8")
    )
    assert structure["legacy_id_audit"]["exact_mp_prefixed_id_intersection_count"] == 0
    assert structure["pairing_summary"]["verified_structure_match_count"] == 0
    compatibility = json.loads(
        (audit_dir / "WP10_9_4_SOURCE_COMPATIBILITY.json").read_text(encoding="utf-8")
    )
    assert compatibility["jarvis_audit"]["row_count"] == 75993
    assert compatibility["jarvis_audit"]["direct_merge_allowed"] is False


def test_wp10_9_artifact_verifier_detects_tampering(tmp_path: Path) -> None:
    source = _latest_audit_dir()
    copied = tmp_path / "wp10_9_copy"
    shutil.copytree(source, copied)
    label_path = copied / "WP10_9_1_LABEL_AUDIT.json"
    label_path.write_text(
        label_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    verification = verify_wp10_9_audit(ROOT, copied)
    assert verification["verified"] is False
    assert any("sha256 mismatch" in error for error in verification["errors"])
