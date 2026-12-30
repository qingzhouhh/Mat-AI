from __future__ import annotations

import json
from pathlib import Path

import pytest

from model_services.active_learning import rank_review_queue
from model_services.bandgap import BandGapService, audit_bandgap_data
from model_services.mlip import MLIPService
from model_services.structure import CrystalStructureService


ROOT = Path(__file__).resolve().parents[2]


def test_stage12_bandgap_service_returns_explicit_provenance_and_uncertainty(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import mcp_servers.property as property_module

    (tmp_path / "band_gap_rf.pkl").write_bytes(b"fixture-model")
    (tmp_path / "band_gap_meta.json").write_text(
        json.dumps({"unit": "eV", "n_samples": 1}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        property_module,
        "predict_property",
        lambda formula, target="band_gap", model_path=None: {
            "status": "ok",
            "formula": formula,
            "target": target,
            "value": 3.125,
            "unit": "eV",
            "model": "fixture-rf",
            "source": "local_model:band_gap_rf.pkl",
            "test_r2": 0.6,
            "test_mae": 0.7,
            "caveat": "fixture caveat",
        },
    )
    result = BandGapService(tmp_path).predict("TiO2")
    assert result["status"] == "verified"
    assert result["prediction"] == 3.125
    assert result["unit"] == "eV"
    assert result["model_sha256"]
    assert result["input_hash"]
    assert result["uncertainty"] is None
    assert result["uncertainty_status"] == "unavailable"
    assert "不是实验测量值" in " ".join(result["limitations"])

    missing = BandGapService(tmp_path / "missing").predict("TiO2")
    assert missing["ok"] is False
    assert missing["prediction"] is None


def test_stage12_bandgap_data_audit_expands_lists_and_detects_overlap(
    tmp_path: Path,
) -> None:
    pl = pytest.importorskip("polars")
    datasets = tmp_path / "data/datasets"
    datasets.mkdir(parents=True)
    rows = [{
        "prompt": "fixture",
        "completion": str([1.1, 2.2]),
        "formula": str(["TiO2", "SiO2"]),
        "mpid": str([1, 2]),
    }]
    pl.DataFrame(rows).write_parquet(datasets / "bandgap_train.parquet")
    test_rows = [{
        "prompt": "fixture",
        "completion": str([1.5]),
        "formula": str(["SiO2"]),
        "mpid": str([2]),
    }]
    pl.DataFrame(test_rows).write_parquet(datasets / "bandgap_test.parquet")

    audit = audit_bandgap_data(tmp_path)
    assert audit["status"] == "verified"
    assert audit["train"]["expanded_count"] == 2
    assert audit["test"]["expanded_count"] == 1
    assert audit["split_overlap"]["mpid_count"] == 1
    assert audit["license_status"] == "review_required"


def test_stage12_crystal_structure_service_parses_real_cif() -> None:
    service = CrystalStructureService()
    result = service.analyze_file(
        ROOT / "data/structures/cif/si_diamond.cif",
        neighbor_cutoff_A=3.0,
    )
    assert result["status"] == "verified"
    assert result["ok"] is True
    structure = result["structure"]
    assert structure["formula"] == "Si"
    assert structure["atom_count"] == 8
    assert structure["periodic_boundary_conditions"] == [True, True, True]
    assert structure["symmetry"]["space_group_number"] == 227
    assert structure["neighbor_graph"]["directed_edge_count"] > 0
    assert structure["sites"]

    invalid = service.analyze_text("not a crystal file", structure_format="cif")
    assert invalid["status"] == "needs_review"
    assert invalid["ok"] is False
    assert "structure" not in invalid


def test_stage12_mlip_service_never_fabricates_live_prediction(
    tmp_path: Path,
) -> None:
    service = MLIPService(tmp_path)
    availability = service.availability()
    assert availability["status"] == "requires_live_model"
    assert availability["ok"] is False
    result = service.evaluate({"structure": {"formula": "Si"}})
    assert result["prediction"] is None
    assert result["status"] == "requires_live_model"

    invalid_output = service.validate_provider_output(
        {"energy": 1.0, "forces": [[0.0, 0.0]], "stress": [], "units": {}},
        atom_count=1,
    )
    assert invalid_output["status"] == "needs_review"
    assert invalid_output["prediction"] is None


def test_stage12_mlip_separates_weight_asset_from_live_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "models/mlip/mace-mp-0b3-medium.model"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fixture-weight")
    monkeypatch.setattr(
        "model_services.mlip.importlib.util.find_spec",
        lambda name: None,
    )

    service = MLIPService(tmp_path)
    availability = service.availability()
    assert availability["status"] == "requires_live_model"
    assert availability["ok"] is False
    assert availability["model_asset_present"] is True
    assert availability["runtime_dependency_available"] is False
    assert availability["live_inference_available"] is False
    assert "mace_dependency_missing" in availability["blocking_reasons"]
    assert "live_inference_adapter_not_implemented" in availability["blocking_reasons"]
    result = service.evaluate({"structure": {"formula": "Si"}})
    assert result["prediction"] is None
    assert result["review_required"] is True

    # Even when the dependency can be imported, this service has no live
    # adapter and must not report a prediction or claim runtime verification.
    monkeypatch.setattr(
        "model_services.mlip.importlib.util.find_spec",
        lambda name: object(),
    )
    still_contract_only = service.availability()
    assert still_contract_only["status"] == "requires_live_model"
    assert still_contract_only["runtime_dependency_available"] is True
    assert still_contract_only["live_inference_available"] is False
    assert "live_inference_adapter_not_implemented" in still_contract_only[
        "blocking_reasons"
    ]


def test_stage12_active_learning_only_builds_human_review_queue() -> None:
    result = rank_review_queue([
        {"candidate_id": "a", "uncertainty": 0.8, "ood_score": 0.2},
        {"candidate_id": "b", "uncertainty": 0.3, "ood_score": 0.9},
        {"candidate_id": "missing"},
        {"candidate_id": "invalid", "uncertainty": 1.5},
    ])
    assert result["status"] == "contract_verified"
    assert result["ranked_count"] == 2
    assert result["unranked_count"] == 2
    assert result["training_ingestion_allowed"] is False
    assert result["human_review_required"] is True
    assert result["weights"]["calibrated"] is False
    assert all(
        item["training_ingestion_allowed"] is False
        for item in result["review_queue"]
    )
    assert {item["candidate_id"] for item in result["issues"]} >= {"invalid"}

    empty = rank_review_queue([])
    assert empty["status"] == "requires_live_dataset"
    assert empty["training_ingestion_allowed"] is False
