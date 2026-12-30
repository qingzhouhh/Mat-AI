from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from model_services.bandgap import (
    BandGapService,
    evaluate_bandgap_model,
    train_bandgap_candidate,
)
from model_services.common import sha256_file
from model_services.stage10_material import run_stage10_material_acceptance


ROOT = Path(__file__).resolve().parents[2]
TRAIN_FORMULAS = [
    "Li",
    "O",
    "Si",
    "Na",
    "C",
    "Al",
    "Fe",
    "Cu",
    "TiO2",
    "SiO2",
]
TRAIN_TARGETS = [0.0, 0.8, 1.1, 0.0, 0.1, 1.6, 0.2, 0.0, 2.5, 2.7]
TEST_FORMULAS = ["MgO", "CaO", "Al2O3", "GaN"]
TEST_TARGETS = [2.0, 2.3, 3.0, 1.8]


def _write_split(
    path: Path,
    formulas: list[str],
    targets: list[float],
) -> None:
    pl = pytest.importorskip("polars")
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([{
        "prompt": "stage10 fixture",
        "formula": str(formulas),
        "completion": str(targets),
        "mpid": str([f"mp-fixture-{index}" for index in range(len(formulas))]),
    }]).write_parquet(path)


def _synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    datasets = root / "data/datasets"
    _write_split(datasets / "bandgap_train.parquet", TRAIN_FORMULAS, TRAIN_TARGETS)
    _write_split(datasets / "bandgap_test.parquet", TEST_FORMULAS, TEST_TARGETS)
    report_path = root / "data/reports/stage10/task_coverage.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "schema_version": "fixture-task-coverage",
                "tasks": {
                    "foreground": {"status": "verified"},
                    "embedding_centerline": {"status": "needs_review"},
                    "evidence_fusion": {"status": "requires_live_dataset"},
                    "legend_binding": {"status": "requires_live_dataset"},
                },
            }
        ),
        encoding="utf-8",
    )
    return root


def test_bandgap_candidate_training_is_isolated_and_evaluable(tmp_path: Path) -> None:
    root = _synthetic_root(tmp_path)
    production_dir = root / "models"
    production_dir.mkdir(parents=True)
    sentinel_model = production_dir / "band_gap_rf.pkl"
    sentinel_meta = production_dir / "band_gap_meta.json"
    sentinel_model.write_bytes(b"production-model-sentinel")
    sentinel_meta.write_text('{"sentinel": true}', encoding="utf-8")
    before_model = sha256_file(sentinel_model)
    before_meta = sha256_file(sentinel_meta)

    candidate_dir = tmp_path / "candidate"
    report = train_bandgap_candidate(root, candidate_dir)

    assert report["status"] == "trained"
    assert report["ok"] is True
    assert report["production_weights_modified"] is False
    assert report["train_samples"] == len(TRAIN_FORMULAS)
    assert report["test_samples"] == len(TEST_FORMULAS)
    assert len(report["prediction_vector_sha256"]) == 64
    assert sha256_file(sentinel_model) == before_model
    assert sha256_file(sentinel_meta) == before_meta
    assert str(tmp_path) not in json.dumps(report, ensure_ascii=False)
    assert (candidate_dir / "band_gap_rf.pkl").is_file()
    assert (candidate_dir / "band_gap_meta.json").is_file()

    evaluation = evaluate_bandgap_model(root, model_dir=candidate_dir)
    assert evaluation["status"] == "verified"
    assert evaluation["ok"] is True
    assert evaluation["model"]["sha256"] == report["files"]["model_sha256"]
    assert evaluation["dataset"]["expanded_count"] == len(TEST_FORMULAS)
    assert evaluation["dataset"]["role"] == "existing_independent_test_split"
    assert evaluation["dataset"]["is_new_holdout"] is False
    assert evaluation["license_status"] == "review_required"
    assert evaluation["uncertainty_status"] == "unavailable"
    assert {"r2", "mae", "rmse", "bias"} <= set(evaluation["metrics"])


def test_stage10_material_acceptance_reproduces_without_promotion(
    tmp_path: Path,
) -> None:
    root = _synthetic_root(tmp_path)
    baseline = train_bandgap_candidate(root, root / "models")
    assert baseline["production_weights_modified"] is True
    production_model = root / "models/band_gap_rf.pkl"
    production_hash = sha256_file(production_model)
    output_dir = tmp_path / "reports"

    report = run_stage10_material_acceptance(
        root,
        output_dir=output_dir,
        verify_reproducible_training=True,
    )

    assert report["status"] == "verified_with_access_boundary"
    assert report["ok"] is True
    assert report["verified_material_task"] == "bandgap_prediction"
    assert report["stage10_fully_complete"] is False
    assert report["release_ready"] is False
    assert report["production_model_promoted"] is False
    assert report["production_weights_modified"] is False
    assert report["training_or_holdout_modified"] is False
    assert report["training_reproducibility"]["status"] == "verified"
    assert (
        report["training_reproducibility"][
            "prediction_vector_matches_production_model"
        ]
        is True
    )
    assert report["training_reproducibility"]["candidate_model_retained"] is False
    assert sha256_file(production_model) == production_hash
    assert (output_dir / "stage10_material_model_acceptance.json").is_file()
    assert (output_dir / "stage10_material_model_acceptance.md").is_file()

    matcurvs = report["matcurvs_task_gate"]
    assert matcurvs["status"] == "requires_live_dataset"
    assert matcurvs["blocked_tasks"] == [
        "embedding_centerline",
        "evidence_fusion",
        "legend_binding",
    ]
    assert matcurvs["counts"] == {
        "needs_review": 1,
        "requires_live_dataset": 2,
        "verified": 1,
    }


def test_stage10_material_acceptance_cli_can_skip_training(tmp_path: Path) -> None:
    root = _synthetic_root(tmp_path)
    train_bandgap_candidate(root, root / "models")
    output_dir = tmp_path / "cli-report"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_stage10_material_acceptance.py"),
            "--root",
            str(root),
            "--output-dir",
            str(output_dir),
            "--skip-reproducible-training",
            "--require-verified",
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["status"] == "verified_with_access_boundary"
    assert report["ok"] is True
    assert report["training_reproducibility"]["status"] == "not_run"
    assert report["training_reproducibility"]["reason"] == "skipped_by_operator"
    assert report["release_ready"] is False


def test_stage10_missing_or_invalid_bandgap_model_never_fabricates_result(
    tmp_path: Path,
) -> None:
    root = _synthetic_root(tmp_path)

    missing = evaluate_bandgap_model(root)
    assert missing["status"] == "requires_live_model"
    assert missing["ok"] is False
    assert missing["production_model_modified"] is False

    report = run_stage10_material_acceptance(
        root,
        output_dir=tmp_path / "missing-report",
        verify_reproducible_training=False,
    )
    assert report["status"] == "needs_review"
    assert report["ok"] is False
    assert report["verified_material_task"] is None
    assert report["release_ready"] is False

    model_dir = root / "models"
    model_dir.mkdir(parents=True)
    (model_dir / "band_gap_meta.json").write_text("{}", encoding="utf-8")
    (model_dir / "band_gap_rf.pkl").write_bytes(b"not-a-pickle")

    invalid = evaluate_bandgap_model(root)
    assert invalid["status"] == "needs_review"
    assert invalid["ok"] is False
    assert invalid["issues"][0]["code"] == "model_file_invalid"

    service = BandGapService(model_dir).predict("SiO2")
    assert service["status"] == "needs_review"
    assert service["ok"] is False
    assert service["prediction"] is None
    assert service["error_type"]


@pytest.mark.skipif(
    not all(
        path.is_file()
        for path in (
            ROOT / "models/band_gap_rf.pkl",
            ROOT / "models/band_gap_meta.json",
            ROOT / "data/datasets/bandgap_train.parquet",
            ROOT / "data/datasets/bandgap_test.parquet",
            ROOT / "data/reports/stage10/task_coverage.json",
        )
    ),
    reason="local BandGap assets and Stage 10 coverage report are not present",
)
def test_real_bandgap_assets_pass_material_capability_gate(tmp_path: Path) -> None:
    report = run_stage10_material_acceptance(
        ROOT,
        output_dir=tmp_path,
        verify_reproducible_training=False,
    )

    evaluation = report["independent_evaluation"]
    assert report["status"] == "verified_with_access_boundary"
    assert report["ok"] is True
    assert report["verified_material_task"] == "bandgap_prediction"
    assert report["stage10_fully_complete"] is False
    assert report["release_ready"] is False
    assert evaluation["status"] == "verified"
    assert evaluation["model"]["path"] == "models/band_gap_rf.pkl"
    assert len(evaluation["model"]["sha256"]) == 64
    assert evaluation["dataset"]["expanded_count"] > 0
    assert evaluation["license_status"] == "review_required"
    assert report["service_probe"]["status"] == "verified"
    assert report["matcurvs_task_gate"]["status"] == "requires_live_dataset"
    assert "ocr" in report["matcurvs_task_gate"]["blocked_tasks"]
