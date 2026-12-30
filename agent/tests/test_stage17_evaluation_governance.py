from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

from matcurvs_patch.model_optimization.stage17_acceptance import (
    build_ablation_audit,
    build_badcase_report,
    build_starrydata_candidate_set,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_gzip_csv(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write(text)


def test_badcase_report_classifies_count_iou_and_execution_failures(tmp_path: Path) -> None:
    round2 = tmp_path / "data" / "reports" / "matcurvs_round2"
    baseline_report = round2 / "baseline_val_v1" / "round2_val_baseline.json"
    baseline_samples = round2 / "baseline_val_v1" / "round2_val_samples.jsonl"
    candidate_report = (
        round2 / "integrated_span_filter_val_v3" / "round2_val_baseline.json"
    )
    candidate_samples = (
        round2 / "integrated_span_filter_val_v3" / "round2_val_samples.jsonl"
    )
    _write_json(baseline_report, {"metrics": {"panels": 2}})
    _write_json(candidate_report, {"metrics": {"panels": 2}})
    rows = [
        {
            "sample_id": "over-case",
            "paper_id": "paper-a",
            "n_gt": 2,
            "n_pred": 3,
            "execution_error": False,
            "mean_matched_iou": 0.7,
            "review_required": False,
            "selected_count": 3,
            "count_resolution_source": "independent_lite_tracks",
            "count_error_root_cause": "all_count_evidence_wrong",
            "matched_ious": [0.7, 0.7],
            "panel_lr": {"lr05": 1.0, "lr06": 0.0, "lr07": 0.0},
            "matched_counts": {"lr05": 2, "lr06": 0, "lr07": 0},
            "latency_seconds": 1.0,
            "difficulty_tags": ["crowded"],
        },
        {
            "sample_id": "error-case",
            "paper_id": "paper-b",
            "n_gt": 1,
            "n_pred": 0,
            "execution_error": True,
            "mean_matched_iou": 0.0,
            "review_required": True,
            "matched_ious": [],
            "panel_lr": {"lr05": 0.0, "lr06": 0.0, "lr07": 0.0},
            "matched_counts": {"lr05": 0, "lr06": 0, "lr07": 0},
            "latency_seconds": 2.0,
            "degradation_reasons": ["timeout"],
        },
    ]
    _write_jsonl(baseline_samples, rows)
    _write_jsonl(candidate_samples, rows)

    report = build_badcase_report(tmp_path)

    assert report["holdout_used"] is False
    run = report["runs"]["baseline_validation"]
    assert run["record_count"] == 2
    assert run["badcase_count"] == 2
    assert run["category_counts"]["overcount"] == 1
    assert run["category_counts"]["execution_error"] == 1
    assert run["category_counts"]["degradation_recorded"] == 1
    assert {row["severity"] for row in run["badcases"]} == {"high", "medium"}


def test_starrydata2_candidate_set_is_group_isolated_and_not_image_ready(
    tmp_path: Path,
) -> None:
    directory = (
        tmp_path
        / "data"
        / "external"
        / "staging"
        / "stage9_2_2"
        / "starrydata2"
        / "data-20261224"
        / "BatteryMaterials"
    )
    curves_path = directory / "BatteryMaterials_curves.csv.gz"
    papers_path = directory / "BatteryMaterials_papers.csv.gz"
    samples_path = directory / "BatteryMaterials_samples.csv.gz"
    _write_gzip_csv(
        papers_path,
        "SID,DOI\n1,10.1/a\n2,10.1/b\n",
    )
    _write_gzip_csv(
        samples_path,
        "sample_name,sample_id,composition,SID\nA,11,LiFePO4,1\nB,22,SiO2,2\n",
    )
    _write_gzip_csv(
        curves_path,
        "SID,DOI,composition,sample_id,figure_id,figure_name,prop_x,prop_y,unit_x,unit_y,x,y\n"
        '1,10.1/a,LiFePO4,11,101,charge,Capacity,Voltage,mAh/g,V,"[1,2,3]","[3.2,3.3,3.4]"\n'
        '2,10.1/b,SiO2,22,202,sweep,Wavenumber,Intensity,cm^-1,a.u.,"[400,500]","[2,3]"\n'
        '1,10.1/a,LiFePO4,11,101,short,Capacity,Voltage,mAh/g,V,"[1]","[3.2]"\n'
        '1,10.1/a,LiFePO4,99,101,missing,Capacity,Voltage,mAh/g,V,"[1,2]","[3,4]"\n',
    )
    derived = {}
    for key, path in (
        ("curves", curves_path),
        ("papers", papers_path),
        ("samples", samples_path),
    ):
        derived[key] = {
            "bytes": path.stat().st_size,
            "rows": 2,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    _write_json(
        directory / "staging_manifest.json",
        {
            "dataset_id": "starrydata2",
            "source_release": "data-20261224",
            "license": {"spdx": "CC-BY-4.0"},
            "exclusions": ["raw paper images"],
            "derived_files": derived,
        },
    )

    report = build_starrydata_candidate_set(tmp_path, max_candidates=10)

    assert report["source"]["all_files_verified"] is True
    assert report["candidate_set"]["selected_candidates"] == 2
    assert report["candidate_set"]["selected_paper_groups"] == 2
    assert report["candidate_set"]["image_level_evaluation_ready"] is False
    assert report["scan"]["fewer_than_two_points"] == 1
    assert report["scan"]["sample_row_missing"] == 1
    assert all(
        item["label_review_status"] == "pending"
        for item in report["candidate_set"]["candidates"]
    )


def test_ablation_audit_reads_existing_report_without_rerunning(tmp_path: Path) -> None:
    report_path = (
        tmp_path
        / "data"
        / "reports"
        / "matcurvs_round2"
        / "span_filter_scoped_candidate_v1"
        / "round2_span_filter_report.json"
    )
    _write_json(
        report_path,
        {
            "schema_version": "mat-ai/matcurvs-round2-span-candidate/v1",
            "holdout_used": False,
            "protocol": {"allowed_splits": ["train", "val"]},
            "baseline": {"train": {}, "validation": {}},
            "candidate": {"threshold": 0.45, "train": {}, "validation": {}},
        },
    )
    digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
    freeze = {
        "reference_reports": [{
            "name": "scoped_threshold_selection",
            "sha256": digest,
        }]
    }

    report = build_ablation_audit(tmp_path, freeze)

    assert report["existing_ablation"]["freeze_reference_matches"] is True
    assert report["existing_ablation"]["holdout_used"] is False
    assert report["existing_ablation"]["threshold"] == 0.45
    assert report["flags"] == {
        "new_training_started": False,
        "new_validation_run_started": False,
        "holdout_used": False,
    }
