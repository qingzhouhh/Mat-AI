from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.round2_validation import (
    assign_grouped_folds,
    attribute_count_error,
    build_breakdowns,
    build_batch_manifest,
    classify_count_error,
    count_evidence_map,
    curve_horizontal_span_fraction,
    filter_short_span_curves,
    normalized_axis_annotation,
    normalized_ground_truth_points,
    overcount_evidence_sources,
    require_round2_split,
    summarize_round2_records,
)


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "run_matcurvs_round2_baseline.py"
SPAN_SCRIPT = ROOT / "scripts" / "evaluate_matcurvs_round2_span_filter.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_matcurvs_round2_baseline",
        RUNNER,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_span_script():
    spec = importlib.util.spec_from_file_location(
        "evaluate_matcurvs_round2_span_filter",
        SPAN_SCRIPT,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_round2_rejects_holdout_and_aliases_validation() -> None:
    assert require_round2_split("validation") == "val"
    with pytest.raises(ModelOptimizationError) as caught:
        require_round2_split("holdout")
    assert caught.value.code == "round2_holdout_or_unknown_split_rejected"


def test_grouped_folds_keep_papers_together_and_are_deterministic() -> None:
    rows = [
        {"sample_id": f"a_{index}", "paper_id": f"paper_{index % 5}"}
        for index in range(17)
    ]
    first = assign_grouped_folds(rows, n_folds=5, group_key="paper_id")
    second = assign_grouped_folds(rows, n_folds=5, group_key="paper_id")
    assert first == second
    assigned = {
        row["paper_id"]: first["group_to_fold"][row["paper_id"]]
        for row in rows
    }
    for paper_id in {row["paper_id"] for row in rows}:
        assert sum(
            row["paper_id"] == paper_id for row in rows
        ) == 3 + (int(paper_id.rsplit("_", 1)[-1]) < 2)
        assert assigned[paper_id] in range(5)
    assert sum(item["samples"] for item in first["fold_counts"]) == len(rows)
    assert len({item["groups"] for item in first["fold_counts"]}) == 1


def test_normalized_annotation_reads_curves_and_axis() -> None:
    annotation = {
        "curves": [
            {
                "pixel_points": [
                    [1.0, 2.0],
                    [3.0, 4.0],
                    [5.0, 6.0],
                ]
            }
        ],
        "axis": {
            "x_axis_line": [0.0, 10.0, 20.0, 10.0],
            "x_ticks": [[0.0, [0.0, 10.0]], [1.0, [20.0, 10.0]]],
        },
    }
    assert normalized_ground_truth_points(annotation) == [
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    ]
    adapted = normalized_axis_annotation(annotation)
    assert adapted["axis_detection"]["x_axis_line"] == [0.0, 10.0, 20.0, 10.0]


def test_count_error_attribution_uses_auditable_evidence() -> None:
    resolution = {
        "count": 4,
        "selected_count": 4,
        "source": "independent_lite_tracks",
        "auto_k_arbiter": {
            "selected": 4,
            "evidence": [
                {"source": "independent_lite_tracks", "count": 4},
                {"source": "legend_ocr", "count": 5},
                {"source": "cv_hue", "count": 5},
            ],
        },
    }
    assert count_evidence_map(resolution) == {
        "independent_lite_tracks": 4,
        "legend_ocr": 5,
        "cv_hue": 5,
    }
    assert overcount_evidence_sources(truth=1, count_resolution=resolution) == [
        "cv_hue",
        "independent_lite_tracks",
        "legend_ocr",
    ]
    assert attribute_count_error(
        truth=5,
        final_count=4,
        count_resolution=resolution,
    ) == "independent_primary_ignored_consensus"
    assert attribute_count_error(
        truth=5,
        final_count=4,
        count_resolution={**resolution, "count": 5, "selected_count": 5},
    ) == "downstream_tracking_changed_selected_count"


def test_summary_separates_count_error_from_structure_and_execution_error() -> None:
    records = [
        {
            "n_gt": 2,
            "n_pred": 2,
            "execution_error": False,
            "matched_ious": [0.8, 0.6],
            "matched_counts": {"lr05": 2, "lr06": 1, "lr07": 0},
            "panel_lr": {"lr05": 1.0, "lr06": 0.5, "lr07": 0.0},
            "mean_matched_iou": 0.7,
            "latency_seconds": 1.0,
            "count_resolution_source": "independent_lite_tracks",
            "count_error_root_cause": "no_count_error",
        },
        {
            "n_gt": 1,
            "n_pred": 2,
            "execution_error": False,
            "matched_ious": [0.1, 0.0],
            "matched_counts": {"lr05": 0, "lr06": 0, "lr07": 0},
            "panel_lr": {"lr05": 0.0, "lr06": 0.0, "lr07": 0.0},
            "mean_matched_iou": 0.05,
            "latency_seconds": 3.0,
            "count_resolution_source": "independent_lite_tracks",
            "count_error_root_cause": "independent_primary_ignored_consensus",
        },
        {
            "n_gt": 1,
            "n_pred": 0,
            "execution_error": True,
            "matched_ious": [],
            "matched_counts": {"lr05": 0, "lr06": 0, "lr07": 0},
            "panel_lr": {"lr05": 0.0, "lr06": 0.0, "lr07": 0.0},
            "mean_matched_iou": 0.0,
            "latency_seconds": 2.0,
            "count_resolution_source": "unknown",
            "count_error_root_cause": "execution_error",
        },
    ]
    summary = summarize_round2_records(records)
    assert summary["exact_k_rate"] == 1 / 3
    assert summary["mean_abs_error"] == 2 / 3
    assert summary["over_prediction_rate"] == 1 / 3
    assert summary["under_prediction_rate"] == 0.0
    assert summary["execution_error_rate"] == 1 / 3
    assert summary["panel_lr05"] == 1 / 3
    assert summary["zero_match_panels"] == 2
    assert summary["full_match_panels"] == 1
    breakdown = build_breakdowns(records)
    assert breakdown["by_count_direction"]["over"]["panels"] == 1
    assert breakdown["by_count_direction"]["execution_error"]["panels"] == 1


def test_batch_manifest_marks_holdout_unused_and_assigns_train_folds() -> None:
    batch = build_batch_manifest(
        dataset_id="matcurvs_l1",
        dataset_version="stage4-v1",
        dataset_digest="a" * 64,
        sample_manifest_sha256="b" * 64,
        usage_snapshot_digest="c" * 64,
        split="train",
        rows=[
            {
                "sample_id": f"s{index}",
                "paper_id": f"p{index % 5}",
                "annotation_curve_count": 1,
                "difficulty_tags": [],
                "image_sha256": "d" * 64,
                "normalized_annotation_sha256": "e" * 64,
            }
            for index in range(10)
        ],
        excluded=[],
    )
    assert batch["holdout_used"] is False
    assert batch["grouped_cv"]["n_folds"] == 5
    assert batch["panel_count"] == 10
    assert all(panel["cv_fold"] in range(5) for panel in batch["panels"])


def test_round2_cli_rejects_holdout_before_loading_models(tmp_path, capsys) -> None:
    runner = _load_runner()
    import sys

    old_argv = sys.argv
    try:
        sys.argv = [
            str(RUNNER),
            "--split",
            "holdout",
            "--output-dir",
            str(tmp_path),
        ]
        with pytest.raises(SystemExit) as caught:
            runner.main()
        assert caught.value.code == 2
    finally:
        sys.argv = old_argv
    captured = capsys.readouterr()
    assert "invalid choice: 'holdout'" in captured.err


def test_classification_handles_missing_and_exact() -> None:
    assert classify_count_error(2, 2) == "exact"
    assert classify_count_error(2, 3) == "over"
    assert classify_count_error(2, 1) == "under"
    assert classify_count_error(None, 1) == "missing"
    assert classify_count_error(2, None, execution_error=True) == "execution_error"


def test_horizontal_span_filter_removes_only_short_fragments() -> None:
    wide = {
        "pixel_points": [[0.0, 20.0], [50.0, 25.0], [100.0, 20.0]],
    }
    short = {
        "pixel_points": [[70.0, 30.0], [85.0, 32.0], [100.0, 30.0]],
    }
    assert curve_horizontal_span_fraction(wide, plot_width=100.0) == 1.0
    assert curve_horizontal_span_fraction(short, plot_width=100.0) == 0.3

    filtered = filter_short_span_curves(
        [wide, short],
        plot_width=100.0,
        min_span_fraction=0.45,
    )

    assert filtered["curves"] == [wide]
    assert filtered["rejected"] == [{
        "reason": "short_horizontal_span",
        "curve_index": 1,
        "span_fraction": 0.3,
        "min_span_fraction": 0.45,
    }]
    assert filtered["policy"]["kept_count"] == 1
    assert filtered["policy"]["rejected_count"] == 1


def test_horizontal_span_filter_preserves_unknown_and_never_empties_result() -> None:
    unknown = {"pixel_points": [[1.0, 2.0]]}
    short_a = {"pixel_points": [[0.0, 0.0], [20.0, 1.0]]}
    short_b = {"pixel_points": [[0.0, 0.0], [30.0, 1.0]]}

    unknown_result = filter_short_span_curves(
        [unknown, short_a],
        plot_width=100.0,
        min_span_fraction=0.45,
    )
    assert unknown_result["curves"] == [unknown]
    assert unknown_result["policy"]["preserved_unknown_geometry"] == 1

    all_short = filter_short_span_curves(
        [short_a, short_b],
        plot_width=100.0,
        min_span_fraction=0.45,
    )
    assert all_short["curves"] == [short_b]
    assert len(all_short["rejected"]) == 1

    single = filter_short_span_curves(
        [short_a],
        plot_width=100.0,
        min_span_fraction=0.45,
    )
    assert single["curves"] == [short_a]
    assert single["rejected"] == []


def test_span_filter_script_reads_thresholds_and_normalized_plot_area() -> None:
    script = _load_span_script()
    assert script._parse_thresholds("0.30,0.45,0.60", 0.45) == [
        0.30,
        0.45,
        0.60,
    ]
    with pytest.raises(ValueError):
        script._parse_thresholds("0.30,1.2", 0.45)
    assert script._parse_plot_width(
        [0.1, 0.1, 0.9, 0.9],
        image_width=500,
        image_height=400,
    ) == pytest.approx(400.0)
    assert script._parse_plot_width(
        [50, 20, 450, 320],
        image_width=500,
        image_height=400,
    ) == pytest.approx(400.0)
