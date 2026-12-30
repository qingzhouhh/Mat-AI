from __future__ import annotations

import json
from pathlib import Path

from scripts.analyze_matcurvs_error_propagation import build_report
from scripts.audit_stage9_12_status import _redact_local_paths


def _write_report(path: Path, run_id: str, results: list[dict]) -> None:
    path.write_text(
        json.dumps({"run_id": run_id, "results": results}),
        encoding="utf-8",
    )


def test_error_propagation_keeps_count_direction_and_route_gap(tmp_path: Path) -> None:
    oracle_path = tmp_path / "oracle.json"
    auto_path = tmp_path / "auto.json"
    _write_report(
        oracle_path,
        "oracle-test",
        [
            {
                "image_id": "panel-a",
                "n_gt": 1,
                "n_pred": 1,
                "lr05": 1.0,
                "matched_counts": {"lr05": 1},
                "mean_matched_iou": 0.8,
                "x_axis_calibrated": True,
                "y_axis_calibrated": False,
                "source": "matcurvs_lite",
                "latency_seconds": 1.0,
            },
            {
                "image_id": "panel-b",
                "n_gt": 2,
                "n_pred": 2,
                "lr05": 0.5,
                "matched_counts": {"lr05": 1},
                "mean_matched_iou": 0.5,
                "x_axis_calibrated": True,
                "y_axis_calibrated": False,
                "source": "plottracer",
                "latency_seconds": 2.0,
            },
        ],
    )
    _write_report(
        auto_path,
        "auto-test",
        [
            {
                "image_id": "panel-a",
                "auto_k_run": {
                    "n_gt": 1,
                    "n_pred": 1,
                    "lr05": 1.0,
                    "matched_counts": {"lr05": 1},
                    "mean_matched_iou": 0.8,
                    "source": "matcurvs_lite",
                    "latency_seconds": 1.0,
                },
            },
            {
                "image_id": "panel-b",
                "auto_k_run": {
                    "n_gt": 2,
                    "n_pred": 4,
                    "lr05": 0.0,
                    "matched_counts": {"lr05": 0},
                    "mean_matched_iou": 0.2,
                    "source": "plottracer",
                    "latency_seconds": 2.0,
                },
            },
        ],
    )

    report = build_report(oracle_path, auto_path)

    assert report["inputs"]["matched_panel_ids"] == 2
    assert report["auto_k"]["overall"]["exact_count_rate"] == 0.5
    assert report["auto_k"]["by_count_direction"]["over"]["panels"] == 1
    assert (
        report["error_propagation"]["panel_lr05_gap_exact_minus_wrong"]
        == 1.0
    )
    assert (
        report["error_propagation"][
            "route_panel_lr05_gap_lite_minus_plottracer"
        ]
        == 0.5
    )


def test_stage_audit_redacts_local_absolute_paths() -> None:
    value = {
        "detail": "/root/autodl-tmp/private/upload.pdf",
        "items": ["/tmp/work/output.json", "relative/path.json"],
    }

    redacted = _redact_local_paths(value)

    assert redacted["detail"] == "<local-path>"
    assert redacted["items"] == ["<local-path>", "relative/path.json"]
