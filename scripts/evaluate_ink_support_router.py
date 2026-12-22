#!/usr/bin/env python3
"""Route candidates by measured agreement between overlays and source-chart ink."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


BASELINE_ORDER = ("plottracer", "axis_rescue", "adaptive")
THRESHOLDS = tuple(np.arange(0.0, 0.41, 0.01))


def _rows(path: Path, key: str = "results", run: int | None = None):
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get(key)
    if rows is None and run is not None:
        rows = payload["runs"][run]["results"]
    return {
        str(row["image_id"]): row
        for row in rows or []
        if row.get("image_id") and "lr05" in row and not row.get("error")
    }


def _manifest_rows(path: Path):
    return json.loads(path.read_text(encoding="utf-8")).get("rows", [])


def _ink_score(row: dict, candidate: str) -> dict:
    source = cv2.imread(row["source_crop_image"], cv2.IMREAD_COLOR)
    if source is None:
        raise FileNotFoundError(row["source_crop_image"])
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)[..., 1]
    ink = (gray < 150) | (saturation > 80)
    ink[:3] = False
    ink[-3:] = False
    ink[:, :3] = False
    ink[:, -3:] = False
    overlay = cv2.imread(
        row["candidate_overlay_crops"][candidate],
        cv2.IMREAD_COLOR,
    )
    if overlay is None:
        raise FileNotFoundError(
            row["candidate_overlay_crops"][candidate]
        )
    hsv = cv2.cvtColor(overlay, cv2.COLOR_BGR2HSV)
    predicted = (hsv[..., 1] > 120) & (hsv[..., 2] > 100)
    if not predicted.any() or not ink.any():
        return {
            "precision": 0.0,
            "recall": 0.0,
            "score": 0.0,
        }
    distance_to_ink = distance_transform_edt(~ink)
    distance_to_prediction = distance_transform_edt(~predicted)
    precision = float((distance_to_ink[predicted] <= 2.0).mean())
    recall = float((distance_to_prediction[ink] <= 2.0).mean())
    return {
        "precision": precision,
        "recall": recall,
        "score": precision * precision * recall,
    }


def _evidence_rows(manifests: list[Path]):
    output = {}
    for path in manifests:
        for row in _manifest_rows(path):
            image_id = str(row["image_id"])
            plottracer = _ink_score(row, "plottracer")
            instance = _ink_score(row, "instance")
            output[image_id] = {
                "manifest_row": row,
                "plottracer": plottracer,
                "instance": instance,
                "score_delta": instance["score"] - plottracer["score"],
            }
    return output


def _baseline(maps: dict, image_id: str):
    for role in BASELINE_ORDER:
        row = maps[role].get(image_id)
        if row is not None:
            return role, row
    return None, None


def _route(
    maps: dict,
    evidence: dict,
    threshold: float | None,
    min_instance_precision: float,
):
    rows = []
    counts = {role: 0 for role in (*BASELINE_ORDER, "instance")}
    for image_id in sorted({
        image_id
        for candidate in maps.values()
        for image_id in candidate
    }):
        role, baseline = _baseline(maps, image_id)
        if baseline is None:
            continue
        selected_role = role
        selected = baseline
        used_evidence = evidence.get(image_id)
        if (
            threshold is not None
            and used_evidence is not None
            and used_evidence["score_delta"] >= threshold
            and used_evidence["instance"]["precision"]
            >= min_instance_precision
        ):
            selected_role = "instance"
            selected = maps["instance"][image_id]
        counts[selected_role] += 1
        rows.append({
            "image_id": image_id,
            "baseline_candidate": role,
            "selected_candidate": selected_role,
            "n_gt": int(selected.get("n_gt", 0)),
            "lr05": float(selected.get("lr05", 0.0)),
            "lr06": float(selected.get("lr06", 0.0)),
            "lr07": float(selected.get("lr07", 0.0)),
            "evidence": (
                {
                    key: used_evidence[key]
                    for key in (
                        "plottracer",
                        "instance",
                        "score_delta",
                    )
                }
                if used_evidence is not None else None
            ),
        })
    curves = sum(row["n_gt"] for row in rows)
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("lr05", "lr06", "lr07")
    }
    metrics.update({"panels": len(rows), "curves": curves})
    for key in ("lr05", "lr06", "lr07"):
        metrics[f"curve_weighted_{key}"] = float(
            sum(row[key] * row["n_gt"] for row in rows)
            / max(1, curves)
        )
    return {
        "selected_counts": counts,
        "metrics": metrics,
        "rows": rows,
    }


def _select_threshold(
    validation_maps: dict,
    validation_evidence: dict,
    min_instance_precision: float,
):
    production = _route(
        validation_maps,
        validation_evidence,
        None,
        min_instance_precision,
    )
    sweep = {}
    for threshold in THRESHOLDS:
        route = _route(
            validation_maps,
            validation_evidence,
            float(threshold),
            min_instance_precision,
        )
        switches = [
            row for row in route["rows"]
            if row["selected_candidate"] == "instance"
        ]
        useful_switches = sum(
            validation_evidence[row["image_id"]]["manifest_row"].get(
                "evaluation_only", {}
            ).get("winner") == "instance"
            for row in switches
        )
        sweep[f"{threshold:.2f}"] = {
            "lr05": route["metrics"]["lr05"],
            "curve_weighted_lr05": route["metrics"][
                "curve_weighted_lr05"
            ],
            "instance_switches": len(switches),
            "useful_switches": useful_switches,
            "switch_precision": (
                useful_switches / len(switches) if switches else 0.0
            ),
        }
    best_lr = max(value["lr05"] for value in sweep.values())
    eligible = [
        (float(key), value) for key, value in sweep.items()
        if value["lr05"] >= best_lr - 1e-12
        and value["instance_switches"] > 0
    ]
    threshold = max(
        eligible,
        key=lambda item: (
            item[1]["switch_precision"],
            -item[0],
        ),
    )[0] if eligible else max(
        float(key) for key, value in sweep.items()
        if value["lr05"] >= best_lr - 1e-12
    )
    return threshold, {
        "production": production,
        "threshold_sweep": sweep,
        "best_lr05": best_lr,
        "selected_threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("train", "eval"):
        parser.add_argument(f"--{prefix}-plottracer", type=Path)
        parser.add_argument(f"--{prefix}-axis-rescue", type=Path)
        parser.add_argument(f"--{prefix}-adaptive", type=Path)
        parser.add_argument(f"--{prefix}-instance", type=Path, required=True)
    parser.add_argument(
        "--validation-manifest",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--eval-manifest",
        type=Path,
        action="append",
        required=True,
    )
    parser.add_argument("--min-instance-precision", type=float, default=0.45)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    def maps(prefix: str):
        return {
            "plottracer": (
                _rows(getattr(args, f"{prefix}_plottracer"))
                if getattr(args, f"{prefix}_plottracer") else {}
            ),
            "axis_rescue": (
                _rows(getattr(args, f"{prefix}_axis_rescue"))
                if getattr(args, f"{prefix}_axis_rescue") else {}
            ),
            "adaptive": (
                _rows(
                    getattr(args, f"{prefix}_adaptive"),
                    run=0,
                )
                if getattr(args, f"{prefix}_adaptive") else {}
            ),
            "instance": _rows(
                getattr(args, f"{prefix}_instance"),
                key="panel_rows",
            ),
        }

    train_maps = maps("train")
    eval_maps = maps("eval")
    validation_evidence = _evidence_rows([args.validation_manifest])
    threshold, validation = _select_threshold(
        train_maps,
        validation_evidence,
        args.min_instance_precision,
    )
    eval_evidence = _evidence_rows(args.eval_manifest)
    production = _route(
        eval_maps,
        eval_evidence,
        None,
        args.min_instance_precision,
    )
    router = _route(
        eval_maps,
        eval_evidence,
        threshold,
        args.min_instance_precision,
    )
    gains = {
        key: router["metrics"][key] - production["metrics"][key]
        for key in (
            "lr05",
            "lr06",
            "lr07",
            "curve_weighted_lr05",
            "curve_weighted_lr06",
            "curve_weighted_lr07",
        )
    }
    promoted = (
        gains["lr05"] > 0
        and gains["curve_weighted_lr05"] >= 0
    )
    output = {
        "strategy": "overlay ink precision^2 * recall",
        "min_instance_precision": args.min_instance_precision,
        "validation": validation,
        "production": production,
        "router": router,
        "gain_over_production": gains,
        "promotion_gate": {
            "passed": promoted,
            "requires_positive_panel_lr05": True,
            "requires_nonnegative_curve_weighted_lr05": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "selected_threshold": threshold,
        "validation_production": validation["production"]["metrics"],
        "validation_router": _route(
            train_maps,
            validation_evidence,
            threshold,
            args.min_instance_precision,
        )["metrics"],
        "production": production["metrics"],
        "production_counts": production["selected_counts"],
        "router": router["metrics"],
        "router_counts": router["selected_counts"],
        "gain_over_production": gains,
        "promotion_gate": output["promotion_gate"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
