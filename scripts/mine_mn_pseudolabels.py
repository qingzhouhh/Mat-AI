#!/usr/bin/env python3
"""Mine quality-gated pseudo trajectories from selected Mn PDFs."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mcp_servers.document_tool import process_pdf_document_figures  # noqa: E402


def _paper_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _curve_metrics(
    curves: list[dict],
    image_shape: tuple[int, ...],
) -> dict[str, float | int]:
    monotonic = []
    points_count = 0
    spans = []
    max_y_jump_ratio = 0.0
    max_abrupt_jump_count = 0
    max_path_ratio = 0.0
    min_curve_points = 10**9
    height, width = image_shape[:2]
    for curve in curves:
        points = np.asarray(curve.get("pixel_points", []), dtype=float)
        if len(points):
            points = points[
                np.isfinite(points).all(axis=1)
            ] if points.ndim == 2 else points[:0]
        points_count += len(points)
        min_curve_points = min(min_curve_points, len(points))
        if len(points) < 2:
            monotonic.append(0.0)
            continue
        dx_raw = np.diff(points[:, 0])
        dx = np.abs(dx_raw)
        dy = np.abs(np.diff(points[:, 1]))
        monotonic.append(float(np.mean(dx_raw >= -1e-9)))
        span = float(np.ptp(points[:, 0]))
        spans.append(span)
        max_y_jump_ratio = max(
            max_y_jump_ratio,
            float(dy.max() / max(1, height)),
        )
        max_abrupt_jump_count = max(
            max_abrupt_jump_count,
            int((dy > 0.15 * height).sum()),
        )
        max_path_ratio = max(
            max_path_ratio,
            float(np.hypot(dx, dy).sum() / max(1.0, span)),
        )
    return {
        "x_monotonic": float(np.mean(monotonic)) if monotonic else 0.0,
        "min_x_span": float(np.min(spans)) if spans else 0.0,
        "min_span_ratio": (
            float(np.min(spans) / max(1, width)) if spans else 0.0
        ),
        "points_count": points_count,
        "min_curve_points": (
            int(min_curve_points) if min_curve_points < 10**9 else 0
        ),
        "max_y_jump_ratio": max_y_jump_ratio,
        "max_abrupt_jump_count": max_abrupt_jump_count,
        "max_path_ratio": max_path_ratio,
    }


def _ink_ratio(image: cv2.typing.MatLike, curves: list[dict]) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]
    hits = []
    for curve in curves:
        for x, y in curve.get("pixel_points", []):
            if not np.isfinite(x) or not np.isfinite(y):
                continue
            xi = min(gray.shape[1] - 1, max(0, int(round(x))))
            yi = min(gray.shape[0] - 1, max(0, int(round(y))))
            patch_gray = gray[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2]
            patch_sat = saturation[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2]
            hits.append(bool(patch_gray.min() < 235 or patch_sat.max() > 35))
    return float(np.mean(hits)) if hits else 0.0


def classify_curve_quality(
    curves: list[dict],
    metrics: dict[str, float | int],
    ink: float,
) -> tuple[str, list[str]]:
    reasons = []
    if not curves:
        reasons.append("no_curves")
    if float(metrics["x_monotonic"]) < 0.80:
        reasons.append(
            f"x_monotonic:{metrics['x_monotonic']:.3f}"
        )
    if float(metrics["min_span_ratio"]) < 0.15:
        reasons.append(
            f"span_ratio:{metrics['min_span_ratio']:.3f}"
        )
    if int(metrics["min_curve_points"]) < 10:
        reasons.append(
            f"few_curve_points:{metrics['min_curve_points']}"
        )
    if float(metrics["max_y_jump_ratio"]) > 0.65:
        reasons.append(
            f"jump_ratio:{metrics['max_y_jump_ratio']:.3f}"
        )
    if int(metrics["max_abrupt_jump_count"]) > 3:
        reasons.append(
            "abrupt_jumps:"
            f"{metrics['max_abrupt_jump_count']}"
        )
    if float(metrics["max_path_ratio"]) > 6.0:
        reasons.append(
            f"path_ratio:{metrics['max_path_ratio']:.3f}"
        )
    if ink < 0.55:
        reasons.append(f"ink:{ink:.3f}")
    if int(metrics["points_count"]) < 20:
        reasons.append(f"few_points:{metrics['points_count']}")
    if not reasons:
        return "A_union", reasons
    if curves and ink >= 0.35:
        return "B", reasons
    return "C", reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf-list", type=Path)
    source.add_argument(
        "--all-pdfs",
        action="store_true",
        help="scan all PDFs below batch-root with a deterministic subset",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count-model", default="qwen3-vl-4b")
    parser.add_argument("--max-figures", type=int, default=1)
    parser.add_argument("--max-pdfs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="PDFs already handled by another run",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.jsonl"
    manifest = []
    if args.resume and manifest_path.is_file():
        manifest = [
            json.loads(line)
            for line in manifest_path.read_text().splitlines()
            if line.strip()
        ]
    completed_pdf_names = {
        Path(str(row.get("pdf") or "")).name
        for row in manifest
        if row.get("pdf")
    }
    completed_pdf_hashes = {
        str(row.get("paper_sha"))
        for row in manifest
        if row.get("paper_sha")
    }
    for exclude_manifest in args.exclude_manifest:
        if not exclude_manifest.is_file():
            raise FileNotFoundError(exclude_manifest)
        for line in exclude_manifest.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("pdf"):
                completed_pdf_names.add(
                    Path(str(row["pdf"])).name
                )
            if row.get("paper_sha"):
                completed_pdf_hashes.add(str(row["paper_sha"]))
    seen_image_hashes = {
        str(row.get("image_sha"))
        for row in manifest
        if row.get("image_sha")
    }
    if args.all_pdfs:
        paths = sorted(args.batch_root.rglob("*.pdf"))
        random.Random(args.seed).shuffle(paths)
        unique_paths = []
        seen_hashes = set(completed_pdf_hashes)
        duplicate_count = 0
        for path in paths:
            pdf_hash = _paper_sha(path)
            if pdf_hash in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes.add(pdf_hash)
            unique_paths.append(path)
        paths = [
            path for path in unique_paths
            if path.name not in completed_pdf_names
        ]
        names = [
            str(path.relative_to(args.batch_root))
            for path in paths[:max(1, args.max_pdfs)]
        ]
        print(json.dumps({
            "all_pdf_files": len(sorted(args.batch_root.rglob("*.pdf"))),
            "duplicate_or_completed_pdf_hashes": duplicate_count,
            "new_unique_pdfs_available": len(paths),
            "selected_new_pdfs": len(names),
        }), flush=True)
    else:
        names = [
            line.strip() for line in args.pdf_list.read_text().splitlines()
            if line.strip()
        ]
        names = [
            name for name in names
            if Path(name).name not in completed_pdf_names
        ]
    for pdf_name in names:
        pdf_path = args.batch_root / pdf_name
        if not pdf_path.is_file():
            manifest.append({
                "pdf": pdf_name,
                "grade": "C",
                "reasons": ["pdf_missing"],
            })
            continue
        pdf_hash = _paper_sha(pdf_path)
        if pdf_hash in completed_pdf_hashes:
            continue
        destination = args.output / pdf_path.stem
        workflow = process_pdf_document_figures(
            str(pdf_path),
            pdf_backend="pymupdf",
            curve_count=0,
            count_model=args.count_model,
            classifier_model=args.count_model,
            max_figures=args.max_figures,
            output_dir=str(destination),
        )
        for figure in workflow.get("figures", []):
            for panel in figure.get("panels", []):
                result_path = Path(panel["result_file"])
                payload = json.loads(result_path.read_text())
                extraction = payload.get("extraction", {})
                result = extraction.get("result", {})
                curves = result.get("curves", [])
                image_path = payload.get("panel", {}).get("path")
                image = cv2.imread(str(image_path)) if image_path else None
                image_sha = (
                    _paper_sha(Path(image_path))
                    if image_path and Path(image_path).is_file()
                    else None
                )
                if image_sha and image_sha in seen_image_hashes:
                    continue
                metrics = _curve_metrics(
                    curves,
                    image.shape if image is not None else (1, 1),
                )
                ink = _ink_ratio(image, curves) if image is not None else 0.0
                grade, reasons = classify_curve_quality(
                    curves,
                    metrics,
                    ink,
                )
                if any(
                    not np.isfinite(point).all()
                    for curve in curves
                    for point in np.asarray(
                        curve.get("pixel_points", []), dtype=float
                    )
                ):
                    reasons.insert(0, "non_finite_coordinates")
                    grade = "C"
                label = {
                    "pdf": str(pdf_path),
                    "paper_sha": pdf_hash,
                    "figure_label": figure.get("figure_label"),
                    "page": figure.get("page"),
                    "panel_id": panel.get("panel_id"),
                    "image_path": image_path,
                    "image_sha": image_sha,
                    "grade": grade,
                    "reasons": reasons,
                    "source": extraction.get("source"),
                    "status": extraction.get("status"),
                    "count_source": result.get("count_source"),
                    "curve_count": len(curves),
                    **metrics,
                    "ink_ratio": ink,
                    "curves": curves,
                    "label_file": str(result_path),
                    "instance_ready": False,
                }
                safe_pdf_stem = "".join(
                    char if char.isalnum() or char in "-_" else "_"
                    for char in pdf_path.stem
                )[:24] + "_" + pdf_hash[:8]
                label_path = (
                    args.output / "labels"
                    / f"{safe_pdf_stem}_{panel['panel_id']}.json"
                )
                label_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.write_text(
                    json.dumps(label, ensure_ascii=False, indent=2)
                )
                label["label_file"] = str(label_path)
                manifest.append(label)
                if image_sha:
                    seen_image_hashes.add(image_sha)
                print(json.dumps({
                    "pdf": pdf_name,
                    "panel_id": panel["panel_id"],
                    "grade": grade,
                    "curves": len(curves),
                    "reasons": reasons,
                }), flush=True)
        manifest_path.write_text(
            "\n".join(
                json.dumps(row, ensure_ascii=False)
                for row in manifest
            ) + "\n"
        )
        completed_pdf_hashes.add(pdf_hash)
    print(json.dumps({
        "panels": len(manifest),
        "grades": {
            grade: sum(row.get("grade") == grade for row in manifest)
            for grade in ("A_union", "B", "C")
        },
        "a_union_curves": sum(
            int(row.get("curve_count") or 0)
            for row in manifest
            if row.get("grade") == "A_union"
        ),
        "manifest": str(manifest_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
