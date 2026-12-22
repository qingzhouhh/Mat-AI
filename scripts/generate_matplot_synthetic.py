#!/usr/bin/env python3
"""Generate paper-style synthetic charts with exact pixel-polyline labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#111111", "#9467bd", "#8c564b"]
MARKERS = [None, "o", "s", "^", "D"]
MARKERS_NONEMPTY = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", ":", "-."]
FONTS = ["DejaVu Serif", "DejaVu Sans"]
X_LABELS = ["2θ (degree)", "Raman shift (cm$^{-1}$)", "Binding energy (eV)",
            "Cycle number", "Voltage (V)", "Z' (Ω)", "Time (s)"]
Y_LABELS = ["Intensity (a.u.)", "Capacity (mAh g$^{-1}$)", "Current (A)",
            "Normalized intensity", "Voltage (V)", "Z'' (Ω)"]


def load_curves(l1_root: Path, split_file: Path):
    split = json.loads(split_file.read_text())
    curves = []
    for stem in split["train"]:
        annotation = json.loads(
            (l1_root / "annotations" / f"{stem}.json").read_text()
        )
        width, height = annotation["image_size"]
        axes = annotation.get("axis_detection") or {}
        xline = axes.get("x_axis_line")
        yline = axes.get("y_axis_line")
        if xline and yline:
            x0 = min(xline[0], xline[2])
            x1 = max(xline[0], xline[2])
            y0 = min(yline[1], yline[3])
            y1 = max(yline[1], yline[3])
        else:
            x0, y0, x1, y1 = 0, 0, width, height
        for line in annotation.get("lines", {}).values():
            points = []
            for point in line.get("points", []):
                if "pixel" not in point:
                    continue
                px, py = point["pixel"]
                points.append([
                    (float(px) - x0) / max(1.0, x1 - x0),
                    1.0 - (float(py) - y0) / max(1.0, y1 - y0),
                ])
            if len(points) >= 4:
                array = np.asarray(points, dtype=float)
                valid = np.isfinite(array).all(axis=1)
                valid &= (array[:, 0] >= 0.0) & (array[:, 0] <= 1.0)
                valid &= (array[:, 1] >= 0.0) & (array[:, 1] <= 1.0)
                array = array[valid]
                if len(array) >= 4:
                    curves.append(array)
    return curves


def _shape_fingerprint(points: np.ndarray, samples: int = 64) -> str | None:
    array = np.asarray(points, dtype=float)
    array = array[np.isfinite(array).all(axis=1)]
    if len(array) < 8:
        return None
    array = array[np.argsort(array[:, 0], kind="stable")]
    x_min, x_max = float(array[:, 0].min()), float(array[:, 0].max())
    y_span = max(1e-9, float(np.ptp(array[:, 1])))
    if x_max - x_min <= 1e-9:
        return None
    x = np.linspace(x_min, x_max, samples)
    y = np.interp(x, array[:, 0], array[:, 1])
    y = (y - y.min()) / y_span
    x = (x - x.min()) / max(1e-9, x.max() - x.min())
    normalized = np.column_stack([x, y]).round(3)
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def _sample_seed(seed: int, index: int) -> int:
    """Return a collision-resistant deterministic seed for each sample."""
    digest = hashlib.sha256(
        f"sample:{index}:{seed}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest, "big")


def load_pseudo_curves(manifest_paths: list[Path], grade: str = "A_union"):
    """Load normalized, leakage-safe pseudo trajectories for union rendering."""
    curves = []
    seen = set()
    per_manifest = {}
    for manifest_path in manifest_paths:
        manifest_count = 0
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if grade and record.get("grade") != grade:
                continue
            panel_curves = []
            for curve in record.get("curves", []):
                points = curve.get("real_points")
                if points is None:
                    points = [
                        [
                            float(point[0]),
                            1.0 - float(point[1]),
                        ]
                        for point in curve.get("pixel_points", [])
                    ]
                array = np.asarray(points, dtype=float)
                if array.ndim != 2 or array.shape[1] != 2:
                    continue
                array = array[np.isfinite(array).all(axis=1)]
                if len(array) < 8:
                    continue
                panel_curves.append(
                    array[np.argsort(array[:, 0], kind="stable")]
                )
            if not panel_curves:
                continue
            x_min = min(float(array[:, 0].min()) for array in panel_curves)
            x_max = max(float(array[:, 0].max()) for array in panel_curves)
            y_min = min(float(array[:, 1].min()) for array in panel_curves)
            y_max = max(float(array[:, 1].max()) for array in panel_curves)
            if x_max - x_min <= 1e-9 or y_max - y_min <= 1e-9:
                continue
            for array in panel_curves:
                array = array.copy()
                array[:, 0] = (array[:, 0] - x_min) / (x_max - x_min)
                array[:, 1] = (array[:, 1] - y_min) / (y_max - y_min)
                signature = _shape_fingerprint(array)
                if signature is None or signature in seen:
                    continue
                seen.add(signature)
                curves.append(array)
                manifest_count += 1
        per_manifest[str(manifest_path)] = manifest_count
    return curves, per_manifest


def _choose_curves(curves, rng):
    count = rng.choices([1, 2, 3, 4, 5, 6], weights=[20, 25, 22, 16, 11, 6])[0]
    chosen = rng.sample(curves, min(count, len(curves)))
    style = rng.choice(["normal", "same_color", "stacked", "markers", "mixed"])
    rendered = []
    base_color = rng.choice(COLORS)
    for index, source in enumerate(chosen):
        points = source.copy()
        if len(points) > 500:
            indices = np.linspace(0, len(points) - 1, 500).astype(int)
            points = points[indices]
        y_scale = rng.uniform(0.55, 1.0)
        y_offset = rng.uniform(-0.08, 0.18) + (-0.10 * index if style == "stacked" else 0)
        points[:, 1] = points[:, 1] * y_scale + y_offset
        points[:, 1] = np.clip(points[:, 1], 0.02, 0.98)
        if rng.random() < 0.25:
            noise = np.random.default_rng(rng.randrange(2**31)).normal(
                0, rng.uniform(0.0005, 0.006), len(points)
            )
            points[:, 1] = np.clip(points[:, 1] + noise, 0.01, 0.99)
        color = base_color if style in {"same_color", "stacked"} else COLORS[index % len(COLORS)]
        if style == "markers":
            marker = rng.choice(MARKERS_NONEMPTY)
            line_style = "None"
        elif style == "mixed":
            marker = rng.choice(MARKERS)
            line_style = rng.choice(LINESTYLES)
        else:
            marker = rng.choice([None, None, "o"]) if rng.random() < 0.2 else None
            line_style = rng.choice(LINESTYLES)
        rendered.append({
            "points": points,
            "color": color,
            "marker": marker,
            "linestyle": line_style,
            "linewidth": rng.uniform(1.0, 3.8),
            "markersize": rng.uniform(4.0, 8.0),
            "style": style,
        })
    return rendered


def _render_style_mask(style, points, figure_size, dpi, axes_position):
    """Rasterize one plotted artist with the exact style used in the chart."""
    mask_figure = plt.figure(
        figsize=figure_size, dpi=dpi, facecolor="black"
    )
    mask_axis = mask_figure.add_axes(axes_position)
    mask_axis.set_facecolor("black")
    mask_axis.set_xlim(0, 1)
    mask_axis.set_ylim(0, 1)
    mask_axis.axis("off")
    mask_axis.plot(
        points[:, 0],
        points[:, 1],
        color="white",
        linestyle=style["linestyle"],
        linewidth=style["linewidth"],
        marker=style["marker"],
        markersize=style["markersize"],
        markerfacecolor="black",
        markeredgecolor="white",
        markeredgewidth=1.0,
    )
    mask_figure.canvas.draw()
    rgba = np.asarray(mask_figure.canvas.buffer_rgba())
    mask = (rgba[..., :3].max(axis=2) >= 64).astype(np.uint8)
    plt.close(mask_figure)
    return mask


def _simulate_capture(image, labels, masks, rng):
    height, width = image.shape[:2]
    simulation = {
        "perspective": False,
        "crop": None,
        "text_overlays": 0,
        "arrow_overlays": 0,
        "occlusion_boxes": [],
        "grayscale": False,
        "blur": False,
        "noise": False,
    }
    if rng.random() < 0.55:
        simulation["perspective"] = True
        margin_x = width * rng.uniform(0.01, 0.08)
        margin_y = height * rng.uniform(0.01, 0.08)
        source = np.float32([
            [0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1],
        ])
        target = np.float32([
            [rng.uniform(0, margin_x), rng.uniform(0, margin_y)],
            [width - 1 - rng.uniform(0, margin_x), rng.uniform(0, margin_y)],
            [width - 1 - rng.uniform(0, margin_x), height - 1 - rng.uniform(0, margin_y)],
            [rng.uniform(0, margin_x), height - 1 - rng.uniform(0, margin_y)],
        ])
        matrix = cv2.getPerspectiveTransform(source, target)
        image = cv2.warpPerspective(image, matrix, (width, height), borderValue=(255, 255, 255))
        masks = {
            key: cv2.warpPerspective(
                mask,
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderValue=0,
            )
            for key, mask in masks.items()
        }
        for line in labels.values():
            for point in line["points"]:
                x, y = point["pixel"]
                mapped = matrix @ np.asarray([x, y, 1.0])
                point["pixel"] = [
                    float(mapped[0] / max(mapped[2], 1e-9)),
                    float(mapped[1] / max(mapped[2], 1e-9)),
                ]
    if rng.random() < 0.65:
        x0 = int(width * rng.uniform(0.0, 0.08))
        y0 = int(height * rng.uniform(0.0, 0.08))
        x1 = int(width * rng.uniform(0.92, 1.0))
        y1 = int(height * rng.uniform(0.92, 1.0))
        simulation["crop"] = [x0, y0, x1, y1]
        image = image[y0:y1, x0:x1]
        masks = {
            key: mask[y0:y1, x0:x1] for key, mask in masks.items()
        }
        for line in labels.values():
            line["points"] = [
                {"pixel": [point["pixel"][0] - x0, point["pixel"][1] - y0]}
                for point in line["points"]
                if x0 <= point["pixel"][0] < x1 and y0 <= point["pixel"][1] < y1
            ]
            line["point_count"] = len(line["points"])
    height, width = image.shape[:2]
    overlay = image.copy()
    for _ in range(rng.randint(0, 4)):
        x = rng.randint(0, max(1, width // 3))
        y = rng.randint(15, max(16, height - 10))
        text = rng.choice(["G", "D", "2D", "a.u.", "10x", "fit", "peak", "exp."])
        cv2.putText(
            overlay, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            rng.uniform(0.35, 0.9),
            rng.choice([(0, 0, 0), (70, 70, 70), (180, 30, 30)]),
            rng.randint(1, 2),
            cv2.LINE_AA,
        )
        simulation["text_overlays"] += 1
    for _ in range(rng.randint(0, 2)):
        start = (rng.randint(0, width - 1), rng.randint(0, height - 1))
        end = (rng.randint(0, width - 1), rng.randint(0, height - 1))
        cv2.arrowedLine(overlay, start, end, (0, 0, 0), rng.randint(1, 2), cv2.LINE_AA)
        simulation["arrow_overlays"] += 1
    if rng.random() < 0.35:
        x0 = rng.randint(0, max(1, width - width // 3))
        y0 = rng.randint(0, max(1, height - height // 3))
        x1 = min(width, x0 + rng.randint(width // 8, width // 3))
        y1 = min(height, y0 + rng.randint(height // 10, height // 3))
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 255, 255), -1)
        simulation["occlusion_boxes"].append([x0, y0, x1, y1])
    image = cv2.addWeighted(overlay, 0.82, image, 0.18, 0)
    if rng.random() < 0.2:
        simulation["grayscale"] = True
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.35:
        simulation["blur"] = True
        image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.2, 1.0))
    if rng.random() < 0.4:
        simulation["noise"] = True
        noise = np.random.default_rng(rng.randrange(2**31)).normal(0, rng.uniform(1, 6), image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    for box in simulation["occlusion_boxes"]:
        x0, y0, x1, y1 = box
        for mask in masks.values():
            mask[y0:y1, x0:x1] = 0
    for line in labels.values():
        line["points"] = [
            point for point in line["points"]
            if 0 <= point["pixel"][0] < width and 0 <= point["pixel"][1] < height
            and not any(
                x0 <= point["pixel"][0] < x1 and y0 <= point["pixel"][1] < y1
                for x0, y0, x1, y1 in simulation["occlusion_boxes"]
            )
        ]
        line["point_count"] = len(line["points"])
    labels = {
        key: line for key, line in labels.items() if line["point_count"] >= 4
    }
    masks = {
        key: mask for key, mask in masks.items() if int(mask.sum()) > 0
    }
    labels = {key: line for key, line in labels.items() if key in masks}
    return image, labels, masks, simulation


def render_sample(
    index: int,
    curves,
    output: Path,
    rng: random.Random,
    capture_simulation=False,
    plot_crop=True,
):
    width_in = rng.uniform(4.8, 8.0)
    height_in = rng.uniform(3.6, 6.0)
    dpi = rng.choice([100, 120, 150])
    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi)
    font = rng.choice(FONTS)
    plt.rcParams["font.family"] = font
    facecolor = rng.choice(["white", "#fdfdfd", "#f8f8f2"])
    fig.patch.set_facecolor(facecolor)
    ax.set_facecolor(facecolor)
    chosen = _choose_curves(curves, rng)
    artists = []
    for curve_index, style in enumerate(chosen, 1):
        points = style["points"]
        artist, = ax.plot(
            points[:, 0],
            points[:, 1],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            marker=style["marker"],
            markersize=style["markersize"],
            markerfacecolor=facecolor,
            markeredgewidth=1.0,
            label=f"Line_{curve_index}",
        )
        artists.append((artist, points))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(rng.choice(X_LABELS), fontsize=rng.uniform(10, 15))
    ax.set_ylabel(rng.choice(Y_LABELS), fontsize=rng.uniform(10, 15))
    if rng.random() < 0.65:
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=rng.uniform(0.25, 0.7))
    if rng.random() < 0.7:
        ax.legend(frameon=rng.random() < 0.5, fontsize=rng.uniform(7, 10),
                  loc=rng.choice(["best", "upper right", "upper left"]))
    ax.tick_params(labelsize=rng.uniform(8, 11), direction="out")
    if rng.random() < 0.35:
        ax.set_title(f"Synthetic chart {index}", fontsize=rng.uniform(9, 14))
    fig.tight_layout()
    fig.canvas.draw()
    image_height = int(fig.canvas.get_width_height()[1])
    axes_position = ax.get_position()
    labels = {}
    masks = {}
    for curve_index, (style, (_, points)) in enumerate(zip(chosen, artists), 1):
        display = ax.transData.transform(points)
        pixel = np.column_stack([display[:, 0], image_height - display[:, 1]])
        key = f"Line_{curve_index}"
        labels[key] = {
            "points": [
                {"pixel": [round(float(x), 4), round(float(y), 4)]}
                for x, y in pixel
            ],
            "point_count": len(pixel),
            "render": {
                "color": style["color"],
                "marker": style["marker"],
                "linestyle": style["linestyle"],
                "linewidth": style["linewidth"],
                "markersize": style["markersize"],
            },
        }
        masks[key] = _render_style_mask(
            style,
            points,
            fig.get_size_inches(),
            dpi,
            axes_position,
        )
    stem = f"{index:06d}"
    image_path = output / f"{stem}.jpg"
    quality = rng.randint(55, 95)
    extent = ax.get_window_extent()
    fig.savefig(
        image_path,
        format="jpg",
        dpi=dpi,
        facecolor=fig.get_facecolor(),
        pil_kwargs={"quality": quality},
    )
    plt.close(fig)
    image = cv2.imread(str(image_path))
    if plot_crop:
        x0 = max(0, int(np.floor(extent.x0)))
        x1 = min(image.shape[1], int(np.ceil(extent.x1)))
        y0 = max(0, int(np.floor(image_height - extent.y1)))
        y1 = min(image.shape[0], int(np.ceil(image_height - extent.y0)))
        image = image[y0:y1, x0:x1]
        masks = {key: mask[y0:y1, x0:x1] for key, mask in masks.items()}
        for line in labels.values():
            for point in line["points"]:
                point["pixel"][0] -= x0
                point["pixel"][1] -= y0
        cv2.imwrite(
            str(image_path),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
        )
    capture_ops = None
    height, width = image.shape[:2]
    if capture_simulation:
        image, labels, masks, capture_ops = _simulate_capture(
            image, labels, masks, rng
        )
        cv2.imwrite(
            str(image_path),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
        )
        height, width = image.shape[:2]
    for key, line in labels.items():
        mask_name = f"{stem}_{key.lower()}_mask.png"
        cv2.imwrite(str(output / mask_name), masks[key] * 255)
        line["mask_path"] = mask_name
    annotation = {
        "image_path": image_path.name,
        "image_size": [width, height],
        "lines": labels,
        "synthetic_metadata": {
            "style": chosen[0]["style"],
            "n_curves": len(chosen),
            "font": font,
            "dpi": dpi,
            "plot_crop": plot_crop,
            "capture_simulation": capture_ops,
        },
    }
    (output / f"{stem}_annotation.json").write_text(
        json.dumps(annotation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1-root", type=Path, default=Path(
        "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1"
    ))
    parser.add_argument("--split-file", type=Path, default=Path(
        "training_runs/l1_foreground_20261210/split.json"
    ))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--capture-simulation", action="store_true")
    parser.add_argument(
        "--full-chart",
        action="store_true",
        help="keep title, tick labels and figure margins instead of the plot crop",
    )
    parser.add_argument(
        "--extra-pseudo-manifest",
        type=Path,
        action="append",
        default=[],
        help="normalized leakage-safe pseudo manifest used only as a union-shape source",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    curves = load_curves(args.l1_root, args.split_file)
    pseudo_curves = []
    pseudo_sources = {}
    if args.extra_pseudo_manifest:
        pseudo_curves, pseudo_sources = load_pseudo_curves(
            args.extra_pseudo_manifest
        )
        curves.extend(pseudo_curves)
    if not curves:
        raise RuntimeError("No source curves found")
    skipped = 0
    for index in range(
        max(1, int(args.start_index)),
        int(args.start_index) + int(args.count),
    ):
        annotation_path = args.output / f"{index:06d}_annotation.json"
        image_candidates = [
            args.output / f"{index:06d}.jpg",
            args.output / f"{index:06d}.png",
        ]
        if annotation_path.is_file() and any(
            path.is_file() for path in image_candidates
        ):
            skipped += 1
            continue
        render_sample(
            index,
            curves,
            args.output,
            random.Random(_sample_seed(int(args.seed), index)),
            capture_simulation=args.capture_simulation,
            plot_crop=not args.full_chart,
        )
        generated = index - int(args.start_index) + 1
        if generated % 100 == 0:
            print(f"generated {generated}/{args.count}", flush=True)
    print(json.dumps({
        "samples_requested": args.count,
        "start_index": int(args.start_index),
        "end_index": int(args.start_index) + int(args.count) - 1,
        "skipped_existing": skipped,
        "source_curves": len(curves),
        "l1_source_curves": len(curves) - len(pseudo_curves),
        "pseudo_source_curves": len(pseudo_curves),
        "pseudo_sources": pseudo_sources,
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
