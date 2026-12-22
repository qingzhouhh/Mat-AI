"""MatCurvs 轻量后处理补丁 —— 不改训练、不改架构，只提升推理输出可用性。

把本文件放到 MatCurvs 仓库根目录（或单独调用），对 run_chart.py 产出的
extraction.json 做三件事：

1. filter_curves   : 丢掉点数太少 / x 跨度太短 / 非单调的碎片曲线
2. merge_segments  : 合并 x 相邻且 y 连续的被切断曲线段
3. score_confidence: 给每条曲线打 0~1 置信度，供 Agent 判断是否信任

设计原则：不追求精度指标，只解决“曲线碎、噪声多、结果不可解释”这几个
演示时最影响观感的问题。所有参数可通过 config 覆盖。

用法：
    python postprocess.py extraction.json -o extraction_clean.json
    python postprocess.py --demo        # 用内置样例自检
"""
# ##20261210 qing.zhou [OFFICIAL-DIFF]
# 官方 baseline 默认不应用本后处理。替代链启用时必须保留真实坐标和回环，
# 并避免把低置信/像素域结果当成可计算物理数据。
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

DEFAULT_CONFIG: dict[str, Any] = {
    "min_points": 8,
    "min_x_span_ratio": 0.05,
    # Zero preserves legitimate EIS/CV loops. Raise only for x-monotonic charts.
    "monotonic_tolerance": 0.0,
    "merge_gap_ratio": 0.03,
    "merge_y_tolerance_ratio": 0.15,
    "min_confidence": 0.0,
}


# ---------- 基础工具 ----------
def _get_curves(extraction: dict[str, Any]) -> list[Any]:
    """兼容不同版本的 extraction.json 结构，取出曲线列表。"""
    for path in (
        ("curves",),
        ("results", "curves"),
        ("data", "curves"),
        ("extraction", "curves"),
    ):
        node: Any = extraction
        ok = True
        for key in path:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                ok = False
                break
        if ok and isinstance(node, list):
            return node
    return []


def _set_curves(extraction: dict[str, Any], curves: list[Any]) -> dict[str, Any]:
    """把曲线列表写回原结构（找到哪个路径就写哪个，找不到就建 curves）。"""
    for path in (
        ("curves",),
        ("results", "curves"),
        ("data", "curves"),
        ("extraction", "curves"),
    ):
        node: Any = extraction
        ok = True
        for key in path[:-1]:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                ok = False
                break
        if ok and isinstance(node, dict) and path[-1] in node:
            node[path[-1]] = curves
            return extraction
    extraction["curves"] = curves
    return extraction


def _as_xy(curve: Any) -> list[tuple[float, float]]:
    """从一条曲线记录里抽出 [(x, y), ...]，兼容 dict / list。"""
    if isinstance(curve, dict):
        for key in (
            "pixel_points",
            "points",
            "coordinates",
            "pixel_coordinates",
            "real_coordinates",
            "data",
        ):
            val = curve.get(key)
            if isinstance(val, list):
                return _as_xy(val)
        xs = curve.get("x") or curve.get("pixel_x") or curve.get("real_x")
        ys = curve.get("y") or curve.get("pixel_y") or curve.get("real_y")
        if isinstance(xs, list) and isinstance(ys, list):
            return _pairs(xs, ys)
        return []
    if isinstance(curve, (list, tuple)):
        return _point_list(curve)
    return []


def _pairs(xs: Iterable[Any], ys: Iterable[Any]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for x, y in zip(xs, ys):
        try:
            out.append((float(x), float(y)))
        except (TypeError, ValueError):
            continue
    return out


def _point_list(points: Iterable[Any]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for p in points:
        if isinstance(p, dict):
            x = p.get("x", p.get("pixel_x", p.get("real_x")))
            y = p.get("y", p.get("pixel_y", p.get("real_y")))
            try:
                out.append((float(x), float(y)))
            except (TypeError, ValueError):
                continue
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                out.append((float(p[0]), float(p[1])))
            except (TypeError, ValueError):
                continue
    return out


def _stats(points: list[tuple[float, float]]) -> dict[str, float | int]:
    n = len(points)
    if n == 0:
        return {"n": 0, "x_span": 0.0, "y_span": 0.0, "monotonic": 0.0}
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    steps = [b[0] - a[0] for a, b in zip(points, points[1:])]
    forward = sum(1 for d in steps if d >= -1e-9)
    monotonic = forward / len(steps) if steps else 1.0
    return {
        "n": n,
        "x_span": round(float(x_span), 6),
        "y_span": round(float(y_span), 6),
        "monotonic": round(float(monotonic), 4),
        "x_min": round(float(min(xs)), 6),
        "x_max": round(float(max(xs)), 6),
        "y_min": round(float(min(ys)), 6),
        "y_max": round(float(max(ys)), 6),
    }


# ---------- 1. 过滤碎片曲线 ----------
def filter_curves(extraction: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    curves = _get_curves(extraction)
    if not curves:
        return extraction

    all_points = [p for c in curves for p in _as_xy(c)]
    global_x = [p[0] for p in all_points]
    global_span = (max(global_x) - min(global_x)) if global_x else 1.0
    if global_span <= 0:
        global_span = 1.0

    kept: list[Any] = []
    dropped: list[dict[str, Any]] = []
    for idx, curve in enumerate(curves):
        st = _stats(_as_xy(curve))
        ratio = st["x_span"] / global_span
        reason = ""
        if st["n"] < cfg["min_points"]:
            reason = f"too_few_points:{st['n']}"
        elif ratio < cfg["min_x_span_ratio"]:
            reason = f"x_span_too_short:{ratio:.3f}"
        elif st["monotonic"] < cfg["monotonic_tolerance"]:
            reason = f"non_monotonic:{st['monotonic']:.2f}"
        if reason:
            dropped.append({"index": idx, "reason": reason, "stats": st})
        else:
            kept.append(curve)

    _set_curves(extraction, kept)
    meta = extraction.setdefault("metadata", {})
    pp = meta.setdefault("postprocess", {})
    pp["filtered"] = {"kept": len(kept), "dropped": dropped}
    return extraction


# ---------- 2. 合并被切断的曲线段 ----------
def merge_segments(extraction: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """只处理相邻 x 区间且 y 范围接近的两段，避免把不同曲线误合并。"""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    curves = _get_curves(extraction)
    if len(curves) < 2:
        return extraction

    infos: list[dict[str, Any]] = []
    for i, c in enumerate(curves):
        pts = _as_xy(c)
        st = _stats(pts)
        real_pts = (
            _point_list(c.get("real_points", []))
            if isinstance(c, dict) and isinstance(c.get("real_points"), list)
            else []
        )
        infos.append(
            {
                "index": i,
                "curve": c,
                "points": pts,
                "real_points": real_pts,
                "stats": st,
            }
        )

    all_x = [p[0] for info in infos for p in info["points"]]
    global_span = (max(all_x) - min(all_x)) if all_x else 1.0
    gap_limit = global_span * cfg["merge_gap_ratio"]
    y_limit = global_span * cfg["merge_y_tolerance_ratio"]

    used: set[int] = set()
    merged: list[Any] = []
    merge_log: list[dict[str, Any]] = []
    for i, info in enumerate(infos):
        if i in used:
            continue
        cur_pts = list(info["points"])
        cur_real = list(info["real_points"])
        cur_st = info["stats"]
        used.add(i)
        for j in range(i + 1, len(infos)):
            if j in used:
                continue
            other = infos[j]
            o_st = other["stats"]
            gap = max(0.0, o_st["x_min"] - cur_st["x_max"])
            y_mid_diff = abs(
                (o_st["y_min"] + o_st["y_max"]) / 2 - (cur_st["y_min"] + cur_st["y_max"]) / 2
            )
            if gap <= gap_limit and y_mid_diff <= y_limit and cur_pts and other["points"]:
                # 只接起点 x 更大的段，保持 x 单调
                if other["points"][0][0] >= cur_pts[-1][0]:
                    cur_pts.extend(other["points"])
                    if cur_real and len(other["real_points"]) == len(other["points"]):
                        cur_real.extend(other["real_points"])
                    else:
                        cur_real = []
                    used.add(j)
                    merge_log.append({"merge": [i, j], "gap_px": round(gap, 3)})
                    cur_st = _stats(cur_pts)
        if isinstance(info["curve"], dict):
            rebuilt = dict(info["curve"])
            for key in (
                "pixel_points",
                "points",
                "coordinates",
                "pixel_coordinates",
                "real_coordinates",
                "data",
            ):
                if key in rebuilt:
                    rebuilt[key] = (
                        [[x, y] for x, y in cur_pts]
                        if key == "pixel_points"
                        else [{"x": x, "y": y} for x, y in cur_pts]
                    )
                    break
            else:
                rebuilt["points"] = [{"x": x, "y": y} for x, y in cur_pts]
            if "real_points" in rebuilt:
                rebuilt["real_points"] = (
                    [[x, y] for x, y in cur_real]
                    if len(cur_real) == len(cur_pts)
                    else []
                )
            merged.append(rebuilt)
        else:
            merged.append([{"x": x, "y": y} for x, y in cur_pts])

    _set_curves(extraction, merged)
    pp = extraction.setdefault("metadata", {}).setdefault("postprocess", {})
    pp["merged"] = merge_log
    return extraction


# ---------- 3. 置信度打分 ----------
def score_confidence(extraction: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    curves = _get_curves(extraction)
    calibration = extraction.get("metadata", {}).get("calibration", {})
    synthetic = bool(calibration.get("synthetic_ticks_used", False))

    for curve in curves:
        st = _stats(_as_xy(curve))
        # 三个维度：点数、x 跨度、单调性；合成刻度统一扣 0.2
        score = (
            min(1.0, st["n"] / 60.0) * 0.35
            + min(1.0, st["x_span"] / 200.0) * 0.25
            + float(st["monotonic"]) * 0.40
        )
        if synthetic:
            score -= 0.20
        score = round(max(0.0, min(1.0, score)), 3)
        if isinstance(curve, dict):
            curve["confidence"] = score
            curve["confidence_note"] = (
                "synthetic_ticks_penalty" if synthetic else "point_count/x_span/monotonicity"
            )

    kept = [c for c in curves if (c.get("confidence", 1.0) if isinstance(c, dict) else 1.0) >= cfg["min_confidence"]]
    _set_curves(extraction, kept)
    pp = extraction.setdefault("metadata", {}).setdefault("postprocess", {})
    pp["confidence_scored"] = len(curves)
    pp["confidence_min"] = cfg["min_confidence"]
    return extraction


def apply(extraction: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """完整后处理链：过滤 → 合并 → 打分。"""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    out = json.loads(json.dumps(extraction))  # 深拷贝，避免改原对象
    out = filter_curves(out, cfg)
    out = merge_segments(out, cfg)
    out = score_confidence(out, cfg)
    out.setdefault("metadata", {}).setdefault("postprocess", {})["applied"] = True
    return out


# ---------- CLI ----------
def _demo() -> dict[str, Any]:
    sample = {
        "curves": [
            {"points": [{"x": i, "y": 10 + i * 0.2} for i in range(30)]},
            {"points": [{"x": 50 + i, "y": 10 + (50 + i) * 0.2} for i in range(30)]},
            {"points": [{"x": 3, "y": 99}]},
        ],
        "metadata": {"calibration": {"synthetic_ticks_used": False}},
    }
    return apply(sample)


def main() -> None:
    parser = argparse.ArgumentParser(description="MatCurvs extraction.json 后处理补丁")
    parser.add_argument("input", nargs="?", help="输入 extraction.json")
    parser.add_argument("-o", "--output", help="输出路径，默认覆盖输入")
    parser.add_argument("--demo", action="store_true", help="用内置样例自检")
    parser.add_argument("--config", help="JSON 配置文件，覆盖默认参数")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
    if args.demo:
        print(json.dumps(_demo(), ensure_ascii=False, indent=2))
        return
    if not args.input:
        parser.error("需要输入 extraction.json 或使用 --demo")

    src = Path(args.input)
    data = json.loads(src.read_text(encoding="utf-8"))
    result = apply(data, cfg)
    dst = Path(args.output) if args.output else src
    dst.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"postprocess done -> {dst}")


if __name__ == "__main__":
    main()
