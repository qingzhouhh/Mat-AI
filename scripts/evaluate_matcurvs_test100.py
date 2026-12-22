#!/usr/bin/env python3
"""把 MatCurvs 100 张测试图批量送入真实 Agent HTTP 链路并汇总健康度。

脚本刻意走网页同一条链路：上传接口 -> /v1/chat/batch -> worker -> 结果文件，
不直接调用内部函数，避免“单元测试正常、线上链路失败”被掩盖。
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import requests


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_DIR = ROOT / "data" / "datasets" / "matcurvs" / "test"
# 官方测试标签位于训练仓库镜像中；这里作为评测基准，不参与 Agent 推理。
DEFAULT_LABEL_FILE = Path(
    "/root/autodl-tmp/matcurvs/datasets/matcurvs/test/images/"
    "matcurvs_test_labels.json"
)
DEFAULT_OUTPUT = ROOT / "eval" / "matcurvs_test100_report.json"
BATCH_LIMIT = 20


def _sha256(path: Path) -> str:
    """按内容生成摘要，用于复用同一张测试图已上传的副本。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _existing_uploads(
    upload_root: Path,
) -> dict[str, str]:
    """扫描当前验收用户的已上传文件，返回 sha256 -> 文件名。"""
    result: dict[str, str] = {}
    if not upload_root.is_dir():
        return result
    for path in upload_root.iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            result.setdefault(_sha256(path), path.name)
    return result


def _upload_image(
    base_url: str,
    user_id: str,
    path: Path,
) -> dict[str, Any]:
    """通过正式上传接口送入图片，保持与网页操作一致。"""
    with path.open("rb") as handle:
        response = requests.post(
            f"{base_url}/v1/uploads",
            headers={"X-User-Id": user_id},
            files={"file": (path.name, handle, "image/jpeg")},
            timeout=60,
        )
    response.raise_for_status()
    return response.json()


def _ensure_uploads(
    base_url: str,
    user_id: str,
    label_items: list[dict[str, Any]],
    *,
    uploads_dir: Path,
    reuse_uploads: bool,
) -> dict[str, str]:
    """确保 100 张测试图都已上传，返回原始文件名 -> 服务端相对路径。"""
    upload_root = uploads_dir / user_id
    existing = _existing_uploads(upload_root) if reuse_uploads else {}
    mapping: dict[str, str] = {}
    pending: list[tuple[str, Path]] = []

    for item in label_items:
        filename = str(item["image"])
        path = ROOT / str(item["image_path"])
        digest = _sha256(path)
        if digest in existing:
            mapping[filename] = existing[digest]
        else:
            pending.append((filename, path))

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(_upload_image, base_url, user_id, path): filename
                for filename, path in pending
            }
            for future in concurrent.futures.as_completed(futures):
                filename = futures[future]
                mapping[filename] = str(future.result()["path"])
    return mapping


def _submit_batch(
    base_url: str,
    user_id: str,
    run_id: str,
    items: list[dict[str, str]],
    *,
    timeout_seconds: float,
) -> str:
    """提交一个最多 20 张图的异步批次。

    服务端限制单用户最多 4 个活动任务；满额时返回 429。全量测试应等待
    活动名额释放后继续提交，不通过修改限额绕过真实的队列约束。
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        response = requests.post(
            f"{base_url}/v1/chat/batch",
            headers={
                "X-User-Id": user_id,
                "X-Session-Id": f"matcurvs-test100-{run_id}",
            },
            json={
                "message": "分析上传的图谱，提取曲线、峰值和可靠性。",
                "items": items,
                "session_id": f"matcurvs-test100-{run_id}",
                # 与网页批量入口默认值一致，走确定性视觉队列。
                "answer_mode": "deterministic",
            },
            timeout=30,
        )
        if response.status_code == 429:
            if time.monotonic() >= deadline:
                raise TimeoutError("等待批量任务活动名额超时")
            print("  活动任务已满，等待 worker 释放名额...", flush=True)
            time.sleep(1.0)
            continue
        response.raise_for_status()
        return str(response.json()["job"]["job_id"])


def _wait_job(
    base_url: str,
    user_id: str,
    job_id: str,
    *,
    timeout_seconds: float,
) -> dict[str, Any]:
    """通过 SSE 长连接等待任务结束，与网页端保持同一通信方式。

    多线程高频轮询会在 5 个批次同时等待时迅速触发 API 的 120 次/分钟限流；
    SSE 每个任务只建立一条连接，由服务端在状态变化和完成时主动推送。
    """
    last_status = ""
    event_name = "message"
    with requests.get(
        f"{base_url}/v1/jobs/{job_id}/events",
        headers={"X-User-Id": user_id},
        params={"after_event_id": 0},
        stream=True,
        timeout=(10, max(30.0, timeout_seconds)),
    ) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines(decode_unicode=True):
            if raw_line is None:
                continue
            if raw_line.startswith("event:"):
                event_name = raw_line.split(":", 1)[1].strip()
                continue
            if not raw_line.startswith("data:"):
                continue
            payload = json.loads(raw_line.split(":", 1)[1].strip())
            if event_name == "status" and isinstance(payload, dict):
                status = str(payload.get("status") or "")
                if status and status != last_status:
                    print(f"  {job_id}: {status}", flush=True)
                    last_status = status
            if event_name == "done":
                break

    # 事件流只推送最终载荷，再读取一次任务结果以保持原有返回契约。
    result_response = requests.get(
        f"{base_url}/v1/jobs/{job_id}/result",
        headers={"X-User-Id": user_id},
        timeout=30,
    )
    result_response.raise_for_status()
    return result_response.json()


def _read_manifest(path: str | Path) -> dict[str, dict[str, Any]]:
    """读取批次训练清单，并按原始文件名建立索引。"""
    records: dict[str, dict[str, Any]] = {}
    manifest = Path(path)
    if not manifest.is_file():
        return records
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        name = str(record.get("display_name") or "")
        if name:
            records[name] = record
    return records


def _result_details(
    item: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """读取单个结果的完整 JSON，补齐训练清单里没有的溯源字段。"""
    full: dict[str, Any] = {}
    result_file = item.get("result_file")
    if result_file:
        path = Path(str(result_file))
        if path.is_file():
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
                raw = document.get("result")
                if isinstance(raw, dict):
                    full = raw
            except (OSError, json.JSONDecodeError):
                full = {}
    return item, full


def _normalize_family(value: Any) -> str:
    """统一图型名称的大小写和少量常见别名。"""
    text = str(value or "unknown").strip().lower()
    aliases = {
        "energyprofile": "generic",
        "energy_profile": "generic",
        "xas": "xafs",
        "xafs": "xafs",
        "xanes": "xafs",
        "exafs": "xafs",
        "uv-vis": "uv-vis",
        "uvvis": "uv-vis",
    }
    return aliases.get(text, text)


def _family_matches(predicted: Any, expected: Any) -> bool:
    """比较图型；Agent 给出的专业子类型与官方大类一致即视为命中。"""
    pred = _normalize_family(predicted)
    target = _normalize_family(expected)
    if pred == target:
        return True
    # 例如 “xps survey”“xps deconvolution” 仍属于 XPS 大类。
    return bool(pred and target and pred.startswith(target))


def _overall_x_range(curves: list[dict[str, Any]]) -> tuple[float, float] | None:
    """从曲线统计或官方标签汇总整张图覆盖的真实 x 轴范围。

    官方标签把 x_min/x_max 放在曲线对象顶层；运行时结果放在 stats 里。
    两种格式都应读取，否则报告会出现 range_evaluated=0 的假空数据。
    """
    lows: list[float] = []
    highs: list[float] = []
    for curve in curves:
        if not isinstance(curve, dict):
            continue
        stats = curve.get("stats")
        x_min = (
            stats.get("x_min")
            if isinstance(stats, dict) and stats.get("x_min") is not None
            else curve.get("x_min")
        )
        x_max = (
            stats.get("x_max")
            if isinstance(stats, dict) and stats.get("x_max") is not None
            else curve.get("x_max")
        )
        if isinstance(x_min, (int, float)) and isinstance(x_max, (int, float)):
            lows.append(float(x_min))
            highs.append(float(x_max))
    if not lows or not highs:
        return None
    return min(lows), max(highs)


def _range_error(
    predicted: tuple[float, float] | None,
    expected: tuple[float, float] | None,
) -> float | None:
    """用真值跨度归一化两端误差，避免不同单位之间直接相减。"""
    if predicted is None or expected is None:
        return None
    span = max(expected[1] - expected[0], 1e-12)
    return max(
        abs(predicted[0] - expected[0]),
        abs(predicted[1] - expected[1]),
    ) / span


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _metric_percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
    return round(ordered[index], 3)


def _normalized_label(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _curve_label_values(curves: list[dict[str, Any]]) -> list[str]:
    labels = []
    for curve in curves:
        if not isinstance(curve, dict):
            continue
        label = str(
            curve.get("label")
            or curve.get("series_label")
            or curve.get("series")
            or ""
        ).strip()
        if label and not re.fullmatch(r"curve[_ -]?\d+", label, re.I):
            labels.append(label)
    return labels


def _curve_points(curve: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Return finite x/y pairs, preferring physical x with pixel/relative y."""
    raw = None
    for key in (
        "x_real_y_real_points",
        "x_real_y_pixel_points",
        "real_points",
        "pixel_points",
        "points",
    ):
        candidate = curve.get(key)
        if isinstance(candidate, list) and len(candidate) >= 2:
            raw = candidate
            break
    if not isinstance(raw, list):
        return [], []
    pairs: list[tuple[float, float]] = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        x_value = _finite_float(point[0])
        y_value = _finite_float(point[1])
        if x_value is not None and y_value is not None:
            pairs.append((x_value, y_value))
    pairs.sort(key=lambda item: item[0])
    return [item[0] for item in pairs], [item[1] for item in pairs]


def _series_curve(
    tool_data: dict[str, Any],
    series_name: str,
) -> tuple[dict[str, Any] | None, int | None]:
    curves = [item for item in tool_data.get("curves") or [] if isinstance(item, dict)]
    target = _normalized_label(series_name)
    for index, curve in enumerate(curves, 1):
        if _normalized_label(curve.get("label") or curve.get("series_label")) == target:
            return curve, index
    semantic = tool_data.get("semantic_context") or {}
    if isinstance(semantic, dict):
        for binding in semantic.get("series_bindings") or []:
            if not isinstance(binding, dict):
                continue
            candidate = binding.get("series") or binding.get("label") or binding.get("raw_text")
            if _normalized_label(candidate) != target:
                continue
            try:
                index = int(binding.get("curve_index"))
            except (TypeError, ValueError):
                continue
            if 1 <= index <= len(curves):
                return curves[index - 1], index
    return None, None


def _interpolate(xs: list[float], ys: list[float], target_x: float) -> float | None:
    if not xs or len(xs) != len(ys):
        return None
    if target_x < xs[0] or target_x > xs[-1]:
        return None
    if target_x == xs[0]:
        return ys[0]
    for index in range(1, len(xs)):
        left_x, right_x = xs[index - 1], xs[index]
        if left_x <= target_x <= right_x:
            if right_x == left_x:
                return ys[index]
            weight = (target_x - left_x) / (right_x - left_x)
            return ys[index - 1] + weight * (ys[index] - ys[index - 1])
    return None


def _fwhm_estimate(xs: list[float], intensity: list[float]) -> float | None:
    if len(xs) < 5:
        return None
    ordered = sorted(zip(xs, intensity), key=lambda item: item[0])
    x_values = [item[0] for item in ordered]
    y_values = [item[1] for item in ordered]
    baseline = sorted(y_values)[max(0, int(len(y_values) * 0.10))]
    peak_index = max(range(len(y_values)), key=lambda index: y_values[index])
    peak_height = y_values[peak_index] - baseline
    if peak_height <= 1e-12:
        return None
    half_level = baseline + 0.5 * peak_height

    def crossing(direction: int) -> float | None:
        previous_x = x_values[peak_index]
        previous_y = y_values[peak_index]
        index = peak_index + direction
        while 0 <= index < len(x_values):
            current_x = x_values[index]
            current_y = y_values[index]
            if current_y <= half_level < previous_y:
                if previous_y == current_y:
                    return current_x
                weight = (half_level - current_y) / (previous_y - current_y)
                return current_x + weight * (previous_x - current_x)
            previous_x, previous_y = current_x, current_y
            index += direction
        return None

    left = crossing(-1)
    right = crossing(1)
    if left is None or right is None or right <= left:
        return None
    return right - left


def _top_three_peak_positions(xs: list[float], intensity: list[float]) -> list[float] | None:
    if len(xs) < 3:
        return None
    try:
        from scipy.signal import find_peaks

        values = __import__("numpy").asarray(intensity, dtype=float)
        span = float(values.max() - values.min())
        peaks, properties = find_peaks(
            values,
            prominence=max(span * 0.025, 1e-9),
            distance=2,
        )
        if len(peaks) == 0:
            return None
        prominences = properties.get("prominences")
        ranked = sorted(
            range(len(peaks)),
            key=lambda index: float(prominences[index]) if prominences is not None else float(values[peaks[index]]),
            reverse=True,
        )[:3]
        return sorted(float(xs[int(peaks[index])]) for index in ranked)
    except Exception:
        return None


def _evaluate_qa_tasks(
    label: dict[str, Any],
    tool_data: dict[str, Any],
    *,
    real_x_ready: bool,
) -> dict[str, Any]:
    """Evaluate x-axis QA tasks where a calibrated series trace is available.

    Test100 y values use the source chart coordinate, while most Agent traces
    retain top-left pixel y.  Therefore y-only tasks are reported as not
    comparable rather than silently assigning a false score.
    """
    qa_items = [item for item in label.get("qa") or [] if isinstance(item, dict)]
    task_counts = collections.Counter(str(item.get("task") or "unknown") for item in qa_items)
    evaluated: dict[str, list[float]] = collections.defaultdict(list)
    passed: dict[str, int] = collections.Counter()
    skipped_y_scale: collections.Counter[str] = collections.Counter()
    gt_curves = {
        _normalized_label(item.get("label")): item
        for item in label.get("curves") or []
        if isinstance(item, dict) and item.get("label")
    }
    main_series = str(label.get("main_curve_label") or "")
    curve, _ = _series_curve(tool_data, main_series) if main_series else (None, None)
    xs, raw_y = _curve_points(curve) if isinstance(curve, dict) else ([], [])
    pixel_y = bool(
        isinstance(curve, dict)
        and "pixel" in str(curve.get("coordinate_space") or "").lower()
    )
    # Convert top-left image-y into a peak-up intensity direction.
    intensity = [-value for value in raw_y] if pixel_y else list(raw_y)

    for item in qa_items:
        task = str(item.get("task") or "")
        gt_value = item.get("gt_answer")
        question = str(item.get("question") or "")
        if task in {"y_at_x", "stacked_intensity_offset"}:
            skipped_y_scale[task] += 1
            continue
        if not real_x_ready or len(xs) < 3:
            continue
        gt_curve = gt_curves.get(_normalized_label(main_series)) or {}
        span = None
        x_min, x_max = _finite_float(gt_curve.get("x_min")), _finite_float(gt_curve.get("x_max"))
        if x_min is not None and x_max is not None and x_max > x_min:
            span = x_max - x_min
        elif len(xs) > 1 and xs[-1] > xs[0]:
            span = xs[-1] - xs[0]
        if not span:
            continue

        prediction = None
        tolerance = 0.04
        if task == "argmax_in_range":
            numbers = [float(value) for value in re.findall(r"[-+]?\d+(?:\.\d+)?", question)]
            target_gt = _finite_float(gt_value)
            if len(numbers) >= 2 and target_gt is not None:
                low, high = sorted(numbers[-2:])
                candidates = [
                    (x_value, y_value)
                    for x_value, y_value in zip(xs, intensity)
                    if low <= x_value <= high
                ]
                if candidates:
                    prediction = max(candidates, key=lambda item: item[1])[0]
        elif task == "fwhm_main_peak":
            target_gt = _finite_float(gt_value)
            prediction = _fwhm_estimate(xs, intensity)
            tolerance = 0.18
        elif task == "raman_top3_peaks":
            target_gt = None
            positions = _top_three_peak_positions(xs, intensity)
            gt_positions = [_finite_float(value) for value in (gt_value or [])]
            gt_positions = [value for value in gt_positions if value is not None]
            if positions and gt_positions:
                errors = [
                    min(abs(gt_position - predicted) for predicted in positions) / span
                    for gt_position in gt_positions
                ]
                evaluated[task].append(float(sum(errors) / len(errors)))
                if max(errors) <= 0.06:
                    passed[task] += 1
            continue
        else:
            continue
        target_gt = _finite_float(gt_value)
        if prediction is None or target_gt is None:
            continue
        error = abs(prediction - target_gt) / span
        evaluated[task].append(float(error))
        if error <= tolerance:
            passed[task] += 1

    evaluated_count = sum(len(values) for values in evaluated.values()) + sum(
        1 for task, count in passed.items() if task == "raman_top3_peaks" and count
    )
    mean_error_values = [value for values in evaluated.values() for value in values]
    return {
        "metrics": {
            "qa_label_count": len(qa_items),
            "tasks_labeled": dict(sorted(task_counts.items())),
            "tasks_evaluated": {
                task: len(values) for task, values in sorted(evaluated.items())
            },
            "tasks_passed": dict(sorted(passed.items())),
            "x_task_evaluated_count": len(mean_error_values),
            "x_task_mean_normalized_error": (
                sum(mean_error_values) / len(mean_error_values)
                if mean_error_values else None
            ),
            "x_task_pass_rate": (
                sum(passed.values()) / len(mean_error_values)
                if mean_error_values else None
            ),
            "tasks_not_compared_y_scale": dict(sorted(skipped_y_scale.items())),
        },
        "limitations": [
            "Test100 的 y 标签来自源图数据坐标；Agent 多数输出为 top-left y_pixel，因此 y_at_x 与 stacked_intensity_offset 不强行计分。",
            "x 任务评分依赖主曲线名称绑定与真实 x 轴标定；未绑定或未标定时记为空，不按失败伪造。",
        ],
    }


def _five_segment_report(
    label: dict[str, Any],
    record: dict[str, Any],
    full_result: dict[str, Any],
    tool_data: dict[str, Any],
    *,
    predicted_family: Any,
    predicted_count: Any,
    coordinate_space: str,
    real_x_ready: bool,
    calibration: dict[str, Any],
    x_quality: dict[str, Any],
    y_quality: dict[str, Any],
    range_error: float | None,
    verification_passed: bool | None,
) -> dict[str, Any]:
    expected_count = label.get("n_curves_gt")
    expected_count_value = int(expected_count) if isinstance(expected_count, (int, float)) else None
    predicted_count_value = int(predicted_count) if isinstance(predicted_count, (int, float)) else None
    count_source = tool_data.get("count_source")
    requested = tool_data.get("requested_curve_count")
    automatic_count = requested is None and count_source not in {
        "oracle_k", "human_label", "manual_curve_count",
    }
    count_metrics = {
        "expected_curve_count": expected_count_value,
        "predicted_curve_count": predicted_count_value,
        "exact_count": (
            predicted_count_value == expected_count_value
            if predicted_count_value is not None and expected_count_value is not None else None
        ),
        "abs_count_error": (
            abs(predicted_count_value - expected_count_value)
            if predicted_count_value is not None and expected_count_value is not None else None
        ),
        "count_source": count_source,
        "count_resolution": tool_data.get("count_resolution"),
        "count_mode": "automatic" if automatic_count else "oracle_or_forced",
        "automatic_count_requested": automatic_count,
    }

    diagnostics = calibration.get("diagnostics") if isinstance(calibration, dict) else {}
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    x_diagnostics = diagnostics.get("x") if isinstance(diagnostics.get("x"), dict) else {}
    y_diagnostics = diagnostics.get("y") if isinstance(diagnostics.get("y"), dict) else {}
    axis_metrics = {
        "coordinate_space": coordinate_space or None,
        "x_axis_calibrated": bool(calibration.get("x_axis_calibrated") or x_quality.get("calibrated")),
        "y_axis_calibrated": bool(calibration.get("y_axis_calibrated") or y_quality.get("calibrated")),
        "calibration_confidence": _finite_float(calibration.get("calibration_confidence")),
        "x_quality_confidence": _finite_float(x_quality.get("confidence")),
        "x_quality_tick_count": x_quality.get("tick_count"),
        "x_quality_residual": _finite_float(x_quality.get("normalized_residual")),
        "x_selected_method": x_diagnostics.get("selected_method"),
        "y_selected_method": y_diagnostics.get("selected_method"),
        "synthetic_ticks_used": bool(
            calibration.get("synthetic_ticks_used")
            or x_diagnostics.get("synthetic_ticks_used")
            or y_diagnostics.get("synthetic_ticks_used")
        ),
        "range_error": range_error,
        "range_evaluated": range_error is not None,
    }

    semantic = tool_data.get("semantic_context") if isinstance(tool_data.get("semantic_context"), dict) else {}
    predicted_labels = _curve_label_values(tool_data.get("curves") or [])
    gt_labels = _curve_label_values(label.get("curves") or [])
    pred_norm = {_normalized_label(item) for item in predicted_labels}
    gt_norm = {_normalized_label(item) for item in gt_labels}
    matched_labels = pred_norm & gt_norm
    bindings = [item for item in semantic.get("series_bindings") or [] if isinstance(item, dict)]
    bound_indices = {
        int(item.get("curve_index"))
        for item in bindings
        if isinstance(item.get("curve_index"), (int, float))
        and int(item.get("curve_index")) >= 1
        and str(item.get("series") or item.get("label") or item.get("raw_text") or "").strip()
    }
    confidences = [
        value for value in (
            _finite_float(item.get("binding_confidence") or item.get("confidence"))
            for item in bindings
        ) if value is not None
    ]
    legend_metrics = {
        "gt_label_count": len(gt_labels),
        "predicted_label_count": len(predicted_labels),
        "label_set_recall": len(matched_labels) / len(gt_norm) if gt_norm else None,
        "label_set_precision": len(matched_labels) / len(pred_norm) if pred_norm else None,
        "series_binding_count": len(bindings),
        "bound_curve_count": len(bound_indices),
        "binding_coverage": (
            len(bound_indices) / max(predicted_count_value or 0, 1)
            if predicted_count_value else None
        ),
        "mean_binding_confidence": sum(confidences) / len(confidences) if confidences else None,
        "label_source": semantic.get("series_label_source") or semantic.get("binding_source"),
    }

    peak_analysis = [item for item in tool_data.get("peak_analysis") or [] if isinstance(item, dict)]
    peak_count = sum(
        len(item.get("peaks") or [])
        for item in peak_analysis
        if isinstance(item.get("peaks"), list)
    )
    qa_result = _evaluate_qa_tasks(label, tool_data, real_x_ready=real_x_ready)
    qa_metrics = {
        **qa_result["metrics"],
        "peak_analysis_series_count": len(peak_analysis),
        "detected_peak_count": peak_count,
        "peak_output_available": bool(peak_analysis),
        "numeric_verification_passed": verification_passed,
    }

    return {
        "auto_k": {
            "status": "evaluated" if count_metrics["exact_count"] is not None else "unavailable",
            "metrics": count_metrics,
            "limitations": [
                "Test100 由网页同链路自动提交，不向工具传 curve_count；仍保留 count_source 以识别缓存/标签等非自动路径。",
            ],
        },
        "axis_calibration": {
            "status": "evaluated" if coordinate_space else "unavailable",
            "metrics": axis_metrics,
            "limitations": [
                "range_error 仅用官方曲线 x 范围两端近似；Test100 不含逐刻度真值。",
            ],
        },
        "legend_binding": {
            "status": "evaluated" if (gt_norm or pred_norm) else "not_applicable",
            "metrics": legend_metrics,
            "limitations": [
                "这里只评估图例文字集合恢复和绑定覆盖率，不把标签集合命中当作曲线-像素绑定准确率。",
            ],
        },
        "curve_structure": {
            "status": "evaluated" if count_metrics["exact_count"] is not None else "unavailable",
            "metrics": {
                "curve_count_exact": count_metrics["exact_count"],
                "curve_count_abs_error": count_metrics["abs_count_error"],
                "pixel_trajectory_ground_truth": False,
                "lr_iou_available": False,
                "lr_iou_status": "not_applicable",
            },
            "limitations": [
                "test/annotations 为空，缺少逐曲线像素轨迹；因此只报告曲线数，不计算 LR/IoU。",
            ],
        },
        "peaks_qa": {
            "status": (
                "evaluated"
                if (qa_metrics.get("x_task_evaluated_count") or peak_analysis)
                else "unavailable"
            ),
            "metrics": qa_metrics,
            "limitations": qa_result["limitations"] + [
                "峰输出存在性不等同于峰位准确率；无逐峰 GT 时不报告伪准确率。",
            ],
        },
    }


def _summarize_five_segments(rows: list[dict[str, Any]], total: int) -> dict[str, Any]:
    reports = [row.get("five_segment_report") or {} for row in rows]
    count_reports = [item.get("auto_k") or {} for item in reports]
    count_metrics = [item.get("metrics") or {} for item in count_reports if item.get("status") == "evaluated"]
    exact_count = sum(bool(item.get("exact_count")) for item in count_metrics)
    auto_metrics = [item for item in count_metrics if item.get("automatic_count_requested")]
    count_sources = collections.Counter(
        str(item.get("count_source") or "missing") for item in count_metrics
    )

    axis_items = [
        (item.get("axis_calibration") or {}).get("metrics") or {}
        for item in reports
        if (item.get("axis_calibration") or {}).get("status") == "evaluated"
    ]
    range_errors = [
        float(item["range_error"]) for item in axis_items
        if isinstance(item.get("range_error"), (int, float))
    ]
    axis_confidences = [
        float(item["calibration_confidence"]) for item in axis_items
        if isinstance(item.get("calibration_confidence"), (int, float))
    ]

    legend_metrics = [
        (item.get("legend_binding") or {}).get("metrics") or {}
        for item in reports
        if (item.get("legend_binding") or {}).get("status") == "evaluated"
    ]
    label_recalls = [
        float(item["label_set_recall"]) for item in legend_metrics
        if isinstance(item.get("label_set_recall"), (int, float))
    ]
    binding_coverages = [
        float(item["binding_coverage"]) for item in legend_metrics
        if isinstance(item.get("binding_coverage"), (int, float))
    ]
    binding_confidences = [
        float(item["mean_binding_confidence"]) for item in legend_metrics
        if isinstance(item.get("mean_binding_confidence"), (int, float))
    ]

    qa_metrics = [
        (item.get("peaks_qa") or {}).get("metrics") or {}
        for item in reports
    ]
    qa_evaluated_rows = sum(
        bool(item.get("x_task_evaluated_count")) for item in qa_metrics
    )
    qa_x_counts = sum(int(item.get("x_task_evaluated_count") or 0) for item in qa_metrics)
    qa_x_passes = sum(
        sum(int(value or 0) for value in (item.get("tasks_passed") or {}).values())
        for item in qa_metrics
    )
    peak_ready_rows = sum(bool(item.get("peak_output_available")) for item in qa_metrics)

    return {
        "schema_version": "materials-agent/five-segment-summary/v1",
        "auto_k": {
            "status": "evaluated" if count_metrics else "unavailable",
            "metrics": {
                "panels_evaluated": len(count_metrics),
                "exact_count": exact_count,
                "panel_accuracy": exact_count / total if total else None,
                "automatic_mode_panels": len(auto_metrics),
                "non_automatic_mode_panels": len(count_metrics) - len(auto_metrics),
                "count_sources": dict(count_sources),
            },
            "limitations": ["自动 K 只表示链路未接收人工指定曲线数；仍需结合 count_source 核对实现路径。"],
        },
        "axis_calibration": {
            "status": "evaluated" if axis_items else "unavailable",
            "metrics": {
                "panels_evaluated": len(axis_items),
                "x_axis_calibrated": sum(bool(item.get("x_axis_calibrated")) for item in axis_items),
                "y_axis_calibrated": sum(bool(item.get("y_axis_calibrated")) for item in axis_items),
                "mean_calibration_confidence": (
                    sum(axis_confidences) / len(axis_confidences) if axis_confidences else None
                ),
                "synthetic_tick_panels": sum(bool(item.get("synthetic_ticks_used")) for item in axis_items),
                "range_evaluated": len(range_errors),
                "range_error_median": _metric_percentile(range_errors, 0.50),
                "range_error_le_10pct": sum(error <= 0.10 for error in range_errors),
            },
            "limitations": ["Test100 无逐刻度 GT；该段使用校准置信度、tick 数、范围误差和 synthetic tick 标记。"],
        },
        "legend_binding": {
            "status": "evaluated" if legend_metrics else "not_applicable",
            "metrics": {
                "panels_evaluated": len(legend_metrics),
                "label_set_recall": (
                    sum(label_recalls) / len(label_recalls) if label_recalls else None
                ),
                "binding_coverage": (
                    sum(binding_coverages) / len(binding_coverages) if binding_coverages else None
                ),
                "mean_binding_confidence": (
                    sum(binding_confidences) / len(binding_confidences) if binding_confidences else None
                ),
                "curve_to_pixel_binding_gt_available": False,
            },
            "limitations": ["只做图例文字集合和绑定覆盖率评估；没有逐曲线标签-像素 GT。"],
        },
        "curve_structure": {
            "status": "evaluated" if count_metrics else "unavailable",
            "metrics": {
                "curve_count_exact": exact_count,
                "curve_count_accuracy": exact_count / total if total else None,
                "mean_abs_count_error": (
                    sum(float(item.get("abs_count_error") or 0) for item in count_metrics)
                    / len(count_metrics) if count_metrics else None
                ),
                "pixel_trajectory_gt_available": False,
                "lr_iou_available": False,
            },
            "limitations": ["Test100 缺少逐曲线像素轨迹 GT，LR/IoU 必须看 Hold90/validation。"],
        },
        "peaks_qa": {
            "status": "evaluated" if qa_evaluated_rows or peak_ready_rows else "unavailable",
            "metrics": {
                "panels_with_peak_output": peak_ready_rows,
                "panels_with_x_qa_evaluated": qa_evaluated_rows,
                "x_qa_tasks_evaluated": qa_x_counts,
                "x_qa_tasks_passed": qa_x_passes,
                "x_qa_pass_rate": qa_x_passes / qa_x_counts if qa_x_counts else None,
            },
            "limitations": ["仅比较可对齐的 x 轴 QA 任务；y_at_x/stacked offset 因 y 坐标体系不同不计分。"],
        },
    }


def _evaluate_row(
    label: dict[str, Any],
    record: dict[str, Any] | None,
    full_result: dict[str, Any],
) -> dict[str, Any]:
    """把单条链路结果与官方标签对齐，形成统一评价字段。"""
    record = record or {}
    analysis = record.get("analysis") or {}
    predicted_family = analysis.get("chart_family")
    predicted_count = analysis.get("n_curves")
    coordinate_space = str(analysis.get("coordinate_space") or "")
    verification = full_result.get("verification")
    verification_passed = (
        verification.get("passed") if isinstance(verification, dict) else None
    )
    tool_data: dict[str, Any] = {}
    for evidence_item in full_result.get("evidence") or []:
        envelope = (
            evidence_item.get("result")
            if isinstance(evidence_item, dict)
            else None
        )
        candidate = (
            envelope.get("result")
            if isinstance(envelope, dict)
            else None
        )
        if isinstance(candidate, dict) and candidate.get("curves") is not None:
            tool_data = candidate
            break
    # Batch evidence intentionally stores a compact curve summary.  If the
    # full extraction artifact is available, reload it so QA scoring can use
    # the actual x/y points without changing the old summary fields.
    detail_path_value = analysis.get("extraction_file") or tool_data.get("extraction_file")
    if detail_path_value:
        detail_path = Path(str(detail_path_value))
        if detail_path.is_file():
            try:
                detail_document = json.loads(detail_path.read_text(encoding="utf-8"))
                detail_result = detail_document.get("result")
                if isinstance(detail_result, dict) and detail_result.get("curves"):
                    detail_document = detail_result
                if isinstance(detail_document, dict) and detail_document.get("curves"):
                    tool_data = {**tool_data, **detail_document}
            except (OSError, json.JSONDecodeError):
                pass
    calibration = tool_data.get("calibration") or {}
    x_quality = calibration.get("x_quality") or {}
    y_quality = calibration.get("y_quality") or {}
    stage_timings = tool_data.get("stage_timings") or {}
    tool_seconds = stage_timings.get("degrade_total_seconds")
    if not isinstance(tool_seconds, (int, float)):
        numeric_stages = [
            float(value)
            for value in stage_timings.values()
            if isinstance(value, (int, float))
        ]
        tool_seconds = sum(numeric_stages) if numeric_stages else None

    gt_curves = label.get("curves") if isinstance(label.get("curves"), list) else []
    predicted_curves = analysis.get("curves") if isinstance(analysis.get("curves"), list) else []
    gt_range = _overall_x_range(gt_curves)
    predicted_range = _overall_x_range(predicted_curves)
    real_x_ready = "real" in coordinate_space.lower() and "pixel" not in coordinate_space.lower()
    if coordinate_space.lower() == "x_real_y_pixel":
        real_x_ready = True
    range_error = _range_error(predicted_range, gt_range) if real_x_ready else None

    status = str(record.get("status") or "missing")
    if not record:
        status = "missing"
    five_segment_report = _five_segment_report(
        label,
        record,
        full_result,
        tool_data,
        predicted_family=predicted_family,
        predicted_count=predicted_count,
        coordinate_space=coordinate_space,
        real_x_ready=real_x_ready,
        calibration=calibration if isinstance(calibration, dict) else {},
        x_quality=x_quality if isinstance(x_quality, dict) else {},
        y_quality=y_quality if isinstance(y_quality, dict) else {},
        range_error=range_error,
        verification_passed=verification_passed,
    )
    return {
        "image": label["image"],
        "expected_family": label.get("chart_family"),
        "predicted_family": predicted_family,
        "family_match": _family_matches(predicted_family, label.get("chart_family")),
        "expected_curves": label.get("n_curves_gt"),
        "predicted_curves": predicted_count,
        "curve_count_match": predicted_count == label.get("n_curves_gt"),
        "curve_count_abs_error": (
            abs(int(predicted_count) - int(label.get("n_curves_gt") or 0))
            if isinstance(predicted_count, (int, float)) else None
        ),
        "status": status,
        "outcome_class": record.get("outcome_class") or full_result.get("outcome_class"),
        "tool": analysis.get("tool"),
        "source": analysis.get("source"),
        "coordinate_space": coordinate_space or None,
        "real_x_ready": real_x_ready,
        "range_error": range_error,
        "x_axis_calibrated": bool(
            calibration.get("x_axis_calibrated")
            or x_quality.get("calibrated")
        ),
        "y_axis_calibrated": bool(
            calibration.get("y_axis_calibrated")
            or y_quality.get("calibrated")
        ),
        "calibration_confidence": tool_data.get("calibration_confidence"),
        "count_source": tool_data.get("count_source"),
        "trajectory_cache_hit": bool(tool_data.get("trajectory_cache_hit")),
        "tool_seconds": (
            round(float(tool_seconds), 3)
            if isinstance(tool_seconds, (int, float)) else None
        ),
        "stage_timings": stage_timings if isinstance(stage_timings, dict) else {},
        "confidence": analysis.get("confidence"),
        "verification_passed": verification_passed,
        "review_required": bool(record.get("review_required")),
        "extraction_file": analysis.get("extraction_file"),
        "five_segment_report": five_segment_report,
    }


def _summarize(rows: list[dict[str, Any]], elapsed_seconds: float) -> dict[str, Any]:
    """汇总链路健康度，并输出便于定位系统性问题的分组指标。"""
    total = len(rows)
    status_counts = collections.Counter(str(row["status"]) for row in rows)
    tool_counts = collections.Counter(str(row["tool"] or "missing") for row in rows)
    source_counts = collections.Counter(str(row["source"] or "missing") for row in rows)
    coordinate_counts = collections.Counter(
        str(row["coordinate_space"] or "missing") for row in rows
    )
    family_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    source_rows: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        family_rows[str(row["expected_family"] or "unknown")].append(row)
        source_rows[str(row["source"] or "unknown")].append(row)

    range_errors = [
        float(row["range_error"])
        for row in rows
        if isinstance(row.get("range_error"), (int, float))
    ]
    family_metrics = {}
    for family, group in sorted(family_rows.items()):
        family_metrics[family] = {
            "total": len(group),
            "family_match": sum(row["family_match"] for row in group),
            "curve_count_match": sum(row["curve_count_match"] for row in group),
            "real_x_ready": sum(row["real_x_ready"] for row in group),
            "verification_passed": sum(row["verification_passed"] is True for row in group),
        }
    source_metrics = {
        source: {
            "total": len(group),
            "family_match": sum(row["family_match"] for row in group),
            "curve_count_match": sum(row["curve_count_match"] for row in group),
            "verification_passed": sum(
                row["verification_passed"] is True for row in group
            ),
        }
        for source, group in sorted(source_rows.items())
    }
    tool_seconds = sorted(
        float(row["tool_seconds"])
        for row in rows
        if isinstance(row.get("tool_seconds"), (int, float))
    )

    def percentile(values: list[float], fraction: float) -> float | None:
        if not values:
            return None
        index = min(len(values) - 1, int(round((len(values) - 1) * fraction)))
        return round(values[index], 3)

    count_sources = collections.Counter(
        str(row.get("count_source") or "unknown") for row in rows
    )

    stage_medians: dict[str, float | None] = {}
    stage_names = sorted({
        key
        for row in rows
        for key, value in (row.get("stage_timings") or {}).items()
        if isinstance(value, (int, float))
    })
    for key in stage_names:
        values = sorted(
            float(row["stage_timings"][key])
            for row in rows
            if isinstance((row.get("stage_timings") or {}).get(key), (int, float))
        )
        stage_medians[key] = percentile(values, 0.50)

    problems = []
    for row in rows:
        issues = []
        if row["status"] not in {"ok", "degraded"}:
            issues.append(f"status={row['status']}")
        if not row["family_match"]:
            issues.append(
                f"family {row['predicted_family']} != {row['expected_family']}"
            )
        if not row["curve_count_match"]:
            issues.append(
                f"curves {row['predicted_curves']} != {row['expected_curves']}"
            )
        if not row["real_x_ready"]:
            issues.append(f"coordinate={row['coordinate_space']}")
        if row["verification_passed"] is False:
            issues.append("numeric_verification_failed")
        if issues:
            problems.append({
                "image": row["image"],
                "issues": issues,
                "expected_family": row["expected_family"],
                "predicted_family": row["predicted_family"],
            })

    return {
        "total": total,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "avg_seconds_per_image": round(elapsed_seconds / max(total, 1), 3),
        "status_counts": dict(status_counts),
        "tool_counts": dict(tool_counts),
        "source_counts": dict(source_counts),
        "count_source_counts": dict(count_sources),
        "coordinate_space_counts": dict(coordinate_counts),
        "family_match": sum(row["family_match"] for row in rows),
        "curve_count_match": sum(row["curve_count_match"] for row in rows),
        "real_x_ready": sum(row["real_x_ready"] for row in rows),
        "verification_present": sum(
            row["verification_passed"] is not None for row in rows
        ),
        "verification_passed": sum(
            row["verification_passed"] is True for row in rows
        ),
        "verification_failed": sum(
            row["verification_passed"] is False for row in rows
        ),
        "range_evaluated": len(range_errors),
        "range_error_median": (
            round(sorted(range_errors)[len(range_errors) // 2], 4)
            if range_errors else None
        ),
        "range_error_le_10pct": sum(error <= 0.10 for error in range_errors),
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # test100 只有图型/曲线数/坐标范围等标签，没有逐条曲线的像素轨迹
        # GT，因此无法计算真正的 LR/IoU。把“不可计算”的原因写进报告，
        # 避免读者把该报告误解为漏算，或把图型/验证通过率当成曲线准确率。
        "pixel_ground_truth": False,
        "lr_iou_available": False,
        "lr_iou_unavailable_reason": (
            "test/annotations 为空，缺少逐曲线 pixel trajectory ground truth；"
            "LR/IoU 请在带像素标注的 hold90/validation 集上评测"
        ),
        "tool_seconds_median": percentile(tool_seconds, 0.50),
        "tool_seconds_p90": percentile(tool_seconds, 0.90),
        "trajectory_cache_hits": sum(
            bool(row.get("trajectory_cache_hit")) for row in rows
        ),
        "stage_median_seconds": stage_medians,
        "by_family": family_metrics,
        "by_source": source_metrics,
        "problem_count": len(problems),
        "problem_samples": problems[:40],
        "five_segment_summary": _summarize_five_segments(rows, total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8090")
    parser.add_argument("--user-id", default="matcurvs-qa-test100")
    parser.add_argument("--label-file", type=Path, default=DEFAULT_LABEL_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--reuse-uploads", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=900)
    args = parser.parse_args()

    labels_payload = json.loads(args.label_file.read_text(encoding="utf-8"))
    label_items = list(labels_payload["images"])
    started = time.perf_counter()

    print(f"上传并复用 {len(label_items)} 张测试图...", flush=True)
    uploads = _ensure_uploads(
        args.base_url,
        args.user_id,
        label_items,
        uploads_dir=ROOT / "data" / "uploads",
        reuse_uploads=args.reuse_uploads,
    )

    batches: list[list[dict[str, str]]] = []
    for index in range(0, len(label_items), BATCH_LIMIT):
        chunk = label_items[index:index + BATCH_LIMIT]
        batches.append([
            {
                "attachment_path": uploads[str(item["image"])],
                "display_name": str(item["image"]),
            }
            for item in chunk
        ])

    print(f"提交 {len(batches)} 个批次（每批最多 {BATCH_LIMIT} 张）...", flush=True)
    job_ids = [
        _submit_batch(
            args.base_url,
            args.user_id,
            args.run_id,
            batch,
            timeout_seconds=args.timeout_seconds,
        )
        for batch in batches
    ]
    print("任务编号：" + ", ".join(job_ids), flush=True)

    completed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(job_ids)) as pool:
        futures = {
            pool.submit(
                _wait_job,
                args.base_url,
                args.user_id,
                job_id,
                timeout_seconds=args.timeout_seconds,
            ): job_id
            for job_id in job_ids
        }
        for future in concurrent.futures.as_completed(futures):
            completed.append(future.result())

    # 批次结果落盘在任务目录；读取清单和单条 JSON 后与官方标签合并。
    records: dict[str, dict[str, Any]] = {}
    full_results: dict[str, dict[str, Any]] = {}
    batch_failures = []
    for payload in completed:
        job_id = str(payload.get("job_id") or "")
        if payload.get("status") != "succeeded":
            batch_failures.append({
                "job_id": job_id,
                "status": payload.get("status"),
                "error_code": payload.get("error_code"),
                "error_detail": payload.get("error_detail"),
            })
            continue
        result = payload.get("result") or {}
        manifest = _read_manifest(result.get("training_manifest_file") or "")
        records.update(manifest)
        for item in result.get("items") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("display_name") or "")
            if not name:
                continue
            _, full = _result_details(item)
            records.setdefault(name, manifest.get(name) or {})
            full_results[name] = full

    rows = [
        _evaluate_row(
            item,
            records.get(str(item["image"])),
            full_results.get(str(item["image"])) or {},
        )
        for item in label_items
    ]
    summary = _summarize(rows, time.perf_counter() - started)
    report = {
        "schema_version": "materials-agent/matcurvs-test100/v1",
        "run_id": args.run_id,
        "job_ids": job_ids,
        "batch_failures": batch_failures,
        "summary": summary,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n完整报告：{args.output}")


if __name__ == "__main__":
    main()
