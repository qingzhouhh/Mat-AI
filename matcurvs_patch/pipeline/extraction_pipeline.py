"""High-level MatCurvs extraction orchestration.

Stage sequencing lives here; model- and rule-specific implementations are
provided through ``ExtractionBindings``. This keeps MCP transport and tool
registration separate from the extraction control flow without changing any
thresholds, retries, or fallback order.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any
import uuid


@dataclass(frozen=True)
class ExtractionRequest:
    image_path: str
    curve_count_source: str | None = None
    pixel_only: bool = False
    output_id: str | None = None
    curve_count: int | None = None
    marker_hints: list[list[float]] | None = None
    progress_file: str | None = None


@dataclass(frozen=True)
class ExtractionBindings:
    load_cfg: Callable[[], dict[str, Any]]
    result: Callable[..., dict[str, Any]]
    write_tool_progress: Callable[..., None]
    image_semantics: Callable[..., dict[str, Any]]
    looks_like_rietveld_refinement: Callable[[dict[str, Any]], bool]
    extract_rietveld_refinement: Callable[..., dict[str, Any] | None]
    degrade: Callable[..., dict[str, Any]]
    deterministic_curve_count: Callable[..., tuple[int | None, dict[str, Any]]]
    apply_reference_stick_geometry_hint: Callable[..., dict[str, Any]]
    cached_curve_count: Callable[..., int | None]
    count_chart_curves: Callable[..., dict[str, Any]]
    local_curve_status: Callable[..., tuple[str, list[str]]]
    summarize_extraction: Callable[..., tuple[dict[str, Any], str]]
    require_nonempty_curve_points: Callable[..., dict[str, Any]]
    build_chain: Callable[..., list[str]]
    retryable_process_error: Callable[[str], bool]
    logger: logging.Logger


def run_extraction_pipeline(
    request: ExtractionRequest,
    bindings: ExtractionBindings,
) -> dict[str, Any]:
    """Run the extraction control flow while preserving the existing contract."""
    image_path = request.image_path
    curve_count_source = request.curve_count_source
    pixel_only = request.pixel_only
    output_id = request.output_id
    curve_count = request.curve_count
    marker_hints = request.marker_hints
    progress_file = request.progress_file

    cfg = bindings.load_cfg()
    params = {
        "image_path": image_path,
        "curve_count_source": curve_count_source or "auto",
        "pixel_only": pixel_only,
        "curve_count": curve_count,
        "marker_hints": marker_hints,
        "output_id": output_id,
    }

    img = Path(image_path)
    if not img.exists():
        return bindings.result(
            "extract_curves",
            params,
            {"error": "image_not_found"},
            "matcurvs",
            "图片路径不存在",
            status="error",
        )
    bindings.write_tool_progress(
        progress_file,
        stage="curves_started",
        label="已接收图片，开始进行图型预判",
        progress=0.02,
    )
    semantic_probe: dict[str, Any] = {}
    try:
        semantic_probe = bindings.image_semantics(image_path, cfg, None)
    except Exception as exc:
        bindings.logger.warning(
            "image semantic preflight failed: %s",
            exc,
            exc_info=True,
        )
        semantic_probe = {
            "available": False,
            "reason": "semantic_preflight_failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    if bindings.looks_like_rietveld_refinement(semantic_probe):
        try:
            specialized = bindings.extract_rietveld_refinement(
                params,
                cfg,
                semantics=semantic_probe,
            )
            if specialized is not None:
                return specialized
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            semantic_probe["rietveld_preflight_error"] = message
            bindings.logger.warning(
                "Rietveld semantic extraction failed; continuing to generic "
                "MatCurvs chain: %s",
                message,
                exc_info=True,
            )
    bindings.write_tool_progress(
        progress_file,
        stage="curves_preflight",
        label="图型预判完成，正在定位图例和坐标轴",
        progress=0.08,
    )
    auto_axis_probe = (
        semantic_probe.get("axis_tick_hints")
        if isinstance(semantic_probe, dict)
        else None
    ) or {}

    repo = Path(cfg["repo_dir"])
    script = repo / cfg["script"]
    models = Path(cfg["models_dir"])
    if not script.exists():
        return bindings.degrade(
            params,
            f"MatCurvs 脚本不存在: {script}",
            cfg,
            attempts=0,
            curve_count=curve_count,
            progress_file=progress_file,
            auto_axis_probe=auto_axis_probe,
            semantic_probe=semantic_probe,
        )
    if not models.exists():
        return bindings.degrade(
            params,
            f"MatCurvs 权重目录不存在: {models}",
            cfg,
            attempts=0,
            curve_count=curve_count,
            progress_file=progress_file,
            auto_axis_probe=auto_axis_probe,
            semantic_probe=semantic_probe,
        )
    foreground_checkpoints = list(models.glob("mask2foremer*_best.pt"))
    if not foreground_checkpoints:
        count_resolution: dict[str, Any] = {}
        if curve_count is not None:
            official_count = max(1, int(curve_count))
            count_resolution = {
                "count": official_count,
                "source": "explicit_user",
                "confidence": 1.0,
                "basis": "request.curve_count",
            }
        else:
            semantic_count, semantic_resolution = (
                bindings.deterministic_curve_count(
                    image_path,
                    cfg,
                    semantic_probe,
                )
            )
            semantic_probe = bindings.apply_reference_stick_geometry_hint(
                semantic_probe,
                semantic_resolution.get("reference_stick_geometry"),
            )
            semantic_confidence = float(
                semantic_resolution.get("confidence") or 0.0
            )
            cached_count = bindings.cached_curve_count(image_path, cfg)
            if semantic_count is not None and semantic_confidence >= 0.82:
                official_count = int(semantic_count)
                count_resolution = dict(semantic_resolution)
                if cached_count is not None:
                    count_resolution["cached_candidate"] = int(cached_count)
            elif cached_count is not None:
                official_count = cached_count
                count_resolution = {
                    "count": cached_count,
                    "source": "saved_count_cache",
                    "confidence": 0.9,
                    "basis": "verified_cache",
                }
                if semantic_count is not None:
                    count_resolution["deterministic_candidate"] = int(
                        semantic_count
                    )
            else:
                official_count = semantic_count
                count_resolution = semantic_resolution
        explicit_vision_count = str(
            curve_count_source or "auto"
        ).lower() in {"vision", "vision_model", "vlm", "qwen", "qwen-vl"}
        if official_count is None and explicit_vision_count:
            primary_model = str(
                cfg.get("count_primary_model", "qwen2.5-vl-7b")
            )
            counted = bindings.count_chart_curves(
                image_path,
                model=primary_model,
            )
            official_count = counted.get("result", {}).get("curve_count")
            verifier_model = str(
                cfg.get("count_verifier_model", "qwen3-vl-4b")
            )
            if official_count is None and verifier_model != primary_model:
                verified = bindings.count_chart_curves(
                    image_path,
                    model=verifier_model,
                )
                official_count = verified.get("result", {}).get(
                    "curve_count"
                )
            count_resolution = {
                "count": official_count,
                "source": "vision_model_optional",
                "confidence": 0.75 if official_count else 0.0,
                "basis": primary_model,
            }
        if official_count is None:
            official_count = 0
            count_resolution = {
                "count": None,
                "source": "deterministic_insufficient",
                "confidence": 0.0,
                "basis": "no_colour_or_legend_evidence",
            }
        params["count_resolution"] = count_resolution
        local_foreground = Path(
            str(cfg.get("foreground_checkpoint", ""))
        )
        axis_checkpoint = Path(str(cfg.get("axis_checkpoint", "")))
        legend_checkpoint = Path(str(cfg.get("legend_checkpoint", "")))
        if not legend_checkpoint.is_file():
            legend_checkpoint = Path(cfg.get("models_dir", "")) / "legend.pt"
        if (
            cfg.get("official_hybrid_enabled", True)
            and official_count
            and local_foreground.is_file()
            and axis_checkpoint.is_file()
        ):
            try:
                from matcurvs_patch.official_pipeline import run_official_hybrid

                output_root = Path(cfg["output_root"])
                output_root.mkdir(parents=True, exist_ok=True)
                run_id = output_id or (
                    f"{img.stem[:24]}_{uuid.uuid4().hex[:6]}"
                )
                out_dir = output_root / f"{run_id}_official_hybrid"
                official = run_official_hybrid(
                    img,
                    foreground_checkpoint=local_foreground,
                    axis_checkpoint=axis_checkpoint,
                    legend_checkpoint=legend_checkpoint,
                    output_dir=out_dir,
                    explicit_curve_count=int(official_count),
                    rapid_ocr_python=str(cfg.get("rapid_ocr_python", "")),
                    rapid_ocr_script=str(cfg.get("rapid_ocr_script", "")),
                    paddle_ocr_python=str(cfg.get("paddle_ocr_python", "")),
                    paddle_ocr_script=str(cfg.get("paddle_ocr_script", "")),
                    paddle_ocr_det_model=str(
                        cfg.get("paddle_ocr_det_model", "")
                    ),
                    paddle_ocr_rec_model=str(
                        cfg.get("paddle_ocr_rec_model", "")
                    ),
                    paddle_ocr_cache_home=str(
                        cfg.get("paddle_ocr_cache_home", "")
                    ),
                    foreground_threshold=float(
                        cfg.get("foreground_threshold", 0.25)
                    ),
                )
                summary, engine = bindings.summarize_extraction(
                    Path(official["extraction_file"]),
                    out_dir,
                    bool(cfg["use_postprocess"]),
                )
                foreground_fraction = float(
                    official["payload"].get("foreground_fraction", 0.0)
                )
                n_curves = int(summary["n_curves"])
                point_counts = [
                    len(curve.get("pixel_points", []))
                    for curve in summary.get("curves", [])
                ]
                quality_pass = (
                    n_curves == int(official_count)
                    and n_curves > 0
                    and foreground_fraction
                    <= float(
                        cfg.get(
                            "official_hybrid_max_foreground_fraction",
                            0.08,
                        )
                    )
                    and all(count >= 8 for count in point_counts)
                )
                if quality_pass:
                    summary["official_hybrid"] = official["metadata"]
                    summary["official_hybrid_quality"] = {
                        "foreground_fraction": foreground_fraction,
                        "point_counts": point_counts,
                        "passed": True,
                    }
                    summary["curve_completeness"] = (
                        bindings.require_nonempty_curve_points(
                            summary.get("curves") or [],
                            "matcurvs_official_hybrid",
                        )
                    )
                    summary["engine"] = "matcurvs_official_hybrid"
                    summary["method"] = (
                        "official_axis_legend_separation_calibration"
                        "+local_foreground_weights"
                    )
                    summary["method_components"] = [
                        "axis_yolo",
                        "legend_detection",
                        "foreground_separation",
                        "axis_ocr_calibration",
                    ]
                    summary["provenance"] = {
                        "engine": "matcurvs_official_hybrid",
                        "foreground_checkpoint": str(local_foreground),
                        "axis_checkpoint": str(axis_checkpoint),
                        "legend_checkpoint": str(legend_checkpoint),
                    }
                    summary["fallback_used"] = False
                    summary["fallback_tool"] = None
                    status, quality_reasons = bindings.local_curve_status(
                        summary,
                        "matcurvs_official_hybrid",
                    )
                    if not (summary.get("calibration") or {}).get(
                        "y_axis_calibrated",
                        False,
                    ):
                        summary["limitations"] = [
                            "intensity y axis is pixel/relative when no numeric ticks exist"
                        ]
                    caveat = (
                        "使用本地 MatCurvs official-hybrid 路线提取曲线："
                        "Axis YOLO/OCR + 图例/前景分离 + 本地 foreground 权重"
                    )
                    if status == "degraded":
                        caveat += "；当前标定或曲线完整性仍需复核"
                    return bindings.result(
                        "extract_curves",
                        params,
                        summary,
                        "matcurvs_official_hybrid",
                        caveat,
                        status=status,
                        attempts=0,
                        degradation_reasons=quality_reasons,
                    )
                official_error = (
                    "official hybrid quality gate failed: "
                    f"curves={n_curves}/{official_count}, "
                    f"foreground_fraction={foreground_fraction:.4f}, "
                    f"point_counts={point_counts}"
                )
            except Exception as official_exc:
                official_error = str(official_exc)
        else:
            official_error = "official hybrid prerequisites unavailable"
        return bindings.degrade(
            params,
            (
                "官方前景 checkpoint 未发布；official hybrid 失败: "
                + official_error
            ),
            cfg,
            attempts=0,
            curve_count=official_count or None,
            progress_file=progress_file,
            auto_axis_probe=auto_axis_probe,
            semantic_probe=semantic_probe,
        )

    chain = bindings.build_chain(cfg, curve_count_source)
    output_root = Path(cfg["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = output_id or f"{img.stem[:24]}_{uuid.uuid4().hex[:6]}"
    total_attempts = 0
    last_error = "unknown"

    for source_name in chain:
        if source_name == "cached" and not cfg.get("cache_file"):
            last_error = "cached source requires matcurvs.cache_file"
            continue
        if source_name == "gemini" and not (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        ):
            last_error = (
                "gemini source requires GEMINI_API_KEY/GOOGLE_API_KEY"
            )
            continue

        out_dir = output_root / f"{run_id}_{source_name}"
        cmd = [
            sys.executable,
            str(script),
            "--image",
            str(img),
            "--models",
            str(models),
            "--output",
            str(out_dir),
            "--curve-count-source",
            source_name,
        ]
        if pixel_only:
            cmd.append("--pixel-only")
        if curve_count is not None:
            cmd += ["--curve-count", str(max(1, int(curve_count)))]
        if source_name == "cached" and cfg.get("cache_file"):
            cmd += ["--curve-count-cache", str(cfg["cache_file"])]

        for attempt in range(1, int(cfg["max_tries"]) + 1):
            total_attempts += 1
            try:
                child_env = os.environ.copy()
                repo_src = str(repo / "src")
                existing_pythonpath = child_env.get("PYTHONPATH")
                child_env["PYTHONPATH"] = (
                    f"{repo_src}{os.pathsep}{existing_pythonpath}"
                    if existing_pythonpath
                    else repo_src
                )
                proc = subprocess.run(
                    cmd,
                    cwd=str(repo),
                    capture_output=True,
                    text=True,
                    timeout=float(cfg["timeout_sec"]),
                    env=child_env,
                )
                if proc.returncode != 0:
                    last_error = (
                        proc.stderr or proc.stdout or "nonzero exit"
                    ).strip()[-800:]
                else:
                    extraction = out_dir / "extraction.json"
                    if extraction.exists():
                        summary, engine = bindings.summarize_extraction(
                            extraction,
                            out_dir,
                            bool(cfg["use_postprocess"]),
                        )
                        if summary["n_curves"] > 0:
                            return bindings.result(
                                "extract_curves",
                                params,
                                summary,
                                engine,
                                "MatCurvs 曲线提取成功"
                                + (
                                    "（已后处理）"
                                    if cfg["use_postprocess"]
                                    else ""
                                ),
                                status="ok",
                                attempts=total_attempts,
                            )
                        last_error = "extraction.json 中没有曲线"
                    else:
                        last_error = "run_chart.py 未产出 extraction.json"
            except subprocess.TimeoutExpired:
                last_error = f"timeout after {cfg['timeout_sec']}s"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < int(cfg["max_tries"]):
                if not bindings.retryable_process_error(last_error):
                    break
                delay = min(
                    30.0,
                    float(cfg["backoff_sec"])
                    * (2 ** max(0, attempt - 1)),
                )
                time.sleep(
                    delay
                    + random.uniform(0.0, min(1.0, delay * 0.2))
                )

    return bindings.degrade(
        params,
        last_error,
        cfg,
        attempts=total_attempts,
        curve_count=curve_count,
        progress_file=progress_file,
        auto_axis_probe=auto_axis_probe,
        semantic_probe=semantic_probe,
    )
