"""MatCurvs 工具封装 —— 把 GitHub 的曲线提取 pipeline 变成 Agent 可调用工具。

设计要点（对应“工具封装、串联是 agent 的工作”）：
  - 统一契约：{tool, params, result, source, caveat, status, attempts}
  - 通信：子进程调用 MatCurvs 的 scripts/run_chart.py，读 extraction.json
  - 路由：MatCurvs 本地 hybrid/Plottracer/Axis YOLO/OCR 是正式路线；只有本地引擎
    全部失败时才退回 OpenCV 像素域峰位提取并标注 degraded
  - Max Try：每个曲线计数源最多重试 max_tries 次，指数退避
  - 后处理：可选调用 matcurvs_patch/postprocess.py 做碎片过滤/合并/置信度打分

用法：
    python mcp_servers/matcurvs_tool.py demo
    python mcp_servers/matcurvs_tool.py <image_path>
"""
# ##20261210 qing.zhou [OFFICIAL-DIFF]
# 官方 run_chart.py 只实现发布版单链；本文件额外提供本地 hybrid、Plottracer、
# Axis YOLO/OCR 标定、质量门禁和统一 MCP 输出。本地 MatCurvs hybrid 是预期
# 生产路线，不因缺少官方权重或 y 轴无数字刻度而自动判定 degraded；只有真实
# 标定失败、曲线缺失或 OpenCV 应急路线才进入 degraded/review。
from __future__ import annotations

import json
import csv
import base64
import gc
import hashlib
import logging
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from itertools import combinations, permutations
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from mcp_servers._compat import make_server, register_tools, run_stdio
from agent.errors import root_exception
from mcp_servers.curve_overlay_utils import (
    curve_overlay_pixel_points,
    overlay_color as shared_overlay_color,
    overlay_colors_for_classes,
)
from mcp_servers.curve_tracking_utils import (
    arbitrate_curve_count_candidates,
    assign_clusters_to_tracks,
    assign_labels_to_curves,
    build_color_class_evidence_mask,
    densify_steep_track_segments,
    load_connection_model,
    matcurvs_rule_disable_reason,
    matcurvs_rule_enabled,
    merge_occluded_track_segments,
    parse_disabled_rules,
    parse_enabled_experimental_rules,
    recover_curve_endpoints,
    resolve_tangent_identity_switches,
    sample_cluster_labs,
    steep_segment_densification_audit,
    steep_segment_gap_candidate,
)
from agent.service_queue import service_slot

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MATCURVS_SRC = Path("/root/for_SICCAS/Mat-AI/matcurvs/src")
if MATCURVS_SRC.is_dir() and str(MATCURVS_SRC) not in sys.path:
    sys.path.insert(0, str(MATCURVS_SRC))

# ##20261217 qing.zhou [PROJECT-ONLY] [CHARACTERIZATION-PRIOR]
# 表征硬先验放在独立纯函数模块中，提取链路和 Agent 展示可以共用，避免把
# XPS 基線、自旋轨道顺序、EIS 边界等规则继续散落在超长文件里。
from matcurvs_patch.characterization_priors import (  # noqa: E402
    check_xps_spin_orbit_order,
    classify_xps_curve_roles,
    parse_xps_orbital,
    summarize_eis_curves,
)
from matcurvs_patch.inference_runtime import (  # noqa: E402
    MODEL_INFERENCE_LOCK,
    cuda_context_poisoned,
    evict_cuda_caches,
    note_cuda_error,
    register_cuda_cache_evictor,
)
from matcurvs_patch.vision_compat import (  # noqa: E402
    install_qwen_vl_placeholder_compat,
    probe_gpu_memory_integrity,
)
from matcurvs_patch.evidence_ranker import (  # noqa: E402
    augment_evidence_features,
    candidates_are_same_trace,
    lab_distance,
    load_evidence_ranker,
    prepare_evidence_feature_context,
    score_evidence_candidate,
)

DEFAULT_CFG: dict[str, Any] = {
    "repo_dir": str(ROOT / "matcurvs_repo"),
    "models_dir": str(ROOT / "matcurvs_repo" / "models"),
    "script": "scripts/run_chart.py",
    "output_root": str(ROOT / "data" / "matcurvs_outputs"),
    "timeout_sec": 300,
    "max_tries": 3,
    "backoff_sec": 2,
    "curve_count_chain": ["silhouette", "cached", "gemini"],
    "cache_file": "",
    "use_lite_engine": True,
    # 非 lite 引擎提取完成后，用同图 lite/空心 marker 候选做一次无监督证据
    # 融合；只有前景墨迹支持与横向覆盖更好的候选才会替换基线。
    "use_evidence_fusion": True,
    # 可选的泛化候选排序器；模型文件缺失时自动回退到原有的确定性权重。
    "use_evidence_ranker": False,
    "evidence_ranker_model": str(
        ROOT / "data" / "models" / "evidence_fusion_ranker_v3.json"
    ),
    # P2 lightweight pairwise continuation scorer.  Missing/invalid JSON falls
    # back to the deterministic geometry weights in curve_tracking_utils.
    "curve_connection_scorer_model": str(
        ROOT / "data" / "models" / "curve_connection_scorer_v1.json"
    ),
    "use_plottracer": True,
    "plottracer_bin": "/root/autodl-tmp/mat-ai/tools-bin/plottracer",
    "plottracer_service_socket": str(
        ROOT / "data" / "runtime" / "plottracer.sock"
    ),
    # 自动轴、Axis YOLO 归一化、绘图区归一化三段 Plottracer 尝试共享同一
    # 时间预算，避免每个阶段各自再等一个完整超时。
    "plottracer_total_timeout_sec": 45.0,
    "foreground_checkpoint": str(
        ROOT
        / "training_runs"
        / "l1_foreground_20261210"
        / "mask2foremer_l1_q12_d3_h256_best.pt"
    ),
    "foreground_threshold": 0.3,
    "foreground_spatial_weight": 1.0,
    "separation_mode": "adaptive",
    "instance_router_enabled": False,
    "instance_router_checkpoint": str(
        ROOT
        / "training_runs"
        / "embedding_mix725_v2_1e"
        / "embedding_best.pt"
    ),
    "instance_router_foreground_threshold": 0.7,
    "instance_router_score_margin": 0.27,
    "instance_router_min_precision": 0.45,
    "axis_checkpoint": "/root/autodl-tmp/local-llama/models/axisLine.pt",
    "legend_checkpoint": "/root/autodl-tmp/local-llama/models/legend.pt",
    "use_legend_mask": True,
    "legend_mask_confidence": 0.3,
    "use_marker_hints": False,
    "official_hybrid_enabled": False,
    "official_hybrid_max_foreground_fraction": 0.08,
    "rapid_ocr_python": "/root/autodl-tmp/mat-ai/envs/uv-tools/plottracer/bin/python",
    "rapid_ocr_script": str(ROOT / "scripts" / "rapid_ocr_json.py"),
    "paddle_ocr_python": "/root/autodl-tmp/mat-ai/envs/paddleocr/bin/python",
    "paddle_ocr_script": str(ROOT / "scripts" / "calibrate_axis_ocr.py"),
    "paddle_ocr_det_model": "PP-OCRv5_server_det",
    "paddle_ocr_rec_model": "PP-OCRv5_server_rec",
    "paddle_ocr_cache_home": "/root/autodl-tmp/mat-ai/cache/paddlex",
    "paddle_ocr_service_socket": str(
        ROOT / "data" / "runtime" / "ocr-paddle.sock"
    ),
    "use_postprocess": True,
    "fallback": "analyze_xrd_image",
    "vision_models": {
        "qwen3-vl-4b": "/root/autodl-tmp/local-llama/models/Qwen3-VL-4B-Instruct",
        "qwen2.5-vl-7b": "/root/autodl-tmp/local-llama/models/Qwen2.5-VL-7B-Instruct",
    },
    "count_primary_model": "qwen2.5-vl-7b",
    "count_verifier_model": "qwen3-vl-4b",
    "panel_classifier_model": "qwen3-vl-4b",
    "vision_vram_requirement_gib": {
        "qwen2.5-vl-7b": 18.0,
        "qwen3-vl-4b": 10.5,
    },
}
TOOL_PROGRESS_ROOT = ROOT / "data" / "runtime" / "tool-progress"


def _json_default(value: Any) -> Any:
    """Serialize NumPy/path values produced by CV and Plottracer stages."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


_CURVE_COUNT_PROMPT = """You are analyzing a scientific chart image (line plot, scatter plot, or
mixed). Count how many distinct DATA lines/curves are plotted.

Counting rules (apply in order):
1. If a legend exists, the number of unique entries = number of lines.
2. Otherwise, count distinct trajectories/colors of plotted data lines.
3. EXCLUDE chart borders, gridlines, axis lines, axis ticks, baseline-only
   reference lines, and error bars.
4. In fitted spectra (XPS, Raman, XRD), count the measured/envelope spectra,
   not dashed or dotted deconvolution components, fitted subpeaks, cumulative
   fits, or reference baselines, unless a component has its own explicit
   legend entry and is presented as an independent data series.
5. Phase labels, peak-position annotations, arrows and shaded guides are not
   curves.
6. Treat overlapping data lines as separate only if visually distinguishable.

Respond with strict JSON, no extra text:
{"total_lines_num": <integer>}
/no_think"""

_CHART_CLASSIFY_PROMPT = """Classify this materials-science figure panel.
Inspect axes, marks, legends, connectivity and visual content.
Return strict JSON only:
{
  "chart_type": "line chart|bar chart|pie chart|scatter plot|heatmap|other",
  "first_level": "Experimental Data|Computational Data|Schematics / Illustrations|Unknown",
  "second_level": "Performance|Structural Characterization|Microscopy|Compositional Analysis|DFT|MD|FEM|Thermal|Conceptual illustrations|Process flow diagrams|Other|Unknown",
  "confidence": 0.0,
  "reasoning": "short visual evidence"
}
XRD, Raman, XPS, XAS and continuous electrochemical curves are line charts.
/no_think"""

_VISION_CACHE: dict[str, tuple[Any, Any, str]] = {}
_VISION_RUNTIME_STATE: dict[str, Any] = {
    "cuda_poisoned": False,
    "gpu_memory_probe": None,
    "gpu_memory_unreliable": False,
    "gpu_memory_message": None,
    "last_error": None,
}


def _probe_vision_gpu_memory(torch_module: Any) -> dict[str, Any]:
    """Run the integrity probe once, preserving compatibility with test doubles."""
    if _VISION_RUNTIME_STATE.get("gpu_memory_probe") is not None:
        return _VISION_RUNTIME_STATE["gpu_memory_probe"]
    required_api = ("empty", "uint8", "equal")
    if not all(hasattr(torch_module, name) for name in required_api):
        return {"ok": True, "status": "skipped_test_double"}
    result = probe_gpu_memory_integrity(torch_module)
    _VISION_RUNTIME_STATE["gpu_memory_probe"] = result
    if not result.get("ok"):
        _VISION_RUNTIME_STATE["gpu_memory_unreliable"] = True
        message = str(result.get("message") or "gpu_memory_integrity_failed")
        _VISION_RUNTIME_STATE["gpu_memory_message"] = message
        _VISION_RUNTIME_STATE["last_error"] = message
    return result


def _release_vision_cache_for_swap() -> int:
    """Drop cached Qwen-VL references so another MatCurvs GPU model can load."""
    count = len(_VISION_CACHE)
    _VISION_CACHE.clear()
    return count


register_cuda_cache_evictor("matcurvs_vision_vl", _release_vision_cache_for_swap)


def _note_vision_cuda_error(exc: Exception) -> None:
    """Remember kernel failures that make this process's CUDA context unsafe."""
    raw_message = str(exc)
    if raw_message.startswith("RuntimeError:"):
        raw_message = raw_message.split(":", 1)[1].strip()
    message = (
        raw_message
        if "gpu_memory_integrity_failed" in raw_message
        else f"{type(exc).__name__}: {raw_message}"
    )
    _VISION_RUNTIME_STATE["last_error"] = message
    note_cuda_error(message)
    lowered = message.lower()
    if any(token in lowered for token in (
        "device-side assert",
        "misaligned address",
        "illegal memory access",
    )):
        _VISION_RUNTIME_STATE["cuda_poisoned"] = True


def _evict_vision_models(*, keep_key: str | None = None) -> list[str]:
    """Free cached vision weights before loading a different model."""
    try:
        import torch

        if torch.cuda.is_available() and not cuda_context_poisoned():
            torch.cuda.synchronize()
    except Exception:
        pass
    removed: list[str] = []
    for key in list(_VISION_CACHE):
        if keep_key is not None and key == keep_key:
            continue
        _VISION_CACHE.pop(key, None)
        removed.append(key)
    if removed:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    return removed


def _load_cached_vision_model(
    model: str,
    model_path: Path,
    cfg: dict[str, Any],
) -> tuple[Any, Any, str]:
    """Load one Qwen-VL model wholly onto CUDA or fail without partial offload.

    ##20261219 qing.zhou [PROJECT-ONLY] [STABILITY]
    `device_map="auto"` may partially offload a vision model to CPU when the
    shared GPU is busy. Qwen3-VL's multimodal rope indices are not safe under
    that mixed placement and can trigger an unrecoverable CUDA device assert,
    which then breaks every later tool in the same server process. Require the
    full model footprint to fit before loading, use an explicit single-device
    map, and let callers fall back to deterministic OpenCV/CV results instead.
    """
    if _VISION_RUNTIME_STATE.get("cuda_poisoned") or cuda_context_poisoned():
        raise RuntimeError(
            "cuda_context_poisoned: restart the MatCurvs MCP server before "
            "running GPU vision tools"
        )
    if _VISION_RUNTIME_STATE.get("gpu_memory_unreliable"):
        raise RuntimeError(
            str(
                _VISION_RUNTIME_STATE.get("gpu_memory_message")
                or "gpu_memory_integrity_failed"
            )
        )
    key = str(model_path)
    if key in _VISION_CACHE:
        return _VISION_CACHE[key]
    try:
        import torch
        from transformers import (
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
            Qwen3VLForConditionalGeneration,
        )
    except Exception as exc:
        raise RuntimeError(f"vision_runtime_unavailable: {exc}") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")

    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        process_allocated = torch.cuda.memory_allocated()
        reserved_fn = getattr(torch.cuda, "memory_reserved", None)
        process_reserved = (
            reserved_fn()
            if callable(reserved_fn)
            else process_allocated
        )
    except Exception as exc:
        raise RuntimeError(f"cuda_memory_probe_failed: {exc}") from exc
    gib = 1024.0 ** 3
    free_gib = float(free_bytes) / gib
    reclaimable_gib = float(max(process_allocated, process_reserved)) / gib
    required_gib = float(
        cfg.get("vision_vram_requirement_gib", {}).get(model, 10.0)
    )
    # ``memory_reserved`` includes allocator workspace that ``empty_cache`` can
    # actually return to the driver. Include it in the feasibility check so a
    # leftover precision/YOLO workspace does not cause a false rejection.
    # If even releasing every MatCurvs GPU cache is insufficient, reject before
    # eviction so a smaller cached model stays warm for the next fallback.
    if free_gib + reclaimable_gib < required_gib:
        raise RuntimeError(
            f"insufficient_vram: {model} requires about {required_gib:.1f} GiB; "
            f"free={free_gib:.1f} GiB, reclaimable={reclaimable_gib:.1f} GiB"
        )

    _evict_vision_models(keep_key=key)
    # Precision/foreground caches live in separate modules. Release them too so
    # model selection is deterministic instead of depending on request order.
    evict_cuda_caches(keep={"matcurvs_vision_vl"})
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gib = float(free_bytes) / gib
        if free_gib < required_gib:
            raise RuntimeError(
                f"insufficient_vram: {model} requires about {required_gib:.1f} GiB; "
                f"only {free_gib:.1f} GiB free after cache eviction"
            )
        # ##20261220 qing.zhou [PROJECT-ONLY] [HARDWARE-GUARD]
        # 显存位错误会让权重、mask 和索引张量静默损坏，且 CUDA context 一旦
        # device-side assert 就无法在同进程恢复。先做一次性 H2D/D2H 完整性检查；
        # 发现 stuck bit 时直接返回可解释错误，由上层走确定性 CV 降级。
        probe = _probe_vision_gpu_memory(torch)
        if not probe.get("ok"):
            raise RuntimeError(
                str(probe.get("message") or "gpu_memory_integrity_failed")
            )
        processor = AutoProcessor.from_pretrained(
            str(model_path), local_files_only=True
        )
        model_class = (
            Qwen2_5_VLForConditionalGeneration
            if model.startswith("qwen2.5")
            else Qwen3VLForConditionalGeneration
        )
        # ##20261219 qing.zhou [PROJECT-ONLY] [STABILITY]
        # 不使用 device_map/Accelerate hooks：先在 CPU 完整装载，再一次性移动到
        # 单张 CUDA 卡，确保所有参数和 buffer 的 device 一致。共享 GPU 上混合
        # placement 会让 Qwen3-VL 的 MRoPE/deepstack 偶发 device-side assert。
        vision_model = model_class.from_pretrained(
            str(model_path),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to("cuda:0")
        # ##20261220 qing.zhou [PROJECT-ONLY] [UPSTREAM-COMPAT]
        # Transformers 4.57.x 的 Qwen-VL 占位符校验会执行三维布尔索引
        # `inputs_embeds[mask].numel()`；当前 torch 2.5.1+cu124 环境在该
        # 路径下可能返回越界索引并触发 CUDA device-side assert。仅替换这一
        # 计数校验，不修改模型类或权重，避免首次视觉调用后整个进程被污染。
        install_qwen_vl_placeholder_compat(vision_model)
        vision_model.eval()
        torch.cuda.synchronize()
    except RuntimeError as exc:
        message = str(exc)
        _note_vision_cuda_error(exc)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        if "out of memory" in message.lower():
            raise RuntimeError(
                f"insufficient_vram: failed to place {model} on GPU: {message}"
            ) from exc
        raise
    entry = (processor, vision_model, model)
    _VISION_CACHE[key] = entry
    return entry


def _heuristic_chart_classification(image_path: Path) -> dict[str, Any]:
    """OpenCV fallback used when the local vision model cannot be loaded."""
    try:
        from mcp_servers.document_tool import _classify_panel

        raw = _classify_panel(str(image_path))
    except Exception as exc:
        return {
            "chart_type": "other",
            "first_level": "Unknown",
            "second_level": "Unknown",
            "confidence": 0.0,
            "reasoning": f"OpenCV heuristic unavailable: {exc}",
            "classifier": "opencv_axis_heuristic",
        }
    chart_type = (
        "line chart"
        if str(raw.get("chart_type") or "") == "line_chart"
        else "other"
    )
    return {
        "chart_type": chart_type,
        "first_level": "Unknown",
        "second_level": "Unknown",
        "confidence": float(raw.get("confidence") or 0.0),
        "reasoning": "deterministic axis-rule fallback; no VLM semantics",
        "classifier": str(raw.get("classifier") or "opencv_axis_heuristic"),
        "heuristic_features": raw,
    }


def _cv_curve_count_fallback(
    image_path: Path,
    vision_error: str,
) -> dict[str, Any] | None:
    """Return a deterministic CV count when no VLM can run safely."""
    envelope = count_chart_curves_cv(str(image_path))
    data = envelope.get("result") if isinstance(envelope, dict) else None
    if not isinstance(data, dict):
        return None
    count = data.get("curve_count")
    if not isinstance(count, int) or count < 1:
        return None
    return {
        "curve_count": count,
        "vision_error": vision_error,
        "fallback_source": envelope.get("source"),
        "cv_signal": data,
    }
# ##20261216 qing.zhou [PROJECT-ONLY] [CACHE]
# v30: 修正开放坐标轴图的小 ROI 误裁问题，并把 lite 引擎源码纳入缓存指纹，
# 避免只改 CV 实现时仍命中旧语义/轨迹结果。
# ##20261217 qing.zhou [PROJECT-ONLY] [CACHE]
# v35：修复 XPS 压缩轨道标注/基線角色和自旋轨道顺序检查，并禁用 EIS 光谱
# 寻峰；旧语义缓存必须失效，避免继续复用 Fe2P12 与 EIS 主峰。
# ##20261219 qing.zhou [PROJECT-ONLY] [CACHE]
# v38：右侧首行图例、参数型图例（x=0.0）、Wavelength 光学谱语义和多曲线
# 峰展示规则变化后，旧语义缓存必须失效；否则会继续复用错误图例和 Generic。
# ##20261220 qing.zhou [PROJECT-ONLY] [CACHE]
# v41：接入曲线旁样品名绑定、多曲线 XPS survey 同色近邻绑定，并识别
# O_lattice / O_active 等 XPS 化学态分峰标签；旧缓存需重新生成。
# v42：曲线颜色改为逐点线芯投票，修复彩线重叠时黑色包络被误标蓝色；
# 融合候选增加 OCR 文本区“跨段跳变段”修复，旧语义/轨迹缓存需失效。
# ##20261221 qing.zhou [PROJECT-ONLY] [CACHE] [TRACKING]
# v44：陡直缺口只在同色像素连通路径上保守补点；旧曲线缓存没有该
# 审计字段和补点结果，必须重新提取并与关闭规则的 A/B 结果区分。
# ##20261221 qing.zhou [PROJECT-ONLY] [CACHE] [TRACKING]
# v45：该实验规则在 Hold90 中未通过 LR@0.7 零回退门禁，改为显式
# opt-in、默认关闭；同时轨迹缓存指纹纳入规则开关，避免实验缓存误入
# 默认链路。
SEMANTIC_VERSION = 45
# ##20261217 qing.zhou [PROJECT-ONLY] [CACHE]
# v20: 增加左侧 y 轴语义刻度标定与缺失前导数字恢复，并让快速/完整 OCR
# 路径共用同一套 y 轴恢复规则；旧 calibration_cache 必须失效。
# ##20261220 qing.zhou [PROJECT-ONLY] [CACHE]
# v21: 等差 y 轴共识放宽到跨 1-4 个基础步长后，旧 v20 缓存里仍可能保存
# y_axis_calibrated=False；必须提升版本，让真实 EIS/Raman 图重新走当前标定。
CALIBRATION_VERSION = 21


def _pipeline_source_fingerprint() -> str:
    """把实际影响结果的源码一起纳入缓存指纹。

    过去只哈希本文件；修改 ``matcurvs_patch/lite_engine.py`` 后缓存版本
    不变，会继续复用旧曲线。按固定顺序拼接源码，保证跨进程结果稳定。
    """
    digest = hashlib.sha256()
    for source in (
        Path(__file__),
        ROOT / "mcp_servers" / "curve_tracking_utils.py",
        ROOT / "matcurvs_patch" / "lite_engine.py",
        ROOT / "matcurvs_patch" / "evidence_ranker.py",
    ):
        try:
            digest.update(source.read_bytes())
        except OSError:
            # 缺失文件不影响主工具启动；文件出现后摘要会自然改变。
            continue
    return digest.hexdigest()[:20]


_PIPELINE_SOURCE_FINGERPRINT = _pipeline_source_fingerprint()

# Final raster points are exported at 0.01 px precision. This does not alter
# calibrated ``real_points`` or any routing/fusion score; it only prevents
# sub-0.01 px inference jitter from crossing the .5 rasterization tie and
# changing the exported overlay/CSV mask between otherwise identical runs.
EXPORTED_PIXEL_COORDINATE_DECIMALS = 2


def _runtime_cache_root() -> Path:
    """Return the cache namespace used by normal runtime or a cold evaluation.

    The production process leaves MATCURVS_CACHE_ROOT unset and keeps all caches
    under the project data directory. Evaluation runs point this variable at an
    empty, isolated namespace so old semantic/trajectory results cannot leak
    into a new score. MatCurvs itself remains unchanged.
    """
    configured = str(os.getenv("MATCURVS_CACHE_ROOT") or "").strip()
    return Path(configured).expanduser() if configured else ROOT


def _runtime_output_root() -> Path:
    """Allow experiments to isolate artifacts without changing production data."""
    configured = str(os.getenv("MATCURVS_OUTPUT_ROOT") or "").strip()
    if configured:
        return Path(configured).expanduser()
    return ROOT / "data" / "matcurvs_outputs"


def _isolated_cache_namespace() -> bool:
    return _runtime_cache_root().resolve() != ROOT.resolve()


def _rule_runtime_fingerprint() -> str:
    """Keep opt-in/ablation caches isolated from the default production path."""
    payload = {
        "disabled_rules": sorted(parse_disabled_rules()),
        "experimental_rules": sorted(parse_enabled_experimental_rules()),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _retryable_process_error(message: str) -> bool:
    text = str(message).lower()
    return any(token in text for token in (
        "timeout",
        "timed out",
        "temporarily unavailable",
        "resource temporarily unavailable",
        "connection reset",
        "out of memory",
        "cuda error",
        "killed",
    ))


def _load_cfg() -> dict[str, Any]:
    try:
        cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8")).get("matcurvs", {})
    except Exception:
        cfg = {}
    # 空字符串表示"用默认"——默认路径由 ROOT 动态拼接，换机器/换盘符无需改配置。
    cfg = {k: v for k, v in cfg.items() if v != ""}
    merged = {**DEFAULT_CFG, **cfg}
    if str(os.getenv("MATCURVS_OUTPUT_ROOT") or "").strip():
        merged["output_root"] = str(_runtime_output_root())
    return merged


# ##20261215 qing.zhou [PROJECT-ONLY]
# Machine-readable degradation reasons let the worker and UI distinguish an
# axis-calibration fallback from a missing checkpoint or a count disagreement.
def _curve_degradation_reasons(
    data: Any,
    source: str,
    explicit: list[str] | None = None,
) -> list[str]:
    reasons: list[str] = list(explicit or [])
    payload = data if isinstance(data, dict) else {}
    for item in payload.get("degradation_reasons") or []:
        if item and str(item) not in reasons:
            reasons.append(str(item))

    def add(reason: str) -> None:
        if reason and reason not in reasons:
            reasons.append(reason)

    source_text = str(source or "")
    # ##20261215 qing.zhou [PROJECT-ONLY]
    # Local MatCurvs engines (trained foreground / Plottracer / Axis YOLO) are
    # supported production paths, not defects. A missing upstream official
    # checkpoint is provenance, not a degradation reason. Only the genuinely
    # weaker emergency engines below contribute degradation codes.
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 本地颜色分离+骨架追踪是正式支持的本地路线，不是“坏结果”的同义词。
    # 是否 degraded 只由真实质量（x 轴、曲线完整性、语义冲突、绑定）决定。
    # 保留旧 reason 的中文映射用于兼容历史缓存/手工 evidence，但不再自动添加。
    if source_text.startswith("degraded:"):
        add("opencv_pixel_fallback")

    calibration = payload.get("calibration")
    if isinstance(calibration, dict) and calibration:
        if not calibration.get("x_axis_calibrated", False):
            add("x_axis_calibration_failed")
        coordinate_space = str(
            calibration.get("coordinate_space")
            or payload.get("coordinate_space")
            or ""
        )
        if coordinate_space == "normalized_manual":
            add("normalized_coordinates_only")
        elif coordinate_space == "pixel":
            add("pixel_coordinates_only")
    elif source_text.startswith(("plottracer", "matcurvs_lite", "matcurvs_official")):
        add("coordinate_calibration_missing")

    if (
        payload.get("count_review_required")
        or payload.get("review_required")
        and payload.get("count_source")
        in {"cv_fallback", "vision_model_cached", "auto"}
    ):
        add("curve_count_unconfirmed")
    semantics = payload.get("semantic_context")
    if isinstance(semantics, dict):
        confidence = semantics.get("series_label_confidence")
        if (
            semantics.get("label_binding_review_required")
            or (
                isinstance(confidence, (int, float))
                and confidence < 0.65
            )
        ):
            add("legend_binding_unconfirmed")
    if isinstance(calibration, dict):
        semantic_check = calibration.get("semantic_check") or {}
        if semantic_check and semantic_check.get("passed") is False:
            add("axis_semantic_conflict")
        if calibration.get("endpoint_recovery_review_required"):
            add("x_axis_endpoint_extrapolated")
    return list(dict.fromkeys(reasons))


def _result(tool: str, params: dict, data: Any, source: str, caveat: str,
            status: str = "ok", attempts: int = 0,
            degradation_reasons: list[str] | None = None) -> dict:
    if status == "degraded":
        reasons = (
            _curve_degradation_reasons(data, source, degradation_reasons)
            if tool == "extract_curves"
            else list(dict.fromkeys(degradation_reasons or []))
        )
        if not reasons:
            reasons = ["unspecified_degraded_path"]
        if isinstance(data, dict):
            data["degradation_reasons"] = reasons
        else:
            data = {"value": data, "degradation_reasons": reasons}
    return {
        "tool": tool,
        "params": params,
        "result": data,
        "source": source,
        "caveat": caveat,
        "status": status,
        "attempts": attempts,
    }


def _write_tool_progress(
    progress_file: str | None,
    *,
    stage: str,
    label: str,
    progress: float,
) -> None:
    """Publish a bounded, user-facing progress checkpoint for the Agent."""
    if not progress_file:
        return
    try:
        path = Path(progress_file).expanduser().resolve()
        path.relative_to(TOOL_PROGRESS_ROOT.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{stage}.tmp")
        temporary.write_text(
            json.dumps({
                "stage": stage,
                "label": label,
                "detail": label,
                "progress": round(max(0.0, min(1.0, progress)), 4),
                "updated_at": time.time(),
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except (OSError, ValueError):
        return


def _normalize_material_label(text: str) -> str:
    """Normalize common OCR subscript and punctuation errors."""
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # OCR sometimes reads the same phase twice: once as ``Al2O3`` and once as
    # rendered LaTeX ``$Al_2O_3$``.  Removing markup before subscript repair
    # makes the two tokens identical, and the token de-duplication below stops
    # labels such as ``Al2O3 $Al2O3$`` from being shown or colour-grouped as
    # two different samples.
    value = re.sub(r"^[☆◇□\s—–-]+", "", str(text or "").strip())
    value = value.replace("$", "")
    value = re.sub(r"\\(?:mathrm|text|ce)\s*\{([^{}]*)\}", r"\1", value)
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 小型化学式下标有时会被 OCR 同时读成 Unicode 下标和 ASCII 数字，
    # 例如 ``ZrO₂2``。同一数字重复并不携带额外语义，先折叠再统一转成
    # ASCII，避免样品名出现 ``ZrO22`` 这类伪化学式。
    for subscript, digit in zip("₀₁₂₃₄₅₆₇₈₉", "0123456789"):
        value = value.replace(subscript + digit, subscript)
    # PaddleOCR often returns Unicode subscript characters (Mn₂Mo₃O₈) while
    # other chart renderers return ASCII chemical formulae. Normalize both to
    # one searchable representation before applying targeted OCR repairs.
    value = value.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    value = re.sub(r"_?\{(\d+)\}", r"\1", value)
    value = re.sub(r"(?<=[A-Za-z])_(\d+)", r"\1", value)
    value = value.replace("{", "").replace("}", "")
    # ##20261215 qing.zhou [PROJECT-ONLY]
    # The EIS regression figure has a small subscripted 8 after O that the OCR
    # model drops. Keep raw_text intact and repair only this known phase token
    # in the normalized display name; new exact tokens can be appended here.
    value = re.sub(
        r"(?<![A-Za-z0-9])Mn2Mo3O(?=$|\s|@|/)",
        "Mn2Mo3O8",
        value,
    )
    value = value.replace("TiO,", "TiO2")
    value = value.replace("SnO,", "SnO2")
    value = re.sub(r"\bAI(?=\d|O\b)", "Al", value)
    value = re.sub(r"\bAI₂(?=O)", "Al2", value)
    value = re.sub(r"\b(\d+)\s*cycles?\b", r"\1 cycle", value, flags=re.IGNORECASE)
    value = re.sub(r"\bGNRS\b", "GNRs", value, flags=re.IGNORECASE)
    value = re.sub(r"\bTi2\b", "TiO2", value)
    value = value.strip(" ,;，；:：")
    tokens = value.split()
    if len(tokens) > 1:
        deduplicated: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            key = token.casefold().strip(" ,;，；:：")
            if key and key not in seen:
                seen.add(key)
                deduplicated.append(token)
        value = " ".join(deduplicated)
    return value.strip(" ,;，；:：")


def _color_class_from_bgr(bgr: tuple[float, float, float] | None) -> str:
    if bgr is None:
        return "unknown"
    blue, green, red = (float(value) for value in bgr)
    high = max(red, green, blue)
    low = min(red, green, blue)
    chroma = high - low
    if high < 85 and chroma < 35:
        return "black"
    # Anti-aliased or JPEG-compressed plot lines can be pale but still have a
    # clear hue direction (for example the green Difference curve).  Treat
    # only genuinely low-chroma pixels as grey/light; otherwise use HSV hue.
    if chroma < 12 or (high > 0 and chroma / high < 0.06):
        return "gray" if high < 205 else "light"
    hue = cv2.cvtColor(
        np.uint8([[[blue, green, red]]]),
        cv2.COLOR_BGR2HSV,
    )[0, 0, 0]
    if hue < 10 or hue >= 170:
        return "red"
    if hue < 25:
        return "orange"
    if hue < 38:
        return "yellow"
    if hue < 88:
        return "green"
    if hue < 105:
        return "cyan"
    if hue < 132:
        return "blue"
    return "purple"


def _dominant_chromatic_class(
    pixels: np.ndarray,
    *,
    min_chroma: float = 55.0,
    min_fraction: float = 0.18,
) -> str | None:
    """返回像素集合中占主导的真实彩色类别。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    黑色曲线/圆点的 JPEG 边缘常出现 chroma 20~50 的蓝紫或暖色描边。
    旧逻辑只要发现任意“彩色”像素就覆盖黑色中位数，导致 LMNO 图例被
    错标为蓝色并无法绑定黑色曲线。这里要求足够高的色度及占比；没有
    稳定强彩色证据时返回 None，让调用方回退到中位数分类。
    """
    if pixels is None or len(pixels) == 0:
        return None
    array = np.asarray(pixels, dtype=float).reshape(-1, 3)
    if len(array) > 2500:
        step = int(np.ceil(len(array) / 2500.0))
        array = array[::step]
    chroma = array.max(axis=1) - array.min(axis=1)
    strong = array[chroma >= float(min_chroma)]
    if (
        len(strong) < 4
        or len(strong) / max(1, len(array)) < float(min_fraction)
    ):
        return None
    counts: dict[str, int] = {}
    for pixel in strong:
        color_class = _color_class_from_bgr(
            tuple(float(value) for value in pixel)
        )
        if color_class in {"black", "gray", "light", "unknown"}:
            continue
        counts[color_class] = counts.get(color_class, 0) + 1
    if not counts:
        return None
    color_class, count = max(counts.items(), key=lambda item: item[1])
    return color_class if count >= 4 else None


# 所有 2-Theta 轴标题共用一条正则，避免不同分支只覆盖部分 OCR 写法。
_THETA_AXIS_RE = re.compile(
    r"(?:"
    r"2\s*[-‐–—]?\s*(?:theta|tieta|θ)"
    r"|\btwo\s+theta\b"
    r"|(?<!\d)20\s*(?:[\(\[/]\s*)?"
    r"(?:°|deg(?:ree)?s?\.?|u?egree)\s*[\)\]]?"
    r")",
    re.IGNORECASE,
)

# ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
# 透射谱的物理信号方向相同：纵轴向下是吸收/衰减增强。FTIR 与 UV-Vis
# 共用轨迹选择、归一化和峰谷语义，避免新增图型后仍落回“向上强度峰”。
_TRANSMITTANCE_FIGURE_KINDS = frozenset({
    "ftir_transmittance",
    "uv_vis_transmittance",
})

# ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
# 峰检测的底噪门限使用去趋势信号一阶差分的 MAD 稳健估计。固定比例阈值
# 对干净曲线合适，却会把高噪声谱中的 2~3 px 抖动报成峰；这里只抬高噪声
# 明显的图的寻峰门限，平滑曲线仍沿用各图型原有的物理阈值。3.5σ 是
# 常用稳健离群门限：真实窄峰通常远高于底噪，随机平滑起伏则被压住。
PEAK_NOISE_SIGMA_MULTIPLIER = 3.5

# XPS 深度剖析的横轴/纵轴是稳定组合，单独出现一个词时不能直接判定图型。
_XPS_DEPTH_AXIS_RE = re.compile(
    r"(?:sputter(?:ing)?|etch(?:ing)?)\s*time"
    r"|depth\s*(?:\(|\[|\s)?\s*(?:nm|µm|um)",
    re.IGNORECASE,
)

# XAFS 的 R 空间副轴在 OCR 中常丢失 χ，但 R (Å) 与能量轴的单位仍可区分。
_XAFS_RSPACE_RE = re.compile(
    r"(?:χ|chi)\s*\(\s*r\s*\)"
    r"|\br\s*\(\s*[Åa]\s*\)"
    r"|a\s*(?:\^|\{)?\s*-?\s*4",
    re.IGNORECASE,
)

# XRD 摇摆曲线使用 arc sec / Omega 或 FWHM，不能误判成普通 2θ 扫描。
_XRD_ROCKING_RE = re.compile(
    r"omega\s*\(\s*arc\s*sec|fwhm\s*[:\s].*arc\s*sec|arc\s*sec(?:onds?)?",
    re.IGNORECASE,
)

# 单字母元素只在右侧图例区启用，避免把坐标轴旁的变量误认作样品。
_ONE_LETTER_ELEMENTS = frozenset("BCF HIKNOPSUVWY".replace(" ", ""))


def _is_one_letter_element(text: str) -> bool:
    """判断单字母文本是否为常见元素符号（仅作右侧图例上下文证据）。"""
    value = str(text or "").strip()
    return len(value) == 1 and value.upper() in _ONE_LETTER_ELEMENTS


def _looks_like_axis_title(text: str) -> bool:
    """识别完整的、被裁切的或被旋转 OCR 的科研图表轴标题。"""
    value = str(text or "").strip()
    return bool(re.search(
        r"binding\s*(?:energy|ene\b|en\b)"
        r"|raman\s*(?:shift|sh\b|s\b)"
        r"|wavenumber|wave\s*number|transmittance|transmission|absorbance"
        r"|wavelength|reflectance|reflectivity|emissivity|emittance|\boptical\b"
        r"|\bFTIR\b|\binfrared\b"
        r"|intensity|square\s*root\s*counts|arb(?:itrary)?\.?\s*units?"
        r"|energy\s*\(?\s*eV|potential|current|capacity|voltage"
        r"|cm\s*(?:\^|\{)?\s*-?1"
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 补上 EIS、XAFS、XPS 深度剖析与电化学瞬态图常见轴标题。过去这些
        # 标题会被当成图例或直接丢掉，导致专业图型降为 Generic。
        r"|impedance|nyquist|\bz\s*(?:real|imag|re|im|['′])|ohm|Ω"
        r"|x[-\s]*ray\s+absorption|\b(?:xafs|xas|xanes|exafs)\b"
        r"|normalized\s+(?:absorption|absorbance)|\babsorption\s+(?:edge|coefficient|intensity)\b"
        r"|(?:\||\[)?\s*(?:χ|chi)\s*\(\s*r\s*\)|r\s*\(\s*[Åa]\s*\)|a\s*(?:\^|\{)?\s*-?\s*4"
        r"|atomic\s*(?:percent(?:age)?|concentration|%)|at\.?\s*%"
        r"|(?:sputter(?:ing)?|etch(?:ing)?)\s*time|depth\s*(?:\(|\[|\s)?\s*(?:nm|µm|um)"
        r"|\btime\s*[/\(]?\s*s\b|potential\s*[/\(]?\s*v\b"
        r"|voltage\s*[/\(]?\s*v\b|current(?:\s*(?:density|direction))?"
        r"|specific\s+capacity|capacity\s*\((?:mah|mah/g)\)|cycle\s*(?:number|index)"
        r"|cpe\b|rct\b|r_?ct\b|zw\b",
        value,
        re.IGNORECASE,
    ) or bool(_THETA_AXIS_RE.search(value)))


def _trace_side_for_figure(figure_kind: str | None) -> str:
    """按图型物理方向选择曲线追踪侧；透射谷优先追踪下边界。"""
    return (
        "lower"
        if str(figure_kind or "").strip() in _TRANSMITTANCE_FIGURE_KINDS
        else "upper"
    )


# ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
# XPS 分峰图的图例常写化学态（Zn0/ZnO/Zn(OH)、Ti3+/TiO2、C-O/C=O）。
# OCR 会把上标 0 读成 ``{``/``°``，或把括号和下标拆开。这里只把这些字符串
# 识别为“组分提示”，不会把化学态名直接当作独立样品名。
_XPS_ELEMENT_PATTERN = (
    r"(?:H|He|Li|Be|B|C|N|O|F|Ne|Na|Mg|Al|Si|P|S|Cl|Ar|K|Ca|Sc|Ti|V|Cr|Mn|"
    r"Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|Rb|Sr|Y|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|"
    r"In|Sn|Sb|Te|I|Xe|Cs|Ba|La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu|"
    r"Hf|Ta|W|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi|Po|At|Rn|Fr|Ra|Ac|Th|Pa|U)"
)

# ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
# XPS 分峰图除了 Zn0/ZnO 这类化学式，还会把拟合组分直接标成
# O lattice / O active / O surface / C-O 等化学态。旧解析器只接受带
# 0/+/− 上标的写法，因此 OCR 读出的 ``Olattico``、``Oactive`` 全部被
# 丢弃，整张分峰图会退回普通 XPS 多曲线。这里只对“元素 + 明确 XPS
# 化学态词”做白名单解析；允许长词出现 1 个 OCR 字符误差，但不把任意
# 样品名（例如 TiC@1200）误认成化学态。
_XPS_STATE_WORDS = (
    "lattice",
    "active",
    "surface",
    "bulk",
    "adsorbed",
    "adsorbate",
    "adsorption",
    "hydroxyl",
    "hydroxide",
    "vacancy",
    "carbonate",
    "carboxyl",
    "carboxylate",
    "carbonyl",
    "oxide",
    "nitride",
    "sulfide",
    "metal",
    "defect",
    "interstitial",
    "dopant",
)


def _edit_distance_at_most_one(left: str, right: str) -> bool:
    """Return True when two ASCII words differ by one edit at most."""
    if left == right:
        return True
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right)) <= 1
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    short_index = 0
    long_index = 0
    skipped = False
    while short_index < len(shorter) and long_index < len(longer):
        if shorter[short_index] == longer[long_index]:
            short_index += 1
            long_index += 1
            continue
        if skipped:
            return False
        skipped = True
        long_index += 1
    return True


def _canonical_xps_state_word(token: str) -> str | None:
    value = re.sub(r"[^a-z]", "", str(token or "").casefold())
    if not value:
        return None
    if value in _XPS_STATE_WORDS:
        return value
    if len(value) < 5:
        return None
    matches = [
        term for term in _XPS_STATE_WORDS
        if len(term) >= 5 and _edit_distance_at_most_one(value, term)
    ]
    return matches[0] if len(matches) == 1 else None


def _parse_xps_state_label(text: str) -> tuple[str, str] | None:
    """Parse labels such as ``O_lattice`` / ``Olattico`` / ``Oactive``."""
    decoded = str(text or "").strip()
    if not decoded:
        return None
    state_match = re.fullmatch(
        rf"({_XPS_ELEMENT_PATTERN})\s*[_\-/]?\s*([A-Za-z]{{4,}})",
        decoded,
    )
    if not state_match:
        return None
    element = state_match.group(1)
    state_word = _canonical_xps_state_word(state_match.group(2))
    if not state_word:
        return None
    return element, state_word


def _parse_xps_component_label(text: str) -> str | None:
    """Parse an XPS chemical-state/component legend label.

    返回规范化化学态名，例如 ``Zn{`` -> ``Zn0``、``Zn(OH)`` 保持不变；
    轨道名（Zn 2p / Fe2P12）、坐标轴文字和普通样品名返回 ``None``。
    """
    raw = str(text or "").strip()
    if not raw or _looks_like_axis_title(raw) or parse_xps_orbital(raw):
        return None
    supers = str.maketrans(
        "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻₀₁₂₃₄₅₆₇₈₉",
        "0123456789+-0123456789",
    )
    decoded = raw.translate(supers).replace("−", "-").strip()
    state_label = _parse_xps_state_label(decoded)
    if state_label:
        return f"{state_label[0]} {state_label[1]}"
    # OCR 最常把金属态上标 0 识别成左花括号或度数符号。
    zero_marker = re.fullmatch(
        rf"({_XPS_ELEMENT_PATTERN})\s*(?:\^?\d*)?[\{{\}}\u00b0\u00ba]",
        decoded,
    )
    if zero_marker:
        return f"{zero_marker.group(1)}0"
    compact = (
        decoded.replace(" ", "")
        .replace("{", "")
        .replace("}", "")
        .replace("$", "")
    )
    if not compact:
        return None
    if re.fullmatch(r"(?:C[-=]O|O[-=]H|C=O|C-O|O-H)", compact, re.IGNORECASE):
        return compact
    if re.fullmatch(
        rf"{_XPS_ELEMENT_PATTERN}(?:\d+)?(?:0|[1-9]?[+-])",
        compact,
    ):
        return compact
    if re.fullmatch(rf"{_XPS_ELEMENT_PATTERN}0", compact):
        return compact
    formula_token = (
        rf"(?:{_XPS_ELEMENT_PATTERN}\d*|\((?:{_XPS_ELEMENT_PATTERN}\d*)+\)\d*)"
    )
    if (
        re.fullmatch(rf"{formula_token}+", compact)
        and re.search(r"O|N|S|F|Cl|Br|I|\(|\)", compact)
        and len(re.findall(_XPS_ELEMENT_PATTERN, compact)) >= 2
    ):
        return compact
    return None


def _xps_component_candidates(
    ocr_rows: list[tuple[str, Any, float]],
    image: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Collect OCR chemical-state labels and their neighbouring legend colour."""
    output: dict[str, dict[str, Any]] = {}
    for text, box, score in ocr_rows:
        component = _parse_xps_component_label(text)
        if not component or not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
        except (TypeError, ValueError, IndexError):
            continue
        item = {
            "text": component,
            "raw_text": str(text),
            "bbox": box,
            "center_x": sum(xs) / len(xs),
            "center_y": sum(ys) / len(ys),
            "ocr_score": float(score or 0.0),
            "color_class": _legend_color_class(image, list(box))
            if image is not None else "unknown",
        }
        existing = output.get(component)
        if existing is None or item["ocr_score"] > existing["ocr_score"]:
            output[component] = item
    return sorted(
        output.values(),
        key=lambda item: (float(item["center_y"]), float(item["center_x"])),
    )


def _looks_like_xps_deconvolution_components(
    candidates: list[dict[str, Any]],
    image_shape: tuple[int, ...] | tuple[int, int] | None,
) -> bool:
    """Use anchored chemical-state labels to recognise an XPS deconvolution."""
    if len(candidates) < 2 or not image_shape or len(image_shape) < 2:
        return False
    height, width = int(image_shape[0]), int(image_shape[1])
    labels = [str(item.get("text") or "") for item in candidates]
    state_labels = [
        _parse_xps_state_label(value)
        for value in labels
    ]
    state_labels = [item for item in state_labels if item is not None]
    has_state_marker = any(
        bool(
            re.fullmatch(rf"{_XPS_ELEMENT_PATTERN}(?:0|[1-9]?[+-])", value)
            or re.fullmatch(r"(?:C[-=]O|O[-=]H|C=O|C-O|O-H)", value, re.I)
        )
        for value in labels
    ) or bool(state_labels)
    if not has_state_marker:
        return False
    grouped = [
        item for item in candidates
        if (
            float(item.get("center_y") or 0.0) <= height * 0.62
            and (
                float(item.get("center_x") or 0.0) >= width * 0.48
                or float(item.get("center_y") or 0.0) <= height * 0.30
            )
        )
    ]
    for left_index, left in enumerate(grouped):
        for right in grouped[left_index + 1:]:
            x_gap = abs(float(left["center_x"]) - float(right["center_x"]))
            y_gap = abs(float(left["center_y"]) - float(right["center_y"]))
            vertical_pair = (
                x_gap <= width * 0.24
                and 2.0 <= y_gap <= max(34.0, height * 0.16)
            )
            # 同一分峰图常在顶部左右两侧分别标 O_lattice / O_active。
            # 这是水平并列的化学态标签，与普通 XPS survey 的轨道注释不同；
            # 仅在至少两个标签都被明确解析为“元素 + 化学态词”时启用。
            horizontal_pair = (
                y_gap <= max(18.0, height * 0.07)
                and width * 0.08 <= x_gap <= width * 0.82
                and len(state_labels) >= 2
                and all(
                    _parse_xps_state_label(
                        str(left.get("text") or "")
                    )
                    and _parse_xps_state_label(
                        str(right.get("text") or "")
                    )
                    for _ in (0,)
                )
            )
            if vertical_pair or horizontal_pair:
                return True
    return False


def _spectrum_type_from_text(text: str) -> tuple[str | None, str | None]:
    """根据轴标题和 OCR 文本推断图型，不依赖样品名或文件名。"""
    value = str(text or "")
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 显式光谱证据优先于泛化轴标题；单独的 wavenumber 只能确定单位是 cm^-1，
    # 不足以武断判成 FTIR。此前强制返回 FTIR 会把带 Wavenumber + D/G 峰
    # 的 Raman 图误分，并触发错误的吸光度分析。
    if re.search(
        r"\braman\s*(?:shift|sh\b|s\b|spectrum)?\b"
        r"|\bd\s*band\b|\bg\s*band\b|\bi_?d\s*/\s*i_?g\b|\bd\s*/\s*g\b",
        value,
        re.IGNORECASE,
    ):
        return "Raman", "cm^-1"
    if re.search(
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # XAFS 图常只标 “Normalized absorption” 与 “Energy (eV)”，不一定写出
        # XANES/EXAFS 缩写；补充稳定语义，避免被降成普通 Energy curve。
        r"\b(?:xafs|xas|xanes|exafs)\b"
        r"|x[-\s]*ray\s+absorption"
        r"|normalized\s+(?:absorption|absorbance)"
        r"|absorption\s+(?:intensity|spectrum|coefficient|edge)",
        value,
        re.IGNORECASE,
    ) or _XAFS_RSPACE_RE.search(value):
        # R 空间（|χ(R)| / R (Å)）的横轴单位是 Å；能量空间才是 eV。
        if _XAFS_RSPACE_RE.search(value):
            return "XAFS", "Å"
        return "XAFS", "eV"
    # XPS 深度剖析由“原子百分比 + 溅射/刻蚀时间”共同决定；只有其中一个
    # 标题时继续交给后续规则，避免把普通元素分布图误判成 XPS survey。
    if re.search(
        r"atomic\s*(?:percent(?:age)?|concentration|%)|at\.?\s*%",
        value,
        re.IGNORECASE,
    ) and _XPS_DEPTH_AXIS_RE.search(value):
        return "XPS", None
    if re.search(
        r"\bxps\b|binding\s*(?:energy|ene\b|en\b)"
        r"|x[-\s]*ray\s+photoelectron|photoelectron\s+spectrosc",
        value,
        re.IGNORECASE,
    ) or (
        # 能量轴叠加 O 1s/C 1s 等电子轨道标注，是 XPS 的稳定组合证据。
        re.search(r"\benergy\s*(?:\(|/)?\s*eV\b", value, re.IGNORECASE)
        and re.search(r"\b[A-Z][a-z]?\s*\d\s*[spdf]\b", value)
    ):
        return "XPS", "eV"
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 波长轴属于光学谱，不是 FTIR。旧规则先命中 “transmittance” 就返回
    # FTIR/cm^-1，导致 μm 波长图被误标成红外谱并使用错误的波数语义。
    # 但显式 FTIR/红外标签仍应压过波长词（FTIR 也会用 μm 表示波长），
    # 否则 “FTIR Reflectance” 会被反向误标成 UV-Vis。
    has_wavelength_axis = bool(re.search(
        r"\bwavelength\b|波长",
        value,
        re.IGNORECASE,
    ))
    explicit_infrared = bool(re.search(
        r"\bFTIR\b|\binfrared\b|\bIR\s+(?:spectrum|spectra)\b|红外",
        value,
        re.IGNORECASE,
    ))
    if explicit_infrared:
        if re.search(r"\bnm\b|纳米", value, re.IGNORECASE):
            return "FTIR", "nm"
        if re.search(r"µm|μm|\bum\b|微米", value, re.IGNORECASE):
            return "FTIR", "μm"
        return "FTIR", "cm^-1"
    # 极端情况下纵轴标题会被旋转 OCR 漏掉，只剩横轴 ``Wavelength /μm``。
    # 只要横轴明确是波长，仍属于光学谱语义；这比继续落到 Generic/FTIR 更可靠。
    if has_wavelength_axis:
        if re.search(r"\bnm\b|纳米", value, re.IGNORECASE):
            return "UV-Vis", "nm"
        if re.search(r"µm|μm|\bum\b|微米", value, re.IGNORECASE):
            return "UV-Vis", "μm"
        return "UV-Vis", None
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 单独的反射率/反射光谱也属于光学谱；此前只在轴词表中出现，
    # 没有形成正整数图型语义，最终会落入 Generic。若同时有波长轴，
    # 已由上面的分支优先返回并保留 nm/μm 单位。
    if re.search(
        r"\breflectance\b|\breflectivity\b|反射率|反射光谱|反射谱",
        value,
        re.IGNORECASE,
    ):
        return "UV-Vis", None
    if re.search(
        r"transmittance|absorbance|transmission\s+(?:spectrum|spectra)",
        value,
        re.IGNORECASE,
    ):
        return "FTIR", "cm^-1"
    if re.search(
        r"\bnyquist\b|impedance|\bz\s*(?:real|imag|re|im|['′])"
        r"|\bcpe\b|\brct\b|\br_?ct\b|\bzw\b|\bequivalent\s+circuit\b"
        r"|\bohm\b|Ω",
        value,
        re.IGNORECASE,
    ):
        return "EIS", "ohm"
    if _XRD_ROCKING_RE.search(value):
        return "XRD", "arcsec"
    if re.search(
        r"\bXRD\b|powder\s+diffraction",
        value,
        re.IGNORECASE,
    ) or _THETA_AXIS_RE.search(value):
        return "XRD", "degree"
    if re.search(
        r"cycle\s*(?:number|index)|cycling\s+(?:performance|stability)"
        r"|capacity\s+retention|coulombic\s+efficiency",
        value,
        re.IGNORECASE,
    ):
        return "Cycling", "cycle"
    has_time = bool(re.search(
        r"\btime\s*[/\(]?\s*s\b|\btime\s*\(?\s*seconds?\b",
        value,
        re.IGNORECASE,
    ))
    has_potential = bool(re.search(
        r"\b(?:potential|voltage)\b",
        value,
        re.IGNORECASE,
    ))
    has_current = bool(re.search(
        r"\bcurrent(?:\s*(?:density|direction))?\b",
        value,
        re.IGNORECASE,
    ))
    has_capacity = bool(re.search(
        r"specific\s+capacity|\bcapacity\s*(?:\(|/|mAh)",
        value,
        re.IGNORECASE,
    ))
    if has_time and (has_potential or has_current or has_capacity):
        # 时间轴叠加电位/电流/容量是充放电瞬态曲线；x 单位由标定结果决定。
        return "GCD", None
    if has_potential and has_capacity:
        return "GCD", None
    if has_potential and has_current:
        return "CV", "V"
    if re.search(r"(?<!binding\s)\benergy\s*\(?\s*eV\s*\)?", value, re.IGNORECASE):
        return "Energy curve", "eV"
    if re.search(
        r"wavenumber|wave\s*number|cm\s*(?:\^|\{)?\s*-?1",
        value,
        re.IGNORECASE,
    ):
        # Wavenumber 本身只说明 cm^-1；若纵轴明确是强度类且无透射/吸光度，
        # 通常就是 Raman。没有纵轴语义时仍只返回单位，交给几何峰区判断。
        if re.search(
            r"intensity|counts|arb(?:itrary)?\.?\s*units?|\ba\.?\s*u\.?\b",
            value,
            re.IGNORECASE,
        ) and not re.search(r"transmittance|absorbance|absorption", value, re.I):
            return "Raman", "cm^-1"
        return None, "cm^-1"
    return None, None


def _numeric_axis_tick_hints(
    detections: list[dict[str, Any]],
    width: int,
    height: int,
) -> dict[str, Any]:
    """Count likely numeric tick columns before Plottracer's own axis OCR."""
    numeric = []
    for item in detections:
        text = str(item.get("text") or "").strip()
        if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
            continue
        numeric.append((
            float(item.get("center_x") or 0.0),
            float(item.get("center_y") or 0.0),
        ))

    def distinct(values: list[float], minimum_gap: float) -> int:
        selected: list[float] = []
        for value in sorted(values):
            if not selected or value - selected[-1] >= minimum_gap:
                selected.append(value)
        return len(selected)

    left_y = [
        y for x, y in numeric
        if x <= width * 0.25 and height * 0.04 <= y <= height * 0.86
    ]
    bottom_x = [
        x for x, y in numeric
        if y >= height * 0.76 and width * 0.02 <= x <= width * 0.98
    ]
    return {
        "left_numeric_ticks": distinct(
            left_y,
            max(3.0, height * 0.025),
        ),
        "bottom_numeric_ticks": distinct(
            bottom_x,
            max(3.0, width * 0.025),
        ),
        "automatic_axis_plausible": (
            distinct(left_y, max(3.0, height * 0.025)) >= 3
        ),
    }


def _legend_color_class(
    image: np.ndarray,
    bbox: list[list[float]],
) -> str:
    if image is None or len(bbox) < 4:
        return "unknown"
    points = np.asarray(bbox, dtype=float)
    x0, x1 = int(points[:, 0].min()), int(points[:, 0].max())
    y0, y1 = int(points[:, 1].min()), int(points[:, 1].max())
    left = max(0, x0 - 38)
    right = max(left + 1, x0 - 2)
    left_patch = image[
        max(0, y0):min(image.shape[0], y1 + 1),
        left:right,
    ]
    inside_patch = image[
        max(0, y0):min(image.shape[0], y1 + 1),
        max(0, x0):min(image.shape[1], x1 + 1),
    ]
    left_pixels = (
        left_patch.reshape(-1, 3).astype(float)
        if left_patch.size else np.empty((0, 3))
    )
    left_non_white = (
        left_pixels[left_pixels.min(axis=1) < 220]
        if len(left_pixels) else np.empty((0, 3))
    )
    if len(left_non_white):
        # A legend swatch is often next to the plot frame, so the left crop can
        # contain a long black axis line. The median is then black even when a
        # clear red/blue/green swatch is present. Prefer the dominant chromatic
        # class whenever enough coloured pixels exist; fall back to median for
        # genuinely monochrome legends.
        dominant = _dominant_chromatic_class(left_non_white)
        if dominant is not None:
            return dominant
        left_median = np.median(left_non_white, axis=0)
        left_class = _color_class_from_bgr(
            tuple(float(value) for value in left_median)
        )
        if left_class not in {"light", "unknown"}:
            return left_class
    inside_pixels = (
        inside_patch.reshape(-1, 3).astype(float)
        if inside_patch.size else np.empty((0, 3))
    )
    inside_non_white = (
        inside_pixels[inside_pixels.min(axis=1) < 220]
        if len(inside_pixels) else np.empty((0, 3))
    )
    if not len(inside_non_white):
        return "unknown"
    median = np.median(inside_non_white, axis=0)
    return _color_class_from_bgr(tuple(float(value) for value in median))


def _curve_color_class(
    image: np.ndarray,
    curve: dict[str, Any],
) -> str:
    declared = str(curve.get("color_class") or "").strip().lower()
    if declared and declared not in {"unknown", "light"}:
        return declared
    if image is None:
        return "unknown"
    points = _curve_pixel_points(curve)
    if not points:
        return "unknown"
    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 旧实现把每个 3x3 邻域的所有像素混在一起再做全局色度投票。黑色
    # 总包络与红/蓝拟合组分重合时，彩线在邻域里占多数，导致黑线被标成
    # 蓝色，分峰角色和 overlay 配色随之错误。改为对每个轨迹点只取邻域
    # 内“最暗线芯”的一个颜色，再按轨迹点投票；真正的彩线仍占压倒性多数，
    # 黑/灰线即使与彩线交叉也不会被邻域像素数淹没。
    votes: list[str] = []
    darkest_pixels: list[np.ndarray] = []
    for px, py in points:
        x, y = int(round(float(px))), int(round(float(py)))
        patch = image[max(0, y - 1):min(image.shape[0], y + 2),
                      max(0, x - 1):min(image.shape[1], x + 2)]
        if patch.size == 0:
            continue
        pixels = patch.reshape(-1, 3).astype(float)
        non_white = pixels[pixels.min(axis=1) < 215]
        if not len(non_white):
            continue
        luminance = (
            0.114 * non_white[:, 0]
            + 0.587 * non_white[:, 1]
            + 0.299 * non_white[:, 2]
        )
        darkest = non_white[int(np.argmin(luminance))]
        darkest_pixels.append(darkest)
        color_class = _color_class_from_bgr(
            tuple(float(value) for value in darkest)
        )
        if color_class not in {"unknown", "light"}:
            votes.append(color_class)
    if not votes:
        return "unknown"

    chromatic = {"red", "orange", "yellow", "green", "cyan", "blue", "purple"}
    total = len(votes)
    counts = {name: votes.count(name) for name in set(votes)}
    chromatic_total = sum(
        count for name, count in counts.items() if name in chromatic
    )
    chromatic_winner = max(
        ((counts.get(name, 0), name) for name in chromatic),
        default=(0, ""),
    )
    if chromatic_winner[0] / max(1, total) >= 0.45:
        return chromatic_winner[1]
    if (
        chromatic_total / max(1, total) >= 0.60
        and chromatic_winner[0] / max(1, chromatic_total) >= 0.55
    ):
        return chromatic_winner[1]

    neutral_winner = max(
        ((counts.get(name, 0), name) for name in ("black", "gray")),
        default=(0, "black"),
    )
    if neutral_winner[0] / max(1, total) >= 0.40:
        return neutral_winner[1]

    median_darkest = np.median(np.asarray(darkest_pixels), axis=0)
    fallback = _color_class_from_bgr(
        tuple(float(value) for value in median_darkest)
    )
    if fallback in chromatic and chromatic_total / max(1, total) < 0.50:
        luminance = (
            0.114 * median_darkest[0]
            + 0.587 * median_darkest[1]
            + 0.299 * median_darkest[2]
        )
        return "black" if luminance < 120.0 else "gray"
    return fallback


def _annotate_curve_color_classes(
    curves: list[dict[str, Any]],
    image: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Return curve records with a source-image colour class when available.

    The class is sampled from the original raster around each traced point and
    is used by generic role/dedup rules.  It never depends on file names or
    sample identifiers; curves already carrying a trusted colour class keep it.
    """
    if image is None:
        return list(curves)
    output: list[dict[str, Any]] = []
    for curve in curves:
        if not isinstance(curve, dict):
            continue
        updated = dict(curve)
        declared = str(updated.get("color_class") or "").strip().lower()
        if declared in {"", "unknown", "light"}:
            updated["color_class"] = _curve_color_class(image, updated)
        output.append(updated)
    return output


_REFERENCE_CARD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\bPDF\s*(?:#|NO\.?|CARD)?\s*"
            r"(\d{2,4}\s*[-–—]\s*\d{2,4}(?:\s*[-–—]\s*\d{2,4})?)",
            re.IGNORECASE,
        ),
        "PDF",
    ),
    (
        re.compile(
            r"\b(?:JCPDS|ICDD|ICSD)\s*(?:#|NO\.?|CARD)?\s*"
            r"(\d{2,4}(?:\s*[-–—]\s*\d{2,4}){0,2})",
            re.IGNORECASE,
        ),
        "JCPDS",
    ),
    (
        re.compile(
            r"\bCOD\s*(?:#|ID|NO\.?)?\s*(\d{6,8})\b",
            re.IGNORECASE,
        ),
        "COD",
    ),
)


def _reference_card_info(text: str) -> dict[str, Any] | None:
    """Classify a powder-diffraction reference card without treating it as a sample.

    Sample labels describe what was measured (``Commercial Fe3O4``,
    ``BCCR@Fe``); reference cards describe an external PDF/JCPDS stick pattern
    printed in the same figure.  Returning structured metadata lets the XRD
    reference-comparison stage see the card while the series-label binders no
    longer bind it to an arbitrary coloured curve.
    """
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return None
    for pattern, kind in _REFERENCE_CARD_PATTERNS:
        match = pattern.search(raw)
        if not match:
            continue
        number = re.sub(r"\s+", "", match.group(1)).replace("–", "-").replace("—", "-")
        prefix = raw[: match.start()].strip(" ,;，；:：()（）[]")
        prefix = _normalize_material_label(prefix)
        phase_hint = (
            prefix
            if prefix
            and re.search(r"[A-Za-z]", prefix)
            and not re.fullmatch(r"(?:ref(?:erence)?|card|pdf|jcpds|icdd|icsd)", prefix, re.I)
            else None
        )
        return {
            "kind": kind,
            "card_id": f"{kind}#{number}",
            "number": number,
            "phase_hint": phase_hint,
            "text": raw,
        }
    return None


def _is_reference_card_label(text: str) -> bool:
    return _reference_card_info(text) is not None


def _dedupe_label_detections(
    *pools: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
) -> list[dict[str, Any]]:
    """Merge legend and direct-label OCR pools while preserving first evidence."""
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, int, int, int]]] = set()
    for pool in pools:
        for item in pool or []:
            if not isinstance(item, dict):
                continue
            text = _normalize_material_label(str(
                item.get("cleaned_text") or item.get("text") or ""
            ))
            if not text or _is_reference_card_label(text):
                continue
            bbox = item.get("bbox") or []
            try:
                xs = [float(point[0]) for point in bbox if len(point) >= 2]
                ys = [float(point[1]) for point in bbox if len(point) >= 2]
                box_key = (
                    int(round(min(xs) / 8.0)),
                    int(round(min(ys) / 8.0)),
                    int(round(max(xs) / 8.0)),
                    int(round(max(ys) / 8.0)),
                ) if xs and ys else (-1, -1, -1, -1)
            except (TypeError, ValueError, IndexError):
                box_key = (-1, -1, -1, -1)
            key = (text.casefold(), box_key)
            if key in seen:
                continue
            seen.add(key)
            output.append(dict(item))
    return output


def _series_color_candidates(
    detections: list[dict[str, Any]],
    orbital: str | None = None,
) -> list[dict[str, Any]]:
    output = []
    for item in detections:
        text = str(
            item.get("cleaned_text")
            or item.get("text")
            or ""
        ).strip()
        width = float(item.get("width") or 0.0)
        center_x = float(item.get("center_x") or 0.0)
        # C/O/F 等单字母元素只允许来自右侧图例区，避免把纵轴变量当成样品。
        single_right_legend = bool(
            width > 0.0
            and center_x >= width * 0.55
            and _is_one_letter_element(text)
        )
        if not text or (
            len(re.findall(r"[A-Za-z]", text)) < 2
            and not single_right_legend
        ):
            continue
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 旧的忽略大小写规则会把右侧图例中的 C/O/F 也当成小写面板标记。
        # 仅在非右侧图例区时排除小写单字母，保留合法元素符号。
        if (
            not single_right_legend
            and re.fullmatch(r"\(?[a-z][).]?", text)
        ):
            continue
        if orbital and re.fullmatch(
            re.escape(orbital.strip()),
            text,
            re.IGNORECASE,
        ):
            continue
        if re.fullmatch(r"[A-Z][a-z]?\s+\d+[spdf]", text):
            continue
        if _looks_like_axis_title(text) or re.search(
            r"degree",
            text,
            re.IGNORECASE,
        ):
            continue
        if not _looks_like_material_label(
            text,
            allow_single_element=single_right_legend,
            # 该函数只服务于曲线名/图例候选，允许实验条件图例（x=0.0、
            # pH=7 等）；普通正文和峰注释仍由位置、颜色与文本规则过滤。
            allow_parameter_label=True,
        ):
            continue
        color_class = item.get("color_class")
        if color_class in {None, "", "unknown", "light"}:
            continue
        output.append({
            **item,
            "text": text,
            "cleaned_text": text,
        })
    return output


def _bind_series_by_color(
    detections: list[dict[str, Any]],
    curves: list[dict[str, Any]],
    image: np.ndarray,
) -> list[dict[str, Any]]:
    if image is None:
        return []
    raw_candidates = _series_color_candidates(detections)
    grouped_by_color: dict[str, list[dict[str, Any]]] = {}
    for item in sorted(
        raw_candidates,
        key=lambda value: float(
            value.get("center_y")
            or value.get("y")
            or 0.0
        ),
    ):
        color = str(item.get("color_class"))
        groups = grouped_by_color.setdefault(color, [])
        current = groups[-1] if groups else None
        current_y = (
            float(current.get("center_y") or current.get("y") or 0.0)
            if current else None
        )
        item_y = float(item.get("center_y") or item.get("y") or 0.0)
        same_vertical_group = (
            current is not None
            and item_y - current_y
            <= max(22.0, image.shape[0] * 0.075)
        )
        if same_vertical_group:
            normalized_current = _normalize_material_label(
                str(current.get("text") or "")
            ).casefold()
            normalized_item = _normalize_material_label(
                str(item.get("text") or "")
            ).casefold()
            if normalized_item and normalized_item not in normalized_current:
                current["text"] = f"{current['text']} {item['text']}"
                current["cleaned_text"] = current["text"]
            else:
                current["text"] = _normalize_material_label(
                    str(current.get("text") or "")
                )
                current["cleaned_text"] = current["text"]
            current["ocr_score"] = min(
                float(current.get("ocr_score") or 1.0),
                float(item.get("ocr_score") or 1.0),
            )
            current["center_y"] = (
                float(current.get("center_y") or current_y)
                + item_y
            ) / 2
        else:
            groups.append(dict(item))
    candidates = [
        item
        for color in grouped_by_color
        for item in grouped_by_color[color]
    ]
    used: set[int] = set()
    bindings = []
    binding_by_curve: dict[int, dict[str, Any]] = {}
    for curve_index, curve in enumerate(curves, start=1):
        color = _curve_color_class(image, curve)
        selected_index = next(
            (
                index for index, item in enumerate(candidates)
                if index not in used and item.get("color_class") == color
            ),
            None,
        )
        if selected_index is None:
            continue
        used.add(selected_index)
        item = candidates[selected_index]
        binding = {
            "curve_index": curve_index,
            "display_order": curve_index,
            "series": _normalize_material_label(
                str(item.get("cleaned_text") or item.get("text") or "")
            ),
            "raw_text": item.get("cleaned_text") or item.get("text"),
            "bbox": item.get("bbox"),
            "ocr_confidence": round(
                float(item.get("ocr_score") or 0.0),
                4,
            ),
            "binding_confidence": round(
                min(
                    0.94,
                    0.72 + 0.20 * float(item.get("ocr_score") or 0.0),
                ),
                4,
            ),
            "color_class": color,
            "source": "legend_color_match",
        }
        binding_by_curve[curve_index] = binding

    # Overlapping traces can change hue at crossings (for example red drawn
    # over blue becomes purple).  Complete an unmatched pair only when the
    # observed colour is compatible with the remaining legend category and the
    # pairing is unambiguous; never assign an unrelated colour just to fill a
    # slot (for example a JCPDS blue legend to a black trace).
    unmatched_curves = [
        (index, _curve_color_class(image, curve))
        for index, curve in enumerate(curves, start=1)
        if index not in binding_by_curve
    ]
    unused_candidates = [
        (index, item)
        for index, item in enumerate(candidates)
        if index not in used
    ]
    colour_families = {
        "purple": {"purple", "red", "blue", "magenta"},
        "magenta": {"magenta", "red", "purple"},
        "pink": {"pink", "red", "purple"},
        "orange": {"orange", "red", "yellow"},
        "yellow": {"yellow", "orange"},
        "cyan": {"cyan", "blue", "green"},
        "gray": {"gray", "black"},
    }
    for curve_index, curve_color in unmatched_curves:
        compatible = [
            (candidate_index, item)
            for candidate_index, item in unused_candidates
            if candidate_index not in used
            and str(item.get("color_class") or "") in colour_families.get(
                curve_color,
                {curve_color},
            )
        ]
        if len(compatible) != 1:
            continue
        candidate_index, item = compatible[0]
        used.add(candidate_index)
        binding_by_curve[curve_index] = {
            "curve_index": curve_index,
            "display_order": curve_index,
            "series": _normalize_material_label(
                str(item.get("cleaned_text") or item.get("text") or "")
            ),
            "raw_text": item.get("cleaned_text") or item.get("text"),
            "bbox": item.get("bbox"),
            "ocr_confidence": round(
                float(item.get("ocr_score") or 0.0),
                4,
            ),
            "binding_confidence": round(
                min(
                    0.70,
                    0.55 + 0.15 * float(item.get("ocr_score") or 0.0),
                ),
                4,
            ),
            "color_class": curve_color,
            "legend_color_class": item.get("color_class"),
            "source": "legend_compatible_color_match",
            "binding_note": "overlap_hue_approximation",
        }
    bindings = [
        binding_by_curve[index]
        for index in sorted(binding_by_curve)
    ]
    return bindings


def _merge_raman_row_bindings(
    color_bindings: list[dict[str, Any]],
    row_bindings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = list(color_bindings)
    occupied_curves = {
        int(item.get("curve_index") or 0)
        for item in merged
    }
    occupied_names = {
        str(item.get("series") or "").casefold()
        for item in merged
    }
    for item in row_bindings:
        curve_index = int(item.get("curve_index") or 0)
        name = str(item.get("series") or "")
        if (
            curve_index in occupied_curves
            or not name
            or name.startswith("curve_")
            or name.casefold() in occupied_names
        ):
            continue
        merged.append({
            **item,
            "binding_confidence": min(
                0.88,
                float(item.get("binding_confidence") or 0.82),
            ),
            "binding_note": "row_order_fallback_after_color_match",
        })
        occupied_curves.add(curve_index)
        occupied_names.add(name.casefold())
    return merged


def _merge_series_row_fallback(
    color_bindings: list[dict[str, Any]],
    row_bindings: list[dict[str, Any]],
    curve_count: int,
) -> list[dict[str, Any]]:
    """Fill only unresolved curve slots after a partial colour match.

    Colour evidence is stronger than row order, so existing colour bindings are
    never replaced. The fallback is deliberately capped below 0.88 and carries
    an audit note so reviewers can see which series names were inferred.
    """
    merged = list(color_bindings)
    if len(merged) >= curve_count and curve_count > 0:
        return merged
    occupied_curves = {
        int(item.get("curve_index") or 0)
        for item in merged
    }
    occupied_names = {
        str(item.get("series") or "").casefold()
        for item in merged
    }
    for item in row_bindings:
        curve_index = int(item.get("curve_index") or 0)
        name = str(item.get("series") or "")
        if (
            curve_index in occupied_curves
            or not name
            or name.startswith("curve_")
            or name.casefold() in occupied_names
        ):
            continue
        merged.append({
            **item,
            "binding_confidence": min(
                0.84,
                float(item.get("binding_confidence") or 0.78),
            ),
            "binding_note": "row_order_fallback_after_partial_color_match",
        })
        occupied_curves.add(curve_index)
        occupied_names.add(name.casefold())
    return merged


def _looks_like_material_label(
    text: str,
    *,
    allow_single_element: bool = False,
    allow_parameter_label: bool = False,
) -> bool:
    """排除图例符号和峰注释；右侧图例区允许 C/O/F 等单字母元素。

    ``allow_parameter_label`` 用于样品名之外的实验条件图例，例如
    ``x=0.0``、``x=0.25``、``pH=7``；只在明确图例上下文启用，避免把
    普通正文或公式片段误收成曲线名。
    """
    if _is_reference_card_label(str(text or "")):
        return False
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 压缩 OCR 轨道（Fe2P12/Fe2P312）和不带 j 后缀的 C1s 都是峰注释，
    # 不能进入样品曲线名；统一复用确定性解析器，避免各正则各说各话。
    if parse_xps_orbital(str(text or "")):
        return False
    value = _normalize_material_label(text)
    if not re.search(r"[A-Za-z]", value):
        return False
    if allow_parameter_label and re.fullmatch(
        r"[A-Za-z][A-Za-z0-9_+\-]{0,8}\s*=\s*[-+]?\d+(?:\.\d+)?"
        r"(?:\s*(?:%|mol\s*%|wt\s*%|at\s*%|K|°C|eV|nm|µm|μm|um|M|mM|h|min|s))?",
        value,
        re.IGNORECASE,
    ):
        return True
    if len(value) == 1 and allow_single_element and _is_one_letter_element(value):
        return True
    if len(value) < 2 or len(value) > 48:
        return False
    if re.fullmatch(r"[.()\s\-_/]+", value):
        return False
    # 典型 OCR 噪声：'.e a'、'(n.e)'、'SQ'、'Po0'。它们没有可解释的材料
    # 或样品语义，不能进入曲线图例。
    if re.fullmatch(r"[.\s()]*[a-zA-Z]\s*[.a-zA-Z]?[.\s()]*", value):
        return False
    if re.fullmatch(r"\(?n\.?e\.?\)?", value, re.IGNORECASE):
        return False
    if re.fullmatch(r"(?:SQ|Po0|LLS|eee)", value, re.IGNORECASE):
        return False
    if re.fullmatch(r".*\(\s*\d{3}\s*\)", value):
        return False
    # JCPDS/ICDD/PDF cards are handled by ``_reference_card_info`` and never
    # enter the sample-label pool.  A card may still be bound to a true
    # reference-stick trace by the dedicated XRD comparison stage.
    # ##20261214 qing.zhou [PROJECT-ONLY]
    # Raman/XPS 图例经常是聚合物缩写或 Pristine/Control，而不是带数字的
    # 化学式。旧规则会把 PVDF、Nafion、PVA 全部误判成非材料标签。
    known_labels = {
        "pvdf", "nafion", "pva", "ptfe", "peo", "pvp", "pani",
        "pristine", "control", "blank", "commercial", "sample", "tego",
    }
    if value.lower() in known_labels:
        return True
    known_phrases = (
        "sea grass", "urchin", "octopus", "flower",
        "undoped", "doped", "bare", "delithiated", "lithiated",
        "cycle", "lithium", "graphite", "pristine",
    )
    if re.fullmatch(r"\d+\s*cycles?", value, re.IGNORECASE):
        return True
    # ##20261221 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # Sample names frequently combine a processing/state descriptor with a
    # short chemical formula (for example "Commercial FeO", an OCR lossy form
    # of "Commercial Fe3O4", or "bare Co2(OH)3Cl").  Apply the material-token
    # test to the remainder rather than requiring the whole phrase to match a
    # formula regex.
    descriptor_match = re.fullmatch(
        r"(?:commercial|bare|pristine|undoped|doped|delithiated|lithiated)"
        r"[\s_-]+(.+)",
        value,
        re.IGNORECASE,
    )
    if descriptor_match:
        material_tail = descriptor_match.group(1).strip()
        if material_tail and material_tail.casefold() != value.casefold():
            if _looks_like_material_label(
                material_tail,
                allow_single_element=allow_single_element,
                allow_parameter_label=False,
            ):
                return True
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 样品名常见混合大小写缩写（例如 LMNOmic、Fe2O@PPy 的变形），
    # 不应被“全大写缩写”规则排除。只接受无空格紧凑 token，且至少有两个
    # 大写字母和一个字母字符，避免把英文普通词或坐标轴标题误收为图例。
    if (
        3 <= len(value) <= 24
        and not re.search(r"\s", value)
        and sum(1 for char in value if char.isupper()) >= 2
        and any(char.islower() for char in value)
    ):
        return True
    if re.fullmatch(r"[A-Z][a-z]?[A-Z0-9./@+\-]{1,18}", value):
        return True
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # EIS/材料图例常用 RNaP-4、sample_A1、TiO2-B 这类混合大小写加编号的
    # 样品名；旧规则要求每个单词首字母大写，导致 OCR 已读出的标签全部被
    # 拒绝，曲线只能退回 curve_1/curve_2。这里只接受同时含字母和数字、
    # 且至少有两个字母的编号样品名，避免把普通英文噪声词放进图例。
    if (
        re.fullmatch(r"[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+", value)
        and len(re.findall(r"[A-Za-z]", value)) >= 2
        and re.search(r"\d", value)
    ):
        return True
    if re.fullmatch(r"(?:C[-=]O|O[-=]H|C=O|C-O|O-H)", value, re.IGNORECASE):
        return True
    if any(phrase in value.casefold() for phrase in known_phrases):
        return True
    if re.fullmatch(r"[A-Z][A-Z0-9./@+\-]{1,15}", value):
        return True
    return bool(
        re.search(r"[A-Z][a-z]?(?:\d|[A-Za-z]*@)", value)
        or re.search(r"SnO|TiO|GNR", value)
    )


def _curve_median_y(curve: dict[str, Any]) -> float | None:
    points = (
        curve.get("x_real_y_pixel_points")
        or curve.get("real_points")
        or curve.get("pixel_points")
        or []
    )
    values = [
        float(point[1])
        for point in points
        if isinstance(point, (list, tuple))
        and len(point) >= 2
        and point[1] is not None
    ]
    return float(np.median(values)) if values else None


def _xps_survey_sample_candidate(
    item: dict[str, Any],
    *,
    width: int,
    height: int,
) -> dict[str, Any] | None:
    """Return a high-confidence non-orbital sample label for XPS stacking.

    XPS survey panels mix sample labels, orbital names (N 1s / O 1s), peak
    annotations and acquisition conditions (@550 Air).  Only the first class
    may become a series name.  Low-confidence OCR (for example ``MMn`` at
    0.55) is retained in raw OCR evidence but never promoted to a sample name.
    """
    raw = str(item.get("text") or item.get("cleaned_text") or "").strip()
    if not raw:
        return None
    text = _normalize_material_label(raw)
    if not text or text.startswith(("@", "=", "+", "-")):
        return None
    try:
        score = float(item.get("ocr_score") or 0.0)
        center_x = float(item.get("center_x") or 0.0)
        center_y = float(item.get("center_y") or 0.0)
    except (TypeError, ValueError):
        return None
    if score < 0.68:
        return None
    if not (width * 0.05 <= center_x <= width * 0.98):
        return None
    if not (height * 0.04 <= center_y <= height * 0.90):
        return None
    if (
        _looks_like_axis_title(raw)
        or parse_xps_orbital(raw)
        or _parse_xps_component_label(raw)
        or re.fullmatch(r"[-+]?\d+(?:\.\d+)?", raw)
        or re.fullmatch(r"\d+\s*[:：]\s*\d+", raw)
        or re.fullmatch(r"\(?[a-z]\)?", raw, re.IGNORECASE)
    ):
        return None
    if not _looks_like_material_label(text, allow_parameter_label=False):
        return None
    return {
        **item,
        "cleaned_text": text,
        "normalized_text": text,
        "ocr_score": score,
        "center_x": center_x,
        "center_y": center_y,
        "color_class": str(item.get("color_class") or "unknown"),
    }


def _bind_xps_survey_sample_labels(
    detections: list[dict[str, Any]],
    curves: list[dict[str, Any]],
    image: np.ndarray | None,
    height: int,
) -> list[dict[str, Any]]:
    """Bind multi-curve XPS survey labels using colour + vertical proximity.

    A single-curve survey remains intentionally unbound: its surrounding text
    is mostly orbital/peak annotations and a sample name is unnecessary.
    For two or more stacked curves, every curve must receive one unique,
    high-confidence label before the result is accepted; otherwise the
    conservative empty binding is returned and the caller keeps review mode.
    """
    if image is None or len(curves) < 2 or not detections:
        return []
    height, width = int(height), int(image.shape[1])
    candidates = [
        candidate
        for item in detections
        if isinstance(item, dict)
        for candidate in [
            _xps_survey_sample_candidate(
                item,
                width=width,
                height=height,
            )
        ]
        if candidate is not None
    ]
    if len(candidates) < len(curves):
        return []
    curve_rows: list[tuple[int, float, str]] = []
    for index, curve in enumerate(curves, start=1):
        curve_y = _curve_median_y(curve)
        color = _curve_color_class(image, curve)
        if curve_y is None or color in {"", "unknown", "light"}:
            return []
        curve_rows.append((index, curve_y, color))
    colors = [color for _, _, color in curve_rows]
    if len(set(colors)) != len(colors):
        # Two same-colour curves cannot be paired safely from colour alone;
        # leave them for the row-order / human review path.
        return []

    used_candidates: set[int] = set()
    bindings: list[dict[str, Any]] = []
    max_distance = max(32.0, height * 0.30)
    for curve_index, curve_y, color in curve_rows:
        compatible = [
            (candidate_index, item)
            for candidate_index, item in enumerate(candidates)
            if candidate_index not in used_candidates
            and str(item.get("color_class") or "unknown") == color
        ]
        if not compatible:
            return []
        candidate_index, item = min(
            compatible,
            key=lambda pair: (
                abs(float(pair[1]["center_y"]) - curve_y),
                -float(pair[1].get("ocr_score") or 0.0),
            ),
        )
        vertical_distance = abs(float(item["center_y"]) - curve_y)
        if vertical_distance > max_distance:
            return []
        proximity = max(0.0, 1.0 - vertical_distance / max_distance)
        confidence = min(
            0.92,
            0.50
            + 0.28 * float(item["ocr_score"])
            + 0.18 * proximity,
        )
        if confidence < 0.68:
            return []
        used_candidates.add(candidate_index)
        binding = {
            "curve_index": curve_index,
            "display_order": curve_index,
            "series": str(item["normalized_text"]),
            "raw_text": item.get("raw_text") or item.get("text"),
            "bbox": item.get("bbox"),
            "ocr_confidence": round(float(item["ocr_score"]), 4),
            "binding_confidence": round(confidence, 4),
            "vertical_distance_px": round(vertical_distance, 2),
            "color_class": color,
            "source": "xps_survey_color_proximity",
            "binding_note": "sample_label_not_orbital_or_condition_fragment",
        }
        # Preserve adjacent condition fragments (for example "@550 Air") as
        # audit metadata without concatenating them into the sample name.
        auxiliary = []
        for fragment in detections:
            if not isinstance(fragment, dict):
                continue
            raw_fragment = str(fragment.get("text") or "").strip()
            if not raw_fragment.startswith("@"):
                continue
            if str(fragment.get("color_class") or "unknown") != color:
                continue
            try:
                fragment_score = float(fragment.get("ocr_score") or 0.0)
                fragment_y = float(fragment.get("center_y") or 0.0)
            except (TypeError, ValueError):
                continue
            if (
                fragment_score >= 0.75
                and abs(fragment_y - float(item["center_y"]))
                <= max(24.0, height * 0.075)
            ):
                normalized_fragment = _normalize_material_label(raw_fragment)
                if normalized_fragment and normalized_fragment not in auxiliary:
                    auxiliary.append(normalized_fragment)
        if auxiliary:
            binding["auxiliary_text_fragments"] = auxiliary
        bindings.append(binding)
    names = [item["series"].casefold() for item in bindings]
    if len(bindings) != len(curves) or len(set(names)) != len(names):
        return []
    return sorted(bindings, key=lambda item: int(item["curve_index"]))


def _bind_series_labels(
    detections: list[dict[str, Any]],
    curves: list[dict[str, Any]],
    height: int,
    *,
    allow_right_side: bool = False,
    image_width: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bind direct curve labels to the nearest trace.

    Most legends are on the left, but many XRD panels place the sample name
    directly next to the right end of each curve.  When ``allow_right_side`` is
    enabled, both sides use the same geometry: vertical distance to the curve
    median plus horizontal distance to the traced curve extent.  Reference
    cards are excluded before scoring by ``_looks_like_material_label``.
    """
    # ##20261212 qing.zhou [HARD-PATH] [OFFICIAL-DIFF]
    # 官方没有曲线名绑定置信度。这里禁止按 legend 顺序硬绑，使用 OCR 分数和
    # 文字框到曲线中位高度的距离计算 binding_confidence；低置信回退 curve_n。
    curve_rows = sorted(
        (
            (index + 1, _curve_median_y(curve))
            for index, curve in enumerate(curves)
        ),
        key=lambda item: item[1] if item[1] is not None else float("inf"),
    )
    curve_extents: dict[int, tuple[float, float]] = {}
    for index, curve in enumerate(curves, start=1):
        xs = [point[0] for point in _curve_pixel_points(curve)]
        if xs:
            curve_extents[index] = (min(xs), max(xs))
    detected_width = max(
        (
            float(item.get("width") or 0.0)
            for item in detections
            if isinstance(item, dict)
        ),
        default=1.0,
    )
    curve_right = max(
        (
            float(point[0])
            for curve in curves
            for point in _curve_pixel_points(curve)
        ),
        default=0.0,
    )
    canvas_width = max(
        float(image_width or 0.0),
        float(detected_width or 0.0),
        float(curve_right or 0.0),
        1.0,
    )
    candidates = []
    for item in detections:
        if not isinstance(item, dict):
            continue
        text = str(
            item.get("cleaned_text") or item.get("text") or ""
        ).strip()
        center_x = float(item.get("center_x") or 0.0)
        center_y = float(item.get("center_y") or 0.0)
        item_width = float(item.get("width") or canvas_width or 1.0)
        in_left_zone = center_x < item_width * 0.58
        in_right_zone = bool(
            allow_right_side
            and item_width * 0.42 <= center_x <= item_width * 0.98
        )
        if not (in_left_zone or in_right_zone):
            continue
        if not (height * 0.06 <= center_y <= height * 0.92):
            continue
        if not _looks_like_material_label(
            text,
            allow_parameter_label=True,
        ):
            continue
        candidates.append(item)
    # Build the complete label-to-curve cost matrix and solve it one-to-one.
    # The old independent nearest-neighbour pass could consume the same curve
    # twice and leave a second curve unlabelled even though a perfect assignment
    # existed.  Explicit dummy costs in ``assign_labels_to_curves`` keep weak
    # labels unmatched instead of forcing them onto an unrelated trace.
    vertical_limit = max(28.0, height * 0.20)
    horizontal_limit = max(30.0, canvas_width * 0.18)
    horizontal_margin = max(18.0, canvas_width * 0.12)
    candidate_rows: list[dict[str, Any]] = []
    for item in candidates:
        metrics_row: list[dict[str, float] | None] = []
        cost_row = np.full(len(curve_rows), 1.0e9, dtype=float)
        feasible_row = np.zeros(len(curve_rows), dtype=bool)
        for curve_position, (curve_index, curve_y) in enumerate(curve_rows):
            if curve_y is None:
                metrics_row.append(None)
                continue
            vertical_distance = abs(float(item["center_y"]) - float(curve_y))
            extent = curve_extents.get(curve_index)
            if extent is None:
                horizontal_gap = 0.0
            else:
                x0 = extent[0] - horizontal_margin
                x1 = extent[1] + horizontal_margin
                horizontal_gap = max(
                    0.0,
                    x0 - float(item["center_x"]),
                    float(item["center_x"]) - x1,
                )
            cost = vertical_distance + 0.35 * horizontal_gap
            feasible = bool(
                vertical_distance <= vertical_limit
                and horizontal_gap <= horizontal_limit
            )
            metrics_row.append({
                "vertical_distance": float(vertical_distance),
                "horizontal_gap": float(horizontal_gap),
                "cost": float(cost),
            })
            if feasible:
                feasible_row[curve_position] = True
                cost_row[curve_position] = float(cost)
        if np.any(feasible_row):
            candidate_rows.append({
                "item": item,
                "metrics": metrics_row,
                "costs": cost_row,
                "feasible": feasible_row,
            })

    best_by_curve: dict[int, dict[str, Any]] = {}
    if candidate_rows:
        assignment = assign_labels_to_curves(
            np.asarray([row["costs"] for row in candidate_rows], dtype=float),
            np.asarray([row["feasible"] for row in candidate_rows], dtype=bool),
        )
        for item_position, curve_position in assignment.get("assignments") or []:
            row = candidate_rows[int(item_position)]
            item = row["item"]
            curve_index, curve_y = curve_rows[int(curve_position)]
            metrics = row["metrics"][int(curve_position)]
            if metrics is None:
                continue
            vertical_distance = float(metrics["vertical_distance"])
            horizontal_gap = float(metrics["horizontal_gap"])
            chosen_cost = float(metrics["cost"])
            alternative_costs = [
                float(candidate_metrics["cost"])
                for alternative_position, candidate_metrics in enumerate(row["metrics"])
                if alternative_position != int(curve_position)
                and candidate_metrics is not None
                and bool(row["feasible"][alternative_position])
            ]
            second_best_cost = min(alternative_costs, default=None)
            assignment_margin = (
                float(second_best_cost - chosen_cost)
                if second_best_cost is not None
                else None
            )
            second_best_curve_index = None
            if second_best_cost is not None:
                for alternative_position, candidate_metrics in enumerate(row["metrics"]):
                    if (
                        alternative_position != int(curve_position)
                        and candidate_metrics is not None
                        and bool(row["feasible"][alternative_position])
                        and abs(float(candidate_metrics["cost"]) - second_best_cost) < 1e-6
                    ):
                        second_best_curve_index = curve_rows[alternative_position][0]
                        break
            vertical_proximity = max(
                0.0,
                1.0 - vertical_distance / max(1.0, height * 0.18),
            )
            horizontal_proximity = max(
                0.0,
                1.0 - horizontal_gap / max(1.0, canvas_width * 0.25),
            )
            proximity = 0.82 * vertical_proximity + 0.18 * horizontal_proximity
            ocr_score = float(item.get("ocr_score") or 0.0)
            binding_confidence = min(
                0.99,
                0.64 * ocr_score + 0.36 * proximity,
            )
            if binding_confidence < 0.55:
                continue
            raw_text = str(item.get("cleaned_text") or item.get("text") or "").strip()
            binding = {
                "curve_index": curve_index,
                "raw_text": raw_text,
                "series": _normalize_material_label(raw_text),
                "bbox": item.get("bbox") or [],
                "ocr_confidence": round(ocr_score, 4),
                "binding_confidence": round(binding_confidence, 4),
                "vertical_distance_px": round(vertical_distance, 2),
                "horizontal_distance_px": round(horizontal_gap, 2),
                "assignment_margin_px": (
                    round(float(assignment_margin), 2)
                    if assignment_margin is not None
                    else None
                ),
                "second_best_curve_index": second_best_curve_index,
                "source": "adjacent_curve_text",
            }
            best_by_curve[curve_index] = binding
    bindings = []
    for display_order, (curve_index, _) in enumerate(curve_rows, start=1):
        binding = best_by_curve.get(curve_index)
        if binding is None:
            bindings.append({
                "curve_index": curve_index,
                "display_order": display_order,
                "series": f"curve_{curve_index}",
                "raw_text": None,
                "bbox": None,
                "ocr_confidence": None,
                "binding_confidence": 0.0,
                "source": "unresolved",
            })
        else:
            bindings.append({
                **binding,
                "display_order": display_order,
            })
    return bindings, curve_rows


def _bind_series_by_row_order(
    detections: list[dict[str, Any]],
    curves: list[dict[str, Any]],
    height: int,
) -> list[dict[str, Any]]:
    """Bind a top-to-bottom legend to top-to-bottom stacked curves.

    Nearest-y matching alone collapses several legends onto one curve when the
    legend block is separated from the plot. Equal legend/curve counts preserve
    a stronger ordering constraint.
    """
    candidates = sorted(
        (
            item for item in detections
            if height * 0.01 <= item.get("center_y", -1) <= height * 0.92
            and _looks_like_material_label(
                str(
                    item.get("cleaned_text")
                    or item.get("text")
                    or ""
                ),
                allow_single_element=(
                    _is_one_letter_element(str(
                        item.get("cleaned_text")
                        or item.get("text")
                        or ""
                    ))
                    and float(item.get("width") or 0.0) > 0.0
                    and float(item.get("center_x") or 0.0)
                    >= float(item.get("width") or 0.0) * 0.55
                ),
                allow_parameter_label=True,
            )
        ),
        key=lambda item: float(item["center_y"]),
    )
    curve_rows = sorted(
        (
            (index + 1, _curve_median_y(curve))
            for index, curve in enumerate(curves)
        ),
        key=lambda item: item[1] if item[1] is not None else float("inf"),
    )
    if (
        not candidates
        or len(candidates) != len(curve_rows)
        or any(curve_y is None for _, curve_y in curve_rows)
    ):
        return []
    bindings = []
    for display_order, (candidate, (curve_index, _)) in enumerate(
        zip(candidates, curve_rows),
        start=1,
    ):
        ocr_confidence = float(candidate.get("ocr_score") or 0.0)
        binding_confidence = min(0.88, 0.65 + 0.20 * ocr_confidence)
        raw_text = str(
            candidate.get("cleaned_text")
            or candidate.get("text")
            or ""
        )
        bindings.append({
            "curve_index": curve_index,
            "display_order": display_order,
            "series": _normalize_material_label(raw_text),
            "raw_text": raw_text,
            "bbox": candidate.get("bbox"),
            "ocr_confidence": round(ocr_confidence, 4),
            "binding_confidence": round(binding_confidence, 4),
            "source": "ordered_stacked_legend",
        })
    return bindings


def _binary_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """返回布尔序列中的连续 True 区间 [start, end)。"""
    values = np.asarray(flags, dtype=bool).reshape(-1)
    if not len(values):
        return []
    edges = np.flatnonzero(np.diff(np.r_[False, values, False]))
    return [
        (int(edges[index]), int(edges[index + 1]))
        for index in range(0, len(edges), 2)
    ]


def _close_single_column_holes(flags: np.ndarray) -> np.ndarray:
    """桥接仅 1 列宽的抗锯齿小缺口，保留真实虚线间隔。"""
    values = np.asarray(flags, dtype=bool).reshape(-1).copy()
    if len(values) >= 3:
        values[1:-1] |= values[:-2] & values[2:]
    return values


def _legend_line_profile(
    image: np.ndarray | None,
    item: dict[str, Any],
) -> dict[str, Any]:
    """从图例色条像素估计实线/非实线，不依赖材料名或图型。"""
    if image is None:
        return {"kind": "unknown", "run_density": float("inf")}
    height, width = image.shape[:2]
    box = _detection_box_xyxy(item, width, height)
    if box is None:
        return {"kind": "unknown", "run_density": float("inf")}
    x0, y0, _x1, y1 = box
    box_height = max(1, y1 - y0)
    center_y = (y0 + y1) / 2.0
    vertical_pad = max(6, min(14, int(round(box_height * 0.35))))
    strip_x0 = max(0, x0 - 104)
    strip_x1 = max(strip_x0 + 1, x0 - 4)
    strip_y0 = max(0, int(round(center_y)) - vertical_pad)
    strip_y1 = min(height, int(round(center_y)) + vertical_pad + 1)
    strip = image[strip_y0:strip_y1, strip_x0:strip_x1]
    if strip.size == 0:
        return {"kind": "unknown", "run_density": float("inf")}
    # 用最小通道识别深色或高饱和彩色线条；白色背景三通道均接近 255。
    columns = _close_single_column_holes(
        (strip.min(axis=2) < 210).any(axis=0)
    )
    runs = _binary_runs(columns)
    if not runs:
        return {"kind": "unknown", "run_density": float("inf")}
    # 带边框的图例最左端常有一条 2~4 px 竖框，位于色条之外；只丢弃
    # 最左端这种窄段，短点线的 6~7 px 点段仍完整保留。
    if len(runs) > 1 and runs[0][1] - runs[0][0] <= 4:
        runs = runs[1:]
    lengths = [end - start for start, end in runs]
    span = max(1, runs[-1][1] - runs[0][0])
    coverage = float(sum(lengths)) / float(span)
    return {
        "kind": "solid" if coverage >= 0.90 else "patterned",
        "coverage": round(coverage, 4),
        "run_count": len(runs),
        "median_run": round(float(np.median(lengths)), 3) if lengths else 0.0,
        "run_density": len(runs) / float(span),
    }


def _curve_line_profile(
    image: np.ndarray | None,
    curve: dict[str, Any],
) -> dict[str, Any]:
    """沿真实像素轨迹采样墨迹，区分连续实线和虚线/点线。"""
    if image is None:
        return {"kind": "unknown", "run_density": float("inf")}
    points = [
        (float(point[0]), float(point[1]))
        for point in _curve_pixel_points(curve)
        if isinstance(point, (list, tuple)) and len(point) >= 2
    ]
    if len(points) < 12:
        return {"kind": "unknown", "run_density": float("inf")}
    height, width = image.shape[:2]
    hits: list[bool] = []
    xs: list[float] = []
    for x, y in points:
        xi = int(round(x))
        yi = int(round(y))
        if not (0 <= xi < width and 0 <= yi < height):
            continue
        patch = image[
            max(0, yi - 3):min(height, yi + 4),
            max(0, xi - 1):min(width, xi + 2),
        ]
        hits.append(bool(patch.size and float(patch.min()) < 210))
        xs.append(x)
    if len(hits) < 12:
        return {"kind": "unknown", "run_density": float("inf")}
    hit_flags = np.asarray(hits, dtype=bool)
    coverage = float(hit_flags.mean())
    closed = _close_single_column_holes(hit_flags)
    runs = _binary_runs(closed)
    lengths = [end - start for start, end in runs]
    x_span = max(1.0, max(xs) - min(xs))
    longest_fraction = float(max(lengths, default=0)) / float(len(hits))
    # 实线即使被少量文字/箭头遮挡，覆盖率和最长连续段仍然很高。
    is_solid = coverage >= 0.90 or longest_fraction >= 0.80
    return {
        "kind": "solid" if is_solid else "patterned",
        "coverage": round(coverage, 4),
        "run_count": len(runs),
        "median_run": round(float(np.median(lengths)), 3) if lengths else 0.0,
        "run_density": len(runs) / x_span,
    }


def _bind_series_by_line_style(
    image: np.ndarray | None,
    detections: list[dict[str, Any]],
    curves: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """在实线/虚线混排时按真实线型一一绑定样品名。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    同色实线、虚线和点线只靠颜色或纵向中位位置无法区分。图例色条和
    曲线本身都保留真实线型：实线覆盖率接近 1，虚线/点线呈周期性间断，
    且长虚线比点线具有更低的段密度。

    扩展规则：
    * 不再要求必须同时存在实线与非实线；全虚线/点线图也能按段密度绑定；
    * 支持“多条实线 + 多条非实线”混合，只要每一类数量一致；
    * 同类多条时优先用可一一对应的颜色，非实线再用段密度排序；
    * 同色纯实线在缺少其他线索时仍返回空，交给颜色/行序规则，避免编造。
    """
    if image is None or len(curves) < 2 or not detections:
        return []
    legend_rows: list[dict[str, Any]] = []
    for item in detections:
        if not isinstance(item, dict):
            continue
        profile = _legend_line_profile(image, item)
        kind = str(profile.get("kind") or "unknown")
        if kind not in {"solid", "patterned"}:
            continue
        legend_rows.append({
            "item": item,
            "kind": kind,
            "run_density": float(profile.get("run_density") or 0.0),
            "median_run": float(profile.get("median_run") or 0.0),
            "color": _legend_color_class(image, item.get("bbox") or []),
        })
    curve_rows: list[dict[str, Any]] = []
    for curve_index, curve in enumerate(curves, start=1):
        if not isinstance(curve, dict):
            continue
        profile = _curve_line_profile(image, curve)
        kind = str(profile.get("kind") or "unknown")
        if kind not in {"solid", "patterned"}:
            continue
        curve_rows.append({
            "curve_index": curve_index,
            "curve": curve,
            "kind": kind,
            "run_density": float(profile.get("run_density") or 0.0),
            "median_run": float(profile.get("median_run") or 0.0),
            "color": _curve_color_class(image, curve),
        })
    if len(legend_rows) != len(curves) or len(curve_rows) != len(curves):
        return []
    legend_kinds = {row["kind"] for row in legend_rows}
    curve_kinds = {row["kind"] for row in curve_rows}
    if legend_kinds != curve_kinds:
        return []
    # 纯实线无法靠“实线”这个共同属性区分样品，继续走颜色/行序规则。
    if legend_kinds == {"solid"}:
        return []
    matches: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
    for kind in ("solid", "patterned"):
        group_legend = [row for row in legend_rows if row["kind"] == kind]
        group_curves = [row for row in curve_rows if row["kind"] == kind]
        if len(group_legend) != len(group_curves):
            return []
        if not group_legend:
            continue
        if len(group_legend) == 1:
            matches.append((
                group_legend[0],
                group_curves[0],
                0.86 if kind == "solid" else 0.84,
                f"{kind}_unique",
            ))
            continue
        legend_colors = [str(row.get("color") or "unknown") for row in group_legend]
        curve_colors = [str(row.get("color") or "unknown") for row in group_curves]
        colors_known = all(
            color not in {"unknown", "light"}
            for color in legend_colors + curve_colors
        )
        if (
            colors_known
            and len(set(legend_colors)) == len(group_legend)
            and len(set(curve_colors)) == len(group_curves)
            and set(legend_colors) == set(curve_colors)
        ):
            by_color = {str(row["color"]): row for row in group_curves}
            for legend_row in group_legend:
                matches.append((
                    legend_row,
                    by_color[str(legend_row["color"])],
                    0.82,
                    f"{kind}_color",
                ))
            continue
        if kind == "patterned":
            ordered_legend = sorted(
                group_legend,
                key=lambda row: (
                    float(row.get("run_density") or 0.0),
                    -float(row.get("median_run") or 0.0),
                ),
            )
            ordered_curves = sorted(
                group_curves,
                key=lambda row: (
                    float(row.get("run_density") or 0.0),
                    -float(row.get("median_run") or 0.0),
                ),
            )
            densities = [float(row.get("run_density") or 0.0) for row in ordered_legend]
            # 密度相同或几乎相同意味着样式不可分；宁可回退，也不硬配。
            if all(
                right - left >= 0.003
                for left, right in zip(densities, densities[1:])
            ):
                for legend_row, curve_row in zip(ordered_legend, ordered_curves):
                    matches.append((
                        legend_row,
                        curve_row,
                        0.78,
                        "patterned_density",
                    ))
                continue
        # 多条同色实线或不可分图案：没有可靠的一一对应证据。
        return []
    if len(matches) != len(curves):
        return []
    bindings: list[dict[str, Any]] = []
    for legend_row, curve_row, confidence, match_basis in matches:
        item = legend_row["item"]
        curve_index = int(curve_row["curve_index"])
        kind = str(legend_row["kind"])
        raw_text = str(
            item.get("cleaned_text")
            or item.get("text")
            or ""
        )
        bindings.append({
            "curve_index": curve_index,
            "display_order": curve_index,
            "series": _normalize_material_label(raw_text),
            "raw_text": raw_text,
            "bbox": item.get("bbox"),
            "ocr_confidence": round(
                float(item.get("ocr_score") or 0.0),
                4,
            ),
            "binding_confidence": confidence,
            "color_class": curve_row.get("color"),
            "source": "line_style_match",
            "binding_note": f"curve_style_{match_basis}",
        })
    bindings.sort(key=lambda item: int(item.get("curve_index") or 0))
    return bindings


def _deconvolution_role_bindings(
    curves: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Name fitted-spectrum curves by structural role, never as samples.

    A deconvolution panel contains one measured envelope, several fitted
    components and usually a baseline.  OCR labels such as C-O/C=O/O-H point
    to component peaks with arrows; they are not independent sample series.
    Component names therefore remain review-only and are not forced onto a
    colour-matched curve.
    """
    if not curves:
        return []
    geometry: list[dict[str, Any]] = []
    point_arrays: dict[int, np.ndarray] = {}
    for index, curve in enumerate(curves, start=1):
        points = np.asarray(_curve_pixel_points(curve), dtype=float)
        if points.ndim != 2 or points.shape[0] < 3:
            geometry.append({
                "curve_index": index,
                "x_span": 0.0,
                "x_center": 0.0,
                "amplitude": 0.0,
                "color_class": str(curve.get("color_class") or "unknown"),
            })
            continue
        points = points[np.argsort(points[:, 0])]
        point_arrays[index] = points
        xs = points[:, 0]
        ys = points[:, 1]
        # A single stray overlap pixel can create a false early maximum. Use
        # the x-centre of the upper signal band instead of the global argmin.
        upper_band = xs[ys <= float(np.percentile(ys, 15))]
        geometry.append({
            "curve_index": index,
            "x_span": float(np.ptp(xs)),
            "x_center": float(np.median(xs)),
            "peak_x": float(np.median(upper_band)) if len(upper_band) else float(np.median(xs)),
            "amplitude": float(abs(
                np.percentile(ys, 90) - np.percentile(ys, 10)
            )),
            "color_class": str(curve.get("color_class") or "unknown"),
        })
    main_span = max((float(item["x_span"]) for item in geometry), default=0.0)
    main_amplitude = max(
        (float(item["amplitude"]) for item in geometry),
        default=0.0,
    )
    main_span = max(1e-9, main_span)
    main_amplitude = max(1e-9, main_amplitude)

    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 旧逻辑无条件把 x_span 最大的曲线叫“总包络”。若输入正好是三组单峰
    # 化学态拟合曲线，最长的那条也可能只是左右端基线更完整，从而被误标为
    # 总包络。真正总包络必须同时满足：覆盖接近全宽、幅度接近最大，而且比
    # 其余曲线的典型幅度明显更高（代表叠加后的复合谱，而不是单个组分）。
    envelope_index: int | None = None
    envelope_candidates: list[tuple[float, int]] = []
    other_amplitudes = sorted(
        float(item["amplitude"])
        for item in geometry
        if float(item["amplitude"]) > 1.0
    )
    median_other_amplitude = (
        float(np.median(other_amplitudes)) if other_amplitudes else 0.0
    )
    for item in geometry:
        index = int(item["curve_index"])
        span_ratio = float(item["x_span"]) / main_span
        amplitude_ratio = float(item["amplitude"]) / main_amplitude
        if (
            span_ratio >= 0.82
            and amplitude_ratio >= 0.65
            and (
                median_other_amplitude <= 0.0
                or float(item["amplitude"]) >= 1.20 * median_other_amplitude
            )
        ):
            envelope_candidates.append(
                (float(item["amplitude"]) * span_ratio, index)
            )
    if envelope_candidates:
        envelope_index = max(envelope_candidates)[1]
    elif len(geometry) >= 2:
        # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        # 分峰图的黑色实验总谱常被红/蓝拟合组分覆盖一大部分，追踪到的
        # 可见黑线因此只有 55%–75% 横轴宽度；旧规则要求 span_ratio>=0.82，
        # 会把唯一黑色总谱误标成“拟合组分”。当颜色明确指出唯一深色曲线，
        # 且其幅度显著大于其他组分、覆盖至少 45% 主横轴时，恢复为总包络。
        # 无颜色信息的纯几何输入继续走原严格规则，避免把窄而高的单峰误判。
        dark_envelopes: list[tuple[float, int]] = []
        for item in geometry:
            index = int(item["curve_index"])
            color = str(item.get("color_class") or "unknown").casefold()
            if color not in {"black", "gray"}:
                continue
            span_ratio = float(item["x_span"]) / main_span
            amplitude_ratio = float(item["amplitude"]) / main_amplitude
            peer_amplitudes = sorted(
                float(peer["amplitude"])
                for peer in geometry
                if int(peer["curve_index"]) != index
                and float(peer["amplitude"]) > 1.0
            )
            peer_median = (
                float(np.median(peer_amplitudes))
                if peer_amplitudes else 0.0
            )
            if (
                span_ratio >= 0.45
                and amplitude_ratio >= 0.65
                and (
                    peer_median <= 0.0
                    or float(item["amplitude"]) >= 1.12 * peer_median
                )
            ):
                dark_envelopes.append((
                    float(item["amplitude"]) * span_ratio,
                    index,
                ))
        if len(dark_envelopes) == 1:
            envelope_index = dark_envelopes[0][1]

    roles: dict[int, str] = {}
    envelope_points = point_arrays.get(envelope_index)
    component_rows: list[tuple[float, int]] = []
    for item in geometry:
        index = int(item["curve_index"])
        if envelope_index is not None and index == envelope_index:
            roles[index] = "总包络"
            continue
        span_ratio = float(item["x_span"]) / main_span
        amplitude_ratio = float(item["amplitude"]) / main_amplitude

        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # A fitted deconvolution panel usually contains two near-identical
        # broad curves: the measured envelope and the cumulative fitted
        # envelope.  They differ in colour but track each other within a few
        # pixels, so the fitted envelope used to be mislabelled as a narrow
        # "拟合组分" merely because colour occlusion shortened its right tail.
        # Compare each trace against the envelope on the shared x interval;
        # close tracking is structural evidence for a fitted envelope, whereas
        # a real component diverges strongly from the envelope away from its
        # own local maximum.
        envelope_fit_gap: float | None = None
        item_points = point_arrays.get(index)
        if (
            envelope_points is not None
            and item_points is not None
            and len(item_points) >= 8
            and span_ratio >= 0.22
        ):
            env_x = envelope_points[:, 0]
            env_y = envelope_points[:, 1]
            item_x = item_points[:, 0]
            item_y = item_points[:, 1]
            inside = (item_x >= env_x.min()) & (item_x <= env_x.max())
            if int(inside.sum()) >= max(8, int(len(item_x) * 0.25)):
                tracked = np.interp(item_x[inside], env_x, env_y)
                # 不能只取中位数：单一窄拟合组分在绝大部分基线段上也会与
                # 总包络几乎重合，中位数会把它误判成“拟合包络”。使用
                # 90% 分位偏差，要求曲线在信号主体区也持续贴合总包络。
                envelope_fit_gap = float(np.percentile(
                    np.abs(item_y[inside] - tracked),
                    90,
                ))
        if span_ratio >= 0.42 and amplitude_ratio <= 0.14:
            roles[index] = "基线/辅助线"
        elif (
            envelope_fit_gap is not None
            and envelope_fit_gap <= max(6.0, 0.10 * main_amplitude)
        ):
            roles[index] = "拟合包络"
        elif amplitude_ratio > 0.14:
            component_rows.append((float(item.get("peak_x", item["x_center"])), index))
        else:
            roles[index] = "辅助曲线"
    for component_number, (_, index) in enumerate(
        sorted(component_rows),
        start=1,
    ):
        roles[index] = f"拟合组分 {component_number}"
    output = []
    for index, score in enumerate(
        [1.0 if idx == envelope_index else 0.86
         for idx in range(1, len(curves) + 1)],
        start=1,
    ):
        role = roles.get(index, f"拟合曲线 {index}")
        output.append({
            "curve_index": index,
            "display_order": index,
            "series": role,
            "raw_text": None,
            "bbox": None,
            "ocr_confidence": None,
            "binding_confidence": score,
            "source": "deconvolution_role",
            "binding_note": "structural_role_not_sample_name",
        })
    return output


def _attach_deconvolution_component_hints(
    bindings: list[dict[str, Any]],
    curves: list[dict[str, Any]],
    candidates: list[dict[str, Any]] | None,
    image: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Attach colour/peak-position matched chemical-state hints to components.

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    化学态名（Zn0/ZnO/Zn(OH)）只描述拟合组分，不是独立样品。只有当图例
    颜色与追踪曲线颜色形成一对一匹配，或顶部化学态标签与组分峰位形成
    唯一最近邻时，才附加提示；歧义时不猜。

    ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    O_lattice / O_active 常以黑色文字画在图内并用箭头指到蓝/红组分峰，
    文字框颜色并不等于曲线颜色。只按“文字颜色=曲线颜色”会丢失这类
    化学态提示。颜色匹配失败时，允许使用已识别化学态标签的 x 位置与
    拟合组分峰位的唯一最小距离对应，并把距离与置信度写入审计字段。
    """
    if not bindings or not curves or image is None or not candidates:
        return bindings
    candidate_rows: list[tuple[int, dict[str, Any]]] = []
    for candidate_index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            continue
        if not str(candidate.get("text") or "").strip():
            continue
        candidate_rows.append((candidate_index, candidate))
    if not candidate_rows:
        return bindings

    def curve_peak_x_pixel(curve: dict[str, Any]) -> float | None:
        points = np.asarray(_curve_pixel_points(curve), dtype=float)
        if points.ndim != 2 or points.shape[0] < 3:
            return None
        xs = points[:, 0]
        ys = points[:, 1]
        upper = xs[ys <= float(np.percentile(ys, 15))]
        if not len(upper):
            return None
        return float(np.median(upper))

    output: list[dict[str, Any]] = []
    pending: list[tuple[int, dict[str, Any], float]] = []
    consumed_candidates: set[int] = set()
    for binding in bindings:
        updated = dict(binding)
        role = str(updated.get("series") or "")
        index = int(updated.get("curve_index") or 0)
        attached = False
        if "拟合组分" in role and 1 <= index <= len(curves):
            curve = curves[index - 1]
            color = _curve_color_class(image, curves[index - 1])
            matches = [
                (candidate_index, candidate)
                for candidate_index, candidate in candidate_rows
                if candidate_index not in consumed_candidates
                and str(candidate.get("color_class") or "unknown") == color
                and str(color) not in {"", "unknown", "light"}
            ]
            names = list(dict.fromkeys(
                str(candidate.get("text") or "")
                for _, candidate in matches
                if candidate.get("text")
            ))
            if len(names) == 1:
                hint = names[0]
                updated["component_hint"] = hint
                updated["component_hint_confidence"] = round(
                    min(
                        0.94,
                        0.66 + 0.28 * float(matches[0][1].get("ocr_score") or 0.0),
                    ),
                    4,
                )
                updated["component_hint_source"] = "legend_color_match"
                updated["component_color_class"] = color
                updated["sample_binding"] = False
                updated["series"] = f"{role}（{hint}）"
                for candidate_index, _ in matches:
                    consumed_candidates.add(candidate_index)
                attached = True
            else:
                peak_x = curve_peak_x_pixel(curve)
                if peak_x is not None:
                    pending.append((index, updated, peak_x))
        output.append(updated)

    used_candidates = {
        candidate_index
        for candidate_index, candidate in candidate_rows
        if candidate_index in consumed_candidates
    }
    unused = [
        (candidate_index, candidate)
        for candidate_index, candidate in candidate_rows
        if candidate_index not in used_candidates
    ]
    if pending and len(unused) == len(pending) and len(pending) <= 6:
        max_distance = max(48.0, float(image.shape[1]) * 0.28)
        scored_assignments: list[tuple[float, tuple[int, ...]]] = []
        for assignment in permutations(range(len(unused))):
            cost = sum(
                abs(
                    float(unused[candidate_slot][1].get("center_x") or 0.0)
                    - peak_x
                )
                for candidate_slot, (_, _, peak_x) in zip(
                    assignment,
                    pending,
                )
            )
            scored_assignments.append((cost, assignment))
        scored_assignments.sort(key=lambda item: item[0])
        best_cost, best_assignment = scored_assignments[0]
        second_cost = (
            scored_assignments[1][0]
            if len(scored_assignments) > 1 else float("inf")
        )
        distances = [
            abs(
                float(unused[candidate_slot][1].get("center_x") or 0.0)
                - peak_x
            )
            for candidate_slot, (_, _, peak_x) in zip(
                best_assignment,
                pending,
            )
        ]
        unambiguous = (
            len(scored_assignments) == 1
            or best_cost <= 0.80 * second_cost
        )
        if (
            unambiguous
            and max(distances, default=float("inf")) <= max_distance
        ):
            by_curve_index = {
                curve_index: updated
                for curve_index, updated, _ in pending
            }
            for candidate_slot, (curve_index, _, peak_x) in zip(
                best_assignment,
                pending,
            ):
                candidate = unused[candidate_slot][1]
                hint = str(candidate.get("text") or "").strip()
                if not hint:
                    continue
                distance = abs(float(candidate.get("center_x") or 0.0) - peak_x)
                proximity = max(0.0, 1.0 - distance / max_distance)
                confidence = min(
                    0.92,
                    0.52
                    + 0.25 * float(candidate.get("ocr_score") or 0.0)
                    + 0.17 * proximity,
                )
                updated = by_curve_index[curve_index]
                role = str(updated.get("series") or "")
                updated["component_hint"] = hint
                updated["component_hint_confidence"] = round(confidence, 4)
                updated["component_hint_source"] = "nearest_component_peak_x"
                updated["component_hint_x_distance_px"] = round(distance, 2)
                updated["sample_binding"] = False
                updated["series"] = f"{role}（{hint}）"
            output = [
                by_curve_index.get(
                    int(item.get("curve_index") or 0),
                    item,
                )
                for item in output
            ]
    return output


def _harmonize_series_label_suffixes(
    bindings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Restore subscript digits omitted consistently by OCR on sibling labels.

    Example: ``Urchin-VS``, ``Sea grass-VS``, ``Octopus-VS4`` come from one
    legend whose chemical suffix is ``VS4``. When one sibling preserves the
    digit, propagate that exact suffix to labels ending in the same letters.
    This is deliberately narrow and never invents digits with no sibling proof.
    """
    if not bindings:
        return bindings
    output = [dict(item) for item in bindings if isinstance(item, dict)]
    numbered: dict[str, list[str]] = {}
    for item in output:
        label = str(item.get("series") or "").strip().rstrip(" ,;")
        if label:
            item["series"] = label
        match = re.search(r"([A-Za-z]{1,6})(\d+)$", label)
        if match:
            numbered.setdefault(match.group(1).casefold(), []).append(
                match.group(2)
            )
    for item in output:
        label = str(item.get("series") or "").strip()
        if not label:
            continue
        bare = re.search(r"([A-Za-z]{1,6})$", label)
        if not bare:
            continue
        digits = numbered.get(bare.group(1).casefold()) or []
        if not digits:
            continue
        digit = max(set(digits), key=digits.count)
        repaired = label + digit
        if repaired != label:
            item["series"] = repaired
            item["label_repair"] = "sibling_suffix_majority"
    return output


def _persistent_ocr_payload(
    image_path: str,
    cfg: dict[str, Any],
    *,
    task: str,
    upscale: float = 1.0,
) -> dict[str, Any] | None:
    """Use the persistent OCR service for semantic text, if available."""
    socket_path = str(cfg.get("paddle_ocr_service_socket") or "")
    if not socket_path or not Path(socket_path).exists():
        return None
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Very small source figures (for example 320x270 paper panels) lose small
    # vertical XPS orbital labels in PaddleOCR. The service already accepts an
    # encoded image, so retry with a 2x/3x image without loading another model.
    if upscale != 1.0:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            return None
        resized = cv2.resize(
            image,
            None,
            fx=float(upscale),
            fy=float(upscale),
            interpolation=cv2.INTER_CUBIC,
        )
        ok, encoded = cv2.imencode(
            ".jpg",
            resized,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        if not ok:
            return None
        image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    else:
        image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode(
            "ascii"
        )
    request = {
        "request_id": (
            f"semantic_{Path(image_path).stem[:24]}"
            + (f"_x{float(upscale):g}" if upscale != 1.0 else "")
        ),
        "task": task,
        "image_b64": image_b64,
    }
    # ##20261220 qing.zhou [PROJECT-ONLY] [PERFORMANCE]
    # Use the shared cross-process OCR gate so queued batches remain bounded
    # and produce wait/run P50/P95 telemetry.
    with service_slot(
        "ocr",
        timeout_seconds=45.0,
        request_id=str(request.get("request_id") or ""),
    ):
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.settimeout(45.0)
        try:
            client.connect(socket_path)
            client.sendall(
                json.dumps(request, ensure_ascii=False).encode("utf-8")
                + b"\n"
            )
            with client.makefile("rb") as reader:
                raw = reader.readline(8 * 1024 * 1024 + 1)
        finally:
            client.close()
    if not raw or len(raw) > 8 * 1024 * 1024:
        raise RuntimeError("ocr_service_response_too_large")
    response = json.loads(raw.decode("utf-8"))
    if not response.get("ok"):
        raise RuntimeError(
            str(response.get("error_code") or "ocr_service_failed")
            + ": "
            + str(response.get("error_detail") or "")
        )
    payload = response.get("ocr")
    return payload if isinstance(payload, dict) else None


def _run_rapid_ocr_payload(
    image_path: str,
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Run the isolated RapidOCR fallback when Paddle misses small annotations."""
    python = Path(str(cfg.get("rapid_ocr_python", "")))
    script = Path(str(cfg.get("rapid_ocr_script", "")))
    if not python.is_file() or not script.is_file():
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="matcurvs_rapid_") as tmp:
            output = Path(tmp) / "ocr.json"
            process = subprocess.run(
                [
                    str(python),
                    str(script),
                    "--image",
                    str(image_path),
                    "--output",
                    str(output),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            if process.returncode != 0 or not output.is_file():
                return None
            payload = json.loads(output.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except Exception as exc:
        logger.debug("RapidOCR semantic fallback failed: %s", exc)
        return None


def _ocr_box_center(box: Any) -> tuple[float, float] | None:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    points = []
    for point in box:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            try:
                points.append((float(point[0]), float(point[1])))
            except (TypeError, ValueError):
                continue
    if not points:
        return None
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def _merge_ocr_payloads(
    base: dict[str, Any],
    extra: dict[str, Any] | None,
    *,
    extra_scale: float = 1.0,
) -> dict[str, Any]:
    """Merge OCR rows from two passes without shifting text/box alignment."""
    if not isinstance(extra, dict):
        return base
    texts = list(base.get("texts") or [])
    scores = [float(value) for value in (base.get("scores") or [])]
    boxes = list(base.get("boxes") or [])
    while len(scores) < len(texts):
        scores.append(0.0)
    while len(boxes) < len(texts):
        boxes.append([])

    existing: list[
        tuple[str, tuple[float, float] | None, float, list[list[float]]]
    ] = []
    for text, box, score in zip(texts, boxes, scores):
        normalized_box = [
            [float(point[0]), float(point[1])]
            for point in box
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        existing.append((
            str(text).strip().casefold(),
            _ocr_box_center(box),
            score,
            normalized_box,
        ))

    extra_texts = list(extra.get("texts") or [])
    extra_scores = list(extra.get("scores") or [])
    extra_boxes = list(extra.get("boxes") or [])
    scale = float(extra_scale) if extra_scale > 0 else 1.0
    for index, raw_text in enumerate(extra_texts):
        text = str(raw_text).strip()
        if not text or index >= len(extra_boxes):
            continue
        score = float(extra_scores[index]) if index < len(extra_scores) else 0.0
        raw_box = extra_boxes[index]
        if scale != 1.0:
            box = [
                [float(point[0]) / scale, float(point[1]) / scale]
                for point in raw_box
                if isinstance(point, (list, tuple)) and len(point) >= 2
            ]
        else:
            box = raw_box
        center = _ocr_box_center(box)
        normalized = text.casefold()
        duplicate_index = None
        for old_index, (
            old_text,
            old_center,
            old_score,
            old_box,
        ) in enumerate(existing):
            if center is None or old_center is None:
                near_position = old_text == normalized
            else:
                old_xs = [point[0] for point in old_box] or [old_center[0]]
                old_ys = [point[1] for point in old_box] or [old_center[1]]
                new_xs = [point[0] for point in box] or [center[0]]
                new_ys = [point[1] for point in box] or [center[1]]
                old_width = max(1.0, max(old_xs) - min(old_xs))
                old_height = max(1.0, max(old_ys) - min(old_ys))
                new_width = max(1.0, max(new_xs) - min(new_xs))
                new_height = max(1.0, max(new_ys) - min(new_ys))
                # 同一文字框的二次放大识别允许替换低分旧文本；行距通常
                # 大于单行字高，因此不能简单用一个固定 18px 阈值。
                near_position = bool(
                    abs(center[0] - old_center[0])
                    <= max(8.0, 0.30 * min(old_width, new_width))
                    and abs(center[1] - old_center[1])
                    <= max(5.0, 0.35 * min(old_height, new_height))
                )
            if not near_position:
                continue
            # 同位置但文本不同：只有新 OCR 分数显著更高才覆盖，防止一次
            # 低质量补扫把已正确标签替换成噪声。这里必须按位置比较，而
            # 旧实现只在字符串完全相同时去重，x=0.0 被错读后永远修不回。
            # 同时，低分补扫也不能作为“新条目”追加到同一位置，否则同一
            # 图例会被重复计数并破坏后续曲线数/行序绑定。
            duplicate_index = old_index
            break
        if duplicate_index is not None:
            old_text = existing[duplicate_index][0]
            old_score = scores[duplicate_index]
            should_replace = (
                score > old_score
                if old_text == normalized
                else score >= old_score + 0.05
            )
            if should_replace:
                texts[duplicate_index] = text
                scores[duplicate_index] = score
                boxes[duplicate_index] = box
                existing[duplicate_index] = (
                    normalized,
                    center,
                    score,
                    box,
                )
            continue
        texts.append(text)
        scores.append(score)
        boxes.append(box)
        existing.append((normalized, center, score, box))
    return {"texts": texts, "scores": scores, "boxes": boxes}


def _canonicalize_orbital_text(text: str) -> str:
    """规范化常见 XPS 轨道 OCR；无法可靠解析时保留原文。"""
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 旧正则只能处理斜杠还在的写法，Fe2P12/Fe2P312 这类压缩写法会漏掉，
    # 后续把它们误当样品名。现在统一交给 parse_xps_orbital。
    raw = str(text or "").strip()
    parsed = parse_xps_orbital(raw)
    return str(parsed["canonical"]) if parsed else raw


def _is_xps_orbital_text(value: Any) -> bool:
    """判断文本是否是可识别的 XPS 轨道/峰标注。"""
    return bool(parse_xps_orbital(str(value or "")))


def _preferred_orbital_label(labels: list[str]) -> str | None:
    """把同一元素的多个自旋–轨道子峰合并成母轨道标题。"""
    parsed = [
        item for item in (parse_xps_orbital(str(v)) for v in labels)
        if item
    ]
    if not parsed:
        return None
    bases = list(dict.fromkeys(str(item["base_orbital"]) for item in parsed))
    if len(bases) == 1:
        return bases[0]
    return str(parsed[0]["canonical"])


def _orbital_key(text: str) -> tuple[str, str] | None:
    canonical = _canonicalize_orbital_text(text)
    match = re.fullmatch(
        r"([A-Z][a-z]?)\s*(\d)([spdf])(?:\s*\d/\d)?",
        canonical,
    )
    if not match:
        return None
    return match.group(1).casefold(), f"{match.group(2)}{match.group(3)}"


def _recover_rotated_xps_survey_labels(
    image: np.ndarray | None,
    cfg: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """Recover vertical XPS element labels by OCRing a rotated top crop.

    XPS survey figures put Mo 3d / C 1s / N 1s / O 1s vertically above their
    peaks.  The normal horizontal OCR pass reliably reads tick numbers but
    frequently drops those vertical labels.  This narrow, conditional pass is
    only used for small wide-scan XPS figures, so high-resolution spectra do
    not pay the extra OCR cost.
    """
    if image is None:
        return None
    height, width = image.shape[:2]
    if min(height, width) > 420:
        return None
    texts = [str(value).strip() for value in payload.get("texts") or []]
    joined = " ".join(texts)
    if not re.search(r"binding\s*(?:energy|ene|en)", joined, re.IGNORECASE):
        return None
    numeric_values: list[float] = []
    for value in texts:
        try:
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value):
                numeric_values.append(float(value))
        except ValueError:
            continue
    if not numeric_values or max(numeric_values) - min(numeric_values) < 350.0:
        return None
    existing_keys = {
        key for key in (_orbital_key(value) for value in texts) if key
    }
    if len(existing_keys) >= 5:
        return None

    crop_height = max(24, int(round(height * 0.42)))
    crop = image[:crop_height, :]
    rotated = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    scale = 2.0 if min(rotated.shape[:2]) <= 260 else 1.0
    rotated_payload: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="matcurvs_xps_ocr_") as directory:
        rotated_path = Path(directory) / "rotated.png"
        if not cv2.imwrite(str(rotated_path), rotated):
            return None
        try:
            rotated_payload = _persistent_ocr_payload(
                str(rotated_path),
                cfg,
                task="ocr",
                upscale=scale,
            )
        except Exception:
            rotated_payload = None
    if not isinstance(rotated_payload, dict):
        return None

    extra_texts: list[str] = []
    extra_scores: list[float] = []
    extra_boxes: list[list[list[float]]] = []
    r_texts = list(rotated_payload.get("texts") or [])
    r_scores = list(rotated_payload.get("scores") or [])
    r_boxes = list(rotated_payload.get("boxes") or [])
    for index, raw_text in enumerate(r_texts):
        canonical = _canonicalize_orbital_text(str(raw_text))
        key = _orbital_key(canonical)
        if key is None or key in existing_keys:
            continue
        if index >= len(r_boxes):
            continue
        box = r_boxes[index]
        center = _ocr_box_center(box)
        if center is None or len(box) < 4:
            continue
        points = [
            (float(point[0]) / scale, float(point[1]) / scale)
            for point in box
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        if len(points) < 4:
            continue
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        rotated_x = sum(xs) / len(xs)
        rotated_y = sum(ys) / len(ys)
        original_x = rotated_y
        original_y = (crop_height - 1) - rotated_x
        if not (0.0 <= original_x <= width and 0.0 <= original_y <= height):
            continue
        half_width = max(8.0, (max(ys) - min(ys)) / 2.0)
        half_height = max(16.0, (max(xs) - min(xs)) / 2.0)
        mapped_box = [
            [original_x - half_width, original_y - half_height],
            [original_x + half_width, original_y - half_height],
            [original_x + half_width, original_y + half_height],
            [original_x - half_width, original_y + half_height],
        ]
        extra_texts.append(canonical)
        extra_scores.append(
            float(r_scores[index]) if index < len(r_scores) else 0.0
        )
        extra_boxes.append(mapped_box)
        existing_keys.add(key)
    if not extra_texts:
        return None
    return {
        "texts": extra_texts,
        "scores": extra_scores,
        "boxes": extra_boxes,
    }


def _payload_left_axis_title_present(
    payload: dict[str, Any],
    image: np.ndarray,
) -> bool:
    """判断水平 OCR 是否已经读到左侧纵轴标题，避免重复旋转 OCR。"""
    height, width = image.shape[:2]
    texts = list(payload.get("texts") or [])
    boxes = list(payload.get("boxes") or [])
    for index, raw_text in enumerate(texts):
        if index >= len(boxes):
            continue
        center = _ocr_box_center(boxes[index])
        if center is None or not _looks_like_axis_title(str(raw_text)):
            continue
        if center[0] <= width * 0.28 and height * 0.05 <= center[1] <= height * 0.95:
            return True
    return False


def _payload_bottom_numeric_tick_count(
    payload: dict[str, Any],
    image: np.ndarray,
) -> int:
    """统计底部横轴附近的独立数字刻度，用于按需触发纵轴旋转 OCR。"""
    height, width = image.shape[:2]
    candidates: list[float] = []
    texts = list(payload.get("texts") or [])
    boxes = list(payload.get("boxes") or [])
    for index, raw_text in enumerate(texts):
        if index >= len(boxes):
            continue
        text = str(raw_text or "").strip()
        if not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
            continue
        center = _ocr_box_center(boxes[index])
        if center is None:
            continue
        center_x, center_y = center
        if center_y >= height * 0.74 and width * 0.04 <= center_x <= width * 0.98:
            candidates.append(center_x)
    minimum_gap = max(4.0, width * 0.025)
    selected: list[float] = []
    for value in sorted(candidates):
        if not selected or value - selected[-1] >= minimum_gap:
            selected.append(value)
    return len(selected)


def _payload_right_legend_label_count(
    payload: dict[str, Any],
    image: np.ndarray,
) -> int:
    """统计右侧图例区已识别出的样品标签，用于决定是否放大重做 OCR。"""
    height, width = image.shape[:2]
    texts = list(payload.get("texts") or [])
    boxes = list(payload.get("boxes") or [])
    seen: set[str] = set()
    for index, raw_text in enumerate(texts):
        if index >= len(boxes):
            continue
        center = _ocr_box_center(boxes[index])
        if center is None or center[0] < width * 0.55:
            continue
        text = str(raw_text or "").strip()
        if not text or re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
            continue
        allow_single = _is_one_letter_element(text)
        if not _looks_like_material_label(
            text,
            allow_single_element=allow_single,
            allow_parameter_label=True,
        ) or _looks_like_axis_title(text):
            continue
        seen.add(_normalize_material_label(text).casefold())
    return len(seen)


def _right_region_legend_swatch_rows(
    image: np.ndarray,
    crop_x0: int,
) -> int:
    """统计右侧对齐图例短横线的行数，避免把单个曲线片段误判为图例。"""
    crop = image[:, crop_x0:]
    if crop.size == 0:
        return 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    colored = (
        (hsv[:, :, 1] > 55)
        & (hsv[:, :, 2] > 35)
        & (gray < 240)
    )
    dark = (gray < 170) & (~colored)
    swatches: list[tuple[float, float]] = []
    for mask in (colored, dark):
        count, _, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8,
        )
        for index in range(1, count):
            x = float(stats[index, cv2.CC_STAT_LEFT])
            y = float(stats[index, cv2.CC_STAT_TOP])
            component_width = float(stats[index, cv2.CC_STAT_WIDTH])
            component_height = float(stats[index, cv2.CC_STAT_HEIGHT])
            area = float(stats[index, cv2.CC_STAT_AREA])
            # 图例色条通常短而扁；连续曲线或坐标框会明显更长/更厚。
            if (
                6.0 <= component_width <= width * 0.16
                and 1.0 <= component_height <= max(6.0, height * 0.035)
                and component_width >= component_height * 1.8
                and area >= 5.0
                and height * 0.04 <= y <= height * 0.88
            ):
                swatches.append((x, y))
    if len(swatches) < 2:
        return 0
    x_tolerance = max(8.0, width * 0.08)
    y_tolerance = max(7.0, height * 0.025)
    aligned_y: list[float] = []
    for x0, y0 in swatches:
        if any(
            abs(x1 - x0) <= x_tolerance
            and abs(y1 - y0) >= y_tolerance
            for x1, y1 in swatches
        ):
            aligned_y.append(float(y0))
    if len(aligned_y) < 2:
        return 0
    row_centers: list[float] = []
    for value in sorted(aligned_y):
        if not row_centers or value - row_centers[-1] >= y_tolerance * 0.6:
            row_centers.append(value)
    return len(row_centers)


def _right_region_has_multiple_traces(
    image: np.ndarray,
    crop_x0: int,
) -> bool:
    """判断右侧是否存在对齐排列的图例短横线，避免把曲线本身误判为图例。"""
    return _right_region_legend_swatch_rows(image, crop_x0) >= 2


def _payload_right_legend_needs_retry(
    payload: dict[str, Any],
    image: np.ndarray,
) -> bool:
    """判断右侧图例是否需要放大重做 OCR。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    旧触发只看“已识别标签 < 2”。当图中恰好把峰注释 COOH/M-O 误认成
    两个标签时会提前认为足够；现在同时统计右侧真实图例色条行数，若
    对齐标签数少于色条行数，就放大右侧复核。阈值来自几何对齐，不读取
    文件名、样品名或固定坐标。
    """
    height, width = image.shape[:2]
    if width < 220 or height < 80:
        return False
    crop_x0 = int(round(width * 0.68))
    swatch_rows = _right_region_legend_swatch_rows(image, crop_x0)
    if swatch_rows < 2:
        return False
    aligned_labels = 0
    texts = list(payload.get("texts") or [])
    boxes = list(payload.get("boxes") or [])
    for index, raw_text in enumerate(texts):
        if index >= len(boxes):
            continue
        center = _ocr_box_center(boxes[index])
        if center is None or center[0] < crop_x0:
            continue
        text = str(raw_text or "").strip()
        if (
            text
            and not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text)
            and (
                _looks_like_material_label(
                    text,
                    allow_single_element=_is_one_letter_element(text),
                    allow_parameter_label=True,
                )
                or re.search(r"=\s*\.?\d", text)
            )
        ):
            aligned_labels += 1
    # 有 2 行以上图例色条但只读到 0 个或明显少于行数的标签，或右侧出现
    # 等号式参数但尚未满足完整图例数量时，才付出一次额外放大 OCR 成本。
    return (aligned_labels < swatch_rows and aligned_labels < 2) or (
        aligned_labels < swatch_rows
        and any(
            re.search(r"[=＝]|x\$|I0", str(text or ""))
            for text in texts
        )
    )


def _select_aligned_legend_column(
    items: list[dict[str, Any]],
    *,
    width: int,
) -> list[dict[str, Any]]:
    """从候选文字中选出最右、纵向对齐的图例列。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    峰内化学键注释（COOH、M-O）和右侧条件图例（x=0.0…）可能同时满足
    “靠右 + 像材料标签”。真正的图例通常共享同一 x 起点并按 y 排列；
    这里按文字框**左边界**做容差聚类：真正的图例文字虽然长短不同、中心 x
    会变化，但起点通常与图例色条对齐；图内峰注释往往起点不同。优先保留
    条目数 >=2 的最右簇，避免把图内注释混入样品名绑定。
    """
    if len(items) < 2:
        return items
    def left_edge(item: dict[str, Any]) -> float:
        # bbox 是四点多边形；取最左 x 作为文字起点。旧实现按 center_x 聚类，
        # 长标签和短标签的中心会漂移，且过宽的图宽 12% 容差会把右侧峰注释
        # （COOH、CO2）并入参数图例簇。
        bbox = item.get("bbox") or []
        xs: list[float] = []
        if isinstance(bbox, (list, tuple)):
            for point in bbox:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    try:
                        xs.append(float(point[0]))
                    except (TypeError, ValueError):
                        continue
        return min(xs) if xs else float(item.get("center_x") or 0.0)

    # 图例首行的 OCR 框有时会把线型示例（短横/虚线段）一起框入，使该行
    # 左边界比其余只有文字的图例行偏左约 15~20 px。容差必须覆盖这段
    # 示例线宽；同时仍远小于图内峰注释与图例列之间的常见间距。
    tolerance = max(18.0, float(width) * 0.055)
    def box_height(item: dict[str, Any]) -> float:
        """估计文字高度；缺失 bbox 时返回 0，供纵向分行检查使用。"""
        bbox = item.get("bbox") or []
        ys: list[float] = []
        if isinstance(bbox, (list, tuple)):
            for point in bbox:
                if isinstance(point, (list, tuple)) and len(point) >= 2:
                    try:
                        ys.append(float(point[1]))
                    except (TypeError, ValueError):
                        continue
        return max(0.0, max(ys) - min(ys)) if ys else 0.0

    def has_distinct_rows(cluster: list[dict[str, Any]]) -> bool:
        """图例列必须真的纵向分行，不能把同一行被切碎的文字当成图例。

        OCR 偶尔把同一行标签拆成两个框；它们虽共享左边界，却不是两行
        图例。用相邻中心距与文字高度比较，只有在纵向真正分离时才接受
        该簇，从而避免把横向并列的注释误删成单项。
        """
        rows = sorted(
            float(item.get("center_y") or item.get("y") or 0.0)
            for item in cluster
        )
        heights = [height for item in cluster if (height := box_height(item)) > 0]
        median_height = float(np.median(heights)) if heights else 0.0
        minimum_gap = max(8.0, median_height * 0.55)
        return any(
            right - left >= minimum_gap
            for left, right in zip(rows, rows[1:])
        )

    ordered = sorted(
        items,
        key=left_edge,
        reverse=True,
    )
    clusters: list[list[dict[str, Any]]] = []
    for item in ordered:
        x = left_edge(item)
        if (
            clusters
            and abs(
                x
                - float(
                    np.median([
                        left_edge(member)
                        for member in clusters[-1]
                    ])
                )
            )
            <= tolerance
        ):
            clusters[-1].append(item)
        else:
            clusters.append([item])
    selected = next(
        (
            cluster for cluster in clusters
            if (
                len(cluster) >= 2
                and has_distinct_rows(cluster)
                and float(np.median([
                    left_edge(member) for member in cluster
                ])) >= float(width) * 0.55
            )
        ),
        next(
            (
                cluster for cluster in clusters
                if len(cluster) >= 2 and has_distinct_rows(cluster)
            ),
            clusters[0],
        ),
    )
    return sorted(selected, key=lambda item: float(item.get("y") or 0.0))


def _recover_left_vertical_axis_titles(
    image: np.ndarray | None,
    cfg: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """旋转左侧裁切区后补做 OCR，恢复横排 OCR 漏掉的纵轴标题。"""
    if image is None:
        return None
    height, width = image.shape[:2]
    crop_width = max(32, min(180, int(round(width * 0.24))))
    if crop_width >= width:
        return None
    crop = image[:, :crop_width]
    rotated = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    scale = 2.0 if min(rotated.shape[:2]) <= 280 else 1.0
    recovered: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="matcurvs_yaxis_ocr_") as directory:
        rotated_path = Path(directory) / "left_vertical.png"
        if not cv2.imwrite(str(rotated_path), rotated):
            return None
        try:
            recovered = _persistent_ocr_payload(
                str(rotated_path),
                cfg,
                task="ocr",
                upscale=scale,
            )
        except Exception:
            recovered = None
    if not isinstance(recovered, dict):
        return None

    extra_texts: list[str] = []
    extra_scores: list[float] = []
    extra_boxes: list[list[list[float]]] = []
    r_texts = list(recovered.get("texts") or [])
    r_scores = list(recovered.get("scores") or [])
    r_boxes = list(recovered.get("boxes") or [])
    for index, raw_text in enumerate(r_texts):
        text = str(raw_text or "").strip()
        if not text or not _looks_like_axis_title(text) or index >= len(r_boxes):
            continue
        raw_box = r_boxes[index]
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
            continue
        mapped_box: list[list[float]] = []
        for point in raw_box:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            rotated_x = float(point[0]) / scale
            rotated_y = float(point[1]) / scale
            # 顺时针旋转 90° 后：原图 x 对应旋转后 y，原图 y 对应反向的 x。
            original_x = rotated_y
            original_y = (crop.shape[0] - 1) - rotated_x
            if 0.0 <= original_x <= crop_width and 0.0 <= original_y < height:
                mapped_box.append([original_x, original_y])
        if len(mapped_box) < 4:
            continue
        extra_texts.append(text)
        extra_scores.append(
            float(r_scores[index]) if index < len(r_scores) else 0.0
        )
        extra_boxes.append(mapped_box)
    if not extra_texts:
        return None
    return {"texts": extra_texts, "scores": extra_scores, "boxes": extra_boxes}


def _recover_right_legend_ocr(
    image: np.ndarray | None,
    cfg: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, Any] | None:
    """放大右侧图例区后补做 OCR，仅补回样品标签和轴标题。"""
    if image is None:
        return None
    height, width = image.shape[:2]
    if width < 220:
        return None
    crop_x0 = int(round(width * 0.68))
    crop = image[:, crop_x0:]
    if crop.size == 0:
        return None
    scale = 2.0 if min(crop.shape[:2]) <= 360 else 1.5
    recovered: dict[str, Any] | None = None
    with tempfile.TemporaryDirectory(prefix="matcurvs_legend_ocr_") as directory:
        crop_path = Path(directory) / "right_legend.png"
        if not cv2.imwrite(str(crop_path), crop):
            return None
        try:
            recovered = _persistent_ocr_payload(
                str(crop_path),
                cfg,
                task="ocr",
                upscale=scale,
            )
        except Exception:
            recovered = None
    if not isinstance(recovered, dict):
        return None

    extra_texts: list[str] = []
    extra_scores: list[float] = []
    extra_boxes: list[list[list[float]]] = []
    r_texts = list(recovered.get("texts") or [])
    r_scores = list(recovered.get("scores") or [])
    r_boxes = list(recovered.get("boxes") or [])
    for index, raw_text in enumerate(r_texts):
        text = str(raw_text or "").strip()
        if (
            not text
            or re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text)
            or index >= len(r_boxes)
        ):
            continue
        allow_single = _is_one_letter_element(text)
        if not (
            _looks_like_axis_title(text)
            or _looks_like_material_label(
                text,
                allow_single_element=allow_single,
                allow_parameter_label=True,
            )
        ):
            continue
        raw_box = r_boxes[index]
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
            continue
        mapped_box: list[list[float]] = []
        for point in raw_box:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            x = float(point[0]) / scale + crop_x0
            y = float(point[1]) / scale
            if 0.0 <= x < width and 0.0 <= y < height:
                mapped_box.append([x, y])
        if len(mapped_box) < 4:
            continue
        extra_texts.append(text)
        extra_scores.append(
            float(r_scores[index]) if index < len(r_scores) else 0.0
        )
        extra_boxes.append(mapped_box)
    if not extra_texts:
        return None
    return {"texts": extra_texts, "scores": extra_scores, "boxes": extra_boxes}


def _enhance_ocr_payload(
    image_path: Path,
    cfg: dict[str, Any],
    payload: dict[str, Any] | None,
    image: np.ndarray | None,
) -> dict[str, Any] | None:
    """Recover missing short annotations on small, low-resolution figures."""
    if not isinstance(payload, dict):
        return payload
    texts = [str(value).strip() for value in payload.get("texts") or []]
    joined = " ".join(texts)
    has_binding = bool(re.search(r"binding\s*(?:energy|ene|en)", joined, re.I))
    orbital_re = re.compile(
        r"^[A-Za-z][A-Za-z]?\s*\d\s*[spdf](?:\s*\d/\d)?$",
        re.I,
    )
    has_orbital = any(orbital_re.fullmatch(value) for value in texts if value)
    if not has_binding:
        return payload
    if image is None:
        return payload

    def orbital_count(data: dict[str, Any] | None) -> int:
        if not isinstance(data, dict):
            return 0
        keys = {
            key
            for raw in data.get("texts") or []
            for key in [_orbital_key(
                _canonicalize_orbital_text(str(raw or ""))
            )]
            if key is not None
        }
        return len(keys)

    if has_orbital or orbital_count(payload) >= 1:
        return payload

    # ##20261216 qing.zhou [PROJECT-ONLY] [SPEED]
    # Vertical XPS survey labels are the common slow case.  Reusing the
    # already-running Paddle service on a rotated crop recovers Mo 3d / C 1s /
    # N 1s / O 1s in ~0.3 s.  Previously we launched RapidOCR first (~2.6 s
    # subprocess startup) and only then asked Paddle for the rotated pass.
    # Try the cheap persistent path first and only keep the expensive fallbacks
    # when it still cannot recover enough orbital labels.
    min_dimension = min(image.shape[:2])
    merged = payload
    rotated_xps = _recover_rotated_xps_survey_labels(
        image,
        cfg,
        merged,
    )
    if rotated_xps is not None:
        merged = _merge_ocr_payloads(merged, rotated_xps)
    # A small survey panel normally needs at least two orbitals to establish
    # that the annotations are element lines rather than a single orbital name.
    settle_threshold = 2 if min_dimension <= 320 else 1
    if orbital_count(merged) >= settle_threshold:
        return merged

    # First reuse the persistent Paddle model on an upscaled copy. This is
    # cheap and sometimes recovers small text labels without loading RapidOCR.
    if min_dimension <= 420:
        scale = 3.0 if min_dimension <= 300 else 2.0
        try:
            enhanced = _persistent_ocr_payload(
                str(image_path),
                cfg,
                task="ocr",
                upscale=scale,
            )
            merged = _merge_ocr_payloads(merged, enhanced, extra_scale=scale)
            texts = [str(value).strip() for value in merged.get("texts") or []]
        except Exception:
            pass
    if orbital_count(merged) >= settle_threshold:
        return merged
    # Narrow/vertical XPS annotations (Mo 3d, C 1s, O 1s) are much better in
    # RapidOCR on small panels. Only pay this cost when labels are still absent.
    if not any(orbital_re.fullmatch(value) for value in texts if value) and min(
        image.shape[:2]
    ) <= 420:
        rapid = _run_rapid_ocr_payload(str(image_path), cfg)
        merged = _merge_ocr_payloads(merged, rapid)
    return merged


def _prefer_clustered_legend_candidates(
    candidates: list[dict[str, Any]],
    curve_count: int,
    image_height: int,
    *,
    enabled: bool,
) -> list[dict[str, Any]]:
    """在 EIS 图中剔除远离完整图例簇的孤立元件文字。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    EIS 图常在上方绘制等效电路，OCR 会把 ``CsL``、``Rct`` 等电路元件
    当成一个黑色图例。真实图例中所有曲线项通常构成同一条纵向簇；只有
    当某个簇已经覆盖整张图的曲线数、且另有孤立候选时，才保留这个完整
    簇。多列图例、直接标注或单曲线图都不会触发过滤。
    """
    if (
        not enabled
        or curve_count < 2
        or len(candidates) <= curve_count
    ):
        return list(candidates)

    def center_y(item: dict[str, Any]) -> float:
        try:
            return float(
                item.get("center_y")
                if item.get("center_y") is not None
                else item.get("y")
                if item.get("y") is not None
                else -1.0
            )
        except (TypeError, ValueError):
            return -1.0

    ordered = sorted(candidates, key=center_y)
    if any(center_y(item) < 0.0 for item in ordered):
        return list(candidates)
    maximum_gap = max(32.0, float(max(1, image_height)) * 0.06)
    clusters: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = [ordered[0]]
    for item in ordered[1:]:
        if center_y(item) - center_y(current[-1]) <= maximum_gap:
            current.append(item)
        else:
            clusters.append(current)
            current = [item]
    clusters.append(current)
    complete = [cluster for cluster in clusters if len(cluster) >= curve_count]
    if len(complete) != 1:
        return list(candidates)
    keep = {id(item) for item in complete[0]}
    return [item for item in candidates if id(item) in keep]


def _refresh_semantic_series_bindings(
    semantics: dict[str, Any],
    curves: list[dict[str, Any]],
    image: np.ndarray | None,
) -> dict[str, Any]:
    """Bind curve labels once, using consistent rules for cold/cache paths."""
    output = dict(semantics)
    figure_kind = str(output.get("figure_kind") or "")
    technique = str(output.get("technique") or "")
    height = int(
        output.get("image_height")
        or (image.shape[0] if image is not None else 1)
    )
    text_detections = [
        item for item in output.get("text_detections") or []
        if isinstance(item, dict)
    ]
    reference_cards: list[dict[str, Any]] = []
    seen_reference_cards: set[tuple[str, str]] = set()
    for item in text_detections:
        raw_text = str(
            item.get("cleaned_text") or item.get("text") or ""
        ).strip()
        info = _reference_card_info(raw_text)
        if info is None:
            continue
        key = (str(info.get("card_id") or ""), raw_text.casefold())
        if key in seen_reference_cards:
            continue
        seen_reference_cards.add(key)
        reference_cards.append({
            **info,
            "bbox": item.get("bbox"),
            "center_x": item.get("center_x"),
            "center_y": item.get("center_y"),
            "ocr_score": item.get("ocr_score"),
            "color_class": item.get("color_class"),
        })
    # Preserve cards from semantic cache/upstream callers even when the OCR
    # detection list is absent from a minimal unit-test fixture.
    for item in output.get("reference_cards") or []:
        if not isinstance(item, dict):
            continue
        raw_text = str(item.get("text") or item.get("raw_text") or "").strip()
        info = _reference_card_info(raw_text) or item
        key = (str(info.get("card_id") or ""), raw_text.casefold())
        if key in seen_reference_cards:
            continue
        seen_reference_cards.add(key)
        reference_cards.append({**info, "text": raw_text})
    output["reference_cards"] = reference_cards

    # Reference cards are visual keys for stick patterns, not sample curves.
    # Keep them in ``reference_cards`` metadata and remove them from every
    # sample-label pool before color/order matching.
    phase_legend = [
        item for item in (output.get("phase_legend") or [])
        if isinstance(item, dict)
        and not _is_reference_card_label(
            str(item.get("cleaned_text") or item.get("text") or "")
        )
    ]
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 轨道注释（Ti 2p、Al 2p…）和图内键能标记不是样品图例。旧逻辑把
    # legend_candidates 的原始 OCR 框直接当作 label_pool，导致单曲线
    # XPS 图也因为没有“绑定到样品名”而被错误标成 degraded。
    # phase_legend 是语义层已经按图例色条、位置与对齐列筛选过的集合；
    # 旧顺序先取 label_color_candidates，会把图内官能团注释（如 COOH、
    # CO2）和真正的 x=0.0… 条件图例混在一起，甚至把同色注释拼成假样品名。
    raw_label_pool = list(
        phase_legend
        or output.get("legend_candidates")
        or output.get("label_color_candidates")
    )
    label_pool_raw = [
        item for item in raw_label_pool
        if isinstance(item, dict)
        and not _is_reference_card_label(
            str(
                item.get("cleaned_text")
                or item.get("text")
                or ""
            )
        )
        and not _is_xps_orbital_text(
            item.get("cleaned_text") or item.get("text") or ""
        )
        and _looks_like_material_label(
            str(
                item.get("cleaned_text")
                or item.get("text")
                or ""
            ),
            allow_single_element=(
                _is_one_letter_element(str(
                    item.get("cleaned_text")
                    or item.get("text")
                    or ""
                ))
                and float(item.get("width") or 0.0) > 0.0
                and float(item.get("center_x") or 0.0)
                >= float(item.get("width") or 0.0) * 0.55
            ),
            allow_parameter_label=True,
        )
    ]
    legend_cluster_filter = bool(
        figure_kind == "eis_spectrum"
        or technique.upper() == "EIS"
    )
    label_pool = _prefer_clustered_legend_candidates(
        label_pool_raw,
        len(curves),
        height,
        enabled=legend_cluster_filter,
    )
    phase_legend = _prefer_clustered_legend_candidates(
        phase_legend,
        len(curves),
        height,
        enabled=legend_cluster_filter,
    )
    legend_candidates = _prefer_clustered_legend_candidates(
        [
            item for item in output.get("legend_candidates") or []
            if isinstance(item, dict)
            and not _is_reference_card_label(
                str(item.get("cleaned_text") or item.get("text") or "")
            )
        ],
        len(curves),
        height,
        enabled=legend_cluster_filter,
    )
    output["phase_legend"] = phase_legend
    output["legend_candidates"] = legend_candidates
    output["label_color_candidates"] = label_pool
    direct_label_pool = _dedupe_label_detections([
        item for item in text_detections
        if not _is_xps_orbital_text(
            item.get("cleaned_text") or item.get("text") or ""
        )
        and not _is_reference_card_label(
            item.get("cleaned_text") or item.get("text") or ""
        )
        and _looks_like_material_label(
            str(item.get("cleaned_text") or item.get("text") or ""),
            allow_parameter_label=True,
        )
    ])
    binding_pool = _dedupe_label_detections(
        label_pool,
        legend_candidates,
        direct_label_pool,
    )
    selected_bindings: list[dict[str, Any]] = []
    if curves:
        if figure_kind == "xps_deconvolution":
            selected_bindings = _deconvolution_role_bindings(curves)
            selected_bindings = _attach_deconvolution_component_hints(
                selected_bindings,
                curves,
                output.get("xps_component_labels"),
                image,
            )
        elif figure_kind == "xps_survey":
            # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
            # XPS survey 曾因防止轨道标签污染而整体清空绑定，连多曲线叠图的
            # 红/绿样品名也一起丢掉。单曲线仍保持保守；多曲线仅在每条曲线
            # 都有同色、邻近且高置信的非轨道样品名时启用。
            selected_bindings = _bind_xps_survey_sample_labels(
                text_detections,
                curves,
                image,
                height,
            )
        else:
            ordered_pool = (
                label_pool
                if technique == "Raman"
                else phase_legend or output.get("legend_candidates") or []
            )
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # phase_legend/legend_candidates 来自原始 OCR。XPS 轨道注释即使
            # 被识别成压缩写法，也只描述峰而不是样品；在任何绑定入口先剔除。
            if technique == "XPS" or figure_kind.startswith("xps_"):
                ordered_pool = [
                    item for item in ordered_pool
                    if not (
                        isinstance(item, dict)
                        and _is_xps_orbital_text(
                            item.get("cleaned_text")
                            or item.get("text")
                            or item.get("raw_text")
                            or item.get("series")
                            or ""
                        )
                    )
                ]
            ordered_pool = _dedupe_label_detections(ordered_pool)
            # 同色实线/虚线/点线先按真实线型匹配；该证据比“纵向谁更高”
            # 更强，但只有在两侧都同时含实线与非实线且能完整一一对应时
            # 才启用，其余情况继续使用颜色与直接的曲线旁标签。
            style_bindings = _bind_series_by_line_style(
                image,
                binding_pool,
                curves,
            )
            if len(style_bindings) == len(curves):
                selected_bindings = style_bindings
            else:
                color_bindings = _bind_series_by_color(
                    binding_pool,
                    curves,
                    image,
                )
                direct_bindings, _ = _bind_series_labels(
                    text_detections,
                    curves,
                    height,
                    allow_right_side=True,
                    image_width=(
                        float(image.shape[1])
                        if image is not None
                        else output.get("image_width")
                    ),
                )
                direct_resolved = [
                    item for item in direct_bindings
                    if item.get("source") == "adjacent_curve_text"
                ]
                direct_names = [
                    str(item.get("series") or "").casefold()
                    for item in direct_resolved
                ]
                direct_complete = bool(
                    len(curves) >= 2
                    and len(direct_resolved) == len(curves)
                    and len(set(direct_names)) == len(direct_names)
                    and all(
                        float(item.get("binding_confidence") or 0.0) >= 0.55
                        for item in direct_resolved
                    )
                )
                if color_bindings and len(color_bindings) == len(curves):
                    selected_bindings = color_bindings
                elif direct_complete:
                    # Direct labels next to the right/left trace are stronger
                    # than a row-order guess over a detached legend block.
                    selected_bindings = direct_bindings
                else:
                    ordered_bindings = _bind_series_by_row_order(
                        ordered_pool,
                        curves,
                        height,
                    )
                    if technique == "Raman" and color_bindings:
                        selected_bindings = _merge_raman_row_bindings(
                            color_bindings,
                            ordered_bindings,
                        )
                    elif color_bindings:
                        selected_bindings = _merge_series_row_fallback(
                            color_bindings,
                            ordered_bindings,
                            len(curves),
                        )
                    else:
                        selected_bindings = ordered_bindings
                    if direct_complete and len(selected_bindings) < len(curves):
                        selected_bindings = direct_bindings
    if technique == "XPS" or figure_kind.startswith("xps_"):
        selected_bindings = [
            item for item in selected_bindings
            if not _is_xps_orbital_text(
                item.get("series")
                or item.get("raw_text")
                or item.get("text")
                or ""
            )
        ]
    selected_bindings = _harmonize_series_label_suffixes(selected_bindings)
    output["series_bindings"] = selected_bindings
    output["series_labels"] = [
        str(item.get("series") or "")
        for item in selected_bindings
        if item.get("series")
    ]
    confidences = [
        float(item.get("binding_confidence") or 0.0)
        for item in selected_bindings
        if item.get("binding_confidence") is not None
    ]
    output["series_label_confidence"] = (
        round(sum(confidences) / len(confidences), 4)
        if confidences else None
    )
    if figure_kind == "xps_deconvolution":
        review = bool(curves and len(selected_bindings) != len(curves))
    elif figure_kind == "xps_survey":
        # Survey annotations are element/orbital comments, not sample clauses.
        review = False
    else:
        requires_binding = bool(label_pool or phase_legend)
        review = bool(
            curves
            and requires_binding
            and (
                len(selected_bindings) != len(curves)
                or any(value < 0.65 for value in confidences)
            )
        )
    output["label_binding_review_required"] = review
    return output


def _image_semantics(
    image_path: str,
    cfg: dict[str, Any],
    curves: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read axis titles and legend labels with the lightweight RapidOCR env."""
    # ##20261212 qing.zhou [HARD-PATH] [OFFICIAL-DIFF]
    # 区分 series label、phase legend 和峰注释是项目新增逻辑。缓存版本必须
    # 参与 trajectory fingerprint，否则会复用旧错误标签。
    image = Path(image_path)
    cache_file = (
        _runtime_cache_root()
        / "data/matcurvs_outputs/semantic_cache.json"
    )
    image_sha256 = hashlib.sha256(image.read_bytes()).hexdigest()
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    if (
        image_sha256 in cache
        and int(cache[image_sha256].get("semantic_version", 0))
        >= SEMANTIC_VERSION
        and cache[image_sha256].get("pipeline_source_fingerprint")
        == _PIPELINE_SOURCE_FINGERPRINT
    ):
        cached_semantics = {
            **cache[image_sha256],
            "cache_hit": True,
        }
        if curves:
            cached_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            cached_semantics = _refresh_semantic_series_bindings(
                cached_semantics,
                curves,
                cached_image,
            )
        return cached_semantics
    try:
        payload = _persistent_ocr_payload(image_path, cfg, task="ocr")
    except Exception:
        payload = None
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if payload is None:
        payload = _run_rapid_ocr_payload(image_path, cfg)
        if payload is None:
            return {"available": False, "reason": "rapid_ocr_unavailable"}
    payload = _enhance_ocr_payload(image_path, cfg, payload, image)
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 旋转/缩小后的纵轴标题和图例最容易在首轮 OCR 中丢失。只在有明确需要
    # 时追加一次常驻 OCR：左轴已有底部数字刻度但无纵轴标题，或右侧出现
    # 对齐的图例短横线但标签不足。这样既不按样本特判，也不增加普遍耗时。
    if image is not None:
        image_height, image_width = image.shape[:2]
        if (
            not _payload_left_axis_title_present(payload, image)
            and _payload_bottom_numeric_tick_count(payload, image) >= 2
        ):
            recovered_axis = _recover_left_vertical_axis_titles(
                image,
                cfg,
                payload,
            )
            if recovered_axis is not None:
                payload = _merge_ocr_payloads(payload, recovered_axis)
        if (
            image_width >= 220
            and _payload_right_legend_needs_retry(payload, image)
        ):
            recovered_legend = _recover_right_legend_ocr(
                image,
                cfg,
                payload,
            )
            if recovered_legend is not None:
                payload = _merge_ocr_payloads(payload, recovered_legend)
    # ##20261215 qing.zhou [PROJECT-ONLY]
    # OCR payloads from real figures may contain empty/whitespace-only text
    # detections.  Filtering only ``texts`` shifted every later label relative
    # to ``boxes`` and ``scores`` (for example all x tick numbers moved one
    # position, producing a systematic ~5 degree x-axis offset in a Rietveld
    # plot).  Keep each text, box and score aligned as one row.
    raw_texts = list(payload.get("texts") or [])
    raw_boxes = list(payload.get("boxes") or [])
    raw_scores = list(payload.get("scores") or [])
    ocr_rows: list[tuple[str, Any, float]] = []
    for index, raw_text in enumerate(raw_texts):
        text = _canonicalize_orbital_text(str(raw_text).strip())
        if not text or index >= len(raw_boxes):
            continue
        box = raw_boxes[index]
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        score = float(raw_scores[index]) if index < len(raw_scores) else 0.0
        ocr_rows.append((text, box, score))
    texts = [row[0] for row in ocr_rows]
    boxes = [row[1] for row in ocr_rows]
    scores = [row[2] for row in ocr_rows]
    height, width = image.shape[:2] if image is not None else (1, 1)
    spatial_rows = []
    for text, box, ocr_score in ocr_rows:
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        spatial_rows.append((
            text,
            box,
            ocr_score,
            sum(xs) / len(xs),
            sum(ys) / len(ys),
        ))
    joined = " ".join(texts)
    has_intensity_axis = bool(
        re.search(r"intensity|counts|a\.?\s*u\.?", joined, re.IGNORECASE)
    )
    has_xrd_reference = bool(
        re.search(
            r"jcpds|icdd|icsd|pdf\s*#|powder\s+diffraction",
            joined,
            re.IGNORECASE,
        )
    )
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # (hkl) 晶面指数必须带括号，不能把 100/200 这类坐标刻度当作晶面。
    # OCR 经常保留左括号却漏掉右括号（如 "(110"），因此兼容半括号。
    miller_label_candidates: list[str] = []
    for text in texts:
        for match in re.finditer(r"[\(（]\s*([0-3]\d{1,2})\s*[\)）]?", text):
            miller_label_candidates.append(match.group(1))
    miller_label_candidates = sorted(set(miller_label_candidates))
    has_xrd_angle_text = bool(
        _THETA_AXIS_RE.search(joined)
        or re.search(r"powder\s+diffraction", joined, re.IGNORECASE)
    )
    has_miller_pattern = bool(
        miller_label_candidates
        and (has_intensity_axis or has_xrd_angle_text)
        and (
            len(miller_label_candidates) >= 2
            or has_xrd_angle_text
        )
    )
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 多 panel 裁剪图顶部可能残留相邻面板的 “2θ(degree)” 文字；不能拿整图
    # OCR 文本决定谱型。优先只读取靠近主图底部 x 轴或左侧 y 轴的标题。
    local_axis_titles = [
        text for text, _, _, center_x, center_y in spatial_rows
        if _looks_like_axis_title(text)
        and (
            center_y >= height * 0.68
            or (center_x <= width * 0.24 and center_y >= height * 0.08)
        )
        and center_y <= height * 0.995
    ]
    local_axis_text = " ".join(local_axis_titles)
    technique, axis_unit = _spectrum_type_from_text(local_axis_text)
    if technique is None:
        # 局部轴标题若已经明确单位，整图 OCR 只能补充同单位图型。这样
        # 可排除相邻 panel 残留的 "2θ(degree)" 把底部 Wavenumber 图误判为 XRD。
        global_technique, global_unit = _spectrum_type_from_text(joined)
        compatible = True
        if axis_unit and global_technique:
            compatible = bool(
                global_unit == axis_unit
                or (
                    axis_unit == "cm^-1"
                    and global_technique in {"Raman", "FTIR"}
                )
            )
        if global_technique and compatible:
            technique, axis_unit = global_technique, global_unit
    if technique is None and axis_unit is None and (
        has_xrd_angle_text
        or has_xrd_reference
        or has_miller_pattern
    ):
        technique, axis_unit = "XRD", "degree"
    axis_titles = [
        text for text, _, _, _, _ in spatial_rows
        if _looks_like_axis_title(text)
    ]
    numeric = {
        text for text in texts
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text)
    }
    orbital_labels: list[str] = []
    orbital_keys: set[tuple[str, str]] = set()
    for text in texts:
        parsed_orbital = parse_xps_orbital(text)
        if not parsed_orbital:
            continue
        canonical = str(parsed_orbital["canonical"])
        key = tuple(parsed_orbital["key"])
        if canonical not in orbital_labels:
            orbital_labels.append(canonical)
        orbital_keys.add(key)
    strong_elements_by_shell = {
        tuple(parsed["key"])
        for value in texts
        for parsed in [parse_xps_orbital(value)]
        if parsed and len(str(parsed["element"])) >= 2
    }

    def ambiguous_orbital(value: str) -> bool:
        parts = value.split()
        if len(parts) < 2 or parts[0] != "M":
            return False
        shell = parts[1]
        return any(
            element.startswith("m") and candidate_shell == shell
            for element, candidate_shell in strong_elements_by_shell
        )

    orbital_labels = [
        value for value in orbital_labels
        if not ambiguous_orbital(value)
    ]
    orbital_keys = {
        key for key in (
            _orbital_key(value) for value in orbital_labels
        ) if key
    }
    numeric_values = []
    for text in texts:
        try:
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", text):
                numeric_values.append(float(text))
        except ValueError:
            continue
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 有些 XPS 横轴只 OCR 出 "Energy (eV)" 而漏掉 Binding，但峰顶的
    # O 1s/C 1s/Fe 2p 等轨道标注仍在。若结合 0~1600 eV 范围与轨道标签，
    # 应提升为 XPS，而不是把它当成普通 energy curve。
    if (
        technique in {None, "Energy curve"}
        and orbital_labels
        and numeric_values
        and min(numeric_values) >= -20.0
        and max(numeric_values) <= 1600.0
    ):
        technique, axis_unit = "XPS", "eV"
    wide_xps_scan = (
        technique == "XPS"
        and bool(numeric_values)
        and (max(numeric_values) - min(numeric_values)) >= 350.0
        and min(numeric_values) >= -20.0
        and max(numeric_values) <= 1600.0
    )
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 深度剖析同时出现原子百分比与溅射/刻蚀时间，和单次 XPS survey 不是同一种
    # 数据结构，必须保留独立 figure_kind，避免触发 survey 的单曲线规则。
    depth_axis_scope = local_axis_text or joined
    is_xps_depth_profile = bool(
        technique == "XPS"
        and axis_unit is None
        and re.search(
            r"atomic\s*(?:percent(?:age)?|concentration|%)|at\.?\s*%",
            depth_axis_scope,
            re.IGNORECASE,
        )
        and _XPS_DEPTH_AXIS_RE.search(depth_axis_scope)
    )
    is_xps_survey = bool(
        technique == "XPS"
        and not is_xps_depth_profile
        and (
            len(orbital_keys) >= 3
            or wide_xps_scan
            or re.search(r"\bsurvey\b|full\s*scan|wide\s*scan", joined, re.IGNORECASE)
        )
    )
    orbital = (
        None
        if is_xps_survey
        else _preferred_orbital_label(orbital_labels)
    )
    bond_labels = [
        _normalize_material_label(text)
        for text in texts
        if re.fullmatch(
            r"(?:C[-=]O|O[-=]H|C=O|C-O|O-H)",
            text.strip(),
            re.IGNORECASE,
        )
    ]
    xps_component_labels = (
        _xps_component_candidates(ocr_rows, image)
        if technique == "XPS"
        else []
    )
    looks_like_xps_fit = _looks_like_xps_deconvolution_components(
        xps_component_labels,
        image.shape[:2] if image is not None else (height, width),
    )
    figure_kind = "generic_curve"
    if technique == "FTIR":
        optical_axis_text = local_axis_text or joined
        figure_kind = (
            "ftir_absorbance"
            if re.search(
                r"\babsorbance\b|\babsorption\b|吸光度|吸收谱",
                optical_axis_text,
                re.IGNORECASE,
            )
            else "ftir_transmittance"
        )
    elif technique == "XPS":
        if is_xps_depth_profile:
            figure_kind = "xps_depth_profile"
        elif is_xps_survey:
            figure_kind = "xps_survey"
        elif (
            len(set(bond_labels)) >= 2
            or looks_like_xps_fit
            or re.search(
                r"deconvolut|component|envelope|fitted|拟合|分峰",
                joined,
                re.IGNORECASE,
            )
        ):
            figure_kind = "xps_deconvolution"
        else:
            figure_kind = "xps_spectrum"
    elif technique == "Raman":
        figure_kind = "raman_spectrum"
    elif technique == "XRD":
        figure_kind = (
            "xrd_rocking_curve"
            if axis_unit == "arcsec"
            else "xrd_pattern"
        )
    elif technique == "XAFS":
        figure_kind = (
            "xafs_rspace"
            if axis_unit == "Å"
            else "xafs_spectrum"
        )
    elif technique == "EIS":
        figure_kind = "eis_spectrum"
    elif technique == "UV-Vis":
        # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
        # 波长轴只决定 UV-Vis/NIR 家族；纵轴语义进一步区分透过率与
        # 反射率。局部轴标题优先，避免多 panel 图把相邻图的 Transmittance
        # 或 Reflectance 误贴到当前图上。
        optical_axis_text = local_axis_text or joined
        if not re.search(
            r"transmittance|transmission|reflectance|reflectivity|absorbance"
            r"|透过率|透射率|反射率|吸光度",
            optical_axis_text,
            re.IGNORECASE,
        ):
            optical_axis_text = joined
        if re.search(
            r"\btransmittance\b|\btransmission\b|透过率|透射率",
            optical_axis_text,
            re.IGNORECASE,
        ):
            figure_kind = "uv_vis_transmittance"
        elif re.search(
            r"\breflectance\b|\breflectivity\b|反射率|反射光谱|反射谱",
            optical_axis_text,
            re.IGNORECASE,
        ):
            figure_kind = "uv_vis_reflectance"
        else:
            figure_kind = "uv_vis_spectrum"
    elif technique == "Energy curve":
        figure_kind = "energy_curve"
    labels: list[str] = []
    for text in texts:
        cleaned = _normalize_material_label(text)
        if not cleaned or text in numeric:
            continue
        if re.fullmatch(r"\(?[a-z]\)?", text.strip(), re.IGNORECASE):
            continue
        if _looks_like_axis_title(text) or len(text) > 60:
            continue
        parsed_orbital = parse_xps_orbital(text)
        display_label = (
            str(parsed_orbital["canonical"]) if parsed_orbital else cleaned
        )
        if (
            parsed_orbital
            or cleaned in bond_labels
            or _looks_like_material_label(
                text,
                allow_parameter_label=True,
            )
        ) and display_label not in labels:
            labels.append(display_label)
    labels = [
        value for value in labels
        if not ambiguous_orbital(value)
    ]
    right_legend_detections = []
    top_legend_detections = []
    legend_detections = []
    annotation_positions = []
    annotation_labels = []
    detections = []
    for text, box, ocr_score in ocr_rows:
        if len(box) < 4:
            continue
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)
        cleaned_text = (
            text.replace("{C", "3C")
            .replace("{", "")
            .replace("}", "")
        )
        detections.append({
            "text": text,
            "cleaned_text": cleaned_text,
            "normalized_text": _normalize_material_label(cleaned_text),
            "bbox": box,
            "center_x": center_x,
            "center_y": center_y,
            "width": width,
            "height": height,
            "ocr_score": ocr_score,
            "color_class": _legend_color_class(image, box),
        })
    reference_cards: list[dict[str, Any]] = []
    seen_reference_cards: set[tuple[str, str]] = set()
    for item in detections:
        raw_text = str(item.get("text") or "").strip()
        info = _reference_card_info(raw_text)
        if info is None:
            continue
        key = (str(info.get("card_id") or ""), raw_text.casefold())
        if key in seen_reference_cards:
            continue
        seen_reference_cards.add(key)
        reference_cards.append({
            **info,
            "bbox": item.get("bbox"),
            "center_x": item.get("center_x"),
            "center_y": item.get("center_y"),
            "ocr_score": item.get("ocr_score"),
            "color_class": item.get("color_class"),
        })
        is_axis_text = _looks_like_axis_title(text)
        parsed_orbital = parse_xps_orbital(text)
        is_orbital = bool(parsed_orbital)
        is_bond = _normalize_material_label(cleaned_text) in bond_labels
        single_right_legend = bool(
            center_x >= width * 0.55 and _is_one_letter_element(text)
        )
        if is_orbital or is_bond:
            annotation_positions.append({
                "text": (
                    str(parsed_orbital["canonical"])
                    if parsed_orbital
                    else _normalize_material_label(cleaned_text)
                ),
                "raw_text": text,
                "bbox": box,
                "center_x": center_x,
                "center_y": center_y,
                "kind": "orbital" if is_orbital else "bond",
            })
        if (
            height * 0.05 <= center_y <= height * 0.92
            and width * 0.05 <= center_x <= width * 0.98
            and text not in numeric
            and not is_axis_text
            and not is_orbital
            and _looks_like_material_label(
                cleaned_text,
                allow_single_element=single_right_legend,
                allow_parameter_label=True,
            )
        ):
            item = {
                "raw_text": text,
                "text": _normalize_material_label(cleaned_text),
                "cleaned_text": _normalize_material_label(cleaned_text),
                "y": center_y,
                "center_y": center_y,
                "center_x": center_x,
                "bbox": box,
                "ocr_score": ocr_score,
                "confidence": round(ocr_score, 4),
                "color_class": _legend_color_class(image, box),
            }
            legend_detections.append(item)
        if (
            center_x >= width * 0.55
            # 右上角图例的第一行常常位于 5%–8% 图高；旧的 8% 下界会把
            # x=0.0 这类首行标签排除，只剩后面几行，导致颜色绑定错位。
            and height * 0.04 <= center_y <= height * 0.86
            and text not in numeric
            and not is_axis_text
            and not is_orbital
            and _looks_like_material_label(
                text,
                allow_single_element=_is_one_letter_element(text),
                allow_parameter_label=True,
            )
            and text.lower() not in {"e)", "c", "(c)", "(b)"}
        ):
            right_legend_detections.append({
                "raw_text": text,
                "text": _normalize_material_label(cleaned_text),
                "y": center_y,
                "center_y": center_y,
                "center_x": center_x,
                "bbox": box,
                "confidence": round(ocr_score, 4),
                "color_class": _legend_color_class(image, box),
            })
        if (
            center_x >= width * 0.05
            and height * 0.04 <= center_y <= height * 0.86
            and text not in numeric
            and not is_axis_text
            and not is_orbital
            and _looks_like_material_label(
                cleaned_text,
                allow_parameter_label=True,
            )
            and not re.fullmatch(r"\(?[a-z][).]?", text, re.IGNORECASE)
        ):
            top_legend_detections.append({
                "text": _normalize_material_label(cleaned_text),
                "cleaned_text": _normalize_material_label(cleaned_text),
                "y": center_y,
                "center_y": center_y,
                "center_x": center_x,
                "bbox": box,
                "ocr_score": ocr_score,
                "confidence": round(ocr_score, 4),
                "color_class": (
                    _legend_color_class(image, box)
                ),
            })
        if (
            text in numeric
            and height * 0.12 <= center_y <= height * 0.80
        ):
            annotation_labels.append(text)
    # 右侧存在多行对齐图例时，只保留同一图例列，避免峰内化学键/官能团
    # 注释与条件图例混在一起改变绑定数量。
    if right_legend_detections:
        right_legend_detections = _select_aligned_legend_column(
            right_legend_detections,
            width=width,
        )
    right_swatch_rows = _right_region_legend_swatch_rows(
        image,
        int(round(width * 0.55)),
    ) if image is not None else 0
    prefer_right_legend = bool(
        right_legend_detections
        and (
            right_swatch_rows >= 2
            or any(
                re.search(r"[=＝]", str(item.get("text") or ""))
                for item in right_legend_detections
            )
        )
    )
    if not legend_detections:
        if curves and len(top_legend_detections) == len(curves):
            legend_detections = top_legend_detections
        else:
            legend_detections = (
                right_legend_detections
                if right_legend_detections
                else top_legend_detections
            )
    elif prefer_right_legend:
        legend_detections = right_legend_detections
    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 顶置/居中图例并不总在画面右侧，旧逻辑只对 right_legend_detections
    # 做列对齐筛选。若直接把图内峰注释也放进 legend_detections，虚线/
    # 同色曲线的图例数量会多于真实样本数，行序绑定随即失效。这里统一
    # 再按左边界和纵向分行筛一次；单行并列图例没有可分离的多行簇时会
    # 原样返回，不会被误删。
    legend_detections = _select_aligned_legend_column(
        legend_detections,
        width=width,
    )
    legend_detections.sort(key=lambda item: item["y"])
    miller_labels = (
        sorted(set(miller_label_candidates))
        if technique == "XRD"
        else []
    )
    annotation_labels = [
        value for value in annotation_labels
        if value not in set(miller_labels)
    ]
    result = {
        "semantic_version": SEMANTIC_VERSION,
        "pipeline_source_fingerprint": _PIPELINE_SOURCE_FINGERPRINT,
        "available": True,
        "technique": technique,
        "axis_unit": axis_unit,
        "figure_kind": figure_kind,
        "orbital": orbital,
        "orbital_labels": orbital_labels,
        "bond_labels": bond_labels,
        "xps_component_labels": xps_component_labels,
        "axis_titles": axis_titles,
        "local_axis_titles": local_axis_titles,
        "labels": labels,
        "series_labels": [],
        "series_bindings": [],
        "series_label_confidence": None,
        "reference_cards": reference_cards,
        "phase_legend": legend_detections,
        "label_binding_review_required": False,
        "annotation_labels": annotation_labels,
        "annotation_positions": annotation_positions,
        "miller_labels": miller_labels,
        "peak_labels": sorted(
            numeric - set(miller_labels),
            key=lambda value: float(value),
        ),
        "axis_tick_hints": _numeric_axis_tick_hints(
            detections,
            width,
            height,
        ),
        "ocr_texts": texts,
        # ##20261215 qing.zhou [PROJECT-ONLY]
        # Keep OCR boxes with the semantic result. Rietveld/series binding must
        # use the actual text locations and adjacent legend swatches instead of
        # assuming fixed colours such as blue=Sim, red=Exp, green=Difference.
        "text_detections": detections,
        "ocr_scores": [
            round(score, 4)
            for score in scores
        ],
        "image_height": height,
        "legend_candidates": [
            item for item in detections
            if (
                item.get("center_y", height) <= height * 0.35
                and item.get("text") not in numeric
                and not parse_xps_orbital(str(item.get("text") or ""))
                and _looks_like_material_label(str(
                    item.get("cleaned_text")
                    or item.get("text")
                    or ""
                ), allow_single_element=(
                    _is_one_letter_element(str(
                        item.get("cleaned_text")
                        or item.get("text")
                        or ""
                    ))
                    and float(item.get("center_x") or 0.0)
                    >= float(item.get("width") or 0.0) * 0.55
                ), allow_parameter_label=True)
                and not re.search(
                    r"binding energy|raman shift|2\s*theta|intensity|"
                    r"energy|potential|current|capacity|voltage",
                    str(item.get("text") or ""),
                    re.IGNORECASE,
                )
                and not re.fullmatch(
                    r"\(?[a-z][).]?",
                    str(item.get("text") or ""),
                    re.IGNORECASE,
                )
            )
        ],
        "label_color_candidates": _series_color_candidates(
            legend_detections or detections,
            orbital,
        ),
    }
    if curves:
        result = _refresh_semantic_series_bindings(
            result,
            curves,
            image,
        )
    cache[image_sha256] = result
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, cache_file)
    return {**result, "cache_hit": False}


def _overlay_color(index: int, color_class: str | None = None) -> tuple[int, int, int]:
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # overlay 的职责是把提取结果从原图上清楚地区分出来。旧映射对黑色/
    # 灰色曲线仍使用深灰描边，叠加后几乎与原线同色，用户无法判断是否
    # 真正覆盖；这里统一使用高对比色，而不是照抄源曲线颜色。
    return shared_overlay_color(index, color_class)


def _overlay_palette(index: int) -> tuple[int, int, int]:
    """返回高对比度的曲线叠加色，循环长度足以覆盖常见多谱线图。"""
    palette = [
        (0, 165, 255),
        (255, 190, 0),
        (0, 220, 0),
        (220, 0, 220),
        (255, 210, 0),
        (0, 80, 255),
        (180, 230, 60),
        (30, 180, 240),
    ]
    return palette[index % len(palette)]


def _overlay_colors_for_curves(
    color_classes: list[str],
) -> list[tuple[int, int, int]]:
    """为每条曲线分配互不重复的高对比度叠加色。

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    同一张灰阶图里的多条实线/虚线可能都被归类成 ``black`` 或 ``gray``。
    旧代码按颜色类别查同一张表，导致三条曲线在 overlay 中全部画成同一
    种颜色，看似只提出了一条。这里保留首选颜色，但在发生冲突时沿通用
    调色板换色，确保每条轨迹和峰标记都可独立辨认。
    """
    return overlay_colors_for_classes(color_classes)


def _overlay_safe_label(label: Any, curve_index: int) -> str:
    """Return an OpenCV-renderable label instead of question-mark glyphs."""
    raw = str(label or "").strip()
    if "总包络" in raw:
        return "envelope"
    if "基线" in raw or "辅助线" in raw:
        return "baseline"
    if "辅助曲线" in raw:
        return "auxiliary"
    component = re.search(r"拟合组分\s*(\d+)", raw)
    if component:
        return f"component {component.group(1)}"
    if raw and raw.isascii():
        return raw[:28]
    ascii_text = re.sub(r"[^A-Za-z0-9_.\-\s]+", " ", raw).strip()
    return ascii_text[:28] or f"curve_{curve_index + 1}"


def _draw_peak_marker(
    canvas: np.ndarray,
    x: int,
    y: int,
    color: tuple[int, int, int],
    curve_index: int,
    *,
    radius: int = 4,
    outline_only: bool = False,
) -> None:
    """在 overlay 上绘制可区分的曲线专属峰标记。

    不同曲线使用不同形状；同一像素出现多条曲线的峰时，第一条保持实心，
    后续曲线使用更大的同心轮廓，避免后绘制的实心标记把前一条完全遮住。
    """
    shape = int(curve_index) % 4
    r = max(2, int(radius))

    def polygon_points(size: int) -> np.ndarray:
        if shape == 1:
            return np.asarray([
                [x, y - size],
                [x - size, y + size],
                [x + size, y + size],
            ], dtype=np.int32)
        if shape == 3:
            return np.asarray([
                [x, y - size],
                [x + size, y],
                [x, y + size],
                [x - size, y],
            ], dtype=np.int32)
        return np.asarray([
            [x - size, y - size],
            [x + size, y - size],
            [x + size, y + size],
            [x - size, y + size],
        ], dtype=np.int32)

    def draw(size: int, paint: tuple[int, int, int], thickness: int) -> None:
        if shape == 0:
            cv2.circle(canvas, (x, y), size, paint, thickness, cv2.LINE_AA)
        elif thickness < 0:
            cv2.fillPoly(canvas, [polygon_points(size)], paint, cv2.LINE_AA)
        else:
            cv2.polylines(
                canvas,
                [polygon_points(size)],
                True,
                paint,
                thickness,
                cv2.LINE_AA,
            )

    if outline_only:
        # 轮廓层给重合峰留出可辨识空间；白边保证在任何原图颜色上都可见。
        draw(r + 1, (255, 255, 255), 4)
        draw(r, color, 2)
    else:
        draw(r + 2, (255, 255, 255), -1)
        draw(r, color, -1)


def _locate_peak_pixel(
    curve: dict[str, Any],
    peak: dict[str, Any],
) -> tuple[float, float] | None:
    """把峰位映射回该曲线在原图中的像素点，不跨曲线借用轨迹。"""
    pixel = [
        (float(point[0]), float(point[1]))
        for point in curve.get("pixel_points") or []
        if isinstance(point, (list, tuple)) and len(point) >= 2
    ]
    if not pixel:
        return None
    target = float(
        peak.get("peak_position")
        or peak.get("binding_energy_eV")
        or peak.get("raman_shift_cm1")
        or 0.0
    )
    paired = [
        (float(point[0]), float(point[1]))
        for point in (
            curve.get("x_real_y_pixel_points")
            or curve.get("real_points")
            or []
        )
        if isinstance(point, (list, tuple)) and len(point) >= 2
    ]
    if len(paired) == len(pixel):
        selected = min(
            range(len(paired)),
            key=lambda index: abs(paired[index][0] - target),
        )
        return pixel[selected]
    # 无标定或点数不一致时，峰位可能本身就是像素 x；仍取最近的实际轨迹点。
    return min(pixel, key=lambda point: abs(point[0] - target))


def _overlay_plot_frame(
    image: np.ndarray,
    calibration: dict[str, Any],
) -> tuple[int, int, int, int]:
    """Resolve the source plot frame used by the reconstructed overlay preview.

    ##20261221 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    旧 overlay 下半区按提取曲线自身的 min/max 映射坐标，导致 x/y 轴被拉伸，
    与原图范围不一致。这里优先使用 Axis 标定阶段保存的 plot_area；没有时
    再使用本地图框检测。所有坐标仍来自原图像素，不改变导出的 CSV/JSON。
    """
    calibration = calibration if isinstance(calibration, dict) else {}
    height, width = image.shape[:2]
    diagnostics = calibration.get("diagnostics") or {}
    candidates = [
        (calibration.get("axis_detection") or {}).get("plot_area"),
        calibration.get("plot_area"),
        (diagnostics.get("x") or {}).get("plot_area"),
        (diagnostics.get("y") or {}).get("plot_area"),
    ]
    for candidate in candidates:
        if not isinstance(candidate, (list, tuple)) or len(candidate) < 4:
            continue
        try:
            x0, y0, x1, y1 = (float(value) for value in candidate[:4])
        except (TypeError, ValueError):
            continue
        if not all(np.isfinite(value) for value in (x0, y0, x1, y1)):
            continue
        # 归一化图框（0..1）也允许进入这里；统一换算为原图像素。
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5:
            x0, x1 = x0 * width, x1 * width
            y0, y1 = y0 * height, y1 * height
        if x1 <= x0 or y1 <= y0:
            continue
        if x0 < -2 or y0 < -2 or x1 > width + 2 or y1 > height + 2:
            continue
        frame = (
            max(0, int(round(x0))),
            max(0, int(round(y0))),
            min(width - 1, int(round(x1))),
            min(height - 1, int(round(y1))),
        )
        if frame[2] - frame[0] >= 2 and frame[3] - frame[1] >= 2:
            return frame
    fx0, fy0, fx1, fy1 = _chart_frame(image)
    return fx0, fy0, fx1, fy1


def _overlay_axis_value(
    mapping: dict[str, Any],
    pixel: float,
) -> float | None:
    """Map one source pixel to an axis value using coefficients or ticks."""
    if not isinstance(mapping, dict):
        return None
    coefficients = mapping.get("coefficients") or []
    if isinstance(coefficients, (list, tuple)) and len(coefficients) >= 2:
        try:
            value = _map_axis_value(mapping, float(pixel))
        except (KeyError, TypeError, ValueError, OverflowError):
            value = None
        if value is not None and np.isfinite(value):
            return float(value)
    if mapping.get("kind") not in (None, "", "linear"):
        return None
    observations: list[tuple[float, float]] = []
    for tick in mapping.get("ticks") or []:
        if not isinstance(tick, dict):
            continue
        try:
            tick_pixel = float(tick["pixel"])
            tick_value = float(tick["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(tick_pixel) and np.isfinite(tick_value):
            observations.append((tick_pixel, tick_value))
    if len(observations) < 2:
        return None
    pixels = np.asarray([item[0] for item in observations], dtype=float)
    values = np.asarray([item[1] for item in observations], dtype=float)
    if float(np.ptp(pixels)) <= 1e-9 or float(np.ptp(values)) <= 1e-12:
        return None
    slope, intercept = np.polyfit(pixels, values, 1)
    mapped = float(slope * float(pixel) + intercept)
    return mapped if np.isfinite(mapped) else None


def _overlay_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _overlay_axis_endpoints(
    calibration: dict[str, Any],
    frame: tuple[int, int, int, int],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Return source-frame x-left/x-right and y-top/y-bottom values."""
    calibration = calibration if isinstance(calibration, dict) else {}
    x0, y0, x1, y1 = (float(value) for value in frame)
    diagnostics = calibration.get("diagnostics") or {}
    diagnostic_x = diagnostics.get("x") or {}
    diagnostic_y = diagnostics.get("y") or {}
    x_mapping = calibration.get("x") or {}
    y_mapping = calibration.get("y") or {}

    def first_number(*values: Any) -> float | None:
        for value in values:
            number = _overlay_number(value)
            if number is not None:
                return number
        return None

    left_value = first_number(
        diagnostic_x.get("x_plot_left_value"),
        calibration.get("x_plot_left_value"),
    )
    right_value = first_number(
        diagnostic_x.get("x_plot_right_value"),
        calibration.get("x_plot_right_value"),
    )
    if left_value is None:
        left_value = _overlay_axis_value(x_mapping, x0)
    if right_value is None:
        right_value = _overlay_axis_value(x_mapping, x1)
    x_ticks = sorted(
        (
            (float(tick["pixel"]), float(tick["value"]))
            for tick in x_mapping.get("ticks") or []
            if isinstance(tick, dict)
            and _overlay_number(tick.get("pixel")) is not None
            and _overlay_number(tick.get("value")) is not None
        ),
        key=lambda item: item[0],
    )
    if len(x_ticks) >= 2:
        if left_value is None:
            left_value = x_ticks[0][1]
        if right_value is None:
            right_value = x_ticks[-1][1]

    top_value = first_number(
        diagnostic_y.get("y_plot_top_value"),
        calibration.get("y_plot_top_value"),
    )
    bottom_value = first_number(
        diagnostic_y.get("y_plot_bottom_value"),
        calibration.get("y_plot_bottom_value"),
    )
    if top_value is None:
        top_value = _overlay_axis_value(y_mapping, y0)
    if bottom_value is None:
        bottom_value = _overlay_axis_value(y_mapping, y1)
    y_ticks = sorted(
        (
            (float(tick["pixel"]), float(tick["value"]))
            for tick in y_mapping.get("ticks") or []
            if isinstance(tick, dict)
            and _overlay_number(tick.get("pixel")) is not None
            and _overlay_number(tick.get("value")) is not None
        ),
        key=lambda item: item[0],
    )
    if len(y_ticks) >= 2:
        if top_value is None:
            top_value = y_ticks[0][1]
        if bottom_value is None:
            bottom_value = y_ticks[-1][1]
    return left_value, right_value, top_value, bottom_value


def _overlay_axis_label(value: float) -> str:
    absolute = abs(float(value))
    if absolute >= 1_000_000 or (0.0 < absolute < 0.001):
        return f"{float(value):.2e}"
    precision = 1 if absolute >= 100.0 else 2 if absolute >= 1.0 else 3
    text = f"{float(value):.{precision}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", "+0"} else text


def _write_curve_overlay(
    *,
    output_dir: Path,
    image_path: str,
    curves: list[dict[str, Any]],
    semantics: dict[str, Any],
    peak_analysis: list[dict[str, Any]],
    calibration: dict[str, Any],
) -> Path | None:
    """Create a visual extraction + peak report preview for interactive output."""
    source = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if source is None or not curves:
        return None
    source_height, source_width = source.shape[:2]
    # 输出预览会同时包含原图与下方重建曲线。大分辨率原图若 1:1 放入，
    # 下方分析区只剩整张图高度的约十分之一，几乎看不清；统一按最大展示宽
    # 度缩放，既保留细节，也让曲线/峰预览始终可读。原始像素数据不受影响。
    max_display_width = 1500
    display_width = min(source_width, max_display_width)
    canvas_width = max(960, display_width + 80)
    header_height = 54
    scale = display_width / max(1, source_width)
    display_height = max(1, int(round(source_height * scale)))
    plot_height = 285
    footer_height = 42
    canvas_height = (
        header_height + display_height + plot_height + footer_height
    )
    canvas = np.full((canvas_height, canvas_width, 3), 249, dtype=np.uint8)
    canvas[header_height:header_height + display_height, :] = 255

    annotated = source.copy()
    inverse_scale = 1.0 / max(scale, 1e-6)
    trace_thickness = max(2, int(round(3.0 * inverse_scale)))
    marker_ring_radius = max(3, int(round(5.0 * inverse_scale)))
    marker_core_radius = max(2, int(round(2.0 * inverse_scale)))
    curve_color_classes = [
        _curve_color_class(source, curve)
        for curve in curves
    ]
    overlay_colors = _overlay_colors_for_curves(curve_color_classes)
    overlay_frame = _overlay_plot_frame(source, calibration)
    resolved_overlay_points: list[tuple[list[list[float]], str]] = []
    for curve in curves:
        resolved_overlay_points.append(
            curve_overlay_pixel_points(
                curve,
                (source_height, source_width),
                plot_frame=overlay_frame,
                calibration=calibration,
            )
        )
    for curve_index, curve in enumerate(curves):
        color = overlay_colors[curve_index]
        resolved_points, _ = resolved_overlay_points[curve_index]
        points = [
            (int(round(float(x))), int(round(float(y))))
            for x, y in resolved_points
        ]
        if curve.get("trace_kind") == "marker_only":
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # EIS 等离散 marker 图只画点中心，禁止用折线跨过空白或把图例
            # 符号接入数据轨迹。
            for px, py in points:
                cv2.circle(
                    annotated,
                    (px, py),
                    marker_ring_radius,
                    color,
                    max(2, int(round(2.0 * inverse_scale))),
                    cv2.LINE_AA,
                )
                cv2.circle(
                    annotated,
                    (px, py),
                    marker_core_radius,
                    color,
                    -1,
                    cv2.LINE_AA,
                )
        elif len(points) >= 2:
            cv2.polylines(
                annotated,
                [np.asarray(points, dtype=np.int32)],
                False,
                color,
                trace_thickness,
                cv2.LINE_AA,
            )
    # 每条曲线的峰用该曲线自己的 overlay 颜色和形状绘制。多条曲线在同一
    # 位置重合时只扩大为同心轮廓，不再用同一黄色实心点覆盖前一条峰。
    annotated_peak_positions: list[tuple[int, int]] = []
    for item in peak_analysis:
        curve_index = int(item.get("curve_index") or 1) - 1
        if not (0 <= curve_index < len(curves)):
            continue
        curve = curves[curve_index]
        marker_color = overlay_colors[curve_index]
        for peak in item.get("peaks") or []:
            if not isinstance(peak, dict):
                continue
            located = _locate_peak_pixel(curve, peak)
            if located is None:
                continue
            px, py = int(round(located[0])), int(round(located[1]))
            overlap_count = sum(
                1 for old_x, old_y in annotated_peak_positions
                if abs(old_x - px) <= 4 and abs(old_y - py) <= 4
            )
            _draw_peak_marker(
                annotated,
                px,
                py,
                marker_color,
                curve_index,
                radius=max(
                    3,
                    int(round(
                        (4 if overlap_count == 0 else 5 + 2 * overlap_count)
                        * inverse_scale
                    )),
                ),
                outline_only=overlap_count > 0,
            )
            annotated_peak_positions.append((px, py))
    # 45% 的叠加权重足以让描边清晰可见，同时保留原图曲线和刻度。
    annotated = cv2.addWeighted(source, 0.55, annotated, 0.45, 0)
    if scale != 1.0:
        annotated = cv2.resize(
            annotated,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA,
        )
    x_offset = (canvas_width - display_width) // 2
    canvas[
        header_height:header_height + display_height,
        x_offset:x_offset + display_width,
    ] = annotated

    technique = str(semantics.get("technique") or "Chart")
    orbital = str(semantics.get("orbital") or "")
    series_names = {
        int(item.get("curve_index") or 0): str(item.get("series") or "")
        for item in semantics.get("series_bindings") or []
        if isinstance(item, dict)
    }
    marker_only_preview = bool(
        curves
        and all(
            curve.get("trace_kind") == "marker_only"
            for curve in curves
            if isinstance(curve, dict)
        )
    )
    title = (
        (
            f"Mat-AI discrete markers  |  {technique} {orbital}  |  "
            if marker_only_preview
            else f"Mat-AI curve trace  |  {technique} {orbital}  |  "
        )
        + f"{len(curves)} {'groups' if marker_only_preview else 'curves'}"
    )
    cv2.putText(
        canvas,
        title,
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (30, 50, 45),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        (
            "Marker centres on source; lower preview keeps source plot bounds; no connecting lines."
            if marker_only_preview
            else "Trace overlay on source; lower preview keeps source plot bounds; coloured markers are peaks."
        ),
        (24, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (105, 115, 110),
        1,
        cv2.LINE_AA,
    )

    plot_left = 76
    plot_right = canvas_width - 34
    plot_top = header_height + display_height + 42
    plot_bottom = plot_top + plot_height - 55
    plot_data_top = plot_top - 10
    cv2.rectangle(
        canvas,
        (plot_left, plot_top - 22),
        (plot_right, plot_bottom),
        (255, 255, 255),
        -1,
    )
    cv2.rectangle(
        canvas,
        (plot_left, plot_top - 22),
        (plot_right, plot_bottom),
        (211, 216, 211),
        1,
    )
    for row in range(5):
        y = plot_data_top + int((plot_bottom - plot_data_top) * row / 4)
        cv2.line(
            canvas,
            (plot_left, y),
            (plot_right, y),
            (236, 238, 235),
            1,
        )

    # 下半区必须复用原图图框，而不是曲线自身的 min/max。否则曲线会铺满
    # 预览区，x 范围缩成 10.1~69.8、宽高比例也被拉伸，无法和原图对照。
    left_pixel, top_pixel, right_pixel, bottom_pixel = (
        float(value) for value in overlay_frame
    )
    pixel_span = max(1.0, right_pixel - left_pixel)
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 多条曲线必须共享同一 y 尺度。旧实现把每条曲线各自 min/max 归一到
    # 0~1，原本上下分离的 LMNO / LMNOmic 在预览里会重合成一条，容易误判
    # overlay 质量。这里统一使用整张图所有曲线的像素 y 范围。
    # 进一步改用原图 plot_area 的上下边界，使垂直留白和堆叠间隔也与原图
    # 一致，而不是让最高峰和最低点硬贴到预览区边缘。
    preview_y_min = top_pixel
    preview_y_max = bottom_pixel
    preview_y_span = max(1e-9, preview_y_max - preview_y_min)
    (
        preview_left_value,
        preview_right_value,
        preview_top_value,
        preview_bottom_value,
    ) = _overlay_axis_endpoints(calibration, overlay_frame)

    def preview_pixel_point(px: float, py: float) -> tuple[int, int]:
        """把原图像素点映射到下方共享纵轴预览区。"""
        x_fraction = (float(px) - left_pixel) / pixel_span
        x = plot_left + max(0.0, min(1.0, x_fraction)) * (
            plot_right - plot_left
        )
        intensity = 1.0 - (
            float(py) - preview_y_min
        ) / preview_y_span
        y = plot_bottom - intensity * (plot_bottom - plot_data_top)
        return int(round(x)), int(round(y))

    for curve_index, curve in enumerate(curves):
        pixel_points, _point_source = resolved_overlay_points[curve_index]
        # Only retrace when an upstream engine produced a short/empty trace.
        # Re-tracing a complete lite/official trace by hue can silently replace
        # that curve with another curve of the same colour family.
        if technique == "XPS" and len(pixel_points) < 24:
            color_name = curve_color_classes[curve_index]
            trace_color = (
                "blue"
                if color_name in {"blue", "cyan"}
                else "green"
                if color_name == "green"
                else "red"
                if color_name in {"red", "orange"}
                else None
            )
            if trace_color:
                clean_trace = _color_trace(
                    source,
                    overlay_frame,
                    trace_color,
                    min_saturation=135 if trace_color == "blue" else 45,
                )
                if len(clean_trace) >= 24:
                    pixel_points = clean_trace
        y_values = [float(point[1]) for point in pixel_points]
        if len(pixel_points) < 2 or not y_values:
            continue
        mapped_points = [
            preview_pixel_point(float(point[0]), float(point[1]))
            for point in pixel_points
        ]
        color = overlay_colors[curve_index]
        if curve.get("trace_kind") == "marker_only":
            for point in mapped_points:
                cv2.circle(canvas, point, 3, color, -1, cv2.LINE_AA)
        else:
            cv2.polylines(
                canvas,
                [np.asarray(mapped_points, dtype=np.int32)],
                False,
                color,
                2,
                cv2.LINE_AA,
            )
        label = (
            series_names.get(curve_index + 1)
            or str(curve.get("label") or f"curve_{curve_index + 1}")
        )
        display_label = _overlay_safe_label(label, curve_index)
        cv2.putText(
            canvas,
            display_label,
            (plot_left + 8, plot_top + 4 + curve_index * 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    # 峰标记落在各自曲线真实位置，而不是把所有曲线都堆到预览区顶部。
    # 因而 XRD/Raman 多曲线在相同 2θ/拉曼位移处的重合峰仍能各画各线，
    # 纵向分离的叠图也不会互相遮住。
    preview_peak_positions: list[tuple[int, int]] = []
    preview_peak_labels: list[tuple[float, int, int, int, float]] = []
    for item in peak_analysis:
        curve_index = int(item.get("curve_index") or 1) - 1
        if not (0 <= curve_index < len(curves)):
            continue
        curve = curves[curve_index]
        marker_color = overlay_colors[curve_index]
        for peak in item.get("peaks") or []:
            if not isinstance(peak, dict):
                continue
            located = _locate_peak_pixel(curve, peak)
            if located is None:
                continue
            x, y = preview_pixel_point(located[0], located[1])
            overlap_count = sum(
                1 for old_x, old_y in preview_peak_positions
                if abs(old_x - x) <= 4 and abs(old_y - y) <= 4
            )
            _draw_peak_marker(
                canvas,
                x,
                y,
                marker_color,
                curve_index,
                radius=(4 if overlap_count == 0 else 5 + 2 * overlap_count),
                outline_only=overlap_count > 0,
            )
            preview_peak_positions.append((x, y))
            value = float(
                peak.get("peak_position")
                or peak.get("binding_energy_eV")
                or 0.0
            )
            preview_peak_labels.append((
                float(peak.get("relative_intensity") or 0.0),
                curve_index,
                x,
                y,
                value,
            ))

    label_counts: dict[int, int] = {}
    for relative, curve_index, x, y, value in sorted(
        preview_peak_labels,
        key=lambda item: (-item[0], item[1], -item[2]),
    ):
        if technique == "XPS":
            should_label = True
        elif relative >= 0.25 and label_counts.get(curve_index, 0) < 4:
            should_label = True
        else:
            should_label = False
        if not should_label:
            continue
        label_counts[curve_index] = label_counts.get(curve_index, 0) + 1
        display_value = (
            f"{value:.0f}" if abs(value) >= 1000.0 else f"{value:.1f}"
        )
        label_y = max(
            plot_top + 10,
            y - 9 - (curve_index % 3) * 6,
        )
        cv2.putText(
            canvas,
            display_value,
            (max(plot_left + 2, x - 12), label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (55, 65, 62),
            1,
            cv2.LINE_AA,
        )

    if preview_top_value is not None and preview_bottom_value is not None:
        for index in range(5):
            fraction = index / 4
            value = preview_top_value + (
                preview_bottom_value - preview_top_value
            ) * fraction
            y = int(round(plot_data_top + fraction * (plot_bottom - plot_data_top)))
            label = _overlay_axis_label(value)
            (label_width, _), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                1,
            )
            cv2.putText(
                canvas,
                label,
                (max(4, plot_left - label_width - 9), y + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (75, 88, 83),
                1,
                cv2.LINE_AA,
            )

    if (
        preview_left_value is not None
        and preview_right_value is not None
    ):
        for index in range(5):
            fraction = index / 4
            value = preview_left_value + (
                preview_right_value - preview_left_value
            ) * fraction
            x = int(round(plot_left + fraction * (plot_right - plot_left)))
            label = _overlay_axis_label(value)
            (label_width, _), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                1,
            )
            cv2.putText(
                canvas,
                label,
                (x - label_width // 2, plot_bottom + 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (75, 88, 83),
                1,
                cv2.LINE_AA,
            )
    semantic_axis_titles = list(semantics.get("axis_titles") or [])
    wavelength_title = next(
        (
            str(title)
            for title in semantic_axis_titles
            if re.search(r"wavelength|波长", str(title), re.IGNORECASE)
        ),
        "",
    )
    if technique == "XPS":
        axis_title = "Binding energy / eV"
    elif technique == "XRD":
        axis_title = "2theta / degree"
    elif technique == "UV-Vis":
        unit = str(semantics.get("axis_unit") or "").strip()
        axis_title = (
            wavelength_title
            or (f"Wavelength / {unit}" if unit else "Wavelength")
        )
    elif (
        semantic_axis_titles
        and str(semantic_axis_titles[0]).strip()
    ):
        axis_title = str(semantic_axis_titles[0])
    else:
        axis_title = str(semantics.get("axis_unit") or "x axis")
    axis_title = (
        axis_title.replace("ω", "omega")
        .replace("−", "-")
        .replace("–", "-")
        .replace("′", "'")
        .replace("″", "\"")
    )
    cv2.putText(
        canvas,
        axis_title,
        (
            (plot_left + plot_right) // 2 - 88,
            canvas_height - 8,
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (40, 65, 59),
        1,
        cv2.LINE_AA,
    )
    overlay_path = output_dir / "curve_overlay.png"
    if not cv2.imwrite(str(overlay_path), canvas):
        return None
    return overlay_path


def _append_unique_text(items: list[str], value: Any) -> None:
    """向告警/复核列表追加非空且不重复的文本。"""
    text = str(value or "").strip()
    if text and text not in items:
        items.append(text)


# ##20261217 qing.zhou [PROJECT-ONLY] [CHARACTERIZATION-PRIOR]
def _build_curve_role_breakdown(
    curves: list[dict[str, Any]],
    roles: list[dict[str, Any]],
) -> dict[str, Any]:
    """Account for physical data traces separately from display/diagnostic aids.

    ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [CONTRACT]
    ``n_curves`` historically means every extracted raster trace.  In XPS
    deconvolution panels that includes total envelopes, fitted envelopes and
    background/baseline traces, which are not individual chemical data curves.
    Keep ``n_curves`` for backward compatibility, but publish an explicit
    role ledger so downstream training/evaluation never conflates the two.
    """
    roles_by_index = {
        int(item.get("curve_index") or 0): item
        for item in roles
        if isinstance(item, dict) and item.get("curve_index")
    }
    counts: dict[str, int] = {}
    peak_applicable_curves = 0
    for index, curve in enumerate(curves, start=1):
        role = (
            (roles_by_index.get(index) or {}).get("role")
            or (curve.get("characterization_role") if isinstance(curve, dict) else None)
            or "data_trace"
        )
        role = str(role)
        counts[role] = counts.get(role, 0) + 1
        role_info = roles_by_index.get(index) or {}
        peak_applicable = role_info.get("peak_applicable")
        if peak_applicable is None and isinstance(curve, dict):
            peak_applicable = curve.get("peak_applicable", True)
        if bool(True if peak_applicable is None else peak_applicable):
            peak_applicable_curves += 1

    measured_envelopes = counts.get("measured_envelope", 0)
    fitted_envelopes = counts.get("fitted_envelope", 0)
    fitted_components = counts.get("fitted_component", 0)
    sample_spectra = counts.get("sample_spectrum", 0)
    background_baselines = counts.get("background", 0)
    unresolved = counts.get("unresolved", 0)
    data_traces = counts.get("data_trace", 0)
    data_curves = (
        sample_spectra
        + fitted_components
        + measured_envelopes
        + data_traces
    )
    return {
        "schema_version": "matcurvs/curve-role-breakdown/v1",
        "total_traces": len(curves),
        "data_curves": data_curves,
        "sample_spectra": sample_spectra,
        "fitted_components": fitted_components,
        "measured_envelopes": measured_envelopes,
        "fitted_envelopes": fitted_envelopes,
        "envelopes": measured_envelopes + fitted_envelopes,
        "background_baselines": background_baselines,
        "auxiliary_traces": background_baselines + fitted_envelopes,
        "unresolved_traces": unresolved,
        "unclassified_traces": sum(
            count for role, count in counts.items()
            if role not in {
                "data_trace", "sample_spectrum", "fitted_component",
                "measured_envelope", "fitted_envelope", "background",
                "unresolved",
            }
        ),
        "peak_applicable_curves": peak_applicable_curves,
        "by_role": dict(sorted(counts.items())),
        "count_definitions": {
            "n_curves": "total extracted raster traces, including auxiliary roles",
            "data_curves": (
                "measured/sample spectra and fitted components; excludes "
                "background/baseline and fitted-envelope aids"
            ),
        },
    }


def _apply_characterization_checks(
    data: dict[str, Any],
    semantics: dict[str, Any],
) -> dict[str, Any]:
    """把 XPS 曲线角色、轨道顺序和 EIS 边界统一落到输出数据。

    该函数只做确定性判断，不调用 LLM。它位于所有提取引擎共用的导出出口，
    因此冷启动、缓存命中、Plottracer、foreground 和 lite 路径遵循同一规则。
    """
    curves = list(data.get("curves") or [])
    technique = str(semantics.get("technique") or "")
    figure_kind = str(semantics.get("figure_kind") or "")
    checks = dict(data.get("characterization_checks") or {})
    warnings = [
        str(item) for item in (data.get("warnings") or []) if str(item or "").strip()
    ]
    review_reasons = list(dict.fromkeys(
        str(item) for item in (data.get("review_reasons") or []) if str(item or "").strip()
    ))

    roles = classify_xps_curve_roles(
        curves,
        figure_kind=figure_kind,
        technique=technique,
    )
    role_breakdown = _build_curve_role_breakdown(curves, roles)
    data["curve_role_breakdown"] = role_breakdown
    existing_guard = data.get("curve_count_guard")
    count_guard = dict(existing_guard) if isinstance(existing_guard, dict) else {}
    count_guard.update({
        "n_curves_semantics": "total_extracted_traces",
        "role_adjusted_count": int(role_breakdown["data_curves"]),
        "role_adjusted_semantics": (
            "data_curves_excluding_background_and_fitted_envelope_aids"
        ),
        "role_breakdown_schema": role_breakdown["schema_version"],
    })
    data["curve_count_guard"] = count_guard
    if roles:
        roles_by_index = {
            int(item.get("curve_index") or 0): item
            for item in roles
        }
        for index, curve in enumerate(curves, start=1):
            info = roles_by_index.get(index)
            if not info or not isinstance(curve, dict):
                continue
            curve["characterization_role"] = info.get("role")
            curve["role_label"] = info.get("role_label")
            curve["peak_applicable"] = bool(info.get("peak_applicable", True))
            curve["role_confidence"] = info.get("role_confidence")
            curve["role_basis"] = info.get("basis")
        for item in data.get("peak_analysis") or []:
            if not isinstance(item, dict):
                continue
            info = roles_by_index.get(int(item.get("curve_index") or 0))
            if not info:
                continue
            item["characterization_role"] = info.get("role")
            item["role_label"] = info.get("role_label")
            item["peak_applicable"] = bool(info.get("peak_applicable", True))
            if not item["peak_applicable"]:
                item["peaks"] = []
                item["peak_skip_reason"] = "xps_background_or_baseline_role"
        checks["xps_roles"] = roles

    if technique == "XPS" or figure_kind.startswith("xps_"):
        conflicts = check_xps_spin_orbit_order(
            list(semantics.get("annotation_positions") or []),
            dict(data.get("calibration") or {}),
        )
        checks["xps_spin_orbit_conflicts"] = conflicts
        for conflict in conflicts:
            code = str(conflict.get("code") or "spin_orbit_label_order_conflict")
            if code not in review_reasons:
                review_reasons.append(code)
            _append_unique_text(warnings, conflict.get("message"))
            data["review_required"] = True

        roles_by_index = {
            int(item.get("curve_index") or 0): item
            for item in roles
        }
        bindings_by_index = {
            int(item.get("curve_index") or 0): item
            for item in (semantics.get("series_bindings") or [])
            if isinstance(item, dict) and item.get("curve_index")
        }
        misbindings: list[dict[str, Any]] = []
        for index, curve in enumerate(curves, start=1):
            if not isinstance(curve, dict):
                continue
            info = roles_by_index.get(index) or {}
            if info.get("role") != "background":
                continue
            correction = curve.get("label_correction")
            binding = bindings_by_index.get(index) or {}
            bound_name = str(binding.get("series") or binding.get("raw_text") or "").strip()
            if isinstance(correction, dict) and correction.get("kind") == "background_role_reassignment":
                misbindings.append({
                    "curve_index": index,
                    "from": correction.get("from"),
                    "to": "背景/基线",
                    "basis": info.get("basis"),
                })
            elif bound_name and not re.search(
                r"background|baseline|基线|背景|辅助线",
                bound_name,
                re.IGNORECASE,
            ):
                misbindings.append({
                    "curve_index": index,
                    "from": bound_name,
                    "to": "背景/基线",
                    "basis": info.get("basis"),
                })
        if misbindings:
            checks["xps_background_label_misbindings"] = misbindings
            if "xps_background_label_misbinding" not in review_reasons:
                review_reasons.append("xps_background_label_misbinding")
            _append_unique_text(
                warnings,
                "检测到背景/基线曲线曾被绑定为样品名或轨道名；已改标为“背景/基线”，"
                "背景线不参与寻峰和样品名绑定，请复核。",
            )
            data["review_required"] = True

    if technique == "EIS" or figure_kind == "eis_spectrum":
        old_peak_series = list(data.get("peak_analysis") or [])
        eis_analysis = summarize_eis_curves(
            curves,
            dict(data.get("calibration") or {}),
            axis_unit=str(semantics.get("axis_unit") or "ohm"),
            axis_titles=list(semantics.get("axis_titles") or []),
        )
        data["peak_analysis"] = []
        data["eis_analysis"] = eis_analysis
        if eis_analysis.get("trace_geometry") == "marker_only":
            data["trace_geometry"] = "marker_only"
            data["review_required"] = True
            _append_unique_text(
                warnings,
                "检测到离散 marker 图：仅恢复各颜色 marker 的中心点，"
                "不强连成连续轨迹，也不计算交点或 Rs/Rct/Warburg。",
            )
        data["spectral_peak_analysis"] = {
            "applicable": False,
            "reason": "eis_nyquist_not_spectral_peaks",
            "note": "EIS 应分析 Nyquist 几何/等效电路，不能套用光谱主峰寻峰。",
        }
        checks["eis"] = eis_analysis
        if any(
            isinstance(item, dict) and item.get("peaks")
            for item in old_peak_series
        ):
            _append_unique_text(
                warnings,
                "通用光谱寻峰不适用于 EIS，已移除主峰/次峰分析。",
            )
            if "eis_spectral_peaks_disabled" not in review_reasons:
                review_reasons.append("eis_spectral_peaks_disabled")

    if checks:
        data["characterization_checks"] = checks
    if warnings:
        data["warnings"] = warnings
    if review_reasons:
        data["review_reasons"] = review_reasons
    return checks


def _apply_analysis_contract(
    data: dict[str, Any],
    semantics: dict[str, Any],
) -> dict[str, Any]:
    """Enforce one curve-index-based identity contract before every export."""
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # This is also the common gate for cached, Plottracer, foreground and lite
    # paths: bind each curve record to the same series/role used by peaks.
    data["curves"] = _apply_curve_labels(
        list(data.get("curves") or []),
        semantics,
    )
    _apply_characterization_checks(data, semantics)
    contract_technique = str(semantics.get("technique") or "")
    contract_figure_kind = str(semantics.get("figure_kind") or "")
    contract_xps = (
        contract_technique == "XPS"
        or contract_figure_kind.startswith("xps_")
    )
    # 语义缓存或调用方手写上下文可能仍带压缩轨道绑定；导出前统一清理，
    # 避免 JSON artifact 里再次出现 Fe2P312 之类的伪样品名。
    if contract_xps and isinstance(data.get("semantic_context"), dict):
        context = dict(data["semantic_context"])
        clean_context_bindings = [
            item for item in (context.get("series_bindings") or [])
            if not (
                isinstance(item, dict)
                and (
                    _is_xps_orbital_text(item.get("series"))
                    or _is_xps_orbital_text(item.get("raw_text"))
                )
            )
        ]
        context["series_bindings"] = clean_context_bindings
        context["series_labels"] = [
            str(item.get("series") or "")
            for item in clean_context_bindings
            if item.get("series")
        ]
        data["semantic_context"] = context
    bindings = {
        int(item.get("curve_index") or 0): str(
            item.get("series") or ""
        )
        for item in semantics.get("series_bindings") or []
        if isinstance(item, dict)
        and item.get("curve_index")
        and item.get("series")
        and not (
            contract_xps
            and (
                _is_xps_orbital_text(item.get("series"))
                or _is_xps_orbital_text(item.get("raw_text"))
            )
        )
    }
    curve_labels = {
        index: str(curve.get("label") or "")
        for index, curve in enumerate(data.get("curves") or [], start=1)
        if isinstance(curve, dict) and curve.get("label")
    }
    characterization_roles = {
        int(item.get("curve_index") or 0): item
        for item in (
            (data.get("characterization_checks") or {}).get("xps_roles") or []
        )
        if isinstance(item, dict) and item.get("curve_index")
    }
    calibration = data.get("calibration") or {}
    tick_range = calibration.get("x_tick_range") or []
    x_lower = x_upper = None
    if len(tick_range) == 2 and all(
        value is not None for value in tick_range
    ):
        x_lower = min(float(tick_range[0]), float(tick_range[1]))
        x_upper = max(float(tick_range[0]), float(tick_range[1]))
        tolerance = max(1e-6, (x_upper - x_lower) * 0.02)
        x_lower -= tolerance
        x_upper += tolerance

    corrected_names = []
    out_of_range_removed = 0
    peak_series = data.get("peak_analysis") or []
    for item in peak_series:
        if not isinstance(item, dict):
            continue
        curve_index = int(item.get("curve_index") or 0)
        role_info = characterization_roles.get(curve_index)
        if role_info:
            item["characterization_role"] = role_info.get("role")
            item["role_label"] = role_info.get("role_label")
            item["peak_applicable"] = bool(role_info.get("peak_applicable", True))
            if not item["peak_applicable"]:
                item["peaks"] = []
        expected = bindings.get(curve_index)
        current = str(item.get("series") or f"curve_{curve_index}")
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 无图例的 XPS 高分辨谱使用“样品谱/背景基线”等角色名。合同层此前
        # 只认 series_bindings，找不到就直接改回 curve_N，覆盖了角色语义。
        # 现在优先使用已经写入 curve 的规范标签，再回退到绑定/curve_N。
        desired = expected or curve_labels.get(curve_index) or f"curve_{curve_index}"
        if current != desired:
            corrected_names.append({
                "curve_index": curve_index,
                "from": current,
                "to": desired,
            })
            item["series"] = desired
        cleaned = []
        seen_positions: set[float] = set()
        for peak in sorted(
            item.get("peaks") or [],
            key=lambda value: float(
                value.get("peak_position")
                or value.get("binding_energy_eV")
                or 0.0
            ),
        ):
            position = float(
                peak.get("peak_position")
                or peak.get("binding_energy_eV")
                or 0.0
            )
            if (
                x_lower is not None
                and x_upper is not None
                and not (x_lower <= position <= x_upper)
            ):
                out_of_range_removed += 1
                continue
            marker = round(position, 2)
            if marker in seen_positions:
                continue
            seen_positions.add(marker)
            cleaned.append(peak)
        item["peaks"] = cleaned

    series_names = [
        str(item.get("series") or "")
        for item in peak_series
        if isinstance(item, dict) and item.get("peaks")
    ]
    duplicates = sorted({
        name for name in series_names
        if name and series_names.count(name) > 1
    })
    unresolved = sorted({
        int(item.get("curve_index") or 0)
        for item in peak_series
        if (
            isinstance(item, dict)
            and item.get("peaks")
            and int(item.get("curve_index") or 0) not in bindings
            and str(item.get("series") or "").startswith("curve_")
        )
    })
    report = {
        "passed": (
            not duplicates
            and (not bindings or not unresolved)
        ),
        "binding_source": "series_bindings.curve_index",
        "curve_count": int(data.get("n_curves") or 0),
        "peak_series_count": len(series_names),
        "bound_curves": sorted(bindings),
        "unresolved_peak_curves": unresolved,
        "requires_complete_binding": bool(bindings),
        "duplicate_series_names": duplicates,
        "corrected_names": corrected_names,
        "out_of_range_peaks_removed": out_of_range_removed,
    }
    data["analysis_contract"] = report
    return report


def _write_curve_exports(
    output_dir: Path,
    *,
    image_path: str,
    data: dict[str, Any],
    semantics: dict[str, Any],
) -> dict[str, Any]:
    """Write JSON/CSV/XLSX without mixing physical x and pixel y."""
    from openpyxl import Workbook

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = _stabilize_exported_pixel_coordinates(data)
    analysis_contract = _apply_analysis_contract(data, semantics)
    def export_stem(index: int, label: Any) -> str:
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # Old output used label="1" and produced curve_1_1.csv. Keep a stable
        # curve_<index> prefix and append a semantic label only when it is not
        # already the generic placeholder.
        raw = str(label or "").strip()
        generic = {"", str(index), f"curve_{index}", "None"}
        if raw in generic:
            return f"curve_{index}"
        role_slug = None
        if "总包络" in raw:
            role_slug = "envelope"
        elif "基线" in raw or "辅助线" in raw:
            role_slug = "baseline"
        elif "辅助曲线" in raw:
            role_slug = "auxiliary"
        else:
            match = re.search(r"拟合组分\s*(\d+)", raw)
            if match:
                role_slug = f"component_{match.group(1)}"
        safe = role_slug or re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            raw,
        ).strip("._")[:64]
        if not safe or safe.casefold() == f"curve_{index}":
            return f"curve_{index}"
        return f"curve_{index}_{safe}"

    csv_files = []
    excel_files = []
    for index, curve in enumerate(data.get("curves", []), 1):
        pixel = curve.get("pixel_points") or []
        space = str(curve.get("coordinate_space") or "pixel")
        real = (
            curve.get("real_points")
            or curve.get("x_real_y_pixel_points")
            or []
        )
        pixel_y_values = [
            float(point[1])
            for point in pixel
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        pixel_y_min = min(pixel_y_values) if pixel_y_values else None
        pixel_y_max = max(pixel_y_values) if pixel_y_values else None
        pixel_y_span = (
            pixel_y_max - pixel_y_min
            if pixel_y_min is not None and pixel_y_max is not None
            else 0.0
        )
        rows = []
        for point_index, pixel_point in enumerate(pixel):
            real_point = (
                real[point_index]
                if point_index < len(real)
                else [None, None]
            )
            pixel_x = float(pixel_point[0])
            pixel_y = float(pixel_point[1])
            x_real = (
                float(real_point[0])
                if space in {"real", "x_real_y_pixel"}
                and real_point[0] is not None
                else None
            )
            y_real = (
                float(real_point[1])
                if space == "real" and real_point[1] is not None
                else None
            )
            relative = (
                (pixel_y_max - pixel_y) / pixel_y_span
                if pixel_y_span > 0 and pixel_y_max is not None
                else 0.0
            )
            rows.append({
                "point_index": point_index,
                "pixel_x": round(pixel_x, 6),
                "pixel_y": round(pixel_y, 6),
                "x_real": round(x_real, 6) if x_real is not None else None,
                "y_real": round(y_real, 6) if y_real is not None else None,
                "intensity_relative": round(
                    max(0.0, min(1.0, relative)),
                    6,
                ),
                "coordinate_space": space,
            })
        label = str(curve.get("label") or index)
        stem = export_stem(index, label)
        csv_path = output_dir / f"{stem}.csv"
        headers = [
            "point_index", "pixel_x", "pixel_y", "x_real", "y_real",
            "intensity_relative", "coordinate_space",
        ]
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
        csv_files.append(str(csv_path))

        excel_path = output_dir / f"{stem}.xlsx"
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = stem[:31]
        sheet.append(headers)
        for row in rows:
            sheet.append([row[header] for header in headers])
        metadata = workbook.create_sheet("metadata")
        metadata.append(["field", "value"])
        metadata.append(["image_path", image_path])
        metadata.append(["coordinate_space", space])
        metadata.append(["technique", semantics.get("technique")])
        metadata.append(["orbital", semantics.get("orbital")])
        metadata.append([
            "axis_titles",
            json.dumps(semantics.get("axis_titles"), ensure_ascii=False),
        ])
        metadata.append([
            "labels",
            json.dumps(semantics.get("labels"), ensure_ascii=False),
        ])
        metadata.append(["curve_label", label])
        metadata.append([
            "curve_role",
            str((curve.get("label_source") or "")),
        ])
        workbook.save(excel_path)
        excel_files.append(str(excel_path))

    overlay_path = _write_curve_overlay(
        output_dir=output_dir,
        image_path=image_path,
        curves=list(data.get("curves") or []),
        semantics=semantics,
        peak_analysis=list(data.get("peak_analysis") or []),
        calibration=dict(data.get("calibration") or {}),
    )
    completeness = (
        data.get("curve_completeness")
        or _curve_completeness(
            list(data.get("curves") or []),
            source="extract_curves",
        )
    )
    calibration = data.get("calibration") or {}
    calibration_confidence = float(
        calibration.get("calibration_confidence") or 0.0
    )
    series_label_confidence = semantics.get("series_label_confidence")
    trace_confidence = float(completeness.get("score") or 0.0)
    label_confidence = (
        float(series_label_confidence)
        if series_label_confidence is not None
        else None
    )
    if label_confidence is None:
        overall_confidence = (
            0.60 * calibration_confidence
            + 0.40 * trace_confidence
        )
    else:
        overall_confidence = (
            0.50 * calibration_confidence
            + 0.30 * trace_confidence
            + 0.20 * label_confidence
        )
    review_codes = list(dict.fromkeys(
        str(item) for item in (data.get("review_reasons") or []) if str(item or "")
    ))
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 综合置信度是多个分数的加权平均，单项物理冲突会被高分掩盖。自旋–轨道
    # 顺序错误或背景线误绑属于硬冲突，这里显式封顶并强制人工复核。
    confidence_cap_reasons = [
        code for code in review_codes
        if code in {
            "spin_orbit_label_order_conflict",
            "xps_spin_orbit_order_conflict",
            "xps_background_label_misbinding",
        }
    ]
    if confidence_cap_reasons:
        overall_confidence = min(overall_confidence, 0.72)
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 离散 marker 图恢复的是点中心，不是连续轨迹；不能用曲线完整性高分
    # 把综合置信度推到“完整曲线”水平。这里按每条 marker 曲线的真实
    # 自检分封顶，避免 0.9+ 误导为连续 EIS 曲线已精确重建。
    marker_only_mode = bool(
        data.get("trace_geometry") == "marker_only"
        or (
            data.get("curves")
            and all(
                isinstance(item, dict)
                and item.get("trace_kind") == "marker_only"
                for item in data.get("curves") or []
            )
        )
    )
    marker_confidence_cap: float | None = None
    if marker_only_mode:
        marker_scores = [
            float(item.get("confidence"))
            for item in data.get("curves") or []
            if isinstance(item, dict) and item.get("confidence") is not None
        ]
        if marker_scores:
            marker_confidence_cap = min(0.72, sum(marker_scores) / len(marker_scores))
            overall_confidence = min(overall_confidence, marker_confidence_cap)
        else:
            marker_confidence_cap = 0.62
            overall_confidence = min(overall_confidence, marker_confidence_cap)
    review_required = bool(
        not completeness.get("passed", False)
        or semantics.get("label_binding_review_required")
        or data.get("count_review_required")
        or not analysis_contract.get("passed", False)
        # A rendered spectrum normally has an a.u. intensity axis.  Keeping
        # y in pixels is a documented capability limit, not a failed run.
        # Review is required only when the meaningful x axis is uncalibrated
        # (or the payload is already marked degraded).
        or (bool(calibration) and not _calibration_x_ready(calibration))
        or bool(data.get("review_required"))
        or data.get("status") == "degraded"
        or bool(confidence_cap_reasons)
    )
    confidence_components = {
        "axis_calibration": round(calibration_confidence, 4),
        "trace_completeness": round(trace_confidence, 4),
        "series_label_binding": (
            round(label_confidence, 4)
            if label_confidence is not None
            else None
        ),
        "overall": round(max(0.0, min(1.0, overall_confidence)), 4),
        "confidence_cap": (
            min(
                value
                for value in (
                    0.72 if confidence_cap_reasons else None,
                    marker_confidence_cap,
                )
                if value is not None
            )
            if confidence_cap_reasons or marker_confidence_cap is not None
            else None
        ),
    }
    payload = {
        **data,
        "coordinate_space": (
            calibration.get("coordinate_space")
            or next(
                (
                    str(curve.get("coordinate_space"))
                    for curve in data.get("curves") or []
                    if curve.get("coordinate_space")
                ),
                "pixel",
            )
        ),
        "calibration_confidence": calibration.get("calibration_confidence"),
        "output_dir": str(output_dir),
        "csv_files": csv_files,
        "excel_files": excel_files,
        "csv_file": csv_files[0] if csv_files else None,
        "excel_file": excel_files[0] if excel_files else None,
        "overlay_file": str(overlay_path) if overlay_path else None,
        "semantic_context": semantics,
        "curve_completeness": completeness,
        "confidence": confidence_components["overall"],
        "overall_confidence": confidence_components["overall"],
        "confidence_components": confidence_components,
        "review_required": review_required,
        "review_reasons": review_codes,
        "warnings": list(data.get("warnings") or []),
    }
    # ##20261219 qing.zhou [PROJECT-ONLY] [HARD-PATH]
    # Keep a scientist-facing readiness decision beside the raw confidence.
    # It is deterministic metadata, not an LLM judgement, and direct MCP calls
    # receive it even when they do not go through Agent chart_analyzer.
    try:
        from agent.research_readiness import assess_extraction_result

        payload["research_readiness"] = assess_extraction_result(
            payload,
            family=str(semantics.get("technique") or ""),
            envelope_status=str(data.get("status") or ""),
            degradation_reasons=list(data.get("degradation_reasons") or []),
        )
    except Exception:
        # Auxiliary triage metadata must never break an otherwise valid export.
        payload["research_readiness"] = None
    extraction_file = output_dir / "extraction.json"
    extraction_file.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    payload["extraction_file"] = str(extraction_file)
    return payload


def _stabilize_exported_pixel_coordinates(
    data: dict[str, Any],
) -> dict[str, Any]:
    """Quantize final raster points without touching calibrated data coordinates.

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    Plottracer 逆标定后的像素值常落在 ``k + 0.5`` 附近，GPU/进程间小于
    0.001 px 的尾差就会让 OpenCV/np.rint 在取整边界两侧跳动，造成同图两次
    提取的 overlay、CSV 栅格和 IoU 不一致。量化放在证据融合与路由完成后的
    导出阶段，避免它反过来改变候选排序；只处理 ``pixel_points`` 同族字段，
    ``real_points``、峰位和材料/谱图语义保持原精度。
    """
    for curve in data.get("curves") or []:
        if not isinstance(curve, dict):
            continue
        source = (
            curve.get("pixel_points")
            or curve.get("pixel_coordinates")
            or curve.get("points")
            or []
        )
        quantized: list[list[float]] = []
        for point in source:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            quantized.append([
                round(x, EXPORTED_PIXEL_COORDINATE_DECIMALS),
                round(y, EXPORTED_PIXEL_COORDINATE_DECIMALS),
            ])
        if not quantized:
            continue
        for key in ("pixel_points", "pixel_coordinates", "points"):
            if isinstance(curve.get(key), list):
                curve[key] = [list(point) for point in quantized]
    return data


def _curve_pixel_points(curve: dict[str, Any]) -> list[list[float]]:
    """Return raster points across the field names used by every engine.

    ##20261216 qing.zhou [PROJECT-ONLY]
    ``matcurvs_lite`` emits ``points``/``pixel_coordinates`` while the
    Plottracer adapter emits ``pixel_points``.  Treating only the latter as
    valid dropped every lite trace on a cold cache and made the same image
    succeed only after a scratch cache was populated.
    """
    raw_points: Any = []
    for key in ("pixel_points", "pixel_coordinates", "points"):
        value = curve.get(key)
        if isinstance(value, (list, tuple)) and value:
            raw_points = value
            break
    output: list[list[float]] = []
    for point in raw_points or []:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        try:
            x = float(point[0])
            y = float(point[1])
        except (TypeError, ValueError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            output.append([x, y])
    return output


def _normalize_curve_pixel_fields(curve: dict[str, Any]) -> dict[str, Any]:
    """Keep one canonical raster-point field before calibration/export.

    ##20261221 qing.zhou [PROJECT-ONLY] [BUGFIX] [GENERALIZABLE]
    该函数会被标定入口与坐标映射先后调用（``_try_real_axis_calibration``
    与 ``_map_curves_to_calibration``）。端点伪影裁剪必须对同一份点集
    幂等：否则同一起点会被连续裁掉两个 ``max_trim`` 窗口，把真实陡升
    起点误删（hold90 冷启动复现 224 -> 220 -> 216）。任何真正改写点集
    的调用方都应清除 ``pixel_fields_normalized``，让新点集重新归一化一次。
    """
    original = _curve_pixel_points(curve)
    if bool(curve.get("pixel_fields_normalized")):
        points, trim_front, trim_back = original, 0, 0
    else:
        points, trim_front, trim_back = _trim_curve_endpoint_artifacts(original)
    updated = dict(curve)
    if trim_front or trim_back:
        keep_end = len(original) - trim_back if trim_back else len(original)
        for key in (
            "pixel_points",
            "pixel_coordinates",
            "points",
            "real_points",
            "real_coordinates",
            "x_real_y_pixel_points",
        ):
            value = curve.get(key)
            if isinstance(value, list) and len(value) == len(original):
                updated[key] = value[trim_front:keep_end]
        updated["endpoint_artifacts_trimmed"] = {
            "front": trim_front,
            "back": trim_back,
        }
    updated["pixel_points"] = points
    updated["pixel_coordinates"] = points
    updated["points"] = points
    updated["pixel_fields_normalized"] = True
    return updated


def _steep_segment_color_class(curve: dict[str, Any]) -> str:
    for key in ("color_class", "legend_color_class", "color_family"):
        value = str(curve.get(key) or "").strip().lower().replace("-", "_")
        if not value:
            continue
        if value == "neutral":
            return "gray"
        return value
    return "unknown"


def _steep_segment_plot_frame(
    image: np.ndarray,
    plot_area: list[float] | tuple[float, ...] | None,
) -> tuple[float, float, float, float]:
    height, width = image.shape[:2]
    if isinstance(plot_area, (list, tuple)) and len(plot_area) >= 4:
        try:
            x0, y0, x1, y1 = (float(value) for value in plot_area[:4])
        except (TypeError, ValueError):
            x0 = y0 = x1 = y1 = float("nan")
        if all(np.isfinite(value) for value in (x0, y0, x1, y1)):
            if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5:
                x0, x1 = x0 * width, x1 * width
                y0, y1 = y0 * height, y1 * height
            if x1 > x0 and y1 > y0:
                return (x0, y0, x1, y1)
    return tuple(float(value) for value in _chart_frame(image))


def _densify_curves_steep_segments(
    image: np.ndarray | None,
    curves: list[dict[str, Any]],
    *,
    plot_area: list[float] | tuple[float, ...] | None = None,
) -> list[dict[str, Any]]:
    """Apply conservative same-colour gap densification once per curve.

    ##20261221 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [TRACKING]
    柱扫描/骨架追踪在尖峰或陡谷处可能从相邻两列直接跳过若干像素。这里
    仅接受同色证据连通、位于绘图区、端点支持充分且有真实弯折的路径；
    不接受线性猜测，也不用于 marker-only、参考谱线或 Bragg 刻度。
    """
    if not isinstance(curves, list) or not curves:
        return curves
    if all(
        isinstance(curve, dict)
        and bool(curve.get("steep_segment_densification_checked"))
        for curve in curves
    ):
        return curves
    disabled_reason = matcurvs_rule_disable_reason("steep_segment_densification")
    if disabled_reason is not None:
        output: list[dict[str, Any]] = []
        for curve in curves:
            if not isinstance(curve, dict):
                continue
            if bool(curve.get("steep_segment_densification_checked")):
                output.append(curve)
                continue
            updated = dict(curve)
            updated["steep_segment_densification"] = steep_segment_densification_audit(
                disabled_reason,
                color_class=_steep_segment_color_class(curve),
            )
            updated["steep_segment_densification_checked"] = True
            output.append(updated)
        return output
    frame = (
        _steep_segment_plot_frame(image, plot_area)
        if image is not None
        else (0.0, 0.0, 1.0, 1.0)
    )
    mask_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    output: list[dict[str, Any]] = []
    for curve in curves:
        if not isinstance(curve, dict):
            continue
        if bool(curve.get("steep_segment_densification_checked")):
            output.append(curve)
            continue
        color_class = _steep_segment_color_class(curve)
        points = _curve_pixel_points(curve)
        trace_kind = str(curve.get("trace_kind") or "").strip().lower()
        exempt_reason = None
        if trace_kind == "marker_only" or _curve_is_hollow_marker(curve):
            exempt_reason = "marker_only_exempt"
        elif trace_kind in {"reference_sticks", "bragg_ticks"}:
            exempt_reason = "non_plot_trace_exempt"
        if exempt_reason is not None:
            audit = steep_segment_densification_audit(
                exempt_reason,
                color_class=color_class,
            )
            updated = dict(curve)
            updated["steep_segment_densification"] = audit
            updated["steep_segment_densification_checked"] = True
            output.append(updated)
            continue
        if image is None:
            audit = steep_segment_densification_audit(
                "image_unavailable",
                color_class=color_class,
            )
        elif not steep_segment_gap_candidate(points, color_class):
            audit = steep_segment_densification_audit(
                "no_steep_gap",
                color_class=color_class,
            )
        else:
            cache_key = (
                color_class
                if color_class not in {"unknown", "light", ""}
                else ""
            )
            cached = mask_cache.get(cache_key) if cache_key else None
            if cached is None:
                evidence_mask = build_color_class_evidence_mask(
                    image,
                    color_class,
                    points,
                )
                center_distance = cv2.distanceTransform(
                    evidence_mask.astype(np.uint8),
                    cv2.DIST_L2,
                    3,
                )
                if cache_key:
                    mask_cache[cache_key] = (
                        evidence_mask,
                        center_distance,
                    )
            else:
                evidence_mask, center_distance = cached
            points, audit = densify_steep_track_segments(
                points,
                image,
                color_class=color_class,
                plot_frame=frame,
                evidence_mask=evidence_mask,
                center_distance=center_distance,
            )
        updated = dict(curve)
        updated["steep_segment_densification"] = audit
        updated["steep_segment_densification_checked"] = True
        if bool(audit.get("applied")):
            updated["pixel_points"] = points
            updated["pixel_coordinates"] = points
            updated["points"] = points
            updated["real_points"] = []
            updated["real_coordinates"] = []
            updated["x_real_y_pixel_points"] = []
            updated["coordinate_space"] = "pixel"
            updated["pixel_fields_normalized"] = True
            updated.pop("x_values_clamped_to_zero", None)
        output.append(updated)
    return output


def _ensure_steep_segment_densification(
    image_path: str,
    curves: list[dict[str, Any]],
    *,
    plot_area: list[float] | tuple[float, ...] | None = None,
) -> list[dict[str, Any]]:
    if not matcurvs_rule_enabled("steep_segment_densification"):
        # Keep a machine-readable audit without decoding or touching the image.
        return _densify_curves_steep_segments(
            None,
            curves,
            plot_area=plot_area,
        )
    if not curves or all(
        isinstance(curve, dict)
        and bool(curve.get("steep_segment_densification_checked"))
        for curve in curves
    ):
        return curves
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    return _densify_curves_steep_segments(
        image,
        curves,
        plot_area=plot_area,
    )


def _trim_curve_endpoint_artifacts(
    points: list[list[float]],
    *,
    max_trim: int = 4,
) -> tuple[list[list[float]], int, int]:
    """Trim isolated frame/text pixels attached to the ends of a traced curve.

    Skeleton tracing occasionally keeps one plot-border pixel at the first or
    last x column.  It is visible as a vertical line in the preview and a huge
    fake endpoint in CSV.  A legitimate curve can also start/end on a steep
    peak, so an endpoint is removed only when it is isolated from its next few
    neighbours (the neighbour window itself is smooth) and differs by much
    more than one raster pixel.
    """
    if len(points) < 12:
        return list(points), 0, 0
    work = [list(point) for point in points]
    trim_front = 0
    trim_back = 0

    def is_isolated_endpoint(endpoint: list[float], neighbours: list[list[float]], span: float) -> bool:
        ys = np.asarray([point[1] for point in neighbours], dtype=float)
        if len(ys) < 4:
            return False
        median_y = float(np.median(ys))
        neighbour_spread = float(np.ptp(ys))
        gap = abs(float(endpoint[1]) - median_y)
        # A real narrow peak or steep sampled start makes the neighbour window
        # spread across many pixels.  Only a flat window (small spread relative
        # to the whole curve span) supports trimming; the old 0.28*span bound
        # accepted staircase-like genuine starts and removed real points.
        return bool(
            neighbour_spread <= max(6.0, 0.08 * span)
            and gap > max(12.0, 0.12 * span)
        )

    def isolated_endpoint_burst(values: list[float], span: float, *, front: bool) -> int:
        """Detect a tiny constant burst of axis/frame pixels at one endpoint.

        Plot spines are 1-3 raster columns wide.  After skeletonization the
        same frame row can therefore appear twice at the start (for example
        ``[10, 10, 256, 256, ...]``).  The original single-point trimmer saw
        the duplicate frame pixel in its neighbour window and refused to trim
        either point.  A burst is accepted only when the following interior
        window is smooth and vertically separated from the whole burst.
        """
        if len(values) < 12:
            return 0
        for burst in (3, 2, 1):
            if len(values) - burst < 8:
                continue
            run = values[:burst] if front else values[-burst:]
            interior = (
                values[burst:burst + 7]
                if front
                else values[-burst - 7:-burst]
            )
            if not interior:
                continue
            run_spread = float(np.ptp(run))
            interior_spread = float(np.ptp(interior))
            separation = abs(
                float(np.median(run)) - float(np.median(interior))
            )
            if (
                run_spread <= max(2.0, 0.02 * span)
                and interior_spread <= max(6.0, 0.08 * span)
                and separation > max(12.0, 0.12 * span)
            ):
                return burst
        return 0

    while len(work) > 10 and trim_front < max_trim:
        ys = [float(point[1]) for point in work]
        span = max(1.0, float(np.ptp(ys)))
        burst = isolated_endpoint_burst(ys, span, front=True)
        if burst and trim_front + burst <= max_trim:
            del work[:burst]
            trim_front += burst
            continue
        if not is_isolated_endpoint(work[0], work[1:8], span):
            break
        work.pop(0)
        trim_front += 1
    while len(work) > 10 and trim_back < max_trim:
        ys = [float(point[1]) for point in work]
        span = max(1.0, float(np.ptp(ys)))
        burst = isolated_endpoint_burst(ys, span, front=False)
        if burst and trim_back + burst <= max_trim:
            del work[-burst:]
            trim_back += burst
            continue
        if not is_isolated_endpoint(work[-1], work[-8:-1], span):
            break
        work.pop()
        trim_back += 1
    return work, trim_front, trim_back


def _teleport_jump_indices(
    points: list[list[float]],
    plot_width: float,
    plot_height: float,
) -> list[int]:
    """Return transition indices that look like cross-curve jumps, not slopes.

    ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    Plottracer skeleton chains can jump from a real curve to an OCR label or
    another curve and later jump back.  A real steep peak is traced through
    consecutive raster steps, so its neighbouring step sizes remain large.
    Here a teleport must (1) be dramatically larger than both adjacent steps
    and the local scale, and (2) either advance in x while jumping vertically
    or cross a large x/y gap in one step.  Endpoint transitions are excluded.
    """
    if len(points) < 12:
        return []
    array = np.asarray(points, dtype=float)
    dx = np.diff(array[:, 0])
    dy = np.diff(array[:, 1])
    abs_dx = np.abs(dx)
    abs_dy = np.abs(dy)
    count = len(dx)
    jumps: list[int] = []
    for index in range(4, count - 5):
        if (
            abs_dx[index] < 2.0
            and abs_dy[index] < 0.20 * plot_height
        ):
            continue
        adjacent = [float(abs_dy[index - 1]), float(abs_dy[index + 1])]
        if max(adjacent) >= 0.45 * float(abs_dy[index]):
            # Continuous steep flank or zig-zag; leave it to normal tracing.
            continue
        vertical_jump = abs_dx[index] <= max(4.0, 0.015 * plot_width)
        diagonal_jump = (
            abs_dx[index] >= max(4.0, 0.012 * plot_width)
            and abs_dy[index] >= max(12.0, 0.08 * plot_height)
        )
        if not (vertical_jump or diagonal_jump):
            continue
        window_left = max(0, index - 6)
        window_right = min(count, index + 7)
        neighbours = np.concatenate([
            abs_dy[window_left:index],
            abs_dy[index + 1:window_right],
        ])
        local_scale = (
            float(np.median(neighbours)) if len(neighbours) else 1.0
        )
        limit = max(
            10.0,
            0.055 * plot_height,
            6.0 * max(0.75, local_scale),
        )
        if float(abs_dy[index]) >= limit:
            jumps.append(index)
    return jumps


def _repair_curve_teleport_artifacts(
    curve: dict[str, Any],
    *,
    image_shape: tuple[int, int] | None,
    text_boxes: list[list[float]] | None,
    plot_area: list[float] | tuple[float, ...] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Remove OCR-label excursions from a curve that repeatedly teleports.

    The repair is deliberately narrow: it only runs when one polyline has at
    least two interior teleport jumps, an interior segment lies mostly inside
    OCR text boxes, and that segment is far from the straight bridge between
    its visible neighbours.  Real curves crossing a label stay on the bridge
    and are left untouched.  Removed gaps are bridged only between retained
    raster segments and recorded in ``teleport_repair`` for audit.
    """
    if (
        not isinstance(curve, dict)
        or curve.get("trace_kind") == "marker_only"
        or not image_shape
        or not text_boxes
    ):
        return curve, {"applied": False}
    image_height, image_width = int(image_shape[0]), int(image_shape[1])
    if image_height < 8 or image_width < 8:
        return curve, {"applied": False}
    if isinstance(plot_area, (list, tuple)) and len(plot_area) >= 4:
        left, top, right, bottom = (float(value) for value in plot_area[:4])
    else:
        left, top, right, bottom = 0.0, 0.0, float(image_width - 1), float(image_height - 1)
    if right - left < 8.0 or bottom - top < 8.0:
        return curve, {"applied": False}

    points = _curve_pixel_points(curve)
    if len(points) < 12:
        return curve, {"applied": False}
    plot_width = float(right - left)
    plot_height = float(bottom - top)
    jumps = _teleport_jump_indices(points, plot_width, plot_height)
    if len(jumps) < 2:
        return curve, {"applied": False}
    array = np.asarray(points, dtype=float)
    dx = np.diff(array[:, 0])
    if len(dx) and float(np.mean(dx >= -0.5)) < 0.85:
        # Non-monotone Nyquist/looping trajectories need a dedicated repair.
        return curve, {"applied": False}

    box_mask = _evidence_box_mask(
        (image_height, image_width),
        text_boxes,
        expand=1.0,
    )
    segments = np.split(array, [index + 1 for index in jumps])
    if len(segments) < 3:
        return curve, {"applied": False}

    drop_indices: list[int] = []
    dropped_reasons: list[dict[str, Any]] = []
    deviation_limit = max(12.0, 0.05 * plot_height)
    for segment_index in range(1, len(segments) - 1):
        segment = segments[segment_index]
        if len(segment) < 3:
            continue
        left_point = segments[segment_index - 1][-1]
        right_point = segments[segment_index + 1][0]
        if float(right_point[0]) <= float(left_point[0]) + 2.0:
            continue
        xi = np.clip(np.rint(segment[:, 0]).astype(int), 0, image_width - 1)
        yi = np.clip(np.rint(segment[:, 1]).astype(int), 0, image_height - 1)
        text_overlap = float(box_mask[yi, xi].mean())
        if text_overlap < 0.55:
            continue
        fraction = (
            (segment[:, 0] - left_point[0])
            / max(1.0e-6, float(right_point[0] - left_point[0]))
        )
        expected_y = (
            float(left_point[1])
            + fraction * float(right_point[1] - left_point[1])
        )
        deviation = np.abs(segment[:, 1] - expected_y)
        median_deviation = float(np.median(deviation))
        if median_deviation < deviation_limit:
            continue
        drop_indices.append(segment_index)
        dropped_reasons.append({
            "segment_index": segment_index,
            "point_count": int(len(segment)),
            "text_overlap": round(text_overlap, 4),
            "bridge_deviation_px": round(median_deviation, 3),
            "reason": "ocr_text_excursion_between_teleports",
        })

    if not drop_indices:
        return curve, {"applied": False}
    kept_segments = [
        segment for index, segment in enumerate(segments)
        if index not in set(drop_indices)
    ]
    if len(kept_segments) < 2:
        return curve, {"applied": False}

    stitched: list[list[float]] = []
    interpolated_points = 0
    bridged_gaps = 0
    for segment in kept_segments:
        if stitched:
            previous = stitched[-1]
            following = segment[0]
            if float(following[0]) > float(previous[0]) + 1.0:
                xs = np.arange(
                    float(np.floor(previous[0])) + 1.0,
                    float(np.ceil(following[0])) - 1.0e-9,
                    1.0,
                )
                if len(xs):
                    span = max(
                        1.0e-6,
                        float(following[0] - previous[0]),
                    )
                    for x_value in xs:
                        fraction = float((x_value - previous[0]) / span)
                        y_value = (
                            float(previous[1])
                            + fraction * float(following[1] - previous[1])
                        )
                        stitched.append([float(x_value), float(y_value)])
                        interpolated_points += 1
                    bridged_gaps += 1
        stitched.extend([
            [float(point[0]), float(point[1])]
            for point in segment
        ])
    if len(stitched) < 8:
        return curve, {"applied": False}

    audit = {
        "applied": True,
        "original_points": int(len(points)),
        "repaired_points": int(len(stitched)),
        "dropped_segments": dropped_reasons,
        "dropped_points": int(sum(
            item["point_count"] for item in dropped_reasons
        )),
        "bridged_gaps": bridged_gaps,
        "interpolated_points": interpolated_points,
    }
    updated = dict(curve)
    for key in ("pixel_points", "pixel_coordinates", "points"):
        if key == "pixel_points" or isinstance(curve.get(key), list):
            updated[key] = [list(point) for point in stitched]
    for stale_key in (
        "real_points",
        "real_coordinates",
        "x_real_y_pixel_points",
    ):
        updated.pop(stale_key, None)
    updated["teleport_repair"] = audit
    return updated, audit


def _repair_curves_teleport_artifacts(
    curves: list[dict[str, Any]],
    *,
    image_shape: tuple[int, int] | None,
    text_boxes: list[list[float]] | None,
    plot_area: list[float] | tuple[float, ...] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repaired_curves: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []
    for index, curve in enumerate(curves or [], start=1):
        repaired, audit = _repair_curve_teleport_artifacts(
            curve,
            image_shape=image_shape,
            text_boxes=text_boxes,
            plot_area=plot_area,
        )
        repaired_curves.append(repaired)
        if audit.get("applied"):
            repairs.append({"curve_index": index, **audit})
    return repaired_curves, {
        "applied_count": len(repairs),
        "curves": repairs,
    }


def _summarize_curve_list(
    curves: list[dict[str, Any]],
    calibration: dict[str, Any],
) -> list[dict[str, Any]]:
    """Normalize curve points so physical x and raster y never mix."""
    output = []
    for curve in curves[:20]:
        if not isinstance(curve, dict):
            continue
        pixel_points = _curve_pixel_points(curve)
        real_points = [
            [float(point[0]), float(point[1])]
            for point in curve.get("real_points", [])
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        coupled_points = [
            [float(point[0]), float(point[1])]
            for point in curve.get("x_real_y_pixel_points", [])
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ]
        space = (
            str(curve.get("coordinate_space") or "")
            or str(calibration.get("coordinate_space") or "")
            or ("real" if real_points else "pixel")
        )
        if space == "real":
            material_points = real_points or pixel_points
        elif space == "x_real_y_pixel":
            material_points = coupled_points or [
                [
                    float(real_points[index][0]),
                    float(pixel_points[index][1]),
                ]
                for index in range(
                    min(len(real_points), len(pixel_points))
                )
            ]
            if not material_points and real_points:
                # Legacy cold-path output stored [x_real, -pixel_y] while
                # declaring x_real_y_pixel. Recover the raster y instead of
                # dropping every coordinate.
                material_points = [
                    [float(point[0]), abs(float(point[1]))]
                    for point in real_points
                    if isinstance(point, (list, tuple)) and len(point) >= 2
                ]
        else:
            material_points = pixel_points
        output.append({
            "stats": {
                "n": len(material_points),
                "x_min": min((p[0] for p in material_points), default=None),
                "x_max": max((p[0] for p in material_points), default=None),
                "y_min": min((p[1] for p in material_points), default=None),
                "y_max": max((p[1] for p in material_points), default=None),
            },
            "confidence": curve.get("confidence"),
            "label": curve.get("label"),
            "panel": curve.get("panel"),
            "coordinate_space": space,
            "real_points": (
                [] if space == "x_real_y_pixel" else real_points
            ),
            "x_real_y_pixel_points": (
                material_points if space == "x_real_y_pixel" else []
            ),
            "pixel_points": pixel_points,
            # Preserve the auditable tracing provenance for each curve.  These
            # fields are small scalars/dicts, unlike pixel_points, and answer
            # "which method produced this curve?" without opening JSON artifacts.
            **{
                key: curve[key]
                for key in (
                    "color_class",
                    "color_family",
                    "legend_color_class",
                    "color_group_id",
                    "track_method",
                    "trace_kind",
                    "sample_mode",
                    "marker_count",
                    "segmentation_path",
                    "marker_diameter_px",
                    "marker_geometry",
                    "hollow_marker_evidence",
                    "median_y",
                    "x_span_px",
                    "observations",
                    "data_coverage",
                    "role_binding",
                    "merged_sparse_spectral_peaks",
                    "merged_same_source_noisy_traces",
                    "teleport_repair",
                    "endpoint_artifacts_trimmed",
                    "tracking_assignment",
                    "endpoint_recovery",
                    "steep_segment_densification",
                    "occlusion_bridges",
                    "occlusion_bridge_count",
                    "tangent_identity_repairs",
                )
                if curve.get(key) is not None
            },
        })
    return output


def _require_nonempty_curve_points(
    curves: list[dict[str, Any]],
    source: str,
    *,
    min_x_span_ratio: float = 0.25,
) -> dict[str, Any]:
    """Reject empty traces and report per-curve completeness.

    ##20261214 qing.zhou [PROJECT-ONLY] [PROMOTION-GATED]
    A cluster count without coordinates is not an extraction. A sparse curve
    beside complete curves is retained, but must be reviewed rather than
    silently presented as a complete series.
    """
    usable = [
        curve for curve in curves
        if int(
            (curve.get("stats") or {}).get("n")
            or len(
                curve.get("x_real_y_pixel_points")
                or curve.get("real_points")
                or curve.get("pixel_points")
                or []
            )
        ) > 0
    ]
    if not usable:
        raise RuntimeError(f"{source} returned curves without coordinate points")
    return _curve_completeness(
        curves,
        source=source,
        min_x_span_ratio=min_x_span_ratio,
    )


def _curve_completeness(
    curves: list[dict[str, Any]],
    *,
    source: str = "extract_curves",
    min_x_span_ratio: float = 0.25,
) -> dict[str, Any]:
    """Estimate whether every extracted curve has a usable trace."""
    point_counts: list[int] = []
    x_spans: list[float] = []
    marker_flags: list[bool] = []
    for curve in curves:
        points = (
            curve.get("x_real_y_pixel_points")
            or curve.get("real_points")
            or curve.get("pixel_points")
            or []
        )
        stats = curve.get("stats") or {}
        count = int(stats.get("n") or len(points))
        point_counts.append(count)
        marker_flags.append(curve.get("trace_kind") == "marker_only")
        xs = [
            float(point[0])
            for point in points
            if isinstance(point, (list, tuple))
            and len(point) >= 2
            and point[0] is not None
        ]
        x_spans.append(
            round(max(xs) - min(xs), 6)
            if len(xs) >= 2
            else 0.0
        )

    continuous_counts = [
        count for count, is_marker in zip(point_counts, marker_flags)
        if not is_marker
    ]
    continuous_spans = [
        span for span, is_marker in zip(x_spans, marker_flags)
        if not is_marker
    ]
    maximum_points = max(
        continuous_counts or point_counts,
        default=0,
    )
    maximum_span = max(
        continuous_spans or [0.0],
        default=0.0,
    )
    minimum_points = max(
        6,
        min(24, int(np.ceil(maximum_points * 0.10))),
    )
    # XPS deconvolution components are intentionally narrow single-peak
    # curves.  Requiring 25% of the total envelope width rejected legitimate
    # components and used to turn otherwise complete fits into degraded runs.
    minimum_x_span = maximum_span * max(0.05, float(min_x_span_ratio))
    issues = []
    for index, (count, span, is_marker) in enumerate(
        zip(point_counts, x_spans, marker_flags),
        1,
    ):
        reasons = []
        required_points = 5 if is_marker else minimum_points
        if count <= 0:
            reasons.append("empty_trace")
        elif count < required_points:
            reasons.append("insufficient_points")
        # 离散 marker 允许同一 x 的重复观测，也允许系列只占较小 x 区间；
        # 用点数与 marker 几何证据约束，不套连续曲线的覆盖率阈值。
        if not is_marker and maximum_span > 0 and span < minimum_x_span:
            reasons.append("insufficient_x_coverage")
        if reasons:
            curve = curves[index - 1] if index <= len(curves) else {}
            issues.append({
                "curve_index": index,
                "label": curve.get("label"),
                "point_count": count,
                "x_span": span,
                "required_points": required_points,
                "required_x_span": round(minimum_x_span, 6),
                "trace_kind": (
                    "marker_only" if is_marker else "continuous_curve"
                ),
                "reasons": reasons,
            })
    passed = bool(curves) and not issues
    return {
        "passed": passed,
        "source": source,
        "curve_count": len(curves),
        "maximum_points": maximum_points,
        "maximum_x_span": round(maximum_span, 6),
        "required_points": minimum_points,
        "required_x_span": round(minimum_x_span, 6),
        "point_counts": point_counts,
        "x_spans": x_spans,
        "issues": issues,
        "score": round(
            max(0.0, 1.0 - (len(issues) / max(1, len(curves)))),
            4,
        ),
    }


def _apply_curve_labels(
    curves: list[dict[str, Any]],
    semantics: dict[str, Any],
) -> list[dict[str, Any]]:
    """把语义绑定和 XPS 角色写回曲线记录，保证曲线、峰表和文件名一致。"""
    technique = str(semantics.get("technique") or "")
    figure_kind = str(semantics.get("figure_kind") or "")
    xps_context = technique == "XPS" or figure_kind.startswith("xps_")
    roles_by_index = {
        int(item.get("curve_index") or 0): item
        for item in classify_xps_curve_roles(
            curves,
            figure_kind=figure_kind,
            technique=technique,
        )
        if isinstance(item, dict) and item.get("curve_index")
    }
    bindings = {
        int(item.get("curve_index") or 0): str(
            item.get("series") or ""
        )
        for item in semantics.get("series_bindings") or []
        if isinstance(item, dict)
        and item.get("curve_index")
        and item.get("series")
        and not (
            xps_context
            and (
                _is_xps_orbital_text(item.get("series"))
                or _is_xps_orbital_text(item.get("raw_text"))
            )
        )
    }
    series_labels = list(semantics.get("series_labels") or [])
    output: list[dict[str, Any]] = []
    for index, curve in enumerate(curves, start=1):
        updated = dict(curve)
        bound = bindings.get(index) or (
            str(series_labels[index - 1])
            if index <= len(series_labels) and series_labels[index - 1]
            else ""
        )
        if xps_context and _is_xps_orbital_text(bound):
            bound = ""
        existing = str(curve.get("label") or "").strip()
        existing_is_placeholder = bool(
            not existing
            or existing == "None"
            or re.fullmatch(r"(?:curve[_-]?)?\d+(?:\.\d+)?", existing)
        )
        existing_is_orbital = xps_context and _is_xps_orbital_text(existing)
        valid_existing = (
            existing if existing and not existing_is_placeholder and not existing_is_orbital else ""
        )
        role_info = roles_by_index.get(index)
        if role_info:
            updated["characterization_role"] = role_info.get("role")
            updated["role_label"] = role_info.get("role_label")
            updated["peak_applicable"] = bool(role_info.get("peak_applicable", True))
            updated["role_confidence"] = role_info.get("role_confidence")
            updated["role_basis"] = role_info.get("basis")
        if role_info and role_info.get("role") == "background":
            original_label = bound or valid_existing
            if original_label and not re.search(
                r"background|baseline|基线|背景|辅助线",
                original_label,
                re.IGNORECASE,
            ):
                updated["label_correction"] = {
                    "kind": "background_role_reassignment",
                    "from": original_label,
                    "to": "背景/基线",
                    "reason": "smooth_monotonic_curve_without_peaks",
                }
            updated["label"] = "背景/基线"
            updated["label_source"] = "characterization_role"
        elif role_info and figure_kind == "xps_deconvolution":
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 分峰图在缓存命中或某些引擎不返回 series_bindings 时，也不能
            # 退回 curve_N。总包络、拟合组分和基线都直接采用结构角色标签。
            role_label = str(role_info.get("role_label") or "").strip()
            updated["label"] = (
                bound
                or role_label
                or valid_existing
                or f"curve_{index}"
            )
            updated["label_source"] = (
                "series_bindings"
                if bound
                else "characterization_role"
                if role_label
                else "existing_label"
                if valid_existing
                else "curve_index_fallback"
            )
        elif role_info and role_info.get("role") == "sample_spectrum":
            # 无图例 XPS 高分辨谱不应显示 curve_N；有真实样品图例时继续保留
            # 用户图例，只有轨道/占位符不能充当样品名。
            if bound and not re.search(r"背景|基线|background|baseline", bound, re.I):
                updated["label"] = bound
                updated["label_source"] = "series_bindings"
            elif valid_existing and not re.search(
                r"背景|基线|background|baseline", valid_existing, re.I
            ):
                updated["label"] = valid_existing
                updated["label_source"] = "existing_label"
            else:
                updated["label"] = "样品谱"
                updated["label_source"] = "characterization_role"
        else:
            updated["label"] = (
                bound
                or valid_existing
                or f"curve_{index}"
            )
            updated["label_source"] = (
            "series_bindings"
            if bindings.get(index)
            else "semantic_series_labels"
            if bound
            else "existing_label"
            if valid_existing
            else "curve_index_fallback"
            )
        output.append(updated)
    return output


def _analyze_energy_profiles(
    curves: list[dict[str, Any]],
    semantics: dict[str, Any],
    calibration: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Describe energy/profile curves without forcing a peak interpretation."""
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Energy/discharge/photon-energy traces are not spectra whose maximum is a
    # chemical "main peak".  Report range, extrema positions, trend and
    # coverage instead; the numeric x coordinate is preserved.
    bindings = {
        int(item.get("curve_index") or 0): item
        for item in semantics.get("series_bindings") or []
        if isinstance(item, dict) and item.get("curve_index")
    }
    x_extent = [float(v) for v in (
        (calibration or semantics.get("calibration") or {}).get("x_extent_range")
        or []
    )]
    extent_span = (
        abs(x_extent[1] - x_extent[0])
        if len(x_extent) == 2 else None
    )
    output: list[dict[str, Any]] = []
    for source_index, curve in enumerate(curves, start=1):
        points = (
            curve.get("x_real_y_pixel_points")
            or curve.get("real_points")
            or curve.get("pixel_points")
            or []
        )
        values = np.asarray(points, dtype=float)
        if values.ndim != 2 or values.shape[0] < 2:
            continue
        values = values[np.argsort(values[:, 0])]
        xs = values[:, 0]
        ys = values[:, 1]
        span = float(np.ptp(xs))
        high_idx = int(np.argmin(ys))  # smaller pixel-y is higher intensity
        low_idx = int(np.argmax(ys))
        head = ys[:max(1, len(ys) // 5)]
        tail = ys[-max(1, len(ys) // 5):]
        delta = float(np.median(tail) - np.median(head))
        amplitude = max(1e-9, float(np.ptp(ys)))
        if abs(delta) <= amplitude * 0.06:
            trend = "flat"
        else:
            # y pixel decreases when plotted intensity rises.
            trend = "increasing" if delta < 0 else "decreasing"
        binding = bindings.get(source_index, {})
        label = (
            str(binding.get("series") or "")
            or str(curve.get("label") or "")
            or f"curve_{source_index}"
        )
        output.append({
            "series": label,
            "curve_index": source_index,
            "x_range": [round(float(xs.min()), 6), round(float(xs.max()), 6)],
            "y_pixel_range": [round(float(ys.min()), 3), round(float(ys.max()), 3)],
            "x_at_highest_intensity": round(float(xs[high_idx]), 6),
            "x_at_lowest_intensity": round(float(xs[low_idx]), 6),
            "trend": trend,
            "x_span": round(span, 6),
            "x_coverage_ratio": (
                round(min(1.0, span / extent_span), 4)
                if extent_span and extent_span > 0 else None
            ),
            "point_count": int(len(values)),
            "curve_confidence": round(float(curve.get("confidence") or 0.0), 4),
            "label_confidence": binding.get("binding_confidence"),
            "normalization": "y_pixel_preserved",
        })
    return output


def _detect_peaks_for_figure(
    x_values: np.ndarray,
    y_pixel: np.ndarray,
    *,
    technique: str,
    figure_kind: str,
    curve_confidence: float,
    axis_unit: str | None = None,
) -> list[dict[str, Any]]:
    """Figure-family-specific deterministic peak/band detection.

    The old implementation used one Savitzky-Golay/find_peaks setting for
    Raman, XRD, XPS high-resolution, XPS survey, XPS deconvolution and FTIR.
    That erased XRD shoulders, created boundary artefacts on XPS high-resolution
    curves and treated FTIR transmission minima as upward peaks.  Detection
    parameters now follow the physical orientation and peak width of each type.
    """
    from scipy.ndimage import maximum_filter1d, median_filter
    from scipy.signal import find_peaks, savgol_filter

    if len(x_values) < 8:
        return []
    if len(x_values) >= 3:
        unique_x, inverse = np.unique(x_values, return_inverse=True)
        if len(unique_x) != len(x_values):
            x_values = unique_x
            y_pixel = np.asarray([
                float(np.median(y_pixel[inverse == index]))
                for index in range(len(unique_x))
            ])
    if len(x_values) < 8:
        return []

    n = len(x_values)
    x_span = float(np.ptp(x_values))
    x_step = float(np.median(np.diff(x_values))) if n > 1 else 0.0

    def odd_window(value: int, minimum: int = 3) -> int:
        value = max(minimum, int(value))
        if value % 2 == 0:
            value += 1
        return min(value, n if n % 2 == 1 else n - 1)

    def robust_noise_sigma(values: np.ndarray) -> float:
        """用一阶差分 MAD 估计归一化信号的高频底噪。

        ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        基线扣除后仍可能残留高频采样噪声。直接对去基线信号做一次稳健
        差分即可估计单点噪声，不需要假定图型、文件名或固定像素区间；
        真实峰只占少数列，不会显著抬高 MAD。返回值与归一化信号同量纲，
        可直接与 ``find_peaks`` 的 prominence 比较。
        """
        if len(values) < 9:
            return 0.0
        differences = np.diff(np.asarray(values, dtype=float))
        center = float(np.median(differences))
        mad = float(np.median(np.abs(differences - center)))
        # 高斯序列一阶差分方差为 2σ²；1.4826 将 MAD 校正为 σ。
        return max(0.0, 1.4826 * mad / np.sqrt(2.0))

    def adaptive_prominence(
        base_threshold: float,
        *,
        raw_signal: np.ndarray,
        amplitude: float,
    ) -> float:
        """返回固定图型阈值与底噪门限中的较大者。"""
        if amplitude <= 0.0:
            return float(base_threshold)
        normalized_raw = np.asarray(raw_signal, dtype=float) / amplitude
        noise_floor = robust_noise_sigma(normalized_raw)
        return float(max(
            base_threshold,
            PEAK_NOISE_SIGMA_MULTIPLIER * noise_floor,
        ))

    # FTIR / UV-Vis transmittance: absorption bands are downward dips
    # (larger pixel y, lower transmittance).
    if figure_kind in _TRANSMITTANCE_FIGURE_KINDS:
        raw_transmittance = -y_pixel.astype(float)
        transmittance = raw_transmittance
        span = max(1e-9, float(np.ptp(transmittance)))
        window = odd_window(min(101, max(21, n // 5)))
        envelope = maximum_filter1d(transmittance, size=window, mode="nearest")
        baseline = (
            savgol_filter(envelope, odd_window(window), 2)
            if len(envelope) >= 7 else envelope
        )
        residual = baseline - transmittance
        residual = (
            savgol_filter(residual, odd_window(7), 2)
            if len(residual) >= 7 else residual
        )
        prominence_threshold = adaptive_prominence(
            0.020,
            raw_signal=raw_transmittance,
            amplitude=span,
        )
        indices, props = find_peaks(
            residual,
            # 1.2% is below the noise floor of a scanned plot; it produced
            # false boundary bands such as ~3846 cm-1 on the 4000->500 figure.
            prominence=prominence_threshold * span,
            distance=5,
        )
        if len(indices) == 0:
            return []
        strength_span = max(
            1e-9,
            float(np.max(residual)) if len(residual) else 0.0,
        )
        is_ftir = figure_kind == "ftir_transmittance"
        if is_ftir:
            # Residual maxima can sit on either edge of a flat-bottomed
            # absorption band because the baseline slopes. Refine to the
            # centre of the maximum pixel-y plateau within +/-30 cm^-1.
            refine_radius = (
                max(3, int(round(30.0 / max(1e-9, abs(x_step)))))
                if x_step else 5
            )
            peak_unit = "cm^-1"
            peak_kind = "absorption_band"
            confidence_basis = "baseline_removed_absorption_band_heuristic"
        else:
            # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
            # UV-Vis 的横轴多为 nm/μm，不能用 30 cm^-1 作为峰位细化半径。
            # 采用横轴跨度的 1.2%，并对点数设上限，保持不同采样密度的稳定。
            refine_radius = (
                max(3, int(round(0.012 * x_span / max(1e-9, abs(x_step)))))
                if x_step else 5
            )
            refine_radius = min(refine_radius, max(3, n // 8))
            peak_unit = str(axis_unit or "")
            peak_kind = "transmittance_minimum"
            confidence_basis = (
                "baseline_removed_transmittance_minimum_heuristic"
            )
        peaks: list[dict[str, Any]] = []
        for offset, item in enumerate(indices):
            item = int(item)
            prominence = float(props["prominences"][offset]) / span
            depth = float(residual[item]) / strength_span
            left = max(0, int(item) - refine_radius)
            right = min(n, int(item) + refine_radius + 1)
            local_y = y_pixel[left:right]
            local_x = x_values[left:right]
            local_max_y = float(np.max(local_y)) if len(local_y) else float(y_pixel[item])
            plateau_tolerance = max(1.0, 0.01 * float(np.ptp(y_pixel)))
            plateau = local_x[local_y >= local_max_y - plateau_tolerance]
            peak_position = (
                float(np.median(plateau)) if len(plateau) else float(x_values[item])
            )
            edge_fraction = min(item, n - 1 - item) / max(1, n - 1)
            # 吸收谷在曲线首尾突然起落常来自裁切/断续虚线端点，不等同于
            # 可复现的带位；低突出度的边界候选直接舍弃，强谷仍保留。
            if edge_fraction < 0.01 and depth < 0.12:
                continue
            row = {
                "peak_position": round(peak_position, 3),
                "peak_unit": peak_unit,
                "peak_kind": peak_kind,
                "relative_intensity": round(max(0.0, min(1.0, depth)), 4),
                "prominence": round(max(0.0, min(1.0, prominence)), 4),
                "detection_confidence": round(
                    max(0.0, min(0.99, 0.45 + 0.45 * min(1.0, prominence * 4) + 0.10 * curve_confidence)),
                    4,
                ),
                "confidence_basis": confidence_basis,
            }
            if is_ftir:
                row["absorption_band_position"] = round(peak_position, 3)
            else:
                row["transmittance_minimum_position"] = round(
                    peak_position,
                    3,
                )
                row["feature_direction"] = "down"
            peaks.append(row)
        # 平坦吸收谷底或粗线抗锯齿会让相邻残差峰细化到同一个谷底。
        # 按细化后的横坐标做有界去重，保留突出度更高者；容差随横轴
        # 跨度变化，不依赖文件名、图型或固定像素位置。
        merge_tolerance = max(
            2.0 * abs(x_step) if x_step else 0.0,
            0.004 * x_span,
        )
        deduplicated: list[dict[str, Any]] = []
        for row in sorted(
            peaks,
            key=lambda item: (
                float(item.get("prominence") or 0.0),
                float(item.get("relative_intensity") or 0.0),
            ),
            reverse=True,
        ):
            position = float(row.get("peak_position") or 0.0)
            if any(
                abs(position - float(kept.get("peak_position") or 0.0))
                < merge_tolerance
                for kept in deduplicated
            ):
                continue
            deduplicated.append(row)
        peaks = deduplicated
        return sorted(peaks, key=lambda peak: peak["peak_position"])

    # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # Reflectance is not the inverse of intensity by definition: local maxima
    # and absorption-like minima are both physically meaningful. Report both
    # with an explicit direction instead of forcing one old "peak" template.
    if figure_kind == "uv_vis_reflectance":
        raw_intensity = -y_pixel.astype(float)
        intensity = raw_intensity
        smooth = (
            savgol_filter(intensity, odd_window(7), 2)
            if n >= 7 else intensity
        )
        span = max(1e-9, float(np.ptp(smooth)))
        distance = max(
            3,
            int(round(max(2.0 * abs(x_step), 0.008 * x_span)
                      / max(1e-9, abs(x_step)))),
        ) if x_step else 4
        normalized = (smooth - float(np.min(smooth))) / span
        peak_threshold = adaptive_prominence(
            0.035,
            raw_signal=raw_intensity,
            amplitude=span,
        )
        peak_indices, peak_props = find_peaks(
            normalized,
            prominence=peak_threshold,
            distance=distance,
        )
        peak_baseline = float(np.percentile(normalized, 20))
        peak_strength = max(1e-9, float(np.max(normalized)) - peak_baseline)

        # A reflectance dip is a local maximum in pixel-y. Finding peaks on
        # the smoothed pixel curve avoids treating the flanks of upward
        # reflectance peaks as spurious downward bands (the old rolling
        # envelope method did exactly that on broad UV-Vis peaks).
        downward_pixel = (
            savgol_filter(y_pixel.astype(float), odd_window(7), 2)
            if n >= 7 else y_pixel.astype(float)
        )
        downward_span = max(1e-9, float(np.ptp(downward_pixel)))
        dip_threshold = adaptive_prominence(
            0.035,
            raw_signal=y_pixel.astype(float),
            amplitude=downward_span,
        )
        dip_indices, dip_props = find_peaks(
            downward_pixel,
            prominence=dip_threshold * downward_span,
            distance=distance,
        )
        dip_baseline = float(np.percentile(downward_pixel, 20))
        dip_strength = max(1e-9, float(np.max(downward_pixel)) - dip_baseline)
        unit = str(axis_unit or "")
        rows: list[dict[str, Any]] = []
        for offset, item in enumerate(peak_indices):
            if offset >= 8:
                break
            item = int(item)
            prominence = float(peak_props["prominences"][offset])
            strength = min(
                1.0,
                max(0.0, (float(normalized[item]) - peak_baseline) / peak_strength),
            )
            rows.append({
                "peak_position": round(float(x_values[item]), 3),
                "peak_unit": unit,
                "peak_kind": "reflectance_maximum",
                "feature_direction": "up",
                "reflectance_peak_position": round(float(x_values[item]), 3),
                "relative_intensity": round(strength, 4),
                "prominence": round(max(0.0, min(1.0, prominence)), 4),
                "detection_confidence": round(
                    max(0.0, min(0.99, 0.45 + 0.45 * min(1.0, prominence * 4) + 0.10 * curve_confidence)),
                    4,
                ),
                "confidence_basis": "baseline_removed_reflectance_extrema_heuristic",
            })
        for offset, item in enumerate(dip_indices):
            if offset >= 8:
                break
            item = int(item)
            prominence = float(dip_props["prominences"][offset]) / max(
                1e-9,
                downward_span,
            )
            strength = min(
                1.0,
                max(0.0, (float(downward_pixel[item]) - dip_baseline) / dip_strength),
            )
            rows.append({
                "peak_position": round(float(x_values[item]), 3),
                "peak_unit": unit,
                "peak_kind": "reflectance_minimum",
                "feature_direction": "down",
                "reflectance_dip_position": round(float(x_values[item]), 3),
                "relative_intensity": round(strength, 4),
                "prominence": round(max(0.0, min(1.0, prominence)), 4),
                "detection_confidence": round(
                    max(0.0, min(0.99, 0.45 + 0.45 * min(1.0, prominence * 4) + 0.10 * curve_confidence)),
                    4,
                ),
                "confidence_basis": "baseline_removed_reflectance_extrema_heuristic",
            })
        rows.sort(key=lambda row: (
            float(row.get("peak_position") or 0.0),
            str(row.get("feature_direction") or ""),
        ))
        return rows

    # Spectral intensity plots: smaller pixel y means higher intensity.
    intensity = -y_pixel.astype(float)
    raw_intensity = intensity.copy()
    smooth_window = 5 if figure_kind == "xps_survey" else 7
    smooth = (
        savgol_filter(intensity, odd_window(smooth_window), 2)
        if n >= smooth_window else intensity
    )

    if technique in {"XRD", "Raman"}:
        base_size = 41 if technique == "XRD" else 61
        base_size = odd_window(min(base_size, max(7, n // 3)))
        baseline = median_filter(smooth, size=base_size, mode="nearest")
        signal = smooth - baseline
    else:
        signal = smooth

    amplitude = max(1e-9, float(np.ptp(signal)))
    normalized = (signal - float(np.min(signal))) / amplitude

    if figure_kind == "xrd_pattern":
        prominence_threshold = 0.015
        distance = max(2, int(round(0.25 / max(1e-9, abs(x_step))))) if x_step else 3
        maximum_peaks = 16
    elif figure_kind == "raman_spectrum":
        prominence_threshold = 0.06
        distance = max(3, int(round(10.0 / max(1e-9, abs(x_step))))) if x_step else 4
        maximum_peaks = 8
    elif figure_kind == "xps_survey":
        prominence_threshold = 0.025
        distance = max(3, int(round(8.0 / max(1e-9, abs(x_step))))) if x_step else 4
        maximum_peaks = 12
    elif figure_kind == "xps_deconvolution":
        prominence_threshold = 0.08
        distance = max(2, int(round(0.25 / max(1e-9, abs(x_step))))) if x_step else 3
        maximum_peaks = 6
    elif figure_kind == "xps_spectrum":
        prominence_threshold = 0.20
        distance = max(2, int(round(0.30 / max(1e-9, abs(x_step))))) if x_step else 3
        maximum_peaks = 6
    else:
        prominence_threshold = 0.05
        distance = 3
        maximum_peaks = 8

    prominence_threshold = adaptive_prominence(
        prominence_threshold,
        raw_signal=raw_intensity,
        amplitude=amplitude,
    )

    indices, props = find_peaks(
        normalized,
        prominence=prominence_threshold,
        distance=distance,
    )
    if len(indices) == 0:
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # Fitted components are frequently drawn behind the measured envelope.
        # On the O 1s fit, the green component remains visible up to its top
        # near 533.6 eV, then its descending flank is completely occluded by
        # the red/yellow curves.  find_peaks correctly finds no *interior*
        # maximum, but returning nothing made a clearly visible component look
        # absent.  Return an explicitly provisional boundary candidate only
        # for a tall, clearly rising deconvolution trace whose maximum lies at
        # its visible endpoint.  Flat baselines and short noisy fragments are
        # rejected, and the result is labelled visibility_limited instead of
        # being presented as a measured complete peak.
        raw_amplitude = float(np.ptp(y_pixel))
        if (
            figure_kind == "xps_deconvolution"
            and n >= 12
            and raw_amplitude >= 20.0
        ):
            peak_index = int(np.argmin(y_pixel))
            edge_distance = min(peak_index, n - 1 - peak_index)
            edge_limit = max(2, int(np.ceil(n * 0.07)))
            if edge_distance <= edge_limit:
                if peak_index >= n - 1 - edge_limit:
                    away = y_pixel[:max(3, int(n * 0.40))]
                    boundary_side = "right"
                else:
                    away = y_pixel[-max(3, int(n * 0.40)):]
                    boundary_side = "left"
                rise = float(np.median(away) - y_pixel[peak_index])
                if rise >= max(12.0, raw_amplitude * 0.35):
                    return [{
                        "peak_position": round(float(x_values[peak_index]), 3),
                        "peak_unit": "eV",
                        "relative_intensity": 1.0,
                        "prominence": round(
                            min(1.0, rise / max(1e-9, raw_amplitude)),
                            4,
                        ),
                        "detection_confidence": round(
                            min(0.62, 0.42 + 0.20 * curve_confidence),
                            4,
                        ),
                        "confidence_basis": (
                            "deconvolution_visible_endpoint_candidate"
                        ),
                        "peak_kind": "component_endpoint_candidate",
                        "visibility_limited": True,
                        "occluded_side": boundary_side,
                    }]
        # A monotonic/background-only curve has no local maximum.  Never turn
        # its global argmax into a fake peak; this caused baseline component
        # curves in XPS deconvolution to raise IndexError when props was empty.
        return []
    found_prominences = props.get("prominences")
    if found_prominences is None:
        found_prominences = []
    prominence_by_index = {
        int(peak_index): float(prominence)
        for peak_index, prominence in zip(
            indices,
            found_prominences,
        )
    }
    if figure_kind == "xrd_pattern":
        selected_indices = []
        for peak_index in indices:
            peak_index = int(peak_index)
            prominence = prominence_by_index.get(peak_index, 0.0)
            # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # The old 0.015–0.020 "adjacent to a strong reflection" exception
            # let a small baseline shoulder at ~19.3° survive next to the
            # strong ~18.8° reflection.  True nearby shoulders on the XRD
            # validation figure sit above 0.020; keep one stable threshold.
            keep = prominence >= max(0.020, prominence_threshold)
            if keep:
                selected_indices.append(peak_index)
        indices = np.asarray(selected_indices, dtype=int)
    elif figure_kind == "raman_spectrum":
        selected_indices = []
        for peak_index in indices:
            peak_index = int(peak_index)
            prominence = prominence_by_index.get(peak_index, 0.0)
            edge_fraction = min(peak_index, n - 1 - peak_index) / max(1, n - 1)
            if edge_fraction < 0.015 and prominence < 0.08:
                continue
            selected_indices.append(peak_index)
        indices = np.asarray(selected_indices, dtype=int)
    elif figure_kind == "xps_survey":
        selected_indices = []
        for peak_index in indices:
            peak_index = int(peak_index)
            prominence = prominence_by_index.get(peak_index, 0.0)
            edge_fraction = min(peak_index, n - 1 - peak_index) / max(1, n - 1)
            if edge_fraction < 0.01 and prominence < 0.10:
                continue
            selected_indices.append(peak_index)
        indices = np.asarray(selected_indices, dtype=int)
    if len(indices) == 0:
        return []
    ranked = sorted(
        (int(item) for item in indices),
        key=lambda item: float(normalized[item]),
        reverse=True,
    )[:maximum_peaks]
    peaks = []
    for item in sorted(ranked, key=lambda value: x_values[value]):
        prominence = prominence_by_index.get(int(item), 0.0)
        confidence = min(
            0.99,
            0.45 + 0.45 * prominence + 0.10 * curve_confidence,
        )
        peaks.append({
            "peak_position": round(float(x_values[item]), 3),
            "peak_unit": (
                "eV" if technique == "XPS"
                else "degree" if technique == "XRD"
                else "cm^-1" if technique == "Raman"
                else ""
            ),
            "relative_intensity": round(float(normalized[item]), 4),
            "prominence": round(prominence, 4),
            "detection_confidence": round(confidence, 4),
            "confidence_basis": "peak_prominence+trace_heuristic",
        })
    return peaks


# ##20261216 qing.zhou [PROJECT-ONLY]
# Broad, charge-scale-tolerant binding-energy windows for the most common XPS
# survey lines.  These windows are used only to *rank candidate assignments*
# against OCR labels already visible in the figure; they never override the
# measured curve or claim an oxidation state.  Narrow-scan spectra use the
# separate high-resolution rules below.
_XPS_ORBITAL_WINDOWS_EV: dict[tuple[str, str], tuple[float, float]] = {
    ("li", "1s"): (52.0, 60.0),
    ("b", "1s"): (187.0, 197.0),
    ("c", "1s"): (281.0, 292.0),
    ("n", "1s"): (394.0, 406.0),
    ("o", "1s"): (525.0, 537.0),
    ("f", "1s"): (683.0, 695.0),
    ("na", "1s"): (1068.0, 1082.0),
    ("mg", "1s"): (1298.0, 1312.0),
    ("mg", "2p"): (45.0, 56.0),
    ("al", "2p"): (69.0, 79.0),
    ("al", "2s"): (113.0, 123.0),
    ("si", "2p"): (96.0, 107.0),
    ("si", "2s"): (146.0, 158.0),
    ("p", "2p"): (127.0, 139.0),
    ("p", "2s"): (185.0, 196.0),
    ("s", "2p"): (158.0, 171.0),
    ("s", "2s"): (224.0, 234.0),
    ("cl", "2p"): (195.0, 206.0),
    ("k", "2p"): (290.0, 302.0),
    ("ca", "2p"): (343.0, 355.0),
    ("ti", "2p"): (453.0, 468.0),
    ("v", "2p"): (510.0, 527.0),
    ("cr", "2p"): (570.0, 588.0),
    ("mn", "2p"): (636.0, 655.0),
    ("fe", "2p"): (705.0, 728.0),
    ("co", "2p"): (775.0, 798.0),
    ("ni", "2p"): (850.0, 873.0),
    ("cu", "2p"): (928.0, 957.0),
    ("zn", "2p"): (1018.0, 1049.0),
    ("ga", "2p"): (1112.0, 1128.0),
    ("ge", "3d"): (26.0, 36.0),
    ("as", "3d"): (39.0, 48.0),
    ("se", "3d"): (51.0, 60.0),
    ("br", "3d"): (64.0, 76.0),
    ("zr", "3d"): (176.0, 190.0),
    ("nb", "3d"): (200.0, 214.0),
    ("mo", "3d"): (226.0, 237.0),
    ("mo", "3p"): (390.0, 403.0),
    ("ru", "3d"): (278.0, 288.0),
    ("pd", "3d"): (332.0, 344.0),
    ("ag", "3d"): (364.0, 378.0),
    ("cd", "3d"): (402.0, 416.0),
    ("in", "3d"): (441.0, 455.0),
    ("sn", "3d"): (482.0, 500.0),
    ("sb", "3d"): (526.0, 542.0),
    ("te", "3d"): (570.0, 588.0),
    ("ba", "3d"): (776.0, 798.0),
    ("la", "3d"): (830.0, 860.0),
    ("w", "4f"): (30.0, 43.0),
    ("pt", "4f"): (69.0, 80.0),
    ("au", "4f"): (81.0, 92.0),
    ("pb", "4f"): (134.0, 148.0),
    ("bi", "4f"): (154.0, 168.0),
}


def _annotate_xps_survey_peaks(
    peaks: list[dict[str, Any]],
    semantics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Attach OCR-backed orbital candidates to XPS survey peaks."""
    if not peaks:
        return peaks
    labels = [
        _canonicalize_orbital_text(str(value))
        for value in (
            semantics.get("orbital_labels")
            or semantics.get("labels")
            or []
        )
        if _orbital_key(_canonicalize_orbital_text(str(value))) is not None
    ]
    labels = list(dict.fromkeys(labels))
    parsed = [
        (label, _orbital_key(label), _XPS_ORBITAL_WINDOWS_EV.get(_orbital_key(label)))
        for label in labels
    ]
    parsed = [item for item in parsed if item[1] is not None and item[2] is not None]
    if not parsed:
        return peaks
    for peak in peaks:
        try:
            position = float(
                peak.get("binding_energy_eV")
                or peak.get("peak_position")
            )
        except (TypeError, ValueError):
            continue
        matches: list[tuple[float, str, tuple[float, float]]] = []
        for label, _, window in parsed:
            low, high = float(window[0]), float(window[1])
            if low <= position <= high:
                center = (low + high) / 2.0
                half = max(1.0, (high - low) / 2.0)
                proximity = max(0.0, 1.0 - abs(position - center) / half)
                matches.append((proximity, label, (low, high)))
        if not matches:
            continue
        matches.sort(key=lambda item: item[0], reverse=True)
        chosen = matches[:2]
        peak["orbital_candidates"] = [label for _, label, _ in chosen]
        peak["orbital_candidate_basis"] = (
            "candidate by OCR orbital label and broad binding-energy window; "
            "narrow scan required for confirmation"
        )
        base_confidence = float(peak.get("detection_confidence") or 0.0)
        peak["detection_confidence"] = round(
            min(0.99, base_confidence + 0.08 * chosen[0][0]),
            4,
        )
        peak["confidence_basis"] = (
            str(peak.get("confidence_basis") or "peak_prominence+trace_heuristic")
            + "+xps_orbital_window"
        )
    return peaks


def _annotate_cross_curve_peak_overlaps(
    analysis: list[dict[str, Any]],
    technique: str,
) -> list[dict[str, Any]]:
    """给跨曲线近重合峰写入审计字段，不删除、不合并任何曲线峰。

    多曲线谱图里两条样品的同一衍射峰/拉曼峰可能落在相同位置。数据层必须
    保留每条曲线的峰；这里只标注 ``overlapping_curve_indices``，供 overlay
    和复核界面用不同形状/颜色同时展示。容差按物理单位和横轴跨度确定，不读
    文件名或固定坐标。
    """
    items = [item for item in analysis if isinstance(item, dict)]
    positions: list[float] = []
    for item in items:
        for peak in item.get("peaks") or []:
            if not isinstance(peak, dict):
                continue
            try:
                positions.append(float(peak.get("peak_position") or 0.0))
            except (TypeError, ValueError):
                continue
    if len(positions) < 2:
        return analysis
    span = max(positions) - min(positions)
    normalized = str(technique or "").strip().lower()
    if normalized == "xrd":
        tolerance = max(0.08, span * 0.0015)
    elif normalized == "raman":
        tolerance = max(4.0, span * 0.0020)
    elif normalized == "xps":
        tolerance = max(0.12, span * 0.01)
    elif normalized == "ftir":
        tolerance = max(4.0, span * 0.0020)
    elif normalized == "uv-vis":
        tolerance = max(0.02, span * 0.0050)
    else:
        tolerance = max(span * 0.0050, 1e-9)

    overlap_map: dict[tuple[int, int], set[int]] = {}
    for left_index, left in enumerate(items):
        left_curve = int(left.get("curve_index") or 0)
        if left_curve <= 0:
            continue
        for right_index in range(left_index + 1, len(items)):
            right = items[right_index]
            right_curve = int(right.get("curve_index") or 0)
            if right_curve <= 0 or right_curve == left_curve:
                continue
            for left_peak_index, left_peak in enumerate(left.get("peaks") or []):
                if not isinstance(left_peak, dict):
                    continue
                try:
                    left_position = float(left_peak.get("peak_position") or 0.0)
                except (TypeError, ValueError):
                    continue
                for right_peak_index, right_peak in enumerate(right.get("peaks") or []):
                    if not isinstance(right_peak, dict):
                        continue
                    try:
                        right_position = float(right_peak.get("peak_position") or 0.0)
                    except (TypeError, ValueError):
                        continue
                    if abs(left_position - right_position) > tolerance:
                        continue
                    overlap_map.setdefault(
                        (left_curve, left_peak_index), set()
                    ).add(right_curve)
                    overlap_map.setdefault(
                        (right_curve, right_peak_index), set()
                    ).add(left_curve)

    for item in items:
        curve_index = int(item.get("curve_index") or 0)
        overlap_count = 0
        for peak_index, peak in enumerate(item.get("peaks") or []):
            if not isinstance(peak, dict):
                continue
            others = sorted(overlap_map.get((curve_index, peak_index), set()))
            peak["overlapping_curve_indices"] = others
            if others:
                overlap_count += 1
        item["overlap_peak_count"] = overlap_count
        item["overlap_tolerance"] = round(float(tolerance), 6)
    return analysis


def _analyze_spectrum_peaks(
    curves: list[dict[str, Any]],
    semantics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Find figure-specific peaks/bands and retain the structural curve role."""
    # ##20261212 qing.zhou [OFFICIAL-DIFF]
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 官方侧重 extraction；这里按图型做确定性峰分析。峰分数是启发式自检，
    # 不是统计准确率或概率。
    try:
        series_bindings = {
            int(item.get("curve_index") or 0): item
            for item in semantics.get("series_bindings") or []
            if isinstance(item, dict)
        }
        technique = str(semantics.get("technique") or "")
        figure_kind = str(semantics.get("figure_kind") or "")
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # EIS Nyquist 图不是吸收/发射光谱；对它调用 find_peaks 会把半圆弧
        # 误报为“主峰 102.691”之类的光谱峰，因此在入口直接禁用通用寻峰。
        if (
            figure_kind in {"energy_curve", "eis_spectrum"}
            or technique in {"Energy curve", "EIS"}
        ):
            return []
        xps_roles = {
            int(item.get("curve_index") or 0): item
            for item in classify_xps_curve_roles(
                curves,
                figure_kind=figure_kind,
                technique=technique,
            )
            if isinstance(item, dict) and item.get("curve_index")
        }
        peak_unit = (
            str(semantics.get("axis_unit") or "")
            or ("eV" if technique == "XPS" else "")
        )
        indexed_curves = sorted(
            enumerate(curves),
            key=lambda item: float(
                np.median([
                    point[1]
                    for point in (
                        item[1].get("x_real_y_pixel_points")
                        or item[1].get("real_points")
                        or item[1].get("pixel_points")
                        or []
                    )
                    if isinstance(point, (list, tuple)) and len(point) >= 2
                ])
                if (
                    item[1].get("x_real_y_pixel_points")
                    or item[1].get("real_points")
                    or item[1].get("pixel_points")
                ) else float("inf")
            ),
        )
        output = []
        for display_order, (source_index, curve) in enumerate(indexed_curves):
            binding = series_bindings.get(source_index + 1, {})
            semantic_labels = list(semantics.get("series_labels") or [])
            semantic_label = (
                str(semantic_labels[source_index])
                if source_index < len(semantic_labels)
                else ""
            )
            existing_label = str(curve.get("label") or "").strip()
            existing_is_placeholder = bool(
                re.fullmatch(
                    r"(?:curve[_-]?)?\d+(?:\.\d+)?",
                    existing_label,
                )
            )
            role = (
                str(binding.get("series") or "")
                or semantic_label
                or (existing_label if not existing_is_placeholder else "")
            )
            # 在 XPS 中，轨道 OCR 是峰注释而不是曲线名；缓存或旧语义仍可能
            # 带入这种字符串，这里再做一次统一过滤。
            if technique == "XPS" and _is_xps_orbital_text(role):
                role = ""
            role_info = xps_roles.get(source_index + 1)
            characterization_fields: dict[str, Any] = {}
            if role_info:
                characterization_fields = {
                    "characterization_role": role_info.get("role"),
                    "role_label": role_info.get("role_label"),
                    "peak_applicable": bool(role_info.get("peak_applicable", True)),
                }
                if role_info.get("role") == "background":
                    role = "背景/基线"
                elif role_info.get("role") == "sample_spectrum" and not role:
                    role = "样品谱"
            peak_skip = (
                (
                    figure_kind == "xps_deconvolution"
                    and any(token in role for token in ("基线", "辅助线", "辅助曲线"))
                )
                or bool(role_info and not role_info.get("peak_applicable", True))
            )
            points = (
                curve.get("x_real_y_pixel_points")
                or curve.get("real_points")
                or curve.get("pixel_points")
                or []
            )
            values = np.asarray(points, dtype=float)
            curve_confidence = float(curve.get("confidence") or 0.0)
            peaks: list[dict[str, Any]] = []
            if values.ndim == 2 and values.shape[0] >= 8 and not peak_skip:
                values = values[np.argsort(values[:, 0])]
                peaks = _detect_peaks_for_figure(
                    values[:, 0],
                    values[:, 1],
                    technique=technique,
                    figure_kind=figure_kind,
                    curve_confidence=curve_confidence,
                    axis_unit=str(semantics.get("axis_unit") or "") or None,
                )
                for peak in peaks:
                    if peak_unit and not str(peak.get("peak_unit") or "").strip():
                        peak["peak_unit"] = peak_unit
                if figure_kind == "xps_deconvolution":
                    if "拟合组分" in role:
                        peaks = sorted(
                            peaks,
                            key=lambda peak: float(peak.get("relative_intensity") or 0),
                            reverse=True,
                        )[:1]
                    for peak in peaks:
                        peak["curve_role"] = role or "拟合曲线"
                        peak.setdefault("peak_kind", "component_candidate")
                elif figure_kind == "xps_spectrum" and len(peaks) > 1:
                    peaks = _merge_close_xps_peaks(
                        peaks,
                        tolerance_ev=0.8,
                        x_values=values[:, 0],
                        y_pixel=values[:, 1],
                    )
                if technique == "XPS":
                    for peak in peaks:
                        peak["binding_energy_eV"] = peak["peak_position"]
                    if figure_kind == "xps_survey" and peaks:
                        peaks = _annotate_xps_survey_peaks(
                            peaks,
                            semantics,
                        )
                elif technique == "Raman":
                    for peak in peaks:
                        peak["raman_shift_cm1"] = peak["peak_position"]
                if role_info:
                    for peak in peaks:
                        peak.update(characterization_fields)
            label = role or f"curve_{source_index + 1}"
            output.append({
                "series": label,
                "curve_index": source_index + 1,
                "display_order": display_order + 1,
                "curve_confidence": round(curve_confidence, 4),
                "label_confidence": (
                    None
                    if role_info and role_info.get("role") == "background"
                    else binding.get("binding_confidence")
                ),
                "curve_role": role or None,
                **characterization_fields,
                "peaks": peaks,
                "normalization": (
                    "per_curve_band_depth"
                    if figure_kind in _TRANSMITTANCE_FIGURE_KINDS
                    else "per_curve_minmax"
                ),
                "peak_kind": (
                    "absorption_bands"
                    if technique == "FTIR"
                    else "transmittance_minima"
                    if figure_kind == "uv_vis_transmittance"
                    else "reflectance_extrema"
                    if figure_kind == "uv_vis_reflectance"
                    else "optical_feature"
                    if technique == "UV-Vis"
                    else None
                ),
            })
        return _annotate_cross_curve_peak_overlaps(output, technique)
    except Exception as exc:
        return [{
            "error": f"{type(exc).__name__}: {exc}",
        }]


def _merge_close_xps_peaks(
    peaks: list[dict[str, Any]],
    *,
    tolerance_ev: float = 1.5,
    x_values: np.ndarray | None = None,
    y_pixel: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Merge unresolved XPS ripples but preserve peaks with a visible valley.

    ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    旧逻辑只按峰位间距合并：同一曲线内相距小于容差的两个真实尖峰也会被
    强制并成一个宽峰。现在如果有曲线点，先用两峰之间的实际 pixel-y 谷深
    判断：谷深足够则保留两个峰并标记 ``resolved_valley``；只有浅波纹/
    单峰顶部毛刺才合并。缺少曲线点时保持旧的保守合并行为。
    """
    ordered = sorted(
        peaks,
        key=lambda peak: float(peak.get("peak_position") or 0.0),
    )
    curve = np.asarray(x_values, dtype=float) if x_values is not None else None
    y_pixels = np.asarray(y_pixel, dtype=float) if y_pixel is not None else None
    use_curve_shape = bool(
        curve is not None
        and y_pixels is not None
        and curve.ndim == 1
        and y_pixels.ndim == 1
        and len(curve) == len(y_pixels)
        and len(curve) >= 8
    )
    if use_curve_shape:
        order = np.argsort(curve)
        curve = curve[order]
        y_pixels = y_pixels[order]
        intensity = -y_pixels.astype(float)
        intensity_span = max(1e-9, float(np.ptp(intensity)))

        def nearest_index(position: float) -> int:
            return int(np.argmin(np.abs(curve - float(position))))

        def valley_is_resolved(
            left_peak: dict[str, Any],
            right_peak: dict[str, Any],
        ) -> bool:
            left_pos = float(left_peak.get("peak_position") or 0.0)
            right_pos = float(right_peak.get("peak_position") or 0.0)
            left_index = nearest_index(left_pos)
            right_index = nearest_index(right_pos)
            if right_index <= left_index + 1:
                return False
            ridge = min(float(intensity[left_index]), float(intensity[right_index]))
            valley_index = left_index + int(
                np.argmin(intensity[left_index:right_index + 1])
            )
            valley = float(intensity[valley_index])
            depth = max(0.0, ridge - valley)
            pixel_depth = max(
                0.0,
                float(np.max(y_pixels[left_index:right_index + 1]))
                - max(float(y_pixels[left_index]), float(y_pixels[right_index])),
            )
            return bool(
                depth / intensity_span >= 0.05
                and pixel_depth >= 2.0
            )

    resolved_positions: set[float] = set()
    groups: list[list[dict[str, Any]]] = []
    for peak in ordered:
        position = float(peak.get("peak_position") or 0.0)
        close_to_previous = bool(
            groups
            and position - float(
                groups[-1][-1].get("peak_position") or 0.0
            )
            <= tolerance_ev
        )
        if close_to_previous and use_curve_shape:
            resolved = valley_is_resolved(groups[-1][-1], peak)
            if resolved:
                previous_position = float(
                    groups[-1][-1].get("peak_position") or 0.0
                )
                resolved_positions.add(round(previous_position, 6))
                resolved_positions.add(round(position, 6))
                groups.append([peak])
            else:
                groups[-1].append(peak)
        elif close_to_previous:
            groups[-1].append(peak)
        else:
            groups.append([peak])
    merged = []
    for group in groups:
        if len(group) == 1:
            item = dict(group[0])
            position = round(float(item.get("peak_position") or 0.0), 6)
            if position in resolved_positions:
                item["close_peak_resolution"] = "resolved_valley"
            merged.append(item)
            continue
        weights = [
            max(0.0, float(peak.get("relative_intensity") or 0.0))
            for peak in group
        ]
        total_weight = sum(weights) or float(len(group))
        position = sum(
            float(peak.get("peak_position") or 0.0) * weight
            for peak, weight in zip(group, weights)
        ) / total_weight
        representative = dict(
            max(
                group,
                key=lambda peak: float(
                    peak.get("relative_intensity") or 0.0
                ),
            )
        )
        representative["peak_position"] = round(position, 3)
        representative["binding_energy_eV"] = round(position, 3)
        representative["prominence"] = round(
            max(float(peak.get("prominence") or 0.0) for peak in group),
            4,
        )
        representative["detection_confidence"] = round(
            max(
                float(peak.get("detection_confidence") or 0.0)
                for peak in group
            ),
            4,
        )
        representative["merged_local_maxima"] = len(group)
        representative["merged_candidate_positions"] = [
            round(float(peak.get("peak_position") or 0.0), 3)
            for peak in group
        ]
        representative["close_peak_resolution"] = "merged_shallow_envelope"
        merged.append(representative)
    return sorted(
        merged,
        key=lambda peak: float(peak.get("peak_position") or 0.0),
    )


def _summarize_extraction(extraction_path: Path, output_dir: Path, use_postprocess: bool) -> tuple[dict, str]:
    """读取 extraction.json，返回给 Agent 看的精简摘要。"""
    data = json.loads(extraction_path.read_text(encoding="utf-8"))
    source = "matcurvs"

    if use_postprocess:
        try:
            from matcurvs_patch.postprocess import apply, _get_curves, _stats

            data = apply(data)
            source = "matcurvs+postprocess"
        except Exception as exc:  # 后处理失败不影响主结果
            data.setdefault("metadata", {}).setdefault("postprocess", {})["error"] = str(exc)
            from matcurvs_patch.postprocess import _get_curves, _stats  # noqa: F401
    else:
        from matcurvs_patch.postprocess import _get_curves, _stats

    curves = _get_curves(data)
    calibration = data.get("metadata", {}).get("calibration", {})

    def curve_points(curve: Any) -> tuple[list[list[float]], list[list[float]]]:
        pixel: list[list[float]] = []
        real: list[list[float]] = []
        if isinstance(curve, dict):
            for key, target in (("pixel_points", pixel), ("real_points", real)):
                for point in curve.get(key, []) if isinstance(curve.get(key), list) else []:
                    if isinstance(point, dict):
                        x = point.get("x", point.get("pixel_x", point.get("real_x")))
                        y = point.get("y", point.get("pixel_y", point.get("real_y")))
                    elif isinstance(point, (list, tuple)) and len(point) >= 2:
                        x, y = point[0], point[1]
                    else:
                        continue
                    try:
                        target.append([float(x), float(y)])
                    except (TypeError, ValueError):
                        continue
        if not pixel and not real:
            pixel = [[float(x), float(y)] for x, y in _as_xy_safe(curve)]
        return pixel, real

    summary = {
        "n_curves": len(curves),
        "curves": [],
        "calibration": {
            "synthetic_ticks_used": bool(calibration.get("synthetic_ticks_used", False)),
            "ocr_available": calibration.get("ocr_available"),
            "method": calibration.get("method"),
            "calibrated": calibration.get("calibrated"),
            "x_axis_calibrated": calibration.get("x_axis_calibrated"),
            "y_axis_calibrated": calibration.get("y_axis_calibrated"),
            "coordinate_space": calibration.get("coordinate_space"),
            "calibration_confidence": calibration.get(
                "calibration_confidence"
            ),
            "x_quality": calibration.get("x_quality"),
            "y_quality": calibration.get("y_quality"),
        },
        "output_dir": str(output_dir),
        "extraction_file": str(extraction_path),
        "excel_files": [p.name for p in sorted(output_dir.glob("curve_*.xlsx"))][:20],
        "postprocess": data.get("metadata", {}).get("postprocess", {}),
    }
    for curve in curves[:20]:
        pixel_points, real_points = curve_points(curve)
        curve_space = (
            curve.get("coordinate_space")
            if isinstance(curve, dict)
            else None
        ) or calibration.get("coordinate_space") or (
            "real" if real_points else "pixel"
        )
        if curve_space == "real" and not real_points:
            curve_space = "pixel"
        if curve_space == "real":
            material_points = real_points
        elif curve_space == "x_real_y_pixel":
            material_points = [
                [
                    float(real_points[index][0]),
                    float(pixel_points[index][1]),
                ]
                for index in range(min(len(real_points), len(pixel_points)))
            ]
        else:
            material_points = pixel_points
        x_real_y_pixel_points = (
            material_points if curve_space == "x_real_y_pixel" else []
        )
        if curve_space == "x_real_y_pixel":
            real_points = []
        summary["curves"].append(
            {
                **_stats([(point[0], point[1]) for point in material_points]),
                "coordinate_space": curve_space,
                "confidence": curve.get("confidence") if isinstance(curve, dict) else None,
                "label": curve.get("label") if isinstance(curve, dict) else None,
                "pixel_points": pixel_points,
                "real_points": real_points,
                "x_real_y_pixel_points": x_real_y_pixel_points,
            }
        )
    return summary, source


def _as_xy_safe(curve: Any) -> list[tuple[float, float]]:
    try:
        from matcurvs_patch.postprocess import _as_xy

        return _as_xy(curve)
    except Exception:
        return []


def _looks_like_rietveld_refinement(semantics: dict[str, Any]) -> bool:
    """Detect the common Sim/Exp/Difference Rietveld refinement template."""
    texts = [
        str(value)
        for value in (
            list(semantics.get("labels") or [])
            + list(semantics.get("ocr_texts") or [])
        )
    ]
    roles = {
        role
        for role in (_rietveld_role_from_text(text) for text in texts)
        if role is not None
    }
    # "Observed Reflections" is parsed as Reflections, never as Exp, so this
    # avoids treating a generic "observed/similar/difference" chart as
    # Rietveld just because the raw substring happened to appear.
    return {"Sim", "Exp", "Difference"}.issubset(roles)


def _chart_frame(image: np.ndarray) -> tuple[int, int, int, int]:
    """Find the main plot frame; fall back to a conservative inset."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = gray < 100
    column_counts = binary.sum(axis=0)
    row_counts = binary.sum(axis=1)
    strong_columns = np.where(column_counts >= width * 0.65)[0]
    strong_rows = np.where(row_counts >= height * 0.65)[0]
    if len(strong_columns) >= 2 and len(strong_rows) >= 2:
        return (
            int(strong_columns.min()),
            int(strong_rows.min()),
            int(strong_columns.max()),
            int(strong_rows.max()),
        )
    return (
        int(width * 0.1),
        int(height * 0.02),
        int(width * 0.97),
        int(height * 0.86),
    )


def _color_trace(
    image: np.ndarray,
    frame: tuple[int, int, int, int],
    color: str,
    *,
    min_saturation: int = 35,
    hue_range: tuple[int, int] | None = None,
    selection_mode: str = "nearest",
) -> list[list[float]]:
    """Recover one colored curve by taking a per-column median y."""
    x0, y0, x1, y1 = frame
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if hue_range is not None:
        mask = cv2.inRange(
            hsv,
            np.array([
                max(0, int(hue_range[0])),
                max(0, int(min_saturation)),
                20,
            ]),
            np.array([
                min(179, int(hue_range[1])),
                255,
                255,
            ]),
        )
    elif color == "blue":
        mask = cv2.inRange(
            hsv,
            np.array([88, max(0, int(min_saturation)), 20]),
            np.array([150, 255, 255]),
        )
    elif color == "red":
        red_a = cv2.inRange(
            hsv,
            np.array([0, 30, 20]),
            np.array([20, 255, 255]),
        )
        red_b = cv2.inRange(
            hsv,
            np.array([155, 30, 20]),
            np.array([179, 255, 255]),
        )
        mask = cv2.bitwise_or(red_a, red_b)
    elif color == "green":
        mask = cv2.inRange(
            hsv,
            np.array([28, 30, 20]),
            np.array([100, 255, 255]),
        )
    else:
        return []
    margin = 2
    # Only exclude the frame margin. The upper-right legend is already
    # removed below; cutting a fixed top 22% removes the top stacked trace.
    start_y = y0 + margin
    end_y = y1 - margin
    mask[:start_y, :] = 0
    mask[end_y + 1 :, :] = 0
    mask[:, : x0 + margin] = 0
    mask[:, x1 - margin + 1 :] = 0
    # Remove colored legend samples in the upper-right corner.
    legend_y = y0 + int((y1 - y0) * 0.33)
    legend_x = x0 + int((x1 - x0) * 0.40)
    mask[:legend_y, legend_x:] = 0

    points: list[list[float]] = []
    previous_y: float | None = None
    for x in range(x0 + margin, x1 - margin):
        ys = np.where(mask[:, x] > 0)[0]
        if not len(ys):
            continue
        if selection_mode == "peak":
            # XRD sharp peaks are vertical at a single x column; choose the
            # highest coloured pixel to retain the peak apex.
            chosen_y = float(ys.min())
        elif previous_y is None:
            chosen_y = float(np.median(ys))
        else:
            # Vertical legend arrows and dashed peak markers share colour with
            # the spectrum. Follow the mask pixel nearest the previous curve
            # position instead of taking a median over the whole column.
            chosen_y = float(
                ys[np.argmin(np.abs(ys.astype(float) - previous_y))]
            )
        points.append([float(x), chosen_y])
        previous_y = chosen_y
    if len(points) < 12:
        return []
    values = np.asarray(points, dtype=float)
    all_x = np.arange(x0 + margin, x1 - margin, dtype=float)
    all_y = np.interp(all_x, values[:, 0], values[:, 1])
    if len(all_y) >= 9:
        try:
            from scipy.ndimage import median_filter

            all_y = median_filter(all_y, size=7, mode="nearest")
        except Exception:
            pass
    smooth_window = 5 if len(all_y) >= 5 else 1
    if smooth_window > 1:
        # np.convolve(mode="same") zero-pads both ends. That used to create a
        # false half-height dip at the first/last x column even when the curve
        # was flat there. Edge padding preserves the recovered trace endpoint.
        pad = smooth_window // 2
        padded = np.pad(all_y, (pad, pad), mode="edge")
        all_y = np.convolve(
            padded,
            np.ones(smooth_window) / smooth_window,
            mode="valid",
        )
    return [
        [float(x), float(y)]
        for x, y in zip(all_x, all_y)
    ]


# ##20261215 qing.zhou [PROJECT-ONLY]
# Rietveld figures do not use a universal colour convention.  The helpers
# below read the legend text/boxes from OCR, trace each colour family (and
# neutral curves) independently, allow several traces of the same colour, and
# bind the traces back to Sim/Exp/Difference by colour + row order.  This
# replaces the old hard-coded blue/red/green mapping.
_RIETVELD_SIGNAL_ROLES = ("Sim", "Exp", "Difference")
_RIETVELD_COLOR_FAMILIES = (
    "red",
    "orange",
    "yellow",
    "green",
    "cyan",
    "blue",
    "purple",
    "neutral",
)


def _rietveld_role_from_text(text: str) -> str | None:
    """Map OCR legend text to a Rietveld role without guessing from colour."""
    raw = str(text or "").strip()
    if not raw:
        return None
    # Chinese figure labels are common in domestic journals and must not be
    # erased by the ASCII normalisation below.
    if re.search(r"反射|布拉格", raw):
        return "Reflections"
    if re.search(r"差谱|差值|残差", raw):
        return "Difference"
    if re.search(r"模拟|计算|拟合", raw):
        return "Sim"
    if re.search(r"实验|实测|观测", raw):
        return "Exp"
    normalized = re.sub(
        r"[^a-z0-9]+",
        " ",
        raw.lower(),
    ).strip()
    if not normalized:
        return None
    if re.search(r"\b(?:2\s*theta|intensity|degree|degrees|counts)\b", normalized):
        return None
    # Check reflection markers before "observed", otherwise
    # "Observed Reflections" would be misread as the experimental curve.
    if re.search(
        r"\breflections?\b|\bhkl\b|\bbragg\b|\btick\s*marks?\b",
        normalized,
    ):
        return "Reflections"
    if re.search(r"\b(?:difference|diff|residual|residue|delta)\b", normalized):
        return "Difference"
    if re.search(
        r"\b(?:simulated|simulation|sim|calculated|calc|fitted|fit|model|"
        r"ycalc|ycal|icalc|icac)\b",
        normalized,
    ):
        return "Sim"
    if re.search(
        r"\b(?:experimental|experiment|exp|observed|obs|data|yobs|iobs)\b",
        normalized,
    ):
        return "Exp"
    return None


def _detection_box_xyxy(
    item: dict[str, Any],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """把 OCR/图例检测框转换为经过合法性校验的裁剪坐标。

    通用 OCR 模型偶尔会把整张子图或大面积绘图区框成一个“文字框”。这种
    异常框一旦进入文字/图例掩膜，会把真实曲线整片擦除，并让候选融合失去
    前景证据。单个文字或图例框不可能占据图面的大部分面积，因此这里先做
    有限值、退化尺寸和大面积异常框校验，再裁剪到图像边界。
    """
    if width <= 1 or height <= 1:
        return None
    box = item.get("bbox")
    xs: list[float] = []
    ys: list[float] = []
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        if all(
            isinstance(point, (list, tuple)) and len(point) >= 2
            for point in box
        ):
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
        elif all(isinstance(value, (int, float)) for value in box[:4]):
            xs = [float(box[0]), float(box[2])]
            ys = [float(box[1]), float(box[3])]
    if not xs or not ys:
        center_x = item.get("center_x")
        center_y = item.get("center_y")
        box_w = item.get("width")
        box_h = item.get("height")
        if all(
            isinstance(value, (int, float))
            for value in (center_x, center_y, box_w, box_h)
        ) and float(box_w) > 1 and float(box_h) > 1:
            xs = [
                float(center_x) - float(box_w) / 2,
                float(center_x) + float(box_w) / 2,
            ]
            ys = [
                float(center_y) - float(box_h) / 2,
                float(center_y) + float(box_h) / 2,
            ]
    if not xs or not ys:
        return None
    if not all(np.isfinite(value) for value in (*xs, *ys)):
        return None
    raw_x0, raw_x1 = min(xs), max(xs)
    raw_y0, raw_y1 = min(ys), max(ys)
    raw_width = raw_x1 - raw_x0
    raw_height = raw_y1 - raw_y0
    if raw_width <= 1.0 or raw_height <= 1.0:
        return None
    # ##20261218 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 保守地拒绝覆盖超过 35% 图面的框；合法标题通常只占很窄的长条，不会
    # 同时在宽、高两个方向覆盖大块绘图区。阈值与具体图片尺寸/文件名无关。
    if raw_width * raw_height > 0.35 * float(width * height):
        return None
    if raw_width > 0.90 * width and raw_height > 0.30 * height:
        return None
    clipped_x0 = max(0.0, min(float(width - 1), raw_x0))
    clipped_y0 = max(0.0, min(float(height - 1), raw_y0))
    clipped_x1 = max(0.0, min(float(width - 1), raw_x1))
    clipped_y1 = max(0.0, min(float(height - 1), raw_y1))
    if clipped_x1 - clipped_x0 <= 1.0 or clipped_y1 - clipped_y0 <= 1.0:
        return None
    x0 = int(round(clipped_x0))
    y0 = int(round(clipped_y0))
    x1 = max(x0 + 1, int(round(clipped_x1)))
    y1 = max(y0 + 1, int(round(clipped_y1)))
    return x0, y0, x1, y1


def _curve_color_family(color_class: str | None) -> str:
    value = str(color_class or "unknown").lower()
    if value in {"black", "gray"}:
        return "neutral"
    if value in _RIETVELD_COLOR_FAMILIES:
        return value
    return "unknown"


def _legend_swatch_bgr(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[float, float, float] | None:
    """Sample the dominant legend line colour next to an OCR text box.

    ##20261215 qing.zhou [PROJECT-ONLY]
    A legend swatch is only a *colour prototype*, not a global role mapping.
    The old implementation took the median of every non-white pixel in the
    crop.  A one-pixel dashed red sample plus JPEG halo then became a neutral
    median, which made Exp indistinguishable from black text.  Prefer the
    dominant chromatic class first and use a neutral median only when the
    swatch itself is genuinely black/grey.
    """
    if image is None:
        return None
    height, width = image.shape[:2]
    x0, y0, x1, y1 = bbox
    patches = [
        image[
            max(0, y0 - 4):min(height, y1 + 5),
            max(0, x0 - 42):max(0, x0 - 2),
        ],
        image[
            max(0, y0 - 4):min(height, y1 + 5),
            min(width, x1 + 2):min(width, x1 + 42),
        ],
    ]
    for patch in patches:
        if patch is None or patch.size == 0:
            continue
        pixels = patch.reshape(-1, 3).astype(float)
        non_white = pixels[pixels.min(axis=1) < 242]
        if not len(non_white):
            continue
        chroma = non_white.max(axis=1) - non_white.min(axis=1)
        chromatic = non_white[chroma >= 18]
        if len(chromatic) >= 2:
            class_counts: dict[str, list[np.ndarray]] = {}
            for pixel in chromatic:
                color_class = _color_class_from_bgr(
                    tuple(float(value) for value in pixel)
                )
                if color_class in {"black", "gray", "light", "unknown"}:
                    continue
                class_counts.setdefault(color_class, []).append(pixel)
            if class_counts:
                # Prefer the class with the most support, then the brighter/
                # more saturated group when two classes are similarly small.
                best_pixels = max(
                    class_counts.values(),
                    key=lambda values: (
                        len(values),
                        float(np.mean([np.ptp(item) for item in values])),
                    ),
                )
                return tuple(
                    float(value)
                    for value in np.median(np.asarray(best_pixels), axis=0)
                )
        dark = non_white[non_white.mean(axis=1) < 190]
        if len(dark) >= 2:
            return tuple(float(value) for value in np.median(dark, axis=0))
    return None


def _mask_box(
    mask: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    padding: int = 0,
) -> None:
    height, width = mask.shape[:2]
    x0, y0, x1, y1 = box
    mask[
        max(0, y0 - padding):min(height, y1 + padding + 1),
        max(0, x0 - padding):min(width, x1 + padding + 1),
    ] = 0


def _mask_ocr_and_legend_regions(
    mask: np.ndarray,
    semantics: dict[str, Any],
    image: np.ndarray | None = None,
) -> None:
    """Remove OCR text and legend swatches from a candidate curve mask."""
    height, width = mask.shape[:2]
    detections = list(semantics.get("text_detections") or [])
    if not detections:
        detections = list(semantics.get("phase_legend") or [])
    for item in detections:
        if not isinstance(item, dict):
            continue
        box = _detection_box_xyxy(item, width, height)
        if box is None:
            continue
        _mask_box(mask, box, padding=4)
        raw_text = str(
            item.get("cleaned_text")
            or item.get("raw_text")
            or item.get("text")
            or ""
        )
        role = _rietveld_role_from_text(raw_text)
        swatch = _legend_swatch_bgr(image, box) if image is not None else None
        swatch_family = _curve_color_family(
            _color_class_from_bgr(swatch) if swatch is not None else None
        )
        if (
            role is not None
            or swatch_family not in {"unknown", "neutral"}
            or item.get("color_class") in {
                "red", "orange", "yellow", "green", "cyan", "blue", "purple"
            }
        ):
            x0, y0, x1, y1 = box
            # The line sample is normally to the left of the label. Masking
            # this strip prevents the legend sample itself becoming a curve.
            _mask_box(
                mask,
                (max(0, x0 - 44), y0 - 3, min(width - 1, x1 + 4), y1 + 3),
            )


def _color_family_mask(image: np.ndarray, family: str) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    if family == "neutral":
        selected = (saturation < 32) & (value >= 20) & (value < 225)
        return selected.astype(np.uint8) * 255
    selected = (saturation >= 25) & (value >= 25)
    ranges = {
        "red": ((hue <= 10) | (hue >= 170)),
        "orange": (hue >= 11) & (hue <= 24),
        "yellow": (hue >= 25) & (hue <= 37),
        "green": (hue >= 38) & (hue <= 87),
        "cyan": (hue >= 88) & (hue <= 104),
        "blue": (hue >= 105) & (hue <= 139),
        "purple": (hue >= 140) & (hue <= 169),
    }
    selected = selected & ranges.get(family, np.zeros_like(selected))
    return selected.astype(np.uint8) * 255


def _opponent_color_mask(
    image: np.ndarray,
    prototype_vector: np.ndarray | list[float] | None,
    *,
    min_chroma: float = 10.0,
    min_dot: float = 0.95,
) -> np.ndarray:
    """Return pixels whose brightness-invariant colour direction matches a swatch.

    ##20261215 qing.zhou [PROJECT-ONLY]
    Rietveld/JPEG plots often contain anti-aliased or slightly shifted hues:
    a nominal ``blue`` legend may be blue-purple in the rendered curve. Exact
    RGB or fixed HSV bins split one line into fragments. Comparing normalized
    opponent vectors keeps the colour direction while ignoring brightness.
    """
    if prototype_vector is None:
        return np.zeros(image.shape[:2], dtype=np.uint8)
    prototype = np.asarray(prototype_vector, dtype=float)
    norm = float(np.linalg.norm(prototype))
    if norm <= 1e-9:
        return np.zeros(image.shape[:2], dtype=np.uint8)
    prototype = prototype / norm
    pixels = image.astype(float)
    blue = pixels[:, :, 0]
    green = pixels[:, :, 1]
    red = pixels[:, :, 2]
    chroma = pixels.max(axis=2) - pixels.min(axis=2)
    vectors = np.stack(
        [red - green, blue - green, red - blue],
        axis=-1,
    )
    vector_norm = np.linalg.norm(vectors, axis=-1)
    dot = np.einsum("ijk,k->ij", vectors, prototype) / np.maximum(
        vector_norm,
        1e-9,
    )
    selected = (
        (chroma >= float(min_chroma))
        & (pixels.min(axis=2) < 240.0)
        # Pure saturated plot colours (for example RGB 255,0,0 or 0,180,0)
        # legitimately have a zero channel.  Requiring min>=15 erased those
        # curves completely.  Chroma/vector_norm already reject black, grey
        # and near-black text, so a zero channel must remain valid here.
        & (vector_norm >= 12.0)
        & (dot >= float(min_dot))
    )
    return selected.astype(np.uint8) * 255


def _opponent_color_vector(
    bgr: tuple[float, float, float] | list[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Return a brightness-invariant opponent-colour unit vector.

    BGR ``[b, g, r]`` becomes ``[r-g, b-g, r-b]``.  Normalising this vector
    allows a red dashed line, a JPEG-blurred blue/purple line and the legend
    swatch to be compared by colour direction rather than exact RGB value.
    """
    if bgr is None or len(bgr) < 3:
        return None
    blue, green, red = (float(value) for value in bgr[:3])
    chroma = max(red, green, blue) - min(red, green, blue)
    if chroma < 8.0:
        return None
    vector = np.asarray(
        [red - green, blue - green, red - blue],
        dtype=float,
    )
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        return None
    return vector / norm


def _canonical_color_bgr(color_class: str | None) -> tuple[float, float, float] | None:
    return {
        "red": (40.0, 40.0, 220.0),
        "orange": (30.0, 140.0, 240.0),
        "yellow": (20.0, 220.0, 230.0),
        "green": (40.0, 185.0, 45.0),
        "cyan": (210.0, 200.0, 20.0),
        "blue": (210.0, 45.0, 45.0),
        "purple": (210.0, 45.0, 145.0),
    }.get(str(color_class or "").lower())


def _group_rietveld_signal_roles(
    signal_roles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group roles that share a legend colour while preserving every role."""
    groups: list[dict[str, Any]] = []
    for role in signal_roles:
        color_bgr = role.get("color_bgr")
        if color_bgr is None:
            color_bgr = _canonical_color_bgr(role.get("color_class"))
        color_class = (
            role.get("color_class")
            if str(role.get("color_class") or "unknown").lower() not in {
                "", "unknown", "light",
            }
            else _color_class_from_bgr(color_bgr)
        )
        family = _curve_color_family(color_class)
        vector = _opponent_color_vector(color_bgr)
        if family == "neutral" or vector is None:
            family = "neutral" if family == "neutral" else "unknown"
            vector = None

        target = None
        for group in groups:
            if group["family"] == "neutral" and family == "neutral":
                target = group
                break
            if (
                group.get("vector") is not None
                and vector is not None
                and float(np.dot(group["vector"], vector)) >= 0.985
            ):
                target = group
                break
        if target is None:
            target = {
                "group_id": f"color_group_{len(groups) + 1}",
                "vector": None,
                "roles": [],
                "vectors": [],
                "color_samples": [],
                "family": family,
                "color_class": color_class,
                "color_bgr": color_bgr,
            }
            groups.append(target)
        target["roles"].append(role)
        if vector is not None:
            target["vectors"].append(vector)
        if color_bgr is not None:
            target["color_samples"].append(np.asarray(color_bgr, dtype=float))
        if len(target["roles"]) == 1:
            target["color_class"] = color_class
            target["color_bgr"] = color_bgr
    for group in groups:
        vectors = group.pop("vectors", [])
        if vectors:
            mean_vector = np.mean(np.asarray(vectors), axis=0)
            norm = float(np.linalg.norm(mean_vector))
            group["vector"] = (
                mean_vector / norm if norm > 1e-9 else None
            )
        else:
            group["vector"] = None
        samples = group.pop("color_samples", [])
        if samples:
            group["color_bgr"] = tuple(
                float(value)
                for value in np.median(np.asarray(samples), axis=0)
            )
        group["expected_count"] = len(group["roles"])
        group["eligible_roles"] = [
            str(role.get("role")) for role in group["roles"]
        ]
    return groups


def _curve_cluster_values(ys: np.ndarray, *, gap: int = 5) -> list[float]:
    """Compress one column of coloured pixels into vertical run positions."""
    if not len(ys):
        return []
    ordered = np.sort(np.asarray(ys, dtype=float))
    groups = np.split(ordered, np.where(np.diff(ordered) > gap)[0] + 1)
    values: list[float] = []
    for group in groups:
        if not len(group):
            continue
        # A sharp XRD peak is a vertical run at one x column. Using the upper
        # edge retains its apex; ordinary 1-3 px lines use their centre.
        if len(group) >= 4 and float(group[-1] - group[0]) >= 4.0:
            values.append(float(group[0]))
        else:
            values.append(float(np.mean(group)))
    return values


def _smooth_curve_y(values: np.ndarray, *, window: int = 3) -> np.ndarray:
    """Smooth a trace without zero-padding or moving its endpoints."""
    window = max(1, int(window))
    if len(values) < window or window == 1:
        return values.astype(float)
    # Keep the window small so narrow Rietveld XRD peaks are retained.
    pad = window // 2
    padded = np.pad(values.astype(float), (pad, pad), mode="edge")
    smoothed = np.convolve(
        padded,
        np.ones(window) / float(window),
        mode="valid",
    )
    return smoothed[: len(values)]


def _mask_rietveld_legend_regions(
    mask: np.ndarray,
    frame: tuple[int, int, int, int],
    signal_roles: list[dict[str, Any]],
) -> None:
    """Mask only plausible in-plot legend text and swatch samples."""
    x0, y0, x1, y1 = frame
    plot_width = max(1, x1 - x0)
    plot_height = max(1, y1 - y0)
    for role in signal_roles:
        box = role.get("bbox")
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        bx0, by0, bx1, by1 = (int(value) for value in box[:4])
        box_width = max(0, bx1 - bx0)
        box_height = max(0, by1 - by0)
        if box_height > plot_height * 0.24 or box_width > plot_width * 0.70:
            continue
        if not (y0 <= by0 <= y1 - plot_height * 0.20):
            continue
        _mask_box(
            mask,
            (
                max(x0, bx0 - 58),
                max(y0, by0 - 6),
                min(x1, bx1 + 6),
                min(y1, by1 + 6),
            ),
        )


def _column_trace_clusters(
    mask: np.ndarray,
    frame: tuple[int, int, int, int],
    *,
    gap: int = 3,
) -> list[tuple[int, list[float]]]:
    """Return one or more vertical curve clusters for every active x column."""
    x0, y0, x1, y1 = frame
    rows: list[tuple[int, list[float]]] = []
    top = max(0, y0 + 3)
    bottom = min(mask.shape[0], max(top + 1, y1 - 2))
    for x in range(max(0, x0 + 3), min(mask.shape[1], x1 - 2)):
        ys = np.flatnonzero(mask[top:bottom, x]) + top
        if not len(ys):
            continue
        groups = np.split(ys, np.where(np.diff(ys) > gap)[0] + 1)
        values: list[float] = []
        for group in groups:
            if not len(group):
                continue
            if len(group) >= 4 and float(group[-1] - group[0]) >= 4.0:
                # A sharp vertical XRD peak is one run; retain its apex.
                values.append(float(group[0]))
            else:
                values.append(float(np.mean(group)))
        if values:
            rows.append((int(x), values))
    return rows


def _trace_mask_tracks(
    image: np.ndarray,
    mask: np.ndarray,
    frame: tuple[int, int, int, int],
    *,
    family: str,
    expected_count: int = 1,
    max_tracks: int = 4,
    color_group_id: str | None = None,
    connection_model: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Trace one or more curves in a colour mask without fixed colour rules.

    ##20261215 qing.zhou [PROJECT-ONLY]
    Connected components were too fragile for Rietveld plots: dashed Exp
    traces and JPEG-thinned lines broke into fragments, while two curves of
    the same colour were sometimes merged.  The tracer now works column by
    column, links vertical clusters with a bounded velocity prediction, and
    bridges short horizontal gaps.  It keeps sharp upward XRD peaks and can
    recover multiple vertically separated traces from one colour group.
    """
    x0, y0, x1, y1 = frame
    image_height, image_width = image.shape[:2]
    plot_width = max(1, x1 - x0)
    plot_height = max(1, y1 - y0)
    inner = mask.copy()
    inner[: y0 + 3, :] = 0
    inner[y1 - 2:, :] = 0
    inner[:, : x0 + 3] = 0
    inner[:, x1 - 2:] = 0
    # Neutral grid rules are not curves. A real spectrum is not a straight
    # full-width line on the same pixel row across most of the plot.
    if family == "neutral":
        interior = inner[y0 + 3:y1 - 2, x0 + 3:x1 - 2]
        if interior.size:
            row_counts = (interior > 0).sum(axis=1)
            bad_rows = np.where(row_counts >= plot_width * 0.70)[0]
            for row in bad_rows:
                absolute_y = y0 + 3 + int(row)
                selected = inner[absolute_y, x0 + 3:x1 - 2] > 0
                if not np.any(selected):
                    continue
                pixels = image[absolute_y, x0 + 3:x1 - 2][selected]
                # Light grey full-width rules are grid lines. A dark flat
                # spectrum can also span the plot and must not be erased.
                if float(np.median(pixels)) >= 155.0:
                    inner[absolute_y, x0 + 3:x1 - 2] = 0
    rows = _column_trace_clusters(inner, frame, gap=3)
    if not rows:
        return []

    # Dashed lines can have relatively wide gaps. A 9% plot-width bridge is
    # conservative enough to avoid jumping between stacked subpanels.
    max_gap = max(12, int(plot_width * 0.09))
    max_jump = max(18.0, plot_height * 0.16)
    peak_jump = max(36.0, plot_height * 0.28)
    requested = max(1, int(expected_count or 1))
    # ##20261221 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # OCR 已明确每个颜色组对应几条角色时，轨迹容量必须服从这个身份契约。
    # 旧逻辑固定多开一条 provisional branch，会把 XRD 陡峰同列拆出的
    # baseline/apex 像素簇当成“第二条同色曲线”，随后抢走真正后续峰段，
    # 造成 Sim/Exp/Difference 在峰重合处断线或串线。
    capacity = min(max_tracks, requested)
    # 当图例明确该颜色只有一条曲线时，不存在同色身份歧义；允许轨迹跨过
    # 陡峭峰起落及虚线段。多条同色曲线时仍使用保守阈值，避免互串。
    single_role_group = requested == 1

    active: list[dict[str, Any]] = []
    finished: list[dict[str, Any]] = []
    assignment_methods: dict[str, int] = {}
    connection_model_used = False
    shared_assignment_used = False
    for column_x, clusters in rows:
        kept_active: list[dict[str, Any]] = []
        for track in active:
            if column_x - int(track["last_x"]) > max_gap:
                finished.append(track)
            else:
                kept_active.append(track)
        active = kept_active

        # P1: globally match this column's clusters to active identities with
        # an explicit unmatched cost.  Greedy nearest-neighbour pairing swaps
        # identities at crossings because the first track consumes a shared
        # cluster before the second track's velocity prediction is considered.
        candidate_labs = sample_cluster_labs(image, inner, column_x, clusters)
        assignment = assign_clusters_to_tracks(
            active,
            clusters,
            column_x=int(column_x),
            plot_width=plot_width,
            plot_height=plot_height,
            max_jump=max_jump,
            peak_jump=peak_jump,
            single_role_group=single_role_group,
            candidate_labs=candidate_labs,
            model=connection_model,
        )
        assignment_method = str(assignment.get("method") or "none")
        if assignment_method != "none":
            assignment_methods[assignment_method] = (
                assignment_methods.get(assignment_method, 0) + 1
            )
            connection_model_used = connection_model_used or bool(
                assignment.get("model_used")
            )
            shared_assignment_used = shared_assignment_used or bool(
                assignment.get("shared")
            )

        used_clusters: set[int] = set()
        shared_clusters = {
            int(cluster_index)
            for _, cluster_index in assignment.get("shared") or []
        }
        for track_index, cluster_index in assignment.get("assignments") or []:
            if not (0 <= track_index < len(active)):
                continue
            used_clusters.add(int(cluster_index))
            track = active[track_index]
            candidate_y = float(clusters[cluster_index])
            gap = max(1, column_x - int(track["last_x"]))
            instant_velocity = (candidate_y - float(track["last_y"])) / gap
            velocity = 0.55 * float(track["velocity"]) + 0.45 * instant_velocity
            track["velocity"] = float(np.clip(velocity, -peak_jump, peak_jump))
            track["last_x"] = int(column_x)
            track["last_y"] = candidate_y
            track["points"].append([float(column_x), candidate_y])
            track["shared_columns"] = 0
            if (
                not assignment.get("ambiguous_overlap")
                and int(cluster_index) not in shared_clusters
                and cluster_index < len(candidate_labs)
            ):
                new_lab = candidate_labs[cluster_index]
                if new_lab is not None:
                    old_lab = track.get("color_lab")
                    if isinstance(old_lab, (list, tuple)) and len(old_lab) >= 3:
                        track["color_lab"] = [
                            round(0.78 * float(old_lab[item]) + 0.22 * float(new_lab[item]), 3)
                            for item in range(3)
                        ]
                    else:
                        track["color_lab"] = [round(float(value), 3) for value in new_lab]

        # P1: at a crossing, two identities can share one merged vertical
        # cluster.  Keep each identity's pre-crossing velocity and only share
        # position; when two clusters reappear the global matcher separates
        # them again without spawning a third curve.
        for track_index, cluster_index in assignment.get("shared") or []:
            if not (0 <= track_index < len(active)):
                continue
            used_clusters.add(int(cluster_index))
            track = active[track_index]
            candidate_y = float(clusters[cluster_index])
            track["last_x"] = int(column_x)
            track["last_y"] = candidate_y
            track["points"].append([float(column_x), candidate_y])
            track["shared_columns"] = int(track.get("shared_columns") or 0) + 1

        # Start a new provisional track only when capacity remains and the
        # cluster is not a duplicate sample of an already matched same-colour
        # curve. Later span/coverage filters remove isolated text fragments.
        if len(active) < capacity:
            for cluster_index, candidate_y in enumerate(clusters):
                if cluster_index in used_clusters or len(active) >= capacity:
                    continue
                duplicate = any(
                    abs(float(candidate_y) - float(track["last_y"]))
                    <= max(4.0, plot_height * 0.018)
                    and column_x - int(track["last_x"]) <= 2
                    for track in active
                )
                if duplicate:
                    continue
                active.append({
                    "points": [[float(column_x), float(candidate_y)]],
                    "last_x": int(column_x),
                    "last_y": float(candidate_y),
                    "velocity": 0.0,
                    "shared_columns": 0,
                    "color_lab": (
                        candidate_labs[cluster_index]
                        if cluster_index < len(candidate_labs)
                        else None
                    ),
                })
    finished.extend(active)

    min_span = max(24.0, plot_width * 0.25)
    min_observations = max(10, int(plot_width * 0.08))
    min_fragment_observations = max(4, int(plot_width * 0.025))
    min_fragment_span = max(10.0, plot_width * 0.045)
    raw_tracks: list[dict[str, Any]] = []
    for trace in finished:
        points = np.asarray(trace.get("points") or [], dtype=float)
        # Fragments are retained at a lower threshold here so that two pieces
        # of one curve split by a long legend/text occlusion can be rejoined
        # below.  The final curve-level completeness gates are applied after
        # occlusion bridging and identity repair.
        if len(points) < min_fragment_observations:
            continue
        order = np.argsort(points[:, 0])
        points = points[order]
        unique_x, unique_indices = np.unique(points[:, 0], return_index=True)
        points = points[unique_indices]
        recovered, endpoint_audit = recover_curve_endpoints(
            image,
            inner,
            frame,
            points,
        )
        points = np.asarray(recovered, dtype=float)
        x_span = float(np.ptp(points[:, 0]))
        if x_span < min_fragment_span:
            continue
        coverage = float(len(points) / max(1.0, x_span + 1.0))
        if coverage < 0.08:
            continue
        all_x = np.arange(
            float(points[0, 0]),
            float(points[-1, 0]) + 1.0,
            1.0,
        )
        all_y = np.interp(all_x, points[:, 0], points[:, 1])
        all_y = _smooth_curve_y(all_y, window=3)
        sampled_bgr: list[np.ndarray] = []
        for px, py in zip(all_x, all_y):
            ix = int(max(0, min(image_width - 1, round(float(px)))))
            iy = int(max(0, min(image_height - 1, round(float(py)))))
            # Sample the pixels that actually matched this colour group.  The
            # old code took every dark pixel in the 3x3 neighbourhood, so a
            # black gridline or overlapping curve turned a red trace into
            # "gray"/"light" in provenance.  Try a 3x3 then 5x5 mask patch for
            # anti-aliased or slightly smoothed traces.
            for radius in (1, 2):
                y_start = max(0, iy - radius)
                y_end = min(image_height, iy + radius + 1)
                x_start = max(0, ix - radius)
                x_end = min(image_width, ix + radius + 1)
                patch = image[y_start:y_end, x_start:x_end]
                mask_patch = mask[y_start:y_end, x_start:x_end] > 0
                if patch.size and mask_patch.any():
                    matched = patch[mask_patch]
                    sampled_bgr.append(np.median(matched.astype(float), axis=0))
                    break
        color_bgr = (
            tuple(float(v) for v in np.median(np.asarray(sampled_bgr), axis=0))
            if sampled_bgr else None
        )
        raw_tracks.append({
            "pixel_points": [
                [float(xv), float(yv)]
                for xv, yv in zip(all_x, all_y)
            ],
            "coordinate_space": "pixel",
            "confidence": 0.88 if coverage >= 0.45 else 0.74,
            "color_family": family,
            "color_class": (
                _color_class_from_bgr(color_bgr) if color_bgr is not None else "unknown"
            ),
            "color_bgr": color_bgr,
            "median_y": float(np.median(all_y)),
            "x_span_px": x_span,
            "observations": int(len(points)),
            "data_coverage": round(coverage, 4),
            "track_method": "opponent_colour_column_tracking",
            "tracking_assignment": {
                "schema_version": "matcurvs/track-assignment/v1",
                "method": (
                    max(
                        assignment_methods,
                        key=lambda name: (assignment_methods[name], name),
                    )
                    if assignment_methods
                    else "none"
                ),
                "assignment_methods_seen": dict(sorted(assignment_methods.items())),
                "shared_assignment_used": shared_assignment_used,
                "connection_model_used": connection_model_used,
                **(
                    {"ablation_path": "greedy_cluster_assignment"}
                    if assignment_methods
                    and set(assignment_methods) == {"greedy_cluster_assignment"}
                    else {}
                ),
            },
            "endpoint_recovery": endpoint_audit,
        })

    # P0/P1 next layer: long occlusions can split a single trace into two
    # fragments, and a tangent/crossing can swap the two post-overlap tails.
    # Both repairs use only geometry/continuity and record explicit audits.
    raw_tracks = merge_occluded_track_segments(
        raw_tracks,
        frame=frame,
        max_gap_px=max(12, int(round(plot_width * 0.16))),
    )
    raw_tracks = resolve_tangent_identity_switches(raw_tracks, frame=frame)
    refreshed_tracks: list[dict[str, Any]] = []
    for track in raw_tracks:
        points = np.asarray(track.get("pixel_points") or [], dtype=float)
        if points.ndim != 2 or len(points) < 3:
            continue
        points = points[np.argsort(points[:, 0], kind="stable")]
        _, unique_indices = np.unique(points[:, 0], return_index=True)
        points = points[np.sort(unique_indices)]
        x_span = float(np.ptp(points[:, 0]))
        observations = int(track.get("observations") or len(points))
        coverage = float(observations / max(1.0, x_span + 1.0))
        if x_span < min_span or observations < min_observations or coverage < 0.14:
            continue
        track["pixel_points"] = [
            [float(xv), float(yv)]
            for xv, yv in points
        ]
        track["x_span_px"] = x_span
        track["median_y"] = float(np.median(points[:, 1]))
        track["observations"] = observations
        track["data_coverage"] = round(coverage, 4)
        assignment_audit = dict(track.get("tracking_assignment") or {})
        assignment_audit["tangent_identity_repairs"] = len(
            track.get("tangent_identity_repairs") or []
        )
        track["tracking_assignment"] = assignment_audit
        refreshed_tracks.append(track)
    raw_tracks = refreshed_tracks

    # Merge duplicate provisional tracks that converged on the same curve.
    # Comparing only median_y is unsafe for same-colour Rietveld traces: two
    # genuine Sim/Exp lines can share a similar median height yet have very
    # different profiles.  Only merge tracks whose x-aligned y values actually
    # overlap closely across a substantial common span.
    def _same_trace(first: dict[str, Any], second: dict[str, Any]) -> bool:
        first_points = np.asarray(first.get("pixel_points") or [], dtype=float)
        second_points = np.asarray(second.get("pixel_points") or [], dtype=float)
        if len(first_points) < 3 or len(second_points) < 3:
            return False
        left = max(float(first_points[:, 0].min()), float(second_points[:, 0].min()))
        right = min(float(first_points[:, 0].max()), float(second_points[:, 0].max()))
        overlap = right - left
        if overlap < max(8.0, plot_width * 0.08):
            return False
        minimum_span = max(1.0, min(
            float(np.ptp(first_points[:, 0])),
            float(np.ptp(second_points[:, 0])),
        ))
        if overlap / minimum_span < 0.45:
            return False
        common_x = np.linspace(left, right, num=min(96, max(12, int(overlap))))
        first_y = np.interp(common_x, first_points[:, 0], first_points[:, 1])
        second_y = np.interp(common_x, second_points[:, 0], second_points[:, 1])
        median_delta = float(np.median(np.abs(first_y - second_y)))
        return median_delta <= max(2.5, plot_height * 0.008)

    raw_tracks.sort(key=lambda item: (item["x_span_px"], item["observations"]), reverse=True)
    deduped: list[dict[str, Any]] = []
    for track in raw_tracks:
        if any(_same_trace(track, existing) for existing in deduped):
            continue
        deduped.append(track)
    deduped.sort(key=lambda item: float(item["median_y"]))
    for index, track in enumerate(deduped, start=1):
        track["label"] = f"curve_{index}"
        track["dedupe_method"] = "x_aligned_curve_similarity"
        if color_group_id:
            track["color_group_id"] = color_group_id
    return deduped[:max_tracks]


def _rietveld_role_entries(
    semantics: dict[str, Any],
    image: np.ndarray,
) -> list[dict[str, Any]]:
    """Read Sim/Exp/Difference/Observed-Reflections labels from OCR boxes."""
    height, width = image.shape[:2]
    detections = list(semantics.get("text_detections") or [])
    if not detections:
        detections = list(semantics.get("phase_legend") or [])
    rows: list[dict[str, Any]] = []
    for item in detections:
        if not isinstance(item, dict):
            continue
        text = str(
            item.get("cleaned_text")
            or item.get("raw_text")
            or item.get("text")
            or ""
        ).strip()
        box = _detection_box_xyxy(item, width, height)
        if not text or box is None:
            continue
        # A figure caption can mention "simulated, experimental and
        # difference" in one sentence.  It is not a legend entry and must not
        # override the real OCR legend with a higher text confidence.
        if len(text) > 44 or (len(text) > 24 and re.search(r"[.;；。]", text)):
            continue
        rows.append({
            "text": text,
            "bbox": box,
            "center_y": float((box[1] + box[3]) / 2.0),
            "center_x": float((box[0] + box[2]) / 2.0),
            "ocr_score": float(item.get("ocr_score") or item.get("confidence") or 0.0),
            "color_class": item.get("color_class"),
        })
    # OCR may split "Observed Reflections" into two boxes. Join only that
    # specific pair on the same row; do not merge independent legend rows.
    reflection_rows = [
        row for row in rows
        if re.search(r"\breflections?\b|\bbragg\b", row["text"], re.IGNORECASE)
    ]
    consumed: set[int] = set()
    combined_rows = list(rows)
    for row in reflection_rows:
        for index, other in enumerate(rows):
            if other is row or index in consumed:
                continue
            if abs(other["center_y"] - row["center_y"]) > max(8.0, height * 0.025):
                continue
            if abs(other["center_x"] - row["center_x"]) > max(80.0, width * 0.18):
                continue
            if re.search(
                r"\b(?:observed|calculated|calc|bragg)\b",
                other["text"],
                re.IGNORECASE,
            ):
                x0 = min(row["bbox"][0], other["bbox"][0])
                y0 = min(row["bbox"][1], other["bbox"][1])
                x1 = max(row["bbox"][2], other["bbox"][2])
                y1 = max(row["bbox"][3], other["bbox"][3])
                row["text"] = f"{other['text']} {row['text']}"
                row["bbox"] = (x0, y0, x1, y1)
                row["center_x"] = (x0 + x1) / 2.0
                row["center_y"] = (y0 + y1) / 2.0
                row["ocr_score"] = min(row["ocr_score"], other["ocr_score"])
                consumed.add(index)
                break
    combined_rows = [
        row for index, row in enumerate(combined_rows)
        if index not in consumed
    ]
    entries: dict[str, dict[str, Any]] = {}
    for row in sorted(combined_rows, key=lambda item: (item["center_y"], item["center_x"])):
        role = _rietveld_role_from_text(row["text"])
        if role is None:
            continue
        swatch = _legend_swatch_bgr(image, row["bbox"])
        swatch_class = _curve_color_family(
            _color_class_from_bgr(swatch) if swatch is not None else None
        )
        color_class = swatch_class
        if color_class == "unknown":
            # OCR top/right legend detections may carry a precomputed colour.
            color_class = _curve_color_family(row.get("color_class"))
        candidate = {
            **row,
            "role": role,
            "color_bgr": swatch,
            "color_class": color_class,
        }
        existing = entries.get(role)
        candidate_known_color = candidate["color_class"] not in {
            None, "", "unknown",
        }
        existing_known_color = bool(existing) and (
            existing.get("color_class") not in {None, "", "unknown"}
        )
        if existing is None or (
            candidate_known_color,
            candidate["ocr_score"],
        ) > (
            existing_known_color,
            existing["ocr_score"],
        ):
            entries[role] = candidate
    return sorted(
        entries.values(),
        key=lambda item: (
            _RIETVELD_SIGNAL_ROLES.index(item["role"])
            if item["role"] in _RIETVELD_SIGNAL_ROLES
            else 99,
            item["center_y"],
        ),
    )


def _bgr_distance(first: Any, second: Any) -> float:
    if first is None or second is None:
        return 1.0
    return float(np.linalg.norm(np.asarray(first, dtype=float) - np.asarray(second, dtype=float))) / 441.6729


def _opponent_similarity(first: Any, second: Any) -> float | None:
    first_vector = _opponent_color_vector(first)
    second_vector = _opponent_color_vector(second)
    if first_vector is None or second_vector is None:
        return None
    return float(np.dot(first_vector, second_vector))


def _bind_rietveld_roles(
    candidates: list[dict[str, Any]],
    roles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assign traces to OCR-read roles using colour group plus vertical order.

    ##20261215 qing.zhou [PROJECT-ONLY]
    Colour is only a grouping signal.  A single legend colour may contain two
    roles (for example black Sim and black Exp), so candidates are ranked
    inside their colour group by median pixel y before matching the legend's
    own vertical order.
    """
    if not candidates or not roles:
        return []
    role_order = sorted(roles, key=lambda item: (item["center_y"], item["center_x"]))
    role_groups = _group_rietveld_signal_roles(role_order)
    role_group_info: dict[str, dict[str, Any]] = {}
    for group in role_groups:
        grouped_roles = sorted(
            group.get("roles") or [],
            key=lambda item: (item["center_y"], item["center_x"]),
        )
        for rank, role in enumerate(grouped_roles):
            role_group_info[str(role["role"])] = {
                "group_id": group["group_id"],
                "rank": rank,
                "size": len(grouped_roles),
                "family": group.get("family"),
                "vector": group.get("vector"),
                "color_bgr": group.get("color_bgr"),
            }

    def candidate_group_id(candidate: dict[str, Any]) -> str | None:
        explicit = candidate.get("color_group_id")
        if explicit:
            return str(explicit)
        family = _curve_color_family(candidate.get("color_class"))
        vector = _opponent_color_vector(candidate.get("color_bgr"))
        if vector is not None:
            best_group = None
            best_dot = -1.0
            for group in role_groups:
                group_vector = group.get("vector")
                if group_vector is None:
                    continue
                similarity = float(np.dot(vector, group_vector))
                if similarity > best_dot:
                    best_dot = similarity
                    best_group = group
            if best_group is not None and best_dot >= 0.94:
                return str(best_group["group_id"])
        if family == "neutral":
            for group in role_groups:
                if group.get("family") == "neutral":
                    return str(group["group_id"])
        for group in role_groups:
            if group.get("family") == family and family != "unknown":
                return str(group["group_id"])
        return None

    candidate_groups: dict[str, list[int]] = {}
    candidate_group_by_index: dict[int, str | None] = {}
    for index, candidate in enumerate(candidates):
        group_id = candidate_group_id(candidate)
        candidate_group_by_index[index] = group_id
        if group_id is not None:
            candidate_groups.setdefault(group_id, []).append(index)
    candidate_group_rank: dict[int, int] = {}
    candidate_group_size: dict[int, int] = {}
    for group_indices in candidate_groups.values():
        ordered = sorted(
            group_indices,
            key=lambda index: float(candidates[index].get("median_y") or 0.0),
        )
        for rank, index in enumerate(ordered):
            candidate_group_rank[index] = rank
            candidate_group_size[index] = len(ordered)

    curve_order = sorted(
        range(len(candidates)),
        key=lambda index: float(candidates[index].get("median_y") or 0.0),
    )
    rank_by_curve = {index: rank for rank, index in enumerate(curve_order)}
    role_rank = {role["role"]: rank for rank, role in enumerate(role_order)}
    max_rank = max(1, len(role_order) - 1)
    score_matrix: list[list[float]] = []
    matched_by_group: list[list[bool]] = []
    for role in role_order:
        row_scores: list[float] = []
        row_group: list[bool] = []
        role_color = _curve_color_family(role.get("color_class"))
        info = role_group_info.get(str(role["role"]), {})
        role_group_id = info.get("group_id")
        for index, candidate in enumerate(candidates):
            curve_color = _curve_color_family(candidate.get("color_class"))
            curve_group_id = candidate_group_by_index.get(index)
            group_score = 0.18
            exact = False
            if role_group_id is not None and curve_group_id is not None:
                if role_group_id == curve_group_id:
                    group_score = 0.82
                    exact = True
                else:
                    group_score = -0.74
            elif role_color != "unknown" and curve_color != "unknown":
                if role_color == curve_color:
                    group_score = 0.58
                else:
                    group_score = -0.66
            similarity = _opponent_similarity(
                info.get("color_bgr") or role.get("color_bgr"),
                candidate.get("color_bgr"),
            )
            if similarity is not None:
                group_score += 0.14 * max(-0.5, min(1.0, (similarity - 0.80) / 0.20))
            elif exact:
                group_score += 0.06

            order_score = 0.0
            if exact and role_group_id == curve_group_id:
                group_size = max(
                    int(info.get("size") or 1),
                    int(candidate_group_size.get(index) or 1),
                )
                if group_size > 1:
                    group_delta = abs(
                        int(info.get("rank") or 0)
                        - int(candidate_group_rank.get(index, 0))
                    )
                    order_score = 0.20 * (
                        1.0 - group_delta / max(1, group_size - 1)
                    )
                else:
                    order_score = 0.05
            elif exact:
                order_score = 0.04

            role_prior = 0.0
            if (
                role["role"] == "Difference"
                and exact
                and rank_by_curve.get(index, 0) >= max(1, len(candidates) - 1)
            ):
                role_prior += 0.03
            if (
                role["role"] in {"Sim", "Exp"}
                and exact
                and rank_by_curve.get(index, 0) == len(candidates) - 1
                and len(candidates) > 1
            ):
                role_prior -= 0.015
            total = (
                group_score
                + order_score
                + role_prior
                + 0.08 * float(role.get("ocr_score") or 0.0)
            )
            row_scores.append(total)
            row_group.append(exact)
        score_matrix.append(row_scores)
        matched_by_group.append(row_group)
    role_count = len(role_order)
    if role_count == 0 or not candidates:
        return []
    # Prefer a complete one-to-one binding.  If OCR found more roles than the
    # tracer recovered (for example one of two same-colour lines merged at a
    # crossing), keep the best unique partial binding instead of throwing the
    # entire Rietveld route back to the generic curve engine.
    if len(candidates) >= role_count:
        best_permutation = max(
            permutations(range(len(candidates)), role_count),
            key=lambda perm: sum(
                score_matrix[r][perm[r]]
                for r in range(role_count)
            ),
        )
        matches = [
            (role_index, candidate_index)
            for role_index, candidate_index in enumerate(best_permutation)
        ]
    else:
        best_assignment = max(
            permutations(range(role_count), len(candidates)),
            key=lambda perm: sum(
                score_matrix[role_index][candidate_index]
                for candidate_index, role_index in enumerate(perm)
            ),
        )
        matches = sorted(
            (
                (role_index, candidate_index)
                for candidate_index, role_index in enumerate(best_assignment)
            ),
            key=lambda item: item[0],
        )
    bindings: list[dict[str, Any]] = []
    for role_index, candidate_index in matches:
        role = role_order[role_index]
        candidate = dict(candidates[candidate_index])
        exact_group = matched_by_group[role_index][candidate_index]
        info = role_group_info.get(str(role["role"]), {})
        curve_group_id = candidate_group_by_index.get(candidate_index)
        rank_delta = abs(
            role_rank[role["role"]]
            - rank_by_curve.get(candidate_index, 0)
        )
        group_rank_delta = abs(
            int(info.get("rank") or 0)
            - int(candidate_group_rank.get(candidate_index, 0))
        )
        similarity = _opponent_similarity(
            info.get("color_bgr") or role.get("color_bgr"),
            candidate.get("color_bgr"),
        )
        confidence = 0.54
        if exact_group:
            confidence += 0.24
        if similarity is not None:
            confidence += 0.10 * max(0.0, (similarity - 0.80) / 0.20)
        elif exact_group:
            confidence += 0.04
        if int(info.get("size") or 1) > 1 and exact_group:
            group_size = max(2, int(info.get("size") or 2))
            confidence += 0.12 * (1.0 - group_rank_delta / max(1, group_size - 1))
        elif exact_group:
            confidence += 0.05
        confidence = round(max(0.50, min(0.98, confidence)), 4)
        candidate["label"] = role["role"]
        candidate["role_binding"] = {
            "role": role["role"],
            "legend_text": role["text"],
            "legend_bbox": list(role.get("bbox") or []),
            "legend_color": role.get("color_class"),
            "legend_color_group": info.get("group_id"),
            "curve_color_group": curve_group_id,
            "ocr_score": round(float(role.get("ocr_score") or 0.0), 4),
            "curve_color": candidate.get("color_class"),
            "color_match": bool(exact_group),
            "same_color_group_size": int(info.get("size") or 1),
            "same_color_rank_delta": int(group_rank_delta),
            "row_rank_delta": int(rank_delta),
            "partial_binding": bool(len(candidates) < role_count),
            "binding_confidence": confidence,
            "source": "ocr_role_color_group_order",
        }
        candidate["confidence"] = confidence
        bindings.append(candidate)
    bindings.sort(
        key=lambda item: (
            _RIETVELD_SIGNAL_ROLES.index(item["label"])
            if item["label"] in _RIETVELD_SIGNAL_ROLES
            else 99
        )
    )
    return bindings


def _extract_rietveld_curves(
    image: np.ndarray,
    frame: tuple[int, int, int, int],
    semantics: dict[str, Any],
    signal_roles: list[dict[str, Any]],
    *,
    connection_model: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Trace OCR-derived colour groups, allowing several curves per group."""
    candidates: list[dict[str, Any]] = []
    groups = _group_rietveld_signal_roles(signal_roles)
    for group in groups:
        family = str(group.get("family") or "unknown")
        vector = group.get("vector")
        if family == "neutral":
            mask = _color_family_mask(image, "neutral")
        elif vector is not None:
            mask = _opponent_color_mask(
                image,
                vector,
                min_chroma=10.0,
                # Overlapping Sim/Exp lines are often JPEG-blended into a
                # purple/pink hue. 0.82 still rejects a different colour
                # direction (for example green difference) while retaining
                # the shared curve slightly better than a fixed RGB bin.
                min_dot=0.82,
            )
            if not int(np.count_nonzero(mask)):
                mask = _color_family_mask(
                    image,
                    family if family in _RIETVELD_COLOR_FAMILIES else "neutral",
                )
        elif family in _RIETVELD_COLOR_FAMILIES:
            mask = _color_family_mask(image, family)
        else:
            continue
        _mask_ocr_and_legend_regions(mask, semantics, image)
        _mask_rietveld_legend_regions(mask, frame, signal_roles)
        expected = max(1, int(group.get("expected_count") or 1))
        tracks = _trace_mask_tracks(
            image,
            mask,
            frame,
            family=family,
            expected_count=expected,
            max_tracks=min(4, max(2, expected + 1)),
            color_group_id=str(group.get("group_id") or ""),
            connection_model=connection_model,
        )
        for track in tracks:
            track["legend_color_class"] = group.get("color_class")
            if track.get("color_class") in {None, "", "unknown"} and group.get("color_class"):
                track["color_class"] = group.get("color_class")
        candidates.extend(tracks)
    if not candidates:
        return []
    plot_width = max(1, frame[2] - frame[0])
    candidates = [
        candidate
        for candidate in candidates
        if float(candidate.get("x_span_px") or 0.0) >= max(16.0, plot_width * 0.20)
    ]
    # Keep the most complete traces; Rietveld panels normally have three
    # signal curves and occasional extra fitted components.
    candidates.sort(
        key=lambda item: (
            float(item.get("x_span_px") or 0.0),
            len(item.get("pixel_points") or []),
        ),
        reverse=True,
    )
    return candidates[: max(6, len(signal_roles) + 2)]


def _calibration_x_reliable(calibration: dict[str, Any] | None) -> bool:
    if not isinstance(calibration, dict):
        return False
    mapping = calibration.get("x")
    if not isinstance(mapping, dict) or mapping.get("kind") not in {"linear", "log10"}:
        return False
    if not mapping.get("coefficients") or len(mapping["coefficients"]) < 2:
        return False
    if calibration.get("x_axis_calibrated") is True:
        return True
    diagnostics = (calibration.get("diagnostics") or {}).get("x", {})
    if isinstance(diagnostics, dict) and diagnostics.get("synthetic_ticks_used"):
        return False
    try:
        return bool(
            _axis_reliable(
                mapping,
                _axis_mapping_quality(mapping),
                diagnostics if isinstance(diagnostics, dict) else {},
            )
        )
    except Exception:
        return False


def _calibration_x_ready(calibration: dict[str, Any] | None) -> bool:
    """Return whether physical x coordinates are trustworthy for this result.

    Local MatCurvs Axis YOLO + OCR calibration is a supported production path,
    so its success is reported directly instead of being labelled degraded.
    """
    if not isinstance(calibration, dict) or not calibration:
        return False
    mapping = calibration.get("x")
    if (
        not isinstance(mapping, dict)
        or mapping.get("kind") not in {"linear", "log10"}
        or not mapping.get("coefficients")
        or len(mapping.get("coefficients") or []) < 2
    ):
        return False
    diagnostics = (calibration.get("diagnostics") or {}).get("x") or {}
    if isinstance(diagnostics, dict) and diagnostics.get("synthetic_ticks_used"):
        return False
    if calibration.get("x_axis_calibrated") is True:
        return True
    quality = calibration.get("x_quality")
    if isinstance(quality, dict) and quality.get("calibrated") is True:
        return True
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 外层 caveat 必须与 calibration.coordinate_space 同步。旧文案在 y 轴
    # 已恢复 real 后仍固定写“y 轴保留像素坐标”，会让 API/前端与正文矛盾。
    coordinate_space = str(calibration.get("coordinate_space") or "")
    if (
        coordinate_space in {"real", "x_real_y_pixel"}
        and calibration.get("calibrated") is True
    ):
        return True
    return _calibration_x_reliable(calibration)


def _local_curve_status(
    data: dict[str, Any],
    source: str,
    *,
    extra_reasons: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Derive status from real output quality, not missing upstream weights."""
    reasons = list(extra_reasons or [])

    def add(reason: str) -> None:
        if reason and reason not in reasons:
            reasons.append(reason)

    calibration = data.get("calibration")
    if not _calibration_x_ready(calibration):
        add("x_axis_calibration_failed")
    completeness = data.get("curve_completeness")
    if isinstance(completeness, dict) and not completeness.get("passed", True):
        add("curve_completeness_failed")
    if data.get("count_review_required"):
        add("curve_count_unconfirmed")
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Do not mark the supported local colour/skeleton route as degraded merely
    # because it is local. Only concrete quality failures trigger degraded.
    semantics = data.get("semantic_context")
    if isinstance(semantics, dict):
        if semantics.get("label_binding_review_required"):
            add("legend_binding_unconfirmed")
        confidence = semantics.get("series_label_confidence")
        if isinstance(confidence, (int, float)) and confidence < 0.65:
            add("legend_binding_unconfirmed")
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 自旋–轨道顺序冲突是独立的物理先验错误，不能因为平均置信度高就被
        # 掩盖；这里提前检查，保证 status 的 degraded 判定与导出文件一致。
        technique = str(semantics.get("technique") or "")
        figure_kind = str(semantics.get("figure_kind") or "")
        if technique == "XPS" or figure_kind.startswith("xps_"):
            if check_xps_spin_orbit_order(
                list(semantics.get("annotation_positions") or []),
                dict(calibration or {}),
            ):
                add("xps_spin_orbit_order_conflict")
            roles = classify_xps_curve_roles(
                list(data.get("curves") or []),
                figure_kind=figure_kind,
                technique=technique,
            )
            bindings = {
                int(item.get("curve_index") or 0): str(item.get("series") or "")
                for item in (semantics.get("series_bindings") or [])
                if isinstance(item, dict) and item.get("curve_index")
            }
            for role in roles:
                if role.get("role") != "background":
                    continue
                index = int(role.get("curve_index") or 0)
                curve = (
                    data.get("curves") or []
                )[index - 1] if 0 < index <= len(data.get("curves") or []) else {}
                correction = curve.get("label_correction") if isinstance(curve, dict) else None
                binding_name = bindings.get(index, "")
                if (
                    isinstance(correction, dict)
                    and correction.get("kind") == "background_role_reassignment"
                ) or (
                    binding_name
                    and not re.search(
                        r"background|baseline|基线|背景|辅助线",
                        binding_name,
                        re.IGNORECASE,
                    )
                ):
                    add("xps_background_label_misbinding")
                    break
        for reason in data.get("review_reasons") or []:
            code = str(reason or "")
            if code in {"xps_spin_orbit_order_conflict", "xps_background_label_misbinding"}:
                add(code)
    calibration = data.get("calibration")
    if isinstance(calibration, dict):
        semantic_check = calibration.get("semantic_check") or {}
        if semantic_check and semantic_check.get("passed") is False:
            add("axis_semantic_conflict")
        if (
            calibration.get("x_axis_calibrated") is False
            and _calibration_x_ready(calibration) is False
        ):
            add("x_axis_calibration_failed")
    return ("degraded" if reasons else "ok"), reasons


def _xrd_wavelength_assumption(
    semantics: dict[str, Any],
) -> tuple[float, str, bool]:
    """Return (lambda in Angstrom, source, explicit_from_figure)."""
    text = " ".join(
        str(value)
        for value in (
            list(semantics.get("ocr_texts") or [])
            + list(semantics.get("labels") or [])
            + list(semantics.get("axis_titles") or [])
        )
    )
    normalized = (
        text.lower()
        .replace("α", "alpha")
        .replace("λ", "lambda")
        .replace("å", "a")
        .replace("−", "-")
    )
    explicit = re.search(
        r"(?:lambda|wavelength)\s*[=:≈~]?\s*"
        r"(\d+(?:\.\d+)?)\s*(nm|a|angstrom)\b",
        normalized,
    )
    if explicit:
        value = float(explicit.group(1))
        unit = explicit.group(2)
        wavelength = value * 10.0 if unit == "nm" else value
        if 0.3 <= wavelength <= 3.5:
            return (
                round(wavelength, 5),
                f"figure_text:explicit_wavelength_{unit}",
                True,
            )
    patterns = (
        (r"\bcu[\s\-–]*k[\s\-–]*alpha\s*1\b", 1.54056, "Cu_Kalpha1"),
        (r"\bcu[\s\-–]*k[\s\-–]*alpha\b", 1.54060, "Cu_Kalpha"),
        (r"\bco[\s\-–]*k[\s\-–]*alpha\b", 1.78897, "Co_Kalpha"),
        (r"\bmo[\s\-–]*k[\s\-–]*alpha\b", 0.71073, "Mo_Kalpha"),
        (r"\bfe[\s\-–]*k[\s\-–]*alpha\b", 1.93604, "Fe_Kalpha"),
        (r"\bcr[\s\-–]*k[\s\-–]*alpha\b", 2.28970, "Cr_Kalpha"),
        (r"\bag[\s\-–]*k[\s\-–]*alpha\b", 0.55941, "Ag_Kalpha"),
    )
    for pattern, wavelength, name in patterns:
        if re.search(pattern, normalized):
            return wavelength, f"figure_text:{name}", True
    return 1.54060, "default_Cu_Kalpha_assumption", False


def _bragg_d_spacing(
    two_theta_degree: float | None,
    wavelength_angstrom: float,
) -> tuple[float | None, str]:
    if two_theta_degree is None:
        return None, "not_computed_x_axis_uncalibrated"
    angle = float(two_theta_degree)
    if not (0.0 < angle < 180.0):
        return None, "not_computed_invalid_two_theta"
    sine = float(np.sin(np.deg2rad(angle / 2.0)))
    if sine <= 1e-9:
        return None, "not_computed_invalid_bragg_angle"
    distance = float(wavelength_angstrom) / (2.0 * sine)
    if not (0.2 <= distance <= 100.0):
        return None, "not_computed_implausible_d_spacing"
    return round(distance, 4), "estimated_Bragg_law"


def _looks_like_xrd_reference_comparison(
    semantics: dict[str, Any],
) -> list[str]:
    labels: list[str] = []
    for card in semantics.get("reference_cards") or []:
        if isinstance(card, dict):
            value = (
                card.get("text")
                or card.get("raw_text")
                or card.get("card_id")
                or ""
            )
        else:
            value = card
        if str(value).strip():
            labels.append(str(value))
    for binding in semantics.get("series_bindings") or []:
        if isinstance(binding, dict) and str(
            binding.get("series") or binding.get("raw_text") or ""
        ).strip():
            labels.append(str(binding.get("series") or binding.get("raw_text")))
    labels.extend(
        str(value)
        for value in (
            semantics.get("labels") or []
        ) + (
            semantics.get("series_labels") or []
        )
    )
    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 同一张参考卡常同时出现在 labels 与 series_labels 中。旧实现直接拼接
    # 后返回，导致一张 PDF/JCPDS 卡被计成两张；后续按参考卡数量推断样品
    # 曲线数时会把真实样品数少算一条。这里只做规范化去重，不改变卡号文本。
    unique_labels: list[str] = []
    seen: set[str] = set()
    for value in labels:
        canonical = re.sub(r"\s+", "", value).casefold()
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        unique_labels.append(value)
    references: list[str] = []
    seen_cards: set[str] = set()
    for value in unique_labels:
        info = _reference_card_info(value)
        is_reference = info is not None or bool(re.search(
            r"JCPDS|ICDD|ICSD|PDF\s*#|reference",
            value,
            re.IGNORECASE,
        ))
        if not is_reference:
            continue
        # Use the structured card id only as a deduplication key. Keep the
        # original OCR text in the returned evidence so readable forms such as
        # ``JCPDS 73-2134`` and ``Fe (PDF#06-0696)`` are not rewritten.
        canonical = str(info.get("card_id") if info else value)
        key = re.sub(r"\s+", "", canonical).casefold()
        if key in seen_cards:
            continue
        seen_cards.add(key)
        references.append(str(value).strip())
    technique_reference = bool(
        semantics.get("technique") == "XRD"
        or any(
            "intensity" in str(value).lower()
            for value in semantics.get("axis_titles") or []
        )
    )
    return references if references and technique_reference else []


def _xrd_reference_refinement_decision(
    *,
    cached_count: int,
    reference_labels: list[str],
    refined_count: int,
    comparison: dict[str, Any],
) -> dict[str, Any]:
    """决定 XRD 参考比较后处理是否可替换当前曲线集合。

    ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    原始 cached_count 可能包含 PDF/JCPDS 参考卡。显式排除参考卡后应比较
    样品曲线数；但仅当审计确认被移除的输入候选确实只是短参考碎片时才
    允许降 K，避免后处理丢掉第二条真实样品曲线。
    """
    raw_count = max(1, int(cached_count))
    unique_references: list[str] = []
    seen: set[str] = set()
    for value in reference_labels:
        canonical = re.sub(r"\s+", "", str(value)).casefold()
        if canonical in seen:
            continue
        seen.add(canonical)
        unique_references.append(str(value))
    reference_card_count = min(
        max(0, raw_count - 1),
        len(unique_references),
    )
    count_preserved = int(refined_count) == raw_count
    inferred_sample_count = max(1, raw_count - reference_card_count)
    expected_sample_count = (
        raw_count if count_preserved else inferred_sample_count
    )
    reference_card_excluded = bool(
        int(refined_count) == inferred_sample_count
        and comparison.get("discarded_input_candidates_are_minor", False)
    )
    refinement_applied = bool(comparison.get("applied", False))
    accepted = refinement_applied and (
        count_preserved or reference_card_excluded
    )
    return {
        "accepted": accepted,
        "status": (
            "applied"
            if accepted
            else ("rolled_back" if refinement_applied else "not_applied")
        ),
        "expected_raw_count": raw_count,
        "expected_sample_count": expected_sample_count,
        "reference_card_count": (
            0 if count_preserved else reference_card_count
        ),
        "rollback_reason": (
            None
            if accepted
            else "refined_curve_count_or_discard_audit_mismatch"
        ),
    }


def _curve_median_pixel_y(curve: dict[str, Any]) -> float | None:
    values = [
        float(point[1])
        for point in (
            curve.get("pixel_points")
            or curve.get("points")
            or []
        )
        if isinstance(point, (list, tuple)) and len(point) >= 2
    ]
    return float(np.median(values)) if values else None


def _refine_xrd_reference_comparison(
    *,
    image_path: str,
    curves: list[dict[str, Any]],
    calibration: dict[str, Any],
    plot_area: list[float] | tuple[float, ...] | None,
    reference_labels: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recover sample traces and remove axes/fragments in XRD reference plots."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return curves, {"applied": False, "reason": "image_unreadable"}
    frame = _chart_frame(image)
    x0, y0, x1, y1 = frame
    top_limit = y0 + max(2, int((y1 - y0) * 0.04))
    bottom_limit = y1 - max(6, int((y1 - y0) * 0.04))

    candidates: list[tuple[int, int, float, dict[str, Any]]] = []
    for curve_index, curve in enumerate(curves):
        median_y = _curve_median_pixel_y(curve)
        points = _curve_pixel_points(curve)
        color_class = _curve_color_class(image, curve)
        if (
            median_y is None
            or not (top_limit <= median_y <= bottom_limit)
            or len(points) < 20
            or color_class not in {"black", "gray"}
        ):
            continue
        xs = [point[0] for point in points]
        x_span = float(max(xs) - min(xs)) if xs else 0.0
        candidates.append((curve_index, len(points), x_span, curve))
    retained_dark_index = (
        max(candidates, key=lambda item: (item[1], item[2], -item[0]))[0]
        if candidates
        else None
    )
    selected = (
        [curves[retained_dark_index]]
        if retained_dark_index is not None
        else []
    )

    restored_colors = []
    for color in ("red", "green"):
        trace = _color_trace(
            image,
            frame,
            color,
            selection_mode="peak",
        )
        if len(trace) < 24:
            continue
        selected.append({
            "label": f"color_{color}",
            "pixel_points": trace,
            "confidence": 0.82,
            "color_class": color,
        })
        restored_colors.append(color)

    # 参考卡/竖棒有时会被基线和 OCR 碎片串成第二条短候选。后处理允许
    # 显式排除参考卡，但不能借此吞掉第二条真实样品曲线；因此在返回前
    # 审计所有未被保留、且未由彩色恢复路径覆盖的输入候选。只有这些
    # 候选在点数或横跨范围上明显是碎片时，才允许减少 K。
    represented_indices: set[int] = set()
    if retained_dark_index is not None:
        represented_indices.add(retained_dark_index)
    for curve_index, curve in enumerate(curves):
        if curve_index in represented_indices:
            continue
        color_class = _curve_color_class(image, curve)
        if color_class in restored_colors:
            represented_indices.add(curve_index)
    selected_metrics: list[tuple[int, float]] = []
    for curve in selected:
        selected_points = _curve_pixel_points(curve)
        selected_xs = [point[0] for point in selected_points]
        selected_metrics.append((
            len(selected_points),
            (
                float(max(selected_xs) - min(selected_xs))
                if selected_xs
                else 0.0
            ),
        ))
    max_selected_points = max((item[0] for item in selected_metrics), default=0)
    max_selected_span = max((item[1] for item in selected_metrics), default=0.0)
    image_height = int(image.shape[0])

    def _sorted_trace_array(
        curve: dict[str, Any],
    ) -> np.ndarray | None:
        points = _curve_pixel_points(curve)
        if len(points) < 2:
            return None
        array = np.asarray(points, dtype=float)
        order = np.argsort(array[:, 0], kind="stable")
        array = array[order]
        unique_x, inverse = np.unique(array[:, 0], return_inverse=True)
        counts = np.bincount(inverse)
        means = np.bincount(inverse, weights=array[:, 1]) / np.maximum(1, counts)
        if len(unique_x) < 2:
            return None
        return np.column_stack([unique_x, means])

    selected_traces = [
        trace
        for trace in (_sorted_trace_array(curve) for curve in selected)
        if trace is not None
    ]

    def _discarded_candidate_is_reference_like(
        candidate: dict[str, Any],
        base_minor: bool,
    ) -> bool:
        if base_minor:
            return True
        candidate_trace = _sorted_trace_array(candidate)
        if candidate_trace is None or not selected_traces:
            return False
        # 参考卡竖棒被串成轨迹后常有两种形态：
        # 1) 与原谱线大部分列贴近，只是叠加了少量竖直尖峰；
        # 2) 沿底部基线连接多根孤立细棒，形成密集的一列尖峰。
        # 两者都不是一条与样品曲线稳定独立的新谱线。
        candidate_y = candidate_trace[:, 1]
        if len(candidate_y) >= 9:
            local_excursion = np.abs(
                candidate_y[1:-1]
                - (candidate_y[:-2] + candidate_y[2:]) / 2.0
            )
            spiky_reference = bool(
                float(np.mean(
                    local_excursion
                    > max(8.0, float(image_height) * 0.04)
                )) >= 0.075
            )
            if spiky_reference:
                return True
        for reference_trace in selected_traces:
            left = max(
                float(candidate_trace[0, 0]),
                float(reference_trace[0, 0]),
            )
            right = min(
                float(candidate_trace[-1, 0]),
                float(reference_trace[-1, 0]),
            )
            if right - left < 12.0:
                continue
            grid = np.linspace(left, right, min(400, int(round(right - left)) + 1))
            candidate_y_grid = np.interp(
                grid,
                candidate_trace[:, 0],
                candidate_trace[:, 1],
            )
            reference_y_grid = np.interp(
                grid,
                reference_trace[:, 0],
                reference_trace[:, 1],
            )
            distance = np.abs(candidate_y_grid - reference_y_grid)
            near_overlap = bool(
                float(np.median(distance))
                <= max(10.0, float(image_height) * 0.03)
                and float(np.mean(
                    distance <= max(15.0, float(image_height) * 0.07)
                )) >= 0.72
            )
            if near_overlap:
                return True
        return False

    discarded_input_metrics: list[dict[str, float | int]] = []
    for curve_index, curve in enumerate(curves):
        if curve_index in represented_indices:
            continue
        points = _curve_pixel_points(curve)
        xs = [point[0] for point in points]
        n_points = len(points)
        x_span = float(max(xs) - min(xs)) if xs else 0.0
        base_minor = bool(
            n_points <= max(24, int(round(max_selected_points * 0.35)))
            or x_span <= max(24.0, max_selected_span * 0.55)
        )
        reference_like = _discarded_candidate_is_reference_like(
            curve,
            base_minor,
        )
        discarded_input_metrics.append({
            "curve_index": curve_index,
            "n": n_points,
            "x_span": x_span,
            "reference_like": reference_like,
        })
    discarded_candidates_are_minor = all(
        bool(item["reference_like"])
        for item in discarded_input_metrics
    )

    selected, coordinate_space = _map_curves_to_calibration(
        selected,
        calibration,
    )
    unique_reference_cards: list[str] = []
    seen_reference_cards: set[str] = set()
    for value in reference_labels:
        canonical = re.sub(r"\s+", "", str(value)).casefold()
        if canonical in seen_reference_cards:
            continue
        seen_reference_cards.add(canonical)
        unique_reference_cards.append(str(value))
    return selected, {
        "applied": bool(selected),
        "input_curves": len(curves),
        "retained_dark_curve": retained_dark_index is not None,
        "restored_color_curves": restored_colors,
        "reference_cards": unique_reference_cards,
        "reference_card_is_sample": False,
        "sample_curve_count": len(selected),
        "discarded_input_count": len(discarded_input_metrics),
        "discarded_input_candidates_are_minor": (
            discarded_candidates_are_minor
        ),
        "coordinate_space": coordinate_space,
        "note": (
            "XRD reference-comparison postprocess: removes axis-text and "
            "fragment trajectories, restores missing colored sample curves, "
            "and keeps JCPDS/PDF cards outside sample curves"
        ),
    }


def _refine_xps_color_curves(
    *,
    image_path: str,
    curves: list[dict[str, Any]],
    calibration: dict[str, Any],
    plot_area: list[float] | tuple[float, ...] | None,
    semantics: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrace complete colored envelopes for stacked XPS spectra."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return curves, {"applied": False, "reason": "image_unreadable"}
    frame = _chart_frame(image)
    label_colors = {
        str(item.get("color_class") or "").lower()
        for item in semantics.get("label_color_candidates") or []
    }
    legend_labels = " ".join(
        str(item)
        for item in (
            semantics.get("labels") or []
        ) + (
            semantics.get("series_labels") or []
        )
    ).lower()
    requested = []
    if "red" in label_colors or "red" in legend_labels:
        requested.append("red")
    if (
        {"blue", "cyan"} & label_colors
        or "blue" in legend_labels
        or "nano-si" in legend_labels
    ):
        requested.append("blue")
    if "green" in label_colors:
        requested.append("green")
    if len(requested) < 2:
        return curves, {
            "applied": False,
            "reason": "fewer_than_two_colored_xps_curves",
        }

    recovered = []
    frame_span = max(1, frame[2] - frame[0])
    for color in requested:
        trace = _color_trace(
            image,
            frame,
            color,
            min_saturation=35,
        )
        if len(trace) < 24:
            continue
        x_span = max(point[0] for point in trace) - min(
            point[0] for point in trace
        )
        if x_span < frame_span * 0.65:
            continue
        recovered.append({
            "label": f"color_{color}",
            "pixel_points": trace,
            "confidence": 0.82,
            "color_class": color,
        })
    if len(recovered) < 2:
        return curves, {
            "applied": False,
            "reason": "insufficient_full_span_color_traces",
        }
    recovered, coordinate_space = _map_curves_to_calibration(
        recovered,
        calibration,
    )
    return recovered, {
        "applied": True,
        "input_curves": len(curves),
        "restored_color_curves": requested,
        "curve_count": len(recovered),
        "coordinate_space": coordinate_space,
        "note": (
            "XPS colour-envelope postprocess: retraces full red/blue/green "
            "spectra instead of accepting truncated generic trajectories"
        ),
    }


def _refine_raman_color_curves(
    *,
    image_path: str,
    curves: list[dict[str, Any]],
    calibration: dict[str, Any],
    plot_area: list[float] | tuple[float, ...] | None,
    semantics: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recover distinct cyan/purple/green/blue traces in stacked Raman plots."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return curves, {"applied": False, "reason": "image_unreadable"}
    frame = _chart_frame(image)
    frame_span = max(1, frame[2] - frame[0])
    color_specs = (
        ("cyan", (82, 100)),
        ("purple", (140, 170)),
        ("green", (45, 78)),
        ("blue", (105, 138)),
    )
    existing_by_color = {}
    for curve in curves:
        color = _curve_color_class(image, curve)
        points = curve.get("pixel_points") or []
        if not color or color == "unknown" or len(points) < 24:
            continue
        existing = existing_by_color.get(color)
        if existing is None or len(points) > len(
            existing.get("pixel_points") or []
        ):
            existing_by_color[color] = {
                **curve,
                "color_class": color,
                "confidence": max(
                    0.82,
                    float(curve.get("confidence") or 0.0),
                ),
            }
    recovered = []
    for color, hue_range in color_specs:
        existing = existing_by_color.get(color)
        if existing is not None:
            points = existing.get("pixel_points") or []
            x_span = max(point[0] for point in points) - min(
                point[0] for point in points
            )
            if x_span >= frame_span * 0.65:
                recovered.append(existing)
                continue
        trace = _color_trace(
            image,
            frame,
            color,
            min_saturation=55,
            hue_range=hue_range,
        )
        if len(trace) < 24:
            continue
        x_span = max(point[0] for point in trace) - min(
            point[0] for point in trace
        )
        if x_span < frame_span * 0.65:
            continue
        recovered.append({
            "label": f"color_{color}",
            "pixel_points": trace,
            "confidence": 0.82,
            "color_class": color,
        })
    labels_needed = max(
        2,
        len(
            semantics.get("label_color_candidates")
            or semantics.get("series_labels")
            or semantics.get("labels")
            or []
        ),
    )
    if len(recovered) < labels_needed:
        return curves, {
            "applied": False,
            "reason": "insufficient_distinct_raman_color_traces",
            "recovered_colors": [item["color_class"] for item in recovered],
        }
    recovered, coordinate_space = _map_curves_to_calibration(
        recovered,
        calibration,
    )
    return recovered, {
        "applied": True,
        "input_curves": len(curves),
        "restored_color_curves": [
            item["color_class"] for item in recovered
        ],
        "curve_count": len(recovered),
        "coordinate_space": coordinate_space,
        "note": (
            "Raman stacked-spectrum postprocess: retraces distinct hue bands "
            "before row-order label binding"
        ),
    }


def _refine_xrd_colored_curves(
    *,
    image_path: str,
    curves: list[dict[str, Any]],
    calibration: dict[str, Any],
    plot_area: list[float] | tuple[float, ...] | None,
    semantics: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrace full red/blue/green XRD profiles before peak extraction."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return curves, {"applied": False, "reason": "image_unreadable"}
    frame = _chart_frame(image)
    frame_span = max(1, frame[2] - frame[0])
    label_colors = {
        str(item.get("color_class") or "").lower()
        for item in semantics.get("label_color_candidates") or []
    }
    requested = []
    if "red" in label_colors or "orange" in label_colors:
        requested.append(("red", None))
    if {"blue", "cyan"} & label_colors:
        requested.append(("blue", (105, 138)))
    if "green" in label_colors:
        requested.append(("green", (45, 78)))
    if len(requested) < 2:
        return curves, {
            "applied": False,
            "reason": "fewer_than_two_coloured_xrd_curves",
        }
    recovered = []
    for color, hue_range in requested:
        trace = _color_trace(
            image,
            frame,
            color,
            min_saturation=55,
            hue_range=hue_range,
            selection_mode="peak",
        )
        if len(trace) < 24:
            continue
        x_span = max(point[0] for point in trace) - min(
            point[0] for point in trace
        )
        if x_span < frame_span * 0.65:
            continue
        recovered.append({
            "label": f"color_{color}",
            "pixel_points": trace,
            "confidence": 0.84,
            "color_class": color,
        })
    if len(recovered) < len(requested):
        return curves, {
            "applied": False,
            "reason": "incomplete_coloured_xrd_traces",
            "recovered_colors": [item["color_class"] for item in recovered],
        }
    recovered, coordinate_space = _map_curves_to_calibration(
        recovered,
        calibration,
    )
    return recovered, {
        "applied": True,
        "input_curves": len(curves),
        "restored_color_curves": [
            item["color_class"] for item in recovered
        ],
        "curve_count": len(recovered),
        "coordinate_space": coordinate_space,
        "note": "XRD colour-profile postprocess with full-span peak tracing",
    }


def _bragg_reflection_markers(
    image: np.ndarray,
    frame: tuple[int, int, int, int],
    calibration: dict[str, Any],
    semantics: dict[str, Any] | None = None,
    curves: list[dict[str, Any]] | None = None,
    reflection_role: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect aligned short vertical ticks used for Bragg reflections.

    The old implementation only looked in a fixed 55%-84% band and converted
    every tick as if x were already calibrated.  This version masks OCR text
    and legend swatches, groups ticks by horizontal row, excludes the axis
    border, and only maps 2theta when the x mapping is actually reliable.
    """
    x0, y0, x1, y1 = frame
    plot_width = max(1, x1 - x0)
    plot_height = max(1, y1 - y0)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    color_range = image.max(axis=2).astype(int) - image.min(axis=2).astype(int)
    # Reflection ticks are nearly achromatic. A loose range (<30) admitted
    # JPEG anti-aliased green difference-curve peaks and produced false rows.
    neutral = ((gray < 200) & (color_range < 10)).astype(np.uint8) * 255
    marker_mask = neutral
    marker_color_source = "achromatic_default"
    if isinstance(reflection_role, dict):
        reflection_class = _curve_color_family(
            reflection_role.get("color_class")
        )
        reflection_bgr = (
            reflection_role.get("color_bgr")
            or _canonical_color_bgr(reflection_role.get("color_class"))
        )
        reflection_vector = _opponent_color_vector(reflection_bgr)
        if reflection_class not in {"neutral", "unknown"} and reflection_vector is not None:
            colored_mask = _opponent_color_mask(
                image,
                reflection_vector,
                min_chroma=10.0,
                min_dot=0.90,
            )
            if int(np.count_nonzero(colored_mask)):
                marker_mask = colored_mask
                marker_color_source = "ocr_reflection_legend_color"
        elif reflection_class == "neutral":
            marker_color_source = "ocr_reflection_neutral_legend"
    marker_mask[: y0 + 4, :] = 0
    marker_mask[min(marker_mask.shape[0], y0 + int(round(plot_height * 0.95))):, :] = 0
    marker_mask[:, : x0 + 3] = 0
    marker_mask[:, x1 - 2:] = 0
    if semantics:
        _mask_ocr_and_legend_regions(marker_mask, semantics, image)
    # Remove pixels belonging to every traced curve. JPEG compression can make
    # a dark pixel of a coloured difference trace look neutral; leaving those
    # pixels in place produced clusters of false Bragg markers on the curve.
    for curve in curves or []:
        for point in curve.get("pixel_points") or []:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            px = int(round(float(point[0])))
            py = int(round(float(point[1])))
            marker_mask[
                max(0, py - 2):min(marker_mask.shape[0], py + 3),
                max(0, px - 2):min(marker_mask.shape[1], px + 3),
            ] = 0

    count, _, stats, _ = cv2.connectedComponentsWithStats(marker_mask, 8)
    min_height = max(5, int(round(plot_height * 0.012)))
    max_height = max(18, int(round(plot_height * 0.085)))
    raw_candidates: list[dict[str, float]] = []
    for index in range(1, count):
        bx, by, width, height, area = stats[index]
        if not (1 <= width <= 4):
            continue
        if not (min_height <= height <= max_height):
            continue
        if height < max(5, int(round(width * 2.2))):
            continue
        if area < max(4, int(round(height * 0.55))):
            continue
        pixel_x = float(bx + width / 2.0)
        if not (x0 + 3 <= pixel_x <= x1 - 2):
            continue
        raw_candidates.append({
            "pixel_x": pixel_x,
            "pixel_y": float(by + height / 2.0),
            "height": float(height),
            "width": float(width),
            "area": float(area),
        })
    if not raw_candidates:
        return []

    # Reflection markers lie on one (or a few) horizontal rows. Grouping by
    # row is the main discriminator against stray text fragments and dashed
    # curve remnants, which do not form repeated aligned vertical strokes.
    raw_candidates.sort(key=lambda item: (item["pixel_y"], item["pixel_x"]))
    # Ticks from one reflection row share almost exactly the same y. A tight
    # tolerance avoids the old chaining bug where unrelated difference peaks
    # 15-25 px below gradually joined one large group.
    y_tolerance = max(2.0, plot_height * 0.007)
    groups: list[list[dict[str, float]]] = []
    for candidate in raw_candidates:
        placed = False
        for group in groups:
            median_y = float(np.median([item["pixel_y"] for item in group]))
            if abs(candidate["pixel_y"] - median_y) <= y_tolerance:
                group.append(candidate)
                placed = True
                break
        if not placed:
            groups.append([candidate])
    reflection_texts: list[str] = []
    if semantics:
        reflection_texts.extend(
            str(text)
            for text in (semantics.get("labels") or [])
            + (semantics.get("ocr_texts") or [])
        )
        for detection in semantics.get("text_detections") or []:
            if isinstance(detection, dict):
                reflection_texts.append(
                    str(
                        detection.get("cleaned_text")
                        or detection.get("raw_text")
                        or detection.get("text")
                        or ""
                    )
                )
    reflection_ref = bool(
        any(
            _rietveld_role_from_text(text) == "Reflections"
            for text in reflection_texts
        )
    )
    # A real reference row normally has at least three aligned ticks. A
    # two-tick row is accepted only when OCR explicitly found a Reflections
    # label and no stronger row exists.
    def _group_has_span(group: list[dict[str, float]]) -> bool:
        if len(group) < 2:
            return False
        xs = [float(item["pixel_x"]) for item in group]
        return float(max(xs) - min(xs)) >= max(10.0, plot_width * 0.03)

    selected_groups = [
        group for group in groups
        if len(group) >= 3 and _group_has_span(group)
    ]
    selected_groups.sort(key=len, reverse=True)
    selected_groups = selected_groups[:2]
    if not selected_groups and reflection_ref and groups:
        best_group = max(groups, key=len)
        if len(best_group) >= 2 and _group_has_span(best_group):
            selected_groups = [best_group]

    x_reliable = _calibration_x_ready(calibration)
    x_mapping = calibration.get("x") or {}
    markers: list[dict[str, Any]] = []
    for group_index, group in enumerate(selected_groups, start=1):
        for candidate in sorted(group, key=lambda item: item["pixel_x"]):
            pixel_x = float(candidate["pixel_x"])
            two_theta: float | None = None
            coordinate_status = "x_axis_uncalibrated"
            if x_reliable:
                try:
                    mapped = float(_map_axis_value(x_mapping, pixel_x))
                    if 0.0 < mapped < 180.0:
                        two_theta = round(mapped, 4)
                        coordinate_status = "x_axis_calibrated"
                except Exception:
                    two_theta = None
            if markers:
                previous = markers[-1]
                if previous.get("two_theta_degree") is not None and two_theta is not None:
                    if abs(float(previous["two_theta_degree"]) - two_theta) < 0.15:
                        continue
                elif abs(float(previous["pixel_x"]) - pixel_x) < 3.0:
                    continue
            markers.append({
                "pixel_x": round(pixel_x, 2),
                "pixel_y": round(float(candidate["pixel_y"]), 2),
                "two_theta_degree": two_theta,
                "row_group": group_index,
                "row_count": len(group),
                "marker_height_px": round(float(candidate["height"]), 2),
                "confidence": round(
                    min(0.96, 0.48 + 0.09 * min(len(group), 5)),
                    4,
                ),
                "source": "aligned_vertical_tick_detection",
                "marker_color_source": marker_color_source,
                "coordinate_status": coordinate_status,
            })
    return sorted(
        markers,
        key=lambda item: (
            float(item["two_theta_degree"])
            if item.get("two_theta_degree") is not None
            else float(item["pixel_x"])
        ),
    )


def _observed_reflections(
    image: np.ndarray,
    frame: tuple[int, int, int, int],
    calibration: dict[str, Any],
) -> list[dict[str, float]]:
    """Backward-compatible alias for the improved Bragg marker detector."""
    return _bragg_reflection_markers(image, frame, calibration)


def _extract_rietveld_refinement(
    params: dict[str, Any],
    cfg: dict[str, Any],
    attempts: int = 0,
    semantics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Parse Sim/Exp/Difference refinement figures with OCR role binding.

    Curves are not selected by a fixed blue/red/green palette.  OCR identifies
    the legend roles, adaptive colour-family tracing recovers one or more
    curves per colour (including neutral curves), and the existing MatCurvs
    Axis YOLO + PaddleOCR/RapidOCR calibration restores the real 2theta axis.
    The y axis of a rendered figure is usually a.u.; preserving pixel y is
    therefore a documented limitation, not a degraded pipeline by itself.
    """
    image = cv2.imread(str(params["image_path"]), cv2.IMREAD_COLOR)
    if image is None:
        return None
    frame = _chart_frame(image)
    if semantics is None or not semantics.get("available"):
        semantics = _image_semantics(
            params["image_path"],
            cfg,
        )
    role_entries = _rietveld_role_entries(semantics, image)
    signal_roles = [
        item for item in role_entries
        if item.get("role") in _RIETVELD_SIGNAL_ROLES
    ]
    if len(signal_roles) < 2:
        return None
    connection_model = load_connection_model(
        cfg.get("curve_connection_scorer_model")
    )
    candidates = _extract_rietveld_curves(
        image,
        frame,
        semantics,
        signal_roles,
        connection_model=connection_model,
    )
    if not candidates:
        return None
    curves = _bind_rietveld_roles(candidates, signal_roles)
    if not curves:
        return None
    if not params.get("pixel_only", False):
        curves, calibration = _try_real_axis_calibration(
            params["image_path"],
            curves,
            cfg,
            semantics=semantics,
        )
    else:
        calibration = {
            "calibrated": False,
            "fully_calibrated": False,
            "x_axis_calibrated": False,
            "y_axis_calibrated": False,
            "coordinate_space": "pixel",
            "reason": "pixel_only_requested",
        }
    # pixel_only skips calibration, but the same evidence-based gap repair is
    # part of tracing and must not disappear merely because axes were disabled.
    curves = _densify_curves_steep_segments(
        image,
        curves,
        plot_area=frame,
    )
    x_reliable = _calibration_x_ready(calibration)
    wavelength, wavelength_source, wavelength_explicit = (
        _xrd_wavelength_assumption(semantics)
    )

    # Build semantic bindings before peak analysis so peaks are associated with
    # the OCR-derived role, not with the order in which colour masks happened
    # to be traced.
    semantics = dict(semantics or {})
    semantics["technique"] = "XRD"
    semantics["axis_unit"] = "degree"
    template_labels = [curve.get("label") for curve in curves]
    semantics["series_labels"] = template_labels
    semantics["series_bindings"] = []
    binding_confidences = []
    for index, curve in enumerate(curves, start=1):
        binding = curve.get("role_binding") or {}
        confidence = float(
            binding.get("binding_confidence")
            or curve.get("confidence")
            or 0.0
        )
        binding_confidences.append(confidence)
        legend_color = binding.get("legend_color")
        curve_color = binding.get("curve_color")
        semantics["series_bindings"].append({
            "curve_index": index,
            "display_order": index,
            "series": curve.get("label"),
            "raw_text": binding.get("legend_text"),
            "bbox": binding.get("legend_bbox"),
            "ocr_confidence": binding.get("ocr_score"),
            "binding_confidence": round(confidence, 4),
            "legend_color": legend_color,
            "curve_color": curve_color,
            "color_class": curve_color or legend_color,
            "color_match_method": "opponent_colour_vector_and_group",
            "legend_color_group": binding.get("legend_color_group"),
            "curve_color_group": binding.get("curve_color_group"),
            "color_match": binding.get("color_match"),
            "partial_binding": bool(binding.get("partial_binding", False)),
            "same_color_group_size": binding.get("same_color_group_size"),
            "same_color_rank_delta": binding.get("same_color_rank_delta"),
            "source": binding.get("source") or "ocr_role_color_order",
        })
    semantics["series_label_confidence"] = (
        round(sum(binding_confidences) / len(binding_confidences), 4)
        if binding_confidences else None
    )
    semantics["label_binding_review_required"] = (
        len(curves) != len(signal_roles)
        or any(value < 0.65 for value in binding_confidences)
    )

    x_quality = calibration.get("x_quality") or {}
    x_calibration_confidence = float(
        x_quality.get("confidence")
        or calibration.get("calibration_confidence")
        or 0.0
    )
    calibration_diagnostics = calibration.get("diagnostics") or {}
    x_diagnostics = (
        calibration_diagnostics.get("x") or {}
        if isinstance(calibration_diagnostics, dict)
        else {}
    )
    selected_x_method = str(x_diagnostics.get("selected_method") or "")
    x_ocr_backend = calibration.get("ocr_backend")
    x_fallback_used = selected_x_method == "full_image_ocr_ticks"
    if x_fallback_used:
        x_calibration_method = "full_image_ocr_ticks"
    elif x_reliable:
        x_calibration_method = (
            f"axis_crop_ocr_ticks:{x_ocr_backend}"
            if x_ocr_backend
            else "axis_crop_ocr_ticks"
        )
    else:
        x_calibration_method = selected_x_method or "unavailable"
    axis_detection = calibration.get("axis_detection") or {}
    axis_source = str(
        axis_detection.get("selected_source")
        or axis_detection.get("primary_method")
        or ""
    )
    method_components = [
        "ocr_label_role_detection",
        "opponent_colour_prototype_matching",
        "column_wise_multi_track_tracing",
        "same_colour_multi_trace_support",
        "bragg_tick_detection",
        "conditional_bragg_law_d_spacing",
    ]
    if axis_source:
        method_components.insert(
            4,
            f"axis_localization:{axis_source}",
        )
    if x_fallback_used:
        method_components.insert(
            5,
            "full_image_ocr_tick_fallback",
        )
    elif x_ocr_backend:
        method_components.insert(
            5,
            f"x_axis_ocr_ticks:{x_ocr_backend}",
        )
    elif x_reliable:
        method_components.insert(5, "x_axis_ocr_ticks")
    calibration_confidence = calibration.get("calibration_confidence")
    mean_confidence = (
        round(
            0.65 * (sum(binding_confidences) / max(1, len(binding_confidences)))
            + 0.35 * x_calibration_confidence,
            4,
        )
        if curves else 0.0
    )
    data = {
        "n_curves": len(curves),
        "curves": _summarize_curve_list(curves, calibration),
        "calibration": calibration,
        "plot_area": list(frame),
        "coordinate_space": calibration.get("coordinate_space") or "pixel",
        # A local MatCurvs route is the intended path, not a fallback. Keep
        # engine/method explicit so the UI can explain what ran.
        "fallback_used": False,
        "fallback_tool": None,
        "engine": "rietveld_semantic_hybrid",
        "x_calibration_confidence": round(x_calibration_confidence, 4),
        "method": (
            "ocr_role_binding+opponent_colour_group_tracking"
            + (
                "+full_image_ocr_tick_fallback"
                if x_fallback_used
                else "+x_axis_ocr_calibration"
                if x_reliable
                else "+x_axis_uncalibrated"
            )
        ),
        "count_source": "ocr_rietveld_roles",
        "mean_confidence": mean_confidence,
        "method_components": method_components,
        "provenance": {
            "engine": "rietveld_semantic_hybrid",
            "semantic_version": SEMANTIC_VERSION,
            "calibration_version": calibration.get(
                "calibration_version",
                CALIBRATION_VERSION,
            ),
            "curve_tracer": "opponent_colour_column_tracking",
            "role_binder": "ocr_role_color_group_order",
            "tracker_function": "_trace_mask_tracks",
            "role_binder_function": "_bind_rietveld_roles",
            "method_components": method_components,
            "role_labels": [
                {
                    "role": role.get("role"),
                    "text": role.get("text"),
                    "color_class": role.get("color_class"),
                    "ocr_score": round(float(role.get("ocr_score") or 0.0), 4),
                    "bbox": list(role.get("bbox") or []),
                }
                for role in role_entries
            ],
            "axis_detection": axis_detection or None,
            "axis_localization_source": axis_source or None,
            "ocr_backend": x_ocr_backend,
            "x_axis_calibration_method": x_calibration_method,
            "x_axis_ocr_backend": x_ocr_backend,
            "x_axis_diagnostics": {
                "selected_method": x_diagnostics.get("selected_method"),
                "selected_tick_count": x_diagnostics.get(
                    "selected_tick_count"
                ),
                "synthetic_ticks_used": x_diagnostics.get(
                    "synthetic_ticks_used"
                ),
                "scale_type": x_diagnostics.get("scale_type"),
            },
            "axis_calibration_confidence": calibration_confidence,
            "x_calibration_confidence": round(x_calibration_confidence, 4),
        },
    }
    data["curve_completeness"] = _require_nonempty_curve_points(
        data["curves"],
        "rietveld_semantic_hybrid",
    )
    data["peak_analysis"] = _analyze_spectrum_peaks(
        data["curves"],
        semantics,
    )
    reflection_role = next(
        (
            role for role in role_entries
            if role.get("role") == "Reflections"
        ),
        None,
    )
    reflections = _bragg_reflection_markers(
        image,
        frame,
        calibration,
        semantics=semantics,
        curves=curves,
        reflection_role=reflection_role,
    )
    for item in reflections:
        distance, distance_status = _bragg_d_spacing(
            item.get("two_theta_degree"),
            wavelength,
        )
        if distance is not None and not wavelength_explicit:
            distance_status = "estimated_Bragg_law_assumed_lambda"
        item["d_spacing_angstrom"] = distance
        item["d_spacing_method"] = "Bragg_law: lambda = 2*d*sin(theta)"
        item["wavelength_assumption_angstrom"] = round(wavelength, 5)
        item["wavelength_source"] = wavelength_source
        item["d_spacing_status"] = distance_status
    by_label = {
        str(curve.get("label")): curve
        for curve in curves
    }
    visual_residual: dict[str, Any] = {}
    difference_peaks = []
    sim = by_label.get("Sim") or {}
    exp = by_label.get("Exp") or {}
    difference_curve = by_label.get("Difference") or {}
    sim_points = np.asarray(sim.get("pixel_points") or [], dtype=float)
    exp_points = np.asarray(exp.get("pixel_points") or [], dtype=float)
    if len(sim_points) >= 3 and len(exp_points) >= 3:
        lower = max(float(sim_points[:, 0].min()), float(exp_points[:, 0].min()))
        upper = min(float(sim_points[:, 0].max()), float(exp_points[:, 0].max()))
        if upper - lower >= 2.0:
            common_x = np.arange(lower, upper + 1e-9, 1.0, dtype=float)
            if common_x.size >= 3:
                sim_y = np.interp(common_x, sim_points[:, 0], sim_points[:, 1])
                exp_y = np.interp(common_x, exp_points[:, 0], exp_points[:, 1])
                if sim_y.size >= 3 and exp_y.size >= 3:
                    difference = exp_y - sim_y
                    span = max(1e-9, float(np.ptp(sim_y)))
                    visual_residual = {
                        "method": "interpolated_sim_exp_pixel_difference",
                        "rms_pixel": round(
                            float(np.sqrt(np.mean(difference**2))),
                            4,
                        ),
                        "normalized_rms": round(
                            float(np.sqrt(np.mean(difference**2)) / span),
                            4,
                        ),
                        "max_abs_residual_pixel": round(
                            float(np.max(np.abs(difference))),
                            4,
                        ),
                        "rwp_available": False,
                        "rwp_note": (
                            "Rwp requires numeric intensities and refinement output; "
                            "it cannot be derived from a rendered figure."
                        ),
                    }
    difference_points = np.asarray(
        difference_curve.get("pixel_points") or [],
        dtype=float,
    )
    if len(difference_points) >= 8:
        from scipy.signal import find_peaks

        signal = -difference_points[:, 1]
        prominence = max(
            1.0,
            float(np.ptp(signal)) * 0.08,
        )
        indices, _ = find_peaks(
            signal,
            prominence=prominence,
            distance=5,
        )
        x_mapping = calibration.get("x") or {}
        for index in indices:
            pixel_x = float(difference_points[index, 0])
            two_theta = None
            if x_reliable:
                try:
                    mapped = float(_map_axis_value(x_mapping, pixel_x))
                    if 0.0 < mapped < 180.0:
                        two_theta = round(mapped, 4)
                except Exception:
                    two_theta = None
            difference_peaks.append({
                "two_theta_degree": two_theta,
                "pixel_x": round(pixel_x, 2),
                "relative_prominence": round(
                    float(
                        (signal[index] - min(signal))
                        / max(1e-9, float(np.ptp(signal)))
                    ),
                    4,
                ),
                "source": "difference_curve_peak",
            })
    required_roles = {
        str(role.get("role"))
        for role in signal_roles
        if role.get("role") in _RIETVELD_SIGNAL_ROLES
    }
    bound_roles = {str(curve.get("label")) for curve in curves}
    missing_roles = sorted(required_roles - bound_roles)
    degradation_reasons: list[str] = []
    if missing_roles:
        degradation_reasons.append("rietveld_curve_roles_missing")
    if not params.get("pixel_only", False) and not x_reliable:
        degradation_reasons.append("x_axis_calibration_failed")
    if not data["curve_completeness"].get("passed", False):
        degradation_reasons.append("curve_completeness_failed")
    status = "degraded" if degradation_reasons else "ok"
    if not x_reliable:
        data["review_required"] = True
    limitations = []
    if not calibration.get("y_axis_calibrated", False):
        limitations.append(
            "intensity y axis has no numeric scale; relative shape/y_pixel only"
        )
    limitations.append(
        "Rwp/GOF and quantitative phase fractions cannot be computed from a rendered figure"
    )
    if not x_reliable:
        limitations.append(
            "x axis calibration unavailable; 2theta and d spacing are not reported"
        )
    elif not wavelength_explicit:
        limitations.append(
            "d spacing assumes Cu Kalpha lambda=1.54060 Angstrom because the figure did not state wavelength"
        )
    data["limitations"] = limitations
    data["status"] = status
    data["review_required"] = bool(data.get("review_required") or status == "degraded")
    if status == "degraded":
        data["degradation_reasons"] = _curve_degradation_reasons(
            data,
            "rietveld_semantic_hybrid",
            degradation_reasons,
        )
    else:
        data.pop("degradation_reasons", None)
    data["semantic_context"] = semantics
    d_spacing_status = (
        "no_bragg_markers_detected"
        if not reflections
        else "not_computed_x_axis_uncalibrated"
        if not x_reliable
        else "estimated_Bragg_law_assumed_lambda"
        if not wavelength_explicit
        else "estimated_Bragg_law"
    )
    capabilities = [
        "ocr_legend_role_binding",
        "same_colour_multi_track",
        "bragg_marker_detection",
        "conditional_bragg_d_spacing",
        "pixel_domain_sim_exp_residual",
    ]
    if x_fallback_used:
        capabilities.append("full_image_ocr_x_axis_fallback")
    elif x_reliable:
        capabilities.append("axis_crop_ocr_x_axis_calibration")
    reflection_color_sources = sorted({
        str(item.get("marker_color_source") or "")
        for item in reflections
        if item.get("marker_color_source")
    })
    data["rietveld_refinement"] = {
        "template": "OCR-bound Sim/Exp/Difference + Bragg reflection markers",
        "analysis_scope": "figure_template_parse",
        "engine": "rietveld_semantic_hybrid",
        "semantic_version": SEMANTIC_VERSION,
        "calibration_version": calibration.get(
            "calibration_version",
            CALIBRATION_VERSION,
        ),
        "method": data.get("method"),
        "method_components": method_components,
        "provenance": data.get("provenance"),
        "capabilities": capabilities,
        "not_supported": [
            "rwp_or_gof_from_rendered_figure",
            "quantitative_phase_fraction",
            "automatic_phase_indexing",
            "structural_refinement_from_image",
        ],
        "bragg_reflection_markers": reflections,
        # Legacy key retained for existing clients; it now aliases the
        # explicitly named Bragg markers rather than experimental peak peaks.
        "observed_reflections": reflections,
        "reflection_marker_source": "aligned_vertical_ticks_in_rietveld_plot",
        "reflection_marker_color_source": (
            reflection_color_sources[0]
            if len(reflection_color_sources) == 1
            else reflection_color_sources
        ),
        "reflection_marker_note": (
            "Positions are inferred from aligned Bragg-reference tick marks, "
            "not from Rietveld phase indexing or peak integration."
        ),
        "difference_residual_peaks": difference_peaks,
        "visual_residual": visual_residual,
        "rwp_available": False,
        "rwp_note": (
            "A rendered plot does not contain numeric intensities or the "
            "refinement output needed to compute Rwp."
        ),
        "wavelength_assumption_angstrom": round(wavelength, 5),
        "wavelength_source": wavelength_source,
        "wavelength_explicit_in_figure": wavelength_explicit,
        "d_spacing_method": "Bragg_law: lambda = 2*d*sin(theta)",
        "d_spacing_status": d_spacing_status,
        "d_spacing_interpretation": (
            "Approximate d spacing from calibrated 2theta reflection ticks and "
            "the stated/assumed wavelength; not a substitute for structural refinement."
        ),
        "x_calibration_confidence": round(x_calibration_confidence, 4),
        "x_calibration_method": x_calibration_method,
        "coordinate_status": (
            "x_axis_calibrated_y_pixel_or_relative"
            if x_reliable
            else "x_axis_uncalibrated"
        ),
        "coordinate_note": (
            f"x restored by MatCurvs {x_calibration_method}; "
            "intensity y remains pixel/relative when the figure uses a.u."
        ),
        "curve_role_bindings": semantics["series_bindings"],
        "missing_roles": missing_roles,
    }
    data = _write_curve_exports(
        Path(str(cfg["output_root"]))
        / (
            f"{Path(str(params['image_path'])).stem[:24]}_"
            f"{uuid.uuid4().hex[:6]}_rietveld"
        ),
        image_path=params["image_path"],
        data=data,
        semantics=semantics,
    )
    caveat = (
        "Rietveld 图形模板解析：OCR 绑定 Sim/Exp/Difference 图例，"
        "按图例颜色原型追踪同色/异色多曲线；"
        f"x 轴实际采用 {x_calibration_method}；"
        "y 轴无数字强度刻度时保留像素/相对强度；Rwp 需原始精修输出，图形不能计算"
    )
    if not x_reliable:
        caveat += "；本次 x 轴标定未通过，2θ 与 d 间距未输出"
    return _result(
        "extract_curves",
        params,
        data,
        "rietveld_semantic_hybrid",
        caveat,
        status=status,
        attempts=attempts,
        degradation_reasons=degradation_reasons,
    )


def extract_curves(image_path: str, curve_count_source: str | None = None,
                   pixel_only: bool = False, output_id: str | None = None,
                   curve_count: int | None = None,
                   marker_hints: list[list[float]] | None = None,
                   progress_file: str | None = None) -> dict:
    """从图表图片提取曲线；失败自动降级到 OpenCV 峰位提取。"""
    cfg = _load_cfg()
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
        return _result("extract_curves", params, {"error": "image_not_found"}, "matcurvs",
                       "图片路径不存在", status="error")
    _write_tool_progress(
        progress_file,
        stage="curves_started",
        label="已接收图片，开始进行图型预判",
        progress=0.02,
    )
    semantic_probe: dict[str, Any] = {}
    try:
        semantic_probe = _image_semantics(image_path, cfg, None)
    except Exception as exc:
        logger.warning("image semantic preflight failed: %s", exc, exc_info=True)
        semantic_probe = {
            "available": False,
            "reason": "semantic_preflight_failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    if _looks_like_rietveld_refinement(semantic_probe):
        try:
            specialized = _extract_rietveld_refinement(
                params,
                cfg,
                semantics=semantic_probe,
            )
            if specialized is not None:
                return specialized
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            semantic_probe["rietveld_preflight_error"] = message
            logger.warning(
                "Rietveld semantic extraction failed; continuing to generic "
                "MatCurvs chain: %s",
                message,
                exc_info=True,
            )
    _write_tool_progress(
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
        return _degrade(
            params, f"MatCurvs 脚本不存在: {script}", cfg, attempts=0,
            curve_count=curve_count,
            progress_file=progress_file,
            auto_axis_probe=auto_axis_probe,
            semantic_probe=semantic_probe,
        )
    if not models.exists():
        return _degrade(
            params, f"MatCurvs 权重目录不存在: {models}", cfg, attempts=0,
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
            # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 旧曲线数缓存只存“哈希 -> 整数”，没有语义版本。先重新计算
            # 图例/颜色/显式规则证据；高置信证据优先，避免过期 VLM 计数
            # 把多曲线图压成 1 条，或在少曲线图里制造多余追踪目标。
            semantic_count, semantic_resolution = _deterministic_curve_count(
                image_path,
                cfg,
                semantic_probe,
            )
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 确定性追踪已经运行过 lite，可直接复用其中的参考棒几何证据。
            # 这样 OCR 没有轴标题时，后续路由、标定和最终摘要仍能一致使用
            # XRD 语义，且不读取文件名、不按单张图特判。
            semantic_probe = _apply_reference_stick_geometry_hint(
                semantic_probe,
                semantic_resolution.get("reference_stick_geometry"),
            )
            semantic_confidence = float(
                semantic_resolution.get("confidence") or 0.0
            )
            cached_count = _cached_curve_count(image_path, cfg)
            if (
                semantic_count is not None
                and semantic_confidence >= 0.82
            ):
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
        # ##20261216 qing.zhou [PROJECT-ONLY] [SPEED]
        # 过去没有前景 checkpoint 时，首张图会同步加载一次 Qwen-VL 来数曲线，
        # 单图冷启动因此多出约 6 秒。现在显式 K、验证缓存和确定性颜色/图例
        # 计数已覆盖常规谱图；视觉模型只在调用方明确要求时使用。
        explicit_vision_count = str(
            curve_count_source or "auto"
        ).lower() in {"vision", "vision_model", "vlm", "qwen", "qwen-vl"}
        if official_count is None and explicit_vision_count:
            primary_model = str(cfg.get(
                "count_primary_model",
                "qwen2.5-vl-7b",
            ))
            counted = count_chart_curves(
                image_path,
                model=primary_model,
            )
            official_count = counted.get("result", {}).get("curve_count")
            verifier_model = str(cfg.get(
                "count_verifier_model",
                "qwen3-vl-4b",
            ))
            if official_count is None and verifier_model != primary_model:
                verified = count_chart_curves(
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
            # Keep the rescue chain runnable even when OCR/colour evidence is
            # weak; the lite engine can still discover its own colour clusters.
            official_count = 0
            count_resolution = {
                "count": None,
                "source": "deterministic_insufficient",
                "confidence": 0.0,
                "basis": "no_colour_or_legend_evidence",
            }
        params["count_resolution"] = count_resolution
        local_foreground = Path(str(cfg.get("foreground_checkpoint", "")))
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
                run_id = output_id or f"{img.stem[:24]}_{uuid.uuid4().hex[:6]}"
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
                summary, engine = _summarize_extraction(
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
                    <= float(cfg.get("official_hybrid_max_foreground_fraction", 0.08))
                    and all(count >= 8 for count in point_counts)
                )
                if quality_pass:
                    summary["official_hybrid"] = official["metadata"]
                    summary["official_hybrid_quality"] = {
                        "foreground_fraction": foreground_fraction,
                        "point_counts": point_counts,
                        "passed": True,
                    }
                    summary["curve_completeness"] = _require_nonempty_curve_points(
                        summary.get("curves") or [],
                        "matcurvs_official_hybrid",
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
                    # This local hybrid route is the supported project path.
                    # Missing upstream official weights are provenance, not a
                    # degradation reason. Status depends on actual calibration
                    # and curve completeness.
                    summary["fallback_used"] = False
                    summary["fallback_tool"] = None
                    status, quality_reasons = _local_curve_status(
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
                    return _result(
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
        return _degrade(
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

    chain = _build_chain(cfg, curve_count_source)
    output_root = Path(cfg["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = output_id or f"{img.stem[:24]}_{uuid.uuid4().hex[:6]}"
    total_attempts = 0
    last_error = "unknown"

    for source_name in chain:
        if source_name == "cached" and not cfg.get("cache_file"):
            last_error = "cached source requires matcurvs.cache_file"
            continue
        if source_name == "gemini" and not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            last_error = "gemini source requires GEMINI_API_KEY/GOOGLE_API_KEY"
            continue

        out_dir = output_root / f"{run_id}_{source_name}"
        cmd = [
            sys.executable,
            str(script),
            "--image", str(img),
            "--models", str(models),
            "--output", str(out_dir),
            "--curve-count-source", source_name,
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
                    last_error = (proc.stderr or proc.stdout or "nonzero exit").strip()[-800:]
                else:
                    extraction = out_dir / "extraction.json"
                    if extraction.exists():
                        summary, engine = _summarize_extraction(
                            extraction, out_dir, bool(cfg["use_postprocess"])
                        )
                        if summary["n_curves"] > 0:
                            return _result(
                                "extract_curves", params, summary, engine,
                                "MatCurvs 曲线提取成功" + ("（已后处理）" if cfg["use_postprocess"] else ""),
                                status="ok", attempts=total_attempts,
                            )
                        last_error = "extraction.json 中没有曲线"
                    else:
                        last_error = "run_chart.py 未产出 extraction.json"
            except subprocess.TimeoutExpired:
                last_error = f"timeout after {cfg['timeout_sec']}s"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < int(cfg["max_tries"]):
                if not _retryable_process_error(last_error):
                    break
                delay = min(
                    30.0,
                    float(cfg["backoff_sec"]) * (2 ** max(0, attempt - 1)),
                )
                time.sleep(delay + random.uniform(0.0, min(1.0, delay * 0.2)))

    return _degrade(
        params,
        last_error,
        cfg,
        attempts=total_attempts,
        curve_count=curve_count,
        progress_file=progress_file,
        auto_axis_probe=auto_axis_probe,
        semantic_probe=semantic_probe,
    )


def _build_chain(cfg: dict[str, Any], explicit: str | None) -> list[str]:
    if explicit and explicit != "auto":
        return [explicit]
    chain = list(cfg["curve_count_chain"])
    if "auto" in chain:
        chain.remove("auto")
    return chain or ["silhouette"]


def _cached_curve_count(image_path: str, cfg: dict[str, Any]) -> int | None:
    """Read a Qwen/VLM curve count cache keyed by image stem."""

    cache_file = cfg.get("cache_file")
    if not cache_file or _isolated_cache_namespace():
        cache_path = None
    else:
        cache_path = Path(cache_file)
    if cache_path is not None and not cache_path.is_file():
        return None
    image = Path(image_path)
    stem = image.stem
    image_sha256 = hashlib.sha256(image.read_bytes()).hexdigest()
    json_cache_file = (
        _runtime_cache_root()
        / "data/matcurvs_outputs/curve_count_cache.json"
    )
    try:
        json_cache = json.loads(
            json_cache_file.read_text(encoding="utf-8")
        )
    except (FileNotFoundError, json.JSONDecodeError):
        json_cache = {}
    cached = json_cache.get(image_sha256)
    if isinstance(cached, int) and cached >= 1:
        return cached
    if cache_path is None:
        return None
    with cache_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        count_columns = [
            column
            for column in (reader.fieldnames or [])
            if column.endswith("_k") or column in {"k", "curve_count"}
        ]
        if len(count_columns) != 1:
            return None
        for row in reader:
            if row.get("image_id") in {stem, image_sha256}:
                try:
                    value = int(row[count_columns[0]])
                except (TypeError, ValueError):
                    return None
                return value if value >= 1 else None
    return None


def _store_curve_count_cache(image_path: str, count: int) -> None:
    if count < 1:
        return
    path = (
        _runtime_cache_root()
        / "data/matcurvs_outputs/curve_count_cache.json"
    )
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    key = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    cache[key] = int(count)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _semantic_legend_group_count(
    semantics: dict[str, Any],
) -> tuple[int, list[str]]:
    """Count vertically grouped legend entries without calling a VLM.

    OCR sometimes splits one legend line into two adjacent boxes (for example
    ``Delithiated`` + ``LIA`` on the same blue swatch).  Group by colour and
    vertical proximity first, then count groups.  Well-separated entries that
    share a colour remain separate traces.
    """
    if not isinstance(semantics, dict):
        return 0, []
    pool = list(
        semantics.get("label_color_candidates")
        or semantics.get("phase_legend")
        or []
    )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 旧实现把“同色 + 中心 y 相差 7.5% 图高”直接视为图例同一行，结果把
    # 上下排列的两条同色图例（例如灰色 LC-NMC 和 30 cycles）合并成一条。
    # 现在只在“同一行 OCR 文本碎片”时合并：要求 bbox 纵向显著重叠、横向
    # 相邻；同时保留中心 y 极近的退化分支，兼容没有 bbox 的旧语义缓存。
    height = float(semantics.get("image_height") or 500.0)
    same_row_gap = max(8.0, height * 0.018)

    def _bounds(item: dict[str, Any]) -> tuple[float, float, float, float]:
        bbox = item.get("bbox") or []
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                xs = [float(point[0]) for point in bbox]
                ys = [float(point[1]) for point in bbox]
                return min(xs), min(ys), max(xs), max(ys)
            except (TypeError, ValueError, IndexError):
                pass
        x = float(item.get("center_x") or item.get("x") or 0.0)
        y = float(item.get("center_y") or item.get("y") or 0.0)
        return x - 4.0, y - 4.0, x + 4.0, y + 4.0

    def _same_row(
        current: tuple[float, float, float, float],
        previous: tuple[float, float, float, float],
    ) -> bool:
        cx0, cy0, cx1, cy1 = current
        px0, py0, px1, py1 = previous
        overlap = max(0.0, min(cy1, py1) - max(cy0, py0))
        minimum_height = max(1.0, min(cy1 - cy0, py1 - py0))
        horizontal_gap = max(0.0, max(cx0, px0) - min(cx1, px1))
        return bool(
            overlap / minimum_height >= 0.45
            and horizontal_gap <= max(24.0, minimum_height * 1.5)
        )

    groups: list[dict[str, Any]] = []
    for item in sorted(
        (
            value for value in pool
            if isinstance(value, dict)
            and str(value.get("text") or value.get("cleaned_text") or "").strip()
        ),
        key=lambda value: float(
            value.get("center_y") or value.get("y") or 0.0
        ),
    ):
        text = _normalize_material_label(str(
            item.get("text") or item.get("cleaned_text") or ""
        ))
        if not text:
            continue
        y = float(item.get("center_y") or item.get("y") or 0.0)
        color = str(item.get("color_class") or "unknown")
        bounds = _bounds(item)
        if (
            groups
            and groups[-1]["color_class"] == color
            and (
                _same_row(bounds, groups[-1]["bounds"])
                or (
                    not item.get("bbox")
                    and abs(y - groups[-1]["center_y"]) <= same_row_gap
                )
            )
        ):
            group = groups[-1]
            if text.casefold() not in group["text"].casefold():
                group["text"] = f"{group['text']} {text}".strip()
            group["center_y"] = (group["center_y"] + y) / 2.0
            gx0, gy0, gx1, gy1 = group["bounds"]
            bx0, by0, bx1, by1 = bounds
            group["bounds"] = (
                min(gx0, bx0),
                min(gy0, by0),
                max(gx1, bx1),
                max(gy1, by1),
            )
            continue
        groups.append({
            "text": text,
            "center_y": y,
            "color_class": color,
            "bounds": bounds,
        })
    return len(groups), [str(group["text"]) for group in groups]


def _lite_marker_exclusion_boxes(
    semantics: dict[str, Any] | None,
    text_boxes: list[list[float]],
    width: int,
    height: int,
) -> list[list[float]]:
    """构造 marker-only 判定的图例符号排除带。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    图例 swatch 通常在 OCR 文字左侧，而语义层有时只把第一个图例写进
    ``phase_legend``。例如“LMNO / LMNOmic”中第二个彩色标签只在
    ``text_detections`` 里。这里对已确认的图例项和带颜色分类的 OCR 文本
    都向左扩展一条窄带，避免把 swatch 当成额外数据 marker。
    """
    boxes = [[float(value) for value in box[:4]] for box in text_boxes]
    semantics = semantics if isinstance(semantics, dict) else {}
    left_pad = max(20.0, float(width) * 0.045)
    vertical_pad = max(3.0, float(height) * 0.008)
    candidates: list[Any] = list(
        semantics.get("phase_legend")
        or semantics.get("legend_candidates")
        or []
    )
    for item in semantics.get("text_detections") or []:
        if not isinstance(item, dict):
            continue
        color_class = str(item.get("color_class") or "").strip().lower()
        if color_class not in {"", "black", "gray", "grey", "unknown"}:
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # OCR 有时会把彩色数据点/刻度误识别成单个数字（例如红色
            # marker 被读成“1”）。只有包含至少两个字母的图例文字才应
            # 向左扩展 swatch 排除带，否则会把真实曲线 marker 擦掉。
            raw_label = str(
                item.get("cleaned_text")
                or item.get("text")
                or ""
            ).strip()
            label_without_symbols = re.sub(
                r"^[^A-Za-z\u4e00-\u9fff]+",
                "",
                raw_label,
            )
            alpha_characters = sum(
                1
                for character in label_without_symbols
                if character.isalpha()
            )
            if alpha_characters < 2:
                continue
            candidates.append(item)
    for item in candidates:
        box = _detection_box_xyxy(item, width, height)
        if box is None:
            continue
        x0, y0, x1, y1 = (float(value) for value in box)
        boxes.append([
            max(0.0, x0 - left_pad),
            max(0.0, y0 - vertical_pad),
            min(float(width - 1), x1 + vertical_pad),
            min(float(height - 1), y1 + vertical_pad),
        ])
    return boxes


def _deterministic_curve_count(
    image_path: str,
    cfg: dict[str, Any],
    semantics: dict[str, Any] | None = None,
) -> tuple[int | None, dict[str, Any]]:
    """用独立像素轨迹解析 K，图例 OCR 只作为辅助证据。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    旧实现把图例 OCR 行数直接当作硬 K，再交给 Plottracer 按这个 K 提取并
    用同一个 K 做质量放行，存在“错误 K 自我验证”的闭环：OCR 漏掉图例时
    多曲线图会被硬压成 1 条。现在先在**不传曲线数提示**的情况下运行一次
    轻量确定性追踪，用真实像素轨迹数作为独立候选；图例只记录为佐证。
    仅当像素追踪完全失败时，才依次回退到 XPS survey、图例行数和颜色估计。
    """
    semantics = semantics if isinstance(semantics, dict) else {}
    figure_kind = str(semantics.get("figure_kind") or "")
    technique = str(semantics.get("technique") or "")
    legend_count, legend_labels = _semantic_legend_group_count(semantics)

    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 汇总与 lite 引擎相同的轻量语义文本，供参考棒/JCPDS 判定使用。只传
    # 短文本，不把整份 OCR 结果序列化进 CV 引擎。
    semantic_texts: list[str] = []
    for key in ("series_labels", "labels", "ocr_texts"):
        raw_values = semantics.get(key) or []
        if isinstance(raw_values, (list, tuple)):
            semantic_texts.extend(
                str(value).strip()
                for value in raw_values
                if str(value).strip()
            )
    for legend_item in semantics.get("phase_legend") or []:
        if isinstance(legend_item, dict):
            value = (
                legend_item.get("text")
                or legend_item.get("raw_text")
                or legend_item.get("cleaned_text")
                or ""
            )
        else:
            value = legend_item
        if str(value).strip():
            semantic_texts.append(str(value).strip())

    independent_count: int | None = None
    independent_error = ""
    independent_rejected = 0
    independent_confidence = 0.0
    count_evidence: dict[str, Any] = {}
    reference_geometry: dict[str, Any] = {}
    try:
        from matcurvs_patch.lite_engine import extract as lite_extract

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(str(image_path))
        height, width = image.shape[:2]
        boxes: list[list[float]] = []
        for item in semantics.get("text_detections") or []:
            if not isinstance(item, dict):
                continue
            box = _detection_box_xyxy(item, width, height)
            if box is not None:
                boxes.append([float(value) for value in box])
        lite_result = lite_extract(
            str(image_path),
            n_curves=None,
            exclude_boxes=boxes or None,
            marker_exclude_boxes=(
                _lite_marker_exclusion_boxes(
                    semantics,
                    boxes,
                    width,
                    height,
                )
                or None
            ),
            trace_side=_trace_side_for_figure(figure_kind),
            split_parallel_traces=(figure_kind == "xps_deconvolution"),
            figure_kind=figure_kind,
            series_labels=semantic_texts,
        )
        lite_metadata = lite_result.get("metadata")
        if isinstance(lite_metadata, dict) and isinstance(
            lite_metadata.get("count_evidence"),
            dict,
        ):
            count_evidence = dict(lite_metadata["count_evidence"])
        reference_geometry = _reference_stick_geometry_evidence(
            lite_result
        )
        raw_curves = [
            dict(curve, coordinate_space="pixel")
            for curve in lite_result.get("curves") or []
        ]
        kept_curves, rejected_curves = _filter_curve_fragments(
            raw_curves,
            figure_kind=figure_kind,
            image_height=height,
            image=image,
        )
        independent_rejected = len(rejected_curves)
        if 1 <= len(kept_curves) <= 20:
            independent_count = len(kept_curves)
            curve_confidences = [
                float(item.get("confidence") or 0.0)
                for item in kept_curves
                if isinstance(item, dict)
            ]
            curve_confidences = [
                value for value in curve_confidences
                if np.isfinite(value) and value > 0.0
            ]
            independent_confidence = (
                float(np.clip(np.median(curve_confidences), 0.55, 0.96))
                if curve_confidences
                else 0.86
            )
    except Exception as exc:
        independent_error = f"{type(exc).__name__}: {exc}"

    if independent_count is not None:
        agreement = independent_count == legend_count
        arbiter_evidence: list[dict[str, Any]] = [{
            "source": "independent_lite_tracks",
            "count": independent_count,
            "confidence": independent_confidence,
        }]
        if 1 <= legend_count <= 20:
            arbiter_evidence.append({
                "source": "legend_ocr",
                "count": int(legend_count),
                "confidence": 0.78,
            })
        cv_estimate = count_evidence.get("cv_estimate")
        if isinstance(cv_estimate, dict):
            try:
                cv_count = int(cv_estimate.get("count") or 0)
            except (TypeError, ValueError):
                cv_count = 0
            if 1 <= cv_count <= 20:
                arbiter_evidence.append({
                    "source": "cv_hue",
                    "count": cv_count,
                    "confidence": float(cv_estimate.get("confidence") or 0.72),
                })
        try:
            structural_capacity = int(count_evidence.get("structural_capacity") or 0)
        except (TypeError, ValueError):
            structural_capacity = 0
        if 2 <= structural_capacity <= 20:
            arbiter_evidence.append({
                "source": "structural_capacity",
                "count": structural_capacity,
                "confidence": 0.62,
            })
        arbiter = arbitrate_curve_count_candidates(arbiter_evidence)
        selected_count = int(arbiter.get("selected") or independent_count)
        selected_source = (
            "independent_lite_tracks"
            if selected_count == independent_count
            else "evidence_arbitrated_auto_k"
        )
        if selected_count == independent_count:
            resolution_confidence = (
                min(0.97, independent_confidence + 0.04)
                if agreement
                else independent_confidence
            )
            resolution_basis = "pixel_tracks_without_count_hint"
        else:
            resolution_confidence = min(
                0.94,
                max(0.62, float(arbiter.get("selected_score") or 0.0) / 3.0),
            )
            resolution_basis = (
                f"multi_source_consensus_override_from_{independent_count}"
            )
        return selected_count, {
            "count": selected_count,
            "selected_count": selected_count,
            "source": selected_source,
            "confidence": resolution_confidence,
            "basis": resolution_basis,
            "legend_candidate": int(legend_count),
            "legend_labels": legend_labels,
            "rejected_fragments": int(independent_rejected),
            "count_evidence": count_evidence,
            "auto_k_arbiter": arbiter,
            "reference_stick_geometry": reference_geometry,
        }

    # 像素追踪失败时才使用语义规则兜底；不能把单一 survey 规则放在前面，
    # 因为同一张 survey 图可能叠加多条深度/循环谱线。
    if figure_kind == "xps_survey":
        return 1, {
            "count": 1,
            "source": "semantic_rule",
            "confidence": 0.80,
            "basis": "xps_survey_fallback_single_trace",
            "independent_error": independent_error,
            "reference_stick_geometry": reference_geometry,
        }

    if figure_kind != "xps_deconvolution" and 1 <= legend_count <= 8:
        return legend_count, {
            "count": legend_count,
            "source": "semantic_legend_rows",
            "confidence": 0.78,
            "basis": "legend_fallback_after_pixel_trace_failure",
            "legend_labels": legend_labels,
            "independent_error": independent_error,
            "reference_stick_geometry": reference_geometry,
        }

    try:
        from matcurvs_patch.lite_engine import (
            detect_plot_area,
            estimate_curve_count,
        )

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(str(image_path))
        x0, y0, x1, y1 = detect_plot_area(image)
        roi = image[y0:y1, x0:x1]
        boxes: list[list[float]] = []
        height, width = image.shape[:2]
        for item in semantics.get("text_detections") or []:
            if not isinstance(item, dict):
                continue
            box = _detection_box_xyxy(item, width, height)
            if box is None:
                continue
            bx0, by0, bx1, by1 = box
            boxes.append([
                float(bx0 - x0),
                float(by0 - y0),
                float(bx1 - x0),
                float(by1 - y0),
            ])
        estimate = estimate_curve_count(roi, exclude_boxes=boxes)
    except Exception as exc:
        return None, {
            "count": None,
            "source": "deterministic_unavailable",
            "confidence": 0.0,
            "basis": (
                f"{type(exc).__name__}: {exc}; "
                f"independent_trace_error={independent_error}"
            ),
        }

    hue_count = int(estimate.get("hue_group_count") or 0)
    achromatic = int(estimate.get("achromatic_trace_count") or 0)
    if figure_kind == "xps_deconvolution":
        count = max(1, int(estimate.get("count") or 0))
        basis = "deconvolution_hue_groups"
        confidence = min(0.9, float(estimate.get("confidence") or 0.0))
    elif figure_kind in _TRANSMITTANCE_FIGURE_KINDS:
        count = max(1, hue_count or 1)
        basis = (
            "transmittance_single_or_coloured_trace"
            if figure_kind == "uv_vis_transmittance"
            else "ftir_single_or_coloured_trace"
        )
        confidence = 0.80 if hue_count <= 1 else 0.72
    elif hue_count > 0:
        count = hue_count + (1 if achromatic == 1 else 0)
        basis = "hue_peaks_plus_single_achromatic_trace"
        confidence = min(0.88, float(estimate.get("confidence") or 0.0))
    elif achromatic > 0:
        count = 1
        basis = "single_achromatic_trace"
        confidence = 0.82
    else:
        count = None
        basis = str(estimate.get("basis") or "insufficient_colour_evidence")
        confidence = 0.0
    return count, {
        "count": count,
        "source": "deterministic_cv",
        "confidence": round(float(confidence), 4),
        "basis": basis,
        "technique": technique or "Generic",
        "hue_group_count": hue_count,
        "achromatic_trace_count": achromatic,
        "legend_candidate": int(legend_count),
        "independent_error": independent_error,
        "reference_stick_geometry": reference_geometry,
    }


def _plottracer_quality(
    image_path: str,
    extracted: dict,
    expected_curves: int,
) -> dict[str, Any]:
    """Conservative quality gate for normalized Plottracer candidates."""
    curves = list(extracted.get("curves") or [])
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    width = int(image.shape[1]) if image is not None else 0
    point_counts = [
        len(curve.get("pixel_points") or [])
        for curve in curves
    ]
    x_spans = []
    for curve in curves:
        points = curve.get("pixel_points") or []
        if points:
            xs = [float(point[0]) for point in points]
            x_spans.append(max(xs) - min(xs))
        else:
            x_spans.append(0.0)
    minimum_span = width * 0.10 if width else 0.0
    passed = bool(
        curves
        and len(curves) == int(expected_curves)
        and all(count >= 8 for count in point_counts)
        and all(span >= minimum_span for span in x_spans)
    )
    reasons = []
    if len(curves) != int(expected_curves):
        reasons.append(
            f"curve_count={len(curves)}/{int(expected_curves)}"
        )
    if any(count < 8 for count in point_counts):
        reasons.append("insufficient_points")
    if any(span < minimum_span for span in x_spans):
        reasons.append("insufficient_x_coverage")
    return {
        "passed": passed,
        "expected_curves": int(expected_curves),
        "recovered_curves": len(curves),
        "point_counts": point_counts,
        "x_spans": [round(float(value), 3) for value in x_spans],
        "minimum_x_span": round(float(minimum_span), 3),
        "reasons": reasons,
    }


def _instance_router_requires_foreground_rescue(
    instance_router: dict[str, Any] | None,
) -> bool:
    """Return True when the independent instance model disagrees on curve K.

    Plottracer's own quality gate only checks K, point count and x coverage.
    When the independent instance router cannot recover the same K, one
    geometry-only trace can still look plausible while an identity is lost.
    This condition is deliberately narrow: generic router outages or score
    decisions do not trigger an expensive foreground rerun.
    """
    if not isinstance(instance_router, dict):
        return False
    if instance_router.get("status") != "error":
        return False
    error = str(instance_router.get("error") or "")
    return "instance curve count mismatch" in error


def _trained_foreground_quality(
    curves: list[dict[str, Any]],
    expected_curves: int,
) -> dict[str, Any]:
    """对 trained-foreground 候选执行独立曲线数与点数门禁。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    旧救援链只要前景模型返回至少一条曲线就直接接受，即使独立像素追踪
    已给出 2 条而前景只分出 1 条；这会让并发下 Plottracer 偶发失败后的
    降级结果悄然丢曲线。门禁失败必须抛错并继续到 lite 引擎。
    """
    curve_count = len(curves)
    point_counts = [
        len(_curve_pixel_points(curve))
        for curve in curves
        if isinstance(curve, dict)
    ]
    reasons: list[str] = []
    if curve_count != int(expected_curves):
        reasons.append(
            f"curve_count={curve_count}/{int(expected_curves)}"
        )
    if any(count < 8 for count in point_counts):
        reasons.append("insufficient_points")
    return {
        "passed": bool(
            curve_count == int(expected_curves)
            and curve_count > 0
            and all(count >= 8 for count in point_counts)
        ),
        "expected_curves": int(expected_curves),
        "recovered_curves": curve_count,
        "point_counts": point_counts,
        "reasons": reasons,
    }


def _curve_fragment_metrics(
    curve: dict[str, Any],
    *,
    image_height: int,
) -> dict[str, Any]:
    """Compute reusable geometry evidence for one curve candidate.

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    曲线过滤与证据融合必须使用同一套几何口径。这里把点跨度、列覆盖、
    近水平占比和远端离群分布集中计算一次，供碎片过滤与候选预过滤共用；
    全部特征只来自候选点与图高，不读取文件名、哈希或样本标注。
    """
    points = _curve_pixel_points(curve)
    if points:
        array = np.asarray(points, dtype=float)
        xs = array[:, 0]
        ys = array[:, 1]
        x_span = float(np.ptp(xs))
        y_span = float(np.ptp(ys))
        rounded_ys = np.round(ys, 1)
        _, y_counts = np.unique(rounded_ys, return_counts=True)
        repeated_y_fraction = float(np.max(y_counts)) / max(1, len(ys))
        y_p10, y_p90 = np.percentile(ys, [10, 90])
        central_y_span = float(y_p90 - y_p10)
        median_y = float(np.median(ys))
        far_threshold = max(2.0, float(image_height) * 0.01)
        far_mask = (
            (ys < float(y_p10) - far_threshold)
            | (ys > float(y_p90) + far_threshold)
        )
        far_fraction = float(np.mean(far_mask))
        near_median_fraction = float(np.mean(
            np.abs(ys - median_y)
            <= max(3.0, float(image_height) * 0.01)
        ))
        far_xs = xs[far_mask]
        if len(far_xs):
            far_x_span_fraction = float(
                np.ptp(far_xs) / max(1.0, x_span)
            )
            edge_margin = max(3.0, x_span * 0.03)
            far_edge_fraction = float(np.mean(
                (far_xs - float(np.min(xs)) <= edge_margin)
                | (float(np.max(xs)) - far_xs <= edge_margin)
            ))
        else:
            far_x_span_fraction = 0.0
            far_edge_fraction = 0.0
        unique_x = sorted({round(float(value), 3) for value in xs})
        # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 只按“相对主曲线 span 小于 25%”判断会把 EIS 的小半圆、局部
        # XPS 拟合峰等真实短曲线误删。连续密度和最大列缺口是更可靠的
        # 曲线结构证据：真实骨架每列最多一个点，OCR 碎片的列覆盖很稀疏。
        column_density = (
            len(unique_x) / (x_span + 1.0) if x_span > 0 else 0.0
        )
        if len(unique_x) >= 2:
            x_gaps = [
                right - left
                for left, right in zip(unique_x, unique_x[1:])
            ]
            max_x_gap = max(x_gaps)
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 统计连续 x 列的段长（允许抗锯齿造成 1px 间隙）。真实曲线
            # 即使被其他颜色或文字遮挡，通常仍会保留两段足够长的连续
            # 轨迹；OCR 碎片/残余坐标轴往往只有一个主段，其余只是零散
            # 小段。该形态指标用于避免把真实局部曲线当成低置信碎片删掉。
            run_lengths: list[int] = []
            run_start = previous_x = unique_x[0]
            for current_x in unique_x[1:]:
                if current_x - previous_x > 1.01:
                    run_lengths.append(
                        int(round(previous_x - run_start)) + 1
                    )
                    run_start = current_x
                previous_x = current_x
            run_lengths.append(
                int(round(previous_x - run_start)) + 1
            )
            run_lengths.sort(reverse=True)
            longest_run = float(run_lengths[0])
            second_longest_run = float(
                run_lengths[1] if len(run_lengths) >= 2 else 0
            )
        else:
            max_x_gap = x_span
            longest_run = float(len(unique_x))
            second_longest_run = 0.0
        # 沿线逐列中位数统计大幅纵向跳变比例：真实尖峰也会跳变，但不会
        # 像“插图/色块 + 平坦参考基线”那样同时出现大量回跳、列缺口和
        # 重复基线。该特征只依赖像素几何，和具体样品/坐标无关。
        if len(unique_x) >= 2:
            columns: dict[float, list[float]] = {}
            for x_value, y_value in zip(xs, ys):
                columns.setdefault(round(float(x_value), 1), []).append(
                    float(y_value)
                )
            ordered_y = np.asarray([
                float(np.median(columns[key]))
                for key in sorted(columns)
            ], dtype=float)
            if len(ordered_y) >= 2:
                step_threshold = max(6.0, float(image_height) * 0.10)
                large_step_fraction = float(np.mean(
                    np.abs(np.diff(ordered_y)) > step_threshold
                ))
            else:
                large_step_fraction = 0.0
        else:
            large_step_fraction = 0.0
    else:
        x_span = 0.0
        y_span = 0.0
        column_density = 0.0
        max_x_gap = 0.0
        longest_run = 0.0
        second_longest_run = 0.0
        large_step_fraction = 0.0
        repeated_y_fraction = 0.0
        central_y_span = 0.0
        far_fraction = 0.0
        near_median_fraction = 0.0
        far_x_span_fraction = 0.0
        far_edge_fraction = 0.0
    confidence = curve.get("confidence")
    colored_fraction = curve.get("colored_fraction")
    if not isinstance(colored_fraction, (int, float)):
        declared_color = str(curve.get("color_class") or "").strip().lower()
        if declared_color in {
            "blue", "cyan", "green", "red", "orange", "purple",
            "magenta", "yellow", "brown", "pink",
        }:
            colored_fraction = 1.0
        elif declared_color in {"black", "gray", "grey", "white"}:
            colored_fraction = 0.0
        else:
            colored_fraction = None
        signature = curve.get("color_signature") or []
        if colored_fraction is None and isinstance(signature, (list, tuple)) and len(signature) >= 2:
            # 兼容旧曲线结构：LAB 的 a/b 通道距离 128 越远越能说明它
            # 是真实彩色轨迹，而不是黑灰坐标轴/文字碎片。
            chroma_channels = (
                signature[1:3] if len(signature) >= 3 else signature[:2]
            )
            chroma_distance = max(
                abs(float(channel) - 128.0)
                for channel in chroma_channels
            )
            colored_fraction = 1.0 if chroma_distance >= 8.0 else 0.0
        elif colored_fraction is None:
            colored_fraction = 0.0
    return {
        "marker_only": curve.get("trace_kind") == "marker_only",
        "n": float(len(points)),
        "x_span": float(x_span),
        "y_span": float(y_span),
        "column_density": float(column_density),
        "max_x_gap": float(max_x_gap),
        "longest_run": float(longest_run),
        "second_longest_run": float(second_longest_run),
        "large_step_fraction": float(large_step_fraction),
        "repeated_y_fraction": float(repeated_y_fraction),
        "central_y_span": float(central_y_span),
        "far_fraction": float(far_fraction),
        "near_median_fraction": float(near_median_fraction),
        "far_x_span_fraction": float(far_x_span_fraction),
        "far_edge_fraction": float(far_edge_fraction),
        "colored_fraction": float(colored_fraction),
        "confidence": (
            float(confidence)
            if isinstance(confidence, (int, float))
            else None
        ),
    }


def _is_sparse_axis_excursion(
    item: dict[str, Any],
    *,
    image_height: int,
    max_x_span: float,
) -> bool:
    """Detect a residual horizontal axis plus a tiny isolated end excursion."""
    if item["marker_only"]:
        return False
    if item["y_span"] < max(12.0, float(image_height) * 0.04):
        return False
    if item["central_y_span"] > max(3.0, float(image_height) * 0.01):
        return False
    if item["x_span"] < max(24.0, float(max_x_span) * 0.50):
        return False
    if item["far_fraction"] <= 0.0 or item["far_fraction"] > 0.06:
        return False
    # 原规则覆盖“严水平底轴 + 若干分散离群点”。
    if item["far_fraction"] <= 0.03 and item["repeated_y_fraction"] >= 0.85:
        return True
    # ##20261218 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # JPEG/抗锯齿会让轴线在 0.5px 范围内抖动，单一 y 值重复率可降到
    # 60% 左右。此时用“绝大多数点贴近中位线 + 少量远端点集中在轨迹
    # 端点”判据，避免漏掉“底轴 + 最右短竖钩”的假曲线；正常含峰曲线
    # 的远端点会分布在多个 x 段，不满足跨度与边缘集中两个条件。
    # 左/右竖轴与底轴粘连时，边缘离群点可略高于 3%；只要 96% 以上点
    # 贴近水平中位线且所有离群点仍局限在边缘 10% 横跨内，就仍是轴残段。
    return bool(
        item["near_median_fraction"] >= 0.96
        and item["far_x_span_fraction"] <= 0.10
        and item["far_edge_fraction"] >= 0.80
    )


def _curve_candidate_prefilter_reason(
    curve: dict[str, Any],
    *,
    image_height: int,
    max_x_span: float,
    allow_flat_prune: bool,
    metric: dict[str, Any] | None = None,
) -> str | None:
    """Reject only clear structural artifacts before evidence fusion.

    ##20261218 qing.zhou [PROJECT-ONLY] [QUALITY]
    证据融合过去先选满 K 条、再由后处理删碎片，导致假轴线可能把整次
    融合拖进回滚。这里只提前剔除单条即可确定的轴残段/近水平参考线；
    低置信短曲线、局部真实谱线和空心 marker 都不在这里误删。
    """
    item = metric or _curve_fragment_metrics(
        curve,
        image_height=image_height,
    )
    if item["marker_only"]:
        return None
    if _is_sparse_axis_excursion(
        item,
        image_height=image_height,
        max_x_span=max_x_span,
    ):
        return "sparse_axis_excursion"
    flat_threshold = max(4.0, float(image_height) * 0.01)
    if (
        allow_flat_prune
        and item["x_span"] >= max(24.0, float(max_x_span) * 0.35)
        and item["y_span"] <= flat_threshold
        and item["central_y_span"] <= 1.0
        and item["repeated_y_fraction"] >= 0.90
        and item["near_median_fraction"] >= 0.98
    ):
        return "near_flat_reference_trace"
    return None


def _curve_column_profile(
    curve: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compress one raster trajectory to sorted (x, median-y) columns.

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    重叠去重只比较同一 x 列上的纵向位置，不使用文件名或样本坐标。每个
    x 列先取中位数，可消除骨架毛刺又把点数差异归一化到共同的列空间。
    """
    points = _curve_pixel_points(curve)
    if len(points) < 2:
        return None
    columns: dict[float, list[float]] = {}
    for x, y in points:
        columns.setdefault(round(float(x), 1), []).append(float(y))
    if len(columns) < 2:
        return None
    xs = np.asarray(sorted(columns), dtype=float)
    ys = np.asarray(
        [float(np.median(columns[key])) for key in xs],
        dtype=float,
    )
    return xs, ys


def _spectral_label_identity(curve: dict[str, Any]) -> str:
    """Return a stable label identity for duplicate-trace comparison.

    ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    独立曲线即使形状接近，只要图例名称不同（例如 Sim/Exp、不同样品名），
    也不能合并。这里把自动生成的占位名统一为空串，让“同一占位谱被前景
    分割成两条”能够被识别；真实图例名仍保留并参与比较。
    """
    raw = curve.get("label") or curve.get("series_label") or ""
    text = re.sub(r"\s+", " ", str(raw).strip()).casefold()
    if not text:
        return ""
    placeholder_patterns = (
        r"(?:curve|series|line|component|spectrum)[_ -]?\d*",
        r"(?:样品谱|样品曲线|谱线|曲线)[_ -]?\d*",
        # 上游 Plottracer/融合候选会用纯序号作为临时标签；_apply_curve_labels
        # 与导出层同样把 "1"/"2" 视为占位名，而不是真实图例身份。
        r"\d+(?:\.\d+)?",
    )
    if any(re.fullmatch(pattern, text) for pattern in placeholder_patterns):
        return ""
    return text


def _curve_rows_with_optional_axes(
    curve: dict[str, Any],
) -> list[tuple[float, float, float | None, float | None]]:
    """Join raster points with their optional calibrated x counterpart."""
    def finite_pairs(value: Any) -> list[tuple[float, float]]:
        pairs: list[tuple[float, float]] = []
        if not isinstance(value, (list, tuple)):
            return pairs
        for point in value:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                left = float(point[0])
                right = float(point[1])
            except (TypeError, ValueError):
                continue
            if np.isfinite(left) and np.isfinite(right):
                pairs.append((left, right))
        return pairs

    pixel_points = _curve_pixel_points(curve)
    coupled = finite_pairs(curve.get("x_real_y_pixel_points"))
    real_points = finite_pairs(curve.get("real_points"))
    coupled_axis = coupled if len(coupled) == len(pixel_points) else []
    real_axis = real_points if len(real_points) == len(pixel_points) else []
    rows: list[tuple[float, float, float | None, float | None]] = []
    for index, (pixel_x, pixel_y) in enumerate(pixel_points):
        real_x: float | None = None
        real_y: float | None = None
        if coupled_axis:
            real_x, real_y = coupled_axis[index]
        elif real_axis:
            real_x, real_y = real_axis[index]
        rows.append((float(pixel_x), float(pixel_y), real_x, real_y))
    return rows


def _merge_sparse_spectral_peaks_into_baseline(
    curves: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    *,
    figure_kind: str,
    image_height: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Merge a sparse XRD/XPS/Raman peak fragment into one dense baseline.

    ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    细尖峰 XRD 图常被骨架追踪拆成“密集低幅基线 + 少量孤立峰点”。后者
    物理上不是第二条谱线，直接删除会丢掉峰。仅当两轨迹落在同一 x 区间、
    稀疏轨迹点数很少且全部位于密集基线同侧上方时，把峰点并回基线并只
    输出一条合成轨迹。离散 marker、参考棒以及大量点组成的独立曲线均
    不会被此规则吞并。
    """
    normalized_kind = str(figure_kind or "").lower()
    spectral_kinds = (
        normalized_kind in {
            "xps_spectrum",
            "xps_survey",
            "xps_depth_profile",
            "xrd_pattern",
            "xrd_rocking_curve",
            "raman_spectrum",
        }
        or normalized_kind.startswith(("xafs", "uv_", "ftir_"))
    )
    if (
        len(curves) < 2
        or not spectral_kinds
        or normalized_kind == "xps_deconvolution"
    ):
        return list(curves), []

    profiles = [_curve_column_profile(curve) for curve in curves]
    max_span = max((item["x_span"] for item in metrics), default=0.0)
    best: tuple[tuple[float, float, float], int, int, dict[str, float]] | None = None
    dense_cap = max(20.0, float(image_height) * 0.12)
    for dense_index, dense_item in enumerate(metrics):
        dense_profile = profiles[dense_index]
        if (
            dense_item["marker_only"]
            or dense_profile is None
            or dense_item["n"] < 64
            or dense_item["column_density"] < 0.55
            or dense_item["x_span"] < max_span * 0.60
            or dense_item["y_span"] > dense_cap
        ):
            continue
        dense_curve = curves[dense_index]
        if dense_curve.get("trace_kind") in {
            "reference_sticks",
            "marker_only",
            "bragg_ticks",
        }:
            continue
        dense_x, dense_y = dense_profile
        for sparse_index, sparse_item in enumerate(metrics):
            sparse_profile = profiles[sparse_index]
            if sparse_index == dense_index or sparse_profile is None:
                continue
            sparse_curve = curves[sparse_index]
            if (
                sparse_item["marker_only"]
                or sparse_curve.get("trace_kind") in {
                    "reference_sticks",
                    "marker_only",
                    "bragg_ticks",
                }
                or sparse_item["n"] < 4
                or sparse_item["n"] > max(24.0, dense_item["n"] * 0.08)
                or sparse_item["column_density"] > 0.10
                or sparse_item["x_span"] < dense_item["x_span"] * 0.60
            ):
                continue
            sparse_x, sparse_y = sparse_profile
            inside = (
                (sparse_x >= float(dense_x[0]) - 2.0)
                & (sparse_x <= float(dense_x[-1]) + 2.0)
            )
            inside_fraction = float(np.mean(inside))
            if inside_fraction < 0.85:
                continue
            expected_y = np.interp(
                sparse_x[inside],
                dense_x,
                dense_y,
            )
            peak_lift = expected_y - sparse_y[inside]
            same_side_fraction = float(np.mean(
                peak_lift >= max(2.0, float(image_height) * 0.005)
            ))
            median_lift = float(np.median(peak_lift))
            if (
                same_side_fraction < 0.85
                or median_lift < max(5.0, float(image_height) * 0.015)
            ):
                continue
            score = (
                same_side_fraction,
                median_lift,
                inside_fraction,
            )
            evidence = {
                "inside_fraction": inside_fraction,
                "same_side_fraction": same_side_fraction,
                "median_peak_lift_px": median_lift,
            }
            if best is None or score > best[0]:
                best = (score, dense_index, sparse_index, evidence)

    if best is None:
        return list(curves), []

    _, dense_index, sparse_index, evidence = best
    dense_curve = curves[dense_index]
    sparse_curve = curves[sparse_index]
    dense_rows = _curve_rows_with_optional_axes(dense_curve)
    sparse_rows = _curve_rows_with_optional_axes(sparse_curve)
    merged_rows = sorted(
        dense_rows + sparse_rows,
        key=lambda row: (row[0], row[1]),
    )
    merged = dict(dense_curve)
    for key in ("pixel_points", "pixel_coordinates", "points"):
        merged.pop(key, None)
    merged["pixel_points"] = [[row[0], row[1]] for row in merged_rows]
    coordinate_space = str(
        dense_curve.get("coordinate_space")
        or sparse_curve.get("coordinate_space")
        or ""
    )
    if coordinate_space == "x_real_y_pixel":
        merged["x_real_y_pixel_points"] = [
            [row[2], row[3]]
            for row in merged_rows
            if row[2] is not None and row[3] is not None
        ]
        merged["real_points"] = []
    elif coordinate_space == "real":
        merged["real_points"] = [
            [row[2], row[3]]
            for row in merged_rows
            if row[2] is not None and row[3] is not None
        ]
        merged["x_real_y_pixel_points"] = []
    merged["merged_sparse_spectral_peaks"] = {
        "schema_version": "matcurvs/sparse-peak-baseline-merge/v1",
        "baseline_points": len(dense_rows),
        "peak_fragment_points": len(sparse_rows),
        "merged_points": len(merged_rows),
        **evidence,
    }
    merged_curves = [
        merged if index == dense_index else curve
        for index, curve in enumerate(curves)
        if index != sparse_index
    ]
    merged_audit = [{
        "reason": "merged_sparse_spectral_peaks",
        **metrics[sparse_index],
        "merged_into_curve_index": dense_index + 1,
        **evidence,
    }]
    return merged_curves, merged_audit


def _curve_active_mask(profile_y: np.ndarray) -> np.ndarray:
    """Mark the higher-amplitude portion of a peak-up or peak-down trace."""
    if len(profile_y) < 4:
        return np.zeros(len(profile_y), dtype=bool)
    y_min = float(np.min(profile_y))
    y_max = float(np.max(profile_y))
    span = y_max - y_min
    if span <= 1.0:
        return np.zeros(len(profile_y), dtype=bool)
    low_edge = float(np.mean(profile_y <= y_min + span * 0.15))
    high_edge = float(np.mean(profile_y >= y_max - span * 0.15))
    if high_edge >= low_edge:
        return (y_max - profile_y) >= span * 0.30
    return (profile_y - y_min) >= span * 0.30


def _curve_pair_overlap_evidence(
    candidate: tuple[np.ndarray, np.ndarray],
    reference: tuple[np.ndarray, np.ndarray],
    *,
    image_height: int,
) -> dict[str, Any] | None:
    """Measure how closely a shorter candidate follows one longer curve."""
    candidate_x, candidate_y = candidate
    reference_x, reference_y = reference
    left = max(float(candidate_x[0]), float(reference_x[0]))
    right = min(float(candidate_x[-1]), float(reference_x[-1]))
    if right - left < 3.0:
        return None
    selected = (candidate_x >= left) & (candidate_x <= right)
    if int(selected.sum()) < 4:
        return None
    sampled_x = candidate_x[selected]
    sampled_y = candidate_y[selected]
    expected_y = np.interp(sampled_x, reference_x, reference_y)
    distance = np.abs(sampled_y - expected_y)
    tolerance = max(8.0, float(image_height) * 0.025)
    near_tolerance = max(12.0, float(image_height) * 0.035)
    correlation = 0.0
    if (
        float(np.std(sampled_y)) > 1e-6
        and float(np.std(expected_y)) > 1e-6
    ):
        correlation = float(np.corrcoef(sampled_y, expected_y)[0, 1])
        if not np.isfinite(correlation):
            correlation = 0.0
    candidate_span = max(1.0, float(candidate_x[-1] - candidate_x[0]))
    return {
        "overlap_ratio": float((right - left) / candidate_span),
        "contained": bool(
            float(candidate_x[0]) >= float(reference_x[0]) - 2.0
            and float(candidate_x[-1]) <= float(reference_x[-1]) + 2.0
        ),
        "coverage": float(np.mean(distance <= tolerance)),
        "near_coverage": float(np.mean(distance <= near_tolerance)),
        "median_distance": float(np.median(distance)),
        "p90_distance": float(np.percentile(distance, 90)),
        "shape_correlation": correlation,
    }


def _same_source_noisy_trace_evidence(
    left_profile: tuple[np.ndarray, np.ndarray],
    right_profile: tuple[np.ndarray, np.ndarray],
    *,
    image_height: int,
) -> dict[str, Any] | None:
    """Detect two interleaving traces produced from one noisy spectral line.

    ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    高频噪声 XRD/谱线的上下边缘常被骨架追踪拆成两条相邻曲线：二者覆盖同一
    x 区间、共享近似的中点与 y 包络，并反复互相穿插，而不是稳定上下分离。
    该证据用于识别“单谱重复轨迹”，不用于堆叠谱、Rietveld Sim/Exp 或
    不同颜色的 XPS 拟合组分；调用方还要求同一标签身份与颜色兼容。
    """
    left_x, left_y = left_profile
    right_x, right_y = right_profile
    if len(left_x) < 8 or len(right_x) < 8:
        return None
    left_span = float(left_x[-1] - left_x[0])
    right_span = float(right_x[-1] - right_x[0])
    if left_span <= 2.0 or right_span <= 2.0:
        return None
    overlap_left = max(float(left_x[0]), float(right_x[0]))
    overlap_right = min(float(left_x[-1]), float(right_x[-1]))
    overlap_span = overlap_right - overlap_left
    max_span = max(left_span, right_span)
    if overlap_span <= 2.0 or overlap_span / max_span < 0.72:
        return None
    sample_mask = (left_x >= overlap_left) & (left_x <= overlap_right)
    if int(sample_mask.sum()) < 12:
        return None
    sampled_x = left_x[sample_mask]
    sampled_left = left_y[sample_mask]
    sampled_right = np.interp(sampled_x, right_x, right_y)
    height = max(1.0, float(image_height))
    left_interval = (float(np.min(sampled_left)), float(np.max(sampled_left)))
    right_interval = (float(np.min(sampled_right)), float(np.max(sampled_right)))
    both_span = max(left_interval[1], right_interval[1]) - min(
        left_interval[0], right_interval[0]
    )
    intersection = max(
        0.0,
        min(left_interval[1], right_interval[1])
        - max(left_interval[0], right_interval[0]),
    )
    y_interval_iou = intersection / both_span if both_span > 0 else 0.0
    delta = sampled_left - sampled_right
    median_y_delta = abs(
        float(np.median(sampled_left) - np.median(sampled_right))
    ) / height
    median_abs_delta = float(np.median(np.abs(delta))) / height
    p90_abs_delta = float(np.percentile(np.abs(delta), 90)) / height
    deadband = max(1.0, height * 0.002)
    signs = np.where(delta > deadband, 1, np.where(delta < -deadband, -1, 0))
    nonzero = signs[signs != 0]
    if len(nonzero) < 8:
        return None
    positive_fraction = float(np.mean(nonzero > 0))
    sign_balance = min(positive_fraction, 1.0 - positive_fraction)
    sign_changes = int(np.sum(np.abs(np.diff(nonzero)) > 0))
    left_y_span = float(np.ptp(sampled_left)) / height
    right_y_span = float(np.ptp(sampled_right)) / height
    if (
        y_interval_iou < 0.55
        or median_y_delta > 0.06
        or median_abs_delta > 0.16
        or p90_abs_delta > 0.30
        or sign_balance < 0.15
        or sign_changes < 2
        or min(left_y_span, right_y_span) < 0.06
    ):
        return None
    return {
        "x_overlap_span_fraction": round(overlap_span / max_span, 4),
        "y_interval_iou": round(y_interval_iou, 4),
        "median_y_delta_norm": round(median_y_delta, 4),
        "median_abs_delta_norm": round(median_abs_delta, 4),
        "p90_abs_delta_norm": round(p90_abs_delta, 4),
        "sign_balance": round(sign_balance, 4),
        "sign_changes": sign_changes,
    }


def _curve_union_overlap_evidence(
    candidate: tuple[np.ndarray, np.ndarray],
    references: list[tuple[np.ndarray, np.ndarray]],
    *,
    image_height: int,
) -> dict[str, Any] | None:
    """Measure whether a candidate has any unique trajectory outside others."""
    candidate_x, candidate_y = candidate
    nearest = np.full(len(candidate_x), np.inf, dtype=float)
    for reference_x, reference_y in references:
        covered = (
            (candidate_x >= float(reference_x[0]))
            & (candidate_x <= float(reference_x[-1]))
        )
        if not np.any(covered):
            continue
        expected_y = np.interp(
            candidate_x[covered],
            reference_x,
            reference_y,
        )
        nearest[covered] = np.minimum(
            nearest[covered],
            np.abs(candidate_y[covered] - expected_y),
        )
    finite = np.isfinite(nearest)
    if not np.any(finite):
        return None
    tolerance = max(8.0, float(image_height) * 0.025)
    near_tolerance = max(12.0, float(image_height) * 0.035)
    active = _curve_active_mask(candidate_y)
    active_coverage: float | None = None
    if np.any(active):
        active_coverage = float(np.mean(
            finite[active] & (nearest[active] <= tolerance)
        ))
    safe_distance = np.where(finite, nearest, float(image_height))
    return {
        "coverage": float(np.mean(
            finite & (nearest <= tolerance)
        )),
        "near_coverage": float(np.mean(
            finite & (nearest <= near_tolerance)
        )),
        "active_coverage": active_coverage,
        "active_columns": int(np.sum(active)),
        "median_distance": float(np.median(safe_distance)),
        "p90_distance": float(np.percentile(safe_distance, 90)),
        "columns": int(len(candidate_x)),
    }


def _curve_duplicate_colors_compatible(
    left: dict[str, Any],
    right: dict[str, Any],
) -> bool:
    """Reject duplicate-trace merging when two known colours disagree.

    Unknown/light classes come from antialiased pixels and carry no reliable
    identity.  Any other mismatch (for example red vs. blue XPS components or
    two colour-coded sample spectra) is a hard stop.
    """
    left_color = str(left.get("color_class") or "").strip().lower()
    right_color = str(right.get("color_class") or "").strip().lower()
    if left_color in {"", "unknown", "light"} or right_color in {
        "",
        "unknown",
        "light",
    }:
        return True
    return left_color == right_color


def _merge_same_source_noisy_curves(
    base_curve: dict[str, Any],
    other_curve: dict[str, Any],
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """Merge interleaving edge traces of one physical noisy spectrum.

    For each raster x column the two traces are combined by a median y.  This
    attenuates skeleton upper/lower edge splitting while retaining both sides
    of narrow spikes.  Calibrated x/y pairs are merged in parallel so merged
    points remain valid after axis calibration.
    """
    rows = (
        _curve_rows_with_optional_axes(base_curve)
        + _curve_rows_with_optional_axes(other_curve)
    )
    grouped: dict[float, list[tuple[float, float, float | None, float | None]]] = {}
    for row in rows:
        key = round(float(row[0]), 1)
        grouped.setdefault(key, []).append(row)
    merged_rows: list[tuple[float, float, float | None, float | None]] = []
    for pixel_x in sorted(grouped):
        column = grouped[pixel_x]
        pixel_y = float(np.median([row[1] for row in column]))
        real_xs = [row[2] for row in column if row[2] is not None]
        real_ys = [row[3] for row in column if row[3] is not None]
        real_x = float(np.median(real_xs)) if real_xs else None
        real_y = float(np.median(real_ys)) if real_ys else None
        merged_rows.append((pixel_x, pixel_y, real_x, real_y))

    merged = dict(base_curve)
    pixel_points = [[row[0], row[1]] for row in merged_rows]
    for key in ("pixel_points", "pixel_coordinates", "points"):
        merged[key] = pixel_points
    coordinate_space = str(
        base_curve.get("coordinate_space")
        or other_curve.get("coordinate_space")
        or ""
    )
    paired_points = [
        [row[2], row[3]]
        for row in merged_rows
        if row[2] is not None and row[3] is not None
    ]
    if coordinate_space == "real":
        merged["real_points"] = paired_points
        merged["x_real_y_pixel_points"] = []
    elif coordinate_space == "x_real_y_pixel":
        merged["real_points"] = []
        merged["x_real_y_pixel_points"] = paired_points
    confidences = [
        float(curve.get("confidence"))
        for curve in (base_curve, other_curve)
        if isinstance(curve.get("confidence"), (int, float))
    ]
    if confidences:
        merged["confidence"] = round(float(np.mean(confidences)), 4)
    merged["merged_same_source_noisy_traces"] = {
        "schema_version": "matcurvs/same-source-noisy-trace-merge/v1",
        "source_count": 2,
        "base_points": len(_curve_pixel_points(base_curve)),
        "other_points": len(_curve_pixel_points(other_curve)),
        "merged_points": len(pixel_points),
        **evidence,
    }
    return merged


def _deduplicate_overlapping_curves(
    curves: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
    *,
    figure_kind: str,
    image_height: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove duplicate fit envelopes and overlap-only residual fragments.

    ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    自动 K 使用像素轨迹数，但两类非独立轨迹会多计一条：

    1. XPS 分峰同时画实验/包络线与总拟合线，拟合线常只覆盖其左半段且
       形状几乎逐列重合。若短轨迹被更长轨迹包住、形状相关高且近重合，
       只保留覆盖更完整的主轨迹。
    2. 两条近重合谱线遮挡后，抗锯齿混色可能留下低置信、低列覆盖的
       局部复刻残段。若这类残段几乎全部落在已有轨迹并集上且没有独有
       峰区，它不构成新的独立曲线。

    两条规则都要求候选明显短于参照、质量更弱，并保留较高置信的完整
    曲线，因此不会把 Rietveld 的实测/计算曲线或等幅真实堆叠谱合并。
    """
    if len(curves) < 2:
        return list(curves), []
    normalized_kind = str(figure_kind or "").lower()
    spectral_overlap_kinds = (
        normalized_kind in {
            "xps_spectrum",
            "xps_survey",
            "xps_depth_profile",
            "xps_deconvolution",
            "xrd_pattern",
            "xrd_rocking_curve",
            "raman_spectrum",
        }
        or normalized_kind.startswith((
            "xafs",
            "uv_",
            "ftir_",
            "ir_",
        ))
    )
    profiles = [_curve_column_profile(curve) for curve in curves]
    merged_noisy_rejected: list[dict[str, Any]] = []
    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 单条高频噪声谱常被上下边缘追踪拆成两条互相穿插的轨迹。它们在同一
    # x 区间反复交换上下顺序，旧“逐列近重合”规则会全部漏掉，最终多计 K。
    # 只在同一图例身份、颜色不冲突、非 XPS 分峰时合并为逐列中位轨迹；
    # 稳定上下分离的堆叠谱、Sim/Exp 和不同颜色组分不会命中。
    if (
        spectral_overlap_kinds
        and normalized_kind != "xps_deconvolution"
        and len(curves) >= 2
    ):
        working_curves = list(curves)
        working_metrics = list(metrics)
        working_profiles = list(profiles)
        merged_any = True
        while merged_any and len(working_curves) >= 2:
            merged_any = False
            for left_index in range(len(working_curves)):
                left_item = working_metrics[left_index]
                left_profile = working_profiles[left_index]
                if left_item["marker_only"] or left_profile is None:
                    continue
                for right_index in range(left_index + 1, len(working_curves)):
                    right_item = working_metrics[right_index]
                    right_profile = working_profiles[right_index]
                    if (
                        right_item["marker_only"]
                        or right_profile is None
                        or _spectral_label_identity(working_curves[left_index])
                        != _spectral_label_identity(working_curves[right_index])
                        or not _curve_duplicate_colors_compatible(
                            working_curves[left_index],
                            working_curves[right_index],
                        )
                    ):
                        continue
                    forward = _same_source_noisy_trace_evidence(
                        left_profile,
                        right_profile,
                        image_height=image_height,
                    )
                    reverse = _same_source_noisy_trace_evidence(
                        right_profile,
                        left_profile,
                        image_height=image_height,
                    )
                    if forward is None and reverse is None:
                        continue
                    evidence = forward or reverse
                    evidence = dict(evidence or {})
                    evidence["evidence_direction"] = (
                        "left_to_right" if forward is not None
                        else "right_to_left"
                    )
                    left_score = (
                        float(left_item["x_span"]),
                        float(left_item["n"]),
                        float(left_item["confidence"] or 0.0),
                    )
                    right_score = (
                        float(right_item["x_span"]),
                        float(right_item["n"]),
                        float(right_item["confidence"] or 0.0),
                    )
                    if left_score >= right_score:
                        base_index, other_index = left_index, right_index
                    else:
                        base_index, other_index = right_index, left_index
                    merged = _merge_same_source_noisy_curves(
                        working_curves[base_index],
                        working_curves[other_index],
                        evidence,
                    )
                    merged_noisy_rejected.append({
                        "reason": "merged_same_source_noisy_trace",
                        **working_metrics[other_index],
                        "merged_into_curve_index": base_index + 1,
                        **evidence,
                    })
                    working_curves[base_index] = merged
                    working_curves.pop(other_index)
                    working_metrics = [
                        _curve_fragment_metrics(
                            curve,
                            image_height=image_height,
                        )
                        for curve in working_curves
                    ]
                    working_profiles = [
                        _curve_column_profile(curve)
                        for curve in working_curves
                    ]
                    merged_any = True
                    break
                if merged_any:
                    break
        curves = working_curves
        metrics = working_metrics
        profiles = working_profiles
    rejected_by_index: dict[int, dict[str, Any]] = {}
    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 连续谱的单条真实曲线可能被水印、断墨或迹线插值拆成“高置信主轨迹 +
    # 低置信粗复刻轨迹”。后者仍横跨大部分 x，逐列中位距离很小，但点数、
    # 列密度和置信度明显弱于主轨迹，没有独立峰区。先做与质量排序无关的
    # 成对检查，避免弱轨迹因 x_span 略长（边缘伪影）而先进入 kept，导致
    # 真正的强主轨迹反向没有被去重。要求置信度明显分层、近重合比例高且
    # 纵向距离小，因此不会合并真实上下堆叠谱、Rietveld 或独立弱峰。
    if spectral_overlap_kinds and normalized_kind != "xps_deconvolution":
        for weak_index, weak_item in enumerate(metrics):
            weak_confidence = weak_item["confidence"]
            weak_profile = profiles[weak_index]
            if (
                weak_item["marker_only"]
                or weak_profile is None
                or weak_confidence is None
                or weak_confidence > 0.82
                or weak_item["column_density"] > 0.92
            ):
                continue
            best_duplicate: tuple[
                tuple[float, float, float],
                int,
                dict[str, Any],
            ] | None = None
            for strong_index, strong_item in enumerate(metrics):
                if weak_index == strong_index or strong_item["marker_only"]:
                    continue
                strong_confidence = strong_item["confidence"]
                strong_profile = profiles[strong_index]
                if (
                    strong_profile is None
                    or strong_confidence is None
                    or strong_confidence < 0.88
                    or strong_confidence - weak_confidence < 0.08
                    or strong_item["column_density"] < 0.88
                    or weak_item["n"] > strong_item["n"] * 0.90
                    or weak_item["x_span"] < strong_item["x_span"] * 0.75
                ):
                    continue
                comparison = _curve_pair_overlap_evidence(
                    weak_profile,
                    strong_profile,
                    image_height=image_height,
                )
                if comparison is None:
                    continue
                if (
                    comparison["overlap_ratio"] >= 0.95
                    and comparison["coverage"] >= 0.45
                    and comparison["median_distance"]
                    <= max(15.0, float(image_height) * 0.04)
                ):
                    score = (
                        float(comparison["overlap_ratio"]),
                        -float(comparison["median_distance"]),
                        float(comparison["coverage"]),
                    )
                    if (
                        best_duplicate is None
                        or score > best_duplicate[0]
                    ):
                        best_duplicate = (
                            score,
                            strong_index,
                            comparison,
                        )
            if best_duplicate is None:
                continue
            _, strong_index, comparison = best_duplicate
            rejected_by_index[weak_index] = {
                "reason": "degraded_duplicate_spectral_trace",
                **weak_item,
                "overlap_reference_span": float(
                    metrics[strong_index]["x_span"]
                ),
                "overlap_reference_confidence": float(
                    metrics[strong_index]["confidence"] or 0.0
                ),
                "overlap_reference_column_density": float(
                    metrics[strong_index]["column_density"]
                ),
                **comparison,
            }

    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 前景分割有时会把同一根粗谱线拆成两条置信度几乎相同的轨迹（例如
    # 主曲线 + 水印/抗锯齿边界）。旧规则要求强弱置信度差 >=0.08，因此
    # 0.80/0.79 的成对复制仍会多计一条。这里对“相同图例身份（自动占位名
    # 视为同一身份）+ 几乎逐列重合 + 几乎同高”的轨迹做对称去重；不同
    # 图例名的 Sim/Exp 或上下堆叠曲线不会命中。
    if spectral_overlap_kinds and normalized_kind != "xps_deconvolution":
        label_keys = [
            _spectral_label_identity(curve)
            for curve in curves
        ]
        max_span = max((item["x_span"] for item in metrics), default=0.0)
        max_points = max((item["n"] for item in metrics), default=0.0)
        for left_index in range(len(curves)):
            left_item = metrics[left_index]
            left_profile = profiles[left_index]
            if (
                left_index in rejected_by_index
                or left_item["marker_only"]
                or left_profile is None
                or left_item["column_density"] < 0.35
                or left_item["x_span"] < max_span * 0.90
                or left_item["n"] < max_points * 0.85
            ):
                continue
            for right_index in range(left_index + 1, len(curves)):
                right_item = metrics[right_index]
                right_profile = profiles[right_index]
                if (
                    right_index in rejected_by_index
                    or right_item["marker_only"]
                    or right_profile is None
                    or label_keys[left_index] != label_keys[right_index]
                    or right_item["column_density"] < 0.35
                    or right_item["x_span"] < max_span * 0.90
                    or right_item["n"] < max_points * 0.85
                    or abs(left_item["y_span"] - right_item["y_span"])
                    > max(8.0, float(image_height) * 0.04)
                ):
                    continue
                left_y = left_profile[1]
                right_y = right_profile[1]
                if (
                    abs(float(np.min(left_y)) - float(np.min(right_y)))
                    > max(8.0, float(image_height) * 0.04)
                    or abs(float(np.max(left_y)) - float(np.max(right_y)))
                    > max(8.0, float(image_height) * 0.04)
                    or abs(float(np.median(left_y)) - float(np.median(right_y)))
                    > max(4.0, float(image_height) * 0.015)
                ):
                    continue
                forward = _curve_pair_overlap_evidence(
                    left_profile,
                    right_profile,
                    image_height=image_height,
                )
                reverse = _curve_pair_overlap_evidence(
                    right_profile,
                    left_profile,
                    image_height=image_height,
                )
                if forward is None or reverse is None:
                    continue
                overlap_floor = 0.95
                coverage_floor = 0.75
                near_coverage_floor = 0.80
                median_limit = max(4.0, float(image_height) * 0.015)
                p90_limit = max(24.0, float(image_height) * 0.075)
                if not all((
                    forward["overlap_ratio"] >= overlap_floor,
                    reverse["overlap_ratio"] >= overlap_floor,
                    forward["coverage"] >= coverage_floor,
                    reverse["coverage"] >= coverage_floor,
                    forward["near_coverage"] >= near_coverage_floor,
                    reverse["near_coverage"] >= near_coverage_floor,
                    forward["median_distance"] <= median_limit,
                    reverse["median_distance"] <= median_limit,
                    forward["p90_distance"] <= p90_limit,
                    reverse["p90_distance"] <= p90_limit,
                    forward["shape_correlation"] >= 0.90,
                    reverse["shape_correlation"] >= 0.90,
                )):
                    continue
                left_quality = (
                    float(left_item["confidence"] or 0.0),
                    float(left_item["column_density"]),
                    float(left_item["n"]),
                    float(left_item["x_span"]),
                )
                right_quality = (
                    float(right_item["confidence"] or 0.0),
                    float(right_item["column_density"]),
                    float(right_item["n"]),
                    float(right_item["x_span"]),
                )
                if left_quality >= right_quality:
                    loser_index, winner_index = right_index, left_index
                    comparison = forward
                else:
                    loser_index, winner_index = left_index, right_index
                    comparison = reverse
                loser_item = metrics[loser_index]
                winner_item = metrics[winner_index]
                rejected_by_index[loser_index] = {
                    "reason": "identical_duplicate_spectral_trace",
                    **loser_item,
                    "overlap_reference_span": float(winner_item["x_span"]),
                    "overlap_reference_confidence": float(
                        winner_item["confidence"] or 0.0
                    ),
                    "label_identity": label_keys[winner_index],
                    **comparison,
                }
    quality_order = sorted(
        range(len(curves)),
        key=lambda index: (
            1 if metrics[index]["marker_only"] else 0,
            metrics[index]["x_span"],
            metrics[index]["n"],
            metrics[index]["confidence"] or 0.0,
        ),
        reverse=True,
    )
    kept_indices: list[int] = []
    for index in quality_order:
        if index in rejected_by_index:
            continue
        item = metrics[index]
        profile = profiles[index]
        if item["marker_only"] or profile is None:
            kept_indices.append(index)
            continue
        references = [
            other for other in kept_indices
            if profiles[other] is not None and not metrics[other]["marker_only"]
        ]
        if not references:
            kept_indices.append(index)
            continue
        max_reference_span = max(metrics[other]["x_span"] for other in references)
        max_reference_points = max(metrics[other]["n"] for other in references)

        # XPS 总拟合包络只覆盖主包络的一段，逐列形状几乎完全一致。
        if (
            normalized_kind == "xps_deconvolution"
            and item["x_span"] <= max_reference_span * 0.78
            and item["n"] <= max_reference_points * 0.65
            and item["confidence"] is not None
            and item["confidence"] < 0.85
        ):
            best_pair: dict[str, Any] | None = None
            best_reference = -1
            for other in references:
                if metrics[other]["x_span"] < item["x_span"] * 1.15:
                    continue
                comparison = _curve_pair_overlap_evidence(
                    profile,
                    profiles[other],
                    image_height=image_height,
                )
                if comparison is None:
                    continue
                if (
                    best_pair is None
                    or comparison["near_coverage"] > best_pair["near_coverage"]
                ):
                    best_pair = comparison
                    best_reference = other
            if (
                best_pair is not None
                and best_pair["contained"]
                and best_pair["overlap_ratio"] >= 0.90
                and best_pair["coverage"] >= 0.55
                and best_pair["near_coverage"] >= 0.80
                and best_pair["median_distance"]
                <= max(10.0, float(image_height) * 0.03)
                and best_pair["p90_distance"]
                <= max(18.0, float(image_height) * 0.055)
                and best_pair["shape_correlation"] >= 0.95
            ):
                rejected_by_index[index] = {
                    "reason": "duplicate_xps_envelope",
                    **item,
                    "overlap_reference_span": float(
                        metrics[best_reference]["x_span"]
                    ),
                    **best_pair,
                }
                continue

        # 近重合谱线留下的低质量混色残段：全部落在已有轨迹并集上，
        # 在峰区也没有独立高度或独立 x 支撑。
        if (
            spectral_overlap_kinds
            and item["n"] <= max_reference_points * 0.60
            and item["x_span"] <= max_reference_span * 0.65
            and item["confidence"] is not None
            and item["confidence"] < 0.72
            and item["column_density"] < 0.72
        ):
            union = _curve_union_overlap_evidence(
                profile,
                [profiles[other] for other in references],
                image_height=image_height,
            )
            if (
                union is not None
                and union["coverage"] >= 0.90
                and union["near_coverage"] >= 0.95
                and (
                    (
                        union["active_coverage"] is not None
                        and union["active_coverage"] >= 0.80
                    )
                    or union["coverage"] >= 0.96
                )
                and union["median_distance"]
                <= max(9.0, float(image_height) * 0.025)
                and union["p90_distance"]
                <= max(14.0, float(image_height) * 0.045)
            ):
                rejected_by_index[index] = {
                    "reason": "redundant_overlap_fragment",
                    **item,
                    **union,
                }
                continue

        kept_indices.append(index)

    if not rejected_by_index:
        return list(curves), merged_noisy_rejected
    kept = [
        curve for index, curve in enumerate(curves)
        if index not in rejected_by_index
    ]
    rejected = [
        rejected_by_index[index]
        for index in sorted(rejected_by_index)
    ]
    return kept, merged_noisy_rejected + rejected


def _filter_curve_fragments(
    curves: list[dict[str, Any]],
    *,
    figure_kind: str,
    image_height: int,
    image: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按通用质量规则剔除 OCR/骨架断裂产生的假曲线碎片。

    规则不使用文件名或单张样本特征：
    1. 非 XPS 分峰图里，极低置信度且点数/横向跨度不足主曲线 25% 的
       稀疏短线是碎片；如果短曲线点数足够多、列覆盖连续且没有大缺口，
       它是 EIS 局部弧线或局部放大谱，必须保留；
    2. 至少 4 条候选且仍有 2 条有效非平直曲线时，近似平直的参考线不计入曲线数。
    XPS 分峰图的窄拟合组分是物理成分，不能套用第一条比例规则。
    """
    if image is not None:
        curves = _annotate_curve_color_classes(curves, image)
    if len(curves) <= 1:
        return list(curves), []

    metrics = [
        _curve_fragment_metrics(
            curve,
            image_height=image_height,
        )
        for curve in curves
    ]

    max_points = max((item["n"] for item in metrics), default=1.0)
    max_x_span = max((item["x_span"] for item in metrics), default=1.0)
    normalized_figure_kind = str(figure_kind or "").lower()
    spectral_figure = (
        normalized_figure_kind in {
            "xps_spectrum",
            "xps_survey",
            "xps_depth_profile",
            "xps_deconvolution",
            "xrd_pattern",
            "xrd_rocking_curve",
            "raman_spectrum",
        }
        or normalized_figure_kind.startswith(("uv_", "ftir_"))
    )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # XPS 分峰图的窄组分是真实峰分量；其它一维谱图通常每条样品谱横跨
    # 整个绘图区，局部短彩线更可能来自峰名文字、虚线参考位或箭头标注。
    spectral_non_deconvolution = bool(
        spectral_figure and normalized_figure_kind != "xps_deconvolution"
    )
    merged_sparse_rejected: list[dict[str, Any]] = []
    if spectral_non_deconvolution:
        merged_curves, merged_sparse_rejected = (
            _merge_sparse_spectral_peaks_into_baseline(
                curves,
                metrics,
                figure_kind=normalized_figure_kind,
                image_height=image_height,
            )
        )
        if merged_sparse_rejected:
            curves = merged_curves
            metrics = [
                _curve_fragment_metrics(
                    curve,
                    image_height=image_height,
                )
                for curve in curves
            ]
            max_points = max(
                (item["n"] for item in metrics),
                default=1.0,
            )
            max_x_span = max(
                (item["x_span"] for item in metrics),
                default=1.0,
            )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # XPS 分峰图经常带一条贴底、近似水平的拟合基线；它不是独立化学组分，
    # 但在旧逻辑里因为 figure_kind 提前返回而一直保留。这里只剔除“低起伏
    # 长基线”，窄而高的真实分峰组分不受影响。
    if figure_kind == "xps_deconvolution":
        baseline_limit = max(12.0, float(image_height) * 0.06)
        nonbaseline = [
            index for index, item in enumerate(metrics)
            if item["y_span"] > baseline_limit
        ]
        if len(curves) >= 3 and len(nonbaseline) >= 2:
            kept_xps: list[dict[str, Any]] = []
            kept_xps_metrics: list[dict[str, Any]] = []
            rejected_xps: list[dict[str, Any]] = []
            for curve, item in zip(curves, metrics):
                if (
                    item["y_span"] <= baseline_limit
                    and item["x_span"] >= max(24.0, max_x_span * 0.35)
                ):
                    rejected_xps.append({
                        "reason": "xps_fit_baseline",
                        **item,
                    })
                else:
                    kept_xps.append(curve)
                    kept_xps_metrics.append(item)
            kept_xps, overlap_rejected = _deduplicate_overlapping_curves(
                kept_xps,
                kept_xps_metrics,
                figure_kind=normalized_figure_kind,
                image_height=image_height,
            )
            return kept_xps, rejected_xps + overlap_rejected

    high_quality_limit = max(0, int(np.sum([
        bool(
            (item["confidence"] or 0.0) >= 0.75
            and item["x_span"] >= max_x_span * 0.60
        )
        for item in metrics
    ])))
    continuous_spectral_limit = max(0, int(np.sum([
        bool(
            not item["marker_only"]
            and (item["confidence"] or 0.0) >= 0.75
            and item["x_span"] >= max_x_span * 0.60
        )
        for item in metrics
    ])))
    fragment_reasons: list[str | None] = []
    for item in metrics:
        short_spectral_annotation = bool(
            spectral_non_deconvolution
            and item["confidence"] is not None
            and item["confidence"] < 0.72
            and item["n"] < max_points * 0.30
            and item["x_span"] < max_x_span * 0.35
        )
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 被其他曲线遮挡的真实彩色曲线常被截成两段连续轨迹；不能只按
        # 点数/列密度把它当 OCR 碎片删除。要求颜色支持明确、至少两段
        # 较长连续轨迹，并保留足够自洽置信度。
        colored_occluded_trace = bool(
            item["colored_fraction"] >= 0.55
            and item["n"] >= 40
            and item["x_span"] >= max(20.0, max_x_span * 0.18)
            and (item["confidence"] or 0.0) >= 0.55
            and item["second_longest_run"] >= max(8.0, item["x_span"] * 0.08)
            and not short_spectral_annotation
        )
        # 多条坐标轴/箭头/面板标注可能在灰度掩膜里拼成一条“跨全图”的
        # 低置信轨迹：列密度低、缺口大、纵向跨度异常大且没有连续段。
        sparse_axis_fragment = bool(
            item["n"] < max_points * 0.35
            and item["column_density"] < 0.22
            and item["longest_run"] < item["x_span"] * 0.15
            and item["second_longest_run"] < item["x_span"] * 0.10
        )
        axis_or_annotation_composite = bool(
            not item["marker_only"]
            and item["colored_fraction"] < 0.25
            and (
                (item["confidence"] or 1.0) < 0.68
                or sparse_axis_fragment
            )
            and item["column_density"] < 0.50
            and item["max_x_gap"] > max(24.0, item["x_span"] * 0.12)
            and item["y_span"] > max(
                float(image_height) * 0.18,
                item["x_span"] * 0.60,
            )
            and item["longest_run"] < item["x_span"] * 0.35
        )
        low_conf_short = bool(
            item["confidence"] is not None
            and item["confidence"] < 0.72
            and (
                item["n"] < max_points * 0.25
                or item["x_span"] < max_x_span * 0.25
            )
        )
        # 短而密的连续骨架不是碎片：至少约 40 个点、列密度不低于 70%，
        # 最大缺口不超过 6px（或短曲线自身的 8%），且自洽置信度不过低。
        # 但 XPS/XRD/Raman 谱图里的局部彩色曲线通常来自分峰拟合、竖排
        # 标注或参考峰，不能仅凭“连续”把它升级为独立数据曲线；EIS/GCD
        # 等能量曲线则确实可能只覆盖局部 x 区间，所以差异保留在这里。
        dense_short_trace = bool(
            not spectral_figure
            and item["n"] >= 40
            and item["column_density"] >= 0.70
            and item["max_x_gap"] <= max(6.0, item["x_span"] * 0.08)
            and float(item["confidence"] or 0.0) >= 0.58
            and item["x_span"] >= 10.0
        )
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 另一类假曲线来自 OCR/标注碎片：置信度偏低、横向跨度明显小于主
        # 曲线，同时列覆盖稀疏或存在大缺口。要求已有至少两条高质量长曲线
        # 后再删，防止把只含局部弧线的真实 EIS 图误删。
        other_high_quality = high_quality_limit - int(
            bool(
                (item["confidence"] or 0.0) >= 0.75
                and item["x_span"] >= max_x_span * 0.60
            )
        )
        sparse_low_conf_trace = bool(
            other_high_quality >= 2
            and item["confidence"] is not None
            and item["confidence"] < 0.78
            and item["x_span"] < max_x_span * 0.80
            and (
                item["column_density"] < 0.72
                or item["max_x_gap"] > max(18.0, item["x_span"] * 0.28)
            )
            # 至少两段各占主曲线跨度 10% 的连续轨迹，是真实局部谱线被
            # 遮挡后的稳定形态；注释碎片通常只有一段长笔画。
            and item["second_longest_run"] < max_x_span * 0.10
        )
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # Raman/XRD/XPS 峰名文字常被 OCR 以外的彩色掩膜连成稀疏折线：
        # 点数少、列覆盖低、存在大缺口，且主要落在主谱线的 x 范围内。
        # 真正完整的短分峰通常每列连续（column_density≈1），不会被此规则
        # 删除；XPS 分峰图已在上面单独处理。
        sparse_spectral_annotation = bool(
            spectral_non_deconvolution
            and high_quality_limit >= 1
            and item["confidence"] is not None
            and item["confidence"] < 0.72
            and item["n"] < max_points * 0.35
            and item["x_span"] < max_x_span * 0.70
            and item["column_density"] < 0.55
            and item["max_x_gap"] > max(20.0, item["x_span"] * 0.25)
            and item["second_longest_run"] < item["x_span"] * 0.25
        )
        # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        # 连续谱图（XRD/XPS/Raman 等）中，零散文字或参考刻度有时会被
        # 离散 marker 路径误识别为第二条“水平点列”。它点数极少、列覆盖率
        # 很低且缺少连续起伏。仅当图中已经存在高质量连续谱线时过滤该候选；
        # 纯 marker/scatter 图、EIS 离散点图与真实局部谱线都不会命中。
        sparse_spectral_marker_artifact = bool(
            spectral_non_deconvolution
            and continuous_spectral_limit >= 1
            and item["marker_only"]
            and item["confidence"] is not None
            and item["confidence"] < 0.68
            and item["n"] <= max(16.0, max_points * 0.10)
            and item["x_span"] <= max_x_span * 0.90
            and item["column_density"] < 0.18
            and item["max_x_gap"] >= max(18.0, item["x_span"] * 0.12)
            and item["y_span"] <= max(20.0, float(image_height) * 0.07)
        )
        # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
        # 晶体/分子插图、色块和底部参考棒基线可能被骨架串成一条低质量
        # 折线：它比主曲线短、列覆盖不足且有长缺口，同时在重复出现的
        # 水平基线附近大幅上下回跳。真实被遮挡曲线即使分成两段，也会
        # 保留较长第二连续段且不会有如此高的重复 y 占比。
        fragmented_inset_composite = bool(
            not item["marker_only"]
            and high_quality_limit >= 1
            and item["confidence"] is not None
            and item["confidence"] < 0.65
            and item["x_span"] <= max_x_span * 0.80
            and item["column_density"] < 0.82
            and item["max_x_gap"] >= max(
                12.0,
                float(item["x_span"]) * 0.10,
            )
            and item["y_span"] >= max(
                float(image_height) * 0.20,
                float(item["x_span"]) * 0.35,
            )
            and item["repeated_y_fraction"] >= 0.28
            and item["large_step_fraction"] >= 0.10
            and item["second_longest_run"] <= max(
                12.0,
                float(item["x_span"]) * 0.12,
            )
        )
        # 坐标轴被骨架误追踪时，90% 以上的点会压在同一个 y 值，只在极少
        # 端点处跳到另一条轴线上。真实平坦曲线没有这种大幅离群跳变；XRD
        # 尖峰则会让重复率或 10–90 分位跨度不满足该条件。
        sparse_baseline_excursion = _is_sparse_axis_excursion(
            item,
            image_height=image_height,
            max_x_span=max_x_span,
        )
        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 旧实现到第二个循环时仍引用最后一次迭代的布尔变量，导致所有被删
        # 碎片的 reason 都可能被错误标成最后一个样本的类型。现在在计算
        # 当前曲线的同时绑定原因，保证 kept/rejected 与诊断字段一一对应。
        if axis_or_annotation_composite:
            fragment_reason = "axis_or_annotation_composite"
        elif fragmented_inset_composite:
            fragment_reason = "fragmented_inset_composite"
        elif sparse_baseline_excursion:
            fragment_reason = "sparse_axis_excursion"
        elif sparse_spectral_annotation:
            fragment_reason = "sparse_spectral_annotation"
        elif sparse_spectral_marker_artifact:
            fragment_reason = "sparse_spectral_marker_artifact"
        elif (
            low_conf_short
            and not dense_short_trace
            and not colored_occluded_trace
            and not item["marker_only"]
        ):
            fragment_reason = "low_confidence_short_fragment"
        elif (
            sparse_low_conf_trace
            and not colored_occluded_trace
            and not item["marker_only"]
        ):
            fragment_reason = "sparse_low_confidence_trace"
        else:
            fragment_reason = None
        fragment_reasons.append(fragment_reason)
    rejected: list[dict[str, Any]] = []
    kept_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for curve, metric, fragment_reason in zip(
        curves,
        metrics,
        fragment_reasons,
    ):
        if fragment_reason is not None:
            rejected.append({
                "reason": fragment_reason,
                **metric,
            })
        else:
            kept_pairs.append((curve, metric))
    if not kept_pairs:
        return list(curves), []

    # 严格水平线只作为参考轴处理；阈值压到 0.6% 图高，避免误删 Cycling、
    # EIS 中轻微弯曲或缓慢倾斜的真实数据曲线。
    flat_threshold = max(2.0, float(image_height) * 0.006)
    if len(kept_pairs) >= 3:
        nonflat = [
            (curve, metric)
            for curve, metric in kept_pairs
            if metric["y_span"] > flat_threshold or metric["marker_only"]
        ]
        if len(nonflat) >= 2 and len(nonflat) < len(kept_pairs):
            for curve, metric in kept_pairs:
                if (
                    metric["y_span"] <= flat_threshold
                    and not metric["marker_only"]
                ):
                    rejected.append({
                        "reason": "near_flat_reference_trace",
                        **metric,
                    })
            kept_pairs = nonflat
    kept = [curve for curve, _ in kept_pairs]
    kept_metrics = [metric for _, metric in kept_pairs]
    kept, overlap_rejected = _deduplicate_overlapping_curves(
        kept,
        kept_metrics,
        figure_kind=normalized_figure_kind,
        image_height=image_height,
    )
    return kept, merged_sparse_rejected + rejected + overlap_rejected


def _plottracer_legend_masks(
    image_path: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Detect legend boxes for Plottracer's native exclusion mask."""
    if not cfg.get("use_legend_mask", True):
        return {
            "enabled": False,
            "boxes": [],
            "status": "disabled",
        }
    source = Path(image_path)
    if source.suffix.lower() not in {
        ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp",
    }:
        return {
            "enabled": True,
            "boxes": [],
            "status": "not_applicable_vector",
        }
    checkpoint = Path(str(cfg.get("legend_checkpoint", "")))
    if not checkpoint.is_file():
        return {
            "enabled": True,
            "boxes": [],
            "status": "checkpoint_missing",
            "checkpoint": str(checkpoint),
        }
    try:
        from matdeplot.detectors import detect_legends

        # ##20261216 qing.zhou [PROJECT-ONLY] [STABILITY] [SPEED]
        # legend.pt 只负责排除可选的图例区域，模型很小，CPU 推理约 0.5 秒。
        # 强制放在 CPU 可避免长驻 Agent 与主 VLM 共用 GPU 时出现 CUDA 阻塞；
        # 即使这里失败，上层也只会得到空 mask，不会影响主曲线提取流程。
        boxes = detect_legends(
            source,
            checkpoint,
            confidence=float(cfg.get("legend_mask_confidence", 0.3)),
            device="cpu",
        )
        return {
            "enabled": True,
            "boxes": [
                [float(box.x1), float(box.y1), float(box.x2), float(box.y2)]
                for box in boxes
            ],
            "status": "ok",
            "checkpoint": str(checkpoint),
            "confidence": float(cfg.get("legend_mask_confidence", 0.3)),
        }
    except Exception as exc:
        return {
            "enabled": True,
            "boxes": [],
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "checkpoint": str(checkpoint),
        }


def _plottracer_marker_hints(
    image_path: str,
    legend_boxes: list[list[float]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Find colored marker-key centres inside detected legend boxes."""
    if not cfg.get("use_marker_hints", False):
        return {
            "enabled": False,
            "hints": [],
            "status": "disabled",
        }
    if not legend_boxes:
        return {
            "enabled": True,
            "hints": [],
            "status": "no_legend_boxes",
        }
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return {
            "enabled": True,
            "hints": [],
            "status": "image_unreadable",
        }
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    candidates = []
    for box_index, box in enumerate(legend_boxes):
        x0, y0, x1, y1 = [
            int(round(float(value))) for value in box
        ]
        x0 = max(0, min(width - 1, x0))
        y0 = max(0, min(height - 1, y0))
        x1 = max(x0 + 1, min(width, x1))
        y1 = max(y0 + 1, min(height, y1))
        saturation = hsv[y0:y1, x0:x1, 1]
        value = hsv[y0:y1, x0:x1, 2]
        mask = (
            (saturation >= 55) & (value >= 35)
        ).astype(np.uint8)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
        for component in range(1, count):
            local_x, local_y, box_width, box_height, area = [
                int(item) for item in stats[component]
            ]
            if area < 5 or box_width < 2 or box_height < 2:
                continue
            if box_width > 0.8 * (x1 - x0):
                continue
            coordinates = np.argwhere(labels == component)
            if not len(coordinates):
                continue
            yy = coordinates[:, 0]
            xx = coordinates[:, 1]
            hint_x = float(centroids[component][0])
            hint_y = float(centroids[component][1])
            confidence = 0.45
            if box_width > max(5, 2.2 * box_height):
                thickness = np.bincount(xx, minlength=box_width)
                peak = int(np.argmax(thickness))
                baseline = float(np.median(thickness))
                if thickness[peak] < max(2.0, baseline + 1.0):
                    continue
                selected_y = yy[np.abs(xx - peak) <= 1]
                if len(selected_y):
                    hint_y = float(np.median(selected_y))
                hint_x = float(peak)
                confidence = min(
                    0.95,
                    0.55 + 0.08 * float(thickness[peak] - baseline),
                )
            elif area <= 500:
                confidence = min(0.9, 0.5 + area / 1000.0)
            else:
                continue
            candidates.append({
                "x": x0 + hint_x,
                "y": y0 + hint_y,
                "confidence": round(confidence, 4),
                "area": area,
                "legend_box_index": box_index,
            })

    row_gap = max(4.0, (width + height) * 0.004)
    grouped = []
    for candidate in sorted(candidates, key=lambda item: item["y"]):
        target = next(
            (
                group for group in grouped
                if abs(group["y"] - candidate["y"]) <= row_gap
            ),
            None,
        )
        if target is None:
            grouped.append(candidate)
        elif candidate["confidence"] > target["confidence"]:
            grouped[grouped.index(target)] = candidate
    grouped.sort(key=lambda item: item["y"])
    max_hints = max(1, min(20, int(cfg.get("marker_hint_max", 20))))
    hints = grouped[:max_hints]
    return {
        "enabled": True,
        "hints": [
            [round(item["x"], 4), round(item["y"], 4)]
            for item in hints
        ],
        "candidates": hints,
        "status": "ok" if hints else "no_colored_markers",
    }


def _trajectory_cache_path(
    image_path: str,
    curve_count: int,
    cfg: dict[str, Any],
    pixel_only: bool,
) -> Path:
    # ##20261212 qing.zhou [HARD-PATH]
    # 只有 image SHA、K、语义版本和模型/配置完全一致才允许复用轨迹。
    image_sha256 = hashlib.sha256(
        Path(image_path).read_bytes()
    ).hexdigest()
    fingerprint = {
        "version": "2026-12-21-v29-rule-runtime-isolation",
        "pipeline_source_fingerprint": _PIPELINE_SOURCE_FINGERPRINT,
        "rule_runtime_fingerprint": _rule_runtime_fingerprint(),
        "image_sha256": image_sha256,
        "semantic_version": SEMANTIC_VERSION,
        "curve_count": int(curve_count),
        "pixel_only": bool(pixel_only),
        "repo_dir": cfg.get("repo_dir"),
        "models_dir": cfg.get("models_dir"),
        "foreground_checkpoint": cfg.get("foreground_checkpoint"),
        "instance_router_checkpoint": cfg.get("instance_router_checkpoint"),
        "separation_mode": cfg.get("separation_mode"),
    }
    digest = hashlib.sha256(
        json.dumps(
            fingerprint,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:16]
    return (
        _runtime_cache_root()
        / "data/matcurvs_outputs/trajectory_cache"
        / f"{image_sha256[:20]}_k{int(curve_count)}_{digest}.json"
    )


def _store_trajectory_cache(
    cache_path: Path,
    data: dict[str, Any],
    *,
    source: str,
    caveat: str,
    status: str = "ok",
    degradation_reasons: list[str] | None = None,
) -> None:
    stored_data = dict(data) if isinstance(data, dict) else {}
    if status == "degraded":
        stored_data["degradation_reasons"] = _curve_degradation_reasons(
            stored_data,
            source,
            degradation_reasons,
        )
    else:
        stored_data.pop("degradation_reasons", None)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({
            "data": stored_data,
            "source": source,
            "caveat": caveat,
            "status": status,
        }, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    os.replace(temporary, cache_path)


_EXPLICIT_SCATTER_FIGURE_KINDS = {
    "scatter_plot",
    "scatter",
    "generic_scatter",
}


_LITE_FIRST_FIGURE_KINDS = {
    "ftir_transmittance",
    "ftir_absorbance",
    "uv_vis_transmittance",
    "uv_vis_reflectance",
    "uv_vis_spectrum",
    "xrd_pattern",
    "raman_spectrum",
    "xps_spectrum",
    "xps_survey",
    "xps_deconvolution",
    "eis_spectrum",
    "energy_curve",
    # ##20261220 qing.zhou [PROJECT-ONLY] [QUALITY] [GENERALIZABLE]
    # Explicit scatter charts may use the discrete-marker fast path.  Do not
    # route every generic_curve here: generic charts mix continuous spectra,
    # dashed lines, sticks and markers, and Hold90 showed that unconditional
    # lite-first routing reduced panel LR0.5 from 0.7000 to 0.6669.  Keep lite
    # as a candidate for generic charts, but let Plottracer run first and choose
    # via the evidence gate.
    *_EXPLICIT_SCATTER_FIGURE_KINDS,
}


def _should_prefer_lite_engine(
    semantics: dict[str, Any] | None,
    cached_count: int | None,
    cfg: dict[str, Any],
    image_path: str | None = None,
) -> bool:
    """Use the fast local CV route first for OCR-identified scientific plots.

    Plottracer is useful for unusual charts, but its normalized fallback costs
    about 20 seconds per attempt when the y axis has no numeric ticks.  For the
    supported spectra/curves below, semantic OCR already supplies the x ticks
    and the deterministic colour/skeleton engine is faster and auditable.
    Complex/unknown charts continue to try Plottracer first.
    """
    if not cfg.get("use_lite_engine", True):
        return False
    if not cached_count or cached_count < 1:
        return False
    if not isinstance(semantics, dict) or not semantics.get("available"):
        return False
    figure_kind = str(semantics.get("figure_kind") or "")
    if figure_kind not in _LITE_FIRST_FIGURE_KINDS:
        return False
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Energy/DOS 与 EIS 图若带独立的 inset 坐标子图，inset 的坐标轴、
    # 刻度和内部曲线会被轻量骨架误并入主曲线（overlay 出现竖墙/平台）。
    # 对这类结构让 Plottracer 先走，失败后仍保留 lite 作为降级路径。
    if image_path and figure_kind in {"energy_curve", "eis_spectrum"}:
        try:
            from matcurvs_patch.lite_engine import (
                detect_inset_plot_boxes,
                detect_plot_area,
            )

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is not None:
                x0, y0, x1, y1 = detect_plot_area(image)
                if detect_inset_plot_boxes(image[y0:y1, x0:x1]):
                    return False
        except Exception:
            # 结构探测失败不阻止正常快路径，后续质量门仍会校验结果。
            pass
    # ##20261217 qing.zhou [PROJECT-ONLY] [SPEED]
    # 被参考棒几何证据明确补判为 XRD 的裁剪图通常没有 2θ 刻度，不能再用
    # “至少两个底部数字刻度”否决 lite 路径；直接走确定性追踪并诚实返回像素坐标。
    if (
        semantics.get("technique_source") == "reference_stick_geometry"
        and figure_kind == "xrd_pattern"
    ):
        return True
    hints = semantics.get("axis_tick_hints") or {}
    try:
        bottom_ticks = int(hints.get("bottom_numeric_ticks") or 0)
    except (TypeError, ValueError):
        bottom_ticks = 0
    return bottom_ticks >= 2


def _lite_marker_early_route_allowed(
    figure_kind: str,
    curves: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> bool:
    """Return whether marker-only lite curves may bypass full evidence fusion.

    ##20261220 qing.zhou [PROJECT-ONLY] [QUALITY] [GENERALIZABLE]
    Explicit scatter charts are allowed to use the discrete-marker fast path.
    For EIS, spectra and generic charts, marker-like geometry can also occur on
    dense lines or Nyquist traces.  In those ambiguous chart kinds, retain lite
    as a fusion candidate but require the full Plottracer/evidence chain before
    accepting a marker-only result.
    """
    normalized = str(figure_kind or "").strip().lower()
    has_marker_curve = any(
        isinstance(curve, dict)
        and (
            curve.get("trace_kind") == "marker_only"
            or _curve_is_hollow_marker(curve)
        )
        for curve in curves
    )
    return not has_marker_curve or normalized in _EXPLICIT_SCATTER_FIGURE_KINDS


def _reference_stick_geometry_evidence(
    lite_result: dict[str, Any],
) -> dict[str, Any]:
    """把成组连续参考棒作为 XRD 的几何证据。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    部分 XRD 裁剪图没有可识别轴标题，但图中保留了 JCPDS/PDF 参考棒。
    成组、贴底且横向覆盖足够宽的竖棒是稳定的 XRD 结构特征；这里只返回
    可审计证据，不读取文件名或问题文本。调用方仅在 OCR 未给出其他明确
    图型时用它将 Generic 提升为 XRD，避免误覆盖 Raman/XPS 等显式语义。
    """
    metadata = (
        lite_result.get("metadata")
        if isinstance(lite_result, dict) else {}
    ) or {}
    patterns = [
        item for item in metadata.get("reference_stick_patterns") or []
        if isinstance(item, dict)
    ]
    plot_area = metadata.get("plot_area") or []
    plot_width = 0.0
    if isinstance(plot_area, (list, tuple)) and len(plot_area) >= 4:
        try:
            plot_width = max(
                0.0,
                float(plot_area[2]) - float(plot_area[0]),
            )
        except (TypeError, ValueError):
            plot_width = 0.0
    best: dict[str, Any] = {}
    for pattern in patterns:
        try:
            stick_count = int(pattern.get("stick_count") or 0)
            x_span = float(pattern.get("x_span_px") or 0.0)
        except (TypeError, ValueError):
            continue
        if not best or stick_count > int(best.get("stick_count") or 0):
            best = {
                "stick_count": stick_count,
                "x_span_px": round(x_span, 3),
                "continuous_baseline": bool(
                    pattern.get("continuous_baseline")
                ),
            }
    span_ratio = (
        float(best.get("x_span_px") or 0.0) / plot_width
        if plot_width > 0 else 0.0
    )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 方波/阶梯电化学曲线也会产生贴底等宽短竖段，仅凭 6 根很容易误判为
    # XRD 参考棒。无任何轴标题/图例时改为要求至少 16 根成组参考棒且覆盖
    # 绘图区 20% 以上；带明确 JCPDS/PDF 图例的少量参考棒仍走语义路径，
    # 不依赖该几何补判规则。
    detected = bool(
        int(best.get("stick_count") or 0) >= 16
        and span_ratio >= 0.20
    )
    return {
        "detected": detected,
        "technique": "XRD" if detected else None,
        "reason": (
            "aligned_reference_stick_pattern"
            if detected else "insufficient_reference_geometry"
        ),
        **best,
        "x_span_ratio": round(span_ratio, 4),
    }


def _reference_stick_geometry_from_data(
    data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Rebuild reference-stick geometry evidence from a cached extraction.

    ##20261220 qing.zhou [PROJECT-ONLY] [BUGFIX] [CACHE]
    参考棒会先被保存为 ``reference_stick_patterns`` 与 provenance 证据，但缓存
    命中时旧实现只重新跑 OCR，没有再应用几何提示，导致同一张 XRD 裁剪图冷启动
    被判为 XRD、缓存命中却退回 Generic。这里复用已保存图案，缺失时按同一几何
    函数重建，保证冷/热路径一致。
    """
    if not isinstance(data, dict):
        return {}
    provenance = data.get("provenance")
    stored = (
        provenance.get("reference_stick_geometry")
        if isinstance(provenance, dict)
        else None
    )
    if isinstance(stored, dict) and stored.get("detected"):
        return dict(stored)
    patterns = data.get("reference_stick_patterns")
    if not isinstance(patterns, list) or not patterns:
        return dict(stored) if isinstance(stored, dict) else {}
    return _reference_stick_geometry_evidence({
        "metadata": {
            "reference_stick_patterns": patterns,
            "plot_area": data.get("plot_area") or [],
        },
    })


def _apply_reference_stick_geometry_hint(
    semantics: dict[str, Any] | None,
    geometry: dict[str, Any] | None,
) -> dict[str, Any]:
    """仅在 OCR 未识别专业图型时应用参考棒几何提示。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    几何证据是 OCR 的补充而不是覆盖规则：Raman/XPS/EIS 等已有明确技术
    语义时原样保留，只有 Generic/空值才提升为 XRD。
    """
    current = dict(semantics or {})
    if not isinstance(geometry, dict) or not geometry.get("detected"):
        return current
    current_kind = str(current.get("figure_kind") or "")
    current_technique = str(current.get("technique") or "").strip()
    if current_kind not in {"", "generic_curve"} or current_technique not in {
        "", "Generic", "None",
    }:
        return current
    current["figure_kind"] = "xrd_pattern"
    current["technique"] = "XRD"
    current["available"] = True
    current["technique_source"] = "reference_stick_geometry"
    current["reference_stick_geometry"] = dict(geometry)
    return current


_EVIDENCE_FUSION_ALPHA = 0.25
# ##20261218 qing.zhou [PROJECT-ONLY] [QUALITY]
# 旧审计中低分差替换的负收益主要来自假轴线与浅色参考链抢占名额，而不是
# 正常 lite 候选本身。候选预过滤已经先剔除这些结构性异常，余量只需挡住
# 数值噪声级抖动；否则真实更强的 lite 结果会因 0.002–0.01 的证据分优势
# 被完整但较弱的 Plottracer 基线挡住。
_EVIDENCE_FUSION_MIN_SCORE_GAIN = 0.002
# 不同曲线必须拥有足够区分的前景足迹。Hold-90 人工标注中不同曲线的
# 最大两两栅格 IoU 仅约 0.31；阈值放宽到 0.62 会让同一轮廓在不同颜色/
# 轻微偏移下的重复候选同时入选，典型表现是堆叠谱图少一条又重复一条。
_EVIDENCE_FUSION_DEDUP_IOU = 0.42
_EVIDENCE_FUSION_WEIGHTS: dict[str, float] = {
    "support1": 0.55,
    "support2": 0.20,
    "span": 0.08,
    "xcov": 0.08,
    "cnt": 0.05,
    "text": 0.30,
    "legend": 0.25,
    "outside": 0.25,
    "border": 0.12,
    "gap": 0.10,
    "jump": 0.10,
    # 空心 marker 的中心链不是“贴合墨迹”的连续轨迹，而是由规则闭合孔洞
    # 构成的数据点；规则性作为独立证据，避免被锯齿外轮廓骨架挤掉。
    "marker": 0.04,
}
# ##20261218 qing.zhou [PROJECT-ONLY] [QUALITY]
# 长跨度复合轨迹可以经过大量孤立前景点，从而把 support1/support2、span
# 和 cnt 刷得很高，但它在真实列覆盖、清背景采样、颜色一致性和未支持段上
# 会明显低于连续曲线。该惩罚只针对同时接近“碎片拼接”尺度的极端缺口，
# 不对正常连续曲线的轻微列遮挡或颜色变化扣分；否则真实局部曲线会因
# 0.6~0.8 区间的正常波动而输给较弱的短基线。空心 marker 走独立证据，
# 不进入该惩罚。每项为 (方向, 阈值, 权重)；min/max 分别表示低于/高于
# 阈值时按缺口线性扣分。
_EVIDENCE_CONTINUOUS_QUALITY_LIMITS: dict[str, tuple[str, float, float]] = {
    "column_density": ("min", 0.50, 0.20),
    "sample_support": ("min", 0.70, 0.18),
    "unsupported_fraction": ("max", 0.25, 0.14),
    "color_consistency": ("min", 0.55, 0.10),
}
# ##20261218 qing.zhou [PROJECT-ONLY] [QUALITY]
# 旧评分只惩罚明显缺口，列覆盖 50% 与 100% 的连续轨迹几乎没有分差；
# 当完整轨迹略压到 OCR 文字框时，一点点 text 扣分就会让更弱的半条基线
# 胜出。这里给同时满足“逐列连续、前景采样支持高、颜色一致”的正常曲线
# 一个很小的完整性加分；它只略高于最小替换余量，不抵消文字/图例/越界
# 证据，也不普遍重排正常候选，只奖励从稀疏冲突中恢复完整轨道的近并列候选。
# marker 链不采用连续曲线口径。
_EVIDENCE_CONTINUOUS_COMPLETENESS_BONUS = 0.004
_EVIDENCE_CONTINUOUS_COMPLETENESS_RAMPS: dict[str, tuple[float, float]] = {
    "column_density": (0.85, 0.95),
    "sample_support": (0.85, 0.95),
    "color_consistency": (0.85, 0.95),
    # 纯水平参考线/底轴同样可能列覆盖 100%，不能因此获得“完整真实曲线”
    # 奖励；只有具有可见纵向峰形的轨迹才参与完整性加分。
    "vertical_activity": (0.08, 0.16),
}


# ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
# 证据分可以比较“同图候选谁更强”，但不能单独证明某组 lite 轨迹已经足够
# 完整，可以直接跳过 Plottracer/foreground。这里将两条职责分开：
# 1. 早退门禁更严格，避免缺列、断裂或低颜色一致性的 lite 结果抢走完整基线；
# 2. 融合替换门禁较保守，只在完整基线已存在时挡住明显低质量额外候选。
# 阈值只作用于图像/轨迹结构特征，marker 候选使用独立圆环证据，不套用此门。
_LITE_EARLY_ROUTE_QUALITY_LIMITS: dict[str, tuple[str, float]] = {
    "sample_support": ("min", 0.80),
    "column_density": ("min", 0.70),
    "xcov": ("min", 0.60),
    "color_consistency": ("min", 0.50),
    "gap": ("max", 0.03),
    "ink_explained_fraction": ("min", 0.10),
}
_LITE_FUSION_REPLACEMENT_QUALITY_LIMITS: dict[str, tuple[str, float]] = {
    "sample_support": ("min", 0.65),
    "xcov": ("min", 0.40),
    "color_consistency": ("min", 0.40),
    "gap": ("max", 0.06),
}
# 仅当候选同时“几乎没有纵向起伏”且“贴着绘图区底部”时才判定为轴/事件线。
# 正常水平模型曲线可能位于图中间，不能只按纵向摆幅一刀切。该组合门只在
# 完整基线已满足 K 条时用于约束额外候选；真实空心 marker 不套用。
_LITE_FUSION_FLAT_BOTTOM_VERTICAL_ACTIVITY_MAX = 0.06
_LITE_FUSION_FLAT_BOTTOM_NEAR_BOTTOM_MIN = 0.80


def _continuous_curve_quality_failures(
    features: dict[str, Any],
    limits: dict[str, tuple[str, float]],
    *,
    is_marker: bool = False,
) -> list[dict[str, Any]]:
    """返回连续曲线相对通用质量门槛的失败项；marker 不适用该规则。"""
    if is_marker:
        return []
    failures: list[dict[str, Any]] = []
    for name, (direction, threshold) in limits.items():
        try:
            value = float(features.get(name))
        except (TypeError, ValueError):
            failures.append({
                "feature": name,
                "direction": direction,
                "threshold": float(threshold),
                "value": None,
                "reason": "feature_missing",
            })
            continue
        if not np.isfinite(value):
            failures.append({
                "feature": name,
                "direction": direction,
                "threshold": float(threshold),
                "value": None,
                "reason": "feature_non_finite",
            })
            continue
        failed = (
            value < float(threshold)
            if direction == "min"
            else value > float(threshold)
        )
        if failed:
            failures.append({
                "feature": name,
                "direction": direction,
                "threshold": float(threshold),
                "value": round(value, 6),
                "reason": "below_min" if direction == "min" else "above_max",
            })
    return failures


def _lite_fusion_replacement_quality_failures(
    features: dict[str, Any],
    *,
    is_marker: bool = False,
) -> list[dict[str, Any]]:
    """返回额外候选替换完整基线前的连续曲线质量失败项。"""
    failures = _continuous_curve_quality_failures(
        features,
        _LITE_FUSION_REPLACEMENT_QUALITY_LIMITS,
        is_marker=is_marker,
    )
    if is_marker:
        return failures
    try:
        vertical_activity = float(features.get("vertical_activity"))
        near_bottom = float(features.get("near_bottom"))
    except (TypeError, ValueError):
        return failures
    if not (np.isfinite(vertical_activity) and np.isfinite(near_bottom)):
        return failures
    if (
        vertical_activity <= _LITE_FUSION_FLAT_BOTTOM_VERTICAL_ACTIVITY_MAX
        and near_bottom >= _LITE_FUSION_FLAT_BOTTOM_NEAR_BOTTOM_MIN
    ):
        failures.append({
            "feature": "vertical_activity+near_bottom",
            "direction": "composite",
            "vertical_activity_max": round(
                float(_LITE_FUSION_FLAT_BOTTOM_VERTICAL_ACTIVITY_MAX),
                6,
            ),
            "near_bottom_min": round(
                float(_LITE_FUSION_FLAT_BOTTOM_NEAR_BOTTOM_MIN),
                6,
            ),
            "value": {
                "vertical_activity": round(vertical_activity, 6),
                "near_bottom": round(near_bottom, 6),
            },
            "reason": "flat_trace_at_plot_bottom",
        })
    return failures


def _curve_is_hollow_marker(curve: dict[str, Any]) -> bool:
    """仅当曲线具有实际闭合环证据时按空心 marker 豁免连续结构门禁。"""
    evidence = curve.get("hollow_marker_evidence")
    # 普通实心 marker、离散 EIS 数据同样可能使用 trace_kind=marker_only，
    # 但它们没有闭合环证据；若只看 trace_kind，会把低覆盖轨迹错误豁免。
    return bool(
        isinstance(evidence, dict)
        and evidence
        and curve.get("sample_mode") == "hollow_markers"
    )


def _marker_candidate_metadata(
    curve: dict[str, Any],
) -> tuple[float, float]:
    """返回离散 marker 的直径和可审计规则度，供证据融合使用。

    空心环优先使用孔洞证据中的 diameter/regularity；实心 marker 则由
    marker_geometry 中的连通块比例、列覆盖和点间距共同估计。这里不使用
    文件名或固定图型阈值，结果只影响同一张图内候选的排序。
    """
    hollow = curve.get("hollow_marker_evidence")
    geometry = curve.get("marker_geometry")
    if isinstance(hollow, dict) and isinstance(hollow.get("regularity"), (int, float)):
        diameter = float(
            hollow.get("marker_diameter_px")
            or curve.get("marker_diameter_px")
            or 0.0
        )
        regularity = float(np.clip(float(hollow.get("regularity")), 0.0, 1.0))
        return diameter, regularity
    geometry = geometry if isinstance(geometry, dict) else {}
    diameter = float(
        curve.get("marker_diameter_px")
        or geometry.get("marker_diameter_px")
        or 0.0
    )
    compact = float(geometry.get("compact_components") or 0.0)
    peak_count = float(
        geometry.get("peak_count")
        or curve.get("marker_count")
        or 0.0
    )
    coverage = float(geometry.get("column_coverage") or 0.0)
    points = sorted(
        (
            (float(point[0]), float(point[1]))
            for point in _curve_pixel_points(curve)
            if isinstance(point, (list, tuple)) and len(point) >= 2
        ),
        key=lambda point: (point[0], point[1]),
    )
    unique_x: list[float] = []
    for point in points:
        if not unique_x or abs(point[0] - unique_x[-1]) > 1e-6:
            unique_x.append(point[0])
    gaps = [
        unique_x[index + 1] - unique_x[index]
        for index in range(max(0, len(unique_x) - 1))
        if unique_x[index + 1] > unique_x[index]
    ]
    if gaps:
        mean_gap = float(np.mean(gaps))
        gap_cv = float(np.std(gaps)) / max(1e-6, mean_gap)
    else:
        gap_cv = 1.0
    compact_ratio = min(1.0, compact / max(1.0, peak_count))
    regularity = float(np.clip(
        0.45 * (1.0 - min(1.0, gap_cv))
        + 0.35 * compact_ratio
        + 0.20 * (1.0 - min(1.0, coverage)),
        0.0,
        1.0,
    ))
    return diameter, regularity


def _evidence_box_mask(
    shape: tuple[int, int],
    boxes: list[list[float]] | None,
    *,
    expand: float = 0.0,
) -> np.ndarray:
    """把全图/ROI 坐标的文字框转换为布尔掩膜。"""
    height, width = int(shape[0]), int(shape[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in boxes or []:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            x0, y0, x1, y1 = (float(value) for value in box[:4])
        except (TypeError, ValueError):
            continue
        left = max(0, int(np.floor(min(x0, x1) - expand)))
        top = max(0, int(np.floor(min(y0, y1) - expand)))
        right = min(width - 1, int(np.ceil(max(x0, x1) + expand)))
        bottom = min(height - 1, int(np.ceil(max(y0, y1) + expand)))
        if right >= left and bottom >= top:
            mask[top:bottom + 1, left:right + 1] = 1
    return mask.astype(bool)


def _shift_boxes(
    boxes: list[list[float]] | None,
    offset_x: float,
    offset_y: float,
) -> list[list[float]]:
    """把全图坐标框平移到 ROI 局部坐标。"""
    shifted: list[list[float]] = []
    for box in boxes or []:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            x0, y0, x1, y1 = (float(value) for value in box[:4])
        except (TypeError, ValueError):
            continue
        shifted.append([
            x0 - offset_x,
            y0 - offset_y,
            x1 - offset_x,
            y1 - offset_y,
        ])
    return shifted


def _rasterize_evidence_points(
    points: list[list[float]],
    shape: tuple[int, int],
    *,
    thickness: int = 5,
) -> np.ndarray:
    """按评测同一口径把点序列栅格化，用于候选覆盖关系计算。"""
    mask = np.zeros(shape, dtype=np.uint8)
    if len(points) < 2:
        return mask.astype(bool)
    array = np.rint(
        np.asarray(points, dtype=float)
    ).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(
        mask,
        [array],
        False,
        1,
        int(thickness),
        cv2.LINE_AA,
    )
    return mask.astype(bool)


def _evidence_candidate_score(features: dict[str, float]) -> float:
    """按无监督图像证据给曲线候选打分；分数只用于同图候选比较。"""
    weights = _EVIDENCE_FUSION_WEIGHTS
    marker_strength = float(features.get("marker") or 0.0)
    marker_candidate = bool(
        marker_strength > 0.0
        or float(features.get("origin_marker") or 0.0) > 0.0
    )
    marker_darkness = features.get("core_darkness")
    # 空心 marker 的环必须具有可见对比度才应获得完整加分。浅色参考箭头/
    # 图例孔洞即使局部规则，也不应压过真实深色连续曲线；缺失该特征时保持
    # 旧权重语义，兼容轻量诊断结构。
    marker_contrast = (
        1.0
        if marker_darkness is None
        else float(np.clip(float(marker_darkness), 0.0, 1.0))
    )
    # 空心 marker 中心链天然是离散点：列密度、插值采样支持与未支持比例
    # 不能按连续折线的口径评价，否则会把规则 marker 误判成稀疏复合轨迹。
    # marker 候选继续使用独立的 ring contrast 与 regularity 证据；连续
    # 轨迹的质量项只对普通曲线生效。
    continuous_penalty = 0.0
    continuous_completeness_bonus = 0.0
    if not marker_candidate:
        for name, (direction, limit, weight) in (
            _EVIDENCE_CONTINUOUS_QUALITY_LIMITS.items()
        ):
            raw_value = features.get(name)
            if raw_value is None:
                # 兼容只携带旧特征的诊断结构；完整融合候选总会包含这些键。
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            value = float(np.clip(value, 0.0, 1.0))
            violation = (
                max(0.0, limit - value)
                if direction == "min"
                else max(0.0, value - limit)
            )
            continuous_penalty += weight * violation
        completeness_values: list[float] = []
        for name, (floor, full) in (
            _EVIDENCE_CONTINUOUS_COMPLETENESS_RAMPS.items()
        ):
            raw_value = features.get(name)
            if raw_value is None:
                completeness_values = []
                break
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                completeness_values = []
                break
            if not np.isfinite(value):
                completeness_values = []
                break
            span = max(1.0e-6, float(full) - float(floor))
            completeness_values.append(
                float(np.clip((value - float(floor)) / span, 0.0, 1.0))
            )
        if len(completeness_values) == len(
            _EVIDENCE_CONTINUOUS_COMPLETENESS_RAMPS
        ):
            continuous_completeness_bonus = (
                float(_EVIDENCE_CONTINUOUS_COMPLETENESS_BONUS)
                * min(completeness_values)
            )
    base_score = (
        weights["support1"] * float(features.get("support1") or 0.0)
        + weights["support2"] * float(features.get("support2") or 0.0)
        + weights["span"] * float(features.get("span") or 0.0)
        + weights["xcov"] * float(features.get("xcov") or 0.0)
        + weights["cnt"] * float(features.get("cnt") or 0.0)
        + weights.get("marker", 0.0) * marker_strength * marker_contrast
        - weights["text"] * float(features.get("text") or 0.0)
        - weights["legend"] * float(features.get("legend") or 0.0)
        - weights["outside"] * float(features.get("outside") or 0.0)
        - weights["border"] * float(features.get("border") or 0.0)
        - weights["gap"] * float(features.get("gap") or 0.0)
        - weights["jump"] * float(features.get("jump") or 0.0)
    )
    return base_score - continuous_penalty + continuous_completeness_bonus


def _select_evidence_candidates(
    candidates: list[dict[str, Any]],
    overlap: np.ndarray,
    foreground_iou: np.ndarray,
    expected_count: int,
    *,
    pool: list[int] | None = None,
    score_values: list[float] | None = None,
    duplicate_matrix: np.ndarray | None = None,
    coverage_weight: float = _EVIDENCE_FUSION_ALPHA,
) -> tuple[list[int], float]:
    """贪心选择 K 条高证据且不过度重复的候选曲线。

    ``score_values`` 为可选的模型预测质量分；未提供时沿用确定性权重。
    ``duplicate_matrix`` 把“同迹判定”从固定前景 IoU 扩展到空间+颜色联合
    证据，确保近邻但异色的真实曲线不会被错误去重。
    """
    if expected_count < 1 or not candidates:
        return [], 0.0
    remaining = list(pool) if pool is not None else list(range(len(candidates)))
    if not remaining:
        return [], 0.0
    raw_scores: dict[int, float] = {}
    for index in remaining:
        raw_scores[index] = (
            float(score_values[index])
            if score_values is not None and index < len(score_values)
            else _evidence_candidate_score(candidates[index]["features"])
        )
    selected: list[int] = []
    total = 0.0
    for _ in range(min(int(expected_count), len(remaining))):
        best_index: int | None = None
        best_value = -1e9
        best_new_coverage = 0.0
        for index in remaining:
            max_iou = max(
                (float(foreground_iou[index, chosen]) for chosen in selected),
                default=0.0,
            )
            covered_fraction = max(
                (float(overlap[index, chosen]) for chosen in selected),
                default=0.0,
            )
            new_coverage = max(0.0, 1.0 - covered_fraction)
            candidate_score = raw_scores[index]
            value = candidate_score + float(coverage_weight) * new_coverage
            duplicate = False
            if selected:
                if duplicate_matrix is not None:
                    duplicate = any(
                        bool(duplicate_matrix[index, chosen])
                        for chosen in selected
                    )
                else:
                    duplicate = max_iou >= _EVIDENCE_FUSION_DEDUP_IOU
            if duplicate:
                value -= 1.0 + max_iou
            if value > best_value:
                best_value = value
                best_index = index
                best_new_coverage = new_coverage
        if best_index is None:
            break
        selected.append(best_index)
        remaining.remove(best_index)
        chosen_score = raw_scores[best_index]
        total += chosen_score + float(coverage_weight) * best_new_coverage
    return selected, (total / len(selected) if selected else 0.0)


def _should_replace_baseline_with_fusion(
    *,
    baseline_count: int,
    expected_count: int,
    extra_selected: bool,
    fused_score: float,
    baseline_score: float,
) -> bool:
    """Apply the general evidence-gain margin before replacing a complete baseline.

    ##20261218 qing.zhou [PROJECT-ONLY] [QUALITY]
    基线数量不足时必须接受融合结果来补足 K；基线本就可交付 K 条时，只有
    至少一条额外候选入选且综合证据增益达到通用余量，才允许替换。这里的
    ``expected_count`` 是独立曲线计数契约，不依赖文件名或固定坐标。
    """
    if int(baseline_count) < int(expected_count):
        return True
    if not extra_selected:
        return False
    return (
        float(fused_score) - float(baseline_score)
        >= float(_EVIDENCE_FUSION_MIN_SCORE_GAIN)
    )


def _empty_evidence_fusion_report(
    *,
    expected_count: int,
    reason: str,
    baseline_count: int = 0,
    extra_counts: dict[str, int] | None = None,
    ranker_requested: bool = False,
    ranker_used: bool = False,
    ranker_version: str | None = None,
    ranker_reason: str | None = None,
) -> dict[str, Any]:
    """生成紧凑、可审计的候选融合报告。"""
    return {
        "enabled": True,
        "applied": False,
        "reason": reason,
        "coordinate_space": "pixel",
        "expected_count": int(expected_count),
        "baseline_count": int(baseline_count),
        "extra_counts": dict(extra_counts or {}),
        "candidate_count": 0,
        "selected_origins": [],
        "baseline_score": None,
        "fused_score": None,
        "score_delta": None,
        "min_score_gain": round(float(_EVIDENCE_FUSION_MIN_SCORE_GAIN), 6),
        "selected_score_mean": None,
        "selected_score_min": None,
        "selected_score_max": None,
        "changes": 0,
        "ranker_requested": bool(ranker_requested),
        "ranker_used": bool(ranker_used),
        "ranker_version": ranker_version,
        "ranker_reason": ranker_reason,
    }


def _canonicalize_fused_curve_spaces(
    curves: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """融合后若坐标系不一致，统一使用同图栅格像素坐标。

    ##20261218 qing.zhou [PROJECT-ONLY] [BUGFIX]
    Plottracer 基线的 ``pixel_points`` 是栅格像素，但它的 ``coordinate_space``
    可能标成 real/normalized_manual；lite/hollow 候选则明确是 pixel。两者可以
    在同一张图上比较，却不能把混合坐标系直接写进最终 JSON/CSV。这里仅在
    空间确实混合时回落到栅格像素，并清空无法成对对应的 real 字段；全部来自
    同一空间的基线或 lite 结果保持不变。
    """
    if len(curves) <= 1:
        return list(curves), False
    spaces = {
        str(curve.get("coordinate_space") or "pixel")
        for curve in curves
        if isinstance(curve, dict)
    }
    if len(spaces) <= 1:
        return list(curves), False
    canonical: list[dict[str, Any]] = []
    for curve in curves:
        if not isinstance(curve, dict):
            continue
        points = _curve_pixel_points(curve)
        updated = dict(curve)
        updated["points"] = points
        updated["pixel_points"] = points
        updated["pixel_coordinates"] = points
        updated["real_points"] = []
        updated["real_coordinates"] = []
        updated["x_real_y_pixel_points"] = []
        updated["coordinate_space"] = "pixel"
        canonical.append(updated)
    return canonical, True


def _semantic_legend_boxes(
    semantics: dict[str, Any] | None,
    width: int,
    height: int,
) -> list[list[float]]:
    """从语义 OCR 结果提取图例文字框，作为候选评分排除证据。"""
    boxes: list[list[float]] = []
    seen: set[tuple[int, int, int, int]] = set()
    source = semantics if isinstance(semantics, dict) else {}
    items: list[Any] = []
    for key in ("phase_legend", "legend_candidates"):
        values = source.get(key)
        if isinstance(values, list):
            items.extend(values)
    for item in items:
        if not isinstance(item, dict):
            continue
        box = _detection_box_xyxy(item, width, height)
        if box is None or box in seen:
            continue
        seen.add(box)
        boxes.append([float(value) for value in box])
    return boxes


def _fuse_curve_candidates(
    image_path: str,
    baseline_curves: list[dict[str, Any]],
    extra_curves: dict[str, list[dict[str, Any]]],
    expected_count: int,
    *,
    text_boxes: list[list[float]] | None = None,
    legend_boxes: list[list[float]] | None = None,
    plot_area: list[int] | None = None,
    ranker_model: dict[str, Any] | None = None,
    ranker_requested: bool = False,
    candidate_sink: list[dict[str, Any]] | None = None,
    assess_baseline: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """在同一张图上按前景墨迹证据融合多引擎曲线候选。

    ##20261218 qing.zhou [PROJECT-ONLY] [QUALITY]
    不同引擎会在同一图上给出高度互补的轨迹：例如 Plottracer 可能沿空心
    marker 外缘产生锯齿线，而 lite 对连续谱线更稳定。这里不读取 GT、文件名
    或固定坐标，只比较“点是否贴合真实前景墨迹、是否覆盖主要 x 区间、是否
    压到文字/图例/图框、是否出现大缺口/跳变”。最终必须恰好保留 K 条；若
    额外候选没有取得更高综合分数，则原样保留基线。
    """
    baseline_list = [
        curve for curve in baseline_curves
        if isinstance(curve, dict) and len(_curve_pixel_points(curve)) >= 2
    ]
    extra_lists = {
        str(origin): [
            curve for curve in (curves or [])
            if isinstance(curve, dict) and len(_curve_pixel_points(curve)) >= 2
        ]
        for origin, curves in (extra_curves or {}).items()
    }
    extra_lists = {
        origin: curves for origin, curves in extra_lists.items() if curves
    }
    extra_counts = {
        origin: len(curves) for origin, curves in extra_lists.items()
    }
    ranker_is_requested = bool(ranker_requested or ranker_model is not None)
    ranker_used = False
    ranker_version = None
    ranker_reason = (
        "not_requested"
        if not ranker_is_requested
        else ("model_unavailable" if ranker_model is None else "pending")
    )
    expected = int(expected_count)
    if expected < 1:
        return list(baseline_curves), _empty_evidence_fusion_report(
            expected_count=expected,
            reason="invalid_expected_count",
            baseline_count=len(baseline_list),
            extra_counts=extra_counts,
            ranker_requested=ranker_is_requested,
            ranker_reason=ranker_reason,
        )
    if not extra_lists and not assess_baseline:
        return list(baseline_curves), _empty_evidence_fusion_report(
            expected_count=expected,
            reason="no_extra_candidates",
            baseline_count=len(baseline_list),
            extra_counts=extra_counts,
            ranker_requested=ranker_is_requested,
            ranker_reason=ranker_reason,
        )
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return list(baseline_curves), _empty_evidence_fusion_report(
            expected_count=expected,
            reason="image_decode_failed",
            baseline_count=len(baseline_list),
            extra_counts=extra_counts,
            ranker_requested=ranker_is_requested,
            ranker_reason=ranker_reason,
        )
    image_height, image_width = image.shape[:2]
    if isinstance(plot_area, (list, tuple)) and len(plot_area) >= 4:
        try:
            x0, y0, x1, y1 = (float(value) for value in plot_area[:4])
        except (TypeError, ValueError):
            x0, y0, x1, y1 = 0.0, 0.0, image_width - 1.0, image_height - 1.0
    else:
        x0, y0, x1, y1 = 0.0, 0.0, image_width - 1.0, image_height - 1.0
    x0 = max(0.0, min(float(image_width - 1), x0))
    y0 = max(0.0, min(float(image_height - 1), y0))
    x1 = max(x0 + 1.0, min(float(image_width - 1), x1))
    y1 = max(y0 + 1.0, min(float(image_height - 1), y1))
    plot_width = max(1.0, x1 - x0)
    plot_height = max(1.0, y1 - y0)
    roi_left = max(0, int(np.floor(x0)))
    roi_top = max(0, int(np.floor(y0)))
    roi_right = min(image_width, int(np.ceil(x1)) + 1)
    roi_bottom = min(image_height, int(np.ceil(y1)) + 1)
    if roi_right - roi_left < 4 or roi_bottom - roi_top < 4:
        return list(baseline_curves), _empty_evidence_fusion_report(
            expected_count=expected,
            reason="invalid_plot_area",
            baseline_count=len(baseline_list),
            extra_counts=extra_counts,
            ranker_requested=ranker_is_requested,
            ranker_reason=ranker_reason,
        )

    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 在计算候选证据前修复“真实曲线 -> OCR 标签 -> 真实曲线”的跨段跳变。
    # 修复必须同时满足多次跳变、文本框覆盖和偏离邻段桥接轨迹，因此普通
    # 陡峰/曲线穿过文字不会触发。修复结果继续参与同图融合，避免垃圾跳变段
    # 因覆盖更宽而抢占总包络角色。
    baseline_list, baseline_repairs = _repair_curves_teleport_artifacts(
        baseline_list,
        image_shape=(image_height, image_width),
        text_boxes=text_boxes,
        plot_area=[x0, y0, x1, y1],
    )
    repaired_extra_lists: dict[str, list[dict[str, Any]]] = {}
    extra_repairs: list[dict[str, Any]] = []
    for origin, curves in extra_lists.items():
        repaired, audit = _repair_curves_teleport_artifacts(
            curves,
            image_shape=(image_height, image_width),
            text_boxes=text_boxes,
            plot_area=[x0, y0, x1, y1],
        )
        repaired_extra_lists[origin] = repaired
        for item in audit.get("curves") or []:
            extra_repairs.append({
                "origin": origin,
                **item,
            })
    extra_lists = repaired_extra_lists
    teleport_repairs = {
        "applied_count": (
            int(baseline_repairs.get("applied_count") or 0)
            + len(extra_repairs)
        ),
        "baseline": [
            {"origin": "baseline", **item}
            for item in (baseline_repairs.get("curves") or [])
        ],
        "extra": extra_repairs,
    }

    # 背景与前景阈值使用整图中位背景，避免局部彩色填充改变预期色值。
    background = np.median(image.reshape(-1, 3), axis=0)
    roi = image[roi_top:roi_bottom, roi_left:roi_right]
    delta = np.max(
        np.abs(roi.astype(np.float32) - background.astype(np.float32)),
        axis=2,
    )
    foreground = delta >= 18.0
    distance_to_ink = cv2.distanceTransform(
        (~foreground).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )
    roi_shape = (int(roi.shape[0]), int(roi.shape[1]))
    # ##20261218 qing.zhou [PROJECT-ONLY] [QUALITY]
    # 先剔除单条即可确认的轴残段与近水平分隔线，再构造融合候选。这样
    # 假候选不会靠“整宽覆盖”抢占名额，也不会把一次正常融合拖进后处理
    # 回滚。只有图中已有足够数量的非平直候选时才提前清理严格水平线，
    # 避免真实平坦数据曲线成为唯一数据源时被误删。
    probe_metrics = [
        _curve_fragment_metrics(curve, image_height=image_height)
        for curve in (
            list(baseline_list)
            + [
                extra_curve
                for curves in extra_lists.values()
                for extra_curve in curves
            ]
        )
    ]
    max_candidate_x_span = max(
        (item["x_span"] for item in probe_metrics),
        default=1.0,
    )
    nonflat_candidates = sum(
        int(
            item["y_span"] > max(2.0, float(image_height) * 0.006)
            or item["marker_only"]
        )
        for item in probe_metrics
    )
    allow_flat_prune = nonflat_candidates >= expected
    filtered_extra_lists: dict[str, list[dict[str, Any]]] = {}
    pre_filter_rejected: list[dict[str, Any]] = []
    for origin, curves in extra_lists.items():
        kept_for_origin: list[dict[str, Any]] = []
        for local_index, curve in enumerate(curves):
            metric = _curve_fragment_metrics(
                curve,
                image_height=image_height,
            )
            reason = _curve_candidate_prefilter_reason(
                curve,
                image_height=image_height,
                max_x_span=max_candidate_x_span,
                allow_flat_prune=allow_flat_prune,
                metric=metric,
            )
            if reason is None:
                kept_for_origin.append(curve)
                continue
            pre_filter_rejected.append({
                "origin": origin,
                "index": local_index,
                "reason": reason,
                **metric,
            })
        if kept_for_origin:
            filtered_extra_lists[origin] = kept_for_origin
    extra_lists = filtered_extra_lists
    if not extra_lists and not assess_baseline:
        return list(baseline_curves), _empty_evidence_fusion_report(
            expected_count=expected,
            reason="no_eligible_extra_candidates",
            baseline_count=len(baseline_list),
            extra_counts=extra_counts,
            ranker_requested=ranker_is_requested,
            ranker_reason=ranker_reason,
        ) | {"pre_filter_rejected": pre_filter_rejected}
    text_mask = _evidence_box_mask(
        roi_shape,
        _shift_boxes(text_boxes, float(roi_left), float(roi_top)),
        expand=1.0,
    )
    legend_mask = _evidence_box_mask(
        roi_shape,
        _shift_boxes(legend_boxes, float(roi_left), float(roi_top)),
        expand=2.0,
    )
    yy_full = np.arange(roi_shape[0], dtype=float)[:, None] + roi_top
    xx_full = np.arange(roi_shape[1], dtype=float)[None, :] + roi_left
    outside_plot = (
        (xx_full < x0 - 4.0)
        | (xx_full > x1 + 4.0)
        | (yy_full < y0 - 4.0)
        | (yy_full > y1 + 4.0)
    )
    border_band = (
        (np.abs(xx_full - x0) <= 3.0)
        | (np.abs(xx_full - x1) <= 3.0)
        | (np.abs(yy_full - y0) <= 3.0)
        | (np.abs(yy_full - y1) <= 3.0)
    )
    clean_foreground = (
        foreground
        & ~text_mask
        & ~legend_mask
        & ~outside_plot
        & ~border_band
    )

    # 一次性准备结构与颜色特征上下文。新增特征只依赖当前图像和候选轨迹，
    # 不读取文件名、图片哈希或测试集标注；模型缺失时仍在同一套融合协议内
    # 回退到旧规则，不改变对外契约。
    feature_context = prepare_evidence_feature_context(
        image,
        [x0, y0, x1, y1],
        foreground=foreground,
        clean_foreground=clean_foreground,
        roi_left=roi_left,
        roi_top=roi_top,
    )

    candidate_sources: list[tuple[str, list[dict[str, Any]]]] = [
        ("baseline", baseline_list),
        *((origin, curves) for origin, curves in extra_lists.items()),
    ]
    candidates: list[dict[str, Any]] = []
    for origin, curves in candidate_sources:
        for local_index, curve in enumerate(curves):
            points = _curve_pixel_points(curve)
            array = np.asarray(points, dtype=float)
            array_roi = array - np.asarray(
                [float(roi_left), float(roi_top)],
                dtype=float,
            )
            xi = np.clip(
                np.rint(array_roi[:, 0]).astype(int),
                0,
                roi_shape[1] - 1,
            )
            yi = np.clip(
                np.rint(array_roi[:, 1]).astype(int),
                0,
                roi_shape[0] - 1,
            )
            hollow_evidence = curve.get("hollow_marker_evidence")
            is_hollow_marker = bool(
                curve.get("sample_mode") == "hollow_markers"
                and isinstance(hollow_evidence, dict)
            )
            is_marker_only = bool(
                curve.get("trace_kind") == "marker_only"
                or is_hollow_marker
            )
            marker_diameter, marker_regularity = (
                _marker_candidate_metadata(curve)
                if is_marker_only else (0.0, 0.0)
            )
            raster_mask = _rasterize_evidence_points(
                array_roi.tolist(),
                roi_shape,
                thickness=5,
            )
            if is_hollow_marker:
                # 空心 marker 的中心天然是背景，不能按“中心是否落在墨迹上”
                # 评分。改为从中心向 16 个方向探测闭合环，并乘以孔洞间距/面积
                # 规则性，既保留真实环心证据，也拒绝随机空白区。
                try:
                    marker_diameter = float(
                        hollow_evidence.get("marker_diameter_px") or 0.0
                    )
                    regularity = float(
                        np.clip(
                            float(hollow_evidence.get("regularity") or 0.0),
                            0.0,
                            1.0,
                        )
                    )
                except (TypeError, ValueError):
                    marker_diameter = 0.0
                    regularity = 0.0
                marker_regularity = regularity
                ray_limit = max(
                    4,
                    min(
                        24,
                        int(round(max(marker_diameter * 0.75, plot_width * 0.008))),
                    ),
                )
                angles = np.linspace(
                    0.0,
                    2.0 * np.pi,
                    16,
                    endpoint=False,
                )
                ray_fractions: list[float] = []
                for center_x, center_y in zip(xi, yi):
                    hit_count = 0
                    for angle in angles:
                        direction_x = float(np.cos(angle))
                        direction_y = float(np.sin(angle))
                        hit = False
                        for radius in range(1, ray_limit + 1):
                            sample_x = int(round(center_x + direction_x * radius))
                            sample_y = int(round(center_y + direction_y * radius))
                            if not (
                                0 <= sample_x < roi_shape[1]
                                and 0 <= sample_y < roi_shape[0]
                            ):
                                break
                            if clean_foreground[sample_y, sample_x]:
                                hit = True
                                break
                        if hit:
                            hit_count += 1
                    ray_fractions.append(hit_count / len(angles))
                surround_fraction = float(np.mean([
                    fraction >= 0.75 for fraction in ray_fractions
                ]))
                support1 = surround_fraction * regularity
                support2 = float(np.mean(ray_fractions)) * regularity
            else:
                distances = distance_to_ink[yi, xi]
                support1 = float(np.mean(np.exp(
                    -0.5 * (distances / 1.5) ** 2
                )))
                support2 = float(np.mean(distances <= 2.0))
            x_span = float(np.ptp(array[:, 0]))
            span = min(1.0, x_span / plot_width)
            if is_hollow_marker:
                # 离散 marker 的自然间距不是缺口；按中心链连接后的横向
                # 覆盖计算 x 覆盖率，避免把 49 个真实 marker 误判为稀疏。
                covered_columns = (
                    np.flatnonzero(raster_mask.any(axis=0)) + roi_left
                )
                x_bins = np.unique(np.clip(
                    (
                        (covered_columns.astype(float) - x0)
                        / plot_width
                        * 64.0
                    ).astype(int),
                    0,
                    63,
                ))
                x_coverage = min(1.0, len(x_bins) / 64.0)
            elif is_marker_only:
                # 实心 marker 的中心已在墨迹上；用系列跨度作为横向覆盖，
                # 不再把中心点人为连线后按“每列都有墨迹”虚增覆盖。
                x_coverage = span
            else:
                x_bins = np.unique(np.clip(
                    ((array[:, 0] - x0) / plot_width * 64.0).astype(int),
                    0,
                    63,
                ))
                x_coverage = min(1.0, len(x_bins) / 64.0)
            if is_marker_only:
                # marker 的数量尺度与连续采样点不同，以约 3% 图宽一个点
                # 作为满量程基线，少量离散点也可获得完整计数证据。
                count_score = min(
                    1.0,
                    len(points) / max(12.0, plot_width * 0.03),
                )
            else:
                count_score = min(
                    1.0,
                    len(points) / max(16.0, plot_width * 0.5),
                )
            text_overlap = float(np.mean(text_mask[yi, xi]))
            legend_overlap = float(np.mean(legend_mask[yi, xi]))
            outside_fraction = float(np.mean(
                (array[:, 0] < x0 - 4.0)
                | (array[:, 0] > x1 + 4.0)
                | (array[:, 1] < y0 - 4.0)
                | (array[:, 1] > y1 + 4.0)
            ))
            border_overlap = float(np.mean(
                (np.abs(array[:, 0] - x0) <= 3.0)
                | (np.abs(array[:, 0] - x1) <= 3.0)
                | (np.abs(array[:, 1] - y0) <= 3.0)
                | (np.abs(array[:, 1] - y1) <= 3.0)
            ))
            dx = np.diff(array[:, 0])
            dy = np.abs(np.diff(array[:, 1]))
            if is_marker_only:
                # 只惩罚缺失 marker 造成的异常长间隔；正常 marker 间距由
                # 上文 x 覆盖和规则性共同评价。
                positive_gaps = dx[dx > 0.0]
                if len(positive_gaps):
                    median_marker_gap = float(np.median(positive_gaps))
                    gap_limit = max(
                        12.0,
                        median_marker_gap * 2.5,
                        marker_diameter * 2.5,
                    )
                    x_gap_penalty = float(np.mean(dx > gap_limit))
                else:
                    x_gap_penalty = 1.0
            else:
                x_gap_penalty = (
                    float(np.mean(dx > 8.0)) if len(dx) else 0.0
                )
            jump_penalty = (
                0.0
                if is_marker_only
                else (
                    float(np.mean(dy > 0.30 * plot_height))
                    if len(dy) else 0.0
                )
            )
            foreground_mask = raster_mask & foreground
            base_features = {
                "support1": support1,
                "support2": support2,
                "span": span,
                "xcov": x_coverage,
                "cnt": count_score,
                "text": text_overlap,
                "legend": legend_overlap,
                "outside": outside_fraction,
                "border": border_overlap,
                "gap": x_gap_penalty,
                "jump": jump_penalty,
                "marker": (
                    float(np.clip(marker_regularity, 0.0, 1.0))
                    if is_marker_only else 0.0
                ),
            }
            augmented_features, color_lab = augment_evidence_features(
                base_features,
                points,
                feature_context,
                origin=origin,
                is_marker=is_marker_only,
                marker_diameter=marker_diameter,
            )
            candidates.append({
                "origin": origin,
                "index": local_index,
                "curve": curve,
                "points": points,
                "mask": raster_mask,
                "foreground_mask": foreground_mask,
                "is_marker": is_marker_only,
                "color_lab": color_lab,
                "features": augmented_features,
            })

    candidate_count = len(candidates)
    # 离线训练脚本可传入空的候选接收器，复用在生产完全一致的特征构造逻辑。
    # 该参数只暴露诊断数据，不参与融合决策，也不改变线上输出契约。
    if candidate_sink is not None:
        candidate_sink.extend(candidates)
    base_indices = [
        index for index, candidate in enumerate(candidates)
        if candidate["origin"] == "baseline"
    ]
    if candidate_count < expected:
        return list(baseline_curves), _empty_evidence_fusion_report(
            expected_count=expected,
            reason="insufficient_candidates",
            baseline_count=len(base_indices),
            extra_counts=extra_counts,
            ranker_requested=ranker_is_requested,
            ranker_reason=ranker_reason,
        ) | {"candidate_count": candidate_count}

    overlap = np.zeros((candidate_count, candidate_count), dtype=float)
    foreground_iou = np.zeros((candidate_count, candidate_count), dtype=float)
    duplicate_matrix = np.zeros((candidate_count, candidate_count), dtype=bool)
    for left_index, left in enumerate(candidates):
        left_mask = left["foreground_mask"]
        left_area = int(left_mask.sum())
        for right_index, right in enumerate(candidates):
            if left_index == right_index:
                overlap[left_index, right_index] = 1.0
                foreground_iou[left_index, right_index] = 1.0
                duplicate_matrix[left_index, right_index] = True
                continue
            right_mask = right["foreground_mask"]
            intersection = int((left_mask & right_mask).sum())
            overlap[left_index, right_index] = (
                intersection / left_area if left_area else 0.0
            )
            union = int((left_mask | right_mask).sum())
            foreground_iou[left_index, right_index] = (
                intersection / union if union else 0.0
            )

    # 空间重合并不等于同一条曲线：堆叠谱图中两条近邻异色曲线的栅格 IoU
    # 可能超过旧阈值。把颜色距离、来源与连续线/marker 表示联合起来做同迹
    # 判定，避免错误去重真实曲线。
    for left_index, left in enumerate(candidates):
        for right_index in range(left_index + 1, candidate_count):
            right = candidates[right_index]
            same_trace = candidates_are_same_trace(
                float(foreground_iou[left_index, right_index]),
                lab_distance(left.get("color_lab"), right.get("color_lab")),
                same_origin=(left.get("origin") == right.get("origin")),
                marker_mismatch=bool(
                    left.get("is_marker") != right.get("is_marker")
                ),
                dedup_iou=_EVIDENCE_FUSION_DEDUP_IOU,
            )
            duplicate_matrix[left_index, right_index] = same_trace
            duplicate_matrix[right_index, left_index] = same_trace

    # 可选线性排序模型给出 0–1 候选分；模型缺失、格式不符或推理异常时
    # 自动回退到旧确定性权重，避免启用新模块导致整条提取链路失败。
    score_values: list[float] | None = None
    if ranker_model is not None:
        try:
            score_values = [
                score_evidence_candidate(
                    ranker_model,
                    candidate["features"],
                )
                for candidate in candidates
            ]
            ranker_used = True
            ranker_version = str(
                ranker_model.get("schema_version") or "unknown"
            )
            ranker_reason = "model_applied"
        except Exception as ranker_exc:
            score_values = None
            ranker_used = False
            ranker_version = None
            ranker_reason = f"score_fallback:{type(ranker_exc).__name__}"

    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 完整基线已经满足 K 条时，额外候选必须至少具备基本连续轨迹结构才允许
    # 参与替换。只限制“额外来源”，不限制基线本身；若合格的候选池不足以填满
    # K 条，则保持原选择池，避免因质量门反而少交曲线。空心 marker 另有环状
    # 证据，不套用连续曲线的采样支持门槛。
    selection_pool: list[int] | None = None
    quality_rejected_extra: list[dict[str, Any]] = []
    if len(base_indices) >= expected:
        eligible_indices: list[int] = []
        for candidate_index, candidate in enumerate(candidates):
            quality_failures = _lite_fusion_replacement_quality_failures(
                candidate["features"],
                is_marker=bool(candidate.get("is_marker")),
            )
            if candidate_index in base_indices or not quality_failures:
                eligible_indices.append(candidate_index)
                continue
            quality_rejected_extra.append({
                "origin": str(candidate.get("origin") or ""),
                "index": int(candidate.get("index") or 0),
                "failures": quality_failures,
            })
        if len(eligible_indices) >= expected:
            selection_pool = eligible_indices

    selected, fused_score = _select_evidence_candidates(
        candidates,
        overlap,
        foreground_iou,
        expected,
        pool=selection_pool,
        score_values=score_values,
        duplicate_matrix=duplicate_matrix,
    )
    if len(selected) != expected:
        return list(baseline_curves), _empty_evidence_fusion_report(
            expected_count=expected,
            reason="selection_incomplete",
            baseline_count=len(base_indices),
            extra_counts=extra_counts,
            ranker_requested=ranker_is_requested,
            ranker_used=ranker_used,
            ranker_version=ranker_version,
            ranker_reason=ranker_reason,
        ) | {
            "candidate_count": candidate_count,
            "quality_pool_applied": bool(selection_pool is not None),
            "quality_rejected_extra": quality_rejected_extra,
        }
    baseline_selected, baseline_score = _select_evidence_candidates(
        candidates,
        overlap,
        foreground_iou,
        expected,
        pool=base_indices,
        score_values=score_values,
        duplicate_matrix=duplicate_matrix,
    )
    extra_selected = any(
        candidates[index]["origin"] != "baseline" for index in selected
    )
    enough_baseline = len(base_indices) >= expected
    score_delta = float(fused_score) - float(baseline_score)
    replace_baseline = _should_replace_baseline_with_fusion(
        baseline_count=len(base_indices),
        expected_count=expected,
        extra_selected=extra_selected,
        fused_score=float(fused_score),
        baseline_score=float(baseline_score),
    )
    keep_baseline = not replace_baseline
    if keep_baseline:
        if len(base_indices) == expected:
            chosen_curves = [
                candidates[index]["curve"] for index in base_indices
            ]
        else:
            chosen_curves = [
                candidates[index]["curve"] for index in baseline_selected
            ]
    else:
        chosen_curves = [
            candidates[index]["curve"] for index in selected
        ]
    coordinate_space_harmonized = False
    if not keep_baseline:
        chosen_curves, coordinate_space_harmonized = (
            _canonicalize_fused_curve_spaces(chosen_curves)
        )
    selected_for_report = (
        base_indices if keep_baseline and len(base_indices) == expected
        else selected
    )
    selected_origins = [
        candidates[index]["origin"] for index in selected_for_report
    ]
    applied = bool(
        not keep_baseline
        and (
            any(origin != "baseline" for origin in selected_origins)
            or len(base_indices) != expected
        )
    )
    selected_raw_scores = (
        [
            float(score_values[index])
            for index in selected_for_report
            if score_values is not None
            and index < len(score_values)
            and np.isfinite(float(score_values[index]))
        ]
        if score_values is not None
        else []
    )
    report = {
        "enabled": True,
        "applied": applied,
        "reason": (
            "evidence_selected"
            if applied
            else (
                "insufficient_score_gain"
                if (
                    enough_baseline
                    and extra_selected
                    and 0.0 < score_delta < _EVIDENCE_FUSION_MIN_SCORE_GAIN
                )
                else (
                    "baseline_assessed"
                    if not extra_lists
                    else "baseline_retained"
                )
            )
        ),
        "coordinate_space": "pixel",
        "coordinate_space_harmonized": coordinate_space_harmonized,
        "expected_count": expected,
        "baseline_count": len(base_indices),
        "extra_counts": extra_counts,
        "candidate_count": candidate_count,
        "selected_origins": selected_origins,
        "baseline_score": round(float(baseline_score), 6),
        "fused_score": round(float(fused_score), 6),
        "score_delta": round(score_delta, 6),
        "min_score_gain": round(float(_EVIDENCE_FUSION_MIN_SCORE_GAIN), 6),
        "selected_score_mean": (
            round(float(np.mean(selected_raw_scores)), 6)
            if selected_raw_scores else None
        ),
        "selected_score_min": (
            round(float(np.min(selected_raw_scores)), 6)
            if selected_raw_scores else None
        ),
        "selected_score_max": (
            round(float(np.max(selected_raw_scores)), 6)
            if selected_raw_scores else None
        ),
        "pre_filter_rejected": pre_filter_rejected,
        "quality_pool_applied": bool(selection_pool is not None),
        "quality_rejected_extra": quality_rejected_extra,
        "changes": sum(
            origin != "baseline" for origin in selected_origins
        ),
        "ranker_requested": ranker_is_requested,
        "ranker_used": ranker_used,
        "ranker_version": ranker_version,
        "ranker_reason": ranker_reason,
    }
    if teleport_repairs.get("applied_count"):
        report["teleport_repairs"] = teleport_repairs
    return chosen_curves, report


def _lite_candidate_bundle(
    params: dict[str, Any],
    cfg: dict[str, Any],
    *,
    cached_count: int | None,
    semantic_preflight: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """运行一次 lite 引擎并返回常规曲线、空心 marker 候选及排除证据。"""
    from matcurvs_patch.lite_engine import (
        extract as lite_extract,
        extract_stacked_panels,
    )

    if semantic_preflight is None:
        try:
            semantic_preflight = _image_semantics(
                params["image_path"],
                cfg,
                None,
            )
        except Exception:
            semantic_preflight = None
    pre_kind = str((semantic_preflight or {}).get("figure_kind") or "")
    pre_image = cv2.imread(params["image_path"], cv2.IMREAD_COLOR)
    text_boxes: list[list[float]] = []
    # ##20261217 qing.zhou [PROJECT-ONLY]
    # 把语义层已识别的图例/OCR 文本轻量传给确定性 CV 引擎，用于区分“有独立
    # 图例的 JCPDS 参考棒”和“仅印在底部的卡号/参考标记”。只传短字符串，
    # 不把整份语义 JSON 耦合进图像算法。
    semantic_texts: list[str] = []
    for key in ("series_labels", "labels", "ocr_texts"):
        raw_values = (semantic_preflight or {}).get(key) or []
        if isinstance(raw_values, (list, tuple)):
            semantic_texts.extend(
                str(value).strip()
                for value in raw_values
                if str(value).strip()
            )
    for legend_item in (semantic_preflight or {}).get("phase_legend") or []:
        if isinstance(legend_item, dict):
            value = (
                legend_item.get("text")
                or legend_item.get("raw_text")
                or legend_item.get("cleaned_text")
                or ""
            )
        else:
            value = legend_item
        if str(value).strip():
            semantic_texts.append(str(value).strip())
    if pre_image is not None:
        height, width = pre_image.shape[:2]
        for item in (semantic_preflight or {}).get("text_detections") or []:
            if not isinstance(item, dict):
                continue
            box = _detection_box_xyxy(item, width, height)
            if box is not None:
                text_boxes.append([float(value) for value in box])
    marker_exclude_boxes = list(text_boxes)
    if pre_image is not None:
        height, width = pre_image.shape[:2]
        marker_exclude_boxes = _lite_marker_exclusion_boxes(
            semantic_preflight,
            text_boxes,
            width,
            height,
        )

    lite_started = time.monotonic()
    lite = lite_extract(
        params["image_path"],
        n_curves=cached_count,
        exclude_boxes=text_boxes or None,
        marker_exclude_boxes=marker_exclude_boxes or None,
        trace_side=_trace_side_for_figure(pre_kind),
        split_parallel_traces=(pre_kind == "xps_deconvolution"),
        figure_kind=pre_kind,
        series_labels=semantic_texts,
    )
    trace_seconds = round(time.monotonic() - lite_started, 3)
    metadata = lite.get("metadata") or {}
    if not lite.get("curves") and not metadata.get("hollow_marker_candidates"):
        return None
    # ##20261218 [PROJECT-ONLY] [GENERALIZABLE]
    # 全宽横线既可能是堆叠子图分隔轴，也可能是某条真实谱线的平坦基线。
    # 不在这里做不可逆的二选一：只要主 lite 路径确实清理过横线，就额外
    # 生成一次“保留横线”的候选版本，交由统一证据融合按图像证据决定。
    # 该分支只依赖通用结构证据和 K，不读取文件名、哈希或固定坐标。
    cleanup_info = (
        (metadata.get("postprocess") or {}).get(
            "horizontal_runner_cleanup"
        )
        or {}
    )
    removed_runner_rows = list(cleanup_info.get("removed_rows") or [])
    preserve_runner_result: dict[str, Any] | None = None
    if removed_runner_rows:
        preserve_started = time.monotonic()
        try:
            preserve_runner_result = lite_extract(
                params["image_path"],
                n_curves=cached_count,
                exclude_boxes=text_boxes or None,
                marker_exclude_boxes=marker_exclude_boxes or None,
                trace_side=_trace_side_for_figure(pre_kind),
                split_parallel_traces=(pre_kind == "xps_deconvolution"),
                figure_kind=pre_kind,
                series_labels=semantic_texts,
                strip_horizontal_runners=False,
            )
        except Exception:
            # 变体候选失败不阻塞主路径；保留已完成的横线清理结果即可。
            preserve_runner_result = None
        trace_seconds = round(
            trace_seconds + (time.monotonic() - preserve_started),
            3,
        )
    lite_trace_geometry = str(
        metadata.get("trace_geometry") or ""
    )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 连续 EIS 本来就在 lite 主路径；此前只允许 marker-only 进入会迫使普通
    # EIS 落到更慢的 Plottracer/trained-foreground，在并发下反而增加失败率。
    # 是否使用 marker-only 几何由 lite 内部的保守判定控制。
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 一些裁剪后的 XRD 图没有 2θ/degree 或 XRD 文本，但图中仍有清楚的成组
    # PDF 参考棒。用该结构证据把未识别的 generic 轨迹提升为 XRD；若 OCR
    # 已明确识别 Raman/XPS 等图型，则绝不覆盖现有专业判断。
    reference_geometry = _reference_stick_geometry_evidence(lite)
    semantic_preflight = _apply_reference_stick_geometry_hint(
        semantic_preflight,
        reference_geometry,
    )
    pre_kind = str(
        semantic_preflight.get("figure_kind") or pre_kind
    )

    plot_area = [
        int(value) for value in metadata.get("plot_area", [])
    ]
    offset_x = float(plot_area[0]) if len(plot_area) == 4 else 0.0
    offset_y = float(plot_area[1]) if len(plot_area) == 4 else 0.0
    def _shift_lite_curves(
        source_curves: list[dict[str, Any]],
        *,
        variant: str | None = None,
    ) -> list[dict[str, Any]]:
        """把 ROI 局部坐标平移回整图并统一像素字段。"""
        shifted_curves: list[dict[str, Any]] = []
        for curve in source_curves:
            if not isinstance(curve, dict):
                continue
            full_points = [
                [point[0] + offset_x, point[1] + offset_y]
                for point in _curve_pixel_points(curve)
            ]
            shifted = dict(curve)
            # Points were replaced with full-image coordinates, so the endpoint
            # trim must be evaluated once on this fresh point list.
            shifted.pop("pixel_fields_normalized", None)
            shifted.pop("endpoint_artifacts_trimmed", None)
            shifted["pixel_points"] = full_points
            shifted["pixel_coordinates"] = full_points
            shifted["points"] = full_points
            shifted["coordinate_space"] = "pixel"
            if variant:
                shifted["candidate_variant"] = variant
            shifted = _normalize_curve_pixel_fields(shifted)
            shifted_curves.append(shifted)
        return shifted_curves

    lite_curves = _shift_lite_curves(list(lite.get("curves") or []))
    runner_preserve_curves = _shift_lite_curves(
        list((preserve_runner_result or {}).get("curves") or []),
        variant="preserve_horizontal_runners",
    )
    hollow_curves: list[dict[str, Any]] = []
    for item in metadata.get("hollow_marker_candidates") or []:
        if not isinstance(item, dict):
            continue
        local_points: list[list[float]] = []
        for point in item.get("points") or []:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                px = float(point[0]) + offset_x
                py = float(point[1]) + offset_y
            except (TypeError, ValueError):
                continue
            if np.isfinite(px) and np.isfinite(py):
                local_points.append([px, py])
        if len(local_points) < 5:
            continue
        # 空心 marker 候选保留真实离散中心，不能经过连续曲线的端点回缩逻辑。
        hollow_curves.append({
            "points": local_points,
            "pixel_points": local_points,
            "pixel_coordinates": local_points,
            "coordinate_space": "pixel",
            "confidence": float(item.get("confidence") or 0.62),
            "color_signature": list(item.get("color_signature") or []),
            "trace_kind": "marker_only",
            "sample_mode": "hollow_markers",
            "segmentation_path": "hollow_marker_centroids",
            "marker_count": len(local_points),
            "colored_fraction": item.get("colored_fraction"),
            "panel": "hollow_marker_chain",
            "hollow_marker_evidence": {
                key: item.get(key)
                for key in (
                    "point_count",
                    "span_px",
                    "gap_cv",
                    "area_cv",
                    "median_gap_px",
                    "marker_diameter_px",
                    "regularity",
                )
                if item.get(key) is not None
            },
        })
    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 上下堆叠谱图若被整图追踪误合并，lite 返回数会少于独立 K。此时按
    # 图中真实水平分隔线切成子面板，再让每个面板走同一 lite 引擎；结果只
    # 作为额外候选参与统一证据融合，不直接把每个面板都当成一条最终曲线。
    stacked_panel_curves: list[dict[str, Any]] = []
    if (
        cached_count is not None
        and int(cached_count) > 1
        and len(lite_curves) < int(cached_count)
    ):
        try:
            panel_result = extract_stacked_panels(
                params["image_path"],
                exclude_boxes=text_boxes or None,
                marker_exclude_boxes=marker_exclude_boxes or None,
                trace_side=_trace_side_for_figure(pre_kind),
                split_parallel_traces=(pre_kind == "xps_deconvolution"),
                figure_kind=pre_kind,
                series_labels=semantic_texts,
            )
            for curve in (panel_result or {}).get("curves") or []:
                if not isinstance(curve, dict):
                    continue
                normalized = _normalize_curve_pixel_fields(dict(curve))
                normalized["coordinate_space"] = "pixel"
                stacked_panel_curves.append(normalized)
        except Exception:
            # 面板救援是候选补充；失败时保留原 lite/Plottracer 主链路即可。
            stacked_panel_curves = []
    image_height = int(pre_image.shape[0]) if pre_image is not None else 1
    image_width = int(pre_image.shape[1]) if pre_image is not None else 1
    return {
        "lite": lite,
        "curves": lite_curves,
        "runner_preserve_curves": runner_preserve_curves,
        "hollow_curves": hollow_curves,
        "stacked_panel_curves": stacked_panel_curves,
        "plot_area": plot_area,
        "trace_geometry": lite_trace_geometry,
        "reference_geometry": reference_geometry,
        "semantic_preflight": semantic_preflight,
        "pre_kind": pre_kind,
        "pre_image": pre_image,
        "text_boxes": text_boxes,
        "marker_exclude_boxes": marker_exclude_boxes,
        "semantic_legend_boxes": _semantic_legend_boxes(
            semantic_preflight,
            image_width,
            image_height,
        ),
        "trace_seconds": trace_seconds,
    }


def _route_quality_features_for_curves(
    image_path: str,
    curves: list[dict[str, Any]],
    *,
    text_boxes: list[list[float]] | None,
    legend_boxes: list[list[float]] | None,
    plot_area: list[int] | None,
) -> dict[int, dict[str, Any]]:
    """计算早退候选的通用结构特征，按键为曲线对象身份映射。"""
    if not curves:
        return {}
    probe_candidates: list[dict[str, Any]] = []
    _fuse_curve_candidates(
        image_path,
        list(curves),
        {},
        len(curves),
        text_boxes=text_boxes,
        legend_boxes=legend_boxes,
        plot_area=plot_area,
        candidate_sink=probe_candidates,
        assess_baseline=True,
    )
    return {
        id(candidate.get("curve")): dict(candidate.get("features") or {})
        for candidate in probe_candidates
        if isinstance(candidate.get("curve"), dict)
    }


def _try_lite_extraction(
    params: dict[str, Any],
    cfg: dict[str, Any],
    *,
    output_root: Path,
    run_id: str,
    cached_count: int | None,
    semantic_preflight: dict[str, Any] | None,
    trajectory_cache: Path | None,
    attempts: int,
    progress_file: str | None,
    stage_timings: dict[str, float],
    enforce_ranker_gate: bool = False,
    bundle_sink: list[dict[str, Any]] | None = None,
    precomputed_bundle: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Run the supported local lite CV engine and build its full result."""
    bundle = (
        precomputed_bundle
        if isinstance(precomputed_bundle, dict)
        else _lite_candidate_bundle(
            params,
            cfg,
            cached_count=cached_count,
            semantic_preflight=semantic_preflight,
        )
    )
    if bundle is None:
        return None
    if bundle_sink is not None and precomputed_bundle is None:
        # 上层早退失败后需要继续走完整链路时，可复用同一份 lite 候选，
        # 避免对同一张图重复执行颜色分离和骨架追踪。
        bundle_sink.append(bundle)
    lite = bundle["lite"]
    lite_curves = list(bundle["curves"])
    runner_preserve_curves = list(
        bundle.get("runner_preserve_curves") or []
    )
    hollow_curves = list(bundle["hollow_curves"])
    stacked_panel_curves = list(bundle.get("stacked_panel_curves") or [])
    plot_area = list(bundle["plot_area"])
    pre_kind = str(bundle["pre_kind"] or "")
    pre_image = bundle["pre_image"]
    semantic_preflight = bundle["semantic_preflight"]
    lite_trace_geometry = str(bundle["trace_geometry"] or "")
    reference_geometry = bundle["reference_geometry"]
    stage_timings["lite_trace_seconds"] = float(bundle["trace_seconds"])
    evidence_fusion = _empty_evidence_fusion_report(
        expected_count=int(cached_count or 0),
        reason=(
            "disabled"
            if not cfg.get("use_evidence_fusion", True)
            else "no_extra_candidates"
        ),
        baseline_count=len(lite_curves),
        extra_counts={
            "lite_keep_runners": len(runner_preserve_curves),
            "hollow_marker": len(hollow_curves),
            "stacked_panel": len(stacked_panel_curves),
        },
    )
    ranker_requested = bool(cfg.get("use_evidence_ranker", False))
    ranker_model = (
        load_evidence_ranker(cfg.get("evidence_ranker_model"))
        if ranker_requested else None
    )
    fusion_candidate_features: dict[int, dict[str, Any]] = {}
    fusion_candidates: list[dict[str, Any]] = []
    extra_for_fusion: dict[str, list[dict[str, Any]]] = {}
    if runner_preserve_curves:
        extra_for_fusion["lite_keep_runners"] = runner_preserve_curves
    if hollow_curves:
        extra_for_fusion["hollow_marker"] = hollow_curves
    if stacked_panel_curves:
        extra_for_fusion["stacked_panel"] = stacked_panel_curves
    # 即使没有额外候选，只要启用排序模型且 lite 数量恰好为 K，也做一次
    # 基线结构评估：若轨迹只是贴底基线等低证据结果，早退路径不直接返回，
    # 而是交给更强的 Plottracer/foreground 链路，再与 lite 候选统一融合。
    need_baseline_assessment = bool(
        ranker_requested
        and cached_count
        and len(lite_curves) == int(cached_count)
    )
    need_route_quality_features = bool(
        enforce_ranker_gate
        and cached_count
        and len(lite_curves) == int(cached_count)
    )
    if (
        cfg.get("use_evidence_fusion", True)
        and cached_count
        and (
            extra_for_fusion
            or need_baseline_assessment
            or need_route_quality_features
        )
    ):
        fusion_started = time.monotonic()
        try:
            lite_curves, evidence_fusion = _fuse_curve_candidates(
                params["image_path"],
                lite_curves,
                extra_for_fusion,
                int(cached_count),
                text_boxes=bundle["text_boxes"],
                legend_boxes=bundle["semantic_legend_boxes"],
                plot_area=plot_area,
                ranker_model=ranker_model,
                ranker_requested=ranker_requested,
                candidate_sink=fusion_candidates,
                assess_baseline=True,
            )
            fusion_candidate_features = {
                id(candidate.get("curve")): dict(candidate.get("features") or {})
                for candidate in fusion_candidates
                if isinstance(candidate.get("curve"), dict)
            }
        except Exception as fusion_exc:
            evidence_fusion = _empty_evidence_fusion_report(
                expected_count=int(cached_count),
                reason=f"fusion_error:{type(fusion_exc).__name__}",
                baseline_count=len(lite_curves),
                extra_counts={
                    key: len(value) for key, value in extra_for_fusion.items()
                },
            )
        stage_timings["evidence_fusion_seconds"] = round(
            time.monotonic() - fusion_started,
            3,
        )

    if not evidence_fusion.get("teleport_repairs") and pre_image is not None:
        lite_curves, teleport_repairs = _repair_curves_teleport_artifacts(
            lite_curves,
            image_shape=pre_image.shape[:2],
            text_boxes=bundle["text_boxes"],
            plot_area=plot_area,
        )
        if teleport_repairs.get("applied_count"):
            evidence_fusion = {
                **evidence_fusion,
                "teleport_repairs": teleport_repairs,
            }

    # 排序模型给出的 0–1 分数还用于“是否可直接接受 lite”的质量门。阈值随
    # 模型 JSON 一起由训练集分组交叉验证校准；早退路径不通过时只增加一次
    # 回退，不丢弃 lite 候选，后续仍会与 Plottracer 结果统一比较。
    lite_quality_gate: dict[str, Any] = {
        "enabled": False,
        "passed": True,
        "score": evidence_fusion.get("selected_score_mean"),
        "threshold": None,
        "reason": "ranker_unavailable",
    }
    if ranker_requested and ranker_model is not None:
        selected_score = evidence_fusion.get("selected_score_mean")
        raw_threshold = ranker_model.get("accept_score_threshold")
        try:
            threshold = float(raw_threshold)
        except (TypeError, ValueError):
            threshold = float("nan")
        if (
            selected_score is not None
            and np.isfinite(float(selected_score))
            and np.isfinite(threshold)
        ):
            passed = bool(float(selected_score) >= threshold)
            lite_quality_gate = {
                "enabled": True,
                "passed": passed,
                "score": round(float(selected_score), 6),
                "threshold": round(float(threshold), 6),
                "reason": "score_above_threshold" if passed else "low_evidence_score",
            }
            if enforce_ranker_gate and not passed:
                return None

    calibration_started = time.monotonic()
    curves, calibration = _try_real_axis_calibration(
        params["image_path"],
        lite_curves,
        cfg,
        semantics=semantic_preflight,
    )
    stage_timings["calibration_seconds"] = round(
        time.monotonic() - calibration_started,
        3,
    )

    curves, rejected_fragments = _filter_curve_fragments(
        curves,
        figure_kind=pre_kind,
        image_height=(
            int(pre_image.shape[0]) if pre_image is not None else 500
        ),
        image=pre_image,
    )
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # lite 快路径必须服从独立曲线数 K。旧实现会在曲线数不等时仍直接
    # 返回，导致“少一条/多一条”的轨迹被当成成功结果并跳过 Plottracer。
    # 数量不一致时不在这里硬裁：直接返回 None，让上层继续走更完整的
    # Plottracer/trained-foreground 链路，保证质量优先于错误加速。
    lite_count_mismatch = (
        cached_count is not None
        and len(curves) != int(cached_count)
    )
    if lite_count_mismatch:
        return None
    # ##20261218 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    # 早退路径（enforce_ranker_gate=True）除了数量必须等于 K，还必须通过
    # 连续轨迹的通用结构门禁。这里有意识地把“数量够”与“轨迹完整”分开：
    # 错误骨架同样可以凑满 K 条。门禁不通过时不输出低质量结果，而是交给
    # Plottracer/foreground 完整链路，后续仍可用同一份 lite 候选参与融合。
    lite_route_gate: dict[str, Any] = {
        "enabled": False,
        "passed": True,
        "reason": "not_early_route",
    }
    if (
        enforce_ranker_gate
        and cached_count is not None
        and not _lite_marker_early_route_allowed(pre_kind, curves)
    ):
        lite_route_gate = {
            "enabled": True,
            "passed": False,
            "reason": "marker_requires_evidence_fusion",
            "figure_kind": pre_kind,
            "evaluated_continuous_curves": 0,
            "failed_curve_count": 0,
            "failed_curves": [],
        }
        return None
    if enforce_ranker_gate and cached_count is not None:
        # 进入早退质量门后必须先显式启用；否则下面沿用初始的
        # enabled=False，会让整段结构检查成为永远不会执行的分支。
        lite_route_gate = {
            "enabled": True,
            "passed": True,
            "reason": "pending_quality_probe",
        }
        missing_feature_curves = [
            curve for curve in curves
            if id(curve) not in fusion_candidate_features
        ]
        if missing_feature_curves:
            try:
                fusion_candidate_features.update(
                    _route_quality_features_for_curves(
                        params["image_path"],
                        curves,
                        text_boxes=bundle["text_boxes"],
                        legend_boxes=bundle["semantic_legend_boxes"],
                        plot_area=plot_area,
                    )
                )
            except Exception as route_probe_exc:
                lite_route_gate = {
                    "enabled": True,
                    "passed": False,
                    "reason": (
                        "quality_probe_error:"
                        f"{type(route_probe_exc).__name__}"
                    ),
                }
        failed_curve_quality: list[dict[str, Any]] = []
        evaluated_continuous = 0
        # 特征探测异常时保持失败状态直接返回 None，让上层走更强链路，
        # 不能用缺失特征继续评估并覆盖真实错误原因。
        if bool(lite_route_gate.get("passed")):
            for curve_index, curve in enumerate(curves):
                features = fusion_candidate_features.get(id(curve)) or {}
                # 连续骨架质量门不适用于离散 marker 中心；marker 候选在
                # 进入前已经通过列覆盖、连通块、直径与点数证据检查。
                is_marker = (
                    curve.get("trace_kind") == "marker_only"
                    or _curve_is_hollow_marker(curve)
                )
                if is_marker:
                    continue
                evaluated_continuous += 1
                failures = _continuous_curve_quality_failures(
                    features,
                    _LITE_EARLY_ROUTE_QUALITY_LIMITS,
                )
                if failures:
                    failed_curve_quality.append({
                        "curve_index": curve_index,
                        "failures": failures,
                    })
            passed = not failed_curve_quality
            lite_route_gate = {
                "enabled": True,
                "passed": passed,
                "reason": (
                    "structural_quality_passed"
                    if passed else "low_structural_quality"
                ),
                "evaluated_continuous_curves": evaluated_continuous,
                "failed_curve_count": len(failed_curve_quality),
                "failed_curves": failed_curve_quality[:3],
                "thresholds": {
                    name: {
                        "direction": direction,
                        "threshold": float(threshold),
                    }
                    for name, (direction, threshold)
                    in _LITE_EARLY_ROUTE_QUALITY_LIMITS.items()
                },
            }
        if not bool(lite_route_gate.get("passed")):
            return None
    n_curves = len(curves)
    confidences = [float(c.get("confidence") or 0.0) for c in curves]
    count_resolution = dict(params.get("count_resolution") or {})
    count_source = str(
        count_resolution.get("source")
        or ("lite_auto" if cached_count is None else "resolved_count")
    )
    marker_curve_count = sum(
        isinstance(curve, dict)
        and curve.get("trace_kind") == "marker_only"
        for curve in curves
    )
    continuous_curve_count = len(curves) - marker_curve_count
    if curves and marker_curve_count == len(curves):
        effective_trace_geometry = "marker_only"
    elif marker_curve_count and continuous_curve_count:
        effective_trace_geometry = "mixed_curve_and_marker"
    else:
        effective_trace_geometry = lite_trace_geometry or "continuous_curve"
    marker_segmented = bool(marker_curve_count)
    method_components = [
        "lab_xy_colour_clustering",
        "run_aware_skeleton_tracing",
        "semantic_ocr_x_axis_calibration",
        "figure_specific_peak_analysis",
    ]
    if marker_segmented:
        method_components.insert(
            1,
            "discrete_marker_component_centroids",
        )
    method = (
        "lab_xy_colour_clustering+discrete_marker_components"
        "+semantic_axis_calibration"
        if effective_trace_geometry == "marker_only"
        else (
            "lab_xy_colour_clustering+independent_marker_and_skeleton"
            "+semantic_axis_calibration"
            if effective_trace_geometry == "mixed_curve_and_marker"
            else "lab_xy_colour_clustering+skeleton+semantic_axis_calibration"
        )
    )
    data: dict[str, Any] = {
        "n_curves": n_curves,
        "calibration": calibration,
        "coordinate_space": calibration.get("coordinate_space") or "pixel",
        "calibration_confidence": calibration.get("calibration_confidence"),
        "plot_area": plot_area,
        "engine": "matcurvs_lite",
        "method": method,
        "method_components": method_components,
        "provenance": {
            "engine": "matcurvs_lite",
            "note": "supported lightweight local CV route",
            "reference_stick_geometry": reference_geometry,
            "trace_geometry": effective_trace_geometry,
            "segmentation_paths": {
                "discrete_marker_components": marker_curve_count,
                "continuous_skeleton": continuous_curve_count,
            },
        },
        "trace_geometry": effective_trace_geometry,
        "evidence_fusion": evidence_fusion,
        "lite_route_gate": lite_route_gate,
        "fallback_used": False,
        "fallback_tool": None,
        "local_engine_route": "lite_cv",
        "count_source": count_source,
        "count_resolution": count_resolution,
        "curve_fragment_filter": {
            "rejected_count": len(rejected_fragments),
            "rejected": rejected_fragments,
        },
        "curve_count_guard": {
            "expected_count": (
                int(cached_count) if cached_count is not None else None
            ),
            "final_count": n_curves,
            "passed": not lite_count_mismatch,
        },
        "cached_curve_count": cached_count,
        "mean_confidence": (
            round(sum(confidences) / len(confidences), 3)
            if confidences else 0.0
        ),
        "trace_side": _trace_side_for_figure(pre_kind),
        "parallel_trace_split": bool(pre_kind == "xps_deconvolution"),
    }
    data["curves"] = _summarize_curve_list(curves, calibration)
    data["curve_completeness"] = _require_nonempty_curve_points(
        data["curves"],
        "matcurvs_lite",
        min_x_span_ratio=(
            0.12 if pre_kind == "xps_deconvolution" else 0.25
        ),
    )
    semantics = _image_semantics(
        params["image_path"],
        cfg,
        data["curves"],
    )
    semantics = _apply_reference_stick_geometry_hint(
        semantics,
        reference_geometry,
    )
    data["reference_stick_patterns"] = list(
        (lite.get("metadata") or {}).get("reference_stick_patterns") or []
    )
    data["curves"] = _apply_curve_labels(data["curves"], semantics)
    data["semantic_context"] = semantics
    data["peak_analysis"] = _analyze_spectrum_peaks(
        data["curves"],
        semantics,
    )
    if pre_kind == "energy_curve":
        data["profile_analysis"] = _analyze_energy_profiles(
            data["curves"],
            semantics,
            calibration,
        )
    source = "matcurvs_lite"
    gate_reasons = (
        []
        if lite_quality_gate.get("passed", True)
        else ["lite_low_evidence_score"]
    )
    lite_status, lite_reasons = _local_curve_status(
        data,
        source,
        extra_reasons=gate_reasons,
    )
    data["status"] = lite_status
    data["lite_quality_gate"] = lite_quality_gate
    lite_marker_only = data.get("trace_geometry") == "marker_only"
    lite_marker_segmented = bool(data.get("provenance", {}).get(
        "segmentation_paths",
        {},
    ).get("discrete_marker_components"))
    data["review_required"] = bool(
        lite_status == "degraded"
        or lite_marker_only
        or not lite_quality_gate.get("passed", True)
        or not data["curve_completeness"].get("passed", False)
    )
    limitations: list[str] = []
    if not calibration.get("y_axis_calibrated", False):
        limitations.append(
            "y 轴无数字刻度；y 保留像素坐标，intensity_relative 按每条曲线 0–1 归一化"
        )
    if lite_status == "degraded":
        limitations.append(
            "x 轴标定、曲线完整性或标签绑定仍需人工复核"
        )
    if lite_marker_only:
        limitations.append(
            "离散 marker 图：仅恢复 marker 中心，不将稀疏点强连成连续轨迹，"
            "不报告曲线交点或等效电路参数"
        )
    elif lite_marker_segmented:
        limitations.append(
            "部分曲线为离散 marker：只输出 marker 中心，不跨空白补连线；"
            "连续曲线仍使用骨架路径"
        )
    data["limitations"] = limitations
    if lite_status == "ok":
        data.pop("degradation_reasons", None)
    else:
        data["degradation_reasons"] = _curve_degradation_reasons(
            data,
            source,
            lite_reasons,
        )
    _write_tool_progress(
        progress_file,
        stage="curve_export",
        label="峰位与可靠性分析完成，正在生成曲线、峰位和 overlay 文件",
        progress=0.94,
    )
    export_started = time.monotonic()
    data = _write_curve_exports(
        output_root / f"{run_id}_lite",
        image_path=params["image_path"],
        data=data,
        semantics=semantics,
    )
    stage_timings["export_seconds"] = round(
        time.monotonic() - export_started,
        3,
    )
    data["stage_timings"] = dict(stage_timings)
    extraction_file = Path(str(data.get("extraction_file") or ""))
    if extraction_file.is_file():
        extraction_file.write_text(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            ),
            encoding="utf-8",
        )
    coordinate_space = str(calibration.get("coordinate_space") or "")
    eis_plot_type = str(
        (data.get("eis_analysis") or {}).get("plot_type") or ""
    )
    if calibration.get("y_axis_calibrated") or coordinate_space == "real":
        if pre_kind == "eis_spectrum":
            if eis_plot_type == "nyquist":
                coordinate_note = "x/y 轴均已通过图内数字刻度恢复为真实 Z′ / −Z″ 坐标"
            elif eis_plot_type == "warburg_linear":
                coordinate_note = (
                    "x/y 轴均已通过图内数字刻度恢复为真实坐标"
                    "（Z′–ω^-0.5 Warburg 线性图）"
                )
            else:
                coordinate_note = "x/y 轴均已通过图内数字刻度恢复为真实坐标"
        else:
            coordinate_note = (
                "x/y 轴均已通过图内数字刻度恢复为真实坐标；"
                "相对强度仍按单条曲线 0～1 归一化"
            )
    elif calibration.get("calibrated") or coordinate_space == "x_real_y_pixel":
        coordinate_note = "x 轴已恢复真实坐标，y 轴保留像素坐标"
    else:
        coordinate_note = "返回像素坐标，x 轴未可靠标定"
    caveat = (
        "使用本地 MatCurvs lite 引擎（颜色分离+骨架追踪+语义 OCR 坐标标定）；"
        + coordinate_note
    )
    if lite_marker_only:
        caveat = (
            "使用本地 MatCurvs lite 引擎（颜色分离+离散 marker 中心检测+语义 OCR 坐标标定）；"
            + coordinate_note
            + "；marker-only 图不连线"
        )
    elif lite_marker_segmented:
        caveat = (
            "使用本地 MatCurvs lite 引擎（颜色分离+独立 marker 中心分割与"
            "连续骨架并行+语义 OCR 坐标标定）；"
            + coordinate_note
            + "；离散 marker 不跨空白补连线"
        )
    if trajectory_cache is not None:
        _store_trajectory_cache(
            trajectory_cache,
            data,
            source=source,
            caveat=caveat,
            status=lite_status,
            degradation_reasons=lite_reasons,
        )
    return _result(
        "extract_curves",
        params,
        data,
        source,
        caveat,
        status=lite_status,
        attempts=attempts,
        degradation_reasons=(
            lite_reasons if lite_status == "degraded" else None
        ),
    )


def _fuse_baseline_with_lite_candidates(
    params: dict[str, Any],
    cfg: dict[str, Any],
    baseline_curves: list[dict[str, Any]],
    *,
    cached_count: int | None,
    semantic_preflight: dict[str, Any] | None,
    legend_boxes: list[list[float]] | None = None,
    precomputed_bundle: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    """为 Plottracer/foreground 结果补跑一次 lite 候选并做证据融合。"""
    if not cfg.get("use_evidence_fusion", True):
        return baseline_curves, _empty_evidence_fusion_report(
            expected_count=int(cached_count or 0),
            reason="disabled",
            baseline_count=len(baseline_curves),
        ), 0.0
    if not cached_count:
        return baseline_curves, _empty_evidence_fusion_report(
            expected_count=int(cached_count or 0),
            reason="curve_count_unavailable",
            baseline_count=len(baseline_curves),
        ), 0.0
    started = time.monotonic()
    try:
        bundle = (
            precomputed_bundle
            if isinstance(precomputed_bundle, dict)
            else _lite_candidate_bundle(
                params,
                cfg,
                cached_count=int(cached_count),
                semantic_preflight=semantic_preflight,
            )
        )
        if bundle is None:
            return baseline_curves, _empty_evidence_fusion_report(
                expected_count=int(cached_count),
                reason="lite_candidates_unavailable",
                baseline_count=len(baseline_curves),
            ), round(time.monotonic() - started, 3)
        extra_curves: dict[str, list[dict[str, Any]]] = {
            "lite": list(bundle["curves"]),
        }
        if bundle.get("runner_preserve_curves"):
            extra_curves["lite_keep_runners"] = list(
                bundle["runner_preserve_curves"]
            )
        if bundle["hollow_curves"]:
            extra_curves["hollow_marker"] = list(bundle["hollow_curves"])
        if bundle.get("stacked_panel_curves"):
            extra_curves["stacked_panel"] = list(bundle["stacked_panel_curves"])
        effective_legend_boxes = (
            list(legend_boxes or [])
            or list(bundle["semantic_legend_boxes"] or [])
        )
        ranker_requested = bool(cfg.get("use_evidence_ranker", False))
        ranker_model = (
            load_evidence_ranker(cfg.get("evidence_ranker_model"))
            if ranker_requested else None
        )
        fused, report = _fuse_curve_candidates(
            params["image_path"],
            baseline_curves,
            extra_curves,
            int(cached_count),
            text_boxes=bundle["text_boxes"],
            legend_boxes=effective_legend_boxes,
            plot_area=bundle["plot_area"],
            ranker_model=ranker_model,
            ranker_requested=ranker_requested,
        )
        # ##20261218 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 融合只能替换候选，不能破坏自身承诺的 K 条契约。若选出的额外
        # 候选会被下游通用碎片过滤删除，整次融合回滚到原基线，避免
        # “先选 K 条、再删成 K-1/K-2 条”的数量回退。
        if report.get("applied") and len(fused) > 1:
            pre_image = bundle.get("pre_image")
            image_height = (
                int(pre_image.shape[0])
                if pre_image is not None and getattr(pre_image, "shape", None)
                else 500
            )
            filtered, post_rejected = _filter_curve_fragments(
                fused,
                figure_kind=str(bundle.get("pre_kind") or ""),
                image_height=image_height,
                image=pre_image,
            )
            if len(filtered) == int(cached_count):
                fused = filtered
            elif len(baseline_curves) == int(cached_count):
                report = {
                    **report,
                    "applied": False,
                    "reason": "post_filter_rollback",
                    "selected_origins": [
                        "baseline" for _ in baseline_curves
                    ],
                    "changes": 0,
                    "coordinate_space_harmonized": False,
                    "post_filter_rejected": len(post_rejected),
                }
                return (
                    baseline_curves,
                    report,
                    round(time.monotonic() - started, 3),
                )
        return fused, report, round(time.monotonic() - started, 3)
    except Exception as exc:
        return baseline_curves, _empty_evidence_fusion_report(
            expected_count=int(cached_count),
            reason=f"fusion_error:{type(exc).__name__}",
            baseline_count=len(baseline_curves),
        ), round(time.monotonic() - started, 3)


def _degrade(params: dict, reason: str, cfg: dict[str, Any], attempts: int,
             curve_count: int | None = None,
             progress_file: str | None = None,
             auto_axis_probe: dict[str, Any] | None = None,
             semantic_probe: dict[str, Any] | None = None) -> dict:
    """MatCurvs 真实结果失败时的多级 rescue 链。"""
    # ##20261210 qing.zhou [OFFICIAL-DIFF] [HARD-PATH]
    # 官方单链不存在这条多级 rescue。顺序必须先强后弱，并且每一步都写清
    # fallback reason；retry 与 fallback 不能混为一谈。
    degrade_started = time.monotonic()
    stage_timings: dict[str, float] = {}
    output_root = Path(str(cfg["output_root"]))
    output_root.mkdir(parents=True, exist_ok=True)
    run_id = (
        str(params.get("output_id"))
        if params.get("output_id")
        else f"{Path(params['image_path']).stem[:24]}_{uuid.uuid4().hex[:6]}"
    )
    disable_cache = str(
        os.getenv("MATCURVS_DISABLE_TRAJECTORY_CACHE") or ""
    ).strip().lower() in {"1", "true", "yes", "on"}
    cached_count = (
        max(1, int(curve_count))
        if curve_count is not None
        else (None if disable_cache else _cached_curve_count(
            params["image_path"],
            cfg,
        ))
    )
    semantic_preflight = (
        dict(semantic_probe)
        if isinstance(semantic_probe, dict)
        and semantic_probe.get("available")
        else None
    )
    trajectory_cache = None
    if cached_count and not disable_cache:
        trajectory_cache = _trajectory_cache_path(
            params["image_path"],
            cached_count,
            cfg,
            bool(params.get("pixel_only", False)),
        )
        try:
            cached_payload = json.loads(
                trajectory_cache.read_text(encoding="utf-8")
            )
            cached_data = cached_payload.get("data") or {}
            extraction_file = Path(str(
                cached_data.get("extraction_file") or ""
            ))
            if extraction_file.is_file():
                try:
                    cached_data["curve_completeness"] = _require_nonempty_curve_points(
                        list(cached_data.get("curves") or []),
                        "trajectory_cache",
                    )
                except RuntimeError:
                    trajectory_cache.unlink(missing_ok=True)
                    cached_data = {}
            if cached_data:
                _write_tool_progress(
                    progress_file,
                    stage="curves_cache_hit",
                    label="命中同内容曲线缓存，正在刷新峰位和导出结果",
                    progress=0.99,
                )
                cached_data["trajectory_cache_hit"] = True
                cached_output = Path(
                    str(cached_data.get("output_dir") or "")
                )
                cached_curves = list(cached_data.get("curves") or [])
                cached_image = cv2.imread(
                    params["image_path"],
                    cv2.IMREAD_COLOR,
                )
                if cached_curves and cached_image is not None:
                    cached_curves = _annotate_curve_color_classes(
                        cached_curves,
                        cached_image,
                    )
                    cached_data["curves"] = cached_curves
                cached_semantics = (
                    _image_semantics(
                        params["image_path"],
                        cfg,
                        cached_curves,
                    )
                    if cached_curves
                    else cached_data.get("semantic_context") or {}
                )
                if cached_curves and cached_semantics:
                    cached_semantics = _apply_reference_stick_geometry_hint(
                        cached_semantics,
                        _reference_stick_geometry_from_data(cached_data),
                    )
                    cached_data["semantic_context"] = cached_semantics
                    cached_data["peak_analysis"] = (
                        _analyze_spectrum_peaks(
                            cached_curves,
                            cached_semantics,
                        )
                    )
                    _apply_analysis_contract(
                        cached_data,
                        cached_semantics,
                    )
                    cached_data["review_required"] = bool(
                        cached_data.get("review_required")
                        or not cached_data["analysis_contract"].get(
                            "passed", False
                        )
                    )
                if cached_output.is_dir() and cached_semantics:
                    refreshed_overlay = _write_curve_overlay(
                        output_dir=cached_output,
                        image_path=params["image_path"],
                        curves=list(cached_data.get("curves") or []),
                        semantics=cached_semantics,
                        peak_analysis=list(
                            cached_data.get("peak_analysis") or []
                        ),
                        calibration=dict(
                            cached_data.get("calibration") or {}
                        ),
                    )
                    if refreshed_overlay:
                        cached_data["overlay_file"] = str(
                            refreshed_overlay
                        )
                cached_data["stage_timings"] = {
                    "trajectory_cache_lookup_seconds": round(
                        time.monotonic() - degrade_started,
                        3,
                    ),
                    "trajectory_reused": True,
                }
                cached_source = str(
                    cached_payload.get("source") or "matcurvs_cache"
                )
                # ##20261216 qing.zhou [PROJECT-ONLY] [CACHE]
                # Re-run the real quality gate on cache hits as well.  A cache
                # may have been produced by an older semantic/peak rule, so its
                # stored “ok/degraded” flag must not be trusted blindly.
                cached_kind = str(
                    (cached_data.get("semantic_context") or {}).get(
                        "figure_kind"
                    )
                    or ""
                )
                cached_data["curve_completeness"] = _curve_completeness(
                    list(cached_data.get("curves") or []),
                    source="trajectory_cache",
                    min_x_span_ratio=(
                        0.12 if cached_kind == "xps_deconvolution" else 0.25
                    ),
                )
                cached_status, cached_reasons = _local_curve_status(
                    cached_data,
                    cached_source,
                )
                cached_data["status"] = cached_status
                cached_data["review_required"] = bool(
                    cached_status == "degraded"
                    or not cached_data["curve_completeness"].get("passed", False)
                )
                if cached_status == "ok":
                    cached_data.pop("degradation_reasons", None)
                return _result(
                    "extract_curves",
                    params,
                    cached_data,
                    cached_source,
                    str(
                        cached_payload.get("caveat")
                        or "复用相同图片和参数的已验证曲线轨迹"
                    ),
                    status=cached_status,
                    attempts=0,
                    degradation_reasons=cached_reasons if cached_status == "degraded" else None,
                )
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    # ##20261216 qing.zhou [PROJECT-ONLY] [SPEED]
    # Spectra with OCR-confirmed type and x ticks should not pay for two ~20 s
    # Plottracer normalized attempts (or a CUDA foreground inference) first.
    # The deterministic lite route is tried here and returns immediately when
    # it produces curves. If it fails, the normal Plottracer/foreground rescue
    # chain below still runs.
    prefer_lite = _should_prefer_lite_engine(
        semantic_preflight,
        cached_count,
        cfg,
        image_path=params["image_path"],
    )
    reused_lite_bundle: dict[str, Any] | None = None
    if prefer_lite:
        try:
            early_lite_bundles: list[dict[str, Any]] = []
            early_lite = _try_lite_extraction(
                params,
                cfg,
                output_root=output_root,
                run_id=run_id,
                cached_count=cached_count,
                semantic_preflight=semantic_preflight,
                trajectory_cache=trajectory_cache,
                attempts=attempts,
                progress_file=progress_file,
                stage_timings=stage_timings,
                enforce_ranker_gate=True,
                bundle_sink=early_lite_bundles,
            )
            if early_lite is not None:
                return early_lite
            if early_lite_bundles:
                # 早退门禁拒绝的是“现在直接交付”，不是 lite 候选本身。
                # 完整链路结束后还要把这份候选用于证据融合，因此复用而不重跑。
                reused_lite_bundle = early_lite_bundles[-1]
        except Exception as lite_early_exc:
            reason = f"{reason}; lite fast-path failed: {lite_early_exc}"
        # Do not skip the stronger fallbacks if the fast path returned nothing.
        prefer_lite = False

    # ##20261216 qing.zhou [PROJECT-ONLY] [SPEED]
    # Legend/marker checkpoint inference belongs only to the Plottracer path.
    # Calling it before deciding whether Plottracer runs loaded heavy models on
    # every lite-engine request and dominated first-image latency.
    legend_mask: dict[str, Any] = {
        "enabled": False,
        "boxes": [],
        "status": "not_run_lite_path",
    }
    legend_boxes = None
    manual_marker_hints = params.get("marker_hints")
    if manual_marker_hints:
        marker_hint = {
            "enabled": True,
            "hints": manual_marker_hints,
            "status": "manual",
            "source": "request",
        }
    else:
        marker_hint = {
            "enabled": False,
            "hints": [],
            "status": "not_run_lite_path",
            "source": "plottracer_only",
        }
    marker_hints = (
        marker_hint["hints"]
        if cached_count
        and len(marker_hint["hints"]) == cached_count
        else None
    )

    # --- 第二级：Plottracer automatic-axis extraction ---
    if cfg.get("use_plottracer", True) and cached_count and not prefer_lite:
        _write_tool_progress(
            progress_file,
            stage="curve_tracing",
            label="正在追踪曲线轨迹",
            progress=0.15,
        )
        plottracer_started = time.monotonic()
        # ##20261216 qing.zhou [PROJECT-ONLY] [TIMEOUT] [SPEED]
        # 以前 automatic-axis、axis-yolo、plot-area 三段每段都可能等待一次
        # 完整 Plottracer 超时，单图最坏会叠加到数分钟。这里为整条追踪救援
        # 链设置共享 deadline，并把每次调用的剩余预算传给适配层。
        plottracer_deadline = plottracer_started + max(
            10.0,
            float(cfg.get("plottracer_total_timeout_sec", 45.0)),
        )

        def _remaining_plottracer_timeout() -> int:
            remaining = plottracer_deadline - time.monotonic()
            if remaining < 2.0:
                raise TimeoutError("plottracer_total_timeout_exceeded")
            # 单次最多给 25 秒，既覆盖正常困难图，也避免第一段独占全部预算。
            return max(2, min(25, int(remaining)))

        try:
            legend_mask = _plottracer_legend_masks(
                params["image_path"],
                cfg,
            )
            legend_boxes = legend_mask["boxes"] or None
            if not manual_marker_hints:
                marker_hint = _plottracer_marker_hints(
                    params["image_path"],
                    legend_mask["boxes"],
                    cfg,
                )
                marker_hints = (
                    marker_hint["hints"]
                    if cached_count
                    and len(marker_hint["hints"]) == cached_count
                    else None
                )
            from matcurvs_patch.plottracer_adapter import (
                axis_yolo_reference,
                extract_with_plottracer,
                plot_area_reference,
                should_remove_grid,
            )

            plottracer_binary = cfg.get(
                "plottracer_bin",
                "/root/autodl-tmp/mat-ai/tools-bin/plottracer",
            )
            plottracer_mode = "automatic_axis"
            plot_area = None
            axis_metadata = None
            grid_decision = None
            try:
                if (
                    auto_axis_probe
                    and auto_axis_probe.get(
                        "automatic_axis_plausible"
                    ) is False
                ):
                    raise RuntimeError(
                        "automatic_axis skipped: fewer than three "
                        "numeric y-axis ticks were visible to OCR"
                    )
                extracted = extract_with_plottracer(
                    params["image_path"],
                    n_curves=cached_count,
                    binary=plottracer_binary,
                    timeout=_remaining_plottracer_timeout(),
                    service_socket=str(
                        cfg.get("plottracer_service_socket", "")
                    ),
                    mask_boxes=legend_boxes,
                    marker_hints=marker_hints,
                )
                quality = _plottracer_quality(
                    params["image_path"],
                    extracted,
                    cached_count,
                )
                if not quality["passed"]:
                    raise RuntimeError(
                        "automatic-axis quality gate failed: "
                        + ", ".join(quality["reasons"])
                    )
            except Exception:
                try:
                    reference = axis_yolo_reference(params["image_path"])
                    plottracer_mode = "axis_yolo_normalized"
                except Exception as axis_error:
                    reference = plot_area_reference(params["image_path"])
                    plottracer_mode = "detected_plot_area_normalized"
                    axis_metadata = {
                        "axis_source": "local_plot_area",
                        "axis_error": f"{type(axis_error).__name__}: {axis_error}",
                    }
                plot_area = reference["plot_area"]
                if plottracer_mode == "axis_yolo_normalized":
                    axis_metadata = {
                        key: reference.get(key)
                        for key in (
                            "axis_source",
                            "axis_confidence",
                            "checkpoint",
                            "axis_cpu_fallback",
                            "axis_gpu_error",
                        )
                    }
                    try:
                        extracted = extract_with_plottracer(
                            params["image_path"],
                            n_curves=cached_count,
                            binary=plottracer_binary,
                            timeout=_remaining_plottracer_timeout(),
                            service_socket=str(
                                cfg.get("plottracer_service_socket", "")
                            ),
                            reference_points=reference["reference_points"],
                            locations=reference["locations"],
                            mask_boxes=legend_boxes,
                            marker_hints=marker_hints,
                        )
                        quality = _plottracer_quality(
                            params["image_path"],
                            extracted,
                            cached_count,
                        )
                        if not quality["passed"]:
                            raise RuntimeError(
                                "axis-yolo quality gate failed: "
                                + ", ".join(quality["reasons"])
                            )
                    except Exception as axis_extract_error:
                        reference = plot_area_reference(params["image_path"])
                        plot_area = reference["plot_area"]
                        plottracer_mode = "detected_plot_area_normalized"
                        axis_metadata = {
                            "axis_source": "local_plot_area",
                            "axis_error": (
                                f"{type(axis_extract_error).__name__}: "
                                f"{axis_extract_error}"
                            ),
                        }
                if plottracer_mode == "detected_plot_area_normalized":
                    grid_decision = should_remove_grid(
                        params["image_path"],
                        reference["plot_area"],
                    )
                    extracted = extract_with_plottracer(
                        params["image_path"],
                        n_curves=cached_count,
                        binary=plottracer_binary,
                        timeout=_remaining_plottracer_timeout(),
                        service_socket=str(
                            cfg.get("plottracer_service_socket", "")
                        ),
                        reference_points=reference["reference_points"],
                        locations=reference["locations"],
                        mask_boxes=legend_boxes,
                        marker_hints=marker_hints,
                        extra_args=(
                            ["--remove-grid"]
                            if grid_decision["remove_grid"]
                            else None
                        ),
                    )
                    quality = _plottracer_quality(
                        params["image_path"],
                        extracted,
                        cached_count,
                    )
                    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
                    # 归一化兜底同样必须执行质量门禁。旧实现只计算 quality
                    # 却未检查 passed，错误曲线数或极短碎片会直接进入最终结果；
                    # 门禁失败后抛出异常，由外层救援链接管并回退到 lite/前景路径。
                    if not quality["passed"]:
                        raise RuntimeError(
                            "detected-plot-area normalized quality gate failed: "
                            + ", ".join(quality["reasons"])
                        )
            curves = extracted["curves"]
            _write_tool_progress(
                progress_file,
                stage="curve_traced",
                label="曲线追踪完成，正在标定坐标轴",
                progress=0.52,
            )
            stage_timings["plottracer_seconds"] = round(
                time.monotonic() - plottracer_started,
                3,
            )
            curves, evidence_fusion, fusion_seconds = (
                _fuse_baseline_with_lite_candidates(
                    params,
                    cfg,
                    curves,
                    cached_count=cached_count,
                    semantic_preflight=semantic_preflight,
                    legend_boxes=legend_boxes,
                    precomputed_bundle=reused_lite_bundle,
                )
            )
            stage_timings["evidence_fusion_seconds"] = fusion_seconds
            calibration_started = time.monotonic()
            if not params.get("pixel_only", False):
                curves, real_calibration = _try_real_axis_calibration(
                    params["image_path"],
                    curves,
                    cfg,
                    semantics=semantic_preflight,
                )
            else:
                real_calibration = extracted["metadata"].get(
                    "calibration",
                    {},
                )
            stage_timings["calibration_seconds"] = round(
                time.monotonic() - calibration_started,
                3,
            )
            _write_tool_progress(
                progress_file,
                stage="axis_calibrated",
                label="坐标轴处理完成，正在识别图例和样品名",
                progress=0.72,
            )
            baseline_curves = curves
            curve_count_rejections: list[dict[str, Any]] = []
            instance_router = None
            instance_checkpoint = Path(str(cfg.get(
                "instance_router_checkpoint",
                "",
            )))
            if (
                cfg.get("instance_router_enabled", False)
                and instance_checkpoint.is_file()
            ):
                try:
                    from matcurvs_patch.ink_router import (
                        route_instance_candidate,
                    )
                    from matcurvs_patch.lite_engine import detect_plot_area
                    from matcurvs_patch.precision_engine import (
                        extract_query_embedding,
                    )

                    image = cv2.imread(
                        params["image_path"],
                        cv2.IMREAD_COLOR,
                    )
                    if image is None:
                        raise FileNotFoundError(params["image_path"])
                    common_plot_area = (
                        tuple(int(value) for value in plot_area)
                        if plot_area is not None
                        else tuple(int(value) for value in detect_plot_area(image))
                    )
                    instance = extract_query_embedding(
                        params["image_path"],
                        n_curves=max(1, int(cached_count)),
                        checkpoint=str(instance_checkpoint),
                        foreground_threshold=float(cfg.get(
                            "instance_router_foreground_threshold",
                            0.7,
                        )),
                        plot_area=common_plot_area,
                    )
                    instance_curves = instance["curves"]
                    if len(instance_curves) != int(cached_count):
                        raise RuntimeError(
                            "instance curve count mismatch: "
                            f"{len(instance_curves)}/{int(cached_count)}"
                        )
                    router = route_instance_candidate(
                        image,
                        common_plot_area,
                        baseline_curves,
                        instance_curves,
                        score_margin=float(cfg.get(
                            "instance_router_score_margin",
                            0.27,
                        )),
                        min_instance_precision=float(cfg.get(
                            "instance_router_min_precision",
                            0.45,
                        )),
                    )
                    instance_router = {
                        **router,
                        "checkpoint": str(instance_checkpoint),
                        "instance_metadata": instance["metadata"],
                    }
                    if router["selected"] == "instance":
                        curves = instance_curves
                        if not params.get("pixel_only", False):
                            curves, real_calibration = (
                                _try_real_axis_calibration(
                                    params["image_path"],
                                    curves,
                                    cfg,
                                    semantics=semantic_preflight,
                                )
                            )
                        else:
                            real_calibration = {
                                "calibrated": False,
                                "fully_calibrated": False,
                                "coordinate_space": "pixel",
                            }
                except Exception as instance_exc:
                    instance_router = {
                        "selected": "baseline",
                        "status": "error",
                        "error": (
                            f"{type(instance_exc).__name__}: "
                            f"{instance_exc}"
                        ),
                    }
                if _instance_router_requires_foreground_rescue(
                    instance_router
                ):
                    # The instance router is an independent identity check.
                    # A K mismatch means Plottracer's geometry-only gate is not
                    # sufficient evidence to finalize; let the next-stage
                    # trained-foreground rescue run instead of accepting a
                    # plausible but under-segmented trace set.
                    raise RuntimeError(
                        "independent instance router curve-count conflict; "
                        "escalating to trained foreground"
                    )
            xrd_reference_comparison = None
            xrd_color_curves = None
            xps_color_curves = None
            raman_color_curves = None
            pre_semantics = _image_semantics(
                params["image_path"],
                cfg,
                curves,
            )
            pre_semantics = _apply_reference_stick_geometry_hint(
                pre_semantics,
                (semantic_preflight or {}).get(
                    "reference_stick_geometry"
                ),
            )
            reference_labels = _looks_like_xrd_reference_comparison(
                pre_semantics
            )
            if reference_labels:
                refined_curves, xrd_reference_comparison = (
                    _refine_xrd_reference_comparison(
                        image_path=params["image_path"],
                        curves=curves,
                        calibration=real_calibration,
                        plot_area=plot_area,
                        reference_labels=reference_labels,
                    )
                )
                if xrd_reference_comparison.get("applied"):
                    refinement_decision = (
                        _xrd_reference_refinement_decision(
                            cached_count=int(cached_count),
                            reference_labels=reference_labels,
                            refined_count=len(refined_curves),
                            comparison=xrd_reference_comparison,
                        )
                    )
                    for field in (
                        "expected_raw_count",
                        "expected_sample_count",
                        "reference_card_count",
                    ):
                        xrd_reference_comparison[field] = int(
                            refinement_decision[field]
                        )
                    xrd_reference_comparison["status"] = (
                        refinement_decision["status"]
                    )
                    if refinement_decision["accepted"]:
                        curves = refined_curves
                        real_calibration["coordinate_space"] = (
                            xrd_reference_comparison.get("coordinate_space")
                            or real_calibration.get("coordinate_space")
                        )
                    else:
                        # 审计字段必须反映最终生效状态，不能在回滚后仍留下
                        # applied=true 让调用方误以为参考卡已被移除。
                        xrd_reference_comparison["applied"] = False
                        xrd_reference_comparison["rollback_reason"] = (
                            refinement_decision["rollback_reason"]
                        )
                        curve_count_rejections.append({
                            "stage": "xrd_reference_comparison",
                            "candidate_count": len(refined_curves),
                            "expected_count": int(cached_count),
                            "expected_sample_count": int(
                                refinement_decision[
                                    "expected_sample_count"
                                ]
                            ),
                            "action": "rolled_back",
                        })
            elif pre_semantics.get("technique") == "XPS":
                refined_curves, xps_color_curves = _refine_xps_color_curves(
                    image_path=params["image_path"],
                    curves=curves,
                    calibration=real_calibration,
                    plot_area=plot_area,
                    semantics=pre_semantics,
                )
                if len(refined_curves) == int(cached_count):
                    curves = refined_curves
                    real_calibration["coordinate_space"] = (
                        xps_color_curves.get("coordinate_space")
                        or real_calibration.get("coordinate_space")
                    )
                else:
                    curve_count_rejections.append({
                        "stage": "xps_color_curves",
                        "candidate_count": len(refined_curves),
                        "expected_count": int(cached_count),
                        "action": "rolled_back",
                    })
            elif pre_semantics.get("technique") == "Raman":
                refined_curves, raman_color_curves = (
                    _refine_raman_color_curves(
                        image_path=params["image_path"],
                        curves=curves,
                        calibration=real_calibration,
                        plot_area=plot_area,
                        semantics=pre_semantics,
                    )
                )
                if len(refined_curves) == int(cached_count):
                    curves = refined_curves
                    real_calibration["coordinate_space"] = (
                        raman_color_curves.get("coordinate_space")
                        or real_calibration.get("coordinate_space")
                    )
                else:
                    curve_count_rejections.append({
                        "stage": "raman_color_curves",
                        "candidate_count": len(refined_curves),
                        "expected_count": int(cached_count),
                        "action": "rolled_back",
                    })
            elif pre_semantics.get("technique") == "XRD":
                refined_curves, xrd_color_curves = _refine_xrd_colored_curves(
                    image_path=params["image_path"],
                    curves=curves,
                    calibration=real_calibration,
                    plot_area=plot_area,
                    semantics=pre_semantics,
                )
                if len(refined_curves) == int(cached_count):
                    curves = refined_curves
                    real_calibration["coordinate_space"] = (
                        xrd_color_curves.get("coordinate_space")
                        or real_calibration.get("coordinate_space")
                    )
                else:
                    curve_count_rejections.append({
                        "stage": "xrd_color_curves",
                        "candidate_count": len(refined_curves),
                        "expected_count": int(cached_count),
                        "action": "rolled_back",
                    })
            curves, rejected_fragments = _filter_curve_fragments(
                curves,
                figure_kind=str(
                    (pre_semantics or {}).get("figure_kind") or ""
                ),
                image_height=int(
                    (pre_semantics or {}).get("image_height") or 500
                ),
                image=cv2.imread(
                    params["image_path"],
                    cv2.IMREAD_COLOR,
                ),
            )
            # ##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
            # Plottracer 基线可与 lite 的离散 marker 候选融合。最终 method/
            # provenance 必须随真正选中的轨迹更新，否则会出现“曲线已走
            # discrete_marker_components，顶层仍声称纯 Plottracer”的误导。
            marker_trace_count = sum(
                isinstance(curve, dict)
                and curve.get("trace_kind") == "marker_only"
                for curve in curves
            )
            continuous_trace_count = len(curves) - marker_trace_count
            if curves and marker_trace_count == len(curves):
                trace_geometry = "marker_only"
            elif marker_trace_count and continuous_trace_count:
                trace_geometry = "mixed_curve_and_marker"
            else:
                trace_geometry = "continuous_curve"
            fusion_selected_non_baseline = bool(
                evidence_fusion.get("applied")
                and any(
                    origin != "baseline"
                    for origin in (evidence_fusion.get("selected_origins") or [])
                )
            )
            method_components = [
                "plottracer_curve_tracing",
                "axis_yolo_or_opencv_frame",
                "ocr_tick_calibration",
                "spectrum_peak_analysis",
            ]
            if marker_trace_count:
                method_components.insert(
                    1,
                    "discrete_marker_component_centroids",
                )
            effective_method = "plottracer_axis_yolo_ocr_calibration"
            if marker_trace_count and fusion_selected_non_baseline:
                effective_method = (
                    "evidence_fusion+discrete_marker_components"
                    "+axis_yolo_ocr_calibration"
                    if trace_geometry == "marker_only"
                    else "evidence_fusion+independent_marker_and_skeleton"
                    "+axis_yolo_ocr_calibration"
                )
            elif marker_trace_count:
                effective_method += "+discrete_marker_components"
            _write_tool_progress(
                progress_file,
                stage="curve_identity",
                label="图例与样品名绑定完成，正在检测峰值和可靠性",
                progress=0.84,
            )
            data = {
                "n_curves": len(curves),
                "curves": [
                    {
                        "stats": {
                            "n": len(curve.get("pixel_points", [])),
                            "x_min": min((p[0] for p in curve["pixel_points"]), default=None),
                            "x_max": max((p[0] for p in curve["pixel_points"]), default=None),
                            "y_min": min((p[1] for p in curve["pixel_points"]), default=None),
                            "y_max": max((p[1] for p in curve["pixel_points"]), default=None),
                        },
                        "confidence": curve.get("confidence"),
                        "label": curve.get("label"),
                        "panel": curve.get("panel"),
                        "coordinate_space": curve.get(
                            "coordinate_space"
                        ) or (
                            "normalized_manual"
                            if plottracer_mode.endswith("_normalized")
                            else "real"
                        ),
                        "real_points": curve.get("real_points", []),
                        "pixel_points": curve.get("pixel_points", []),
                        "color_class": curve.get("color_class"),
                        "trace_kind": curve.get("trace_kind"),
                        "merged_same_source_noisy_traces": curve.get(
                            "merged_same_source_noisy_traces"
                        ),
                    }
                    for curve in curves[:20]
                ],
                "calibration": real_calibration,
                "pixel_center_correction": extracted["metadata"].get(
                    "pixel_center_correction"
                ),
                "coordinate_space": (
                    real_calibration.get("coordinate_space")
                    or (
                        "normalized_pixel"
                        if plottracer_mode.endswith("_normalized")
                        else "automatic"
                    )
                ),
                "plot_area": plot_area,
                "axis_detection": axis_metadata,
                "grid_removal": grid_decision,
                "legend_mask": legend_mask,
                "marker_hint": marker_hint,
                "marker_hint_used": bool(marker_hints),
                "plottracer_mode": plottracer_mode,
                "automatic_axis_probe": auto_axis_probe,
                # Plottracer + Axis YOLO/OCR is a first-class local MatCurvs
                # engine. Missing upstream checkpoints are provenance, not a
                # degraded flag.
                "engine": "plottracer_local",
                "evidence_fusion": evidence_fusion,
                "method": effective_method,
                "method_components": method_components,
                "trace_geometry": trace_geometry,
                "provenance": {
                    "engine": "plottracer_local",
                    "plottracer_mode": plottracer_mode,
                    "axis_detection": axis_metadata,
                    "trace_geometry": trace_geometry,
                    "segmentation_paths": {
                        "discrete_marker_components": marker_trace_count,
                        "continuous_skeleton": continuous_trace_count,
                    },
                    "instance_router_selected": (
                        instance_router.get("selected")
                        if isinstance(instance_router, dict)
                        else None
                    ),
                },
                "fallback_used": False,
                "fallback_tool": None,
                "count_source": str(
                    (params.get("count_resolution") or {}).get("source")
                    or "curve_count_resolution"
                ),
                "cached_curve_count": cached_count,
                "count_review_required": bool(
                    xrd_reference_comparison
                    and xrd_reference_comparison.get("applied")
                ),
                "curve_quality": quality,
                "curve_fragment_filter": {
                    "rejected_count": len(rejected_fragments),
                    "rejected": rejected_fragments,
                },
                "curve_count_guard": {
                    "expected_count": int(cached_count),
                    "initial_count": len(baseline_curves),
                    "final_count": len(curves),
                    "rejected_refinements": curve_count_rejections,
                },
                "instance_router": instance_router,
                "xrd_reference_comparison": xrd_reference_comparison,
                "xrd_color_curves": xrd_color_curves,
                "xps_color_curves": xps_color_curves,
                "raman_color_curves": raman_color_curves,
                "stage_timings": stage_timings,
            }
            curves = _ensure_steep_segment_densification(
                params["image_path"],
                curves,
                plot_area=plot_area,
            )
            data["curves"] = _summarize_curve_list(
                curves,
                real_calibration,
            )
            data["curve_completeness"] = _require_nonempty_curve_points(
                data["curves"],
                "plottracer",
            )
            semantic_started = time.monotonic()
            semantics = _image_semantics(
                params["image_path"],
                cfg,
                data["curves"],
            )
            semantics = _apply_reference_stick_geometry_hint(
                semantics,
                (semantic_preflight or {}).get(
                    "reference_stick_geometry"
                ),
            )
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 此前 Plottracer 分支在计算 status/peak 前没有 semantic_context，
            # 也没有把角色写回曲线，导致共用规则无法在质量门禁阶段生效。
            data["semantic_context"] = semantics
            data["curves"] = _apply_curve_labels(data["curves"], semantics)
            data["peak_analysis"] = _analyze_spectrum_peaks(
                data.get("curves", []),
                semantics,
            )
            result_source = (
                "plottracer+instance_router"
                if instance_router
                and instance_router.get("selected") == "instance"
                else "plottracer"
            )
            status, quality_reasons = _local_curve_status(
                data,
                result_source,
            )
            y_calibrated = bool(
                real_calibration.get("y_axis_calibrated", False)
            )
            limitations: list[str] = []
            if not y_calibrated:
                limitations.append(
                    "intensity y axis has no numeric scale; y_pixel/relative intensity only"
                )
            if status == "degraded":
                limitations.append(
                    "x axis calibration or curve completeness still requires review"
                )
            data["limitations"] = limitations
            data["status"] = status
            data["review_required"] = bool(
                status == "degraded" or data.get("count_review_required")
            )
            if status == "ok":
                data.pop("degradation_reasons", None)
            else:
                data["degradation_reasons"] = _curve_degradation_reasons(
                    data,
                    result_source,
                    quality_reasons,
                )
            if real_calibration.get("coordinate_space") == "real":
                result_caveat = (
                    "使用本地 MatCurvs Plottracer 提取曲线，并通过 Axis YOLO + "
                    "OCR 完成双轴标定"
                )
            elif real_calibration.get("coordinate_space") == "x_real_y_pixel":
                result_caveat = (
                    "使用本地 MatCurvs Plottracer 提取曲线，并通过 Axis YOLO + "
                    "OCR 恢复 x 轴；y 轴无数值刻度，保留像素 y"
                )
            elif plottracer_mode == "detected_plot_area_normalized":
                result_caveat = (
                    "使用本地 MatCurvs Plottracer 在检测绘图区内提取归一化像素曲线；"
                    "x 轴未可靠标定"
                )
            elif plottracer_mode == "axis_yolo_normalized":
                result_caveat = (
                    "使用本地 MatCurvs Plottracer + Axis YOLO 定位绘图区并提取"
                    "归一化像素曲线；x 轴未可靠标定"
                )
            else:
                result_caveat = (
                    "使用本地 MatCurvs Plottracer 自动轴与颜色路径提取曲线；"
                    "需结合标定结果复核"
                )
            if status == "degraded":
                result_caveat += "；当前标定/完整性不足，状态为 degraded"
            if marker_trace_count:
                marker_subject = (
                    "全部轨迹均为离散 marker 中心"
                    if trace_geometry == "marker_only"
                    else "部分轨迹使用离散 marker 中心"
                )
                result_caveat += (
                    f"；{marker_subject}（不沿 marker 外轮廓连线或跨空白补线）"
                )
            stage_timings["semantic_ocr_seconds"] = round(
                time.monotonic() - semantic_started,
                3,
            )
            _write_tool_progress(
                progress_file,
                stage="curve_export",
                label="峰位与可靠性分析完成，正在生成曲线、峰位和 overlay 文件",
                progress=0.94,
            )
            export_started = time.monotonic()
            data = _write_curve_exports(
                output_root / f"{run_id}_plottracer",
                image_path=params["image_path"],
                data=data,
                semantics=semantics,
            )
            stage_timings["export_seconds"] = round(
                time.monotonic() - export_started,
                3,
            )
            stage_timings["degrade_total_seconds"] = round(
                time.monotonic() - degrade_started,
                3,
            )
            _write_tool_progress(
                progress_file,
                stage="curve_output_ready",
                label="曲线坐标、峰位和 overlay 已生成",
                progress=0.99,
            )
            data["stage_timings"] = stage_timings
            data["extraction_file"] = str(
                output_root
                / f"{run_id}_plottracer"
                / "extraction.json"
            )
            Path(data["extraction_file"]).write_text(
                json.dumps(
                    data,
                    ensure_ascii=False,
                    indent=2,
                    default=_json_default,
                ),
                encoding="utf-8",
            )
            if trajectory_cache is not None:
                _store_trajectory_cache(
                    trajectory_cache,
                    data,
                    source=result_source,
                    caveat=result_caveat,
                    status=status,
                    degradation_reasons=quality_reasons,
                )
            return _result(
                "extract_curves",
                params,
                data,
                result_source,
                result_caveat,
                status=status,
                attempts=attempts,
                degradation_reasons=quality_reasons,
            )
        except Exception as pt_exc:
            reason = f"{reason}; plottracer failed: {pt_exc}"

    # --- 第三级：L1-trained foreground alternative ---
    foreground_checkpoint = Path(str(cfg.get("foreground_checkpoint", "")))
    if cached_count and foreground_checkpoint.is_file() and not prefer_lite:
        try:
            from matcurvs_patch.foreground_engine import extract as foreground_extract

            # ##20261217 qing.zhou [PROJECT-ONLY] [STABILITY]
            # foreground 与 Axis YOLO 共用进程级 CUDA 推理锁。
            with MODEL_INFERENCE_LOCK:
                trained = foreground_extract(
                    params["image_path"],
                    checkpoint=str(foreground_checkpoint),
                    n_curves=cached_count,
                    threshold=float(cfg.get("foreground_threshold", 0.25)),
                    spatial_weight=float(
                        cfg.get("foreground_spatial_weight", 0.5)
                    ),
                    separation_mode=str(
                        cfg.get("separation_mode", "adaptive")
                    ),
                )
            curves = trained["curves"]
            foreground_quality = _trained_foreground_quality(
                curves,
                cached_count,
            )
            if not foreground_quality["passed"]:
                raise RuntimeError(
                    "trained foreground quality gate failed: "
                    + ", ".join(foreground_quality["reasons"])
                )
            curves, evidence_fusion, fusion_seconds = (
                _fuse_baseline_with_lite_candidates(
                    params,
                    cfg,
                    curves,
                    cached_count=cached_count,
                    semantic_preflight=semantic_preflight,
                    legend_boxes=legend_boxes,
                    precomputed_bundle=reused_lite_bundle,
                )
            )
            stage_timings["evidence_fusion_seconds"] = fusion_seconds
            # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
            # trained-foreground 独立返回分支此前绕过通用碎片/重复去重，
            # 导致前景模型把一条谱线拆成两条近同一轨迹时仍直接输出。
            # 与 Plottracer 路径保持同一质量契约：融合后执行同一过滤器。
            foreground_pre_image = (
                reused_lite_bundle.get("pre_image")
                if isinstance(reused_lite_bundle, dict)
                else None
            )
            foreground_image_height = (
                int(foreground_pre_image.shape[0])
                if foreground_pre_image is not None
                and getattr(foreground_pre_image, "shape", None)
                else 500
            )
            foreground_figure_kind = str(
                (
                    reused_lite_bundle.get("pre_kind")
                    if isinstance(reused_lite_bundle, dict)
                    else None
                )
                or (semantic_preflight or {}).get("figure_kind")
                or ""
            )
            filtered_foreground_curves, foreground_filter_rejected = (
                _filter_curve_fragments(
                    curves,
                    figure_kind=foreground_figure_kind,
                    image_height=foreground_image_height,
                    image=foreground_pre_image,
                )
            )
            if filtered_foreground_curves:
                curves = filtered_foreground_curves
                if foreground_filter_rejected:
                    evidence_fusion = {
                        **evidence_fusion,
                        "foreground_filter_rejected": len(
                            foreground_filter_rejected
                        ),
                        "foreground_filter_reasons": [
                            str(item.get("reason") or "unknown")
                            for item in foreground_filter_rejected
                        ],
                    }
            curves, calibration = _try_real_axis_calibration(
                params["image_path"],
                curves,
                cfg,
                semantics=semantic_preflight,
            )
            confs = [curve.get("confidence", 0) for curve in curves]
            data = {
                "n_curves": len(curves),
                "curves": curves,
                "calibration": calibration,
                "plot_area": trained["metadata"].get("plot_area"),
                "separation_route": trained["metadata"].get("separation_route"),
                "engine": "matcurvs_trained_foreground",
                "evidence_fusion": evidence_fusion,
                "method": "local_foreground_checkpoint+axis_yolo_ocr_calibration",
                "method_components": [
                    "local_trained_foreground_separation",
                    "axis_yolo_or_opencv_frame",
                    "ocr_tick_calibration",
                ],
                "provenance": {
                    "engine": "matcurvs_trained_foreground",
                    "checkpoint": str(foreground_checkpoint),
                    "separation_route": trained["metadata"].get("separation_route"),
                },
                "fallback_used": False,
                "fallback_tool": None,
                "count_source": str(
                    (params.get("count_resolution") or {}).get("source")
                    or "curve_count_resolution"
                ),
                "cached_curve_count": cached_count,
                "mean_confidence": round(sum(confs) / len(confs), 3) if confs else 0,
            }
            data["curves"] = _summarize_curve_list(curves, calibration)
            fg_marker_count = sum(
                isinstance(curve, dict)
                and curve.get("trace_kind") == "marker_only"
                for curve in curves
            )
            if curves and fg_marker_count == len(curves):
                fg_trace_geometry = "marker_only"
            elif fg_marker_count:
                fg_trace_geometry = "mixed_curve_and_marker"
            else:
                fg_trace_geometry = "continuous_curve"
            marker_only_trace = fg_trace_geometry == "marker_only"
            data["trace_geometry"] = fg_trace_geometry
            if isinstance(data.get("provenance"), dict):
                data["provenance"]["trace_geometry"] = data["trace_geometry"]
            data["curve_completeness"] = _require_nonempty_curve_points(
                data["curves"],
                "matcurvs_trained_foreground",
            )
            semantics = _image_semantics(
                params["image_path"],
                cfg,
                data["curves"],
            )
            semantics = _apply_reference_stick_geometry_hint(
                semantics,
                (semantic_preflight or {}).get(
                    "reference_stick_geometry"
                ),
            )
            data["semantic_context"] = semantics
            data["curves"] = _apply_curve_labels(data["curves"], semantics)
            data["peak_analysis"] = _analyze_spectrum_peaks(
                data["curves"],
                semantics,
            )
            source = "matcurvs_trained_foreground"
            status, quality_reasons = _local_curve_status(data, source)
            limitations: list[str] = []
            if not calibration.get("y_axis_calibrated", False):
                limitations.append(
                    "intensity y axis has no numeric scale; y_pixel/relative intensity only"
                )
            if status == "degraded":
                limitations.append(
                    "x axis calibration or curve completeness still requires review"
                )
            data["limitations"] = limitations
            data["status"] = status
            data["review_required"] = bool(status == "degraded")
            if status == "ok":
                data.pop("degradation_reasons", None)
            else:
                data["degradation_reasons"] = _curve_degradation_reasons(
                    data,
                    source,
                    quality_reasons,
                )
            data = _write_curve_exports(
                output_root / f"{run_id}_foreground",
                image_path=params["image_path"],
                data=data,
                semantics=semantics,
            )
            caveat = (
                "使用本地 MatCurvs trained-foreground 引擎提取曲线，"
                + (
                    "x 轴已通过 Axis YOLO + OCR 标定"
                    if calibration.get("x_axis_calibrated")
                    else "x 轴未通过可靠标定"
                )
            )
            if status == "degraded":
                caveat += "；当前结果状态为 degraded，需人工复核"
            if marker_only_trace:
                caveat += (
                    "；证据融合选用了空心 marker 中心链（离散数据点，"
                    "不沿 marker 外轮廓连线）"
                )
            if trajectory_cache is not None:
                _store_trajectory_cache(
                    trajectory_cache,
                    data,
                    source=source,
                    caveat=caveat,
                    status=status,
                    degradation_reasons=quality_reasons,
                )
            return _result(
                "extract_curves", params, data, source, caveat,
                status=status, attempts=attempts,
                degradation_reasons=quality_reasons,
            )
        except Exception as foreground_exc:
            reason = f"{reason}; trained_foreground failed: {foreground_exc}"

    # --- 第四级：lite 引擎 ---
    if cfg.get("use_lite_engine", True):
        try:
            lite_result = _try_lite_extraction(
                params,
                cfg,
                output_root=output_root,
                run_id=run_id,
                cached_count=cached_count,
                semantic_preflight=semantic_preflight,
                trajectory_cache=trajectory_cache,
                attempts=attempts,
                progress_file=progress_file,
                stage_timings=stage_timings,
                precomputed_bundle=reused_lite_bundle,
            )
            if lite_result is not None:
                return lite_result
        except Exception as lite_exc:
            reason = f"{reason}; lite_engine failed: {lite_exc}"

    # --- 第五级：OpenCV 峰位（原有降级） ---
    fallback_name = cfg.get("fallback", "analyze_xrd_image")
    # ##20261215 qing.zhou [HARD-PATH] [PROJECT-ONLY]
    # analyze_xrd_image 只是 XRD 的像素域兜底，不能把 GCD/DOS/EIS 图
    # 包装成“degraded:analyze_xrd_image”。图型 OCR 明确不是 XRD 时宁可返回
    # needs_review/error，也不生成误导性的 XRD 峰位。
    detected_technique = str(
        (semantic_probe or {}).get("technique") or ""
    )
    if (
        fallback_name == "analyze_xrd_image"
        and semantic_probe
        and semantic_probe.get("available")
        and detected_technique != "XRD"
    ):
        return _result(
            "extract_curves",
            params,
            {
                "error": "curve_extraction_failed",
                "fallback_skipped": "xrd_fallback_not_applicable",
                "detected_technique": detected_technique or "Generic",
                "matcurvs_error": reason,
            },
            "none",
            "曲线引擎均失败；图型预判不是 XRD，已跳过 XRD 专用 OpenCV 兜底，需人工复核",
            status="error",
            attempts=attempts,
        )
    try:
        from mcp_servers.materials_calc import TOOLS as CALC_TOOLS

        fallback_fn = CALC_TOOLS.get(fallback_name)
        if fallback_fn is None:
            raise KeyError(fallback_name)
        fb = fallback_fn(image_path=params["image_path"])
        data = {
            "fallback_used": True,
            "fallback_tool": fallback_name,
            "fallback_result": fb,
            "matcurvs_error": reason,
        }
        return _result(
            "extract_curves", params, data, f"degraded:{fallback_name}",
            "MatCurvs 与轻量引擎均不可用，已降级为 OpenCV 像素域峰位提取；无真实坐标标定",
            status="degraded", attempts=attempts,
            degradation_reasons=[
                "opencv_pixel_fallback",
                "axis_calibration_unavailable",
            ],
        )
    except Exception as exc:
        return _result(
            "extract_curves", params,
            {"error": "all_paths_failed", "matcurvs_error": reason, "fallback_error": str(exc)},
            "none", "MatCurvs 全链路失败", status="error", attempts=attempts,
        )


def _lite_stats(curve: dict[str, Any]) -> dict[str, Any]:
    """把 lite 曲线的像素范围整理成与 postprocess _stats 相同形状的摘要。"""
    pts = curve.get("points") or []
    return {
        "n": len(pts),
        "x_min": curve.get("x_min_px"),
        "x_max": curve.get("x_max_px"),
        "y_min": curve.get("y_min_px"),
        "y_max": curve.get("y_max_px"),
    }


def _map_axis_value(mapping: dict[str, Any], pixel: float) -> float:
    slope, intercept = [float(value) for value in mapping["coefficients"]]
    transformed = slope * float(pixel) + intercept
    if mapping.get("kind") == "log10":
        return float(10.0 ** transformed)
    return float(transformed)


def _recover_cropped_linear_tick(
    mapping: dict[str, Any],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    """Restore one edge-cropped tick label from an arithmetic tick sequence.

    This is deliberately narrow: at least three equally spaced ticks must
    already exist, the adjacent OCR fragment must be a visible prefix of the
    expected next number, and its box must sit near the predicted next tick.
    Random annotations and unrelated numeric labels are therefore left alone.
    """
    if mapping.get("kind") != "linear":
        return mapping
    observations: list[tuple[float, float, str]] = []
    for tick in mapping.get("ticks") or []:
        try:
            observations.append((
                float(tick["pixel"]),
                float(tick["value"]),
                "mapping",
            ))
        except (KeyError, TypeError, ValueError):
            continue
    robust = diagnostics.get("robust_tick_filter") or {}
    for tick in robust.get("rejected_ticks") or []:
        try:
            observations.append((
                float(tick["pixel"]),
                float(tick["value"]),
                "rejected_ocr",
            ))
        except (KeyError, TypeError, ValueError):
            continue
    observations.sort(key=lambda item: item[0])
    if len(observations) < 4:
        return mapping

    best_indices: tuple[int, ...] = ()
    best_step = 0.0
    for size in range(len(observations), 2, -1):
        for indices in combinations(range(len(observations)), size):
            pixels = np.asarray(
                [observations[index][0] for index in indices],
                dtype=float,
            )
            values = np.asarray(
                [observations[index][1] for index in indices],
                dtype=float,
            )
            if np.any(np.diff(pixels) <= 1e-9):
                continue
            steps = np.diff(values)
            step = float(np.median(steps))
            if abs(step) <= 1e-9:
                continue
            tolerance = max(1e-9, abs(step) * 0.02)
            if not np.all(np.abs(steps - step) <= tolerance):
                continue
            pixel_steps = np.diff(pixels)
            if (
                pixel_steps.min() <= 0
                or pixel_steps.max() > pixel_steps.min() * 1.5
            ):
                continue
            best_indices = indices
            best_step = step
            break
        if best_indices:
            break
    if len(best_indices) < 3:
        return mapping

    selected = [observations[index] for index in best_indices]
    selected_pixels = np.asarray([item[0] for item in selected], dtype=float)
    selected_values = np.asarray([item[1] for item in selected], dtype=float)
    pixel_step = float(np.median(np.diff(selected_pixels)))
    next_pixel = float(selected_pixels[-1] + pixel_step)
    next_value = float(selected_values[-1] + best_step)
    if abs(next_value - round(next_value)) > 1e-6:
        return mapping
    next_text = str(int(round(abs(next_value))))

    recovered = None
    for index, (pixel, value, source) in enumerate(observations):
        if index in best_indices:
            continue
        if pixel <= float(selected_pixels[-1]):
            continue
        if abs(pixel - next_pixel) > max(8.0, abs(pixel_step) * 0.30):
            continue
        if abs(value - round(value)) > 1e-6:
            continue
        fragment = str(int(round(abs(value))))
        if not (
            len(fragment) < len(next_text)
            and next_text.startswith(fragment)
        ):
            continue
        recovered = (pixel, value, next_pixel, next_value, fragment)
        break
    if recovered is None:
        return mapping

    _, ocr_value, predicted_pixel, predicted_value, fragment = recovered
    mapping_ticks = [
        {
            "pixel": float(tick["pixel"]),
            "value": float(tick["value"]),
        }
        for tick in mapping.get("ticks") or []
        if "pixel" in tick and "value" in tick
    ]
    mapping_ticks.append({
        "pixel": predicted_pixel,
        "value": predicted_value,
    })
    mapping_ticks.sort(key=lambda tick: tick["pixel"])
    pixels = np.asarray(
        [tick["pixel"] for tick in mapping_ticks],
        dtype=float,
    )
    values = np.asarray(
        [tick["value"] for tick in mapping_ticks],
        dtype=float,
    )
    slope, intercept = np.polyfit(pixels, values, 1)
    mapping["ticks"] = mapping_ticks
    mapping["coefficients"] = [float(slope), float(intercept)]
    diagnostics["cropped_tick_recovery"] = {
        "ocr_fragment": fragment,
        "ocr_value": ocr_value,
        "recovered_value": predicted_value,
        "predicted_pixel": predicted_pixel,
        "reason": "edge_cropped_tick_prefix_and_spacing",
    }
    return mapping


def _axis_mapping_quality(mapping: dict[str, Any]) -> dict[str, Any]:
    ticks = list(mapping.get("ticks") or [])
    if mapping.get("kind") not in {"linear", "log10"} or len(ticks) < 2:
        return {
            "calibrated": False,
            "confidence": 0.0,
            "tick_count": len(ticks),
            "reasons": ["insufficient_numeric_ticks"],
        }
    ordered = sorted(
        (
            (float(tick["pixel"]), float(tick["value"]))
            for tick in ticks
        ),
        key=lambda item: item[0],
    )
    pixels = np.asarray([item[0] for item in ordered], dtype=float)
    values = np.asarray([item[1] for item in ordered], dtype=float)
    if len(np.unique(pixels)) < 2 or np.ptp(values) <= 0:
        return {
            "calibrated": False,
            "confidence": 0.0,
            "tick_count": len(ticks),
            "reasons": ["degenerate_tick_positions_or_values"],
        }
    log = mapping.get("kind") == "log10"
    transformed = np.log10(values) if log else values
    pixel_steps = np.diff(pixels)
    value_steps = np.diff(transformed)
    monotonic_pixels = bool(
        np.all(pixel_steps > 0) or np.all(pixel_steps < 0)
    )
    monotonic_values = bool(
        np.all(value_steps > 0)
        or np.all(value_steps < 0)
        or (log and np.all(value_steps != 0))
    )
    slope, intercept = [float(value) for value in mapping["coefficients"]]
    predicted = slope * pixels + intercept
    residual_rms = float(np.sqrt(np.mean((predicted - transformed) ** 2)))
    normalized_residual = residual_rms / max(1e-12, float(np.ptp(transformed)))
    tick_factor = min(0.95, 0.45 + 0.15 * min(len(ticks), 4))
    residual_factor = 1.0 / (1.0 + 25.0 * normalized_residual)
    confidence = tick_factor * residual_factor
    reasons = []
    if not monotonic_pixels:
        confidence *= 0.45
        reasons.append("non_monotonic_tick_positions")
    if not monotonic_values:
        confidence *= 0.45
        reasons.append("non_monotonic_tick_values")
    if normalized_residual > 0.01:
        reasons.append("high_linearization_residual")
    return {
        "calibrated": True,
        "confidence": round(float(max(0.0, min(0.95, confidence))), 4),
        "tick_count": len(ticks),
        "tick_factor": round(float(tick_factor), 4),
        "normalized_residual": round(normalized_residual, 8),
        "monotonic_pixels": monotonic_pixels,
        "monotonic_values": monotonic_values,
        "reasons": reasons,
    }


def _axis_reliable(
    mapping: dict[str, Any],
    quality: dict[str, Any],
    diagnostics: dict[str, Any],
) -> bool:
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 断轴/分段轴会被 OCR 当成一组等间距刻度拟合，平均置信度仍可能超过
    # 0.60，但线性残差已经明显异常。残差超过 1% 时不能把整根轴声称为
    # 完整 real 坐标；退回 x_real_y_pixel 或 pixel，等待分段标定方案。
    residual = quality.get("normalized_residual")
    try:
        residual_ok = (
            residual is None or float(residual) <= 0.01
        )
    except (TypeError, ValueError):
        residual_ok = False
    return bool(
        quality.get("calibrated")
        and int(quality.get("tick_count") or 0) >= 3
        and float(quality.get("confidence") or 0.0) >= 0.60
        and residual_ok
        and not bool(diagnostics.get("synthetic_ticks_used"))
        and mapping.get("kind") in {"linear", "log10"}
    )


def _clamp_extent_to_zero_boundary(
    tick_values: list[float],
    left_value: float,
    right_value: float,
) -> tuple[float, float, bool]:
    """Don't extrapolate below zero when zero is the visible lower tick.

    OCR tick labels are positioned around the digit center, while the plot
    frame can extend a few pixels farther.  A linear fit then produces a
    small negative value such as -29 even though the chart explicitly starts
    at 0.  If visible ticks are anchored at zero and never go negative, treat
    zero as the physical boundary instead of inventing a negative axis.
    """
    # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # 仅当可见刻度明确以 0 为下界时生效；包含负刻度的坐标轴不受影响。
    finite_ticks: list[float] = []
    for value in tick_values:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric):
            finite_ticks.append(numeric)
    if len(finite_ticks) < 2:
        return left_value, right_value, False
    low_tick = min(finite_ticks)
    high_tick = max(finite_ticks)
    tolerance = max(1e-6, abs(high_tick - low_tick) * 1e-6)
    if abs(low_tick) > tolerance or high_tick <= 0.0:
        return left_value, right_value, False
    clamped_left = max(0.0, float(left_value))
    clamped_right = max(0.0, float(right_value))
    changed = (
        clamped_left != float(left_value)
        or clamped_right != float(right_value)
    )
    return clamped_left, clamped_right, changed


def _nonnegative_zero_floor(mapping: dict[str, Any]) -> float | None:
    """Return 0 when the calibrated axis is anchored at a nonnegative 0 tick."""
    values: list[float] = []
    for tick in mapping.get("ticks") or []:
        if not isinstance(tick, dict):
            continue
        try:
            value = float(tick.get("value"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            values.append(value)
    if len(values) < 2:
        return None
    low, high = min(values), max(values)
    tolerance = max(1e-6, abs(high - low) * 1e-6)
    if abs(low) <= tolerance and high > 0.0:
        return 0.0
    return None


def _map_curves_to_calibration(
    curves: list[dict[str, Any]],
    calibration: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    curves = [
        _normalize_curve_pixel_fields(curve)
        for curve in curves
        if isinstance(curve, dict)
    ]
    x_mapping = calibration.get("x", {})
    y_mapping = calibration.get("y", {})
    diagnostics = calibration.get("diagnostics", {})
    x_reliable = _axis_reliable(
        x_mapping,
        _axis_mapping_quality(x_mapping),
        diagnostics.get("x", {}),
    )
    y_reliable = _axis_reliable(
        y_mapping,
        _axis_mapping_quality(y_mapping),
        diagnostics.get("y", {}),
    )
    if not x_reliable:
        return curves, "pixel"
    space = "real" if y_reliable else "x_real_y_pixel"
    x_zero_floor = _nonnegative_zero_floor(x_mapping)
    mapped = []
    for curve in curves:
        points = _curve_pixel_points(curve)
        real_points = []
        x_real_y_pixel_points = []
        clamped_to_zero = 0
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            x_value = _map_axis_value(x_mapping, float(point[0]))
            if x_zero_floor is not None and x_value < x_zero_floor:
                # 可见刻度从 0 开始时，图框外少量负向外推是 OCR 中心偏移，
                # 不是真实负坐标；保留像素点，同时把展示坐标限制到 0。
                x_value = x_zero_floor
                clamped_to_zero += 1
            if y_reliable:
                real_points.append([
                    x_value,
                    _map_axis_value(y_mapping, float(point[1])),
                ])
            else:
                x_real_y_pixel_points.append([
                    x_value,
                    float(point[1]),
                ])
        updated = dict(curve)
        updated["pixel_points"] = points
        updated["pixel_coordinates"] = points
        updated["points"] = points
        updated["coordinate_space"] = space
        updated["real_points"] = real_points if y_reliable else []
        updated["x_real_y_pixel_points"] = x_real_y_pixel_points
        if clamped_to_zero:
            updated["x_values_clamped_to_zero"] = clamped_to_zero
        mapped.append(updated)
    return mapped or curves, space


def _parse_axis_label_number(text: str) -> float | None:
    """Parse numeric OCR tick text while rejecting annotations and units."""
    value = str(text or "").strip()
    value = (
        value.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace(",", "")
    )
    value = re.sub(r"\s*°$", "", value)
    if not re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
        value,
    ):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_semantic_axis_tick(text: str) -> tuple[float | None, dict[str, Any] | None]:
    """Parse a tick label, recovering a single leading panel marker.

    OCR often reads the Al 2p tick ``72`` as ``e)72`` when the panel letter
    touches the axis label.  Only an explicit one-letter panel prefix followed
    by a terminator is stripped; arbitrary annotations are still rejected.
    """
    raw = str(text or "").strip()
    direct = _parse_axis_label_number(raw)
    if direct is not None:
        return direct, None
    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 纵轴刻度 OCR 常把紧贴刻度线读成尾部连字符（1500 → 1500-）。只有
    # “完整数字 + 单个尾部横线”才去掉；前导负号或数字中间的范围符不受影响。
    without_trailing_dash = re.sub(r"(?<=\d)\s*[-−–—]$", "", raw)
    if without_trailing_dash != raw:
        value = _parse_axis_label_number(without_trailing_dash)
        if value is not None:
            return value, {
                "method": "trailing_hyphen_removed",
                "raw_text": raw,
                "recovered_text": without_trailing_dash,
                "recovered_value": value,
            }
    stripped = re.sub(
        r"^(?:\(?[A-Za-z]\)|[A-Za-z][).])\s*",
        "",
        raw,
    )
    if stripped != raw:
        normalized = re.sub(r"(?<=\d)\s*[-−–—]$", "", stripped)
        value = _parse_axis_label_number(normalized)
        if value is not None:
            method = (
                "panel_prefix_and_trailing_hyphen_removed"
                if normalized != stripped
                else "panel_prefix_removed"
            )
            return value, {
                "method": method,
                "raw_text": raw,
                "recovered_text": normalized,
                "recovered_value": value,
            }
    return None, None


def _merge_split_numeric_axis_detections(
    detections: list[dict[str, Any]],
    *,
    image_width: int,
    image_height: int,
    axis_y: float,
    low_x: float,
    high_x: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """合并坐标轴下方被 OCR 拆成单字符的数值刻度。

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    论文图里的刻度文字经常带较大的字符间距，PaddleOCR 会把 ``10`` 拆成
    两个独立框 ``1`` 和 ``0``。旧逻辑直接解析每个框，得到错误的 1~8 刻度，
    还会因为十位数字恰好近似线性而给出很高的拟合置信度。

    这里只合并同时满足以下条件的碎片：
    1. 都位于横轴下方的刻度带内；
    2. 纵向处于同一基线、字高相近；
    3. 相邻间距明显小于不同刻度组之间的距离；
    4. 合并后的字符串仍是合法数值。

    因此常规等间距单数字刻度（0, 2, 4, 6, 8）不会被误合并。
    """
    if not detections:
        return detections, []
    height_tolerance = max(18.0, float(image_height) * 0.12)
    x_padding = float(image_width) * 0.06
    fragments: list[dict[str, Any]] = []
    for index, item in enumerate(detections):
        if not isinstance(item, dict):
            continue
        text = str(
            item.get("cleaned_text")
            or item.get("raw_text")
            or item.get("text")
            or ""
        ).strip().replace(" ", "")
        # 只处理单字符数值碎片；已经是 "10" / "-2.5" 的框保持原样。
        if not re.fullmatch(r"[0-9+\-−.]", text):
            continue
        box = _detection_box_xyxy(item, image_width, image_height)
        if box is None:
            continue
        x0, y0, x1, y1 = (float(value) for value in box)
        center_x = (x0 + x1) / 2.0
        center_y = (y0 + y1) / 2.0
        if not (
            axis_y - 0.5
            <= center_y
            <= axis_y + height_tolerance
        ):
            continue
        if not (
            low_x - x_padding
            <= center_x
            <= high_x + x_padding
        ):
            continue
        fragments.append({
            "index": int(index),
            "item": item,
            "text": text,
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "cx": center_x,
            "cy": center_y,
            "height": max(1.0, y1 - y0),
            "score": float(item.get("ocr_score") or item.get("confidence") or 0.0),
        })
    if len(fragments) < 2:
        return detections, []

    fragments.sort(key=lambda item: item["cx"])
    heights = [float(item["height"]) for item in fragments]
    median_height = float(np.median(heights))
    center_diffs = np.diff([
        float(item["cx"]) for item in fragments
    ])
    usual_inter_tick_gap = (
        float(np.percentile(center_diffs, 75))
        if len(center_diffs) >= 2
        else 0.0
    )
    base_center_limit = min(32.0, max(10.0, median_height * 1.65))
    center_limit = base_center_limit
    if usual_inter_tick_gap > 0.0:
        # 同一数字内的字符中心距明显小于不同刻度标签之间的间距；
        # 等间距单数字刻度不会满足该比例关系。
        center_limit = min(
            center_limit,
            usual_inter_tick_gap * 0.58,
        )
    edge_gap_limit = min(18.0, max(8.0, median_height * 0.90))
    vertical_limit = max(3.5, median_height * 0.35)

    def compatible(left: dict[str, Any], right: dict[str, Any]) -> bool:
        center_gap = float(right["cx"]) - float(left["cx"])
        edge_gap = float(right["x0"]) - float(left["x1"])
        left_h = float(left["height"])
        right_h = float(right["height"])
        height_ratio = max(left_h, right_h) / max(1.0, min(left_h, right_h))
        return bool(
            center_gap > 0.0
            and center_gap <= center_limit
            and edge_gap <= edge_gap_limit
            and abs(float(right["cy"]) - float(left["cy"])) <= vertical_limit
            and height_ratio <= 1.75
        )

    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for fragment in fragments:
        if (
            current
            and len(current) < 4
            and compatible(current[-1], fragment)
        ):
            current.append(fragment)
            continue
        if current:
            groups.append(current)
        current = [fragment]
    if current:
        groups.append(current)

    consumed: set[int] = set()
    replacements: dict[int, dict[str, Any]] = {}
    recoveries: list[dict[str, Any]] = []
    for group in groups:
        if len(group) < 2:
            continue
        joined = "".join(str(item["text"]) for item in group)
        normalized = joined.replace("−", "-")
        parsed_value = _parse_axis_label_number(normalized)
        if parsed_value is None or len(normalized) < 2:
            continue
        # "0" + "0" 常来自漏识别十位的 40/50/60 等刻度；合并成 "00"
        # 没有坐标语义，保留为未识别的离群候选更诚实。
        if (
            len(normalized) > 1
            and normalized.startswith("0")
            and "." not in normalized
        ):
            continue
        x0 = min(float(item["x0"]) for item in group)
        y0 = min(float(item["y0"]) for item in group)
        x1 = max(float(item["x1"]) for item in group)
        y1 = max(float(item["y1"]) for item in group)
        first_item = dict(group[0]["item"])
        first_item.update({
            "text": normalized,
            "cleaned_text": normalized,
            "normalized_text": normalized,
            "bbox": [x0, y0, x1, y1],
            "center_x": (x0 + x1) / 2.0,
            "center_y": (y0 + y1) / 2.0,
            "ocr_score": min(float(item["score"]) for item in group),
            "split_tick_fragments": [str(item["text"]) for item in group],
        })
        first_index = min(int(item["index"]) for item in group)
        replacements[first_index] = first_item
        consumed.update(int(item["index"]) for item in group)
        recoveries.append({
            "method": "adjacent_ocr_digit_merge",
            "fragments": [str(item["text"]) for item in group],
            "recovered_text": normalized,
            "recovered_value": float(parsed_value),
            "pixel": round((x0 + x1) / 2.0, 3),
            "bbox": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
        })
    if not replacements:
        return detections, []

    merged: list[dict[str, Any]] = []
    for index, item in enumerate(detections):
        if index in replacements:
            merged.append(replacements[index])
        elif index in consumed:
            continue
        else:
            merged.append(item)
    return merged, recoveries


def _semantic_x_axis_bounds(
    technique: str | None,
) -> tuple[float, float, float] | None:
    """Return (min, max, minimum_span) for common spectroscopic x axes."""
    normalized = str(technique or "").strip().casefold()
    if normalized == "ftir":
        return 200.0, 5000.0, 300.0
    if normalized == "xrd":
        return -5.0, 185.0, 3.0
    if normalized == "raman":
        return 50.0, 5200.0, 20.0
    if normalized == "xps":
        return -20.0, 1650.0, 5.0
    return None


def _calibrate_x_from_semantic_ticks(
    axes: Any,
    image_shape: tuple[int, ...],
    semantics: dict[str, Any] | None,
    *,
    technique: str | None = None,
    plot_area: tuple[float, float, float, float] | list[float] | None = None,
) -> dict[str, Any] | None:
    """Recover x-axis ticks from full-image OCR when the axis crop missed them.

    ##20261215 qing.zhou [PROJECT-ONLY]
    The Axis YOLO crop is usually cleaner, but some multi-panel figures put
    tick labels just outside the crop.  This fallback only accepts numeric
    boxes close to the detected x-axis line, then uses a robust three-point
    consensus fit.  It never invents physical values or uses y-axis numbers.
    """
    if not isinstance(semantics, dict) or not semantics.get("available"):
        return None
    x_axis = getattr(axes, "x_axis", None)
    if not isinstance(x_axis, (list, tuple)) or len(x_axis) < 4:
        return None
    detections = semantics.get("text_detections") or []
    if not isinstance(detections, list) or not detections:
        return None
    height, width = int(image_shape[0]), int(image_shape[1])
    if isinstance(plot_area, (list, tuple)) and len(plot_area) >= 4:
        low_x, _plot_y0, high_x, axis_y = (
            float(plot_area[0]),
            float(plot_area[1]),
            float(plot_area[2]),
            float(plot_area[3]),
        )
    else:
        ax_x1, ax_y1, ax_x2, ax_y2 = (float(value) for value in x_axis[:4])
        low_x = min(ax_x1, ax_x2)
        high_x = max(ax_x1, ax_x2)
        axis_y = (ax_y1 + ax_y2) / 2.0
    detections, split_tick_merges = _merge_split_numeric_axis_detections(
        detections,
        image_width=width,
        image_height=height,
        axis_y=axis_y,
        low_x=low_x,
        high_x=high_x,
    )
    candidates_by_value: dict[float, dict[str, Any]] = {}
    parse_recoveries: list[dict[str, Any]] = []
    for item in detections:
        if not isinstance(item, dict):
            continue
        text = str(
            item.get("cleaned_text")
            or item.get("raw_text")
            or item.get("text")
            or ""
        ).strip()
        value, parse_recovery = _parse_semantic_axis_tick(text)
        if value is None:
            continue
        box = _detection_box_xyxy(item, width, height)
        if box is not None:
            center_x = (box[0] + box[2]) / 2.0
            center_y = (box[1] + box[3]) / 2.0
        else:
            center_x = float(item.get("center_x") or 0.0)
            center_y = float(item.get("center_y") or 0.0)
        # X tick labels live *below* the bottom plot frame.  A small one-pixel
        # tolerance absorbs rasterisation, while the old symmetric window
        # accidentally admitted left y-axis labels (FTIR 0/10/.../70).
        if not (
            axis_y - 0.5 <= center_y
            <= axis_y + max(18.0, height * 0.12)
        ):
            continue
        if not (low_x - width * 0.06 <= center_x <= high_x + width * 0.06):
            continue
        score = float(item.get("ocr_score") or item.get("confidence") or 0.0)
        existing = candidates_by_value.get(value)
        if existing is None or score > existing["ocr_score"]:
            candidates_by_value[value] = {
                "pixel": float(center_x),
                "value": float(value),
                "ocr_score": score,
                "text": text,
                "parse_recovery": parse_recovery,
            }
            if parse_recovery is not None:
                parse_recoveries.append(dict(parse_recovery))
    candidates = sorted(
        candidates_by_value.values(),
        key=lambda item: item["pixel"],
    )
    # Collapse duplicate values at nearly the same x position.
    deduped: list[dict[str, Any]] = []
    for candidate in candidates:
        if deduped and abs(candidate["pixel"] - deduped[-1]["pixel"]) < 2.0:
            if candidate["ocr_score"] > deduped[-1]["ocr_score"]:
                deduped[-1] = candidate
            continue
        deduped.append(candidate)
    candidates = deduped
    if len(candidates) < 3:
        return None

    pixels_all = np.asarray([item["pixel"] for item in candidates], dtype=float)
    values_all = np.asarray([item["value"] for item in candidates], dtype=float)
    best: dict[str, Any] | None = None
    for triple in combinations(range(len(candidates)), 3):
        pixels = pixels_all[list(triple)]
        values = values_all[list(triple)]
        if len(np.unique(pixels)) < 3 or float(np.ptp(values)) <= 1e-9:
            continue
        slope, intercept = np.polyfit(pixels, values, 1)
        if abs(float(slope)) <= 1e-12:
            continue
        value_span = max(1e-9, float(np.ptp(values_all)))
        predicted = slope * pixels_all + intercept
        residual = np.abs(predicted - values_all)
        tolerance = max(1e-6, value_span * 0.035)
        inlier_indices = [
            index for index, error in enumerate(residual)
            if float(error) <= tolerance
        ]
        if len(inlier_indices) < 3:
            continue
        inlier_pixels = pixels_all[inlier_indices]
        if float(np.ptp(inlier_pixels)) < max(12.0, width * 0.18):
            continue
        inlier_values = values_all[inlier_indices]
        if float(np.ptp(inlier_values)) <= 1e-9:
            continue
        slope, intercept = np.polyfit(inlier_pixels, inlier_values, 1)
        fitted = slope * inlier_pixels + intercept
        rms = float(
            np.sqrt(np.mean((fitted - inlier_values) ** 2))
            / max(1e-9, float(np.ptp(inlier_values)))
        )
        score = (
            len(inlier_indices),
            -rms,
            sum(float(candidates[index]["ocr_score"]) for index in inlier_indices),
        )
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "indices": inlier_indices,
                "slope": float(slope),
                "intercept": float(intercept),
            }
    if best is None:
        return None
    inlier_indices = sorted(best["indices"], key=lambda index: candidates[index]["pixel"])
    selected_ticks = [
        {
            "pixel": round(candidates[index]["pixel"], 3),
            "value": candidates[index]["value"],
        }
        for index in inlier_indices
    ]
    # Recover a trailing clipped/merged tick such as OCR "100" for 1000 when
    # an arithmetic sequence already proves the expected next value.
    numeric_recoveries: list[dict[str, Any]] = []
    if len(selected_ticks) >= 4:
        ordered_ticks = sorted(selected_ticks, key=lambda item: item["pixel"])
        pixel_diffs = np.diff([
            float(item["pixel"]) for item in ordered_ticks
        ])
        value_diffs = np.diff([
            float(item["value"]) for item in ordered_ticks
        ])
        pixel_step = float(np.median(pixel_diffs)) if len(pixel_diffs) else 0.0
        value_step = float(np.median(value_diffs)) if len(value_diffs) else 0.0
        arithmetic = bool(
            pixel_step > 1.0
            and abs(value_step) > 1e-9
            and np.all(
                (value_diffs > 0) if value_step > 0 else (value_diffs < 0)
            )
            and np.all(
                np.abs(value_diffs - value_step)
                <= max(1e-6, abs(value_step) * 0.08)
            )
        )
        if arithmetic:
            last_tick = ordered_ticks[-1]
            expected_pixel = float(last_tick["pixel"]) + pixel_step
            expected_value = float(last_tick["value"]) + value_step
            expected_integer = int(round(abs(expected_value)))
            expected_text = str(expected_integer)
            for index, candidate in enumerate(candidates):
                if index in set(inlier_indices):
                    continue
                observed_integer = int(round(abs(float(candidate["value"]))))
                observed_text = str(observed_integer)
                if not (
                    len(observed_text) < len(expected_text)
                    and expected_text.startswith(observed_text)
                ):
                    continue
                if abs(float(candidate["pixel"]) - expected_pixel) > max(
                    8.0,
                    abs(pixel_step) * 0.35,
                ):
                    continue
                selected_ticks.append({
                    "pixel": round(expected_pixel, 3),
                    "value": round(expected_value, 8),
                })
                numeric_recoveries.append({
                    "method": "arithmetic_tick_prefix",
                    "raw_text": candidate.get("text"),
                    "observed_value": candidate.get("value"),
                    "recovered_value": round(expected_value, 8),
                    "observed_pixel": round(float(candidate["pixel"]), 3),
                    "recovered_pixel": round(expected_pixel, 3),
                })
                break
            if numeric_recoveries:
                selected_ticks.sort(key=lambda item: item["pixel"])
                fit_pixels = np.asarray(
                    [float(item["pixel"]) for item in selected_ticks],
                    dtype=float,
                )
                fit_values = np.asarray(
                    [float(item["value"]) for item in selected_ticks],
                    dtype=float,
                )
                slope, intercept = np.polyfit(fit_pixels, fit_values, 1)
                best["slope"] = float(slope)
                best["intercept"] = float(intercept)
                inlier_indices = sorted(
                    {
                        *inlier_indices,
                        *[
                            index
                            for index, candidate in enumerate(candidates)
                            if any(
                                str(candidate.get("text")) == str(rec.get("raw_text"))
                                and abs(float(candidate.get("pixel")) - float(rec.get("observed_pixel"))) < 1e-6
                                for rec in numeric_recoveries
                            )
                        ],
                    }
                )
    mapping = {
        "kind": "linear",
        "coefficients": [best["slope"], best["intercept"]],
        "ticks": selected_ticks,
    }
    quality = _axis_mapping_quality(mapping)
    if (
        not quality.get("calibrated")
        or int(quality.get("tick_count") or 0) < 3
        or float(quality.get("confidence") or 0.0) < 0.60
    ):
        return None
    ordered_values = [
        float(item["value"])
        for item in sorted(selected_ticks, key=lambda tick: tick["pixel"])
    ]
    tick_low = min(ordered_values)
    tick_high = max(ordered_values)
    bounds = _semantic_x_axis_bounds(technique)
    semantic_check: dict[str, Any] = {
        "passed": True,
        "technique": technique or "Generic",
        "visible_tick_range": [tick_low, tick_high],
    }
    if bounds is not None:
        allowed_low, allowed_high, minimum_span = bounds
        passed = bool(
            tick_low >= allowed_low
            and tick_high <= allowed_high
            and (tick_high - tick_low) >= minimum_span
        )
        semantic_check.update({
            "passed": passed,
            "allowed_range": [allowed_low, allowed_high],
            "minimum_span": minimum_span,
            "reason": "range_matches_technique" if passed else "range_conflicts_with_technique",
        })
        if not passed:
            return None

    slope = float(best["slope"])
    intercept = float(best["intercept"])
    plot_left_value = slope * low_x + intercept
    plot_right_value = slope * high_x + intercept
    extent_snaps: list[dict[str, Any]] = []
    if len(selected_ticks) >= 3:
        ordered_ticks = sorted(selected_ticks, key=lambda item: item["pixel"])
        tick_pixels = [float(item["pixel"]) for item in ordered_ticks]
        tick_values = [float(item["value"]) for item in ordered_ticks]
        value_steps = np.diff(tick_values)
        step = float(np.median(value_steps)) if len(value_steps) else 0.0
        if abs(step) > 1e-9 and np.allclose(
            value_steps,
            step,
            atol=max(1e-6, abs(step) * 0.08),
        ):
            def _snap_extent(value: float) -> float:
                snapped = round(value / step) * step
                if abs(snapped - value) <= abs(step) * 0.20:
                    extent_snaps.append({
                        "extrapolated": round(value, 6),
                        "snapped": round(snapped, 6),
                        "tick_step": round(step, 6),
                    })
                    return float(snapped)
                return float(value)

            plot_left_value = _snap_extent(plot_left_value)
            plot_right_value = _snap_extent(plot_right_value)
    extent_zero_clamped = False
    plot_left_value, plot_right_value, extent_zero_clamped = (
        _clamp_extent_to_zero_boundary(
            [float(item["value"]) for item in selected_ticks],
            plot_left_value,
            plot_right_value,
        )
    )
    extent_values = sorted([plot_left_value, plot_right_value])
    x_direction = "decreasing" if plot_left_value > plot_right_value else "increasing"
    rejected = [
        candidates[index]
        for index in range(len(candidates))
        if index not in set(inlier_indices)
    ]
    endpoint_recovery = {
        "ocr_tick_recoveries": (
            parse_recoveries + split_tick_merges + numeric_recoveries
        ),
        "plot_extent_extrapolated": True,
        "plot_left_value": round(float(plot_left_value), 6),
        "plot_right_value": round(float(plot_right_value), 6),
        "extent_snaps": extent_snaps,
        "zero_boundary_clamped": extent_zero_clamped,
    }
    return {
        "mapping": mapping,
        "quality": quality,
        "diagnostics": {
            "primary_method": "semantic_ocr_bottom_ticks",
            "primary_tick_count": len(selected_ticks),
            "primary_status": "success",
            "fallback_triggered": False,
            "fallback_method": "none",
            "fallback_status": "success",
            "selected_method": "full_image_ocr_ticks",
            "synthetic_ticks_used": False,
            "selected_tick_count": len(selected_ticks),
            "scale_type": mapping["kind"],
            "x_direction": x_direction,
            "x_extent_range": [round(value, 6) for value in extent_values],
            "x_plot_left_value": round(float(plot_left_value), 6),
            "x_plot_right_value": round(float(plot_right_value), 6),
            "x_endpoint_recovery": endpoint_recovery,
            "split_tick_merges": split_tick_merges,
            "semantic_check": semantic_check,
            "robust_tick_filter": {
                "applied": True,
                "raw_tick_count": len(candidates),
                "selected_tick_count": len(selected_ticks),
                "selected_scale": mapping["kind"],
                "rejected_ticks": rejected,
                "reason": "three_point_consensus_below_bottom_axis",
            },
            "post_filter_tick_count": len(selected_ticks),
            "post_filter_scale_type": mapping["kind"],
        },
    }


def _tick_digit_match_score(observed: str, expected: float) -> float:
    """Score an OCR-corrupted tick against an arithmetic-sequence candidate."""
    raw = str(observed or "").strip().replace(",", "").replace(" ", "")
    if not raw or not re.fullmatch(r"[0-9+\-.eE]+", raw):
        return 0.0
    observed_digits = re.findall(r"\d", raw)
    if len(observed_digits) < 2:
        return 0.0
    if abs(float(expected) - round(float(expected))) <= 1e-7:
        expected_text = str(int(round(float(expected))))
    else:
        expected_text = f"{float(expected):.6f}".rstrip("0").rstrip(".")
    expected_digits = re.findall(r"\d", expected_text)
    if not expected_digits:
        return 0.0
    if observed_digits == expected_digits:
        return 1.0
    overlap = 0
    remaining = list(expected_digits)
    for digit in observed_digits:
        if digit in remaining:
            overlap += 1
            remaining.remove(digit)
    score = overlap / max(len(observed_digits), len(expected_digits))
    if abs(len(observed_digits) - len(expected_digits)) > 1:
        score *= 0.65
    return float(score)


def _calibrate_y_from_semantic_ticks(
    image_shape: tuple[int, ...] | tuple[int, int],
    semantics: dict[str, Any] | None,
    plot_area: tuple[float, float, float, float] | list[float] | None,
) -> dict[str, Any] | None:
    """Recover a numeric left y axis from OCR ticks and plot geometry.

    ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
    Raman/XPS 图经常明确标有 1000~9000 a.u. 一类 y 刻度，但旧快速路径只
    标定 x 并把 y 固定写成“无数字刻度”。本函数先在左侧刻度带找至少三个
    完整数值刻度，稳健拟合线性步长；随后只对已有 OCR 框恢复缺失前导位
    （例如 0000 恢复为 5000/4000/3000/2000，0001 恢复为 1000）。不会在
    没有 OCR 证据的位置凭空补造刻度。
    """
    if (
        not isinstance(semantics, dict)
        or not semantics.get("available")
        or not isinstance(plot_area, (list, tuple))
        or len(plot_area) < 4
        or not image_shape
        or len(image_shape) < 2
    ):
        return None
    detections = semantics.get("text_detections") or []
    if not isinstance(detections, list) or not detections:
        return None
    height, width = int(image_shape[0]), int(image_shape[1])
    x0, y0, x1, y1 = (float(value) for value in plot_area[:4])
    if x1 <= x0 or y1 <= y0:
        return None
    left_band = max(72.0, width * 0.24)
    right_band = max(6.0, width * 0.025)
    vertical_padding = max(4.0, height * 0.02)

    raw_candidates: list[dict[str, Any]] = []
    for item in detections:
        if not isinstance(item, dict):
            continue
        text = str(
            item.get("cleaned_text")
            or item.get("raw_text")
            or item.get("text")
            or ""
        ).strip()
        if not text:
            continue
        box = _detection_box_xyxy(item, width, height)
        if box is None:
            try:
                center_x = float(item.get("center_x"))
                center_y = float(item.get("center_y"))
            except (TypeError, ValueError):
                continue
        else:
            center_x = (float(box[0]) + float(box[2])) / 2.0
            center_y = (float(box[1]) + float(box[3])) / 2.0
        if not (
            max(0.0, x0 - left_band) <= center_x <= x0 + right_band
            and y0 - vertical_padding <= center_y <= y1 + vertical_padding
        ):
            continue
        parsed, _ = _parse_semantic_axis_tick(text)
        compact = text.replace(" ", "")
        leading_zero_noise = bool(
            re.fullmatch(r"[+-]?0\d+(?:\.\d+)?", compact)
        )
        score = float(item.get("ocr_score") or item.get("confidence") or 0.0)
        raw_candidates.append({
            "pixel": float(center_y),
            "value": parsed if not leading_zero_noise else None,
            "raw_value": parsed,
            "text": text,
            "ocr_score": score,
        })
    exact = [item for item in raw_candidates if item["value"] is not None]
    if len(exact) < 3:
        return None
    # 同一纵坐标或同一数值只留 OCR 分数最高的一条，避免重复框拉高权重。
    exact.sort(key=lambda item: (item["pixel"], -item["ocr_score"]))
    deduped: list[dict[str, Any]] = []
    for item in exact:
        duplicate = next(
            (
                existing for existing in deduped
                if abs(float(existing["pixel"]) - float(item["pixel"])) < 2.0
                or (
                    abs(float(existing["value"]) - float(item["value"]))
                    <= max(1e-7, abs(float(item["value"])) * 1e-7)
                    and abs(float(existing["pixel"]) - float(item["pixel"])) < 8.0
                )
            ),
            None,
        )
        if duplicate is None:
            deduped.append(item)
        elif float(item["ocr_score"]) > float(duplicate["ocr_score"]):
            deduped[deduped.index(duplicate)] = item
    if len(deduped) < 3:
        return None

    pixels_all = np.asarray([item["pixel"] for item in deduped], dtype=float)
    values_all = np.asarray([item["value"] for item in deduped], dtype=float)
    value_span = max(1e-9, float(np.ptp(values_all)))
    best: dict[str, Any] | None = None
    for triple in combinations(range(len(deduped)), 3):
        pixels = pixels_all[list(triple)]
        values = values_all[list(triple)]
        if len(np.unique(pixels)) < 3 or float(np.ptp(values)) <= 1e-9:
            continue
        slope, intercept = np.polyfit(pixels, values, 1)
        if abs(float(slope)) <= 1e-12:
            continue
        predicted = slope * pixels_all + intercept
        tolerance = max(1e-6, value_span * 0.035)
        inliers = [
            index for index, error in enumerate(np.abs(predicted - values_all))
            if float(error) <= tolerance
        ]
        if len(inliers) < 3:
            continue
        inlier_pixels = pixels_all[inliers]
        if float(np.ptp(inlier_pixels)) < max(24.0, (y1 - y0) * 0.20):
            continue
        fitted_slope, fitted_intercept = np.polyfit(
            inlier_pixels,
            values_all[inliers],
            1,
        )
        fitted = fitted_slope * inlier_pixels + fitted_intercept
        rms = float(
            np.sqrt(np.mean((fitted - values_all[inliers]) ** 2))
            / max(1e-9, float(np.ptp(values_all[inliers])))
        )
        if rms > 0.01:
            continue
        score = (
            len(inliers),
            -rms,
            sum(float(deduped[index]["ocr_score"]) for index in inliers),
        )
        if best is None or score > best["score"]:
            best = {
                "score": score,
                "indices": inliers,
                "slope": float(fitted_slope),
                "intercept": float(fitted_intercept),
            }
    if best is None:
        return None

    inlier_indices = sorted(
        best["indices"],
        key=lambda index: float(deduped[index]["pixel"]),
    )
    initial_ticks = [
        {
            "pixel": float(deduped[index]["pixel"]),
            "value": float(deduped[index]["value"]),
            "text": deduped[index]["text"],
            "ocr_score": float(deduped[index]["ocr_score"]),
            "recovery": None,
        }
        for index in inlier_indices
    ]
    ordered_pixels = np.asarray([item["pixel"] for item in initial_ticks], dtype=float)
    ordered_values = np.asarray([item["value"] for item in initial_ticks], dtype=float)
    pixel_steps = np.diff(ordered_pixels)
    value_steps = np.diff(ordered_values)
    if len(pixel_steps) < 2 or float(np.median(pixel_steps)) <= 1.0:
        return None
    # ##20261220 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
    # 一个中间刻度漏识别时，相邻差会出现 1000/500 的倍数跳变。旧实现要求
    # 相邻差全部相等，导致其余 5 个清晰刻度也整体作废。这里要求观测值落在
    # 同一等差格点上、每段间隔是基础步长的整数倍（最多跨 4 格），且像素
    # 跨度与拟合斜率一致；既恢复漏刻度，又不会接受任意离散数字。
    value_direction = 1.0 if float(np.median(value_steps)) >= 0.0 else -1.0
    positive_steps = np.abs(value_steps[value_steps != 0.0])
    if len(positive_steps) == 0:
        return None
    base_value_step = float(np.min(positive_steps))
    if base_value_step <= 1e-9:
        return None
    raw_ratios = value_steps / (value_direction * base_value_step)
    step_counts = np.rint(raw_ratios)
    if (
        np.any(step_counts < 1)
        or np.any(step_counts > 4)
        or np.any(np.abs(raw_ratios - step_counts) > 0.08)
    ):
        return None
    per_unit_pixels = np.abs(pixel_steps) / step_counts
    pixel_step = float(np.median(per_unit_pixels))
    expected_pixel_step = abs(base_value_step / float(best["slope"]))
    if (
        pixel_step <= 1.0
        or abs(pixel_step - expected_pixel_step)
        > max(6.0, expected_pixel_step * 0.25)
        or not np.allclose(
            per_unit_pixels,
            pixel_step,
            rtol=0.25,
            atol=max(4.0, pixel_step * 0.12),
        )
    ):
        return None
    value_step = value_direction * base_value_step

    anchor = initial_ticks[len(initial_ticks) // 2]
    selected_ticks = [dict(item) for item in initial_ticks]
    recovered: list[dict[str, Any]] = []
    existing_pixels = {round(float(item["pixel"]), 3) for item in selected_ticks}
    existing_values = {round(float(item["value"]), 8) for item in selected_ticks}
    for item in raw_candidates:
        if item["value"] is not None:
            continue
        predicted_value = best["slope"] * float(item["pixel"]) + best["intercept"]
        k = int(round((predicted_value - float(anchor["value"])) / value_step))
        expected_value = float(anchor["value"]) + k * value_step
        expected_pixel = float(anchor["pixel"]) + k * pixel_step
        if abs(float(item["pixel"]) - expected_pixel) > max(
            8.0,
            0.30 * abs(pixel_step),
        ):
            continue
        match_score = _tick_digit_match_score(item["text"], expected_value)
        if match_score < 0.50:
            continue
        rounded_pixel = round(float(item["pixel"]), 3)
        rounded_value = round(expected_value, 8)
        if rounded_pixel in existing_pixels or rounded_value in existing_values:
            continue
        selected_ticks.append({
            "pixel": float(item["pixel"]),
            "value": expected_value,
            "text": item["text"],
            "ocr_score": float(item["ocr_score"]),
            "recovery": "digit_sequence_recovery",
        })
        existing_pixels.add(rounded_pixel)
        existing_values.add(rounded_value)
        recovered.append({
            "raw_text": item["text"],
            "recovered_value": round(expected_value, 8),
            "observed_pixel": round(float(item["pixel"]), 3),
            "expected_pixel": round(expected_pixel, 3),
            "digit_match_score": round(match_score, 4),
        })
    selected_ticks.sort(key=lambda item: float(item["pixel"]))
    if len(selected_ticks) < 3:
        return None
    selected_pixels = np.asarray(
        [item["pixel"] for item in selected_ticks],
        dtype=float,
    )
    selected_values = np.asarray(
        [item["value"] for item in selected_ticks],
        dtype=float,
    )
    if float(np.ptp(selected_pixels)) < max(24.0, (y1 - y0) * 0.20):
        return None
    slope, intercept = np.polyfit(selected_pixels, selected_values, 1)
    mapping_ticks = [
        {
            "pixel": round(float(item["pixel"]), 3),
            "value": round(float(item["value"]), 8),
        }
        for item in selected_ticks
    ]
    mapping = {
        "kind": "linear",
        "coefficients": [float(slope), float(intercept)],
        "ticks": mapping_ticks,
    }
    quality = _axis_mapping_quality(mapping)
    if (
        not quality.get("calibrated")
        or int(quality.get("tick_count") or 0) < 3
        or float(quality.get("confidence") or 0.0) < 0.60
        or float(quality.get("normalized_residual") or 0.0) > 0.01
    ):
        return None
    plot_top_value = float(slope) * y0 + float(intercept)
    plot_bottom_value = float(slope) * y1 + float(intercept)
    extent_values = sorted([plot_top_value, plot_bottom_value])
    tick_values = sorted(float(item["value"]) for item in selected_ticks)
    return {
        "mapping": mapping,
        "quality": quality,
        "diagnostics": {
            "primary_method": "semantic_ocr_left_ticks",
            "primary_status": "success",
            "selected_method": "full_image_ocr_left_ticks",
            "selected_tick_count": len(selected_ticks),
            "synthetic_ticks_used": False,
            "scale_type": "linear",
            "y_direction": "decreasing" if slope < 0 else "increasing",
            "y_extent_range": [round(value, 6) for value in extent_values],
            "y_plot_top_value": round(plot_top_value, 6),
            "y_plot_bottom_value": round(plot_bottom_value, 6),
            "y_tick_range": [round(min(tick_values), 6), round(max(tick_values), 6)],
            "recovered_tick_labels": recovered,
            "semantic_check": {
                "passed": True,
                "visible_tick_range": [
                    round(min(tick_values), 6),
                    round(max(tick_values), 6),
                ],
                "reason": "arithmetic_left_axis_consensus",
            },
            "robust_tick_filter": {
                "applied": True,
                "raw_tick_count": len(raw_candidates),
                "selected_tick_count": len(selected_ticks),
                "recovered_tick_count": len(recovered),
            },
        },
    }


def _try_real_axis_calibration(
    image_path: str,
    curves: list[dict[str, Any]],
    cfg: dict[str, Any],
    semantics: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Map pixel points through official axis YOLO and OCR calibration."""

    curves = [
        _normalize_curve_pixel_fields(curve)
        for curve in curves
        if isinstance(curve, dict)
    ]

    image_bgr_fast: np.ndarray | None = None
    if not matcurvs_rule_enabled("steep_segment_densification"):
        curves = _densify_curves_steep_segments(None, curves)
    elif any(
        not bool(curve.get("steep_segment_densification_checked"))
        for curve in curves
    ):
        image_bgr_fast = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr_fast is None:
            return curves, {
                "calibrated": False,
                "fully_calibrated": False,
                "x_axis_calibrated": False,
                "y_axis_calibrated": False,
                "coordinate_space": "pixel",
                "reason": "image_decode_failed",
            }
        curves = _densify_curves_steep_segments(
            image_bgr_fast,
            curves,
        )

    image_sha256 = hashlib.sha256(
        Path(image_path).read_bytes()
    ).hexdigest()
    cache_key = (
        f"{image_sha256}:semantic_v{SEMANTIC_VERSION}"
        f":calibration_v{CALIBRATION_VERSION}"
    )
    cache_file = (
        _runtime_cache_root()
        / "data/matcurvs_outputs/calibration_cache.json"
    )
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    cached = cache.get(cache_key)
    if isinstance(cached, dict) and cached.get("coordinate_space") in {
        "real", "x_real_y_pixel"
    }:
        mapping = cached
        mapped, space = _map_curves_to_calibration(curves, mapping)
        return mapped, {**mapping, "cache_hit": True, "coordinate_space": space}

    # ##20261216 qing.zhou [PROJECT-ONLY] [SPEED] [HARD-PATH]
    # Semantic-first x calibration: the bottom plot frame plus OCR boxes that
    # already exist from the semantic preflight are enough for scientific
    # spectra.  Use them before importing matdeplot/Axis YOLO, which otherwise
    # costs several seconds on the very first image even when axis YOLO only
    # repeats the same x ticks.  Fall back to the old Axis YOLO path whenever
    # the three-point consensus or technique range check does not pass.
    if image_bgr_fast is None:
        image_bgr_fast = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr_fast is None:
            return curves, {
                "calibrated": False,
                "fully_calibrated": False,
                "x_axis_calibrated": False,
                "y_axis_calibrated": False,
                "coordinate_space": "pixel",
                "reason": "image_decode_failed",
            }
    if isinstance(semantics, dict) and semantics.get("available"):
        try:
            from matcurvs_patch.lite_engine import detect_plot_area

            plot_area_fast = detect_plot_area(image_bgr_fast)
            axes_fast = SimpleNamespace(
                x_axis=(
                    float(plot_area_fast[0]),
                    float(plot_area_fast[3]),
                    float(plot_area_fast[2]),
                    float(plot_area_fast[3]),
                )
            )
            fast_fit = _calibrate_x_from_semantic_ticks(
                axes_fast,
                image_bgr_fast.shape,
                semantics,
                technique=str(semantics.get("technique") or ""),
                plot_area=plot_area_fast,
            )
        except Exception:
            fast_fit = None
        if fast_fit is not None:
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 快速路径不能绕过断轴/分段轴残差门禁。此前它只检查拟合置信度
            # 就无条件标为可靠，残差 > 1% 的错误 y 轴仍可能返回 real。
            # 与后续完整路径统一复用 _axis_reliable，不合格时回退到
            # Axis YOLO / 完整 OCR 标定。
            if not _axis_reliable(
                fast_fit["mapping"],
                fast_fit["quality"],
                fast_fit["diagnostics"],
            ):
                fast_fit = None
        if fast_fit is not None:
            x_mapping_fast = fast_fit["mapping"]
            x_quality_fast = {
                **fast_fit["quality"],
                "strictly_reliable": True,
            }
            # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # 同一份左侧 OCR 已包含 y 轴数字刻度时，必须和 x 轴一起标定。
            # 此前快速路径固定把 y 写成 unavailable，导致明确有 1000~9000 a.u.
            # 的 Raman 图仍被描述成“y 轴无数字刻度”。
            y_fit_fast = _calibrate_y_from_semantic_ticks(
                image_bgr_fast.shape,
                semantics,
                plot_area_fast,
            )
            y_reliable_fast = bool(
                y_fit_fast
                and _axis_reliable(
                    y_fit_fast["mapping"],
                    y_fit_fast["quality"],
                    y_fit_fast["diagnostics"],
                )
            )
            if y_reliable_fast and y_fit_fast is not None:
                y_mapping_fast = y_fit_fast["mapping"]
                y_quality_fast = {
                    **y_fit_fast["quality"],
                    "strictly_reliable": True,
                }
                y_diagnostics_fast = y_fit_fast["diagnostics"]
            else:
                y_mapping_fast = {
                    "kind": "unavailable",
                    "coefficients": [],
                    "ticks": [],
                }
                y_quality_fast = _axis_mapping_quality(y_mapping_fast)
                y_diagnostics_fast = {
                    "primary_method": "unavailable",
                    "primary_status": "no_left_numeric_y_ticks",
                    "fallback_triggered": False,
                    "selected_method": "unavailable",
                    "selected_tick_count": 0,
                    "synthetic_ticks_used": False,
                    "scale_type": "unavailable",
                }
            diagnostics_fast = fast_fit["diagnostics"]
            ticks_fast = sorted(
                x_mapping_fast.get("ticks") or [],
                key=lambda tick: float(tick["pixel"]),
            )
            y_ticks_fast = sorted(
                y_mapping_fast.get("ticks") or [],
                key=lambda tick: float(tick["pixel"]),
            )
            calibration_fast = {
                "calibration_version": CALIBRATION_VERSION,
                "calibrated": True,
                "fully_calibrated": y_reliable_fast,
                "ocr_backend": "semantic_ocr",
                "x_axis_calibrated": True,
                "y_axis_calibrated": y_reliable_fast,
                "coordinate_space": (
                    "real" if y_reliable_fast else "x_real_y_pixel"
                ),
                "y_axis_failure": (
                    None
                    if y_reliable_fast
                    else "left_y_ticks_absent_or_unreliable"
                ),
                "calibration_confidence": round(
                    (
                        min(
                            float(x_quality_fast.get("confidence") or 0.0),
                            float(y_quality_fast.get("confidence") or 0.0),
                        )
                        if y_reliable_fast
                        else float(x_quality_fast.get("confidence") or 0.0)
                    ),
                    4,
                ),
                "axis_detection": {
                    "primary_method": "semantic_ocr_fast_path",
                    "selected_source": "semantic_ocr_plot_frame",
                    "axis_yolo_skipped": True,
                    "plot_area": [int(value) for value in plot_area_fast],
                },
                "x_tick_range": [
                    min(float(tick["value"]) for tick in ticks_fast),
                    max(float(tick["value"]) for tick in ticks_fast),
                ],
                "x_extent_range": diagnostics_fast.get("x_extent_range"),
                "x_plot_left_value": diagnostics_fast.get("x_plot_left_value"),
                "x_plot_right_value": diagnostics_fast.get("x_plot_right_value"),
                "x_direction": diagnostics_fast.get("x_direction"),
                "x_endpoint_recovery": diagnostics_fast.get(
                    "x_endpoint_recovery"
                ),
                "semantic_check": diagnostics_fast.get("semantic_check"),
                "y_tick_range": (
                    [
                        min(float(tick["value"]) for tick in y_ticks_fast),
                        max(float(tick["value"]) for tick in y_ticks_fast),
                    ]
                    if y_ticks_fast else None
                ),
                "y_extent_range": y_diagnostics_fast.get("y_extent_range"),
                "y_plot_top_value": y_diagnostics_fast.get("y_plot_top_value"),
                "y_plot_bottom_value": y_diagnostics_fast.get(
                    "y_plot_bottom_value"
                ),
                "y_direction": y_diagnostics_fast.get("y_direction"),
                "x_quality": x_quality_fast,
                "y_quality": y_quality_fast,
                "x": x_mapping_fast,
                "y": y_mapping_fast,
                "diagnostics": {
                    "x": diagnostics_fast,
                    "y": y_diagnostics_fast,
                },
            }
            mapped_fast, space_fast = _map_curves_to_calibration(
                curves,
                calibration_fast,
            )
            cache[cache_key] = calibration_fast
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            temporary_fast = cache_file.with_suffix(".tmp")
            temporary_fast.write_text(
                json.dumps(cache, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temporary_fast, cache_file)
            return mapped_fast or curves, {
                **calibration_fast,
                "coordinate_space": space_fast,
            }

    axis_checkpoint = Path(str(cfg.get("axis_checkpoint", "")))
    axis_detection: dict[str, Any] = {
        "primary_method": "axis_yolo",
        "cpu_fallback": False,
        "gpu_error": None,
        "checkpoint_available": axis_checkpoint.is_file(),
    }
    try:
        matcurvs_src = str(Path(cfg["repo_dir"]) / "src")
        if matcurvs_src not in sys.path:
            sys.path.insert(0, matcurvs_src)
        from matdeplot.calibration import calibrate_axes
        from matdeplot.config import load_paper_config
        from matdeplot.detectors import detect_axes

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(image_path)

        axes = None
        if axis_checkpoint.is_file():
            try:
                # 与 foreground 推理串行，防止同一 CUDA context 并发内核错误。
                with MODEL_INFERENCE_LOCK:
                    axes = detect_axes(
                        Path(image_path),
                        axis_checkpoint,
                        confidence=0.5,
                        device="cpu",
                    )
            except Exception as gpu_exc:
                axis_detection["gpu_error"] = (
                    f"{type(gpu_exc).__name__}: {gpu_exc}"
                )[:500]
        if (
            axis_checkpoint.is_file()
            and (axes is None or axes.x_axis is None or axes.y_axis is None)
        ):
            # ##20261215 qing.zhou [OFFICIAL-DIFF]
            # CUDA misaligned address 不能直接丢弃坐标标定；同一 Axis YOLO
            # checkpoint 可改走 CPU，并显式记录 axis_cpu_fallback。
            from matcurvs_patch.plottracer_adapter import _detect_axes_on_cpu

            try:
                axes = _detect_axes_on_cpu(
                    str(image_path),
                    str(axis_checkpoint),
                    confidence=0.5,
                )
                axis_detection["cpu_fallback"] = True
                axis_detection["selected_source"] = "axis_yolo_cpu"
            except Exception as cpu_exc:
                axis_detection["cpu_error"] = (
                    f"{type(cpu_exc).__name__}: {cpu_exc}"
                )[:500]
                axes = None
        full_axes_available = bool(
            axes is not None
            and axes.x_axis is not None
            and axes.y_axis is not None
        )
        if full_axes_available:
            axis_detection["selected_source"] = axis_detection.get(
                "selected_source",
                "axis_yolo",
            )
        else:
            # The full-image OCR tick fallback only needs the x-axis baseline.
            # Use the local plot frame instead of failing the entire calibration
            # when Axis YOLO is unavailable on this host.
            x0, y0, x1, y1 = _chart_frame(image_bgr)
            axes = SimpleNamespace(
                x_axis=(float(x0), float(y1), float(x1), float(y1)),
                y_axis=None,
                plot_box=None,
            )
            axis_detection["local_plot_frame_fallback"] = True
            axis_detection["selected_source"] = "local_plot_frame_fallback"

        # ##20261217 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # 完整 OCR/axis-YOLO 回退路径也必须复用左侧 y 轴语义刻度恢复。
        # 之前只有 fast path 调用了 _calibrate_y_from_semantic_ticks，导致
        # 同一张带 1000~9000 a.u. 刻度的图在冷启动或 axis 失败时又退回
        # x_real_y_pixel，行为随路由变化。
        semantic_y_fit = None
        semantic_y_quality = None
        semantic_y_usable = False
        if isinstance(semantics, dict) and semantics.get("available"):
            try:
                semantic_plot_area = tuple(
                    float(value) for value in _chart_frame(image_bgr)
                )
                semantic_y_fit = _calibrate_y_from_semantic_ticks(
                    image_bgr.shape,
                    semantics,
                    semantic_plot_area,
                )
                if semantic_y_fit is not None:
                    semantic_y_quality = _axis_mapping_quality(
                        semantic_y_fit["mapping"]
                    )
                    semantic_y_usable = _axis_reliable(
                        semantic_y_fit["mapping"],
                        semantic_y_quality,
                        semantic_y_fit["diagnostics"],
                    )
            except Exception:
                semantic_y_fit = None
                semantic_y_quality = None
                semantic_y_usable = False

        attempts: list[tuple[str, Any]] = []
        attempt_errors: list[dict[str, str]] = []
        paddle_x_reliable = False

        def _attempt_x_reliable(result: Any) -> bool:
            mapping = {
                "kind": result.x_mapping.kind,
                "coefficients": list(result.x_mapping.coefficients),
                "ticks": [
                    {"pixel": tick.pixel, "value": tick.value}
                    for tick in result.x_mapping.ticks
                ],
            }
            quality = _axis_mapping_quality(mapping)
            return _axis_reliable(
                mapping,
                quality,
                result.diagnostics.get("x", {}),
            )

        paddle_ocr_python = Path(str(cfg.get("paddle_ocr_python", "")))
        paddle_ocr_script = Path(str(cfg.get("paddle_ocr_script", "")))
        if (
            full_axes_available
            and paddle_ocr_python.is_file()
            and paddle_ocr_script.is_file()
        ):
            try:
                from matcurvs_patch.official_pipeline import (
                    PaddleOCRCalibrationBridge,
                )

                bridge = PaddleOCRCalibrationBridge(
                    str(paddle_ocr_python),
                    str(paddle_ocr_script),
                    det_model=str(cfg.get("paddle_ocr_det_model", "")),
                    rec_model=str(cfg.get("paddle_ocr_rec_model", "")),
                    cache_home=str(cfg.get("paddle_ocr_cache_home", "")),
                    service_socket=str(
                        cfg.get("paddle_ocr_service_socket", "")
                    ),
                )
                paddle_result = bridge.calibrate(
                    image_bgr,
                    axes,
                )
                attempts.append(("PaddleOCR/PP-OCRv5", paddle_result))
                paddle_x_reliable = _attempt_x_reliable(paddle_result)
            except Exception as exc:
                attempt_errors.append({
                    "backend": "PaddleOCR/PP-OCRv5",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        rapid_ocr_python = Path(str(cfg.get("rapid_ocr_python", "")))
        rapid_ocr_script = Path(str(cfg.get("rapid_ocr_script", "")))
        if (
            full_axes_available
            and
            not paddle_x_reliable
            and rapid_ocr_python.is_file()
            and rapid_ocr_script.is_file()
        ):
            try:

                class RapidOCRAdapter:
                    def ocr(self, roi):
                        with tempfile.TemporaryDirectory(
                            prefix="matcurvs_ocr_"
                        ) as tmp:
                            image_file = Path(tmp) / "axis.png"
                            output_file = Path(tmp) / "ocr.json"
                            if not cv2.imwrite(str(image_file), roi):
                                raise RuntimeError("could not write OCR axis crop")
                            process = subprocess.run(
                                [
                                    str(rapid_ocr_python),
                                    str(rapid_ocr_script),
                                    "--image",
                                    str(image_file),
                                    "--output",
                                    str(output_file),
                                ],
                                capture_output=True,
                                text=True,
                                timeout=90,
                            )
                            if process.returncode != 0 or not output_file.is_file():
                                raise RuntimeError(
                                    (
                                        process.stderr
                                        or process.stdout
                                        or "rapidocr failed"
                                    )[-800:]
                                )
                            payload = json.loads(
                                output_file.read_text(encoding="utf-8")
                            )
                        entries = [
                            [box, [text, score]]
                            for box, text, score in zip(
                                payload.get("boxes", []),
                                payload.get("texts", []),
                                payload.get("scores", []),
                            )
                        ]
                        return [entries]

                attempts.append((
                    "RapidOCR/PP-OCR ONNX",
                    calibrate_axes(
                        image_bgr,
                        axes,
                        load_paper_config().calibration,
                        ocr=RapidOCRAdapter(),
                    ),
                ))
            except Exception as exc:
                attempt_errors.append({
                    "backend": "RapidOCR/PP-OCR ONNX",
                    "error": f"{type(exc).__name__}: {exc}",
                })

        candidates = []
        for backend, result in attempts:
            candidate_mapping = {
                "x": {
                    "kind": result.x_mapping.kind,
                    "coefficients": list(result.x_mapping.coefficients),
                    "ticks": [
                        {"pixel": tick.pixel, "value": tick.value}
                        for tick in result.x_mapping.ticks
                    ],
                },
                "y": {
                    "kind": result.y_mapping.kind,
                    "coefficients": list(result.y_mapping.coefficients),
                    "ticks": [
                        {"pixel": tick.pixel, "value": tick.value}
                        for tick in result.y_mapping.ticks
                    ],
                },
                "diagnostics": result.diagnostics,
            }
            _recover_cropped_linear_tick(
                candidate_mapping["x"],
                candidate_mapping["diagnostics"].get("x", {}),
            )
            raw_x_quality = _axis_mapping_quality(candidate_mapping["x"])
            raw_y_quality = _axis_mapping_quality(candidate_mapping["y"])
            x_reliable = _axis_reliable(
                candidate_mapping["x"],
                raw_x_quality,
                result.diagnostics.get("x", {}),
            )
            y_reliable = _axis_reliable(
                candidate_mapping["y"],
                raw_y_quality,
                result.diagnostics.get("y", {}),
            )
            score = (
                int(x_reliable),
                int(y_reliable),
                float(raw_x_quality.get("confidence", 0.0)),
                float(raw_y_quality.get("confidence", 0.0)),
            )
            candidates.append({
                "backend": backend,
                "result": result,
                "mapping": candidate_mapping,
                "x_quality": raw_x_quality,
                "y_quality": raw_y_quality,
                "x_calibrated": x_reliable,
                "y_calibrated": y_reliable,
                "score": score,
            })

        calibrated_candidates = [
            candidate for candidate in candidates
            if candidate["x_calibrated"]
        ]
        # ##20261215 qing.zhou [PROJECT-ONLY]
        # Axis YOLO may be unavailable, or its tight axis crop may miss tick
        # labels in multi-panel figures.  In both cases the already computed
        # full-image OCR boxes are a legitimate MatCurvs x-axis source.  Only
        # use it when a three-point consensus fit passes the same numeric
        # reliability gate; never accept synthetic ticks or free-hand values.
        full_image_fallback = None
        if not calibrated_candidates:
            full_image_fallback = _calibrate_x_from_semantic_ticks(
                axes,
                image_bgr.shape,
                semantics,
            )
        if full_image_fallback is not None:
            if candidates:
                best_y_source = max(
                    candidates,
                    key=lambda item: item["score"],
                )
                y_mapping = best_y_source["mapping"].get("y") or {}
                y_quality = best_y_source["y_quality"]
                y_calibrated = bool(best_y_source["y_calibrated"])
                prior_diagnostics = (
                    best_y_source["mapping"].get("diagnostics") or {}
                )
                y_diagnostics = prior_diagnostics.get("y") or {}
            else:
                # A full-image OCR pass can recover x even when no axis crop
                # existed.  Keep y explicitly unavailable rather than copying
                # x ticks into a fake y mapping.
                y_mapping = {
                    "kind": "unavailable",
                    "coefficients": [],
                    "ticks": [],
                }
                y_quality = _axis_mapping_quality(y_mapping)
                y_calibrated = False
                y_diagnostics = {
                    "primary_method": "unavailable",
                    "primary_status": "not_run_without_full_axes",
                    "fallback_triggered": False,
                    "selected_method": "unavailable",
                    "selected_tick_count": 0,
                    "synthetic_ticks_used": False,
                    "scale_type": "unavailable",
                }
            selected = {
                "backend": "full_image_ocr_ticks",
                "mapping": {
                    "x": full_image_fallback["mapping"],
                    "y": y_mapping,
                    "diagnostics": {
                        "x": full_image_fallback["diagnostics"],
                        "y": y_diagnostics,
                    },
                },
                "x_quality": full_image_fallback["quality"],
                "y_quality": y_quality,
                "x_calibrated": True,
                "y_calibrated": y_calibrated,
            }
            calibration = selected["mapping"]
            selected_backend = selected["backend"]
            raw_x_quality = selected["x_quality"]
            raw_y_quality = selected["y_quality"]
            x_calibrated = selected["x_calibrated"]
            y_calibrated = selected["y_calibrated"]
            diagnostics = calibration["diagnostics"]
            axis_detection["x_tick_source"] = "full_image_ocr_ticks"
        elif calibrated_candidates:
            selected = max(calibrated_candidates, key=lambda item: item["score"])
            calibration = selected["mapping"]
            selected_backend = selected["backend"]
            raw_x_quality = selected["x_quality"]
            raw_y_quality = selected["y_quality"]
            x_calibrated = selected["x_calibrated"]
            y_calibrated = selected["y_calibrated"]
            diagnostics = calibration["diagnostics"]
        else:
            if not candidates:
                return curves, {
                    "calibrated": False,
                    "fully_calibrated": False,
                    "x_axis_calibrated": False,
                    "y_axis_calibrated": False,
                    "calibration_confidence": 0.0,
                    "coordinate_space": "pixel",
                    "reason": (
                        "no_axis_ocr_backend_available"
                        if not attempts
                        else "no_reliable_x_axis_ticks"
                    ),
                    "full_image_ocr_fallback": "no_three_point_consensus",
                    "attempt_errors": attempt_errors,
                    "axis_detection": axis_detection,
                }
            best = max(candidates, key=lambda item: item["score"])
            y_diagnostics = best["mapping"]["diagnostics"].get("y", {})
            y_tick_count = int(y_diagnostics.get("primary_tick_count") or 0)
            return curves, {
                "calibrated": False,
                "fully_calibrated": False,
                "x_axis_calibrated": False,
                "y_axis_calibrated": best["y_calibrated"],
                "calibration_confidence": 0.0,
                "ocr_backend": best["backend"],
                "coordinate_space": "pixel",
                "diagnostics": best["mapping"]["diagnostics"],
                "full_image_ocr_fallback": "no_three_point_consensus",
                "y_axis_failure": (
                    "tick_labels_absent_or_outside_detected_axis"
                    if y_tick_count <= 1
                    else "tick_filter_or_scale_inference_failed"
                ),
                "attempt_errors": attempt_errors,
                "axis_detection": axis_detection,
            }
        # y 轴来自完整 axis 结果时不覆盖；只有完整路径没有通过时才采用
        # 同一份 OCR 文本中的左侧刻度共识映射，保证快慢路径一致。
        if (
            not y_calibrated
            and semantic_y_usable
            and semantic_y_fit is not None
        ):
            calibration["y"] = semantic_y_fit["mapping"]
            calibration.setdefault("diagnostics", {})["y"] = (
                semantic_y_fit["diagnostics"]
            )
            axis_detection["y_tick_source"] = "semantic_ocr_left_ticks"
    except Exception as exc:
        return curves, {
            "calibrated": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "axis_detection": axis_detection,
        }

    x_mapping = calibration.get("x", {})
    y_mapping = calibration.get("y", {})
    diagnostics = calibration.get("diagnostics", {})
    raw_x_quality = _axis_mapping_quality(x_mapping)
    raw_y_quality = _axis_mapping_quality(y_mapping)
    x_calibrated = _axis_reliable(
        x_mapping,
        raw_x_quality,
        diagnostics.get("x", {}),
    )
    y_calibrated = _axis_reliable(
        y_mapping,
        raw_y_quality,
        diagnostics.get("y", {}),
    )
    if not x_calibrated:
        return curves, {
            "calibrated": False,
            "fully_calibrated": False,
            "x_axis_calibrated": False,
            "y_axis_calibrated": y_calibrated,
            "calibration_confidence": 0.0,
            "x_quality": {
                **raw_x_quality,
                "strictly_reliable": False,
            },
            "y_quality": {
                **raw_y_quality,
                "strictly_reliable": y_calibrated,
            },
            "coordinate_space": "pixel",
            "diagnostics": diagnostics,
            "axis_detection": axis_detection,
        }

    x_quality = {**raw_x_quality, "strictly_reliable": x_calibrated}
    y_quality = {
        **raw_y_quality,
        "strictly_reliable": y_calibrated,
    }
    # ##20261216 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # x-axis calibration confidence must not be penalised merely because the
    # intensity y axis is a.u./pixel.  Report the actual x quality and keep
    # y_axis_calibrated=False as a separate capability boundary.
    calibration_confidence = (
        min(float(x_quality["confidence"]), float(y_quality["confidence"]))
        if y_calibrated
        else float(x_quality["confidence"])
    )
    y_tick_count = int(
        diagnostics.get("y", {}).get("primary_tick_count") or 0
    )
    # Use the same mapping helper as the warm-cache path.  Keeping two copies
    # of this logic caused cold extraction to store only real_points, then
    # _summarize_curve_list discarded the trace as empty.
    mapped, space = _map_curves_to_calibration(curves, calibration)
    calibration_result = {
        "calibration_version": CALIBRATION_VERSION,
        "calibrated": True,
        "fully_calibrated": y_calibrated,
        "ocr_backend": selected_backend,
        "x_axis_calibrated": True,
        "y_axis_calibrated": y_calibrated,
        "coordinate_space": space,
        "y_axis_failure": (
            None
            if y_calibrated
            else "tick_labels_absent_or_outside_detected_axis"
            if y_tick_count <= 1
            else "tick_filter_or_scale_inference_failed"
        ),
        "calibration_confidence": round(calibration_confidence, 4),
        "axis_detection": axis_detection,
        "x_tick_range": [
            min(
                (
                    float(tick["value"])
                    for tick in x_mapping.get("ticks", [])
                ),
                default=None,
            ),
            max(
                (
                    float(tick["value"])
                    for tick in x_mapping.get("ticks", [])
                ),
                default=None,
            ),
        ],
        "x_extent_range": diagnostics.get("x", {}).get("x_extent_range"),
        "x_plot_left_value": diagnostics.get("x", {}).get("x_plot_left_value"),
        "x_plot_right_value": diagnostics.get("x", {}).get("x_plot_right_value"),
        "x_direction": diagnostics.get("x", {}).get("x_direction"),
        "x_endpoint_recovery": diagnostics.get("x", {}).get(
            "x_endpoint_recovery"
        ),
        "semantic_check": diagnostics.get("x", {}).get("semantic_check"),
        "x_quality": x_quality,
        "y_quality": y_quality,
        "x": x_mapping,
        "y": y_mapping,
        "diagnostics": diagnostics,
    }
    cache[cache_key] = calibration_result
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, cache_file)
    return mapped or curves, calibration_result


def _parse_count(raw: str) -> int | None:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    try:
        payload = json.loads(match.group(0))
        value = payload.get("total_lines_num")
        value = int(value)
        return value if value >= 1 else None
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def count_chart_curves(
    image_path: str,
    model: str = "qwen3-vl-4b",
    max_new_tokens: int = 32,
    unload_after: bool = False,
) -> dict:
    """Count chart curves with a local Qwen-VL model, loading it lazily."""

    max_new_tokens = max(8, min(256, int(max_new_tokens)))
    cfg = _load_cfg()
    models = cfg.get("vision_models", {})
    model_path = Path(str(models.get(model, "")))
    source = Path(image_path)
    params = {
        "image_path": image_path,
        "model": model,
        "model_path": str(model_path),
    }
    if not source.is_file():
        return _result(
            "count_chart_curves", params, {"error": "image_not_found"},
            "qwen_vl", "图片路径不存在", status="error",
        )
    if not model_path.is_dir():
        return _result(
            "count_chart_curves", params, {"error": "model_not_found"},
            "qwen_vl", "本地视觉模型目录不存在", status="error",
        )

    started = time.monotonic()
    raw = ""
    try:
        import torch
        from qwen_vl_utils import process_vision_info

        # ##20261217 qing.zhou [PROJECT-ONLY] [STABILITY]
        # Qwen-VL 计数与 MatCurvs 的 YOLO/foreground 共用同一 CUDA context，
        # 旧实现未进入进程级推理锁，并发批处理时会触发 misaligned address。
        with MODEL_INFERENCE_LOCK, service_slot(
            "vlm",
            timeout_seconds=240.0,
            request_id=f"curve_count:{source.stem}",
        ):
            processor, vision_model, _ = _load_cached_vision_model(
                model,
                model_path,
                cfg,
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(source)},
                        {"type": "text", "text": _CURVE_COUNT_PROMPT},
                    ],
                }
            ]
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(vision_model.device)
            with torch.inference_mode():
                generated_ids = vision_model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max(8, int(max_new_tokens)),
                )
            trimmed = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
            ]
            raw = processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
        value = _parse_count(raw)
        if value is not None:
            _store_curve_count_cache(image_path, value)
        data = {
            "curve_count": value,
            "raw_response": raw[:500],
            "latency_seconds": round(time.monotonic() - started, 4),
        }
        result = _result(
            "count_chart_curves",
            params,
            data,
            f"local_engine:{model}",
            "视觉计数只决定后续聚类 K，不代表曲线像素轨迹正确",
            status="ok" if value is not None else "degraded",
            degradation_reasons=(
                [] if value is not None else ["unparseable_vision_count"]
            ),
        )
        return result
    except Exception as exc:
        if "gpu_memory_integrity_failed" in str(exc):
            logger.warning("vision curve counting blocked by GPU guard: %s", exc)
        else:
            logger.exception(
                "vision curve counting failed; switching to CV fallback"
            )
        _note_vision_cuda_error(exc)
        processor = None
        vision_model = None
        inputs = None
        generated_ids = None
        trimmed = None
        with MODEL_INFERENCE_LOCK:
            _VISION_CACHE.pop(str(model_path), None)
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        error_text = f"{type(exc).__name__}: {exc}"
        fallback = _cv_curve_count_fallback(source, error_text)
        if fallback is not None:
            fallback["latency_seconds"] = round(time.monotonic() - started, 4)
            return _result(
                "count_chart_curves",
                params,
                fallback,
                str(fallback.get("fallback_source") or "cv_legend_long_span_hue"),
                "视觉模型不可用，已用确定性 CV 计数兜底；必须人工复核",
                status="degraded",
                degradation_reasons=[
                    "vision_model_unavailable",
                    "curve_count_cv_fallback",
                ],
            )
        return _result(
            "count_chart_curves",
            params,
            {
                "curve_count": None,
                "error": error_text,
                "raw_response": raw[:800],
                "latency_seconds": round(time.monotonic() - started, 4),
            },
            "qwen_vl",
            "视觉模型推理失败；可改用已有计数缓存或人工给出 K",
            status="error",
        )
    finally:
        if unload_after:
            try:
                # Drop every GPU tensor/model reference before gc+empty_cache;
                # otherwise empty_cache runs while the frame still owns the
                # weights and leaves ~9 GiB reserved after the function exits.
                processor = None
                vision_model = None
                inputs = None
                generated_ids = None
                trimmed = None
                with MODEL_INFERENCE_LOCK:
                    _VISION_CACHE.pop(str(model_path), None)
                    gc.collect()
                    torch.cuda.empty_cache()
            except Exception:
                pass


def count_chart_curves_consensus(
    image_path: str,
    primary_model: str = "qwen2.5-vl-7b",
    verifier_model: str = "qwen3-vl-4b",
    max_new_tokens: int = 32,
    selection_policy: str = "balanced",
) -> dict:
    """Count with two local vision models sequentially and expose disagreement."""
    if selection_policy not in {"balanced", "lr"}:
        raise ValueError("selection_policy must be balanced or lr")
    params = {
        "image_path": image_path,
        "primary_model": primary_model,
        "verifier_model": verifier_model,
        "selection_policy": selection_policy,
    }
    primary = count_chart_curves(
        image_path,
        model=primary_model,
        max_new_tokens=max_new_tokens,
        unload_after=True,
    )
    primary_result = primary.get("result") or {}
    primary_count = (
        primary_result.get("curve_count")
        if not primary_result.get("vision_error")
        else None
    )
    verifier = count_chart_curves(
        image_path,
        model=verifier_model,
        max_new_tokens=max_new_tokens,
        unload_after=True,
    )
    verifier_result = verifier.get("result") or {}
    verifier_count = (
        verifier_result.get("curve_count")
        if not verifier_result.get("vision_error")
        else None
    )
    try:
        from matcurvs_patch.curve_count_cv import estimate_curve_count

        cv_signal = estimate_curve_count(image_path)
    except Exception as exc:
        cv_signal = {
            "curve_count": None,
            "confidence": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
            "source": "cv_legend_long_span_hue",
        }
    counts = {
        model: value
        for model, value in (
            (primary_model, primary_count),
            (verifier_model, verifier_count),
        )
        if isinstance(value, int) and value >= 1
    }
    cv_count = cv_signal.get("curve_count")
    if not counts:
        if isinstance(cv_count, int) and cv_count >= 1:
            return _result(
                "count_chart_curves_consensus",
                params,
                {
                    "curve_count": int(cv_count),
                    "models_agree": False,
                    "counts": {},
                    "cv_signal": cv_signal,
                    "cv_supported_count": True,
                    "selection_policy": "cv_fallback",
                    "review_required": True,
                    "primary": primary,
                    "verifier": verifier,
                },
                "cv_legend_long_span_hue",
                "两个视觉模型均不可用，已使用确定性 CV 计数；必须人工复核",
                status="degraded",
                degradation_reasons=[
                    "vision_model_unavailable",
                    "curve_count_cv_fallback",
                ],
            )
        return _result(
            "count_chart_curves_consensus",
            params,
            {
                "curve_count": None,
                "primary": primary,
                "verifier": verifier,
            },
            "qwen_vl_consensus",
            "两个视觉模型均未得到有效曲线数；必须人工确认 K",
            status="error",
        )
    agreed = (
        isinstance(primary_count, int)
        and isinstance(verifier_count, int)
        and primary_count == verifier_count
    )
    cv_confidence = float(cv_signal.get("confidence") or 0.0)
    cv_supported = (
        not agreed
        and cv_confidence >= 0.50
        and isinstance(cv_count, int)
        and cv_count in counts.values()
    )
    selected = (
        int(primary_count)
        if agreed
        else int(verifier_count)
        if selection_policy == "lr" and isinstance(verifier_count, int)
        else int(primary_count)
        if selection_policy == "lr"
        and isinstance(primary_count, int)
        else int(cv_count)
        if cv_supported
        else int(min(counts.values()))
    )
    return _result(
        "count_chart_curves_consensus",
        params,
        {
            "curve_count": int(selected),
            "models_agree": agreed,
            "counts": counts,
            "cv_signal": cv_signal,
            "cv_supported_count": cv_supported,
            "selection_policy": (
                "agreement_or_prefer_verifier_for_lr"
                if selection_policy == "lr"
                else "agreement_or_supported_cv_or_min"
            ),
            "review_required": not agreed,
            "primary": primary,
            "verifier": verifier,
        },
        "qwen_vl_consensus",
        (
            "两个本地视觉模型一致；仍需在重叠曲线场景中复核"
            if agreed
            else (
                "两个视觉模型计数不一致；CV 高置信支持其中一个候选"
                if cv_supported and selection_policy != "lr"
                else "两个视觉模型计数不一致；LR 模式采用实测更优的 verifier K"
                if selection_policy == "lr"
                else "两个视觉模型计数不一致；使用较小 K 作为保守候选并强制复核"
            )
        ),
        status="ok" if agreed else "degraded",
        degradation_reasons=(
            []
            if agreed
            else (
                ["curve_count_disagreement"]
                if len(counts) == 2
                else ["vision_model_unavailable", "curve_count_disagreement"]
            )
        ),
    )


def classify_chart_panel(
    image_path: str,
    model: str = "qwen3-vl-4b",
    max_new_tokens: int = 256,
    unload_after: bool = False,
) -> dict:
    """Classify chart type and materials data taxonomy with a local Qwen-VL."""

    max_new_tokens = max(16, min(512, int(max_new_tokens)))
    cfg = _load_cfg()
    model_path = Path(str(cfg.get("vision_models", {}).get(model, "")))
    source = Path(image_path)
    params = {
        "image_path": image_path,
        "model": model,
        "model_path": str(model_path),
    }
    if not source.is_file():
        return _result(
            "classify_chart_panel", params, {"error": "image_not_found"},
            "qwen_vl", "图片路径不存在", status="error",
        )
    if not model_path.is_dir():
        return _result(
            "classify_chart_panel", params, {"error": "model_not_found"},
            "qwen_vl", "本地视觉模型目录不存在", status="error",
        )
    started = time.monotonic()
    raw = ""
    try:
        import torch
        from qwen_vl_utils import process_vision_info

        # ##20261217 qing.zhou [PROJECT-ONLY] [STABILITY]
        # 视觉分类同样属于同进程 CUDA 推理，必须与曲线/YOLO/foreground
        # 共用推理锁，避免并发时污染 CUDA context。
        with MODEL_INFERENCE_LOCK, service_slot(
            "vlm",
            timeout_seconds=240.0,
            request_id=f"chart_classify:{source.stem}",
        ):
            processor, vision_model, _ = _load_cached_vision_model(
                model,
                model_path,
                cfg,
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(source)},
                        {"type": "text", "text": _CHART_CLASSIFY_PROMPT},
                    ],
                }
            ]
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(vision_model.device)
            with torch.inference_mode():
                generated_ids = vision_model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max(16, int(max_new_tokens)),
                )
            trimmed = [
                output_ids[len(input_ids):]
                for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
            ]
            raw = processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
        match = re.search(r"\{.*\}", raw, re.S)
        if not match:
            raise ValueError("classifier did not return JSON")
        classification = json.loads(match.group(0))
        classification["latency_seconds"] = round(time.monotonic() - started, 4)
        return _result(
            "classify_chart_panel",
            params,
            classification,
            f"local_engine:{model}",
            "本地视觉分类是官方 Qwen-VL-Max 分类步骤的替代实现",
            status="ok",
        )
    except Exception as exc:
        if "gpu_memory_integrity_failed" in str(exc):
            logger.warning("vision chart classification blocked by GPU guard: %s", exc)
        else:
            logger.exception(
                "vision chart classification failed; switching to OpenCV fallback"
            )
        _note_vision_cuda_error(exc)
        processor = None
        vision_model = None
        inputs = None
        generated_ids = None
        trimmed = None
        with MODEL_INFERENCE_LOCK:
            _VISION_CACHE.pop(str(model_path), None)
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        error_text = f"{type(exc).__name__}: {exc}"
        fallback = _heuristic_chart_classification(source)
        fallback["vision_error"] = error_text
        fallback["raw_response"] = raw[:800]
        fallback["latency_seconds"] = round(time.monotonic() - started, 4)
        return _result(
            "classify_chart_panel",
            params,
            fallback,
            str(fallback.get("classifier") or "opencv_axis_heuristic"),
            "视觉模型不可用，已降级为确定性 OpenCV 坐标轴启发式分类",
            status="degraded",
            degradation_reasons=[
                "vision_model_unavailable",
                "heuristic_classification_fallback",
            ],
        )
    finally:
        if unload_after:
            try:
                processor = None
                vision_model = None
                inputs = None
                generated_ids = None
                trimmed = None
                with MODEL_INFERENCE_LOCK:
                    _VISION_CACHE.pop(str(model_path), None)
                    gc.collect()
                    torch.cuda.empty_cache()
            except Exception:
                pass


def count_chart_curves_cv(
    image_path: str,
    axis_checkpoint: str | None = None,
    legend_checkpoint: str | None = None,
) -> dict:
    """Return the deterministic legend/long-span/color cluster count signal."""
    params = {
        "image_path": image_path,
        "axis_checkpoint": axis_checkpoint,
        "legend_checkpoint": legend_checkpoint,
    }
    try:
        from matcurvs_patch.curve_count_cv import estimate_curve_count

        cfg = _load_cfg()
        result = estimate_curve_count(
            image_path,
            axis_checkpoint=(
                axis_checkpoint
                or str(cfg.get("axis_checkpoint"))
            ),
            legend_checkpoint=(
                legend_checkpoint
                or str(cfg.get("legend_checkpoint"))
            ),
        )
        return _result(
            "count_chart_curves_cv",
            params,
            result,
            "cv_legend_long_span_hue",
            "CV 计数是独立证据，单独使用时可靠性有限，应与 VLM 和人工复核结合",
            status="degraded" if result.get("confidence", 0) < 0.6 else "ok",
            degradation_reasons=(
                ["low_confidence_curve_count"]
                if result.get("confidence", 0) < 0.6
                else None
            ),
        )
    except Exception as exc:
        return _result(
            "count_chart_curves_cv",
            params,
            {"error": f"{type(exc).__name__}: {exc}", "curve_count": None},
            "cv_legend_long_span_hue",
            "CV 独立计数失败",
            status="error",
        )


def extract_curves_precision(
    image_path: str,
    curve_count: int,
    checkpoint: str | None = None,
    seed_ratio: float = 0.5,
    low_threshold: float = 0.2,
) -> dict:
    """Run the high-precision seeded-hysteresis extraction profile."""
    params = {
        "image_path": image_path,
        "curve_count": int(curve_count),
        "checkpoint": checkpoint,
        "seed_ratio": float(seed_ratio),
        "low_threshold": float(low_threshold),
    }
    source = Path(image_path)
    if not source.is_file():
        return _result(
            "extract_curves_precision",
            params,
            {"error": "image_not_found"},
            "matcurvs_precision",
            "图片路径不存在",
            status="error",
        )
    try:
        from matcurvs_patch.precision_engine import extract

        extracted = extract(
            str(source),
            n_curves=max(1, int(curve_count)),
            checkpoint=checkpoint,
            seed_ratio=seed_ratio,
            low_threshold=low_threshold,
        )
        curves = extracted["curves"]
        return _result(
            "extract_curves_precision",
            params,
            {
                "n_curves": len(curves),
                "curves": curves,
                "coordinate_space": "pixel",
                **extracted["metadata"],
            },
            "matcurvs_precision_hysteresis",
            "高 precision 模式，曲线覆盖可能偏低，必须人工复核",
            status="degraded",
            degradation_reasons=["precision_mode_low_coverage"],
        )
    except Exception as exc:
        root = root_exception(exc)
        return _result(
            "extract_curves_precision",
            params,
            {"error": f"{type(root).__name__}: {root}"},
            "matcurvs_precision_hysteresis",
            "高 precision 曲线提取失败",
            status="error",
        )


TOOLS = {
    "extract_curves": extract_curves,
    "extract_curves_precision": extract_curves_precision,
    "count_chart_curves": count_chart_curves,
    "count_chart_curves_consensus": count_chart_curves_consensus,
    "count_chart_curves_cv": count_chart_curves_cv,
    "classify_chart_panel": classify_chart_panel,
}


def warmup_server() -> dict[str, Any]:
    """Preload weights that are otherwise loaded by the first image request."""
    cfg = _load_cfg()
    result: dict[str, Any] = {"components": {}}
    try:
        from matcurvs_patch.plottracer_adapter import warmup_axis_yolo_cpu

        result["components"]["axis_yolo_cpu"] = warmup_axis_yolo_cpu(
            str(cfg.get("axis_checkpoint") or "")
        )
    except Exception as exc:
        result["components"]["axis_yolo_cpu"] = {
            "loaded": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        from matdeplot.detectors import _load_yolo

        checkpoint = Path(str(cfg.get("legend_checkpoint") or ""))
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        _load_yolo(checkpoint)
        result["components"]["legend_yolo"] = {
            "checkpoint": str(checkpoint),
            "loaded": True,
        }
    except Exception as exc:
        result["components"]["legend_yolo"] = {
            "loaded": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    if cfg.get("instance_router_enabled", False):
        try:
            from matcurvs_patch.precision_engine import (
                warmup_embedding_model,
            )

            result["components"]["instance_model"] = (
                warmup_embedding_model(
                    str(cfg.get("instance_router_checkpoint") or "")
                )
            )
        except Exception as exc:
            result["components"]["instance_model"] = {
                "loaded": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    result["status"] = (
        "ok"
        if all(
            item.get("loaded", False)
            for item in result["components"].values()
        )
        else "partial"
    )
    return result

mcp = make_server("matcurvs")
register_tools(mcp, TOOLS)


def demo() -> None:
    candidates = [
        ROOT / "data" / "datasets" / "matcurvs" / "test",
        ROOT / "matcurvs" / "test",
    ]
    images: list[Path] = []
    for test_dir in candidates:
        if test_dir.exists():
            images = sorted(test_dir.glob("*.jpg"))
            if images:
                break
    if not images:
        print("未找到测试图片（已查 data/datasets/matcurvs/test 与 matcurvs/test）")
        return
    out = extract_curves(str(images[0]))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo()
    elif len(sys.argv) > 1:
        print(json.dumps(extract_curves(sys.argv[1]), ensure_ascii=False, indent=2))
    else:
        run_stdio(mcp)
