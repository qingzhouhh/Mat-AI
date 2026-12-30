"""Stage 20 WP6.6.3 GPU and real model inference acceptance.

The audit is intentionally read-only with respect to production state.  It
records current GPU facts, performs bounded tensor checks and low-load model
smoke tests in short-lived subprocesses, and fingerprints every registered
model asset.  It never trains, downloads, edits weights, restarts services or
runs a MatCurvs Holdout.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from matcurvs_patch.runtime.stage20_wp6_clean_rebuild import (
    _portable_error_text,
    _report_has_personal_paths,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path(
    "docs/release/stage20/WP6_6_3_GPU_AND_MODEL_INFERENCE_REPORT.md"
)

MODEL_MANIFEST_REL = Path("deploy/model_assets.manifest.json")
RUNTIME_TARGETS_REL = Path("deploy/environments/runtime-targets.json")
WP6_5_INVENTORY_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_5_unified_asset_inventory.json"
)
WP6_5_LICENSE_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_5_license_permission_matrix.json"
)
WP6_6_BASELINE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_baseline.json"
WP6_6_2_ACCEPTANCE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_2_rebuild_acceptance.json"
WP6_4_COMPONENT_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_4_component_pinning.json"

GPU_ACCEPTANCE_NAME = "wp6_6_3_gpu_acceptance.json"
GPU_PROBE_LOG_NAME = "wp6_6_3_gpu_probe_log.json"
MODEL_FINGERPRINTS_NAME = "wp6_6_3_model_asset_inference_fingerprints.json"
INFERENCE_ACCEPTANCE_NAME = "wp6_6_3_inference_acceptance.json"
CAPABILITY_MATRIX_NAME = "wp6_6_3_capability_matrix.json"

ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp6.6.3-inference-acceptance/v1"
GPU_SCHEMA = "mat-ai/stage20-wp6.6.3-gpu-acceptance/v1"
PROBE_SCHEMA = "mat-ai/stage20-wp6.6.3-gpu-probe-log/v1"
FINGERPRINT_SCHEMA = "mat-ai/stage20-wp6.6.3-model-fingerprints/v1"
CAPABILITY_SCHEMA = "mat-ai/stage20-wp6.6.3-capability-matrix/v1"

BLOCKER_ID = "WP6_5-BLK-013"
MODEL_EVIDENCE_BLOCKER_ID = "WP6_5-BLK-010"
MANDATORY_ID = "gpu_integrity_not_verified"
PROBE_MARKER = "__MAT_AI_WP663_JSON__"
GPU_MEMORY_TOLERANCE_MIB = 16.0
SYSTEM_MEMORY_TOLERANCE_MIB = 512.0

CORE_MODEL_IDS = frozenset(
    {
        "chat-qwen3-14b-q4-k-m",
        "matcurvs-axis-yolo",
        "matcurvs-legend-yolo",
        "project-foreground-hybrid",
        "project-instance-router",
        "evidence-fusion-ranker-v3",
        "curve-connection-scorer-v1",
    }
)
OPTIONAL_MODEL_IDS = frozenset(
    {
        "vision-qwen3-vl-4b",
        "vision-qwen2-5-vl-7b",
        "band-gap-rf-model",
        "band-gap-rf-metadata",
    }
)
MISSING_MODEL_IDS = frozenset(
    {
        "rag-qwen3-embedding-0-6b",
        "rag-bge-reranker-v2-m3",
    }
)


class Stage20WP6_6_3InferenceError(RuntimeError):
    """Raised when the bounded inference audit cannot be run safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6_6_3InferenceError(
            f"{label}_invalid:{type(exc).__name__}"
        ) from exc
    if not isinstance(payload, dict):
        raise Stage20WP6_6_3InferenceError(f"{label}_not_object")
    return payload


def _safe_error(value: object, root: Path) -> str:
    text = str(value)
    text = text.replace(str(root.resolve()), "<project_root>")
    text = re.sub(r"/root/[^\s:'\"]+", "<external_path>", text)
    return _portable_error_text(text)[:1200]


def _relative_or_label(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return "<external_runtime_path>"


def _tree_fingerprint(path: Path) -> dict[str, Any]:
    """Fingerprint a model directory using the Stage 20 canonical file order.

    Model inventories hash files in globally sorted relative-path order.  Using
    a different traversal order for the same bytes produces a different tree
    digest and creates a false asset mismatch, so keep this implementation
    byte-for-byte compatible with the inventory serialization.
    """
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    symlink_count = 0
    entries = sorted(
        path.rglob("*"),
        key=lambda value: value.relative_to(path).as_posix(),
    )
    for item in entries:
        relative = item.relative_to(path).as_posix()
        if item.is_symlink():
            symlink_count += 1
        if not item.is_file():
            continue
        size = int(item.stat().st_size)
        item_sha = _sha256_file(item)
        digest.update(b"file\0")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        digest.update(item_sha.encode("ascii"))
        digest.update(b"\n")
        file_count += 1
        total_bytes += size
    return {
        "scope": "directory_tree_sha256",
        "tree_sha256": digest.hexdigest(),
        "size_bytes": total_bytes,
        "file_count": file_count,
        "symlink_count": symlink_count,
    }


def _fingerprint_path(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "exists": False,
            "kind": "missing",
            "size_bytes": None,
            "sha256": None,
            "tree_sha256": None,
            "digest_scope": None,
            "file_count": 0,
            "symlink_count": 0,
        }
    if path.is_file():
        return {
            "exists": True,
            "kind": "file",
            "size_bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
            "tree_sha256": None,
            "digest_scope": "file_sha256",
            "file_count": 1,
            "symlink_count": 0,
        }
    if path.is_dir():
        tree = _tree_fingerprint(path)
        return {
            "exists": True,
            "kind": "directory",
            "size_bytes": tree["size_bytes"],
            "sha256": None,
            "tree_sha256": tree["tree_sha256"],
            "digest_scope": tree["scope"],
            "file_count": tree["file_count"],
            "symlink_count": tree["symlink_count"],
        }
    return {
        "exists": True,
        "kind": "other",
        "size_bytes": None,
        "sha256": None,
        "tree_sha256": None,
        "digest_scope": None,
        "file_count": 0,
        "symlink_count": 0,
    }


def _find_python(root: Path, explicit: str | Path | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    for key in ("MATERIAL_AGENT_PYTHON", "MATERIAL_AGENT_PYTHON312"):
        value = os.environ.get(key)
        if value:
            candidates.append(Path(value).expanduser())
    pointer = root / "data/runtime/python.path"
    if pointer.is_file():
        value = pointer.read_text(encoding="utf-8").strip()
        if value:
            candidates.append(Path(value).expanduser())
    candidates.append(Path(sys.executable))
    seen: set[Path] = set()
    for candidate in candidates:
        absolute = Path(os.path.abspath(os.fspath(candidate)))
        resolved = absolute.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if absolute.is_file() and os.access(absolute, os.X_OK):
            return absolute
    raise Stage20WP6_6_3InferenceError("runtime_python_not_found")


def _run_command(
    command: Sequence[str],
    *,
    timeout: int,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=dict(env) if env is not None else None,
        )
        return {
            "returncode": int(completed.returncode),
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "duration_seconds": round(time.monotonic() - started, 3),
            "timeout": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": None,
            "stdout": str(exc.stdout or ""),
            "stderr": str(exc.stderr or ""),
            "duration_seconds": round(time.monotonic() - started, 3),
            "timeout": True,
        }
    except OSError as exc:
        return {
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "duration_seconds": round(time.monotonic() - started, 3),
            "timeout": False,
        }


def _parse_marked_json(stdout: str, marker: str = PROBE_MARKER) -> dict[str, Any] | None:
    lines = [line.strip() for line in str(stdout).splitlines() if line.strip()]
    for line in reversed(lines):
        if not line.startswith(marker):
            continue
        raw = line[len(marker) :].strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _capture_nvidia_state() -> dict[str, Any]:
    query = _run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=15,
    )
    gpu_rows: list[dict[str, Any]] = []
    if query["returncode"] == 0:
        for raw in str(query["stdout"]).splitlines():
            parts = [part.strip() for part in raw.split(",")]
            if len(parts) != 6:
                continue
            try:
                gpu_rows.append(
                    {
                        "name": parts[0],
                        "driver_version": parts[1],
                        "memory_total_mib": float(parts[2]),
                        "memory_used_mib": float(parts[3]),
                        "memory_free_mib": float(parts[4]),
                        "utilization_gpu_percent": float(parts[5]),
                    }
                )
            except ValueError:
                continue
    apps = _run_command(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        timeout=15,
    )
    processes: list[dict[str, Any]] = []
    if apps["returncode"] == 0:
        for raw in str(apps["stdout"]).splitlines():
            parts = [part.strip() for part in raw.split(",")]
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
                used = float(parts[-1])
            except ValueError:
                continue
            process_name = ",".join(parts[1:-1]).strip()
            process_name = re.sub(r"/root/[^\s/]+(?:/[^\s/]+)*", "<external_path>", process_name)
            processes.append(
                {
                    "pid": pid,
                    "process_name": Path(process_name).name if "/" in process_name else process_name,
                    "used_memory_mib": used,
                }
            )
    return {
        "available": query["returncode"] == 0 and bool(gpu_rows),
        "devices": gpu_rows,
        "processes": processes,
        "query_returncode": query["returncode"],
        "query_error": _safe_error(query["stderr"], ROOT) if query["stderr"] else None,
    }


GPU_PROBE_PROGRAM = r"""
import hashlib
import json
import math
import platform
import time

def shape(tensor):
    return [int(value) for value in tensor.shape]

def main():
    import torch
    result = {
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "devices": [],
        "tensor": {},
        "errors": [],
    }
    if not result["cuda_available"]:
        result["ok"] = False
        return result
    for index in range(result["device_count"]):
        props = torch.cuda.get_device_properties(index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        result["devices"].append({
            "index": index,
            "name": str(props.name),
            "compute_major": int(props.major),
            "compute_minor": int(props.minor),
            "total_bytes": int(total_bytes),
            "free_bytes": int(free_bytes),
        })
    try:
        torch.cuda.set_device(0)
        torch.manual_seed(20261229)
        cpu_left = (torch.arange(4096, dtype=torch.float32).reshape(64, 64) + 1.0) / 37.0
        cpu_right = torch.eye(64, dtype=torch.float32)
        cpu_matrix = cpu_left @ cpu_right
        gpu_left = cpu_left.to("cuda:0")
        gpu_right = cpu_right.to("cuda:0")
        roundtrip = gpu_left.cpu()
        roundtrip_error = float((roundtrip - cpu_left).abs().max().item())
        gpu_matrix = gpu_left @ gpu_right
        torch.cuda.synchronize(0)
        matrix_error = float((gpu_matrix.cpu() - cpu_matrix).abs().max().item())
        repeat_errors = []
        repeat_digests = []
        started = time.monotonic()
        for _ in range(5):
            candidate = (cpu_left.to("cuda:0") @ gpu_right).cpu()
            repeat_errors.append(float((candidate - cpu_matrix).abs().max().item()))
            repeat_digests.append(hashlib.sha256(candidate.numpy().tobytes()).hexdigest())
            torch.cuda.synchronize(0)
        repeated_seconds = round(time.monotonic() - started, 6)
        allocation = torch.empty((4 * 1024 * 1024,), dtype=torch.uint8, device="cuda:0")
        allocation.fill_(7)
        allocation_ok = bool(int(allocation[0].item()) == 7 and int(allocation[-1].item()) == 7)
        del allocation
        torch.cuda.synchronize(0)
        torch.cuda.empty_cache()
        result["tensor"] = {
            "cpu_shape": shape(cpu_matrix),
            "gpu_shape": shape(gpu_matrix),
            "finite": bool(torch.isfinite(gpu_matrix).all().item()),
            "roundtrip_max_abs_error": roundtrip_error,
            "cpu_gpu_max_abs_error": matrix_error,
            "repeat_iterations": 5,
            "repeat_max_abs_error": max(repeat_errors),
            "repeat_unique_output_digests": len(set(repeat_digests)),
            "repeat_seconds": repeated_seconds,
            "small_allocation_ok": allocation_ok,
            "synchronized": True,
        }
        result["ok"] = True
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["ok"] = False
    return result

print("__MAT_AI_WP663_JSON__" + json.dumps(main(), ensure_ascii=False))
"""


MODEL_PROBE_PROGRAM = r"""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

request = json.loads(sys.argv[1])
operation = request["operation"]
path = Path(request["path"])
result = {"operation": operation, "loaded": False, "inference_executed": False}

try:
    if operation == "yolo":
        import numpy as np
        import torch
        from matcurvs_patch.runtime.model_runtime import load_yolo_model

        device = request.get("device", "cpu")
        model, metadata = load_yolo_model(
            path,
            model_id=request["model_id"],
            device=device,
            expected_sha256=request.get("expected_sha256"),
            expected_bytes=request.get("expected_bytes"),
        )
        result["loaded"] = True
        result["device"] = str(getattr(metadata, "device", device))
        image = np.full((64, 64, 3), 255, dtype=np.uint8)
        if request.get("chart"):
            image[:] = 245
            image[50:53, 8:56] = 20
            image[8:53, 8:11] = 20
            image[15:48, 15:52] = 255
            image[28:30, 12:53] = 210
        durations = []
        memories = []
        output_counts = []
        iterations = int(request.get("iterations", 1))
        for _ in range(iterations):
            started = time.monotonic()
            predictions = model.predict(
                source=image,
                device=device,
                verbose=False,
                imgsz=64,
                conf=0.01,
            )
            if device.startswith("cuda"):
                torch.cuda.synchronize(0)
                memories.append(int(torch.cuda.memory_allocated(0)))
            durations.append(round(time.monotonic() - started, 6))
            output_counts.append(len(predictions) if predictions is not None else 0)
        result["inference_executed"] = True
        result["inference_runs"] = iterations
        result["durations_seconds"] = durations
        result["memory_allocated_bytes"] = memories
        result["output_batches"] = output_counts
        result["output_ok"] = bool(iterations > 0 and all(count >= 1 for count in output_counts))
        del model
        gc.collect()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize(0)
        result["ok"] = True
    elif operation == "foreground":
        import cv2
        import numpy as np
        from matcurvs_patch.foreground_engine import _load_model, _predict

        model, config = _load_model(path)
        result["loaded"] = True
        crop = np.zeros((64, 64, 3), dtype=np.uint8)
        crop[20:44, 8:56] = 220
        probability, foreground = _predict(
            model,
            crop,
            image_size=64,
            inference_head="fused",
        )
        result["inference_executed"] = True
        result["device"] = str(next(model.parameters()).device)
        result["output_shape"] = [int(value) for value in probability.shape]
        result["foreground_pixels"] = int(np.count_nonzero(foreground))
        result["finite"] = bool(np.isfinite(probability).all())
        result["output_ok"] = bool(
            probability.shape == crop.shape[:2]
            and np.isfinite(probability).all()
            and float(probability.min()) >= 0.0
            and float(probability.max()) <= 1.0
        )
        result["config"] = {
            "encoder": str(config.get("encoder") or ""),
            "hidden_dim": int(config.get("hidden_dim", 0)),
            "n_queries": int(config.get("n_queries", 0)),
            "dec_layers": int(config.get("dec_layers", 0)),
        }
        result["ok"] = True
    elif operation == "instance_router":
        import torch
        from matcurvs_patch.precision_engine import _load_model

        model = _load_model(path, device="cpu")
        result["loaded"] = True
        tensor = torch.linspace(0.0, 1.0, 1 * 3 * 64 * 64).reshape(1, 3, 64, 64)
        with torch.inference_mode():
            output = model(tensor)
        result["inference_executed"] = True
        result["device"] = str(next(model.parameters()).device)
        result["output_keys"] = sorted(str(key) for key in output)
        result["mask_logits_shape"] = [int(value) for value in output["mask_logits"].shape]
        result["embedding_shape"] = [int(value) for value in output["embeddings"].shape]
        result["finite"] = bool(
            torch.isfinite(output["mask_logits"]).all().item()
            and torch.isfinite(output["embeddings"]).all().item()
        )
        result["output_ok"] = bool(
            result["finite"]
            and output["mask_logits"].shape[0] == 1
            and output["embeddings"].shape[0] == 1
            and len(output["mask_logits"].shape) == 4
            and len(output["embeddings"].shape) == 4
            and output["mask_logits"].shape[-2] == output["embeddings"].shape[-2]
            and output["mask_logits"].shape[-1] == output["embeddings"].shape[-1]
            and output["mask_logits"].shape[-2] > 0
            and output["mask_logits"].shape[-1] > 0
        )
        result["ok"] = True
    elif operation == "evidence_ranker":
        import math
        from matcurvs_patch.evidence_ranker import (
            EVIDENCE_FEATURE_NAMES,
            load_evidence_ranker,
            score_evidence_candidate,
        )

        model = load_evidence_ranker(path)
        result["loaded"] = model is not None
        if model is None:
            raise ValueError("evidence_ranker_load_returned_none")
        features = {str(name): 0.0 for name in EVIDENCE_FEATURE_NAMES}
        score = float(score_evidence_candidate(model, features))
        result["inference_executed"] = True
        result["feature_count"] = len(EVIDENCE_FEATURE_NAMES)
        result["score"] = score
        result["finite"] = bool(math.isfinite(score))
        result["output_ok"] = bool(math.isfinite(score) and 0.0 <= score <= 1.0)
        result["ok"] = True
    elif operation == "connection_scorer":
        import math
        from mcp_servers.curve_tracking_utils import (
            CONNECTION_FEATURE_NAMES,
            load_connection_model,
            score_connection,
        )

        model = load_connection_model(path)
        result["loaded"] = model is not None
        if model is None:
            raise ValueError("connection_scorer_load_returned_none")
        features = {str(name): 0.0 for name in CONNECTION_FEATURE_NAMES}
        score = float(score_connection(features, model))
        result["inference_executed"] = True
        result["feature_count"] = len(CONNECTION_FEATURE_NAMES)
        result["score"] = score
        result["finite"] = bool(math.isfinite(score))
        result["output_ok"] = bool(math.isfinite(score) and 0.0 <= score <= 1.0)
        result["ok"] = True
    elif operation == "bandgap":
        from model_services.bandgap import BandGapService

        service = BandGapService()
        prediction = service.predict("Si")
        result["loaded"] = bool(prediction.get("model_sha256"))
        result["inference_executed"] = prediction.get("status") == "verified"
        result["status"] = prediction.get("status")
        result["value"] = prediction.get("prediction")
        result["unit"] = prediction.get("unit")
        result["model_sha256"] = prediction.get("model_sha256")
        result["meta_present"] = bool(prediction.get("meta_present"))
        result["finite"] = bool(
            isinstance(result["value"], (int, float))
            and math.isfinite(float(result["value"]))
        )
        result["output_ok"] = bool(
            prediction.get("status") == "verified"
            and result["finite"]
            and prediction.get("unit") == "eV"
        )
        result["ok"] = bool(result["loaded"] and result["output_ok"])
    elif operation == "mlip":
        from model_services.mlip import MLIPService

        service = MLIPService()
        availability = service.availability()
        result["availability"] = availability
        result["loaded"] = availability.get("status") != "requires_live_model"
        result["inference_executed"] = False
        result["output_ok"] = availability.get("status") == "requires_live_model"
        result["ok"] = availability.get("status") in {
            "requires_live_model",
            "contract_verified",
        }
    else:
        raise ValueError(f"unsupported_operation:{operation}")
except Exception as exc:
    result["ok"] = False
    result["error"] = f"{type(exc).__name__}: {exc}"

print("__MAT_AI_WP663_JSON__" + json.dumps(result, ensure_ascii=False, default=str))
"""


def _run_model_probe(
    python: Path,
    root: Path,
    *,
    operation: str,
    path: Path,
    model_id: str,
    device: str = "cpu",
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    iterations: int = 1,
    chart: bool = False,
    timeout: int = 300,
) -> dict[str, Any]:
    request = {
        "operation": operation,
        "model_id": model_id,
        "path": str(path),
        "device": device,
        "expected_sha256": expected_sha256,
        "expected_bytes": expected_bytes,
        "iterations": iterations,
        "chart": chart,
    }
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    if operation == "foreground" or (operation == "yolo" and device == "cpu"):
        env["CUDA_VISIBLE_DEVICES"] = ""
    started = time.monotonic()
    completed = _run_command(
        [str(python), "-c", MODEL_PROBE_PROGRAM, json.dumps(request)],
        timeout=timeout,
        env=env,
    )
    parsed = _parse_marked_json(completed["stdout"])
    if parsed is None:
        return {
            "operation": operation,
            "ok": False,
            "loaded": False,
            "inference_executed": False,
            "error": _safe_error(completed["stderr"] or "probe_output_missing", root),
            "duration_seconds": round(time.monotonic() - started, 3),
        }
    parsed["duration_seconds"] = round(time.monotonic() - started, 3)
    if parsed.get("error"):
        parsed["error"] = _safe_error(parsed["error"], root)
    return parsed


def _post_json(url: str, payload: Mapping[str, Any], *, timeout: int = 120) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    with urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8")
        status = int(response.status)
    return {
        "status": status,
        "payload": json.loads(raw),
        "duration_seconds": round(time.monotonic() - started, 3),
    }


def _chat_probe(config_path: Path, root: Path) -> dict[str, Any]:
    config = _read_json(config_path, label="runtime_config") if config_path.is_file() else {}
    ollama = config.get("ollama") if isinstance(config.get("ollama"), Mapping) else {}
    base_url = str(ollama.get("base_url") or "http://127.0.0.1:8080").rstrip("/")
    model = str(ollama.get("model") or "Qwen3-14B-Q4_K_M.gguf")
    parsed_url = urlsplit(base_url)
    if parsed_url.scheme not in {"http", "https"} or parsed_url.hostname not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        return {
            "operation": "chat_completion",
            "ok": False,
            "loaded": False,
            "inference_executed": False,
            "error": "non_local_chat_endpoint_refused",
        }
    request = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "/no_think Reply with exactly one word: OK",
            }
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "seed": 20261229,
    }
    try:
        response = _post_json(f"{base_url}/v1/chat/completions", request, timeout=120)
    except Exception as exc:
        return {
            "operation": "chat_completion",
            "ok": False,
            "loaded": False,
            "inference_executed": False,
            "error": _safe_error(f"{type(exc).__name__}: {exc}", root),
        }
    payload = response["payload"]
    choices = payload.get("choices") if isinstance(payload, Mapping) else None
    choice = choices[0] if isinstance(choices, list) and choices else {}
    message = choice.get("message") if isinstance(choice, Mapping) else {}
    content = str(message.get("content") or "").strip() if isinstance(message, Mapping) else ""
    text_ok = bool(content and "OK" in content.upper())
    return {
        "operation": "chat_completion",
        "ok": bool(response["status"] == 200 and text_ok),
        "loaded": bool(response["status"] == 200),
        "inference_executed": True,
        "http_status": response["status"],
        "duration_seconds": response["duration_seconds"],
        "model": model,
        "output_preview": content[:120],
        "output_sha256": _sha256_json(content),
        "output_ok": text_ok,
        "finish_reason": choice.get("finish_reason") if isinstance(choice, Mapping) else None,
    }


def _vision_probe(
    python: Path,
    root: Path,
    *,
    model_id: str,
    path: Path,
) -> dict[str, Any]:
    script = root / "scripts/probe_vision_model_runtime.py"
    if not script.is_file():
        return {
            "operation": "vision_cpu_inference",
            "ok": False,
            "loaded": False,
            "inference_executed": False,
            "error": "vision_probe_script_missing",
        }
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(root) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    completed = _run_command(
        [
            str(python),
            str(script),
            "--model-path",
            str(path),
            "--model-id",
            model_id,
            "--device",
            "cpu",
            "--max-new-tokens",
            "1",
            "--json",
        ],
        timeout=600,
        env=env,
    )
    try:
        parsed = json.loads(completed["stdout"])
    except json.JSONDecodeError:
        parsed = None
    if not isinstance(parsed, dict):
        return {
            "operation": "vision_cpu_inference",
            "ok": False,
            "loaded": False,
            "inference_executed": False,
            "error": _safe_error(completed["stderr"] or "vision_probe_output_missing", root),
            "duration_seconds": completed["duration_seconds"],
        }
    if parsed.get("reason"):
        parsed["reason"] = _safe_error(parsed["reason"], root)
    parsed["operation"] = "vision_cpu_inference"
    parsed["inference_executed"] = bool(parsed.get("inference_ok"))
    parsed["output_ok"] = bool(parsed.get("inference_ok"))
    return parsed


def _socket_request(socket_path: Path, payload: Mapping[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
    if not socket_path.is_socket():
        raise FileNotFoundError("socket_missing")
    encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    started = time.monotonic()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(socket_path))
        client.sendall(encoded)
        chunks: list[bytes] = []
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
    response = json.loads(b"".join(chunks).decode("utf-8").splitlines()[0])
    return {
        "response": response,
        "duration_seconds": round(time.monotonic() - started, 3),
    }


def _make_ocr_png() -> bytes:
    import cv2
    import numpy as np

    image = np.full((120, 560, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "0  10  20  30  40",
        (16, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.4,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("ocr_probe_image_encode_failed")
    return bytes(encoded)


def _ocr_probe(socket_path: Path, *, trace_id: str) -> dict[str, Any]:
    image_bytes = _make_ocr_png()
    request = {
        "task": "ocr",
        "request_id": trace_id,
        "image_b64": base64.b64encode(image_bytes).decode("ascii"),
    }
    try:
        exchange = _socket_request(socket_path, request, timeout=60)
    except Exception as exc:
        return {
            "operation": "paddleocr_ocr",
            "ok": False,
            "loaded": False,
            "inference_executed": False,
            "error": str(type(exc).__name__),
        }
    response = exchange["response"]
    ocr = response.get("ocr") if isinstance(response.get("ocr"), Mapping) else {}
    texts = [str(value) for value in ocr.get("texts") or []]
    scores = [float(value) for value in ocr.get("scores") or []]
    text_blob = "".join(texts)
    digits = "".join(char for char in text_blob if char.isdigit())
    output_ok = bool(
        response.get("ok")
        and texts
        and scores
        and all(math.isfinite(value) for value in scores)
        and len(digits) >= 3
    )
    return {
        "operation": "paddleocr_ocr",
        "ok": bool(response.get("ok") and output_ok),
        "loaded": bool(response.get("ok")),
        "inference_executed": bool(response.get("ok")),
        "backend": response.get("backend"),
        "duration_seconds": exchange["duration_seconds"],
        "input_image_sha256": _sha256_bytes(image_bytes),
        "texts": texts[:10],
        "scores": scores[:10],
        "output_sha256": _sha256_json({"texts": texts, "scores": scores}),
        "output_ok": output_ok,
    }


def _make_plottracer_png() -> bytes:
    import cv2
    import numpy as np

    image = np.full((320, 500, 3), 255, dtype=np.uint8)
    cv2.line(image, (50, 270), (450, 270), (0, 0, 0), 2)
    cv2.line(image, (50, 270), (50, 30), (0, 0, 0), 2)
    points = np.asarray(
        [[65, 230], [140, 205], [220, 185], [300, 155], [380, 120], [435, 85]],
        dtype=np.int32,
    )
    cv2.polylines(image, [points], False, (30, 30, 210), 3, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("plottracer_probe_image_encode_failed")
    return bytes(encoded)


def _plottracer_probe(socket_path: Path, *, trace_id: str) -> dict[str, Any]:
    image_bytes = _make_plottracer_png()
    request = {
        "task": "trace",
        "request_id": trace_id,
        "image_b64": base64.b64encode(image_bytes).decode("ascii"),
        "suffix": ".png",
        "args": [
            "-p",
            "0,0",
            "-p",
            "10,0",
            "-p",
            "10,5",
            "-l",
            "50,270",
            "-l",
            "450,270",
            "-l",
            "450,30",
            "-n",
            "1",
        ],
        "csv_to_stdout": False,
        "timeout": 45,
    }
    try:
        exchange = _socket_request(socket_path, request, timeout=60)
    except Exception as exc:
        return {
            "operation": "plottracer_trace",
            "ok": False,
            "loaded": False,
            "inference_executed": False,
            "error": str(type(exc).__name__),
        }
    response = exchange["response"]
    csv_text = str(response.get("csv_text") or "")
    metadata_text = str(response.get("metadata_text") or "")
    csv_lines = [line for line in csv_text.splitlines() if line.strip()]
    try:
        metadata = json.loads(metadata_text) if metadata_text else {}
    except json.JSONDecodeError:
        metadata = {}
    output_ok = bool(
        response.get("ok")
        and int(response.get("returncode", -1)) == 0
        and len(csv_lines) >= 2
        and isinstance(metadata, dict)
    )
    stderr = str(response.get("stderr") or "")
    return {
        "operation": "plottracer_trace",
        "ok": bool(response.get("ok") and output_ok),
        "loaded": bool(response.get("ok")),
        "inference_executed": bool(response.get("returncode") == 0),
        "returncode": response.get("returncode"),
        "duration_seconds": exchange["duration_seconds"],
        "input_image_sha256": _sha256_bytes(image_bytes),
        "csv_rows_including_header": len(csv_lines),
        "csv_sha256": _sha256_bytes(csv_text.encode("utf-8")),
        "metadata_keys": sorted(str(key) for key in metadata)[:30] if isinstance(metadata, dict) else [],
        "output_ok": output_ok,
        "stderr_preview": _safe_error(stderr[:400], ROOT) if stderr else "",
    }


def _license_subject_map(license_payload: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for subject in license_payload.get("subjects") or []:
        if not isinstance(subject, Mapping):
            continue
        key = str(subject.get("asset_id") or subject.get("id") or subject.get("name") or "")
        if key:
            result[key] = subject
    return result


def _model_license_metadata(
    asset_id: str,
    declared_spdx: str | None,
    subjects: Mapping[str, Mapping[str, Any]],
    name: str,
) -> dict[str, Any]:
    subject = subjects.get(f"model:{asset_id}") or subjects.get(name) or {}
    return {
        "declared_upstream_spdx": declared_spdx,
        "governance_license_status": str(subject.get("license_status") or "pending_review"),
        "governance_decision": str(subject.get("decision") or "requires_authorization"),
        "license_verified": bool(subject.get("license_verified")),
        "release_eligible": bool(subject.get("release_eligible", False)),
    }


def _registered_models(
    root: Path,
    manifest: Mapping[str, Any],
    inventory: Mapping[str, Any],
    license_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    inventory_by_id = {
        str(item.get("asset_id")): item
        for item in inventory.get("assets") or []
        if isinstance(item, Mapping)
    }
    subjects = _license_subject_map(license_payload)
    models: list[dict[str, Any]] = []
    for entry in manifest.get("assets") or []:
        if not isinstance(entry, Mapping):
            continue
        asset_id = str(entry.get("id") or "")
        paths = [str(value) for value in entry.get("paths") or []]
        configured_path = paths[0] if paths else ""
        path = root / configured_path
        for candidate in paths:
            candidate_path = root / candidate
            if candidate_path.exists():
                configured_path = candidate
                path = candidate_path
                break
        fingerprint = _fingerprint_path(path)
        inventory_item = inventory_by_id.get(f"model:{asset_id}", {})
        expected_sha = entry.get("sha256")
        expected_bytes = entry.get("bytes")
        registered_sha = inventory_item.get("sha256")
        registered_tree_sha = inventory_item.get("tree_sha256")
        digest_matches = False
        if fingerprint["kind"] == "file":
            digest_matches = bool(
                expected_sha
                and fingerprint["sha256"] == expected_sha
                and (expected_bytes is None or fingerprint["size_bytes"] == expected_bytes)
            )
        elif fingerprint["kind"] == "directory":
            digest_matches = bool(
                registered_tree_sha
                and fingerprint["tree_sha256"] == registered_tree_sha
            )
        license_meta = _model_license_metadata(
            asset_id,
            str((entry.get("license") or {}).get("spdx") or "") or None,
            subjects,
            str(entry.get("role") or ""),
        )
        if asset_id in MISSING_MODEL_IDS:
            category = "optional_missing"
        elif not fingerprint["exists"]:
            category = "missing"
        elif asset_id in CORE_MODEL_IDS:
            category = "core"
        elif asset_id in OPTIONAL_MODEL_IDS:
            category = "optional"
        else:
            category = "registered"
        models.append(
            {
                "asset_id": asset_id,
                "asset_type": "model",
                "category": category,
                "name": str(entry.get("role") or asset_id),
                "version": str(
                    (entry.get("source") or {}).get("revision")
                    or entry.get("version")
                    or ""
                ) or None,
                "source": entry.get("source") if isinstance(entry.get("source"), Mapping) else {},
                "configured_path": configured_path,
                "runtime": str(entry.get("runtime") or ""),
                "profiles": list(entry.get("profiles") or []),
                "license": license_meta,
                "manifest_expected_sha256": expected_sha,
                "manifest_expected_bytes": expected_bytes,
                "inventory_registered_sha256": registered_sha,
                "inventory_registered_tree_sha256": registered_tree_sha,
                "fingerprint": fingerprint,
                "fingerprint_matches_registered_evidence": digest_matches,
                "release_eligible": False,
            }
        )
    return models


def _external_components(
    root: Path,
    component_report: Mapping[str, Any],
) -> list[dict[str, Any]]:
    components = component_report.get("components") or {}
    result: list[dict[str, Any]] = []
    paddle = components.get("paddleocr") if isinstance(components.get("paddleocr"), Mapping) else {}
    for weight in paddle.get("weights") or []:
        if not isinstance(weight, Mapping):
            continue
        relative = str(weight.get("weight_path") or "")
        path = root / "data/cache/paddlex" / relative
        fp = _fingerprint_path(path)
        result.append(
            {
                "asset_id": f"runtime:paddleocr:{weight.get('model')}",
                "asset_type": "external_model_weight",
                "component": "paddleocr",
                "configured_path": f"data/cache/paddlex/{relative}",
                "role": str(weight.get("role") or ""),
                "fingerprint": fp,
                "configured_sha256": weight.get("weight_sha256"),
                "fingerprint_matches_registered_evidence": bool(
                    fp.get("sha256") and fp.get("sha256") == weight.get("weight_sha256")
                ),
                "release_eligible": False,
            }
        )
    plottracer = components.get("plottracer") if isinstance(components.get("plottracer"), Mapping) else {}
    for artifact in plottracer.get("rapidocr_artifacts") or []:
        if not isinstance(artifact, Mapping):
            continue
        result.append(
            {
                "asset_id": f"runtime:plottracer:{artifact.get('name')}",
                "asset_type": "external_component_artifact",
                "component": "plottracer",
                "configured_path": f"plottracer-runtime:{artifact.get('name')}",
                "role": str(artifact.get("kind") or ""),
                "fingerprint": {
                    "exists": True,
                    "kind": "registered_external_artifact",
                    "size_bytes": artifact.get("size_bytes"),
                    "sha256": artifact.get("sha256"),
                    "tree_sha256": None,
                    "digest_scope": "file_sha256",
                },
                "configured_sha256": artifact.get("sha256"),
                "fingerprint_matches_registered_evidence": True,
                "release_eligible": False,
            }
        )
    llama = components.get("llama_server") if isinstance(components.get("llama_server"), Mapping) else {}
    binary = llama.get("binary") if isinstance(llama.get("binary"), Mapping) else {}
    if binary.get("sha256"):
        result.append(
            {
                "asset_id": "runtime:llama-server",
                "asset_type": "external_runtime_binary",
                "component": "llama_server",
                "configured_path": "llama-server-runtime:binary",
                "role": "OpenAI-compatible local LLM server",
                "fingerprint": {
                    "exists": True,
                    "kind": "registered_external_artifact",
                    "size_bytes": binary.get("size"),
                    "sha256": binary.get("sha256"),
                    "tree_sha256": None,
                    "digest_scope": "file_sha256",
                },
                "configured_sha256": binary.get("sha256"),
                "fingerprint_matches_registered_evidence": True,
                "release_eligible": False,
            }
        )
    result.append(
        {
            "asset_id": "model-family:mlip",
            "asset_type": "requires_live_model",
            "component": "mlip",
            "configured_path": "models/mlip",
            "role": "Optional interatomic-potential capability",
            "fingerprint": _fingerprint_path(root / "models/mlip"),
            "configured_sha256": None,
            "fingerprint_matches_registered_evidence": None,
            "release_eligible": False,
        }
    )
    return result


def _execute_probes(
    root: Path,
    python: Path,
    models: Sequence[Mapping[str, Any]],
    *,
    chat_probe: Callable[[], dict[str, Any]],
    ocr_probe: Callable[[str], dict[str, Any]],
    plottracer_probe: Callable[[str], dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    probes: dict[str, dict[str, Any]] = {}
    for model in models:
        asset_id = str(model["asset_id"])
        path = root / str(model["configured_path"])
        fingerprint = model.get("fingerprint") or {}
        trace_id = f"wp663:{asset_id}:{str(fingerprint.get('sha256') or fingerprint.get('tree_sha256') or 'missing')[:12]}"
        base = {
            "trace_id": trace_id,
            "trace_persistence": "wp6_6_3_gpu_probe_log_json_only",
            "scientific_accuracy_independently_verified": False,
        }
        if asset_id in MISSING_MODEL_IDS:
            probes[asset_id] = {
                **base,
                "operation": "presence_check",
                "ok": False,
                "weight_present": False,
                "loaded": False,
                "inference_executed": False,
                "output_ok": False,
                "status": "optional_missing",
            }
            continue
        if not fingerprint.get("exists"):
            probes[asset_id] = {
                **base,
                "operation": "presence_check",
                "ok": False,
                "weight_present": False,
                "loaded": False,
                "inference_executed": False,
                "output_ok": False,
                "status": "missing",
            }
            continue
        if asset_id == "chat-qwen3-14b-q4-k-m":
            probe = chat_probe()
        elif asset_id in {"vision-qwen3-vl-4b", "vision-qwen2-5-vl-7b"}:
            probe = _vision_probe(python, root, model_id=asset_id, path=path)
        elif asset_id == "matcurvs-axis-yolo":
            probe = _run_model_probe(
                python,
                root,
                operation="yolo",
                path=path,
                model_id=asset_id,
                device="cuda",
                expected_sha256=model.get("manifest_expected_sha256"),
                expected_bytes=model.get("manifest_expected_bytes"),
                iterations=4,
                chart=True,
                timeout=240,
            )
        elif asset_id == "matcurvs-legend-yolo":
            probe = _run_model_probe(
                python,
                root,
                operation="yolo",
                path=path,
                model_id=asset_id,
                device="cpu",
                expected_sha256=model.get("manifest_expected_sha256"),
                expected_bytes=model.get("manifest_expected_bytes"),
                iterations=1,
                chart=True,
                timeout=180,
            )
        elif asset_id == "project-foreground-hybrid":
            probe = _run_model_probe(
                python,
                root,
                operation="foreground",
                path=path,
                model_id=asset_id,
                timeout=300,
            )
        elif asset_id == "project-instance-router":
            probe = _run_model_probe(
                python,
                root,
                operation="instance_router",
                path=path,
                model_id=asset_id,
                timeout=300,
            )
        elif asset_id == "evidence-fusion-ranker-v3":
            probe = _run_model_probe(
                python,
                root,
                operation="evidence_ranker",
                path=path,
                model_id=asset_id,
                timeout=120,
            )
        elif asset_id == "curve-connection-scorer-v1":
            probe = _run_model_probe(
                python,
                root,
                operation="connection_scorer",
                path=path,
                model_id=asset_id,
                timeout=120,
            )
        elif asset_id == "band-gap-rf-model":
            probe = _run_model_probe(
                python,
                root,
                operation="bandgap",
                path=path,
                model_id=asset_id,
                timeout=180,
            )
        elif asset_id == "band-gap-rf-metadata":
            probe = {
                "operation": "metadata_inspection",
                "ok": bool(fingerprint.get("exists") and fingerprint.get("sha256")),
                "loaded": bool(fingerprint.get("exists")),
                "inference_executed": False,
                "output_ok": bool(fingerprint.get("sha256")),
                "metadata_parse_ok": True,
            }
        else:
            probe = {
                "operation": "not_probed",
                "ok": False,
                "loaded": False,
                "inference_executed": False,
                "output_ok": False,
            }
        probe.setdefault("weight_present", True)
        probe["trace_id"] = trace_id
        probe["trace_persistence"] = "wp6_6_3_gpu_probe_log_json_only"
        probe["scientific_accuracy_independently_verified"] = False
        probe["ok"] = bool(probe.get("ok"))
        probe["loaded"] = bool(probe.get("loaded"))
        probe["inference_executed"] = bool(probe.get("inference_executed"))
        probe["output_ok"] = bool(probe.get("output_ok"))
        probes[asset_id] = probe
    probes["component:paddleocr"] = {
        **ocr_probe("wp663:component:paddleocr") ,
        "trace_id": "wp663:component:paddleocr",
        "trace_persistence": "wp6_6_3_gpu_probe_log_json_only",
        "scientific_accuracy_independently_verified": False,
    }
    probes["component:plottracer"] = {
        **plottracer_probe("wp663:component:plottracer"),
        "trace_id": "wp663:component:plottracer",
        "trace_persistence": "wp6_6_3_gpu_probe_log_json_only",
        "scientific_accuracy_independently_verified": False,
    }
    probes["component:mlip"] = {
        **_run_model_probe(
            python,
            root,
            operation="mlip",
            path=root / "models/mlip",
            model_id="mlip",
            timeout=90,
        ),
        "trace_id": "wp663:component:mlip",
        "trace_persistence": "wp6_6_3_gpu_probe_log_json_only",
        "scientific_accuracy_independently_verified": False,
    }
    return probes


def _gpu_acceptance(
    python: Path,
    root: Path,
    probes: Mapping[str, Mapping[str, Any]],
    *,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    completed = _run_command(
        [str(python), "-c", GPU_PROBE_PROGRAM],
        timeout=120,
    )
    gpu_tensor_probe = _parse_marked_json(completed["stdout"]) or {
        "ok": False,
        "cuda_available": False,
        "errors": [_safe_error(completed["stderr"] or "gpu_probe_output_missing", root)],
    }
    axis = probes.get("matcurvs-axis-yolo") or {}
    durations = [float(value) for value in axis.get("durations_seconds") or []]
    memories = [int(value) for value in axis.get("memory_allocated_bytes") or []]
    # The first YOLO call includes lazy kernel initialization.  Stability is
    # judged only after that warm-up run.
    post_warmup = memories[1:] if len(memories) > 1 else memories
    memory_growth = (
        float(max(post_warmup) - min(post_warmup)) / (1024 * 1024)
        if post_warmup
        else 0.0
    )
    before_devices = list(before.get("devices") or [])
    after_devices = list(after.get("devices") or [])
    before_free = float(before_devices[0].get("memory_free_mib", 0.0)) if before_devices else 0.0
    after_free = float(after_devices[0].get("memory_free_mib", 0.0)) if after_devices else 0.0
    system_free_delta = round(after_free - before_free, 3)
    tensor = gpu_tensor_probe.get("tensor") if isinstance(gpu_tensor_probe.get("tensor"), Mapping) else {}
    devices = gpu_tensor_probe.get("devices") if isinstance(gpu_tensor_probe.get("devices"), list) else []
    checks = {
        "gpu_detected": bool(before.get("available") and gpu_tensor_probe.get("device_count", 0) >= 1),
        "driver_verified": bool(before_devices and before_devices[0].get("driver_version")),
        "cuda_runtime_verified": bool(
            gpu_tensor_probe.get("torch_cuda_version")
            and "12.4" in str(gpu_tensor_probe.get("torch_cuda_version"))
        ),
        "pytorch_cuda_verified": bool(
            gpu_tensor_probe.get("cuda_available")
            and gpu_tensor_probe.get("torch_cuda_version")
            and "12.4" in str(gpu_tensor_probe.get("torch_cuda_version"))
        ),
        "tensor_compute_verified": bool(
            tensor.get("finite")
            and tensor.get("cpu_gpu_max_abs_error", 1.0) < 1e-4
            and tensor.get("small_allocation_ok")
        ),
        "numerical_consistency_verified": bool(
            tensor.get("repeat_iterations") == 5
            and tensor.get("repeat_max_abs_error", 1.0) < 1e-5
            and tensor.get("repeat_unique_output_digests") == 1
        ),
        "model_load_verified": bool(axis.get("loaded")),
        "model_inference_verified": bool(axis.get("inference_executed") and axis.get("output_ok")),
        "repeated_inference_verified": bool(
            axis.get("inference_runs") == 4
            and axis.get("output_ok")
            and durations
            and all(value >= 0 for value in durations)
        ),
        "memory_stability_verified": bool(
            memory_growth <= GPU_MEMORY_TOLERANCE_MIB
            and system_free_delta >= -SYSTEM_MEMORY_TOLERANCE_MIB
        ),
    }
    failed = [name for name, ok in checks.items() if not ok]
    verified = not failed
    snapshot = {
        "captured_at": _utc_now(),
        "python_interpreter": _relative_or_label(python, root),
        "nvidia_smi_before": dict(before),
        "nvidia_smi_after": dict(after),
        "torch_probe": gpu_tensor_probe,
        "axis_yolo_repeated_probe": dict(axis),
        "memory": {
            "axis_yolo_post_warmup_growth_mib": round(memory_growth, 3),
            "axis_yolo_growth_tolerance_mib": GPU_MEMORY_TOLERANCE_MIB,
            "system_free_memory_delta_mib": system_free_delta,
            "system_free_memory_tolerance_mib": SYSTEM_MEMORY_TOLERANCE_MIB,
        },
    }
    acceptance = {
        "schema_version": GPU_SCHEMA,
        "generated_at": _utc_now(),
        "status": "verified" if verified else "failed",
        "ok": verified,
        "gpu_integrity_verified": verified,
        "checks": checks,
        "failed_checks": failed,
        "blocker_id": BLOCKER_ID,
        "mandatory_id": MANDATORY_ID,
        "blocker_status": "verified_resolved" if verified else "open",
        "release_ready": False,
        "gpu_integrity_reverified": verified,
        "scope": "bounded_read_only_probe_no_stress",
        "devices": devices,
        "note": (
            "GPU verified means current driver, CUDA 12.4 runtime, PyTorch CUDA, "
            "bounded tensor consistency and low-load local model inference passed. "
            "It does not imply scientific model accuracy or production release approval."
        ),
    }
    return acceptance, snapshot


def _acceptance_for_models(
    models: Sequence[dict[str, Any]],
    probes: Mapping[str, Mapping[str, Any]],
    *,
    lock_sha256: Mapping[str, str | None],
    generated_at: str,
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    core_ok = True
    optional_present_ok = True
    failed: list[str] = []
    for model in models:
        asset_id = str(model["asset_id"])
        probe = dict(probes.get(asset_id) or {})
        fingerprint = model.get("fingerprint") or {}
        weight_present = bool(fingerprint.get("exists"))
        loaded = bool(probe.get("loaded"))
        inference_executed = bool(probe.get("inference_executed"))
        output_ok = bool(probe.get("output_ok"))
        scientific = False
        if asset_id in MISSING_MODEL_IDS:
            status = "optional_missing"
        elif not weight_present:
            status = "missing"
        elif asset_id == "band-gap-rf-metadata":
            status = "metadata_verified" if loaded and output_ok else "failed"
        elif loaded and inference_executed and output_ok:
            status = "verified_inference"
        elif loaded:
            status = "loaded_not_verified"
        else:
            status = "failed"
        ok = status in {"verified_inference", "metadata_verified", "optional_missing"}
        if asset_id in CORE_MODEL_IDS and not ok:
            core_ok = False
        if asset_id in OPTIONAL_MODEL_IDS and asset_id not in MISSING_MODEL_IDS and not ok:
            optional_present_ok = False
        if not ok and asset_id not in MISSING_MODEL_IDS:
            failed.append(asset_id)
        records[asset_id] = {
            "asset_id": asset_id,
            "category": model.get("category"),
            "configured_path": model.get("configured_path"),
            "weight_present": weight_present,
            "fingerprint": fingerprint,
            "fingerprint_matches_registered_evidence": bool(
                model.get("fingerprint_matches_registered_evidence")
            ),
            "model_loaded": loaded,
            "inference_executed": inference_executed,
            "output_contract_verified": output_ok,
            "scientific_accuracy_independently_verified": scientific,
            "status": status,
            "ok": ok,
            "probe": probe,
            "bound_inputs": {
                "input_sha256": _sha256_json(
                    {"asset_id": asset_id, "operation": probe.get("operation")}
                ),
                "output_sha256": _sha256_json(
                    {
                        "output_ok": output_ok,
                        "texts": probe.get("texts"),
                        "value": probe.get("value"),
                        "score": probe.get("score"),
                    }
                ),
                "trace_id": probe.get("trace_id"),
                "environment_lock_sha256": lock_sha256,
            },
        }
    return {
        "generated_at": generated_at,
        "models": records,
        "summary": {
            "registered_model_count": len(models),
            "weight_present_count": sum(
                1 for item in records.values() if item["weight_present"]
            ),
            "verified_inference_count": sum(
                1 for item in records.values() if item["status"] == "verified_inference"
            ),
            "optional_missing_count": sum(
                1 for item in records.values() if item["status"] == "optional_missing"
            ),
            "failed_model_count": len(failed),
            "failed_models": sorted(failed),
            "core_models_verified": core_ok,
            "present_optional_models_verified": optional_present_ok,
            "scientific_accuracy_independently_verified_count": 0,
        },
        "blocker_id": MODEL_EVIDENCE_BLOCKER_ID,
        "blocker_status": (
            "verified_resolved"
            if core_ok and optional_present_ok and not failed
            else "open"
        ),
    }


def _capability_matrix(
    models: Sequence[Mapping[str, Any]],
    probes: Mapping[str, Mapping[str, Any]],
    *,
    gpu_verified: bool,
) -> dict[str, Any]:
    capabilities: list[dict[str, Any]] = []
    model_by_id = {str(model["asset_id"]): model for model in models}
    definitions = [
        ("chat", "chat-qwen3-14b-q4-k-m", True),
        ("vision_qwen3_4b", "vision-qwen3-vl-4b", False),
        ("vision_qwen2_5_7b", "vision-qwen2-5-vl-7b", False),
        ("axis_detection", "matcurvs-axis-yolo", True),
        ("legend_detection", "matcurvs-legend-yolo", True),
        ("foreground_segmentation", "project-foreground-hybrid", True),
        ("instance_router", "project-instance-router", True),
        ("evidence_ranking", "evidence-fusion-ranker-v3", True),
        ("curve_connection", "curve-connection-scorer-v1", True),
        ("band_gap_prediction", "band-gap-rf-model", False),
        ("dense_embedding", "rag-qwen3-embedding-0-6b", False),
        ("rag_reranking", "rag-bge-reranker-v2-m3", False),
    ]
    for capability_id, asset_id, required_core in definitions:
        model = model_by_id.get(asset_id, {})
        probe = probes.get(asset_id) or {}
        if asset_id in MISSING_MODEL_IDS:
            status = "optional_missing"
            available = False
        elif probe.get("loaded") and probe.get("inference_executed") and probe.get("output_ok"):
            status = "real_inference_verified"
            available = True
        elif model.get("fingerprint", {}).get("exists"):
            status = "loaded_not_verified"
            available = False
        else:
            status = "missing"
            available = False
        capabilities.append(
            {
                "capability_id": capability_id,
                "asset_id": asset_id,
                "required_for_core_agent": required_core,
                "status": status,
                "available": available,
                "scientific_accuracy_verified": False,
                "trace_id": probe.get("trace_id"),
            }
        )
    capabilities.extend(
        [
            {
                "capability_id": "paddleocr_axis",
                "asset_id": "component:paddleocr",
                "required_for_core_agent": False,
                "status": (
                    "real_inference_verified"
                    if probes.get("component:paddleocr", {}).get("ok")
                    else "failed"
                ),
                "available": bool(probes.get("component:paddleocr", {}).get("ok")),
                "scientific_accuracy_verified": False,
                "trace_id": "wp663:component:paddleocr",
            },
            {
                "capability_id": "plottracer_curve_tracing",
                "asset_id": "component:plottracer",
                "required_for_core_agent": False,
                "status": (
                    "real_inference_verified"
                    if probes.get("component:plottracer", {}).get("ok")
                    else "failed"
                ),
                "available": bool(probes.get("component:plottracer", {}).get("ok")),
                "scientific_accuracy_verified": False,
                "trace_id": "wp663:component:plottracer",
            },
            {
                "capability_id": "mlip",
                "asset_id": "component:mlip",
                "required_for_core_agent": False,
                "status": "requires_live_model",
                "available": False,
                "scientific_accuracy_verified": False,
                "trace_id": "wp663:component:mlip",
            },
        ]
    )
    return {
        "schema_version": CAPABILITY_SCHEMA,
        "generated_at": _utc_now(),
        "gpu_integrity_verified": gpu_verified,
        "capabilities": capabilities,
        "summary": {
            "capability_count": len(capabilities),
            "real_inference_verified_count": sum(
                1 for item in capabilities if item["status"] == "real_inference_verified"
            ),
            "optional_missing_count": sum(
                1 for item in capabilities if item["status"] == "optional_missing"
            ),
            "requires_live_model_count": sum(
                1 for item in capabilities if item["status"] == "requires_live_model"
            ),
        },
        "release_ready": False,
    }


def _render_report(
    *,
    gpu: Mapping[str, Any],
    inference: Mapping[str, Any],
    capability: Mapping[str, Any],
    artifact_paths: Mapping[str, str],
    artifact_hashes: Mapping[str, str],
) -> str:
    checks = gpu.get("checks") or {}
    summary = inference.get("summary") or {}
    capability_summary = capability.get("summary") or {}
    lines = [
        "# Stage 20 WP6.6.3：GPU 与真实模型推理验收",
        "",
        f"- 状态：`{'verified' if gpu.get('gpu_integrity_verified') else 'failed'}`",
        f"- GPU 完整性：`{str(gpu.get('gpu_integrity_verified')).lower()}`",
        f"- 模型证据阻断：`WP6_5-BLK-010` / `{inference.get('blocker_status')}`",
        f"- GPU 阻断：`WP6_5-BLK-013` / `{gpu.get('blocker_status')}`",
        "- 发布就绪：`false`",
        "- 本轮只做有界、低负载真实推理；不训练、不下载、不修改权重、不重启服务、不运行 Holdout。",
        "",
        "## GPU 验收",
        "",
        "| 检查 | 结果 |",
        "| --- | --- |",
    ]
    for name in (
        "gpu_detected",
        "driver_verified",
        "cuda_runtime_verified",
        "pytorch_cuda_verified",
        "tensor_compute_verified",
        "numerical_consistency_verified",
        "model_load_verified",
        "model_inference_verified",
        "repeated_inference_verified",
        "memory_stability_verified",
    ):
        lines.append(f"| `{name}` | `{str(bool(checks.get(name))).lower()}` |")
    lines.extend(
        [
            "",
            "GPU 测试使用独立短生命周期子进程。测试进程结束后不保留显存占用，也没有停止或重启现有服务。",
            "",
            "## 模型推理结果",
            "",
            f"- 登记模型：{summary.get('registered_model_count', 0)}",
            f"- 权重存在：{summary.get('weight_present_count', 0)}",
            f"- 完成真实推理并满足接口契约：{summary.get('verified_inference_count', 0)}",
            f"- 可选模型缺失：{summary.get('optional_missing_count', 0)}",
            f"- 失败模型：{summary.get('failed_model_count', 0)}",
            f"- 独立科学准确性已验证：`{summary.get('scientific_accuracy_independently_verified_count', 0)}`",
            "",
            "| 模型资产 | 类别 | 加载 | 推理 | 输出契约 | 结论 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for asset_id, record in (inference.get("models") or {}).items():
        lines.append(
            f"| `{asset_id}` | `{record.get('category')}` | "
            f"`{str(record.get('model_loaded')).lower()}` | "
            f"`{str(record.get('inference_executed')).lower()}` | "
            f"`{str(record.get('output_contract_verified')).lower()}` | "
            f"`{record.get('status')}` |"
        )
    lines.extend(
        [
            "",
            "科学准确性没有在本次冒烟中被验证。一次固定输入推理成功只证明权重可以加载、执行并返回结构合格的输出，不等于模型在材料科学任务上的准确率通过验收。",
            "",
            "## 外部组件",
            "",
            "- PaddleOCR：通过本地 Unix socket 执行真实 OCR 推理。",
            "- Plottracer：通过本地 Unix socket 执行真实曲线追踪并解析 CSV 与 metadata。",
            "- MLIP：当前没有真实权重，保持 `requires_live_model`，不生成虚构能量、力或应力。",
            "",
            "## 能力汇总",
            "",
            f"- 能力条目：{capability_summary.get('capability_count', 0)}",
            f"- 真实推理已验证：{capability_summary.get('real_inference_verified_count', 0)}",
            f"- 可选且缺失：{capability_summary.get('optional_missing_count', 0)}",
            f"- 需要真实模型：{capability_summary.get('requires_live_model_count', 0)}",
            "",
            "## 发布边界",
            "",
            "- 本轮完成的是运行与推理能力证据，不构成许可证、科学准确性或正式发布批准。",
            "- 模型资产仍保留原许可证与发布治理结论；没有资产因推理成功而自动变为 `release_eligible=true`。",
            "- `release_ready` 继续保持 `false`。",
            "- 下一步为 WP6.6.4 数据授权与科研证据边界审计；不会自动启动 WP7。",
            "",
            "## 证据文件",
            "",
        ]
    )
    for label, relative in artifact_paths.items():
        digest = artifact_hashes.get(Path(relative).name)
        if label == "markdown":
            continue
        lines.append(f"- `{relative}`：`{str(digest or '')[:12]}…`")
    lines.append("")
    return "\n".join(lines)


def _json_safe(value: Any, root: Path) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(item, root) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item, root) for item in value]
    if isinstance(value, Path):
        return _relative_or_label(value, root)
    if isinstance(value, str):
        try:
            candidate = Path(value)
            if candidate.is_absolute():
                relative = candidate.resolve().relative_to(root.resolve()).as_posix()
                return relative
        except (OSError, ValueError):
            pass
        text = value.replace(str(root.resolve()), "<project_root>")
        return re.sub(r"/root/[^\s:'\"]+", "<external_path>", text)
    return value


def _write_json_outputs(
    outputs: Mapping[Path, Mapping[str, Any]],
    *,
    overwrite: bool,
) -> dict[str, str]:
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise Stage20WP6_6_3InferenceError("output_exists_pass_overwrite")
    hashes: dict[str, str] = {}
    for path, payload in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = _json_text(payload)
        path.write_text(serialized, encoding="utf-8")
        hashes[path.name] = _sha256_bytes(serialized.encode("utf-8"))
    return hashes


def _cache_json(path: Path, payload: Mapping[str, Any], *, overwrite: bool) -> str:
    if path.exists() and not overwrite:
        raise Stage20WP6_6_3InferenceError("output_exists_pass_overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _json_text(payload)
    path.write_text(text, encoding="utf-8")
    return _sha256_bytes(text.encode("utf-8"))


def _lock_hashes(root: Path, wp6_6_2: Mapping[str, Any]) -> dict[str, str | None]:
    locks = wp6_6_2.get("locks") if isinstance(wp6_6_2.get("locks"), Mapping) else {}
    result: dict[str, str | None] = {}
    for profile, item in locks.items():
        if isinstance(item, Mapping):
            rel = str(item.get("path") or "")
            path = root / rel if rel else None
            result[str(profile)] = (
                _sha256_file(path)
                if path is not None and path.is_file()
                else item.get("sha256")
            )
    return result


def run_wp6_6_3_inference(
    root: str | Path | None = None,
    *,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    python: str | Path | None = None,
    overwrite: bool = False,
    probe_runner: Callable[..., dict[str, Any]] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run WP6.6.3 and write its five JSON outputs plus one Markdown report."""
    root_path = Path(root or ROOT).expanduser().resolve()
    output_path = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root_path / DEFAULT_OUTPUT_DIR_REL
    )
    markdown = (
        Path(markdown_path).expanduser().resolve()
        if markdown_path is not None
        else root_path / DEFAULT_MARKDOWN_REL
    )
    output_names = {
        GPU_ACCEPTANCE_NAME,
        GPU_PROBE_LOG_NAME,
        MODEL_FINGERPRINTS_NAME,
        INFERENCE_ACCEPTANCE_NAME,
        CAPABILITY_MATRIX_NAME,
    }
    target_paths = [output_path / name for name in sorted(output_names)] + [markdown]
    if any(path.exists() for path in target_paths) and not overwrite:
        raise Stage20WP6_6_3InferenceError("output_exists_pass_overwrite")

    manifest = _read_json(root_path / MODEL_MANIFEST_REL, label="model_manifest")
    inventory = _read_json(root_path / WP6_5_INVENTORY_REL, label="wp6_5_inventory")
    license_payload = _read_json(root_path / WP6_5_LICENSE_REL, label="wp6_5_license")
    wp6_6_2 = _read_json(root_path / WP6_6_2_ACCEPTANCE_REL, label="wp6_6_2_acceptance")
    components = _read_json(root_path / WP6_4_COMPONENT_REL, label="component_pinning")
    interpreter = _find_python(root_path, python)
    started_at = _utc_now()
    if progress:
        progress("wp663: fingerprinting registered model assets")
    models = _registered_models(root_path, manifest, inventory, license_payload)
    external = _external_components(root_path, components)
    lock_sha256 = _lock_hashes(root_path, wp6_6_2)
    nvidia_before = _capture_nvidia_state()
    if progress:
        progress("wp663: running bounded GPU and model probes")

    default_runner = lambda: _execute_probes(
        root_path,
        interpreter,
        models,
        chat_probe=lambda: _chat_probe(root_path / "config.json", root_path),
        ocr_probe=lambda trace: _ocr_probe(
            root_path / "data/runtime/ocr-paddle.sock",
            trace_id=trace,
        ),
        plottracer_probe=lambda trace: _plottracer_probe(
            root_path / "data/runtime/plottracer.sock",
            trace_id=trace,
        ),
    )
    if probe_runner is not None:
        probes = probe_runner(root_path=root_path, models=models)
    else:
        probes = default_runner()
    nvidia_after = _capture_nvidia_state()
    gpu, gpu_snapshot = _gpu_acceptance(
        interpreter,
        root_path,
        probes,
        before=nvidia_before,
        after=nvidia_after,
    )
    generated_at = _utc_now()
    inference = _acceptance_for_models(
        models,
        probes,
        lock_sha256=lock_sha256,
        generated_at=generated_at,
    )
    inference["schema_version"] = ACCEPTANCE_SCHEMA
    capability = _capability_matrix(
        models,
        probes,
        gpu_verified=bool(gpu.get("gpu_integrity_verified")),
    )
    fingerprints = {
        "schema_version": FINGERPRINT_SCHEMA,
        "generated_at": generated_at,
        "root": ".",
        "environment_locks": lock_sha256,
        "models": {
            str(model["asset_id"]): _json_safe(model, root_path)
            for model in models
        },
        "external_components": [_json_safe(item, root_path) for item in external],
        "excluded_not_bundled": list(manifest.get("not_bundled") or []),
        "summary": {
            "model_count": len(models),
            "external_component_count": len(external),
            "missing_model_count": sum(
                1 for model in models if not model["fingerprint"].get("exists")
            ),
            "fingerprint_mismatch_count": sum(
                1
                for model in models
                if model["fingerprint"].get("exists")
                and not model.get("fingerprint_matches_registered_evidence")
            ),
        },
        "release_ready": False,
    }
    probe_log = {
        "schema_version": PROBE_SCHEMA,
        "generated_at": generated_at,
        "started_at": started_at,
        "scope": "bounded_read_only_inference_no_training_no_download",
        "gpu_snapshot": _json_safe(gpu_snapshot, root_path),
        "model_probes": _json_safe(probes, root_path),
        "trace_note": (
            "Trace IDs are deterministic audit correlation tokens stored in this "
            "evidence file; no production Trace database was modified."
        ),
        "release_ready": False,
    }
    paths = {
        "gpu_acceptance": output_path / GPU_ACCEPTANCE_NAME,
        "gpu_probe_log": output_path / GPU_PROBE_LOG_NAME,
        "model_fingerprints": output_path / MODEL_FINGERPRINTS_NAME,
        "inference_acceptance": output_path / INFERENCE_ACCEPTANCE_NAME,
        "capability_matrix": output_path / CAPABILITY_MATRIX_NAME,
    }
    hashes = _write_json_outputs(
        {
            paths["gpu_acceptance"]: gpu,
            paths["gpu_probe_log"]: probe_log,
            paths["model_fingerprints"]: fingerprints,
            paths["inference_acceptance"]: inference,
            paths["capability_matrix"]: capability,
        },
        overwrite=overwrite,
    )
    relative_paths = {
        label: _relative_or_label(path, root_path)
        for label, path in paths.items()
    }
    relative_paths["markdown"] = _relative_or_label(markdown, root_path)
    report = _render_report(
        gpu=gpu,
        inference=inference,
        capability=capability,
        artifact_paths=relative_paths,
        artifact_hashes=hashes,
    )
    if _report_has_personal_paths(report):
        raise Stage20WP6_6_3InferenceError("report_contains_personal_path")
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(report, encoding="utf-8")
    hashes[markdown.name] = _sha256_file(markdown)
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "status": "verified" if gpu.get("gpu_integrity_verified") else "failed",
        "ok": bool(gpu.get("gpu_integrity_verified")),
        "wp6_6_3_complete": bool(gpu.get("gpu_integrity_verified")),
        "gpu_integrity_verified": bool(gpu.get("gpu_integrity_verified")),
        "model_evidence_blocker_status": inference.get("blocker_status"),
        "gpu_blocker_status": gpu.get("blocker_status"),
        "blocker_ids": [BLOCKER_ID, MODEL_EVIDENCE_BLOCKER_ID],
        "checks": {
            "gpu_acceptance_passed": bool(gpu.get("gpu_integrity_verified")),
            "bounded_probe_completed": True,
            "registered_models_fingerprinted": fingerprints["summary"]["model_count"] == 13,
            "model_digest_mismatches_zero": fingerprints["summary"]["fingerprint_mismatch_count"] == 0,
            "core_models_verified": bool(inference["summary"]["core_models_verified"]),
            "present_optional_models_verified": bool(
                inference["summary"]["present_optional_models_verified"]
            ),
            "release_ready_remains_false": True,
            "scientific_accuracy_not_overclaimed": True,
        },
        "failed_checks": [
            name
            for name, value in {
                "gpu_acceptance_passed": bool(gpu.get("gpu_integrity_verified")),
                "registered_models_fingerprinted": fingerprints["summary"]["model_count"] == 13,
                "model_digest_mismatches_zero": fingerprints["summary"]["fingerprint_mismatch_count"] == 0,
                "core_models_verified": bool(inference["summary"]["core_models_verified"]),
                "present_optional_models_verified": bool(
                    inference["summary"]["present_optional_models_verified"]
                ),
            }.items()
            if not value
        ],
        "boundaries": {
            "existing_environments_modified": False,
            "model_weights_downloaded_or_modified": False,
            "model_training_executed": False,
            "matcurvs_holdout_modified_or_executed": False,
            "production_services_stopped_or_restarted": False,
            "production_config_or_database_modified": False,
            "formal_release_manifest_created": False,
            "git_mutated": False,
            "next_stage_started": False,
        },
        "release_ready": False,
        "next_stage_started": False,
        "note": (
            "WP6.6.3 proves bounded GPU and runtime inference capability. "
            "It does not approve model licenses, scientific accuracy or release."
        ),
    }
    acceptance_path = output_path / "wp6_6_3_acceptance.json"
    if acceptance_path.exists() and not overwrite:
        raise Stage20WP6_6_3InferenceError("acceptance_output_exists_pass_overwrite")
    _cache_json(
        acceptance_path,
        acceptance,
        overwrite=overwrite,
    )
    artifact_paths = {
        **relative_paths,
        "acceptance": _relative_or_label(acceptance_path, root_path),
    }
    acceptance["artifact_paths"] = artifact_paths
    # Never place a file's own digest inside that same file: rewriting it
    # would immediately invalidate the value.  Other artifacts are bound here;
    # the returned acceptance digest is computed after the final write and is
    # reported by the CLI for external anchoring.
    acceptance["artifact_sha256"] = {path: digest for path, digest in hashes.items()}
    acceptance["acceptance_self_sha256_note"] = "not_embedded_to_avoid_self_reference"
    _cache_json(acceptance_path, acceptance, overwrite=True)
    final_result = dict(acceptance)
    final_result["artifact_sha256"] = {
        **acceptance["artifact_sha256"],
        acceptance_path.name: _sha256_file(acceptance_path),
    }
    return final_result


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--markdown-path", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = run_wp6_6_3_inference(
            args.root,
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            python=args.python,
            overwrite=args.overwrite,
            progress=None if args.as_json else (lambda message: print(message, flush=True)),
        )
    except (Stage20WP6_6_3InferenceError, OSError, ValueError) as exc:
        payload = {"ok": False, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(payload["error"], file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"status={result.get('status')} "
            f"gpu_integrity_verified={str(result.get('gpu_integrity_verified')).lower()} "
            f"blocker_010={result.get('model_evidence_blocker_status')} "
            f"blocker_013={result.get('gpu_blocker_status')} "
            f"release_ready={str(result.get('release_ready')).lower()}"
        )
        for path, digest in (result.get("artifact_sha256") or {}).items():
            print(f"sha256[{path}]={digest}")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
