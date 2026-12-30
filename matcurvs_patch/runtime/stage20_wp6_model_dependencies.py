"""Stage 20 WP6 model-asset and runtime-dependency audit.

WP6 is split into two read-only work packages:

* WP6.1 inventories registered model assets, fingerprints existing weights,
  binds available inference evidence, separates deterministic algorithms and
  interface-only services, and reports missing or unbundled assets.
* WP6.2 captures the Python/CUDA/GPU environment, parses dependency
  declarations, scans runtime imports, and records reproducibility boundaries
  for independent components such as PaddleOCR, Plottracer and llama-server.

The audit never downloads, trains, loads a model into the production services,
starts or stops a service, or modifies model, configuration, dataset and
requirements files. It can produce an audit-complete report while the release
remains blocked by licenses, external model paths and unpinned dependencies.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any


MANIFEST_REL = Path("deploy/model_assets.manifest.json")
LIVE_MODEL_EVIDENCE_REL = Path("data/reports/stage8/live_model_acceptance.json")
STAGE10_EVIDENCE_REL = Path("data/reports/stage10/stage10_material_model_acceptance.json")
STAGE12_BANDGAP_REL = Path("data/reports/stage12/bandgap_runtime_probe.json")
STAGE12_MLIP_REL = Path("data/reports/stage12/mlip_availability.json")
STAGE12_ACTIVE_LEARNING_REL = Path("data/reports/stage12/active_learning_contract.json")
STAGE12_STRUCTURE_REL = Path("data/reports/stage12/structure_runtime_probe.json")
STAGE19_MODEL_EXTENSION_REL = Path(
    "data/reports/stage19/stage19_model_extension_audit.json"
)
PADDLE_CACHE_REL = Path("data/cache/paddlex/official_models")
LOCAL_STACK_REL = Path("scripts/local_stack.sh")
CONFIG_RELS = (Path("config.json"), Path("config.example.json"))

REQUIREMENT_RELS = (
    Path("deploy/requirements-core.txt"),
    Path("deploy/requirements-api.txt"),
    Path("deploy/requirements-vision.txt"),
    Path("deploy/requirements-agent.txt"),
    Path("deploy/requirements-model-download.txt"),
    Path("deploy/requirements-dev.txt"),
)
BASE_REQUIREMENT_RELS = (
    Path("deploy/requirements-core.txt"),
    Path("deploy/requirements-api.txt"),
    Path("deploy/requirements-vision.txt"),
)
BASE_RUNTIME_ROOTS = (
    Path("agent"),
    Path("mcp_servers"),
    Path("matcurvs_patch"),
    Path("materials_data_service"),
    Path("model_services"),
)
BASE_RUNTIME_SCRIPTS = (
    Path("scripts/run_mcp_http.py"),
    Path("scripts/ocr_calibration_service.py"),
    Path("scripts/plottracer_service.py"),
)
OPTIONAL_RUNTIME_SCRIPTS = (Path("scripts"),)
RUNTIME_FILE_EXCLUSIONS = frozenset(
    {"__pycache__", ".ipynb_checkpoints", "tests", "test"}
)
DEPENDENCY_LOCK_NAMES = (
    "uv.lock",
    "poetry.lock",
    "pdm.lock",
    "Pipfile.lock",
    "requirements.lock",
    "requirements-lock.txt",
    "conda-lock.yml",
    "conda-lock.yaml",
)

DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_FINAL_OUTPUT_DIR_REL = Path("docs/release/stage20")
WP6_1_NAME = "wp6_1_model_asset_audit.json"
WP6_2_NAME = "wp6_2_runtime_dependency_audit.json"
ACCEPTANCE_NAME = "wp6_acceptance.json"
MODEL_INVENTORY_NAME = "model_asset_inventory.json"
RUNTIME_INVENTORY_NAME = "runtime_dependency_inventory.json"
MODEL_AUDIT_MARKDOWN_NAME = "MODEL_ASSET_AUDIT.md"
RUNTIME_AUDIT_MARKDOWN_NAME = "RUNTIME_DEPENDENCY_AUDIT.md"

WP6_1_SCHEMA = "mat-ai/stage20-wp6.1-model-asset-audit/v1"
WP6_2_SCHEMA = "mat-ai/stage20-wp6.2-runtime-dependency-audit/v1"
ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp6-acceptance/v1"
MODEL_INVENTORY_SCHEMA = "mat-ai/model-asset-inventory/v1"
RUNTIME_INVENTORY_SCHEMA = "mat-ai/runtime-dependency-inventory/v1"


ASSET_SPECS: dict[str, dict[str, Any]] = {
    "chat-qwen3-14b-q4-k-m": {
        "model_type": "chat_language_model",
        "task_category": "language_and_planning",
        "runtime_adapter": "llama-server OpenAI-compatible chat endpoint",
        "device_policy": "CUDA GPU when configured; CPU is possible with reduced throughput",
        "input_schema": {
            "messages": "OpenAI-style message array",
            "temperature": "number",
            "max_tokens": "integer",
            "tools": "optional OpenAI-style tool definitions",
        },
        "output_schema": {
            "content": "string",
            "reasoning_content": "optional string",
            "tool_calls": "optional array",
        },
        "schema_sources": [
            "agent/ollama.py",
            "config.example.json",
            "scripts/llama_server_manager.py",
        ],
        "required_packages": ["llama-server (external binary)"],
    },
    "vision-qwen3-vl-4b": {
        "model_type": "vision_language_model",
        "task_category": "panel_classification_curve_count_verification",
        "runtime_adapter": "Transformers auto-model with local files only",
        "device_policy": "CUDA when memory is available, explicit CPU fallback",
        "hardware_requirements": {
            "declared_vram_gib": 10.5,
            "hardware_note": "Declared by mcp_servers/matcurvs_tool.py vision_vram_requirement_gib.",
        },
        "input_schema": {
            "image": "RGB image or chart panel",
            "prompt": "string",
        },
        "output_schema": {
            "text": "string",
            "candidate": "curve count, panel class or visual verification text when parsed",
        },
        "schema_sources": ["mcp_servers/matcurvs_tool.py", "matcurvs_patch/runtime/vision_runtime.py"],
        "required_packages": ["torch", "transformers", "qwen-vl-utils", "accelerate"],
    },
    "vision-qwen2-5-vl-7b": {
        "model_type": "vision_language_model",
        "task_category": "primary_curve_count",
        "runtime_adapter": "Transformers auto-model with local files only",
        "device_policy": "CUDA when memory is available, explicit CPU fallback",
        "hardware_requirements": {
            "declared_vram_gib": 18.0,
            "hardware_note": "Declared by mcp_servers/matcurvs_tool.py vision_vram_requirement_gib.",
        },
        "input_schema": {
            "image": "RGB image or chart panel",
            "prompt": "string",
        },
        "output_schema": {
            "text": "string",
            "candidate": "curve count candidate or review text when parsed",
        },
        "schema_sources": ["mcp_servers/matcurvs_tool.py", "matcurvs_patch/runtime/vision_runtime.py"],
        "required_packages": ["torch", "transformers", "qwen-vl-utils", "accelerate"],
    },
    "rag-qwen3-embedding-0-6b": {
        "model_type": "text_embedding_model",
        "task_category": "local_literature_semantic_retrieval",
        "runtime_adapter": "Transformers auto-model sentence embedding",
        "device_policy": "CUDA when available, explicit CPU fallback",
        "input_schema": {"texts": "array of strings", "is_query": "boolean"},
        "output_schema": {"embeddings": "float32 matrix"},
        "schema_sources": ["agent/semantic_retrieval.py"],
        "required_packages": ["torch", "transformers", "accelerate"],
    },
    "rag-bge-reranker-v2-m3": {
        "model_type": "text_reranker",
        "task_category": "local_literature_reranking",
        "runtime_adapter": "Transformers sequence-classification reranker",
        "device_policy": "CUDA when available, explicit CPU fallback",
        "input_schema": {"query": "string", "passages": "array of strings"},
        "output_schema": {"scores": "array of floats"},
        "schema_sources": ["agent/semantic_retrieval.py"],
        "required_packages": ["torch", "transformers", "accelerate"],
    },
    "matcurvs-axis-yolo": {
        "model_type": "object_detector",
        "task_category": "axis_and_plot_box_detection",
        "runtime_adapter": "Ultralytics YOLO",
        "device_policy": "CPU is verified; CUDA may be selected by the caller",
        "hardware_requirements": {"cpu_supported": True, "accelerator_optional": True},
        "input_schema": {"image": "chart image"},
        "output_schema": {
            "detections": "axis/plot-box candidates with bounding boxes, class and confidence"
        },
        "schema_sources": ["matcurvs_patch/runtime/model_runtime.py", "matcurvs_patch/plottracer_adapter.py"],
        "required_packages": ["torch", "ultralytics"],
    },
    "matcurvs-legend-yolo": {
        "model_type": "object_detector",
        "task_category": "legend_region_detection",
        "runtime_adapter": "Ultralytics YOLO",
        "device_policy": "CPU is verified; CUDA may be selected by the caller",
        "hardware_requirements": {"cpu_supported": True, "accelerator_optional": True},
        "input_schema": {"image": "chart image"},
        "output_schema": {
            "detections": "legend candidates with bounding boxes, class and confidence"
        },
        "schema_sources": ["matcurvs_patch/runtime/model_runtime.py", "mcp_servers/matcurvs_tool.py"],
        "required_packages": ["torch", "ultralytics"],
    },
    "project-foreground-hybrid": {
        "model_type": "segmentation_checkpoint",
        "task_category": "curve_ink_foreground_segmentation",
        "runtime_adapter": "Mask2Former-style PyTorch checkpoint through MatDeplot model code",
        "device_policy": "CUDA when at least 5.0 GiB is free; CPU fallback",
        "hardware_requirements": {
            "minimum_free_vram_gib_for_cuda": 5.0,
            "image_size": 640,
            "cpu_supported": True,
        },
        "input_schema": {"plot_crop_rgb": "RGB image resized to 640 x 640"},
        "output_schema": {
            "foreground_probability": "2-D probability map or binary mask after thresholding"
        },
        "schema_sources": ["matcurvs_patch/foreground_engine.py"],
        "required_packages": ["torch", "segmentation-models-pytorch", "matdeplot"],
    },
    "project-instance-router": {
        "model_type": "instance_embedding_checkpoint",
        "task_category": "curve_instance_candidate_routing",
        "runtime_adapter": "PyTorch embedding and centerline checkpoint through MatDeplot model code",
        "device_policy": "PyTorch CPU/GPU; router enablement is configuration-controlled",
        "input_schema": {
            "plot_crop_rgb": "RGB chart crop",
            "candidate_count": "integer when available",
        },
        "output_schema": {
            "mask_logits": "foreground/query mask logits",
            "centerline_logits": "optional centerline logits",
            "embeddings": "normalized pixel embeddings",
            "router": "candidate selection and score-margin metadata when enabled",
        },
        "schema_sources": ["matcurvs_patch/embedding_model.py", "mcp_servers/matcurvs_tool.py"],
        "required_packages": ["torch", "matdeplot"],
    },
    "evidence-fusion-ranker-v3": {
        "model_type": "linear_json_model",
        "task_category": "candidate_evidence_ranking",
        "runtime_adapter": "Declarative JSON linear scorer",
        "device_policy": "CPU deterministic arithmetic",
        "input_schema": {
            "features": "coverage, span, gap, legend-conflict and extraction evidence features"
        },
        "output_schema": {"score": "normalized candidate quality score"},
        "schema_sources": ["matcurvs_patch/evidence_ranker.py"],
        "required_packages": ["python-stdlib"],
    },
    "curve-connection-scorer-v1": {
        "model_type": "linear_json_model",
        "task_category": "trajectory_connection_scoring",
        "runtime_adapter": "Declarative JSON linear scorer",
        "device_policy": "CPU deterministic arithmetic",
        "input_schema": {
            "features": "gap, direction, curvature, color, width and overlap features for a pair"
        },
        "output_schema": {"score": "0-1 continuation score"},
        "schema_sources": ["mcp_servers/curve_tracking_utils.py"],
        "required_packages": ["python-stdlib"],
    },
    "band-gap-rf-model": {
        "model_type": "tabular_regressor",
        "task_category": "composition_band_gap_prediction",
        "runtime_adapter": "scikit-learn RandomForestRegressor",
        "device_policy": "CPU",
        "input_schema": {"formula": "chemical formula string parsed into composition features"},
        "output_schema": {
            "band_gap": "float in eV",
            "uncertainty": "unavailable; no calibrated interval",
        },
        "schema_sources": ["mcp_servers/property.py", "model_services/bandgap.py"],
        "required_packages": ["scikit-learn", "numpy", "pandas"],
    },
    "band-gap-rf-metadata": {
        "model_type": "model_metadata",
        "task_category": "bandgap_model_metadata",
        "runtime_adapter": "JSON metadata",
        "device_policy": "CPU",
        "input_schema": {"path": "local metadata JSON"},
        "output_schema": {
            "model": "string",
            "unit": "eV",
            "test_r2": "float",
            "test_mae": "float",
            "n_samples": "integer",
            "source": "provenance string",
        },
        "schema_sources": ["model_services/bandgap.py"],
        "required_packages": ["python-stdlib"],
    },
}


MODULE_TO_DISTRIBUTION = {
    "PIL": "Pillow",
    "anyio": "anyio",
    "ase": "ase",
    "cv2": "opencv-python-headless",
    "fastapi": "fastapi",
    "httpx": "httpx",
    "httpx2": "httpx2",
    "huggingface_hub": "huggingface-hub",
    "jarvis": "jarvis-tools",
    "joblib": "joblib",
    "jsonschema": "jsonschema",
    "matdeplot": "matdeplot",
    "matplotlib": "matplotlib",
    "mcp": "mcp",
    "mp_api": "mp-api",
    "numpy": "numpy",
    "openpyxl": "openpyxl",
    "paddleocr": "paddleocr",
    "pandas": "pandas",
    "pint": "pint",
    "plottracer": "plottracer",
    "polars": "polars",
    "pyarrow": "pyarrow",
    "pydantic": "pydantic",
    "pymatgen": "pymatgen",
    "pymupdf": "PyMuPDF",
    "pypdf": "pypdf",
    "qwen_vl_utils": "qwen-vl-utils",
    "rapidocr": "rapidocr",
    "requests": "requests",
    "scipy": "scipy",
    "segmentation_models_pytorch": "segmentation-models-pytorch",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "smact": "smact",
    "starlette": "starlette",
    "torch": "torch",
    "transformers": "transformers",
    "ultralytics": "ultralytics",
    "uvicorn": "uvicorn",
}

TRANSITIVE_DIRECT_IMPORT_PARENTS = {
    "starlette": "fastapi",
    "anyio": "fastapi/mcp",
}

IMPLICIT_RUNTIME_LINKS = (
    {
        "package": "accelerate",
        "reason": "TransformersAutoModelAdapter uses device_map='auto'",
        "source": "matcurvs_patch/runtime/model_runtime.py",
    },
)

LOCAL_SOURCE_IMPORTS = frozenset({"matdeplot"})
LOCAL_PROJECT_IMPORTS = frozenset(
    {
        "agent",
        "mcp_servers",
        "matcurvs_patch",
        "materials_data_service",
        "model_services",
        "scripts",
    }
)


class Stage20WP6Error(RuntimeError):
    """Raised when WP6 cannot safely inspect or write its audit outputs."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(path, _json_text(payload))


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _safe_resolve_input(root: Path, relative: Path) -> Path | None:
    """Resolve a relative input without allowing traversal outside the project."""
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    return candidate


def _resolve_output_path(root: Path, value: str | Path) -> Path:
    raw = Path(value).expanduser()
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise Stage20WP6Error("output_outside_project_root") from exc
    return resolved


def _resolve_output_layout(
    root: Path,
    *,
    output_dir: str | Path | None = None,
    final_output_dir: str | Path | None = None,
) -> dict[str, Path]:
    detail_dir = _resolve_output_path(root, output_dir or DEFAULT_OUTPUT_DIR_REL)
    final_dir = _resolve_output_path(root, final_output_dir or DEFAULT_FINAL_OUTPUT_DIR_REL)
    return {
        "wp6_1": detail_dir / WP6_1_NAME,
        "wp6_2": detail_dir / WP6_2_NAME,
        "acceptance": detail_dir / ACCEPTANCE_NAME,
        "model_inventory": final_dir / MODEL_INVENTORY_NAME,
        "runtime_inventory": final_dir / RUNTIME_INVENTORY_NAME,
        "model_markdown": final_dir / MODEL_AUDIT_MARKDOWN_NAME,
        "runtime_markdown": final_dir / RUNTIME_AUDIT_MARKDOWN_NAME,
    }


def _project_relative(root: Path, path: Path) -> str | None:
    try:
        return path.resolve().relative_to(root).as_posix()
    except (OSError, ValueError):
        return None


def _file_evidence(root: Path, relative: Path) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        return {
            "path": relative.as_posix(),
            "exists": False,
            "bytes": None,
            "sha256": None,
        }
    return {
        "path": relative.as_posix(),
        "exists": True,
        "bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
    }


def _artifact_record(root: Path, path: Path) -> dict[str, str]:
    return {
        "path": path.resolve().relative_to(root).as_posix(),
        "sha256": _sha256_file(path),
    }


def _dedupe(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _canonical_package(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name).strip()).lower()


def _symlink_components(root: Path, relative: Path) -> list[str]:
    components: list[str] = []
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            components.append(current.relative_to(root).as_posix())
    return components


def _inventory_digest(path: Path) -> tuple[str, int, int]:
    digest = hashlib.sha256()
    count = 0
    total = 0
    for item in sorted(path.rglob("*"), key=lambda value: value.relative_to(path).as_posix()):
        if not item.is_file():
            continue
        relative = item.relative_to(path).as_posix()
        size = int(item.stat().st_size)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        count += 1
        total += size
    return digest.hexdigest(), count, total


def _fingerprint_directory(path: Path, *, hash_content: bool) -> dict[str, Any]:
    if not hash_content:
        digest, count, total = _inventory_digest(path)
        return {
            "scope": "directory_inventory_only",
            "sha256": None,
            "inventory_digest": digest,
            "file_count": count,
            "bytes": total,
            "files": [],
        }

    digest = hashlib.sha256()
    count = 0
    total = 0
    files: list[dict[str, Any]] = []
    for item in sorted(path.rglob("*"), key=lambda value: value.relative_to(path).as_posix()):
        if not item.is_file():
            continue
        relative = item.relative_to(path).as_posix()
        size = int(item.stat().st_size)
        file_sha256 = _sha256_file(item)
        digest.update(b"file\0")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        digest.update(file_sha256.encode("ascii"))
        digest.update(b"\n")
        files.append({"path": relative, "bytes": size, "sha256": file_sha256})
        count += 1
        total += size
    return {
        "scope": "directory_tree_sha256",
        "sha256": digest.hexdigest(),
        "inventory_digest": None,
        "file_count": count,
        "bytes": total,
        "files": files,
    }


def _file_stat_signature(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "bytes": None, "mtime_ns": None}
    stat = path.stat()
    if path.is_dir():
        return {
            "exists": True,
            "kind": "directory",
            "bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return {
        "exists": True,
        "kind": "file",
        "bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _manifest_state_snapshot(root: Path, assets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for raw in assets:
        if not isinstance(raw, Mapping):
            continue
        model_id = str(raw.get("id") or "")
        paths = raw.get("paths") if isinstance(raw.get("paths"), list) else []
        snapshot[model_id] = [
            {
                "declared_path": str(relative),
                "state": _file_stat_signature(root / str(relative)),
            }
            for relative in paths
        ]
    return snapshot


def _source_snapshot(root: Path) -> dict[str, str | None]:
    paths = [
        MANIFEST_REL,
        *REQUIREMENT_RELS,
        *CONFIG_RELS,
        LIVE_MODEL_EVIDENCE_REL,
        STAGE10_EVIDENCE_REL,
        STAGE12_BANDGAP_REL,
        STAGE12_MLIP_REL,
        STAGE12_ACTIVE_LEARNING_REL,
        STAGE12_STRUCTURE_REL,
        STAGE19_MODEL_EXTENSION_REL,
    ]
    return {
        relative.as_posix(): (
            _sha256_file(root / relative) if (root / relative).is_file() else None
        )
        for relative in paths
    }


def _sanitized_path(root: Path, value: str | Path | None) -> dict[str, Any]:
    if not value:
        return {"configured": False}
    raw = Path(str(value)).expanduser()
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    project_relative = _project_relative(root, candidate)
    if project_relative is not None:
        return {
            "configured": True,
            "scope": "project",
            "path": project_relative,
            "exists": candidate.exists(),
        }
    return {
        "configured": True,
        "scope": "external",
        "basename": candidate.name,
        "parent_name": candidate.parent.name,
        "exists": candidate.exists(),
    }


def _asset_class(asset: Mapping[str, Any]) -> str:
    model_id = str(asset.get("id") or "")
    source = asset.get("source") if isinstance(asset.get("source"), Mapping) else {}
    kind = str(source.get("kind") or "")
    if model_id.endswith("-metadata"):
        return "model_metadata_artifact"
    if kind == "project-adapted-upstream-checkpoint":
        return "project_adapted_upstream_checkpoint"
    if kind == "project-trained-checkpoint":
        return "project_trained_checkpoint"
    if kind == "project-trained-json-model":
        return "project_trained_json_model"
    if kind == "project-trained-model-artifact":
        return "project_trained_artifact"
    if kind == "huggingface-model":
        return "public_upstream_model"
    return "model_asset"


def _distribution_version(distribution: str | None) -> str | None:
    if not distribution:
        return None
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _installed_package_version(module: str) -> str | None:
    distribution = MODULE_TO_DISTRIBUTION.get(module, module.replace("_", "-"))
    version = _distribution_version(distribution)
    if version is not None:
        return version
    if module == "pymupdf":
        return _distribution_version("PyMuPDF")
    if module == "cv2":
        return _distribution_version("opencv-python-headless") or _distribution_version("opencv-python")
    return None


def _nvidia_smi() -> list[dict[str, Any]]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return []
    command = [
        executable,
        "--query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    devices: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            memory_total = int(float(parts[3]))
            memory_free = int(float(parts[4]))
        except ValueError:
            memory_total = None
            memory_free = None
        devices.append(
            {
                "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                "name": parts[1],
                "driver_version": parts[2],
                "memory_total_mib": memory_total,
                "memory_free_mib": memory_free,
                "compute_capability": parts[5],
            }
        )
    return devices


def _torch_snapshot() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {
            "installed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "cuda_available": False,
            "cuda_version": None,
            "device_count": 0,
        }
    cuda_available = False
    device_count = 0
    gpu_names: list[str] = []
    try:
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_count = int(torch.cuda.device_count())
            gpu_names = [str(torch.cuda.get_device_name(index)) for index in range(device_count)]
    except Exception:
        cuda_available = False
    return {
        "installed": True,
        "version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": cuda_available,
        "device_count": device_count,
        "gpu_names": gpu_names,
        "cudnn_version": (
            int(torch.backends.cudnn.version())
            if getattr(torch.backends, "cudnn", None)
            and torch.backends.cudnn.version() is not None
            else None
        ),
    }


def _os_release() -> dict[str, str]:
    path = Path("/etc/os-release")
    values: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key] = value.strip().strip('"')
    return {
        "name": values.get("PRETTY_NAME") or platform.platform(),
        "version_id": values.get("VERSION_ID"),
        "id": values.get("ID"),
    }


def _python_environment_snapshot(root: Path) -> dict[str, Any]:
    executable = Path(sys.executable).resolve()
    executable_relative = _project_relative(root, executable)
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_compiler": platform.python_compiler(),
        "python_executable_scope": "project" if executable_relative else "external",
        "python_executable_name": executable.name,
        "python_executable_inside_project": executable_relative is not None,
        "python_prefix_inside_project": _project_relative(root, Path(sys.prefix).resolve()) is not None,
        "pip_version": _distribution_version("pip"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "libc": "-".join(item for item in platform.libc_ver() if item) or None,
        "os": _os_release(),
    }


def _resolve_runtime_source(root: Path) -> dict[str, Any]:
    candidates = (
        root / "matcurvs_repo" / "src",
        root / "matcurvs_repo",
        root.parent / "matcurvs" / "src",
        root.parent / "matcurvs",
    )
    selected: Path | None = None
    for candidate in candidates:
        if candidate.is_dir():
            selected = candidate.resolve()
            break
    if selected is None:
        return {
            "available": False,
            "scope": None,
            "path": None,
            "git_commit": None,
            "git_dirty": None,
            "git_dirty_file_count": None,
        }
    project_relative = _project_relative(root, selected)
    scope = "project" if project_relative is not None else "external"
    source_display = project_relative if project_relative is not None else selected.name
    revision: str | None = None
    dirty_count: int | None = None
    try:
        completed = subprocess.run(
            ["git", "-C", str(selected), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if completed.returncode == 0:
            revision = completed.stdout.strip() or None
        status = subprocess.run(
            ["git", "-C", str(selected), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if status.returncode == 0:
            dirty_count = len([line for line in status.stdout.splitlines() if line.strip()])
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "available": True,
        "scope": scope,
        "path": source_display,
        "git_commit": revision,
        "git_dirty": bool(dirty_count) if dirty_count is not None else None,
        "git_dirty_file_count": dirty_count,
    }


def _external_component_environment(
    root: Path,
    config: Mapping[str, Any],
    *,
    configured_python: str | Path | None,
    distributions: Sequence[str],
) -> dict[str, Any]:
    sanitized = _sanitized_path(root, configured_python)
    if not configured_python:
        return {
            "path": sanitized,
            "python_version": None,
            "packages": {},
            "available": False,
        }
    python_path = Path(str(configured_python)).expanduser()
    if not python_path.is_absolute():
        python_path = (root / python_path).resolve()
    if not python_path.is_file():
        return {
            "path": sanitized,
            "python_version": None,
            "packages": {},
            "available": False,
        }
    program = (
        "import json,platform,importlib.metadata as m\n"
        f"names={list(distributions)!r}\n"
        "out={'python_version':platform.python_version(),'packages':{}}\n"
        "for n in names:\n"
        " try: out['packages'][n]=m.version(n)\n"
        " except m.PackageNotFoundError: out['packages'][n]=None\n"
        "print(json.dumps(out))\n"
    )
    try:
        completed = subprocess.run(
            [str(python_path), "-c", program],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        payload = json.loads(completed.stdout) if completed.returncode == 0 else {}
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        payload = {}
    return {
        "path": sanitized,
        "python_version": payload.get("python_version"),
        "packages": payload.get("packages") if isinstance(payload.get("packages"), dict) else {},
        "available": bool(payload),
    }


def _llama_server_component(root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    configured = None
    llama_cfg = config.get("llama_server") if isinstance(config, Mapping) else None
    if isinstance(llama_cfg, Mapping):
        configured = llama_cfg.get("bin")
    candidates: list[Path] = []
    if configured:
        candidate = Path(str(configured)).expanduser()
        candidates.append(candidate if candidate.is_absolute() else root / candidate)
    discovered = shutil.which("llama-server")
    if discovered:
        candidates.append(Path(discovered))
    selected: Path | None = None
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            selected = candidate.resolve()
            break
    if selected is None:
        return {
            "available": False,
            "configured_path": _sanitized_path(root, configured),
            "version_text": None,
            "binary_scope": None,
        }
    version_text = None
    try:
        completed = subprocess.run(
            [str(selected), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        lines = [line.strip() for line in (completed.stdout + "\n" + completed.stderr).splitlines()]
        version_text = next((line for line in lines if line), None)
    except (OSError, subprocess.SubprocessError):
        pass
    project_relative = _project_relative(root, selected)
    return {
        "available": True,
        "configured_path": _sanitized_path(root, configured),
        "binary_scope": "project" if project_relative else "external",
        "binary_name": selected.name,
        "version_text": version_text,
        "ollama_available": shutil.which("ollama") is not None,
    }


def _safe_config_snapshot(root: Path) -> dict[str, Any]:
    config, error = _read_json(root / "config.json")
    if not isinstance(config, Mapping):
        config, error = _read_json(root / "config.example.json")
    if not isinstance(config, Mapping):
        return {"available": False, "error": error or "config_missing", "values": {}}
    llama_cfg = config.get("llama_server") if isinstance(config.get("llama_server"), Mapping) else {}
    matcurvs_cfg = config.get("matcurvs") if isinstance(config.get("matcurvs"), Mapping) else {}
    retrieval_cfg = config.get("retrieval") if isinstance(config.get("retrieval"), Mapping) else {}
    return {
        "available": True,
        "error": None,
        "values": {
            "llama_backend": (
                config.get("ollama", {}).get("backend")
                if isinstance(config.get("ollama"), Mapping)
                else None
            ),
            "llama_gpu_layers": llama_cfg.get("gpu_layers"),
            "llama_context_size": llama_cfg.get("context_size"),
            "instance_router_enabled": matcurvs_cfg.get("instance_router_enabled"),
            "foreground_threshold": matcurvs_cfg.get("foreground_threshold"),
            "use_plottracer": matcurvs_cfg.get("use_plottracer"),
            "count_primary_model": matcurvs_cfg.get("count_primary_model"),
            "count_verifier_model": matcurvs_cfg.get("count_verifier_model"),
            "use_dense_retrieval": retrieval_cfg.get("use_dense"),
            "use_reranker": retrieval_cfg.get("use_reranker"),
        },
    }


def _load_raw_effective_config(root: Path) -> Mapping[str, Any]:
    for relative in CONFIG_RELS:
        payload, _ = _read_json(root / relative)
        if isinstance(payload, Mapping):
            return payload
    return {}


def _asset_dependency_versions(
    asset_id: str,
    *,
    torch_snapshot: Mapping[str, Any],
    llama_server: Mapping[str, Any],
    matcurvs_source: Mapping[str, Any],
) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    if asset_id == "chat-qwen3-14b-q4-k-m":
        packages["llama-server"] = llama_server.get("version_text")
    elif asset_id in {"vision-qwen3-vl-4b", "vision-qwen2-5-vl-7b"}:
        packages.update(
            {
                "torch": torch_snapshot.get("version"),
                "transformers": _distribution_version("transformers"),
                "qwen-vl-utils": _distribution_version("qwen-vl-utils"),
                "accelerate": _distribution_version("accelerate"),
                "safetensors": _distribution_version("safetensors"),
            }
        )
    elif asset_id in {"rag-qwen3-embedding-0-6b", "rag-bge-reranker-v2-m3"}:
        packages.update(
            {
                "torch": torch_snapshot.get("version"),
                "transformers": _distribution_version("transformers"),
                "accelerate": _distribution_version("accelerate"),
            }
        )
    elif asset_id in {"matcurvs-axis-yolo", "matcurvs-legend-yolo"}:
        packages.update(
            {
                "torch": torch_snapshot.get("version"),
                "ultralytics": _distribution_version("ultralytics"),
            }
        )
    elif asset_id == "project-foreground-hybrid":
        packages.update(
            {
                "torch": torch_snapshot.get("version"),
                "segmentation-models-pytorch": _distribution_version(
                    "segmentation-models-pytorch"
                ),
                "matdeplot_commit": matcurvs_source.get("git_commit"),
            }
        )
    elif asset_id == "project-instance-router":
        packages.update(
            {
                "torch": torch_snapshot.get("version"),
                "matdeplot_commit": matcurvs_source.get("git_commit"),
            }
        )
    elif asset_id in {"evidence-fusion-ranker-v3", "curve-connection-scorer-v1"}:
        packages["python"] = platform.python_version()
    elif asset_id in {"band-gap-rf-model", "band-gap-rf-metadata"}:
        packages.update(
            {
                "scikit-learn": _distribution_version("scikit-learn"),
                "numpy": _distribution_version("numpy"),
                "pandas": _distribution_version("pandas"),
            }
        )
    return packages


def _inference_evidence_for_asset(
    asset_id: str,
    *,
    stage8_models: Mapping[str, Mapping[str, Any]],
    stage10_report: Mapping[str, Any] | None,
    stage19_report: Mapping[str, Any] | None,
    computed_sha256: str | None,
    evidence_hashes: Mapping[str, str | None],
) -> dict[str, Any]:
    entry = stage8_models.get(asset_id)
    evidence: dict[str, Any] = {
        "available": False,
        "runtime_verified": False,
        "source": None,
        "source_sha256": None,
        "status": None,
        "inference_ok": False,
        "operation": None,
        "device": None,
        "binding": "none",
        "content_digest_bound_in_evidence": False,
        "release_bound": False,
        "current_runtime_reprobed_in_wp6": False,
    }
    if entry:
        reported_sha = entry.get("model_sha256") or entry.get("actual_sha256")
        if isinstance(reported_sha, str):
            reported_sha = reported_sha.lower()
        expected_sha = entry.get("expected_sha256")
        if isinstance(expected_sha, str):
            expected_sha = expected_sha.lower()
        if reported_sha and computed_sha256 and reported_sha == computed_sha256:
            binding = "reported_content_digest_matches_current_asset"
            content_bound = True
        elif expected_sha and computed_sha256 and expected_sha == computed_sha256:
            binding = "expected_digest_matches_current_asset_not_rehashed_in_report"
            content_bound = False
        else:
            binding = "historical_path_evidence_only"
            content_bound = False
        evidence.update(
            {
                "available": True,
                "runtime_verified": bool(
                    entry.get("status") == "verified" and entry.get("inference_ok") is True
                ),
                "source": LIVE_MODEL_EVIDENCE_REL.as_posix(),
                "source_sha256": evidence_hashes.get(LIVE_MODEL_EVIDENCE_REL.as_posix()),
                "status": entry.get("status"),
                "inference_ok": bool(entry.get("inference_ok")),
                "operation": entry.get("operation"),
                "device": entry.get("device"),
                "reported_model_sha256": reported_sha or None,
                "historical_expected_sha256": expected_sha or None,
                "binding": binding,
                "content_digest_bound_in_evidence": content_bound,
            }
        )

    if asset_id == "band-gap-rf-model" and isinstance(stage19_report, Mapping):
        probe = stage19_report.get("bandgap_probe")
        if isinstance(probe, Mapping):
            reported = str(probe.get("model_sha256") or "").lower() or None
            matched = bool(reported and computed_sha256 and reported == computed_sha256)
            evidence.update(
                {
                    "available": bool(evidence.get("available")) or probe.get("status") == "verified",
                    "runtime_verified": bool(
                        probe.get("status") == "verified" and probe.get("prediction") is not None
                    ),
                    "source": evidence.get("source") or STAGE19_MODEL_EXTENSION_REL.as_posix(),
                    "source_sha256": evidence.get("source_sha256")
                    or evidence_hashes.get(STAGE19_MODEL_EXTENSION_REL.as_posix()),
                    "status": probe.get("status"),
                    "inference_ok": probe.get("prediction") is not None,
                    "operation": "composition_random_forest_prediction",
                    "reported_model_sha256": reported,
                    "prediction": probe.get("prediction"),
                    "binding": (
                        "reported_content_digest_matches_current_asset"
                        if matched
                        else "digest_mismatch_or_unavailable"
                    ),
                    "content_digest_bound_in_evidence": matched,
                }
            )
    if asset_id == "band-gap-rf-model" and isinstance(stage10_report, Mapping):
        evaluation = stage10_report.get("independent_evaluation")
        if isinstance(evaluation, Mapping):
            model = evaluation.get("model") if isinstance(evaluation.get("model"), Mapping) else {}
            reported = str(model.get("sha256") or "").lower() or None
            matched = bool(reported and computed_sha256 and reported == computed_sha256)
            evidence["evaluation"] = {
                "source": STAGE10_EVIDENCE_REL.as_posix(),
                "source_sha256": evidence_hashes.get(STAGE10_EVIDENCE_REL.as_posix()),
                "status": evaluation.get("status"),
                "n_samples": (evaluation.get("dataset") or {}).get("expanded_count")
                if isinstance(evaluation.get("dataset"), Mapping)
                else None,
                "metrics": evaluation.get("metrics"),
                "uncertainty_status": evaluation.get("uncertainty_status"),
                "license_status": evaluation.get("license_status"),
                "content_digest_matches_current_asset": matched,
            }
    return evidence


def _runtime_configuration_for_asset(
    asset_id: str,
    *,
    spec: Mapping[str, Any],
    config_snapshot: Mapping[str, Any],
    manifest_asset: Mapping[str, Any],
) -> dict[str, Any]:
    values = config_snapshot.get("values") if isinstance(config_snapshot.get("values"), Mapping) else {}
    runtime = manifest_asset.get("runtime")
    config: dict[str, Any] = {
        "manifest_runtime": runtime,
        "runtime_adapter": spec.get("runtime_adapter"),
        "device_policy": spec.get("device_policy"),
        "hardware_requirements": dict(spec.get("hardware_requirements") or {}),
        "live_config_available": bool(config_snapshot.get("available")),
    }
    if asset_id == "chat-qwen3-14b-q4-k-m":
        config["live_values"] = {
            "backend": values.get("llama_backend"),
            "gpu_layers": values.get("llama_gpu_layers"),
            "context_size": values.get("llama_context_size"),
        }
    elif asset_id == "project-instance-router":
        config["live_values"] = {
            "instance_router_enabled": values.get("instance_router_enabled")
        }
    elif asset_id == "project-foreground-hybrid":
        config["live_values"] = {"foreground_threshold": values.get("foreground_threshold")}
    elif asset_id in {"vision-qwen3-vl-4b", "vision-qwen2-5-vl-7b"}:
        config["live_values"] = {
            "count_primary_model": values.get("count_primary_model"),
            "count_verifier_model": values.get("count_verifier_model"),
        }
    elif asset_id in {"rag-qwen3-embedding-0-6b", "rag-bge-reranker-v2-m3"}:
        config["live_values"] = {
            "use_dense_retrieval": values.get("use_dense_retrieval"),
            "use_reranker": values.get("use_reranker"),
        }
    return config


def _resolve_asset_paths(root: Path, raw_asset: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    raw_paths = raw_asset.get("paths") if isinstance(raw_asset.get("paths"), list) else []
    checked: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    for index, raw_relative in enumerate(raw_paths):
        relative_text = str(raw_relative)
        relative = Path(relative_text)
        unsafe = relative.is_absolute() or ".." in relative.parts
        candidate = root / relative
        exists = False if unsafe else candidate.exists()
        resolved = candidate.resolve() if not unsafe else None
        inside = bool(resolved is not None and _project_relative(root, resolved) is not None)
        symlinks = [] if unsafe else _symlink_components(root, relative)
        kind = None
        if exists and resolved is not None:
            kind = "directory" if resolved.is_dir() else "file" if resolved.is_file() else "other"
        record = {
            "declared_path": relative_text,
            "safe_project_relative_path": not unsafe,
            "exists": exists,
            "kind": kind,
            "is_symlink": bool(symlinks),
            "symlink_components": symlinks,
            "resolved_inside_project": inside if exists else False,
        }
        checked.append(record)
        if selected is None and exists and kind in {"file", "directory"}:
            selected = {
                **record,
                "absolute_path": resolved,
                "declared_index": index,
            }
    return checked, selected


def _paddle_runtime_cache_inventory(root: Path, *, hash_content: bool) -> list[dict[str, Any]]:
    cache_root = root / PADDLE_CACHE_REL
    if not cache_root.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for directory in sorted(path for path in cache_root.iterdir() if path.is_dir()):
        weight_path = directory / "inference.pdiparams"
        if not weight_path.is_file():
            continue
        tree = _fingerprint_directory(directory, hash_content=hash_content)
        weight_sha256 = _sha256_file(weight_path) if hash_content else None
        model_id = "paddleocr-" + re.sub(r"[^a-z0-9]+", "-", directory.name.lower()).strip("-")
        blockers = [
            f"{model_id}:runtime_cache_asset_not_registered_in_manifest",
            f"{model_id}:license_not_recorded_for_runtime_cache_asset",
        ]
        if weight_sha256 is None:
            blockers.append(f"{model_id}:content_fingerprint_not_computed")
        items.append(
            {
                "model_id": model_id,
                "role": "PaddleOCR coordinate-axis OCR service model cache",
                "asset_class": "external_component_cached_model",
                "model_type": "ocr_model_cache",
                "model_version": f"sha256:{weight_sha256}" if weight_sha256 else None,
                "version_source": "weight_sha256" if weight_sha256 else "unavailable",
                "weight_path": (
                    weight_path.relative_to(root).as_posix()
                ),
                "bytes": int(weight_path.stat().st_size),
                "weight_sha256": weight_sha256,
                "directory_tree_sha256": tree.get("sha256"),
                "directory_file_count": tree.get("file_count"),
                "fingerprint_scope": tree.get("scope"),
                "model_registry": {
                    "registered": False,
                    "manifest": None,
                    "registration_status": "unmanaged_runtime_cache",
                },
                "runtime_configuration": {
                    "runtime_adapter": "PaddleOCR PP-OCRv5/PaddleX cached models",
                    "independent_environment": True,
                },
                "input_schema": {"image": "axis-region chart image"},
                "output_schema": {"items": "text, bounding box and OCR confidence"},
                "license": {
                    "declared_spdx": None,
                    "review_status": "not_recorded_in_project_manifest",
                    "verified": False,
                },
                "inference_evidence": {
                    "available": False,
                    "current_runtime_reprobed_in_wp6": False,
                    "binding": "none",
                },
                "verification_status": (
                    "fingerprinted_unregistered_runtime_cache"
                    if weight_sha256
                    else "fingerprint_not_computed"
                ),
                "release_blockers": blockers,
            }
        )
    return items


def audit_wp6_model_assets(
    project_root: str | Path,
    *,
    hash_content: bool = True,
) -> dict[str, Any]:
    """Audit model assets without loading or changing any weight file."""
    root = Path(project_root).expanduser().resolve()
    manifest_path = root / MANIFEST_REL
    manifest, manifest_error = _read_json(manifest_path)
    if manifest_error or not isinstance(manifest, Mapping):
        raise Stage20WP6Error(
            f"model_asset_manifest_unreadable:{manifest_error or 'invalid_payload'}"
        )
    raw_assets = manifest.get("assets")
    if not isinstance(raw_assets, list):
        raise Stage20WP6Error("model_asset_manifest_assets_missing")

    snapshot_before = _manifest_state_snapshot(root, raw_assets)
    source_before = _source_snapshot(root)
    config_snapshot = _safe_config_snapshot(root)
    torch_snapshot = _torch_snapshot()
    matcurvs_source = _resolve_runtime_source(root)
    llama_server = _llama_server_component(root, _load_raw_effective_config(root))

    evidence_reports: dict[Path, Any] = {}
    for relative in (
        LIVE_MODEL_EVIDENCE_REL,
        STAGE10_EVIDENCE_REL,
        STAGE12_BANDGAP_REL,
        STAGE12_MLIP_REL,
        STAGE12_ACTIVE_LEARNING_REL,
        STAGE12_STRUCTURE_REL,
        STAGE19_MODEL_EXTENSION_REL,
    ):
        payload, _ = _read_json(root / relative)
        evidence_reports[relative] = payload
    evidence_hashes = {
        relative.as_posix(): (
            _sha256_file(root / relative) if (root / relative).is_file() else None
        )
        for relative in evidence_reports
    }

    live_report = evidence_reports.get(LIVE_MODEL_EVIDENCE_REL)
    stage8_models: dict[str, dict[str, Any]] = {}
    if isinstance(live_report, Mapping) and isinstance(live_report.get("models"), list):
        stage8_models = {
            str(item.get("asset_id")): dict(item)
            for item in live_report["models"]
            if isinstance(item, Mapping) and item.get("asset_id")
        }
    stage10_report = evidence_reports.get(STAGE10_EVIDENCE_REL)
    stage19_report = evidence_reports.get(STAGE19_MODEL_EXTENSION_REL)

    assets: list[dict[str, Any]] = []
    blockers: list[str] = []
    failed_checks: list[str] = []
    first_path_missing_count = 0
    outside_project_count = 0
    symlink_asset_count = 0
    declared_hash_count = 0
    declared_hash_match_count = 0
    declared_hash_mismatch_count = 0
    directory_asset_count = 0
    existing_asset_count = 0
    content_fingerprint_count = 0
    license_verified_count = 0
    release_eligible_count = 0
    capability_matrix: list[dict[str, Any]] = []

    for raw in raw_assets:
        if not isinstance(raw, Mapping):
            continue
        asset_id = str(raw.get("id") or "").strip()
        if not asset_id:
            failed_checks.append("manifest_asset_without_id")
            continue
        source = raw.get("source") if isinstance(raw.get("source"), Mapping) else {}
        download = raw.get("download") if isinstance(raw.get("download"), Mapping) else {}
        checked_paths, selected = _resolve_asset_paths(root, raw)
        first_declared_exists = bool(checked_paths and checked_paths[0].get("exists"))
        if checked_paths and not first_declared_exists:
            first_path_missing_count += 1
        any_symlink = any(item.get("is_symlink") for item in checked_paths)
        selected_inside = bool(selected and selected.get("resolved_inside_project"))
        selected_outside = bool(selected and not selected_inside)
        if selected_outside:
            outside_project_count += 1
        if selected and selected.get("is_symlink"):
            symlink_asset_count += 1

        declared_sha256 = str(raw.get("sha256") or "").strip().lower() or None
        declared_bytes = int(raw["bytes"]) if isinstance(raw.get("bytes"), int) else None
        if declared_sha256:
            declared_hash_count += 1

        exists = selected is not None
        is_directory = bool(selected and selected.get("kind") == "directory")
        computed_sha256: str | None = None
        fingerprint_scope: str | None = None
        fingerprint: dict[str, Any] | None = None
        actual_bytes: int | None = None
        if selected is not None:
            existing_asset_count += 1
            selected_path: Path = selected["absolute_path"]
            if is_directory:
                directory_asset_count += 1
                fingerprint = _fingerprint_directory(selected_path, hash_content=hash_content)
                computed_sha256 = fingerprint.get("sha256")
                fingerprint_scope = fingerprint.get("scope")
                actual_bytes = fingerprint.get("bytes")
            else:
                actual_bytes = int(selected_path.stat().st_size)
                fingerprint_scope = "file_sha256" if hash_content else "file_size_only"
                if hash_content:
                    computed_sha256 = _sha256_file(selected_path)
            if computed_sha256:
                content_fingerprint_count += 1

        hash_matches: bool | None = None
        if declared_sha256 and computed_sha256:
            hash_matches = declared_sha256 == computed_sha256
            if hash_matches:
                declared_hash_match_count += 1
            else:
                declared_hash_mismatch_count += 1
                blockers.append(f"{asset_id}:declared_sha256_mismatch")
        bytes_match: bool | None = None
        if declared_bytes is not None and actual_bytes is not None:
            bytes_match = declared_bytes == actual_bytes
            if not bytes_match:
                blockers.append(f"{asset_id}:declared_size_mismatch")

        spec = ASSET_SPECS.get(asset_id, {})
        asset_blockers: list[str] = []
        if not exists:
            asset_blockers.append(f"{asset_id}:missing")
            asset_blockers.append(f"{asset_id}:license_review_required")
        else:
            if selected_outside:
                asset_blockers.append(f"{asset_id}:resolved_outside_project_root")
            if checked_paths and not first_declared_exists and selected:
                asset_blockers.append(f"{asset_id}:fallback_path_used")
            if is_directory and not declared_sha256:
                asset_blockers.append(f"{asset_id}:manifest_directory_sha256_missing")
            if hash_content and computed_sha256 is None:
                asset_blockers.append(f"{asset_id}:content_fingerprint_not_computed")
            if not hash_content:
                asset_blockers.append(f"{asset_id}:content_fingerprint_skipped")

        license_info = raw.get("license") if isinstance(raw.get("license"), Mapping) else {}
        declared_license = str(license_info.get("spdx") or "").strip() or None
        license_verified = False
        license_review_status = "unverified"
        if declared_license and declared_license.upper() != "UNVERIFIED":
            license_review_status = "declared_requires_upstream_revision_recheck"
        if exists:
            asset_blockers.append(f"{asset_id}:license_review_required")

        evidence = _inference_evidence_for_asset(
            asset_id,
            stage8_models=stage8_models,
            stage10_report=stage10_report if isinstance(stage10_report, Mapping) else None,
            stage19_report=stage19_report if isinstance(stage19_report, Mapping) else None,
            computed_sha256=computed_sha256,
            evidence_hashes=evidence_hashes,
        )
        if not exists:
            verification_status = "missing"
        elif is_directory:
            verification_status = (
                "verified_directory_content_fingerprint"
                if computed_sha256
                else "directory_inventory_only_fingerprint_incomplete"
            )
        elif computed_sha256:
            verification_status = (
                "verified_content_digest"
                if hash_matches is True or not declared_sha256
                else "content_digest_mismatch"
            )
        else:
            verification_status = "present_not_content_fingerprinted"

        if asset_id == "band-gap-rf-metadata":
            capability_class = "metadata_artifact"
            capability_status = "verified_metadata_json" if exists else "missing_metadata"
        elif exists:
            capability_class = "real_model"
            capability_status = (
                "implemented_real_with_historical_inference"
                if evidence.get("runtime_verified")
                else "artifact_present_requires_runtime_probe"
            )
        else:
            capability_class = "optional_missing_model" if "rag" in (raw.get("profiles") or []) else "missing_model"
            capability_status = "optional_missing_with_fallback" if capability_class == "optional_missing_model" else "missing"

        explicit_version = raw.get("version")
        source_revision = source.get("revision") or download.get("revision")
        if explicit_version:
            model_version = str(explicit_version)
            version_source = "manifest_version"
        elif source_revision and "huggingface-model" == str(source.get("kind")):
            model_version = str(source_revision)
            version_source = "upstream_revision"
        elif computed_sha256:
            model_version = f"sha256:{computed_sha256}"
            version_source = "computed_content_sha256"
        elif source_revision:
            model_version = str(source_revision)
            version_source = "source_revision"
        else:
            model_version = None
            version_source = "unavailable"

        dependency_versions = _asset_dependency_versions(
            asset_id,
            torch_snapshot=torch_snapshot,
            llama_server=llama_server,
            matcurvs_source=matcurvs_source,
        )
        asset_payload: dict[str, Any] = {
            "model_id": asset_id,
            "role": raw.get("role"),
            "asset_class": _asset_class(raw),
            "model_type": spec.get("model_type") or str(source.get("kind") or "unknown"),
            "task_category": spec.get("task_category"),
            "model_version": model_version,
            "version_source": version_source,
            "source_revision": source_revision,
            "weight_paths": [item["declared_path"] for item in checked_paths],
            "resolved_path": selected.get("declared_path") if selected else None,
            "resolved_path_scope": (
                "project" if selected_inside else "external" if selected_outside else "missing"
            ),
            "first_declared_path_exists": first_declared_exists,
            "checked_paths": checked_paths,
            "exists": exists,
            "is_directory": is_directory,
            "bytes": actual_bytes,
            "declared_bytes": declared_bytes,
            "bytes_match": bytes_match,
            "declared_sha256": declared_sha256,
            "computed_sha256": computed_sha256,
            "fingerprint_scope": fingerprint_scope,
            "fingerprint_file_count": fingerprint.get("file_count") if fingerprint else (1 if exists else None),
            "fingerprint_files": fingerprint.get("files", []) if fingerprint else [],
            "inventory_digest": fingerprint.get("inventory_digest") if fingerprint else None,
            "hash_matches_declared": hash_matches,
            "model_registry": {
                "registered": True,
                "manifest": MANIFEST_REL.as_posix(),
                "manifest_schema_version": manifest.get("schema_version"),
                "profiles": list(raw.get("profiles") or []),
                "source_kind": source.get("kind"),
                "download_kind": download.get("kind"),
            },
            "runtime_configuration": _runtime_configuration_for_asset(
                asset_id,
                spec=spec,
                config_snapshot=config_snapshot,
                manifest_asset=raw,
            ),
            "input_schema": spec.get("input_schema") or {"declared": False},
            "output_schema": spec.get("output_schema") or {"declared": False},
            "schema_sources": list(spec.get("schema_sources") or []),
            "dependency_versions": dependency_versions,
            "hardware_requirements": dict(spec.get("hardware_requirements") or {}),
            "license": {
                "declared_spdx": declared_license,
                "verification_note": license_info.get("verification"),
                "verified": license_verified,
                "review_status": license_review_status,
            },
            "inference_evidence": evidence,
            "verification_status": verification_status,
            "release_blockers": _dedupe(asset_blockers),
        }
        if not exists:
            asset_payload["missing_reason"] = "all_declared_paths_missing"
        assets.append(asset_payload)
        blockers.extend(asset_blockers)

        capability_matrix.append(
            {
                "capability_id": asset_id,
                "display_name": raw.get("role") or asset_id,
                "implementation_class": capability_class,
                "status": capability_status,
                "model_id": asset_id,
                "input_schema": asset_payload["input_schema"],
                "output_schema": asset_payload["output_schema"],
                "verification_evidence": evidence.get("source"),
                "boundary": (
                    "Optional RAG asset; BM25/base retrieval remains available."
                    if capability_class == "optional_missing_model"
                    else "Metadata only; not an inference model."
                    if capability_class == "metadata_artifact"
                    else "Real weight file; historical inference is separate from release authorization."
                ),
            }
        )

        if exists and declared_license:
            blockers.append(f"{asset_id}:license_review_required")
        if exists and hash_content and computed_sha256 and all(
            not blocker.endswith(":license_review_required")
            and not blocker.endswith(":resolved_outside_project_root")
            and ":fallback_path_used" not in blocker
            and ":manifest_directory_sha256_missing" not in blocker
            for blocker in asset_payload["release_blockers"]
        ):
            release_eligible_count += 1

    not_bundled_assets: list[dict[str, Any]] = []
    for raw in manifest.get("not_bundled") if isinstance(manifest.get("not_bundled"), list) else []:
        if not isinstance(raw, Mapping):
            continue
        asset_id = str(raw.get("id") or "")
        artifact = str(raw.get("artifact") or "")
        checked = [
            Path("models") / artifact,
            Path("matcurvs_repo") / "models" / artifact,
        ]
        found_paths = [
            path.as_posix()
            for path in checked
            if artifact and (root / path).is_file()
        ]
        item_blockers = [f"{asset_id}:not_bundled_in_public_repository"]
        if found_paths:
            item_blockers = [f"{asset_id}:present_but_not_covered_by_manifest"]
        blockers.extend(item_blockers)
        not_bundled_assets.append(
            {
                "model_id": asset_id,
                "role": raw.get("role"),
                "artifact": artifact,
                "declared_sha256": raw.get("sha256"),
                "availability": raw.get("availability"),
                "found_in_configured_paths": found_paths,
                "exists_in_project": bool(found_paths),
                "verification_status": "not_bundled" if not found_paths else "unregistered_present",
                "release_blockers": item_blockers,
            }
        )
        capability_matrix.append(
            {
                "capability_id": asset_id,
                "display_name": raw.get("role") or asset_id,
                "implementation_class": "not_bundled_asset",
                "status": "not_bundled",
                "model_id": None,
                "input_schema": None,
                "output_schema": None,
                "verification_evidence": None,
                "boundary": "Cannot be claimed as reproduced from the public source tree.",
            }
        )

    runtime_cache_assets = _paddle_runtime_cache_inventory(root, hash_content=hash_content)
    for item in runtime_cache_assets:
        blockers.extend(item.get("release_blockers") or [])
        capability_matrix.append(
            {
                "capability_id": item["model_id"],
                "display_name": item["role"],
                "implementation_class": "external_component_cached_model",
                "status": item["verification_status"],
                "model_id": item["model_id"],
                "input_schema": item["input_schema"],
                "output_schema": item["output_schema"],
                "verification_evidence": None,
                "boundary": "Runtime cache asset outside deploy/model_assets.manifest.json; inference not re-run in WP6.",
            }
        )

    stage12_mlip = evidence_reports.get(STAGE12_MLIP_REL)
    mlip_status = (
        stage12_mlip.get("status")
        if isinstance(stage12_mlip, Mapping)
        else "requires_live_model"
    )
    capability_matrix.extend(
        [
            {
                "capability_id": "crystal-structure",
                "display_name": "Crystal structure parsing and geometry checks",
                "implementation_class": "deterministic_algorithm",
                "status": "implemented_deterministic",
                "model_id": None,
                "input_schema": {"structure_file": "CIF or POSCAR"},
                "output_schema": {"structure": "formula, lattice, sites, symmetry, neighbor graph"},
                "verification_evidence": STAGE12_STRUCTURE_REL.as_posix(),
                "boundary": "Uses deterministic pymatgen parsing; not a learned structure generator.",
            },
            {
                "capability_id": "mlip",
                "display_name": "Machine-learned interatomic potential service",
                "implementation_class": "interface_only",
                "status": mlip_status or "requires_live_model",
                "model_id": None,
                "input_schema": {"structure": "atomic structure", "outputs": "energy, forces, stress"},
                "output_schema": {"prediction": None, "review_required": True},
                "verification_evidence": STAGE12_MLIP_REL.as_posix(),
                "boundary": "No live MLIP weight; must not fabricate energy, force or stress values.",
            },
            {
                "capability_id": "active-learning",
                "display_name": "Uncertainty/OOD review queue",
                "implementation_class": "interface_only",
                "status": "requires_live_dataset",
                "model_id": None,
                "input_schema": {"candidates": "uncertainty and OOD candidate rows"},
                "output_schema": {"review_queue": "human-review ranking"},
                "verification_evidence": STAGE12_ACTIVE_LEARNING_REL.as_posix(),
                "boundary": "Empty production queue returns requires_live_dataset and never writes into training data.",
            },
            {
                "capability_id": "pdf-and-chart-deterministic-tools",
                "display_name": "PDF parsing, OCR orchestration and deterministic chart tools",
                "implementation_class": "deterministic_algorithm_and_external_component",
                "status": "implemented_with_external_components",
                "model_id": None,
                "input_schema": {"file": "PDF or chart image", "query": "user task"},
                "output_schema": {"artifacts": "text, figures, curves, coordinates and review boundaries"},
                "verification_evidence": "scripts/local_stack.sh",
                "boundary": "Deterministic paths remain available when chat/vision models are unavailable; external component versions are separately audited in WP6.2.",
            },
        ]
    )

    snapshot_after = _manifest_state_snapshot(root, raw_assets)
    source_after = _source_snapshot(root)
    model_files_modified = snapshot_before != snapshot_after
    inputs_unchanged = source_before == source_after
    if model_files_modified:
        failed_checks.append("model_file_state_changed_during_audit")
    if not inputs_unchanged:
        failed_checks.append("audit_inputs_changed_during_model_audit")

    missing_asset_ids = [asset["model_id"] for asset in assets if not asset["exists"]]
    directory_assets = [asset for asset in assets if asset["is_directory"]]
    existing_assets = [asset for asset in assets if asset["exists"]]
    all_existing_fingerprinted = bool(existing_assets) and all(
        asset.get("computed_sha256") for asset in existing_assets
    )
    all_weights_fingerprinted = all_existing_fingerprinted and all(
        bool(item.get("weight_sha256")) for item in runtime_cache_assets
    )
    blockers.extend(
        [
            "stage20:model_asset_manifest_release_incompatible",
            "stage20:model_inference_evidence_not_release_bound",
        ]
    )
    if not all_weights_fingerprinted:
        blockers.append("stage20:model_weight_fingerprint_incomplete")

    checks = {
        "manifest_loadable": True,
        "manifest_schema_supported": manifest.get("schema_version")
        == "materials-agent/model-assets/v1",
        "all_manifest_assets_accounted": len(assets) == len(raw_assets),
        "all_existing_asset_weights_fingerprinted": all_existing_fingerprinted,
        "runtime_cache_weights_fingerprinted": all(
            bool(item.get("weight_sha256")) for item in runtime_cache_assets
        ),
        "all_inventory_weights_fingerprinted": all_weights_fingerprinted,
        "missing_models_explicit": len(missing_asset_ids) == sum(
            1 for asset in assets if not asset["exists"]
        ),
        "no_fabricated_weight_paths": all(
            asset["exists"] or not asset.get("computed_sha256")
            for asset in assets
        ),
        "not_bundled_assets_not_claimed": all(
            item["verification_status"] == "not_bundled"
            for item in not_bundled_assets
            if not item["exists_in_project"]
        ),
        "license_status_not_overstated": all(
            not asset["license"]["verified"] for asset in assets
        ),
        "model_files_unchanged": not model_files_modified,
        "monitored_inputs_unchanged": inputs_unchanged,
        "capability_classes_distinguished": all(
            item.get("implementation_class")
            for item in capability_matrix
        ),
    }
    summary = {
        "manifest_asset_count": len(assets),
        "existing_manifest_asset_count": existing_asset_count,
        "missing_manifest_asset_count": len(missing_asset_ids),
        "missing_manifest_asset_ids": missing_asset_ids,
        "single_file_asset_count": sum(
            1 for asset in existing_assets if not asset["is_directory"]
        ),
        "directory_asset_count": len(directory_assets),
        "first_declared_path_missing_count": first_path_missing_count,
        "resolved_outside_project_count": outside_project_count,
        "symlink_asset_count": symlink_asset_count,
        "declared_sha256_count": declared_hash_count,
        "declared_sha256_match_count": declared_hash_match_count,
        "declared_sha256_mismatch_count": declared_hash_mismatch_count,
        "content_fingerprint_count": content_fingerprint_count,
        "license_verified_count": license_verified_count,
        "runtime_cached_weight_asset_count": len(runtime_cache_assets),
        "runtime_cached_weight_fingerprint_count": sum(
            1 for item in runtime_cache_assets if item.get("weight_sha256")
        ),
        "not_bundled_asset_count": len(not_bundled_assets),
        "release_eligible_asset_count": release_eligible_count,
        "capability_count": len(capability_matrix),
        "content_hash_performed": bool(hash_content),
        "model_files_modified": model_files_modified,
    }
    inventory = {
        "schema_version": MODEL_INVENTORY_SCHEMA,
        "generated_at": _utc_now(),
        "manifest": {
            "path": MANIFEST_REL.as_posix(),
            "sha256": _sha256_file(manifest_path),
            "schema_version": manifest.get("schema_version"),
            "profiles": sorted((manifest.get("profiles") or {}).keys()),
        },
        "summary": summary,
        "assets": assets,
        "runtime_cached_assets": runtime_cache_assets,
        "not_bundled_assets": not_bundled_assets,
        "capability_matrix": capability_matrix,
        "evidence_sources": [
            _file_evidence(root, relative)
            for relative in (
                LIVE_MODEL_EVIDENCE_REL,
                STAGE10_EVIDENCE_REL,
                STAGE12_BANDGAP_REL,
                STAGE12_MLIP_REL,
                STAGE12_ACTIVE_LEARNING_REL,
                STAGE12_STRUCTURE_REL,
                STAGE19_MODEL_EXTENSION_REL,
            )
        ],
        "boundaries": {
            "read_only": True,
            "downloads_performed": False,
            "training_started": False,
            "model_files_modified": model_files_modified,
            "production_state_modified": False,
            "release_ready": False,
        },
    }
    return {
        "schema_version": WP6_1_SCHEMA,
        "generated_at": _utc_now(),
        "status": (
            "wp6_1_model_asset_audit_complete"
            if not failed_checks
            else "wp6_1_model_asset_audit_failed"
        ),
        "ok": not failed_checks,
        "wp6_1_model_asset_audit_complete": not failed_checks,
        "release_ready": False,
        "production_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "model_files_modified": model_files_modified,
        "hash_content_performed": bool(hash_content),
        "summary": summary,
        "assets": assets,
        "runtime_cached_assets": runtime_cache_assets,
        "not_bundled_assets": not_bundled_assets,
        "capability_matrix": capability_matrix,
        "checks": checks,
        "failed_checks": _dedupe(failed_checks),
        "blockers": _dedupe(blockers),
        "inventory": inventory,
    }


def _parse_requirement_line(line: str) -> dict[str, Any] | None:
    stripped = line.split("#", 1)[0].strip()
    if not stripped or stripped.startswith("-"):
        return None
    try:
        from packaging.requirements import Requirement

        requirement = Requirement(stripped)
        name = requirement.name
        specifier = str(requirement.specifier)
    except Exception:
        match = re.match(r"^([A-Za-z0-9_.-]+)\s*(.*)$", stripped)
        if not match:
            return None
        name = match.group(1)
        specifier = match.group(2).strip()
    specifiers = [item for item in specifier.split(",") if item]
    exact_pin = len(specifiers) == 1 and specifiers[0].startswith("==") and "*" not in specifiers[0]
    return {
        "requirement": stripped,
        "package": name,
        "canonical_package": _canonical_package(name),
        "specifier": specifier,
        "exact_pin": exact_pin,
    }


def _requirement_satisfied(specifier: str, installed: str | None) -> bool | None:
    if installed is None:
        return False if specifier else None
    if not specifier:
        return True
    try:
        from packaging.specifiers import SpecifierSet

        return SpecifierSet(specifier).contains(installed, prereleases=True)
    except Exception:
        return None


def _scan_python_imports(
    root: Path,
    relative_path: Path,
    *,
    scan_scope: str,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    path = root / relative_path
    if not path.is_file():
        return records
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(relative_path))
    except (OSError, UnicodeDecodeError, SyntaxError) as exc:
        return [
            {
                "module": None,
                "import_name": None,
                "scan_scope": scan_scope,
                "source": relative_path.as_posix(),
                "line": None,
                "parse_error": f"{type(exc).__name__}: {exc}",
            }
        ]
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name.split(".", 1)[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = [node.module.split(".", 1)[0]]
        for module in modules:
            records.append(
                {
                    "module": module,
                    "import_name": module,
                    "scan_scope": scan_scope,
                    "source": relative_path.as_posix(),
                    "line": int(getattr(node, "lineno", 0) or 0),
                    "parse_error": None,
                }
            )
    return records


def _python_files_under(root: Path, relative_root: Path) -> list[Path]:
    base = root / relative_root
    if not base.exists():
        return []
    if base.is_file():
        return [relative_root] if base.suffix == ".py" else []
    files: list[Path] = []
    for path in sorted(base.rglob("*.py")):
        relative = path.relative_to(root)
        if any(part in RUNTIME_FILE_EXCLUSIONS for part in relative.parts):
            continue
        if relative.name.startswith("stage20_"):
            # Stage 20 audit modules are verification tooling, not runtime code
            # loaded by the Agent or MCP services.
            continue
        files.append(relative)
    return files


def _dependency_import_scan(root: Path) -> dict[str, Any]:
    stdlib = set(getattr(sys, "stdlib_module_names", ()))
    base_sources: list[tuple[Path, str]] = []
    for directory in BASE_RUNTIME_ROOTS:
        base_sources.extend(
            (relative, "base_runtime") for relative in _python_files_under(root, directory)
        )
    for script in BASE_RUNTIME_SCRIPTS:
        if (root / script).is_file():
            scope = "external_component_script" if "paddle" in script.name or "plot" in script.name else "base_runtime"
            base_sources.append((script, scope))
    base_source_set = {source for source, _ in base_sources}
    script_sources = [
        (relative, "optional_script")
        for relative in _python_files_under(root, Path("scripts"))
        if relative not in base_source_set
    ]
    local_module_names = {
        relative.stem for relative, _ in base_sources + script_sources
    }

    records: list[dict[str, Any]] = []
    file_count = 0
    seen_files: set[str] = set()
    for relative, scope in base_sources + script_sources:
        if relative.as_posix() in seen_files:
            continue
        seen_files.add(relative.as_posix())
        file_count += 1
        records.extend(_scan_python_imports(root, relative, scan_scope=scope))

    third_party: dict[str, dict[str, Any]] = {}
    local_sources: dict[str, dict[str, Any]] = {}
    parse_errors: list[dict[str, Any]] = []
    for record in records:
        if record.get("parse_error"):
            parse_errors.append(record)
            continue
        module = str(record.get("module") or "")
        if (
            not module
            or module in stdlib
            or module in LOCAL_PROJECT_IMPORTS
            or module in local_module_names
        ):
            continue
        if module in LOCAL_SOURCE_IMPORTS:
            target = local_sources.setdefault(
                module,
                {"module": module, "count": 0, "scopes": set(), "sources": []},
            )
        else:
            target = third_party.setdefault(
                module,
                {"module": module, "count": 0, "scopes": set(), "sources": []},
            )
        target["count"] += 1
        target["scopes"].add(record["scan_scope"])
        if record["source"] not in target["sources"] and len(target["sources"]) < 40:
            target["sources"].append(record["source"])

    def _finalize(values: Mapping[str, dict[str, Any]]) -> list[dict[str, Any]]:
        result = []
        for module in sorted(values):
            item = values[module]
            result.append(
                {
                    "module": module,
                    "distribution": MODULE_TO_DISTRIBUTION.get(module, module.replace("_", "-")),
                    "count": item["count"],
                    "scopes": sorted(item["scopes"]),
                    "sources": sorted(item["sources"]),
                    "base_runtime_import": "base_runtime" in item["scopes"],
                    "external_component_import": "external_component_script" in item["scopes"],
                }
            )
        return result

    return {
        "base_runtime_roots": [path.as_posix() for path in BASE_RUNTIME_ROOTS],
        "base_runtime_scripts": [path.as_posix() for path in BASE_RUNTIME_SCRIPTS],
        "optional_script_root": "scripts",
        "python_file_count": file_count,
        "third_party_imports": _finalize(third_party),
        "local_source_imports": _finalize(local_sources),
        "parse_errors": parse_errors,
    }


def audit_wp6_runtime_dependencies(
    project_root: str | Path,
    *,
    hash_content: bool = True,
) -> dict[str, Any]:
    """Audit runtime dependencies and independent components without mutation."""
    root = Path(project_root).expanduser().resolve()
    source_before = _source_snapshot(root)
    environment = _python_environment_snapshot(root)
    torch_snapshot = _torch_snapshot()
    gpu_devices = _nvidia_smi()
    nvcc = shutil.which("nvcc")
    environment.update(
        {
            "torch": torch_snapshot,
            "gpus": gpu_devices,
            "cuda_toolkit_nvcc": nvcc,
            "cuda_toolkit_compiler_available": bool(nvcc),
            "gpu_memory_integrity_rechecked_in_wp6": False,
        }
    )

    requirement_files: list[dict[str, Any]] = []
    declared_by_package: dict[str, list[dict[str, Any]]] = defaultdict(list)
    parse_errors: list[str] = []
    declaration_count = 0
    exact_pin_count = 0
    for relative in REQUIREMENT_RELS:
        path = root / relative
        declarations: list[dict[str, Any]] = []
        includes: list[str] = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("-r "):
                    includes.append(stripped[3:].strip())
                    continue
                parsed = _parse_requirement_line(line)
                if parsed is None:
                    continue
                parsed["source_file"] = relative.as_posix()
                declarations.append(parsed)
                declared_by_package[parsed["canonical_package"]].append(parsed)
                declaration_count += 1
                if parsed["exact_pin"]:
                    exact_pin_count += 1
        requirement_files.append(
            {
                "path": relative.as_posix(),
                "exists": path.is_file(),
                "sha256": _sha256_file(path) if path.is_file() else None,
                "includes": includes,
                "declaration_count": len(declarations),
                "exact_pin_count": sum(1 for item in declarations if item["exact_pin"]),
                "declarations": declarations,
            }
        )

    lockfile_candidates: list[str] = []
    for directory in (root, root / "deploy"):
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if path.name in DEPENDENCY_LOCK_NAMES:
                lockfile_candidates.append(path.relative_to(root).as_posix())
    lockfile_candidates = sorted(set(lockfile_candidates))

    import_scan = _dependency_import_scan(root)
    if import_scan.get("parse_errors"):
        parse_errors.extend(
            f"import_parse_error:{item.get('source')}:{item.get('parse_error')}"
            for item in import_scan["parse_errors"]
            if item.get("parse_error")
        )

    module_imports = {
        item["module"]: item for item in import_scan.get("third_party_imports", [])
    }
    local_source_imports = {
        item["module"]: item for item in import_scan.get("local_source_imports", [])
    }
    runtime_source = _resolve_runtime_source(root)
    package_names: set[str] = set()
    package_names.update(item["package"] for items in declared_by_package.values() for item in items)
    package_names.update(
        MODULE_TO_DISTRIBUTION.get(module, module.replace("_", "-"))
        for module in module_imports
    )
    package_names.update(
        item["package"] for item in IMPLICIT_RUNTIME_LINKS
    )

    packages: list[dict[str, Any]] = []
    requirement_evaluations: list[dict[str, Any]] = []
    for canonical, declarations in sorted(declared_by_package.items()):
        installed_version = _distribution_version(declarations[0]["package"])
        evaluations = []
        for declaration in declarations:
            evaluations.append(
                {
                    "source_file": declaration["source_file"],
                    "requirement": declaration["requirement"],
                    "specifier": declaration["specifier"],
                    "satisfied": _requirement_satisfied(
                        declaration["specifier"], installed_version
                    ),
                }
            )
        requirement_evaluations.append(
            {
                "package": canonical,
                "installed_version": installed_version,
                "evaluations": evaluations,
                "all_satisfied": all(item["satisfied"] is True for item in evaluations),
            }
        )

    undeclared_runtime_imports: list[dict[str, Any]] = []
    declared_missing_imports: list[dict[str, Any]] = []
    for package in sorted(package_names, key=_canonical_package):
        canonical = _canonical_package(package)
        declarations = declared_by_package.get(canonical, [])
        matching_modules = [
            module
            for module, record in module_imports.items()
            if _canonical_package(record.get("distribution") or module) == canonical
        ]
        installed_version = _distribution_version(package)
        if installed_version is None and matching_modules:
            for module in matching_modules:
                installed_version = _installed_package_version(module)
                if installed_version:
                    break
        matching_imports = [module_imports[module] for module in matching_modules]
        base_required = any(item.get("base_runtime_import") for item in matching_imports)
        external_required = any(item.get("external_component_import") for item in matching_imports)
        implicit_links = [
            item for item in IMPLICIT_RUNTIME_LINKS if _canonical_package(item["package"]) == canonical
        ]
        packages.append(
            {
                "package": package,
                "canonical_package": canonical,
                "installed_version": installed_version,
                "declared_in_requirements": bool(declarations),
                "requirements": [item["requirement"] for item in declarations],
                "requirement_files": sorted({item["source_file"] for item in declarations}),
                "import_modules": sorted(matching_modules),
                "direct_import_count": sum(item.get("count", 0) for item in matching_imports),
                "import_sources": sorted(
                    {source for item in matching_imports for source in item.get("sources", [])}
                )[:40],
                "base_runtime_required": base_required,
                "external_component_required": external_required,
                "implicit_runtime_requirement": bool(implicit_links),
                "status": (
                    "installed_and_declared"
                    if installed_version and declarations
                    else "installed_but_undeclared"
                    if installed_version
                    else "declared_but_missing"
                    if declarations
                    else "imported_but_missing"
                ),
            }
        )
        if matching_imports and not declarations:
            for module in matching_modules:
                record = module_imports[module]
                if record.get("base_runtime_import"):
                    undeclared_runtime_imports.append(
                        {
                            "module": module,
                            "package": package,
                            "installed_version": installed_version,
                            "import_count": record.get("count"),
                            "import_sources": record.get("sources"),
                            "severity": (
                                "transitive_direct_import_not_declared"
                                if module in TRANSITIVE_DIRECT_IMPORT_PARENTS
                                else "blocking_requirement_gap"
                            ),
                            "transitive_parent": TRANSITIVE_DIRECT_IMPORT_PARENTS.get(module),
                        }
                    )
        if declarations and not installed_version and base_required:
            declared_missing_imports.append(
                {
                    "module": matching_modules[0] if matching_modules else None,
                    "package": package,
                    "requirements": [item["requirement"] for item in declarations],
                    "severity": "blocking_environment_mismatch",
                }
            )

    local_source_dependencies: list[dict[str, Any]] = []
    for module, record in sorted(local_source_imports.items()):
        available = bool(runtime_source.get("available")) if module == "matdeplot" else False
        local_source_dependencies.append(
            {
                "module": module,
                "distribution": None,
                "provided_by": "external matcurvs checkout" if module == "matdeplot" else "local source",
                "available": available,
                "runtime_source": runtime_source,
                "direct_import_count": record.get("count"),
                "sources": record.get("sources"),
                "declared_in_requirements": False,
                "status": (
                    "available_external_source_dependency"
                    if available
                    else "missing_external_source_dependency"
                ),
            }
        )

    config_snapshot = _safe_config_snapshot(root)
    matcurvs_cfg = {}
    config_raw, _ = _read_json(root / "config.json")
    if not isinstance(config_raw, Mapping):
        config_raw, _ = _read_json(root / "config.example.json")
    if isinstance(config_raw, Mapping) and isinstance(config_raw.get("matcurvs"), Mapping):
        matcurvs_cfg = config_raw["matcurvs"]
    paddle_environment = _external_component_environment(
        root,
        config_snapshot,
        configured_python=matcurvs_cfg.get("paddle_ocr_python"),
        distributions=("paddleocr", "paddlepaddle", "paddlepaddle-gpu", "numpy"),
    )
    plottracer_environment = _external_component_environment(
        root,
        config_snapshot,
        configured_python=matcurvs_cfg.get("rapid_ocr_python")
        or matcurvs_cfg.get("plottracer_python"),
        distributions=("plottracer", "rapidocr", "onnxruntime", "numpy", "opencv-python"),
    )
    llama_server = _llama_server_component(
        root,
        config_raw if isinstance(config_raw, Mapping) else {},
    )
    runtime_components = [
        {
            "component": "llama-server",
            "role": "OpenAI-compatible text model runtime",
            "available": llama_server.get("available"),
            "configured_path": llama_server.get("configured_path"),
            "version": llama_server.get("version_text"),
            "scope": llama_server.get("binary_scope"),
            "ollama_available": llama_server.get("ollama_available"),
            "reproducibility_status": (
                "external_binary_not_repository_pinned"
                if llama_server.get("available")
                else "unavailable"
            ),
        },
        {
            "component": "paddleocr",
            "role": "isolated coordinate-axis OCR service",
            "available": paddle_environment.get("available"),
            "configured_path": paddle_environment.get("path"),
            "python_version": paddle_environment.get("python_version"),
            "packages": paddle_environment.get("packages"),
            "project_local_environment_present": (root / ".venv-paddle" / "bin" / "python").is_file(),
            "cache_assets_registered_in_model_manifest": False,
            "reproducibility_status": (
                "external_environment_not_repository_pinned"
                if paddle_environment.get("available")
                else "unavailable"
            ),
        },
        {
            "component": "plottracer",
            "role": "isolated curve-tracing and RapidOCR service",
            "available": plottracer_environment.get("available"),
            "configured_path": plottracer_environment.get("path"),
            "python_version": plottracer_environment.get("python_version"),
            "packages": plottracer_environment.get("packages"),
            "project_local_environment_present": (
                root / ".venv-plottracer" / "bin" / "python"
            ).is_file(),
            "bundled_ocr_weights_registered_in_model_manifest": False,
            "reproducibility_status": (
                "external_environment_not_repository_pinned"
                if plottracer_environment.get("available")
                else "unavailable"
            ),
        },
        {
            "component": "matcurvs-source",
            "role": "MatDeplot/MatCurvs source dependency for foreground and routing models",
            "available": runtime_source.get("available"),
            "path": runtime_source.get("path"),
            "scope": runtime_source.get("scope"),
            "git_commit": runtime_source.get("git_commit"),
            "git_dirty": runtime_source.get("git_dirty"),
            "git_dirty_file_count": runtime_source.get("git_dirty_file_count"),
            "reproducibility_status": (
                "external_or_dirty_source_checkout"
                if runtime_source.get("available")
                and (
                    runtime_source.get("scope") == "external"
                    or runtime_source.get("git_dirty")
                    or not runtime_source.get("git_commit")
                )
                else "project_clean_source"
                if runtime_source.get("available")
                else "unavailable"
            ),
        },
    ]

    source_after = _source_snapshot(root)
    inputs_unchanged = source_before == source_after
    failed_checks: list[str] = []
    if not inputs_unchanged:
        failed_checks.append("audit_inputs_changed_during_dependency_audit")
    if parse_errors:
        failed_checks.extend(parse_errors)

    blockers: list[str] = []
    if not lockfile_candidates:
        blockers.append("dependency_lockfile_missing")
    if exact_pin_count < declaration_count:
        blockers.append("requirements_not_exact_pinned")
    if not environment.get("python_executable_inside_project"):
        blockers.append("python_interpreter_outside_project_environment")
    if not (root / ".venv").is_dir():
        blockers.append("project_local_venv_missing")
    for item in undeclared_runtime_imports:
        prefix = (
            "runtime_imports_transitive_undeclared"
            if item.get("severity") == "transitive_direct_import_not_declared"
            else "runtime_imports_undeclared"
        )
        blockers.append(f"{prefix}:{item['module']}")
    for item in local_source_dependencies:
        if not item.get("available"):
            blockers.append(f"local_source_dependency_missing:{item['module']}")
        else:
            blockers.append(f"local_source_dependency_not_pinned:{item['module']}")
    for link in IMPLICIT_RUNTIME_LINKS:
        canonical = _canonical_package(link["package"])
        if not declared_by_package.get(canonical):
            blockers.append(f"implicit_runtime_requirement_undeclared:{link['package']}")
    for component in runtime_components:
        status = component.get("reproducibility_status")
        if status and status != "project_clean_source":
            blockers.append(
                f"runtime_component_not_reproducibly_pinned:{component['component']}"
            )
    for evaluation in requirement_evaluations:
        if not evaluation["all_satisfied"]:
            blockers.append(f"requirement_not_satisfied:{evaluation['package']}")

    warnings: list[str] = []
    if not environment.get("gpu_memory_integrity_rechecked_in_wp6"):
        warnings.append("gpu_memory_integrity_not_rechecked_during_read_only_wp6")
    if not environment.get("cuda_toolkit_compiler_available"):
        warnings.append("nvcc_not_on_path_torch_inference_can_still_use_bundled_cuda")

    dependency_lock = {
        "lockfile_candidates_found": lockfile_candidates,
        "lockfile_present": bool(lockfile_candidates),
        "requirement_declaration_count": declaration_count,
        "exact_pin_count": exact_pin_count,
        "range_or_unpinned_count": declaration_count - exact_pin_count,
        "hash_pinned_requirement_count": 0,
        "dependency_reproducibility_ready": bool(
            lockfile_candidates and exact_pin_count == declaration_count
        ),
        "boundary": "Range constraints and an unpinned interpreter do not reproduce an exact binary environment.",
    }
    dependency_reproducibility_ready = bool(
        dependency_lock["dependency_reproducibility_ready"]
        and environment.get("python_executable_inside_project")
    )
    checks = {
        "python_environment_captured": bool(environment.get("python_version")),
        "torch_cuda_environment_captured": bool(torch_snapshot.get("installed")),
        "requirements_files_present": all(item["exists"] for item in requirement_files),
        "requirements_parsed": declaration_count > 0 and not parse_errors,
        "declared_requirements_satisfied": all(
            item["all_satisfied"] for item in requirement_evaluations
        ),
        "base_runtime_imports_scanned": bool(import_scan.get("python_file_count")),
        "all_base_runtime_imports_declared": not undeclared_runtime_imports,
        "all_declared_runtime_imports_installed": not declared_missing_imports,
        "project_local_environment_present": bool(
            environment.get("python_executable_inside_project")
            and (root / ".venv").is_dir()
        ),
        "dependency_lock_present": bool(lockfile_candidates),
        "exact_environment_reproducible": bool(dependency_lock["dependency_reproducibility_ready"]),
        "runtime_components_audited": bool(runtime_components),
        "monitored_inputs_unchanged": inputs_unchanged,
        "model_files_modified": False,
    }
    inventory = {
        "schema_version": RUNTIME_INVENTORY_SCHEMA,
        "generated_at": _utc_now(),
        "environment": environment,
        "requirements_files": requirement_files,
        "dependency_lock": dependency_lock,
        "requirement_evaluations": requirement_evaluations,
        "packages": packages,
        "import_scan": import_scan,
        "undeclared_runtime_imports": undeclared_runtime_imports,
        "declared_missing_imports": declared_missing_imports,
        "local_source_dependencies": local_source_dependencies,
        "implicit_runtime_requirements": [
            {
                **item,
                "installed_version": _distribution_version(item["package"]),
                "declared_in_requirements": bool(
                    declared_by_package.get(_canonical_package(item["package"]))
                ),
            }
            for item in IMPLICIT_RUNTIME_LINKS
        ],
        "runtime_components": runtime_components,
        "config_snapshot": config_snapshot,
        "warnings": warnings,
        "boundaries": {
            "read_only": True,
            "downloads_performed": False,
            "training_started": False,
            "service_state_modified": False,
            "model_files_modified": False,
            "production_state_modified": False,
            "release_ready": False,
        },
    }
    return {
        "schema_version": WP6_2_SCHEMA,
        "generated_at": _utc_now(),
        "status": (
            "wp6_2_runtime_dependency_audit_complete_reproducibility_blocked"
            if not failed_checks
            else "wp6_2_runtime_dependency_audit_failed"
        ),
        "ok": not failed_checks,
        "wp6_2_runtime_dependency_audit_complete": not failed_checks,
        "dependency_reproducibility_ready": dependency_reproducibility_ready,
        "release_ready": False,
        "production_state_modified": False,
        "service_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "model_files_modified": False,
        "environment": environment,
        "dependency_lock": dependency_lock,
        "runtime_components": runtime_components,
        "undeclared_runtime_imports": undeclared_runtime_imports,
        "checks": checks,
        "failed_checks": _dedupe(failed_checks),
        "blockers": _dedupe(blockers),
        "warnings": warnings,
        "inventory": inventory,
    }


def _format_bool(value: Any) -> str:
    if value is True:
        return "是"
    if value is False:
        return "否"
    if value is None:
        return "未确定"
    return str(value)


def _format_bytes(value: Any) -> str:
    if not isinstance(value, int):
        return "—"
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:.2f} {unit}"
        amount /= 1024
    return str(value)


def _short_digest(value: Any, length: int = 16) -> str:
    text = str(value or "")
    return f"`{text[:length]}…`" if len(text) > length else f"`{text}`" if text else "—"


def _render_model_markdown(model_audit: Mapping[str, Any]) -> str:
    summary = model_audit["summary"]
    assets = model_audit["assets"]
    runtime_cache = model_audit.get("runtime_cached_assets") or []
    not_bundled = model_audit.get("not_bundled_assets") or []
    capabilities = model_audit.get("capability_matrix") or []
    lines = [
        "# Stage 20 WP6.1：模型资产审计",
        "",
        f"- 审计状态：`{model_audit['status']}`。",
        f"- 审计时间：`{model_audit['generated_at']}`。",
        f"- 发布就绪：`{str(model_audit['release_ready']).lower()}`。",
        f"- 内容指纹已计算：`{str(model_audit['hash_content_performed']).lower()}`。",
        "- 本轮未下载、未训练、未修改模型权重、配置或生产服务。",
        "",
        "## 结论",
        "",
        f"部署清单登记 {summary['manifest_asset_count']} 个资产，其中 "
        f"{summary['existing_manifest_asset_count']} 个已在当前工作区解析，"
        f"{summary['missing_manifest_asset_count']} 个可选 RAG 模型缺失。"
        f"当前解析资产中包含 {summary['single_file_asset_count']} 个单文件资产和 "
        f"{summary['directory_asset_count']} 个目录型模型。"
        f"现有登记资产的内容指纹完成数为 {summary['content_fingerprint_count']}/"
        f"{summary['existing_manifest_asset_count']}；"
        f"另有 {summary['runtime_cached_weight_asset_count']} 个 PaddleOCR 运行时缓存权重，"
        f"已登记权重 {summary['runtime_cached_weight_fingerprint_count']} 个。",
        "",
        "审计完成不等于发布通过。当前模型许可均未完成正式核验，7 个资产通过仓库内 "
        "`models` 符号链接解析到项目外路径，目录型模型在部署清单中未声明摘要，"
        "两种官方 MatCurvs 权重未随公开仓库提供。",
        "",
        "## 能力分类",
        "",
        "| 能力 | 实现类别 | 状态 | 边界 |",
        "| --- | --- | --- | --- |",
    ]
    for item in capabilities:
        boundary = str(item.get("boundary") or "").replace("|", "\\|")
        lines.append(
            f"| {item.get('display_name') or item.get('capability_id')} | "
            f"`{item.get('implementation_class')}` | `{item.get('status')}` | {boundary} |"
        )
    lines.extend(
        [
            "",
            "## 部署清单资产",
            "",
            "| Model ID | 类型 | 存在 | 代码/版本 | 解析范围 | 内容指纹 | 推理证据 | 许可 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for asset in assets:
        version = _short_digest(asset.get("model_version"), 24)
        fingerprint = (
            f"`{asset.get('fingerprint_scope')}` {_short_digest(asset.get('computed_sha256'))}"
            if asset.get("computed_sha256")
            else "未计算/缺失"
        )
        evidence = asset.get("inference_evidence") or {}
        evidence_text = (
            f"{evidence.get('status')}；{evidence.get('binding')}"
            if evidence.get("available")
            else "无"
        )
        license_name = (asset.get("license") or {}).get("declared_spdx") or "未声明"
        lines.append(
            f"| `{asset['model_id']}` | `{asset['asset_class']}` | "
            f"{_format_bool(asset['exists'])} | {version} | `{asset['resolved_path_scope']}` | "
            f"{fingerprint} | {evidence_text} | `{license_name}`（未核验） |"
        )

    lines.extend(
        [
            "",
            "## 权重指纹",
            "",
            "单文件模型按文件内容计算 SHA-256；目录模型按路径排序后，对每个文件的相对路径、"
            "字节数和文件 SHA-256 再计算 `directory_tree_sha256`。仓库原先的目录摘要只包含"
            "文件名和大小，不满足权重内容完整性要求。",
            "",
            "| Model ID | 范围 | 字节数 | SHA-256 | 与清单一致 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for asset in assets:
        if not asset.get("exists"):
            continue
        lines.append(
            f"| `{asset['model_id']}` | `{asset.get('fingerprint_scope')}` | "
            f"{_format_bytes(asset.get('bytes'))} | "
            f"`{asset.get('computed_sha256') or '未计算'}` | "
            f"{_format_bool(asset.get('hash_matches_declared'))} |"
        )

    lines.extend(
        [
            "",
            "## 运行时缓存权重",
            "",
            "| Model ID | 权重文件 | 字节数 | SHA-256 | 登记状态 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    if runtime_cache:
        for item in runtime_cache:
            lines.append(
                f"| `{item['model_id']}` | `{item['weight_path']}` | "
                f"{_format_bytes(item.get('bytes'))} | "
                f"`{item.get('weight_sha256') or '未计算'}` | 未纳入部署清单 |"
            )
    else:
        lines.append("| — | — | — | — | 当前未发现缓存权重 |")

    lines.extend(
        [
            "",
            "## 缺失与未随仓库提供的资产",
            "",
            "| Model ID | 状态 | 原因 |",
            "| --- | --- | --- |",
        ]
    )
    for asset in assets:
        if not asset.get("exists"):
            lines.append(
                f"| `{asset['model_id']}` | `missing` | `{asset.get('missing_reason')}` |"
            )
    for item in not_bundled:
        lines.append(
            f"| `{item['model_id']}` | `{item['verification_status']}` | "
            f"{item.get('availability') or 'not bundled'} |"
        )

    lines.extend(
        [
            "",
            "## 真实模型、确定性算法与接口边界",
            "",
            "- BandGap 使用真实 `band_gap_rf.pkl` 权重；独立测试集 3,415 条，R²=0.6151303，"
            "MAE=0.7307091 eV，未提供校准不确定度，训练数据许可仍待复核。",
            "- 晶体结构解析由 pymatgen 确定性完成，不是学习式结构生成模型。",
            "- MLIP 当前为 `requires_live_model`，没有真实权重，不返回能量、力或应力数值。",
            "- 主动学习复核队列当前为 `requires_live_dataset`，空队列不会写入训练集。",
            "- MatCurvs Axis、Legend、Foreground、Instance Router、Evidence Fusion 和 Curve "
            "Connection 均存在真实权重或参数文件，并保留历史推理证据；这些证据尚未绑定到正式 Release Manifest。",
            "- 两个官方 MatCurvs 权重未随公开仓库提供，不能宣称官方完整复现。",
            "- 两个 RAG 模型属于可选能力；缺失时检索回退到基础路径并保留降级原因。",
            "",
            "## 阻断项",
            "",
        ]
    )
    for blocker in model_audit.get("blockers") or []:
        lines.append(f"- `{blocker}`")
    lines.extend(
        [
            "",
            "## 复现",
            "",
            "```bash",
            '"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_audit.py --overwrite --json',
            '"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage20_wp6_model_dependencies.py',
            "```",
            "",
            "机器可读清单：`docs/release/stage20/model_asset_inventory.json`。",
        ]
    )
    return "\n".join(lines) + "\n"


def _render_runtime_markdown(runtime_audit: Mapping[str, Any]) -> str:
    env = runtime_audit["environment"]
    torch_info = env.get("torch") or {}
    components = runtime_audit.get("runtime_components") or []
    lock = runtime_audit["dependency_lock"]
    undeclared = runtime_audit.get("undeclared_runtime_imports") or []
    lines = [
        "# Stage 20 WP6.2：运行时依赖与可复现性审计",
        "",
        f"- 审计状态：`{runtime_audit['status']}`。",
        f"- 审计时间：`{runtime_audit['generated_at']}`。",
        f"- 依赖环境可直接复现：`{str(runtime_audit['dependency_reproducibility_ready']).lower()}`。",
        f"- 发布就绪：`{str(runtime_audit['release_ready']).lower()}`。",
        "- 本轮未安装、卸载或升级依赖，未启动、停止或重启服务。",
        "",
        "## 基础环境",
        "",
        "| 项目 | 当前值 |",
        "| --- | --- |",
        f"| 操作系统 | {env.get('os', {}).get('name')} |",
        f"| 内核/平台 | `{env.get('platform')}` |",
        f"| Python | `{env.get('python_version')}` / `{env.get('python_implementation')}` |",
        f"| Python 位置 | `{env.get('python_executable_scope')}`，项目内虚拟环境存在：`{_format_bool((env.get('python_executable_inside_project')))}` |",
        f"| pip | `{env.get('pip_version')}` |",
        f"| PyTorch | `{torch_info.get('version')}` |",
        f"| PyTorch CUDA | `{torch_info.get('cuda_version')}`，可用：`{str(torch_info.get('cuda_available')).lower()}` |",
        f"| cuDNN | `{torch_info.get('cudnn_version')}` |",
        f"| nvcc | `{env.get('cuda_toolkit_nvcc') or '未在 PATH 中'}` |",
    ]
    gpus = env.get("gpus") or []
    if gpus:
        for gpu in gpus:
            lines.append(
                f"| GPU {gpu.get('index')} | {gpu.get('name')}；驱动 {gpu.get('driver_version')}；"
                f"显存 {gpu.get('memory_total_mib')} MiB（空闲 {gpu.get('memory_free_mib')} MiB）；"
                f"compute capability {gpu.get('compute_capability')} |"
            )
    else:
        lines.append("| GPU | 未检测到可用 NVIDIA 设备 |")
    lines.extend(
        [
            "",
            "## 依赖声明与锁定",
            "",
            f"- 要求声明总数：{lock['requirement_declaration_count']}。",
            f"- 精确 `==` 锁定数：{lock['exact_pin_count']}。",
            f"- 范围或未锁定数：{lock['range_or_unpinned_count']}。",
            f"- 找到的依赖锁文件：`{', '.join(lock['lockfile_candidates_found']) if lock['lockfile_candidates_found'] else '无'}`。",
            f"- 依赖环境直接复现：`{str(lock['dependency_reproducibility_ready']).lower()}`。",
            "",
            "| 依赖文件 | 存在 | 声明数 | 精确锁定数 | SHA-256 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for item in runtime_audit["inventory"].get("requirements_files", []):
        lines.append(
            f"| `{item['path']}` | {_format_bool(item['exists'])} | "
            f"{item['declaration_count']} | {item['exact_pin_count']} | "
            f"`{item.get('sha256') or '—'}` |"
        )

    lines.extend(
        [
            "",
            "## 运行时代码直接导入但未在 requirements 声明的包",
            "",
            "| 模块 | 已安装版本 | 严重度 | 导入文件数 |",
            "| --- | --- | --- | --- |",
        ]
    )
    if undeclared:
        for item in undeclared:
            lines.append(
                f"| `{item['module']}` | `{item.get('installed_version')}` | "
                f"`{item.get('severity')}` | {len(item.get('import_sources') or [])} |"
            )
    else:
        lines.append("| — | — | — | — |")

    lines.extend(
        [
            "",
            "## 独立运行组件",
            "",
            "| 组件 | 可用 | 版本/提交 | 位置范围 | 可复现状态 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for component in components:
        version = component.get("version") or component.get("git_commit") or (
            component.get("python_version")
        )
        line = (
            f"| `{component['component']}` | {_format_bool(component.get('available'))} | "
            f"`{version or '—'}` | `{component.get('scope') or (component.get('configured_path') or {}).get('scope')}` | "
            f"`{component.get('reproducibility_status')}` |"
        )
        lines.append(line)

    lines.extend(
        [
            "",
            "## MatDeplot/MatCurvs 源依赖",
            "",
        ]
    )
    for item in runtime_audit["inventory"].get("local_source_dependencies") or []:
        lines.append(
            f"- `{item['module']}`：`{item['status']}`；导入 {item['direct_import_count']} 次；"
            f"提供方：{item['provided_by']}。"
        )
    if runtime_audit["inventory"].get("implicit_runtime_requirements"):
        lines.extend(["", "## 隐式运行依赖", ""])
        for item in runtime_audit["inventory"]["implicit_runtime_requirements"]:
            lines.append(
                f"- `{item['package']}`：{item['reason']}；来源 `{item['source']}`；"
                f"已安装 `{item.get('installed_version')}`；已声明：`{_format_bool(item.get('declared_in_requirements'))}`。"
            )

    lines.extend(["", "## 阻断项", ""])
    for blocker in runtime_audit.get("blockers") or []:
        lines.append(f"- `{blocker}`")
    lines.extend(["", "## 警告", ""])
    for warning in runtime_audit.get("warnings") or []:
        lines.append(f"- `{warning}`")
    lines.extend(
        [
            "",
            "## 结论边界",
            "",
            "当前有已安装依赖和可用 GPU，但这不等于可复现的发布环境。主解释器位于项目外，"
            "没有依赖锁文件，requirements 以范围约束为主，Ultralytics、jsonschema 与部分传递依赖"
            "未在 requirements 中直接声明，MatCurvs/MatDeplot 来自项目外工作区，PaddleOCR、"
            "Plottracer 和 llama-server 位于独立外部环境。发布前应按实际版本生成锁定文件并固定"
            "独立组件环境。",
            "",
            "## 复现",
            "",
            "```bash",
            '"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_audit.py --overwrite --json',
            '"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage20_wp6_model_dependencies.py',
            "```",
            "",
            "机器可读清单：`docs/release/stage20/runtime_dependency_inventory.json`。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_wp6_acceptance(
    root: Path,
    *,
    model_audit: Mapping[str, Any],
    runtime_audit: Mapping[str, Any],
    artifact_paths: Mapping[str, Path],
) -> dict[str, Any]:
    model_checks = model_audit.get("checks") or {}
    runtime_checks = runtime_audit.get("checks") or {}
    blockers = _dedupe(
        list(model_audit.get("blockers") or []) + list(runtime_audit.get("blockers") or [])
    )
    failed_checks = _dedupe(
        list(model_audit.get("failed_checks") or [])
        + list(runtime_audit.get("failed_checks") or [])
    )
    artifacts: dict[str, Any] = {}
    for key, path in artifact_paths.items():
        if key == "acceptance":
            artifacts[key] = {"path": path.relative_to(root).as_posix()}
        elif path.is_file():
            artifacts[key] = _artifact_record(root, path)
    checks = {
        "wp6_1_audit_complete": bool(model_audit.get("wp6_1_model_asset_audit_complete")),
        "wp6_2_audit_complete": bool(
            runtime_audit.get("wp6_2_runtime_dependency_audit_complete")
        ),
        "all_manifest_assets_accounted": bool(
            model_checks.get("all_manifest_assets_accounted")
        ),
        "all_existing_weights_fingerprinted": bool(
            model_checks.get("all_inventory_weights_fingerprinted")
        ),
        "missing_models_explicit": bool(model_checks.get("missing_models_explicit")),
        "no_fabricated_weight_paths": bool(model_checks.get("no_fabricated_weight_paths")),
        "capability_classes_distinguished": bool(
            model_checks.get("capability_classes_distinguished")
        ),
        "not_bundled_assets_not_claimed": bool(
            model_checks.get("not_bundled_assets_not_claimed")
        ),
        "license_status_not_overstated": bool(
            model_checks.get("license_status_not_overstated")
        ),
        "runtime_environment_captured": bool(
            runtime_checks.get("python_environment_captured")
            and runtime_checks.get("torch_cuda_environment_captured")
        ),
        "requirements_parsed": bool(runtime_checks.get("requirements_parsed")),
        "dependency_lock_status_reported": isinstance(
            runtime_audit.get("dependency_lock"), Mapping
        ),
        "runtime_components_audited": bool(
            runtime_checks.get("runtime_components_audited")
        ),
        "model_files_not_modified": bool(
            model_audit.get("model_files_modified") is False
            and runtime_audit.get("model_files_modified") is False
        ),
        "production_state_not_modified": bool(
            model_audit.get("production_state_modified") is False
            and runtime_audit.get("production_state_modified") is False
            and runtime_audit.get("service_state_modified") is False
        ),
        "no_downloads_or_training": bool(
            model_audit.get("downloads_performed") is False
            and model_audit.get("training_started") is False
            and runtime_audit.get("downloads_performed") is False
            and runtime_audit.get("training_started") is False
        ),
        "release_ready_remains_false": bool(
            model_audit.get("release_ready") is False
            and runtime_audit.get("release_ready") is False
        ),
    }
    audit_ok = all(checks.values()) and not failed_checks
    return {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": _utc_now(),
        "status": (
            "wp6_audit_complete_release_blocked"
            if audit_ok
            else "wp6_audit_incomplete_or_failed"
        ),
        "ok": audit_ok,
        "wp6_audit_complete": audit_ok,
        "wp6_1_model_asset_audit_complete": bool(
            model_audit.get("wp6_1_model_asset_audit_complete")
        ),
        "wp6_2_runtime_dependency_audit_complete": bool(
            runtime_audit.get("wp6_2_runtime_dependency_audit_complete")
        ),
        "release_ready": False,
        "production_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "model_files_modified": bool(
            model_audit.get("model_files_modified")
            or runtime_audit.get("model_files_modified")
        ),
        "dependency_reproducibility_ready": bool(
            runtime_audit.get("dependency_reproducibility_ready")
        ),
        "checks": checks,
        "failed_checks": failed_checks,
        "blockers": blockers,
        "summary": {
            "manifest_asset_count": model_audit["summary"]["manifest_asset_count"],
            "existing_manifest_asset_count": model_audit["summary"][
                "existing_manifest_asset_count"
            ],
            "missing_manifest_asset_count": model_audit["summary"][
                "missing_manifest_asset_count"
            ],
            "content_fingerprint_count": model_audit["summary"][
                "content_fingerprint_count"
            ],
            "runtime_cached_weight_asset_count": model_audit["summary"][
                "runtime_cached_weight_asset_count"
            ],
            "not_bundled_asset_count": model_audit["summary"]["not_bundled_asset_count"],
            "dependency_lock_present": runtime_audit["dependency_lock"][
                "lockfile_present"
            ],
            "undeclared_runtime_import_count": len(
                runtime_audit.get("undeclared_runtime_imports") or []
            ),
        },
        "artifacts": artifacts,
        "user_review_required": True,
    }


def run_stage20_wp6_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    final_output_dir: str | Path | None = None,
    overwrite: bool = False,
    hash_content: bool = True,
) -> dict[str, Any]:
    """Run WP6.1-WP6.2 and write the four required reports plus acceptance data."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP6Error("project_root_missing")
    layout = _resolve_output_layout(
        root,
        output_dir=output_dir,
        final_output_dir=final_output_dir,
    )
    if not overwrite:
        existing = [
            path.relative_to(root).as_posix()
            for path in layout.values()
            if path.exists()
        ]
        if existing:
            raise Stage20WP6Error(
                "output_already_exists:" + ",".join(sorted(existing))
            )

    source_before = _source_snapshot(root)
    model_audit = audit_wp6_model_assets(root, hash_content=hash_content)
    runtime_audit = audit_wp6_runtime_dependencies(root, hash_content=hash_content)

    model_inventory = model_audit["inventory"]
    runtime_inventory = runtime_audit["inventory"]
    model_markdown = _render_model_markdown(model_audit)
    runtime_markdown = _render_runtime_markdown(runtime_audit)

    wp6_1 = dict(model_audit)
    wp6_2 = dict(runtime_audit)
    wp6_1.pop("inventory", None)
    wp6_2.pop("inventory", None)
    wp6_1["inventory_file"] = (layout["model_inventory"].relative_to(root)).as_posix()
    wp6_2["inventory_file"] = (layout["runtime_inventory"].relative_to(root)).as_posix()
    wp6_1["markdown_report"] = (layout["model_markdown"].relative_to(root)).as_posix()
    wp6_2["markdown_report"] = (layout["runtime_markdown"].relative_to(root)).as_posix()

    _write_json_atomic(layout["wp6_1"], wp6_1)
    _write_json_atomic(layout["wp6_2"], wp6_2)
    _write_json_atomic(layout["model_inventory"], model_inventory)
    _write_json_atomic(layout["runtime_inventory"], runtime_inventory)
    _write_text_atomic(layout["model_markdown"], model_markdown)
    _write_text_atomic(layout["runtime_markdown"], runtime_markdown)

    acceptance = build_wp6_acceptance(
        root,
        model_audit=model_audit,
        runtime_audit=runtime_audit,
        artifact_paths=layout,
    )
    source_after = _source_snapshot(root)
    acceptance["monitored_inputs_unchanged"] = source_before == source_after
    if source_before != source_after:
        acceptance["checks"]["monitored_inputs_unchanged"] = False
        acceptance["failed_checks"] = _dedupe(
            list(acceptance.get("failed_checks") or [])
            + ["monitored_inputs_changed_during_wp6_run"]
        )
        acceptance["ok"] = False
        acceptance["wp6_audit_complete"] = False
        acceptance["status"] = "wp6_audit_incomplete_or_failed"
    _write_json_atomic(layout["acceptance"], acceptance)

    combined = {
        **acceptance,
        "artifacts": {
            **acceptance["artifacts"],
            "wp6_acceptance": {
                "path": layout["acceptance"].relative_to(root).as_posix(),
                "sha256": _sha256_file(layout["acceptance"]),
            },
        },
        "wp6_1_status": wp6_1.get("status"),
        "wp6_2_status": wp6_2.get("status"),
    }
    return combined


__all__ = [
    "ACCEPTANCE_NAME",
    "ACCEPTANCE_SCHEMA",
    "DEFAULT_FINAL_OUTPUT_DIR_REL",
    "DEFAULT_OUTPUT_DIR_REL",
    "MODEL_AUDIT_MARKDOWN_NAME",
    "MODEL_INVENTORY_NAME",
    "MODEL_INVENTORY_SCHEMA",
    "RUNTIME_AUDIT_MARKDOWN_NAME",
    "RUNTIME_INVENTORY_NAME",
    "RUNTIME_INVENTORY_SCHEMA",
    "Stage20WP6Error",
    "WP6_1_NAME",
    "WP6_1_SCHEMA",
    "WP6_2_NAME",
    "WP6_2_SCHEMA",
    "audit_wp6_model_assets",
    "audit_wp6_runtime_dependencies",
    "build_wp6_acceptance",
    "run_stage20_wp6_audit",
]
