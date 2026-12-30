"""Stage 20 WP6.4.5 read-only runtime reproducibility audit.

This module inspects already existing Python environments and pinned runtime
assets without creating virtual environments, installing packages, downloading
files, changing services, or executing model inference.  The two inventory
rounds are intentionally read-only snapshots: matching snapshots prove that
the audited state stayed stable during collection, not that a clean rebuild
was performed.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from typing import Any

from matcurvs_patch.runtime.stage20_wp6_environment import (
    DEFAULT_REPORT_DIR_REL,
    LOCK_RELS,
    TARGET_COMBINATION_REL,
    _canonical_name,
    _sha256_file,
    parse_runtime_lock,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/WP6_4_5_ENVIRONMENT_AUDIT.md")
DEFAULT_OUTPUT_DIR_REL = DEFAULT_REPORT_DIR_REL

ROUND1_JSON_NAME = "wp6_4_5_environment_inventory_round1.json"
ROUND2_JSON_NAME = "wp6_4_5_environment_inventory_round2.json"
INVENTORY_DIFF_JSON_NAME = "wp6_4_5_inventory_diff.json"
LOCKFILE_AUDIT_JSON_NAME = "wp6_4_5_lockfile_audit.json"
ASSET_INTEGRITY_JSON_NAME = "wp6_4_5_asset_integrity.json"
BOOTSTRAP_AUDIT_JSON_NAME = "wp6_4_5_bootstrap_audit.json"
ACCEPTANCE_JSON_NAME = "wp6_4_5_acceptance.json"
ARTIFACT_MANIFEST_JSON_NAME = "wp6_4_5_artifact_manifest.json"

INVENTORY_SCHEMA = "mat-ai/stage20-wp6.4.5-readonly-inventory/v1"
DIFF_SCHEMA = "mat-ai/stage20-wp6.4.5-inventory-diff/v1"
LOCK_SCHEMA = "mat-ai/stage20-wp6.4.5-lockfile-audit/v1"
ASSET_SCHEMA = "mat-ai/stage20-wp6.4.5-asset-integrity/v1"
BOOTSTRAP_SCHEMA = "mat-ai/stage20-wp6.4.5-bootstrap-audit/v1"
ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp6.4.5-acceptance/v1"
MANIFEST_SCHEMA = "mat-ai/stage20-wp6.4.5-artifact-manifest/v1"

PROFILES = ("agent_cu124", "agent_cpu", "paddleocr", "plottracer")
EXISTING_PROFILES = ("agent_cu124", "paddleocr", "plottracer")
BOOTSTRAP_PROFILE_ALIASES = {
    "agent_cpu": "agent-cpu",
    "agent_cu124": "agent-cu124",
    "paddleocr": "paddleocr",
    "plottracer": "plottracer",
}

KEY_MODULES = {
    "agent_cu124": (
        "fastapi",
        "starlette",
        "pydantic",
        "jsonschema",
        "polars",
        "pyarrow",
        "torch",
        "transformers",
        "accelerate",
        "ultralytics",
        "cv2",
    ),
    "agent_cpu": (
        "fastapi",
        "starlette",
        "pydantic",
        "jsonschema",
        "polars",
        "pyarrow",
        "torch",
        "transformers",
        "accelerate",
        "ultralytics",
        "cv2",
    ),
    "paddleocr": ("paddleocr", "paddlex", "paddle", "cv2", "numpy"),
    "plottracer": ("plottracer", "rapidocr", "onnxruntime", "cv2", "numpy"),
}

TOOLING_PACKAGES = frozenset(
    {
        "argcomplete",
        "build",
        "iniconfig",
        "ninja",
        "pip",
        "pluggy",
        "py-spy",
        "pytest",
        "pyproject-hooks",
        "setuptools",
        "uv",
        "uv-build",
        "wheel",
    }
)
PLOTTRACER_OPTIONAL_DEPENDENCIES = frozenset({"pypdfium2"})

READ_ONLY_BOUNDARIES = {
    "project_environment_created": False,
    "project_environment_deleted": False,
    "dependencies_installed": False,
    "dependencies_downloaded": False,
    "models_downloaded": False,
    "model_weights_modified": False,
    "production_config_modified": False,
    "production_service_modified": False,
    "database_modified": False,
    "training_started": False,
    "matcurvs_holdout_executed": False,
    "gpu_stress_test_executed": False,
    "cuda_inference_rechecked": False,
    "gpu_integrity_reverified": False,
    "git_mutated": False,
    "clean_rebuild_performed": False,
    "clean_rebuild_verified": False,
}

ENVIRONMENT_PROBE_PROGRAM = r"""
import contextlib
import importlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import site
import sys

SENTINEL = "__MAT_AI_WP645_JSON__"


def canonical(value):
    return re.sub(r"[-_.]+", "-", str(value)).lower()


def scope_for(value):
    try:
        path = os.path.abspath(os.fspath(value))
        prefix = os.path.abspath(sys.prefix)
        if os.path.commonpath([path, prefix]) == prefix:
            return "environment"
    except (OSError, ValueError):
        pass
    return "system_or_external"


occurrences = {}
active = {}
for distribution in metadata.distributions():
    try:
        name = canonical(distribution.metadata.get("Name", ""))
        if not name:
            continue
        raw_path = getattr(distribution, "_path", None)
        distribution_path = str(raw_path) if raw_path is not None else str(
            distribution.locate_file("")
        )
        item = {
            "version": str(distribution.version),
            "distribution_path": distribution_path,
            "origin_scope": scope_for(distribution_path),
        }
    except Exception:
        continue
    occurrences.setdefault(name, []).append(item)
    active.setdefault(name, item)

duplicates = {}
for name, items in sorted(occurrences.items()):
    if len(items) < 2:
        continue
    duplicates[name] = {
        "active": items[0],
        "shadowed": items[1:],
        "occurrence_count": len(items),
    }

requested_modules = json.loads(sys.argv[1])
module_results = {}
for module_name in requested_modules:
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            importlib.import_module(module_name)
        module_results[module_name] = {
            "imported": True,
            "error_type": None,
        }
    except Exception as exc:
        module_results[module_name] = {
            "imported": False,
            "error_type": type(exc).__name__,
        }

os_pretty_name = None
try:
    for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
        if line.startswith("PRETTY_NAME="):
            os_pretty_name = line.split("=", 1)[1].strip().strip('"')
            break
except OSError:
    pass

try:
    site_packages = sorted(set(site.getsitepackages()))
except Exception:
    site_packages = []

payload = {
    "executable": os.path.abspath(sys.executable),
    "python_version": platform.python_version(),
    "python_implementation": platform.python_implementation(),
    "sys_prefix": os.path.abspath(sys.prefix),
    "base_prefix": os.path.abspath(sys.base_prefix),
    "sys_path": [os.path.abspath(item) if item else item for item in sys.path],
    "site_packages": site_packages,
    "user_site_enabled": bool(getattr(site, "ENABLE_USER_SITE", False)),
    "platform": {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "os_pretty_name": os_pretty_name,
        "glibc_version": platform.libc_ver()[1] or None,
    },
    "pip_version": (active.get("pip") or {}).get("version"),
    "packages": dict(sorted(active.items())),
    "package_count": len(active),
    "duplicate_distributions": duplicates,
    "module_imports": module_results,
}
print(SENTINEL + json.dumps(payload, ensure_ascii=False, sort_keys=True))
"""


class Stage20WP6ReadonlyAuditError(RuntimeError):
    """Raised when the read-only audit cannot be completed safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6ReadonlyAuditError(
            f"{label}_invalid:{type(exc).__name__}"
        ) from exc
    if not isinstance(payload, dict):
        raise Stage20WP6ReadonlyAuditError(f"{label}_not_object")
    return payload


def _load_target(root: Path) -> dict[str, Any]:
    return _read_json(root / TARGET_COMBINATION_REL, label="runtime_target")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _absolute_without_resolving_symlink(path: str | Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _is_inside(path: Path, root: Path) -> bool:
    try:
        _absolute_without_resolving_symlink(path).relative_to(
            _absolute_without_resolving_symlink(root)
        )
        return True
    except ValueError:
        return False


def _parse_pyvenv_cfg(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "values": {}, "include_system_site_packages": None}
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    raw = values.get("include-system-site-packages")
    include = None if raw is None else raw.lower() == "true"
    return {
        "exists": True,
        "values": values,
        "include_system_site_packages": include,
    }


def _probe_existing_python(
    python: Path,
    modules: Sequence[str],
    *,
    timeout_seconds: int = 180,
) -> dict[str, Any]:
    interpreter = _absolute_without_resolving_symlink(python)
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        return {"ok": False, "error": "interpreter_missing_or_not_executable"}
    with tempfile.TemporaryDirectory(prefix="mat_ai_wp645_probe_") as temp:
        environment = os.environ.copy()
        environment.update(
            {
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "YOLO_CONFIG_DIR": temp,
                "XDG_CACHE_HOME": temp,
                "XDG_CONFIG_HOME": temp,
            }
        )
        try:
            completed = subprocess.run(
                [str(interpreter), "-c", ENVIRONMENT_PROBE_PROGRAM, json.dumps(list(modules))],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env=environment,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "error": type(exc).__name__}
    if completed.returncode != 0:
        return {
            "ok": False,
            "error": f"probe_exit_{completed.returncode}",
            "stderr_tail": completed.stderr[-800:],
        }
    sentinel = "__MAT_AI_WP645_JSON__"
    raw = None
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(sentinel):
            raw = line[len(sentinel) :]
            break
    if raw is None:
        return {"ok": False, "error": "probe_json_missing"}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {"ok": False, "error": "probe_json_invalid"}
    if not isinstance(payload, dict):
        return {"ok": False, "error": "probe_payload_not_object"}
    payload["ok"] = True
    return payload


def _expected_package_versions(
    profile: str, target_environment: Mapping[str, Any]
) -> dict[str, str]:
    if profile in {"agent_cu124", "agent_cpu"}:
        return {
            key: str(target_environment[key])
            for key in ("torch", "torchvision")
            if target_environment.get(key)
        }
    if profile == "paddleocr":
        mapping = {
            "paddleocr": "distribution",
            "paddlex": "paddlex",
            "paddlepaddle": "paddlepaddle",
            "numpy": "numpy",
            "opencv-contrib-python": "opencv_contrib_python",
        }
    else:
        mapping = {
            "rapidocr": "rapidocr",
            "onnxruntime": "onnxruntime",
            "opencv-python": "opencv_python",
            "numpy": "numpy",
        }
    return {
        package: str(target_environment[field])
        for package, field in mapping.items()
        if target_environment.get(field)
    }


def _difference_category(
    name: str,
    *,
    profile: str,
    direction: str,
    observed: Mapping[str, Any] | None = None,
) -> tuple[str, bool]:
    if name == "pip" or name in TOOLING_PACKAGES:
        return "expected_tooling", False
    if profile == "plottracer" and name == "plottracer":
        return "external_runtime", False
    if profile == "plottracer" and name in PLOTTRACER_OPTIONAL_DEPENDENCIES:
        return "optional_dependency", False
    if (
        direction == "extra"
        and observed is not None
        and observed.get("origin_scope") == "system_or_external"
    ):
        return "system_dependency", False
    if direction == "missing":
        return "missing_dependency", True
    if direction == "version_mismatch":
        return "version_mismatch", True
    return "unexpected_extra", False


def _difference_recommendation(category: str) -> str:
    recommendations = {
        "expected_tooling": (
            "属于预期安装工具元数据，不改变已锁定的运行时闭包。"
        ),
        "optional_dependency": (
            "保留在必需运行时闭包之外；若启用对应可选能力，再单独固定版本。"
        ),
        "system_dependency": (
            "记录为显式主机依赖，或在发布前与受控环境隔离。"
        ),
        "external_runtime": (
            "通过固定的源码提交或源码树摘要核验该组件，而不是依赖 pip wheel 哈希。"
        ),
        "missing_dependency": (
            "在受控环境中安装锁定的精确版本，或将受影响能力标记为不可用。"
        ),
        "version_mismatch": (
            "在受控环境中使用锁定的精确版本；修正前不得宣称运行时闭包已验证。"
        ),
        "unexpected_extra": (
            "从受控环境中移除，或在发布前明确分类并固定版本。"
        ),
        "unresolved": "发布前需要人工复核。",
    }
    return recommendations.get(category, recommendations["unresolved"])


def compare_environment_to_lock(
    *,
    profile: str,
    packages: Mapping[str, Mapping[str, Any]],
    lock_packages: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare path-resolved package metadata with a hash-pinned lock.

    The comparison uses the first distribution visible on ``sys.path`` for each
    canonical name.  Shadowed duplicate distributions are reported separately
    instead of being mistaken for active package versions.
    """
    locked = {
        _canonical_name(name): str((item or {}).get("version") or "")
        for name, item in lock_packages.items()
    }
    observed = {
        _canonical_name(name): dict(item or {})
        for name, item in packages.items()
    }
    missing: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    extras: list[dict[str, Any]] = []

    for name in sorted(set(locked) - set(observed)):
        category, affects_runtime = _difference_category(
            name, profile=profile, direction="missing"
        )
        missing.append(
            {
                "package": name,
                "expected": locked[name],
                "actual": None,
                "environment": profile,
                "category": category,
                "affects_runtime": affects_runtime,
                "recommendation": _difference_recommendation(category),
            }
        )

    for name in sorted(set(locked) & set(observed)):
        actual = str(observed[name].get("version") or "")
        if actual == locked[name]:
            continue
        category, affects_runtime = _difference_category(
            name,
            profile=profile,
            direction="version_mismatch",
            observed=observed[name],
        )
        mismatches.append(
            {
                "package": name,
                "expected": locked[name],
                "actual": actual,
                "environment": profile,
                "category": category,
                "affects_runtime": affects_runtime,
                "recommendation": _difference_recommendation(category),
                "origin_scope": observed[name].get("origin_scope"),
                "distribution_path": observed[name].get("distribution_path"),
            }
        )

    for name in sorted(set(observed) - set(locked)):
        category, affects_runtime = _difference_category(
            name,
            profile=profile,
            direction="extra",
            observed=observed[name],
        )
        extras.append(
            {
                "package": name,
                "expected": None,
                "actual": str(observed[name].get("version") or ""),
                "environment": profile,
                "category": category,
                "affects_runtime": affects_runtime,
                "recommendation": _difference_recommendation(category),
                "origin_scope": observed[name].get("origin_scope"),
                "distribution_path": observed[name].get("distribution_path"),
            }
        )

    differences = [*missing, *mismatches, *extras]
    category_counts = dict(sorted(Counter(item["category"] for item in differences).items()))
    runtime_differences = [item for item in differences if item["affects_runtime"]]
    unexpected_extras = [
        item for item in extras if item["category"] == "unexpected_extra"
    ]
    return {
        "locked_package_count": len(locked),
        "observed_package_count": len(observed),
        "missing": missing,
        "version_mismatches": mismatches,
        "extra_packages": extras,
        "difference_count": len(differences),
        "category_counts": category_counts,
        "runtime_difference_count": len(runtime_differences),
        "runtime_closure_matches": not runtime_differences,
        "lock_exact_match": not differences,
        "unexpected_extra_count": len(unexpected_extras),
        "unexpected_extras": unexpected_extras,
    }


def _read_runtime_config(root: Path) -> dict[str, Any]:
    selected_name = "config.json" if (root / "config.json").is_file() else "config.example.json"
    path = root / selected_name
    if not path.is_file():
        return {
            "source": "missing",
            "path": selected_name,
            "sha256": None,
            "fields": {},
        }
    payload = _read_json(path, label="runtime_config")
    matcurvs = payload.get("matcurvs") if isinstance(payload.get("matcurvs"), dict) else {}
    llama = payload.get("llama_server") if isinstance(payload.get("llama_server"), dict) else {}
    fields = {
        "paddle_ocr_python": matcurvs.get("paddle_ocr_python"),
        "paddle_ocr_det_model": matcurvs.get("paddle_ocr_det_model"),
        "paddle_ocr_rec_model": matcurvs.get("paddle_ocr_rec_model"),
        "paddle_ocr_cache_home": matcurvs.get("paddle_ocr_cache_home"),
        "rapid_ocr_python": matcurvs.get("rapid_ocr_python"),
        "plottracer_bin": matcurvs.get("plottracer_bin"),
        "llama_server_bin": llama.get("bin"),
    }
    return {
        "source": "runtime_config" if selected_name == "config.json" else "example_config",
        "path": selected_name,
        "sha256": _sha256_file(path),
        "fields": fields,
    }


def _resolve_config_path(root: Path, value: object) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = Path(value).expanduser()
    return _absolute_without_resolving_symlink(raw if raw.is_absolute() else root / raw)


def _fingerprint_paddle_weights(cache_dir: Path) -> list[dict[str, Any]]:
    models = (
        ("PP-OCRv5_server_det", "inference.pdiparams", "text_detection"),
        ("PP-OCRv5_server_rec", "inference.pdiparams", "text_recognition"),
        (
            "PP-LCNet_x1_0_textline_ori",
            "inference.pdiparams",
            "textline_orientation",
        ),
    )
    results: list[dict[str, Any]] = []
    for model_name, weight_name, role in models:
        model_dir = cache_dir / "official_models" / model_name
        weight = model_dir / weight_name
        config = model_dir / "inference.yml"
        results.append(
            {
                "model": model_name,
                "role": role,
                "weight_path": weight.as_posix(),
                "weight_exists": weight.is_file(),
                "weight_size_bytes": weight.stat().st_size if weight.is_file() else None,
                "weight_sha256": _sha256_file(weight) if weight.is_file() else None,
                "config_path": config.as_posix(),
                "config_exists": config.is_file(),
                "config_size_bytes": config.stat().st_size if config.is_file() else None,
                "config_sha256": _sha256_file(config) if config.is_file() else None,
            }
        )
    return results


def _script_shebang(path: Path) -> str | None:
    try:
        first = path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    if not first.startswith("#!"):
        return None
    return first[2:].strip().split()[0] if first[2:].strip() else None


def _git_state(root: Path) -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        branch = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain=v1"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "error": type(exc).__name__}
    if head.returncode != 0 or status.returncode != 0:
        return {"available": False, "error": "git_command_failed"}
    lines = [line for line in status.stdout.splitlines() if line]
    return {
        "available": True,
        "head": head.stdout.strip(),
        "branch": branch.stdout.strip() if branch.returncode == 0 else None,
        "worktree_clean": not lines,
        "status_entry_count": len(lines),
        "status_sha256": hashlib.sha256(
            ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
        ).hexdigest(),
    }


def audit_lockfiles(root: str | Path) -> dict[str, Any]:
    """Parse and validate all four runtime lock files without modifying them."""
    project_root = Path(root).expanduser().resolve()
    target = _load_target(project_root)
    environments = target.get("environments") or {}
    parsed = {
        profile: parse_runtime_lock(project_root / LOCK_RELS[profile])
        for profile in PROFILES
    }
    lock_reports: dict[str, Any] = {}
    all_canonical = True
    all_target_paths = True
    all_target_pins = True
    for profile in PROFILES:
        lock = parsed[profile]
        target_environment = environments.get(profile) or {}
        packages = lock.get("packages") or {}
        canonical_ok = all(
            _canonical_name(item.get("name") or "") == canonical
            for canonical, item in packages.items()
        )
        all_canonical = all_canonical and canonical_ok
        target_lock_matches = (
            target_environment.get("lock_file") == LOCK_RELS[profile].as_posix()
        )
        all_target_paths = all_target_paths and target_lock_matches
        expected_versions = _expected_package_versions(profile, target_environment)
        version_alignment = {
            package: {
                "target": version,
                "lock": (packages.get(package) or {}).get("version"),
                "matches": (packages.get(package) or {}).get("version") == version,
            }
            for package, version in sorted(expected_versions.items())
        }
        target_pins_match = all(item["matches"] for item in version_alignment.values())
        all_target_pins = all_target_pins and target_pins_match
        total = lock.get("package_count", 0)
        exact_count = sum(1 for item in packages.values() if item.get("version"))
        hashed_count = sum(1 for item in packages.values() if item.get("hashes"))
        duplicates = sorted(
            issue.split(":", 1)[1]
            for issue in lock.get("issues") or []
            if issue.startswith("duplicate_package:")
        )
        lock_reports[profile] = {
            "path": LOCK_RELS[profile].as_posix(),
            "exists": bool(lock.get("exists")),
            "sha256": lock.get("sha256"),
            "python_target": target_environment.get("python"),
            "package_count": total,
            "hash_count": lock.get("hash_count", 0),
            "locked_version_count": exact_count,
            "hashed_package_count": hashed_count,
            "version_pin_rate": (
                round(exact_count / total, 6) if total else 0.0
            ),
            "hash_coverage_rate": (
                round(hashed_count / total, 6) if total else 0.0
            ),
            "all_exact": bool(lock.get("all_exact")),
            "all_hashed": bool(lock.get("all_hashed")),
            "package_names_normalized": canonical_ok,
            "duplicate_packages": duplicates,
            "issues": list(lock.get("issues") or []),
            "extra_index_urls": list(lock.get("extra_index_urls") or []),
            "target_lock_matches": target_lock_matches,
            "target_version_alignment": version_alignment,
            "target_versions_match": target_pins_match,
        }

    cpu_packages = set((parsed["agent_cpu"].get("packages") or {}).keys())
    cu_packages = set((parsed["agent_cu124"].get("packages") or {}).keys())
    cpu_nvidia_prefix = sorted(name for name in cpu_packages if name.startswith("nvidia-"))
    cpu_cuda_runtime = sorted(
        name
        for name in cpu_nvidia_prefix
        if name != "nvidia-ml-py"
    ) + sorted(name for name in cpu_packages if name == "triton")
    cu_cuda_runtime = sorted(
        name
        for name in cu_packages
        if (name.startswith("nvidia-") and name != "nvidia-ml-py") or name == "triton"
    )
    cu_only = sorted(cu_packages - cpu_packages)
    cpu_only = sorted(cpu_packages - cu_packages)

    historical_path = (
        project_root
        / DEFAULT_OUTPUT_DIR_REL
        / "wp6_4_environment_reproducibility.json"
    )
    historical: dict[str, Any] | None = None
    if historical_path.is_file():
        old = _read_json(historical_path, label="historical_environment_report")
        old_summary = old.get("summary") or {}
        old_cpu_lock = ((old.get("locks") or {}).get("agent_cpu") or {})
        historical = {
            "path": historical_path.relative_to(project_root).as_posix(),
            "sha256": _sha256_file(historical_path),
            "generated_at": old.get("generated_at"),
            "recorded_agent_cpu_package_count": old_summary.get(
                "agent_cpu_package_count"
            ),
            "recorded_lock_hash_count": old_summary.get("lock_hash_count"),
            "recorded_agent_cpu_lock_sha256": old_cpu_lock.get("sha256"),
            "current_agent_cpu_package_count": lock_reports["agent_cpu"][
                "package_count"
            ],
            "current_lock_hash_count": sum(
                item["hash_count"] for item in lock_reports.values()
            ),
            "current_agent_cpu_lock_sha256": lock_reports["agent_cpu"]["sha256"],
            "current_counts_differ_from_historical_report": (
                old_summary.get("agent_cpu_package_count")
                != lock_reports["agent_cpu"]["package_count"]
                or old_summary.get("lock_hash_count")
                != sum(item["hash_count"] for item in lock_reports.values())
            ),
        }

    checks = {
        "all_four_files_exist": all(item["exists"] for item in lock_reports.values()),
        "all_packages_exactly_pinned": all(
            item["all_exact"] for item in lock_reports.values()
        ),
        "all_packages_have_sha256": all(
            item["all_hashed"] for item in lock_reports.values()
        ),
        "no_duplicate_or_other_lock_issues": all(
            not item["issues"] for item in lock_reports.values()
        ),
        "all_package_names_normalized": all_canonical,
        "lock_paths_match_runtime_targets": all_target_paths,
        "lock_versions_match_runtime_targets": all_target_pins,
        "cpu_lock_has_no_cuda_runtime_or_triton": not cpu_cuda_runtime,
        "cuda_lock_declares_cuda_runtime": bool(cu_cuda_runtime),
        "cuda_lock_torch_is_cu124": (
            (parsed["agent_cu124"].get("packages", {}).get("torch") or {}).get(
                "version"
            )
            == "2.5.1+cu124"
        ),
        "cpu_lock_torch_is_cpu": (
            (parsed["agent_cpu"].get("packages", {}).get("torch") or {}).get(
                "version"
            )
            == "2.5.1+cpu"
        ),
    }
    return {
        "schema_version": LOCK_SCHEMA,
        "ok": all(checks.values()),
        "scope": list(PROFILES),
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "summary": {
            "lock_file_count": len(lock_reports),
            "package_entry_count": sum(
                item["package_count"] for item in lock_reports.values()
            ),
            "sha256_hash_target_count": sum(
                item["hash_count"] for item in lock_reports.values()
            ),
            "all_exact": all(item["all_exact"] for item in lock_reports.values()),
            "all_hashed": all(item["all_hashed"] for item in lock_reports.values()),
        },
        "locks": lock_reports,
        "cpu_cuda_boundary": {
            "cpu_nvidia_prefixed_packages": cpu_nvidia_prefix,
            "cpu_nvidia_ml_py_present": "nvidia-ml-py" in cpu_nvidia_prefix,
            "cpu_nvidia_ml_py_runtime_classification": "diagnostic_client_not_cuda_runtime",
            "cpu_cuda_runtime_packages": cpu_cuda_runtime,
            "cpu_triton_present": "triton" in cpu_packages,
            "cuda_only_package_count": len(cu_only),
            "cpu_only_package_count": len(cpu_only),
            "cuda_only_packages": cu_only,
            "cpu_only_packages": cpu_only,
            "cuda_runtime_packages": cu_cuda_runtime,
        },
        "historical_report_reference": historical,
        "interpretation": (
            "nvidia-ml-py is a pure Python NVML client and is not marked as a CUDA runtime wheel; "
            "the CPU lock has no nvidia-*-cu12 runtime, torch CUDA wheel, or triton."
        ),
    }


def _environment_record(
    project_root: Path,
    profile: str,
    *,
    interpreter: str | Path | None,
    expected: Mapping[str, Any],
    lock: Mapping[str, Any],
    target_platform: Mapping[str, Any],
) -> dict[str, Any]:
    expected_python = str(expected.get("python") or "")
    if interpreter is None:
        return {
            "profile": profile,
            "available": False,
            "reason": "no_existing_environment_path_supplied",
            "expected_python": expected_python,
            "expected_environment_relative": expected.get("environment"),
            "lock_file": {
                "path": lock.get("path"),
                "sha256": lock.get("sha256"),
                "package_count": lock.get("package_count"),
            },
        }
    python = _absolute_without_resolving_symlink(interpreter)
    if not python.is_file():
        return {
            "profile": profile,
            "available": False,
            "reason": "existing_interpreter_missing",
            "interpreter_path": python.as_posix(),
            "expected_python": expected_python,
            "lock_file": {
                "path": lock.get("path"),
                "sha256": lock.get("sha256"),
                "package_count": lock.get("package_count"),
            },
        }
    probe = _probe_existing_python(python, KEY_MODULES.get(profile, ()))
    if probe.get("ok") is not True:
        return {
            "profile": profile,
            "available": False,
            "reason": "probe_failed",
            "interpreter_path": python.as_posix(),
            "probe_error": probe.get("error"),
            "expected_python": expected_python,
        }
    pyvenv_cfg = _parse_pyvenv_cfg(python.parent.parent / "pyvenv.cfg")
    comparison = compare_environment_to_lock(
        profile=profile,
        packages=probe.get("packages") or {},
        lock_packages=lock.get("packages") or {},
    )
    actual_platform = probe.get("platform") or {}
    platform_matches = (
        actual_platform.get("os_pretty_name") == target_platform.get("os")
        and actual_platform.get("machine") == target_platform.get("machine")
        and actual_platform.get("glibc_version") == target_platform.get("glibc")
    )
    module_imports = probe.get("module_imports") or {}
    return {
        "profile": profile,
        "available": True,
        "expected_python": expected_python,
        "python_version": probe.get("python_version"),
        "python_implementation": probe.get("python_implementation"),
        "python_matches_target": probe.get("python_version") == expected_python,
        "pip_version": probe.get("pip_version"),
        "interpreter_path": python.as_posix(),
        "interpreter_resolved_path": python.resolve().as_posix(),
        "interpreter_scope": (
            "project" if _is_inside(python, project_root) else "external"
        ),
        "sys_prefix": probe.get("sys_prefix"),
        "base_prefix": probe.get("base_prefix"),
        "site_packages": probe.get("site_packages") or [],
        "sys_path": probe.get("sys_path") or [],
        "user_site_enabled": probe.get("user_site_enabled"),
        "pyvenv_cfg": pyvenv_cfg,
        "system_site_packages_enabled": pyvenv_cfg.get(
            "include_system_site_packages"
        ),
        "platform": actual_platform,
        "platform_matches_target": platform_matches,
        "package_count": probe.get("package_count", 0),
        "packages": probe.get("packages") or {},
        "duplicate_distribution_count": len(
            probe.get("duplicate_distributions") or {}
        ),
        "duplicate_distributions": probe.get("duplicate_distributions") or {},
        "key_module_imports": module_imports,
        "all_key_modules_imported": all(
            bool(item.get("imported")) for item in module_imports.values()
        )
        and bool(module_imports),
        "lock_file": {
            "path": lock.get("path"),
            "sha256": lock.get("sha256"),
            "package_count": lock.get("package_count"),
            "hash_count": lock.get("hash_count"),
        },
        "lock_comparison": comparison,
        "isolation_notes": (
            [
                "shared external environment",
                "include-system-site-packages=true",
                "active package resolution follows sys.path order; shadowed duplicates are recorded separately",
            ]
            if profile == "agent_cu124" and pyvenv_cfg.get("include_system_site_packages")
            else []
        ),
    }


def _agent_cpu_lock_only_record(
    project_root: Path,
    *,
    expected: Mapping[str, Any],
    lock: Mapping[str, Any],
) -> dict[str, Any]:
    environment_relative = str(expected.get("environment") or ".venv")
    candidate = project_root / environment_relative / "bin" / "python"
    packages = lock.get("packages") or {}
    cuda_packages = sorted(
        name
        for name in packages
        if (name.startswith("nvidia-") and name != "nvidia-ml-py") or name == "triton"
    )
    previous_report_path = (
        project_root
        / DEFAULT_OUTPUT_DIR_REL
        / "wp6_4_environment_reproducibility.json"
    )
    previous_closure: dict[str, Any] = {
        "available": False,
        "path": previous_report_path.relative_to(project_root).as_posix(),
    }
    if previous_report_path.is_file():
        previous_report = _read_json(
            previous_report_path, label="previous_environment_closure"
        )
        previous_closure = {
            "available": True,
            "path": previous_report_path.relative_to(project_root).as_posix(),
            "sha256": _sha256_file(previous_report_path),
            "generated_at": previous_report.get("generated_at"),
            "status": previous_report.get("status"),
            "closure_checks": previous_report.get("closure_checks") or {},
        }
    return {
        "profile": "agent_cpu",
        "available": False,
        "reason": "no_existing_standalone_cpu_environment",
        "expected_interpreter_path": candidate.as_posix(),
        "expected_python": expected.get("python"),
        "lock_file": {
            "path": lock.get("path"),
            "sha256": lock.get("sha256"),
            "package_count": lock.get("package_count"),
            "hash_count": lock.get("hash_count"),
        },
        "static_checks": {
            "lock_exists": bool(lock.get("exists")),
            "lock_all_exact": bool(lock.get("all_exact")),
            "lock_all_hashed": bool(lock.get("all_hashed")),
            "torch_pin_matches_target": (
                (packages.get("torch") or {}).get("version") == expected.get("torch")
            ),
            "torchvision_pin_matches_target": (
                (packages.get("torchvision") or {}).get("version")
                == expected.get("torchvision")
            ),
            "no_cuda_runtime_or_triton": not cuda_packages,
            "environment_created": candidate.exists(),
        },
        "cuda_runtime_packages_in_lock": cuda_packages,
        "previous_closure_evidence": previous_closure,
        "note": (
            "Per WP6.4.5 read-only rules, no CPU environment was created; this profile is "
            "checked through its lock file, target declaration, bootstrap dry-run, and "
            "any previously recorded closure evidence."
        ),
    }


def collect_inventory_snapshot(
    project_root: str | Path,
    *,
    agent_python: str | Path | None,
    paddle_python: str | Path | None,
    plottracer_python: str | Path | None,
    matcurvs_repo: str | Path,
    llama_source: str | Path,
    llama_binary: str | Path,
    llama_build_dir: str | Path | None,
    paddle_cache: str | Path,
    plottracer_source: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    target = _load_target(root)
    environments = target.get("environments") or {}
    target_platform = target.get("platform") or {}
    lock_audit = audit_lockfiles(root)
    parsed_locks = {
        profile: parse_runtime_lock(root / LOCK_RELS[profile])
        for profile in PROFILES
    }
    records: dict[str, Any] = {}
    records["agent_cu124"] = _environment_record(
        root,
        "agent_cu124",
        interpreter=agent_python,
        expected=environments.get("agent_cu124") or {},
        lock=parsed_locks["agent_cu124"],
        target_platform=target_platform,
    )
    records["agent_cpu"] = _agent_cpu_lock_only_record(
        root,
        expected=environments.get("agent_cpu") or {},
        lock=parsed_locks["agent_cpu"],
    )
    records["paddleocr"] = _environment_record(
        root,
        "paddleocr",
        interpreter=paddle_python,
        expected=environments.get("paddleocr") or {},
        lock=parsed_locks["paddleocr"],
        target_platform=target_platform,
    )
    records["plottracer"] = _environment_record(
        root,
        "plottracer",
        interpreter=plottracer_python,
        expected=environments.get("plottracer") or {},
        lock=parsed_locks["plottracer"],
        target_platform=target_platform,
    )
    asset_integrity = collect_asset_integrity(
        root,
        matcurvs_repo=matcurvs_repo,
        llama_source=llama_source,
        llama_binary=llama_binary,
        llama_build_dir=llama_build_dir,
        paddle_python=paddle_python,
        plottracer_python=plottracer_python,
        paddle_cache=paddle_cache,
        plottracer_source=plottracer_source,
    )
    payload: dict[str, Any] = {
        "schema_version": INVENTORY_SCHEMA,
        "audit_mode": "read_only_existing_environment",
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "os_pretty_name": next(
                (
                    line.split("=", 1)[1].strip().strip('"')
                    for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines()
                    if line.startswith("PRETTY_NAME=")
                ),
                None,
            ),
            "glibc_version": platform.libc_ver()[1] or None,
            "audit_process_python": platform.python_version(),
        }
        if Path("/etc/os-release").is_file()
        else {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "glibc_version": platform.libc_ver()[1] or None,
            "audit_process_python": platform.python_version(),
        },
        "project_git": _git_state(root),
        "project_environment_presence": {
            ".venv": (root / ".venv").is_dir(),
            ".venv-paddle": (root / ".venv-paddle").is_dir(),
            ".venv-plottracer": (root / ".venv-plottracer").is_dir(),
        },
        "runtime_target": {
            "path": TARGET_COMBINATION_REL.as_posix(),
            "sha256": _sha256_file(root / TARGET_COMBINATION_REL),
            "platform": target_platform,
            "hardware_reference": target.get("hardware_reference") or {},
        },
        "locks": lock_audit,
        "environments": records,
        "assets": asset_integrity,
        "boundaries": READ_ONLY_BOUNDARIES,
    }
    payload["snapshot_sha256"] = _canonical_json_sha256(payload)
    return payload


def collect_asset_integrity(
    project_root: str | Path,
    *,
    matcurvs_repo: str | Path,
    llama_source: str | Path,
    llama_binary: str | Path,
    llama_build_dir: str | Path | None,
    paddle_python: str | Path | None,
    plottracer_python: str | Path | None,
    paddle_cache: str | Path,
    plottracer_source: str | Path,
) -> dict[str, Any]:
    from matcurvs_patch.runtime.stage20_wp6_components import audit_wp6_4_components

    root = Path(project_root).expanduser().resolve()
    matcurvs_path = Path(matcurvs_repo).expanduser().resolve()
    llama_source_path = Path(llama_source).expanduser().resolve()
    llama_binary_path = Path(llama_binary).expanduser().resolve()
    llama_build_path = (
        Path(llama_build_dir).expanduser().resolve()
        if llama_build_dir is not None
        else None
    )
    paddle_cache_path = Path(paddle_cache).expanduser().resolve()
    plottracer_source_path = Path(plottracer_source).expanduser().resolve()
    component_report = audit_wp6_4_components(
        root,
        matcurvs_repo=matcurvs_path,
        llama_source=llama_source_path,
        llama_binary=llama_binary_path,
        llama_build_dir=llama_build_path,
        paddle_python=paddle_python,
        plottracer_python=plottracer_python,
        paddle_cache=paddle_cache_path,
        plottracer_source=plottracer_source_path,
    )
    component_report.pop("generated_at", None)
    config = _read_runtime_config(root)
    config_fields = config.get("fields") or {}
    paddle_config_cache = _resolve_config_path(
        root, config_fields.get("paddle_ocr_cache_home")
    )
    plottracer_cli = _resolve_config_path(root, config_fields.get("plottracer_bin"))
    plottracer_cli_interpreter = (
        _script_shebang(plottracer_cli.resolve()) if plottracer_cli else None
    )
    config_checks: dict[str, bool] = {}
    if config.get("source") == "runtime_config":
        config_checks = {
            "paddle_python_matches_runtime_config": (
                _resolve_config_path(root, config_fields.get("paddle_ocr_python"))
                == (
                    _absolute_without_resolving_symlink(paddle_python)
                    if paddle_python is not None
                    else None
                )
            ),
            "paddle_cache_matches_runtime_config": (
                paddle_config_cache == paddle_cache_path
            ),
            "paddle_det_model_matches_target": (
                config_fields.get("paddle_ocr_det_model")
                == "PP-OCRv5_server_det"
            ),
            "paddle_rec_model_matches_target": (
                config_fields.get("paddle_ocr_rec_model")
                == "PP-OCRv5_server_rec"
            ),
            "plottracer_python_matches_runtime_config": (
                _resolve_config_path(root, config_fields.get("rapid_ocr_python"))
                == (
                    _absolute_without_resolving_symlink(plottracer_python)
                    if plottracer_python is not None
                    else None
                )
            ),
            "plottracer_cli_matches_runtime_config": (
                plottracer_cli is not None
                and plottracer_cli.exists()
                and plottracer_cli.resolve() == Path(plottracer_cli).resolve()
            ),
            "plottracer_cli_shebang_matches_environment": (
                plottracer_cli_interpreter is not None
                and Path(plottracer_cli_interpreter).resolve()
                == (
                    _absolute_without_resolving_symlink(plottracer_python).resolve()
                    if plottracer_python is not None
                    else None
                )
            ),
            "llama_binary_matches_runtime_config": (
                _resolve_config_path(root, config_fields.get("llama_server_bin"))
                == llama_binary_path
            ),
        }
    project_paddle_cache = root / "data/cache/paddlex"
    project_cache_weights = _fingerprint_paddle_weights(project_paddle_cache)
    configured_cache_weights = _fingerprint_paddle_weights(paddle_cache_path)
    project_cache_matches_configured = bool(project_cache_weights) and all(
        left.get("weight_sha256")
        and left.get("weight_sha256") == right.get("weight_sha256")
        and left.get("config_sha256") == right.get("config_sha256")
        for left, right in zip(project_cache_weights, configured_cache_weights)
    )
    checks = {
        **dict(component_report.get("checks") or {}),
        "runtime_config_alignment": all(config_checks.values())
        if config_checks
        else None,
        "project_paddle_cache_copy_matches_configured_cache": project_cache_matches_configured,
    }
    hard_failed = [name for name, value in checks.items() if value is False]
    return {
        "ok": not hard_failed and component_report.get("ok") is True,
        "checks": checks,
        "failed_checks": hard_failed,
        "summary": component_report.get("summary") or {},
        "observed_paths": {
            "matcurvs_repo": matcurvs_path.as_posix(),
            "llama_source": llama_source_path.as_posix(),
            "llama_binary": llama_binary_path.as_posix(),
            "llama_build_dir": llama_build_path.as_posix() if llama_build_path else None,
            "paddle_python": (
                _absolute_without_resolving_symlink(paddle_python).as_posix()
                if paddle_python is not None
                else None
            ),
            "paddle_cache": paddle_cache_path.as_posix(),
            "plottracer_python": (
                _absolute_without_resolving_symlink(plottracer_python).as_posix()
                if plottracer_python is not None
                else None
            ),
            "plottracer_source": plottracer_source_path.as_posix(),
            "plottracer_cli": plottracer_cli.as_posix() if plottracer_cli else None,
        },
        "config_alignment": {
            "config": config,
            "checks": config_checks,
            "runtime_config_available": config.get("source") == "runtime_config",
        },
        "paddle_cache_fingerprints": {
            "configured": configured_cache_weights,
            "project_copy": project_cache_weights,
            "project_copy_matches_configured": project_cache_matches_configured,
        },
        "components": component_report.get("components") or {},
        "component_report_checks": component_report.get("checks") or {},
        "limitations": [
            "Plottracer's local source snapshot has no .git metadata; the commit identity is recorded from runtime-targets.json and the source is anchored by its stable tree SHA-256.",
            "No upstream network fetch or model inference was performed in this audit.",
        ],
    }


def _load_bootstrap_module(root: Path) -> Any:
    script = root / "scripts/bootstrap_runtime_env.py"
    if not script.is_file():
        raise Stage20WP6ReadonlyAuditError("bootstrap_script_missing")
    spec = importlib.util.spec_from_file_location("mat_ai_bootstrap_audit", script)
    if spec is None or spec.loader is None:
        raise Stage20WP6ReadonlyAuditError("bootstrap_import_spec_failed")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _environment_presence(root: Path) -> dict[str, bool]:
    return {
        ".venv": (root / ".venv").is_dir(),
        ".venv-paddle": (root / ".venv-paddle").is_dir(),
        ".venv-plottracer": (root / ".venv-plottracer").is_dir(),
    }


def _run_bootstrap_dry_run(
    root: Path,
    *,
    alias: str,
    python312: str | Path | None,
    python314: str | Path | None,
) -> dict[str, Any]:
    script = root / "scripts/bootstrap_runtime_env.py"
    command = [
        sys.executable,
        str(script),
        "--root",
        str(root),
        "--profile",
        alias,
        "--dry-run",
        "--recreate",
        "--json",
    ]
    if python312 is not None:
        command.extend(["--python312", str(python312)])
    if python314 is not None:
        command.extend(["--python314", str(python314)])
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": type(exc).__name__, "commands": []}
    if completed.returncode != 0:
        return {
            "ok": False,
            "error": f"dry_run_exit_{completed.returncode}",
            "stderr_tail": completed.stderr[-800:],
            "commands": [],
        }
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "error": "dry_run_json_invalid", "commands": []}
    if not isinstance(payload, dict) or payload.get("status") != "dry_run":
        return {"ok": False, "error": "dry_run_status_invalid", "commands": []}
    return {"ok": True, **payload}


def audit_bootstrap_plan(
    project_root: str | Path,
    *,
    python312: str | Path | None = None,
    python314: str | Path | None = None,
    execute_dry_run: bool = True,
) -> dict[str, Any]:
    """Static and dry-run audit of the controlled environment bootstrap."""
    root = Path(project_root).expanduser().resolve()
    script_path = root / "scripts/bootstrap_runtime_env.py"
    module = _load_bootstrap_module(root)
    target = _load_target(root)
    source = script_path.read_text(encoding="utf-8")
    target_environments = target.get("environments") or {}

    accepted_profiles: dict[str, dict[str, Any]] = {}
    for profile, alias in BOOTSTRAP_PROFILE_ALIASES.items():
        definition = target_environments.get(profile) or {}
        lock_rel = LOCK_RELS[profile].as_posix()
        alias_profiles = list((getattr(module, "PROFILE_ALIASES") or {}).get(alias) or ())
        accepted_profiles[profile] = {
            "alias": alias,
            "alias_profiles": alias_profiles,
            "target_lock_file": definition.get("lock_file"),
            "lock_file_matches_target": definition.get("lock_file") == lock_rel,
            "lock_exists": (root / lock_rel).is_file(),
            "python_target": definition.get("python"),
        }

    path_rejection: dict[str, bool] = {}
    try:
        module._environment_path(root, ".venv")
        path_rejection["accepts_project_relative_environment"] = True
    except Exception:
        path_rejection["accepts_project_relative_environment"] = False
    for label, candidate in (
        ("rejects_absolute_external_path", "/tmp/not-a-project-environment"),
        ("rejects_parent_escape_path", "../outside-project"),
    ):
        try:
            module._environment_path(root, candidate)
            path_rejection[label] = False
        except Exception:
            path_rejection[label] = True

    dry_runs: dict[str, Any] = {}
    presence_before = _environment_presence(root)
    if execute_dry_run:
        for profile, alias in BOOTSTRAP_PROFILE_ALIASES.items():
            result = _run_bootstrap_dry_run(
                root,
                alias=alias,
                python312=python312,
                python314=python314,
            )
            commands = [str(item) for item in result.get("commands") or []]
            lock_rel = LOCK_RELS[profile].as_posix()
            require_hashes_count = sum("--require-hashes" in item for item in commands)
            lock_commands = [item for item in commands if lock_rel in item]
            dry_runs[profile] = {
                "ok": bool(result.get("ok")),
                "status": result.get("status"),
                "error": result.get("error"),
                "commands": commands,
                "require_hashes_command_count": require_hashes_count,
                "exact_lock_install_present": bool(lock_commands),
                "exact_lock_install_uses_require_hashes": bool(lock_commands)
                and all("--require-hashes" in item for item in lock_commands),
            }
    presence_after = _environment_presence(root)

    source_checks = {
        "require_hashes_literal_present": "--require-hashes" in source,
        "preinstall_uses_require_hashes": (
            '"--require-hashes"' in source and "--no-deps" in source
        ),
        "exact_lock_uses_require_hashes": (
            '"--require-hashes"' in source and '"-r"' in source
        ),
        "recreate_requires_explicit_non_dry_run": (
            "if recreate and environment_dir.exists() and not dry_run:" in source
        ),
        "profile_python_is_checked_before_install": (
            "actual_python != expected_python" in source
        ),
        "environment_paths_are_resolved_inside_project": (
            "relative_to(root.resolve())" in source
        ),
    }
    outside_lock_installs = []
    if 'git+{definition[\'source_repository\']}@{definition[\'source_commit\']}' in source:
        outside_lock_installs.append(
            {
                "component": "plottracer",
                "mechanism": "git_commit_source_install",
                "uses_require_hashes": False,
                "uses_no_deps": True,
                "pinned_by_commit": True,
                "affects_locked_dependencies": False,
            }
        )
    checks = {
        "profile_aliases_correct": all(
            item["alias_profiles"] == [profile]
            for profile, item in accepted_profiles.items()
        ),
        "target_lock_selection_correct": all(
            item["lock_file_matches_target"] and item["lock_exists"]
            for item in accepted_profiles.values()
        ),
        "environment_paths_confined_to_project": all(path_rejection.values()),
        "source_guards_present": all(source_checks.values()),
        "dry_runs_ok": (
            all(item.get("ok") for item in dry_runs.values())
            if dry_runs
            else None
        ),
        "dry_runs_use_exact_locks_and_require_hashes": (
            all(
                item.get("exact_lock_install_present")
                and item.get("exact_lock_install_uses_require_hashes")
                and item.get("require_hashes_command_count", 0) >= 2
                for item in dry_runs.values()
            )
            if dry_runs
            else None
        ),
        "dry_run_recreate_preserved_environment_presence": presence_before
        == presence_after,
        "no_dependency_install_bypasses_lock": all(
            item["affects_locked_dependencies"] is False
            for item in outside_lock_installs
        ),
    }
    failed_checks = [name for name, value in checks.items() if value is False]
    return {
        "schema_version": BOOTSTRAP_SCHEMA,
        "ok": not failed_checks,
        "status": "verified" if not failed_checks else "partially_verified",
        "checks": checks,
        "failed_checks": failed_checks,
        "script": {
            "path": "scripts/bootstrap_runtime_env.py",
            "sha256": _sha256_file(script_path),
        },
        "profiles": accepted_profiles,
        "source_checks": source_checks,
        "path_checks": path_rejection,
        "dry_runs": dry_runs,
        "environment_presence_before": presence_before,
        "environment_presence_after": presence_after,
        "outside_lock_install_paths": outside_lock_installs,
        "warnings": [
            "Plottracer is installed from a commit-pinned Git source with --no-deps; pip cannot hash-pin the source package itself."
        ]
        if outside_lock_installs
        else [],
        "scope_note": (
            "bootstrap_runtime_env.py controls project-local Python environments. External "
            "MatCurvs, Paddle cache, Plottracer source, and llama-server paths are validated "
            "by component audits rather than accepted as bootstrap environment paths."
        ),
    }


def _diff_values(
    left: Any,
    right: Any,
    *,
    path: str = "$",
    differences: list[dict[str, Any]] | None = None,
    limit: int = 2000,
) -> list[dict[str, Any]]:
    if differences is None:
        differences = []
    if len(differences) >= limit:
        return differences
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            child = f"{path}.{key}"
            if key not in left:
                differences.append({"path": child, "left": None, "right": right[key]})
            elif key not in right:
                differences.append({"path": child, "left": left[key], "right": None})
            else:
                _diff_values(
                    left[key],
                    right[key],
                    path=child,
                    differences=differences,
                    limit=limit,
                )
        return differences
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            differences.append(
                {
                    "path": path,
                    "left_length": len(left),
                    "right_length": len(right),
                }
            )
            return differences
        for index, (left_item, right_item) in enumerate(zip(left, right)):
            _diff_values(
                left_item,
                right_item,
                path=f"{path}[{index}]",
                differences=differences,
                limit=limit,
            )
        return differences
    if left != right:
        differences.append({"path": path, "left": left, "right": right})
    return differences


def compare_inventory_snapshots(
    round1: Mapping[str, Any],
    round2: Mapping[str, Any],
    *,
    round1_sha256: str | None = None,
    round2_sha256: str | None = None,
) -> dict[str, Any]:
    differences = _diff_values(round1, round2)
    return {
        "schema_version": DIFF_SCHEMA,
        "equal": not differences,
        "difference_count": len(differences),
        "differences": differences,
        "round1_snapshot_sha256": round1.get("snapshot_sha256"),
        "round2_snapshot_sha256": round2.get("snapshot_sha256"),
        "round1_file_sha256": round1_sha256,
        "round2_file_sha256": round2_sha256,
        "comparison_scope": [
            "python_versions",
            "platform",
            "package_names_and_versions",
            "lock_file_sha256",
            "model_weight_sha256",
            "binary_sha256",
            "shared_library_sha256",
            "external_component_commits",
            "patch_contents",
            "key_configuration_digest",
        ],
        "clean_rebuild_verified": False,
        "interpretation": (
            "Equal read-only snapshots show state stability during this audit only; "
            "they are not evidence of a clean environment rebuild."
        ),
    }


def _required_check_summary(
    lock_audit: Mapping[str, Any],
    round2: Mapping[str, Any],
    diff: Mapping[str, Any],
    assets: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    environments = round2.get("environments") or {}
    agent = environments.get("agent_cu124") or {}
    paddle = environments.get("paddleocr") or {}
    plottracer = environments.get("plottracer") or {}
    agent_compare = agent.get("lock_comparison") or {}
    paddle_compare = paddle.get("lock_comparison") or {}
    plottracer_compare = plottracer.get("lock_comparison") or {}
    checks = {
        "lockfiles_valid": lock_audit.get("ok") is True,
        "existing_environments_inventoried": all(
            env.get("available") is True for env in (agent, paddle, plottracer)
        ),
        "all_existing_python_versions_match_target": all(
            env.get("python_matches_target") is True
            for env in (agent, paddle, plottracer)
        ),
        "agent_cuda_environment_runtime_closure_matches_lock": (
            agent_compare.get("runtime_closure_matches") is True
        ),
        "paddleocr_environment_runtime_closure_matches_lock": (
            paddle_compare.get("runtime_closure_matches") is True
        ),
        "plottracer_environment_runtime_closure_matches_lock": (
            plottracer_compare.get("runtime_closure_matches") is True
        ),
        "runtime_asset_integrity_verified": assets.get("ok") is True,
        "bootstrap_plan_verified": bootstrap.get("ok") is True,
        "two_readonly_inventory_rounds_match": diff.get("equal") is True,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return checks, failed


def _runtime_differences(round_snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    environments = round_snapshot.get("environments") or {}
    findings: list[dict[str, Any]] = []
    for profile in EXISTING_PROFILES:
        environment = environments.get(profile) or {}
        comparison = environment.get("lock_comparison") or {}
        for item in [
            *(comparison.get("missing") or []),
            *(comparison.get("version_mismatches") or []),
        ]:
            if item.get("affects_runtime"):
                findings.append(
                    {
                        "profile": profile,
                        "package": item.get("package"),
                        "expected": item.get("expected"),
                        "actual": item.get("actual"),
                        "category": item.get("category"),
                        "origin_scope": item.get("origin_scope"),
                        "recommendation": item.get("recommendation"),
                    }
                )
    return findings


def _artifact_ref(root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.resolve().relative_to(root.resolve()).as_posix(),
        "sha256": _sha256_file(path),
    }


def _render_markdown(
    root: Path,
    acceptance: Mapping[str, Any],
    lock_audit: Mapping[str, Any],
    round2: Mapping[str, Any],
    diff: Mapping[str, Any],
    assets: Mapping[str, Any],
    bootstrap: Mapping[str, Any],
    artifact_refs: Mapping[str, Mapping[str, Any]],
) -> str:
    summary = acceptance.get("summary") or {}
    envs = round2.get("environments") or {}
    agent = envs.get("agent_cu124") or {}
    paddle = envs.get("paddleocr") or {}
    plottracer = envs.get("plottracer") or {}
    agent_compare = agent.get("lock_comparison") or {}
    paddle_compare = paddle.get("lock_comparison") or {}
    plottracer_compare = plottracer.get("lock_comparison") or {}
    gpu = acceptance.get("gpu") or {}
    unresolved = acceptance.get("unresolved_environment_differences") or []
    deferred_checks = acceptance.get("deferred_checks") or []
    lines = [
        "# Stage 20 WP6.4.5：运行环境可复现性最终审计（只读）",
        "",
        f"- 审计时间：`{acceptance.get('generated_at', '—')}`",
        f"- 状态：`{acceptance.get('status')}`",
        "- 审计模式：只读检查现有环境、锁文件、组件和两轮清单；不创建或重建环境。",
        "- WP6.4 整体完成：`false`；`release_ready=false`。",
        "- 干净重建验收：`clean_rebuild_verified=false`；本轮没有执行新的干净重建。",
        "- GPU 完整性复验：本轮到只读信息记录为止，不执行 CUDA 推理、压力测试或显存检查。",
        "",
        "## 结论摘要",
        "",
        "| 项目 | 结果 |",
        "| --- | --- |",
        f"| 四份锁文件 | {summary.get('lock_file_count', 0)}/4，{summary.get('lock_package_count', 0)} 个包，{summary.get('lock_hash_count', 0)} 个 SHA-256 |",
        f"| 现成环境盘点 | 3/3（Agent CUDA、PaddleOCR、Plottracer）；Agent CPU 无独立现成环境 |",
        f"| 两轮只读清单 | `{str(diff.get('equal')).lower()}`；差异 {diff.get('difference_count', 0)} 项 |",
        f"| 运行资产完整性 | `{str(assets.get('ok')).lower()}`；固定组件 {assets.get('summary', {}).get('external_component_pin_count', 0)}/4 |",
        f"| Bootstrap 只读审计 | `{str(bootstrap.get('ok')).lower()}`；四个 profile 的锁选择和 dry-run 已检查 |",
        f"| 当前关键差异 | {summary.get('critical_environment_difference_count', 0)} 项运行时版本/缺失差异 |",
        "",
        f"因此，本轮审计完成，当前结论为 `{acceptance.get('status')}`。"
        + (
            "现成 Agent CUDA 共享环境与当前最终锁文件存在运行时差异；审计没有修改该环境。"
            if unresolved
            else "现有环境、锁文件、资产和两轮只读快照未发现运行时闭包差异；干净重建与 GPU 完整性仍需独立验收。"
        ),
        "",
        "## 现有环境路径",
        "",
        "| Profile | 解释器 | Python | pip | 范围 | system-site-packages |",
        "| --- | --- | ---: | :---: | --- | --- |",
        f"| Agent CUDA | `{agent.get('interpreter_path', '—')}` | {agent.get('python_version', '—')} | {agent.get('pip_version') or '—'} | {agent.get('interpreter_scope', '—')} | `{str(agent.get('system_site_packages_enabled')).lower()}` |",
        f"| PaddleOCR | `{paddle.get('interpreter_path', '—')}` | {paddle.get('python_version', '—')} | {paddle.get('pip_version') or '—'} | {paddle.get('interpreter_scope', '—')} | `{str(paddle.get('system_site_packages_enabled')).lower()}` |",
        f"| Plottracer | `{plottracer.get('interpreter_path', '—')}` | {plottracer.get('python_version', '—')} | {plottracer.get('pip_version') or '—'} | {plottracer.get('interpreter_scope', '—')} | `{str(plottracer.get('system_site_packages_enabled')).lower()}` |",
        "| Agent CPU | 未发现独立现成环境；本轮未创建 | 3.12.4 | — | — | — |",
        "",
        "## 现有环境与锁文件比较",
        "",
        "比较按 `sys.path` 实际生效的第一份发行元数据解析，不把 shadowed 重复发行误判为运行时版本；安装工具、系统依赖和可选依赖另行分类。",
        "",
        "| Profile | Python | 实际包数 | 锁包数 | 缺失/版本差异 | 额外包 | 运行时闭包 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        f"| Agent CUDA 12.4 | {agent.get('python_version', '—')} | {agent.get('package_count', 0)} | {agent_compare.get('locked_package_count', 0)} | {len(agent_compare.get('missing', [])) + len(agent_compare.get('version_mismatches', []))} | {len(agent_compare.get('extra_packages', []))} | `{str(agent_compare.get('runtime_closure_matches', False)).lower()}` |",
        f"| PaddleOCR | {paddle.get('python_version', '—')} | {paddle.get('package_count', 0)} | {paddle_compare.get('locked_package_count', 0)} | {len(paddle_compare.get('missing', [])) + len(paddle_compare.get('version_mismatches', []))} | {len(paddle_compare.get('extra_packages', []))} | `{str(paddle_compare.get('runtime_closure_matches', False)).lower()}` |",
        f"| Plottracer | {plottracer.get('python_version', '—')} | {plottracer.get('package_count', 0)} | {plottracer_compare.get('locked_package_count', 0)} | {len(plottracer_compare.get('missing', [])) + len(plottracer_compare.get('version_mismatches', []))} | {len(plottracer_compare.get('extra_packages', []))} | `{str(plottracer_compare.get('runtime_closure_matches', False)).lower()}` |",
        "| Agent CPU（锁与 bootstrap 静态检查） | 3.12.4 | — | 126 | — | — | 未创建环境 |",
        "",
        f"- 关键模块只读导入：Agent CUDA `{str(agent.get('all_key_modules_imported')).lower()}`，PaddleOCR `{str(paddle.get('all_key_modules_imported')).lower()}`，Plottracer `{str(plottracer.get('all_key_modules_imported')).lower()}`。",
        "",
        "### 差异类别汇总",
        "",
        "| Profile | expected_tooling | system_dependency | unexpected_extra | external_runtime | optional_dependency | version_mismatch |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, compare in (
        ("Agent CUDA", agent_compare),
        ("PaddleOCR", paddle_compare),
        ("Plottracer", plottracer_compare),
    ):
        categories = compare.get("category_counts") or {}
        lines.append(
            "| {label} | {tooling} | {system} | {unexpected} | {external} | {optional} | {mismatch} |".format(
                label=label,
                tooling=categories.get("expected_tooling", 0),
                system=categories.get("system_dependency", 0),
                unexpected=categories.get("unexpected_extra", 0),
                external=categories.get("external_runtime", 0),
                optional=categories.get("optional_dependency", 0),
                mismatch=categories.get("version_mismatch", 0),
            )
        )
    lines.append("")
    critical_lines: list[str] = []
    for label, compare in (
        ("Agent CUDA", agent_compare),
        ("PaddleOCR", paddle_compare),
        ("Plottracer", plottracer_compare),
    ):
        for item in compare.get("missing", []) + compare.get("version_mismatches", []):
            if item.get("affects_runtime"):
                critical_lines.append(
                    f"- **{label}**：`{item.get('package')}` 期望 `{item.get('expected')}`，实际 `{item.get('actual')}`；类别 `{item.get('category')}`。建议：{item.get('recommendation')}"
                )
    if critical_lines:
        lines.extend(["### 运行时差异", "", *critical_lines, ""])
    else:
        lines.extend(["### 运行时差异", "", "- 未发现影响运行时的锁文件缺失或版本差异。", ""])
    if agent.get("system_site_packages_enabled"):
        lines.extend(
            [
                f"- Agent CUDA 为外部共享环境，`include-system-site-packages=true`，可见 {agent.get('duplicate_distribution_count', 0)} 个被 `sys.path` 遮蔽的重复发行；这些重复项独立记录，不作为当前生效版本。",
                "",
            ]
        )

    lines.extend(
        [
            "## 锁文件审计",
            "",
            "| 锁文件 | 包数 | 哈希数 | 版本固定率 | 哈希覆盖率 | SHA-256 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for profile, item in (lock_audit.get("locks") or {}).items():
        lines.append(
            f"| `{item.get('path')}` | {item.get('package_count', 0)} | {item.get('hash_count', 0)} | {item.get('version_pin_rate', 0):.0%} | {item.get('hash_coverage_rate', 0):.0%} | `{item.get('sha256')}` |"
        )
    boundary = lock_audit.get("cpu_cuda_boundary") or {}
    historical = lock_audit.get("historical_report_reference") or {}
    lines.extend(
        [
            "",
            f"- CPU 锁中没有 CUDA 运行时 wheel 或 `triton`；`nvidia-ml-py` 是纯 Python NVML 客户端，单独记录。CUDA 专属依赖数量：{boundary.get('cuda_only_package_count', 0)}。",
            f"- 历史环境报告仍保留原值：Agent CPU {historical.get('recorded_agent_cpu_package_count', '—')} 包、总哈希 {historical.get('recorded_lock_hash_count', '—')}；当前锁文件为 {historical.get('current_agent_cpu_package_count', '—')} 包、总哈希 {historical.get('current_lock_hash_count', '—')}，因此旧报告晚于其生成时间的锁变更未被覆盖。",
            "",
            "## 运行资产完整性",
            "",
            "| 组件 | 版本/提交 | 主要校验 |",
            "| --- | --- | --- |",
            f"| MatCurvs / MatDeplot | `{(assets.get('components', {}).get('matcurvs_matdeplot') or {}).get('version') or '—'}` / `{((assets.get('components', {}).get('matcurvs_matdeplot') or {}).get('git') or {}).get('head') or '—'}` | 上游归档、运行时 patch、训练/数据排除项 |",
            f"| PaddleOCR | `{((assets.get('components', {}).get('paddleocr') or {}).get('packages') or {}).get('paddleocr') or '—'}` | 3 个权重与配置摘要，配置路径一致性 |",
            f"| Plottracer | `{((assets.get('components', {}).get('plottracer') or {}).get('version') or '—')}` / `{((assets.get('components', {}).get('plottracer') or {}).get('source_commit') or '—')}` | 源码树、RapidOCR 3 个 ONNX 权重、依赖锁 |",
            f"| llama-server | `{((assets.get('components', {}).get('llama_server') or {}).get('version_probe') or {}).get('version') or '—'}` / build `{((assets.get('components', {}).get('llama_server') or {}).get('version_probe') or {}).get('build') or '—'}` | 二进制、8 个共享库、构建选项与提交 |",
            "",
            "运行配置中的 PaddleOCR/Plottracer/llama-server 路径与审计使用的实际路径一致；PaddleOCR 项目缓存副本与配置缓存副本的权重和配置摘要一致。Plottracer 本地源码快照没有 `.git` 元数据，其提交身份以 `runtime-targets.json` 记录并用稳定源码树摘要锚定，未进行联网复核。",
            "",
            "## Bootstrap 安装计划审计",
            "",
            "| 检查项 | 结果 |",
            "| --- | --- |",
            f"| CPU/CUDA/Paddle/Plottracer 选择正确锁 | `{str(bootstrap.get('checks', {}).get('target_lock_selection_correct')).lower()}` |",
            f"| 精确锁和 `--require-hashes` | `{str(bootstrap.get('checks', {}).get('dry_runs_use_exact_locks_and_require_hashes')).lower()}` |",
            f"| 环境路径限制在项目根内 | `{str(bootstrap.get('checks', {}).get('environment_paths_confined_to_project')).lower()}` |",
            f"| `--dry-run --recreate` 不删除现成环境 | `{str(bootstrap.get('checks', {}).get('dry_run_recreate_preserved_environment_presence')).lower()}` |",
            f"| 未发现依赖安装绕过锁文件 | `{str(bootstrap.get('checks', {}).get('no_dependency_install_bypasses_lock')).lower()}` |",
            "",
            "安装脚本没有创建、删除或安装任何环境。Plottracer 自身源码通过固定 Git commit 且 `--no-deps` 安装，属于外部运行时路径，不能由 pip 对源码包本体做 wheel 哈希锁定；其依赖仍由精确锁文件覆盖。",
            "",
            "## 两轮只读清单与 GPU 边界",
            "",
            f"- 两轮快照内容是否一致：`{str(diff.get('equal')).lower()}`；差异数：{diff.get('difference_count', 0)}。这只证明采集期间状态稳定，不证明干净重建。",
            f"- 当前只读 GPU 记录：型号 `{gpu.get('device_name', '—')}`，驱动 `{gpu.get('driver_version', '—')}`；CUDA 版本记录来自既有 `torch==2.5.1+cu124` 包元数据。",
            "- 未执行显存分配、压力测试、CUDA 推理、llama-server 启动或 GPU 完整性复验；GPU 仍需在获得单独授权后验收。",
            "",
            "## 限制、未完成项与下一步",
            "",
            "- 本轮没有创建 `.venv`、`.venv-paddle`、`.venv-plottracer`，没有安装依赖、下载模型、启动服务或修改数据库。",
            "- 当前未解决差异：" + (
                "；".join(
                    f"{item.get('profile')} 的 `{item.get('package')}` 期望 `{item.get('expected')}`、实际 `{item.get('actual')}`"
                    for item in unresolved
                )
                if unresolved
                else "未发现运行时依赖差异"
            )
            + "。因此 `wp6_4_complete=false`、`release_ready=false`。",
            "- 本轮延期检查：" + ("；".join(str(item) for item in deferred_checks) if deferred_checks else "无") + "。",
            "- 获得后续实施授权后，应在隔离位置创建受控 Agent CUDA profile，重新比较包闭包，并另行安排干净重建与 GPU 完整性验收；本轮只读审计不自动执行。",
            "",
            "## 证据文件",
            "",
            "| 文件 | SHA-256 |",
            "| --- | --- |",
        ]
    )
    for label, ref in sorted(artifact_refs.items()):
        lines.append(f"| `{ref.get('path')}` | `{ref.get('sha256')}` |")
    lines.append("")
    return "\n".join(lines)


def _artifact_paths(output_dir: Path, markdown_path: Path) -> dict[str, Path]:
    return {
        "environment_inventory_round1": output_dir / ROUND1_JSON_NAME,
        "environment_inventory_round2": output_dir / ROUND2_JSON_NAME,
        "inventory_diff": output_dir / INVENTORY_DIFF_JSON_NAME,
        "lockfile_audit": output_dir / LOCKFILE_AUDIT_JSON_NAME,
        "asset_integrity": output_dir / ASSET_INTEGRITY_JSON_NAME,
        "bootstrap_audit": output_dir / BOOTSTRAP_AUDIT_JSON_NAME,
        "environment_audit_markdown": markdown_path,
        "acceptance": output_dir / ACCEPTANCE_JSON_NAME,
        "artifact_manifest": output_dir / ARTIFACT_MANIFEST_JSON_NAME,
    }


def _read_gpu_record() -> dict[str, Any]:
    record: dict[str, Any] = {
        "device_name": None,
        "driver_version": None,
        "memory_total": None,
        "torch_locked_version": "2.5.1+cu124",
        "cuda_version": "12.4",
        "gpu_integrity_reverified": False,
        "cuda_inference_rechecked": False,
        "gpu_stress_test_executed": False,
    }
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return record
    if completed.returncode != 0 or not completed.stdout.strip():
        return record
    first = completed.stdout.splitlines()[0]
    parts = [part.strip() for part in first.split(",")]
    if len(parts) >= 3:
        record["device_name"] = parts[0]
        record["driver_version"] = parts[1]
        record["memory_total"] = parts[2]
    return record


def _validate_output_paths(root: Path, paths: Mapping[str, Path]) -> None:
    for name, path in paths.items():
        if not _is_inside(path, root):
            raise Stage20WP6ReadonlyAuditError(f"output_path_outside_project:{name}")


def run_wp6_4_5_readonly_audit(
    project_root: str | Path,
    *,
    agent_python: str | Path | None,
    paddle_python: str | Path,
    plottracer_python: str | Path,
    matcurvs_repo: str | Path,
    llama_source: str | Path,
    llama_binary: str | Path,
    llama_build_dir: str | Path | None,
    paddle_cache: str | Path,
    plottracer_source: str | Path,
    python312: str | Path | None = None,
    python314: str | Path | None = None,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    overwrite: bool = False,
    execute_bootstrap_dry_run: bool = True,
) -> dict[str, Any]:
    """Collect two read-only snapshots and write the WP6.4.5 evidence set."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP6ReadonlyAuditError("project_root_missing")
    output = (
        Path(output_dir).expanduser() if output_dir is not None else root / DEFAULT_OUTPUT_DIR_REL
    )
    output = output if output.is_absolute() else root / output
    markdown = (
        Path(markdown_path).expanduser() if markdown_path is not None else root / DEFAULT_MARKDOWN_REL
    )
    markdown = markdown if markdown.is_absolute() else root / markdown
    paths = _artifact_paths(output.resolve(), markdown.resolve())
    _validate_output_paths(root, paths)
    existing = [name for name, path in paths.items() if path.exists()]
    if existing and not overwrite:
        raise Stage20WP6ReadonlyAuditError(
            "report_files_exist:" + ",".join(sorted(existing))
        )

    lock_audit = audit_lockfiles(root)
    bootstrap = audit_bootstrap_plan(
        root,
        python312=python312,
        python314=python314,
        execute_dry_run=execute_bootstrap_dry_run,
    )
    common = dict(
        agent_python=agent_python,
        paddle_python=paddle_python,
        plottracer_python=plottracer_python,
        matcurvs_repo=matcurvs_repo,
        llama_source=llama_source,
        llama_binary=llama_binary,
        llama_build_dir=llama_build_dir,
        paddle_cache=paddle_cache,
        plottracer_source=plottracer_source,
    )
    round1 = collect_inventory_snapshot(root, **common)
    round2 = collect_inventory_snapshot(root, **common)
    diff = compare_inventory_snapshots(round1, round2)
    assets = round2.get("assets") or {}
    checks, failed = _required_check_summary(
        lock_audit, round2, diff, assets, bootstrap
    )
    unresolved_environment_differences = _runtime_differences(round2)
    deferred_checks = [
        "gpu_memory_integrity_reverification",
        "cuda_inference_reverification",
        "llama_server_gpu_startup",
        "clean_environment_rebuild",
    ]
    status = "verified" if not failed else "partially_verified"
    agent_compare = (
        (round2.get("environments") or {}).get("agent_cu124") or {}
    ).get("lock_comparison") or {}
    paddle_compare = (
        (round2.get("environments") or {}).get("paddleocr") or {}
    ).get("lock_comparison") or {}
    plottracer_compare = (
        (round2.get("environments") or {}).get("plottracer") or {}
    ).get("lock_comparison") or {}
    critical_count = sum(
        int(item.get("runtime_difference_count") or 0)
        for item in (agent_compare, paddle_compare, plottracer_compare)
    )
    generated_at = _utc_now()
    acceptance_summary = {
        "lock_file_count": 4,
        "lock_package_count": lock_audit.get("summary", {}).get(
            "package_entry_count"
        ),
        "lock_hash_count": lock_audit.get("summary", {}).get(
            "sha256_hash_target_count"
        ),
        "existing_environment_count": sum(
            1
            for profile in EXISTING_PROFILES
            if ((round2.get("environments") or {}).get(profile) or {}).get(
                "available"
            ) is True
        ),
        "agent_cpu_existing_environment_available": bool(
            ((round2.get("environments") or {}).get("agent_cpu") or {}).get(
                "available"
            )
        ),
        "critical_environment_difference_count": critical_count,
        "inventory_rounds_equal": diff.get("equal"),
        "runtime_asset_integrity_ok": assets.get("ok"),
        "bootstrap_audit_ok": bootstrap.get("ok"),
        "unresolved_environment_difference_count": len(
            unresolved_environment_differences
        ),
    }
    # Write evidence first, then hash it into acceptance/manifest records.
    _write_json(paths["environment_inventory_round1"], round1)
    _write_json(paths["environment_inventory_round2"], round2)
    paths["inventory_diff"] = paths["inventory_diff"]
    diff["round1_file_sha256"] = _sha256_file(paths["environment_inventory_round1"])
    diff["round2_file_sha256"] = _sha256_file(paths["environment_inventory_round2"])
    diff["round1_snapshot_sha256"] = round1.get("snapshot_sha256")
    diff["round2_snapshot_sha256"] = round2.get("snapshot_sha256")
    _write_json(paths["inventory_diff"], diff)
    lock_report = {"schema_version": LOCK_SCHEMA, "generated_at": generated_at, **lock_audit}
    _write_json(paths["lockfile_audit"], lock_report)
    asset_report = {"schema_version": ASSET_SCHEMA, "generated_at": generated_at, **assets}
    _write_json(paths["asset_integrity"], asset_report)
    bootstrap_report = {
        "schema_version": BOOTSTRAP_SCHEMA,
        "generated_at": generated_at,
        **bootstrap,
    }
    _write_json(paths["bootstrap_audit"], bootstrap_report)
    evidence_refs = {
        name: _artifact_ref(root, paths[name])
        for name in (
            "environment_inventory_round1",
            "environment_inventory_round2",
            "inventory_diff",
            "lockfile_audit",
            "asset_integrity",
            "bootstrap_audit",
        )
    }
    gpu = _read_gpu_record()
    preview_acceptance = {
        "generated_at": generated_at,
        "status": status,
        "summary": acceptance_summary,
        "gpu": gpu,
        "unresolved_environment_differences": unresolved_environment_differences,
        "deferred_checks": deferred_checks,
        "clean_rebuild_verified": False,
        "wp6_4_complete": False,
        "release_ready": False,
    }
    markdown_text = _render_markdown(
        root,
        preview_acceptance,
        lock_report,
        round2,
        diff,
        asset_report,
        bootstrap_report,
        evidence_refs,
    )
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text(markdown_text, encoding="utf-8")
    evidence_refs["environment_audit_markdown"] = _artifact_ref(root, paths["environment_audit_markdown"])
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "step": "6.4.5",
        "audit_mode": "read_only_existing_environment",
        "status": status,
        "ok": not failed,
        "audit_completed": True,
        "clean_rebuild_verified": False,
        "wp6_4_complete": False,
        "release_ready": False,
        "gpu_integrity_reverified": False,
        "checks": checks,
        "failed_checks": failed,
        "unresolved_environment_differences": unresolved_environment_differences,
        "deferred_checks": deferred_checks,
        "summary": acceptance_summary,
        "gpu": gpu,
        "boundaries": READ_ONLY_BOUNDARIES,
        "artifact_sha256": evidence_refs,
        "status_reason": (
            "现成 Agent CUDA 环境与最终锁文件的运行时闭包不一致；"
            "按只读规则，本轮未修改该环境。"
            if "agent_cuda_environment_runtime_closure_matches_lock" in failed
            else ("部分只读检查未通过" if failed else "只读检查均已通过，但干净重建仍未验证")
        ),
    }
    _write_json(paths["acceptance"], acceptance)
    manifest_refs = {
        name: _artifact_ref(root, path)
        for name, path in paths.items()
        if name != "artifact_manifest"
    }
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "generated_at": generated_at,
        "audit_mode": "read_only_existing_environment",
        "clean_rebuild_verified": False,
        "artifacts": dict(sorted(manifest_refs.items())),
        "note": "This manifest covers all WP6.4.5 evidence files; the manifest cannot contain its own digest.",
    }
    _write_json(paths["artifact_manifest"], manifest)
    return {
        "ok": acceptance["ok"],
        "status": status,
        "audit_completed": True,
        "clean_rebuild_verified": False,
        "wp6_4_complete": False,
        "release_ready": False,
        "summary": acceptance_summary,
        "failed_checks": failed,
        "status_reason": acceptance["status_reason"],
        "unresolved_environment_differences": unresolved_environment_differences,
        "deferred_checks": deferred_checks,
        "artifacts": {
            name: path.relative_to(root).as_posix()
            for name, path in paths.items()
        },
    }
