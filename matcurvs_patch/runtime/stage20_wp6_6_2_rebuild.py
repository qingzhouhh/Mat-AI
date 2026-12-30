"""Stage 20 WP6.6.2 clean environment rebuild audit.

The audit creates one fresh temporary virtual environment for each of the four
locked runtime profiles, verifies hash-locked installation, package closure,
isolation, imports and a small runtime smoke probe, then removes the temporary
environment. Existing project and shared environments are never modified.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from matcurvs_patch.runtime.stage20_wp6_clean_rebuild import (
    _portable_error_text,
    _report_has_personal_paths,
)
from matcurvs_patch.runtime.stage20_wp6_environment import (
    LOCK_RELS,
    TARGET_COMBINATION_REL,
    parse_runtime_lock,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path(
    "docs/release/stage20/wp6_model_dependencies"
)
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/WP6_6_2_REBUILD_REPORT.md")
DEFAULT_TEMP_REL = Path(".stage20_wp662_tmp")
BOOTSTRAP_SCRIPT_REL = Path("scripts/bootstrap_runtime_env.py")
WP6_6_BASELINE_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_baseline.json"
)
WP6_6_MAPPING_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_blocker_mapping.json"
)
WP6_4_5_INVENTORY_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_4_5_environment_inventory_round1.json"
)
WP6_4_5_ACCEPTANCE_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_4_5_acceptance.json"
)
PADDLE_MODEL_ROOT_REL = Path("data/cache/paddlex/official_models")

ACCEPTANCE_NAME = "wp6_6_2_rebuild_acceptance.json"
FINGERPRINTS_NAME = "wp6_6_2_environment_fingerprints.json"
REPORT_NAME = "WP6_6_2_REBUILD_REPORT.md"
LOG_DIR_NAME = "wp6_6_2_logs"
BLOCKER_ID = "WP6_5-BLK-012"
BLOCKER_MANDATORY_ID = "clean_rebuild_not_verified"
REPORT_SCHEMA = "mat-ai/stage20-wp6.6.2-rebuild-acceptance/v1"
PROFILE_SCHEMA = "mat-ai/stage20-wp6.6.2-profile-rebuild/v1"
FINGERPRINT_SCHEMA = "mat-ai/stage20-wp6.6.2-environment-fingerprint/v1"

PROFILE_ORDER = ("agent_cpu", "agent_cu124", "paddleocr", "plottracer")
# Execute smaller profiles first so a disk or network failure is isolated
# before the large CUDA profile is installed.
PROFILE_EXECUTION_ORDER = (
    "plottracer",
    "paddleocr",
    "agent_cpu",
    "agent_cu124",
)
BOOTSTRAP_PROFILE = {
    "agent_cpu": "agent-cpu",
    "agent_cu124": "agent-cu124",
    "paddleocr": "paddleocr",
    "plottracer": "plottracer",
}
PROFILE_JSON_NAME = {
    "agent_cpu": "wp6_6_2_profile_agent_cpu.json",
    "agent_cu124": "wp6_6_2_profile_agent_cu124.json",
    "paddleocr": "wp6_6_2_profile_paddleocr.json",
    "plottracer": "wp6_6_2_profile_plottracer.json",
}
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024
BOOTSTRAP_TIMEOUT_SECONDS = 2400


class Stage20WP6_6_2RebuildError(RuntimeError):
    """Raised when the clean rebuild audit cannot run safely."""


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


def _canonical_json_sha256(value: Mapping[str, Any]) -> str:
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
        raise Stage20WP6_6_2RebuildError(
            f"{label}_invalid:{type(exc).__name__}"
        ) from exc
    if not isinstance(payload, dict):
        raise Stage20WP6_6_2RebuildError(f"{label}_not_object")
    return payload


def _sanitize_text(value: str, root: Path, staging_root: Path | None = None) -> str:
    text = str(value)
    if staging_root is not None:
        text = text.replace(str(staging_root), "<staging_root>")
    text = text.replace(str(root), "<project_root>")
    return _portable_error_text(text)


def _python_version(path: Path) -> str | None:
    try:
        completed = subprocess.run(
            [str(path), "-c", "import platform; print(platform.python_version())"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    lines = completed.stdout.strip().splitlines()
    return lines[-1].strip() if lines else None


def _resolve_base_python(
    expected: str,
    explicit: str | Path | None,
    *,
    environment_name: str,
) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    configured = os.environ.get(environment_name)
    if configured:
        candidates.append(Path(configured).expanduser())
    current = Path(sys.executable).expanduser()
    if _python_version(current) == expected:
        candidates.append(current)
    major_minor = ".".join(expected.split(".")[:2])
    found = shutil.which(f"python{major_minor}")
    if found:
        candidates.append(Path(found))
    seen: set[Path] = set()
    for candidate in candidates:
        absolute = Path(os.path.abspath(os.fspath(candidate)))
        resolved = absolute.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if _python_version(absolute) == expected:
            return absolute
    raise Stage20WP6_6_2RebuildError(
        f"base_python_not_found:expected={expected};"
        f"pass_explicit_argument_or_set={environment_name}"
    )


def _safe_temp_root(project_root: Path, value: str | Path | None) -> Path:
    raw = Path(value).expanduser() if value is not None else DEFAULT_TEMP_REL
    resolved = raw.resolve() if raw.is_absolute() else (project_root / raw).resolve()
    try:
        resolved.relative_to(project_root.resolve())
    except ValueError as exc:
        raise Stage20WP6_6_2RebuildError("temp_root_outside_project") from exc
    if resolved == project_root.resolve():
        raise Stage20WP6_6_2RebuildError("temp_root_must_be_subdirectory")
    return resolved


def _bootstrap_temp_root(value: str | Path | None) -> Path | None:
    """Validate an optional external directory for ephemeral pip buffers."""
    if value is None:
        return None
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise Stage20WP6_6_2RebuildError("bootstrap_temp_root_missing")
    if path == Path(path.anchor):
        raise Stage20WP6_6_2RebuildError("bootstrap_temp_root_too_broad")
    if not os.access(path, os.W_OK | os.X_OK):
        raise Stage20WP6_6_2RebuildError("bootstrap_temp_root_not_writable")
    return path


def _file_reference(path: Path, *, root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "exists": path.is_file(),
        "sha256": _sha256_file(path) if path.is_file() else None,
    }


def _lock_integrity(
    root: Path,
    profile: str,
    definition: Mapping[str, Any],
) -> dict[str, Any]:
    lock_rel = LOCK_RELS[profile]
    lock_path = root / lock_rel
    lock = parse_runtime_lock(lock_path)
    issues = list(lock.get("issues") or [])
    if not lock.get("exists"):
        issues.append("lock_file_missing")
    if not lock.get("all_exact"):
        issues.append("lock_versions_not_exact")
    if not lock.get("all_hashed"):
        issues.append("lock_entries_missing_hashes")
    packages = lock.get("packages") or {}
    cuda_packages: list[str] = []
    if profile == "agent_cpu":
        cuda_packages = sorted(
            name
            for name in packages
            if (name.startswith("nvidia-") and name != "nvidia-ml-py")
            or name == "triton"
        )
        if cuda_packages:
            issues.append("cpu_lock_contains_cuda_or_triton")
    return {
        "ok": not issues,
        "profile": profile,
        "path": lock_rel.as_posix(),
        "exists": bool(lock.get("exists")),
        "sha256": lock.get("sha256"),
        "package_count": int(lock.get("package_count") or 0),
        "hash_count": int(lock.get("hash_count") or 0),
        "all_exact": bool(lock.get("all_exact")),
        "all_hashed": bool(lock.get("all_hashed")),
        "extra_index_urls": list(lock.get("extra_index_urls") or []),
        "nvidia_ml_py_is_pure_client": "nvidia-ml-py" in packages,
        "cpu_lock_cuda_runtime_packages": (
            cuda_packages if profile == "agent_cpu" else []
        ),
        "target_python": str(definition.get("python") or ""),
        "issues": sorted(set(issues)),
    }


def _stat_signature(path: Path) -> dict[str, Any]:
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return {"exists": False}
    return {
        "exists": True,
        "mode": int(stat.st_mode),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "inode": int(stat.st_ino),
    }


def _existing_environment_snapshot(root: Path) -> dict[str, Any]:
    """Capture portable metadata for pre-existing environments without paths."""
    inventory_path = root / WP6_4_5_INVENTORY_REL
    inventory_available = inventory_path.is_file()
    profiles: dict[str, Any] = {}
    if inventory_available:
        inventory = _read_json(inventory_path, label="wp6_4_5_inventory")
        environments = inventory.get("environments") or {}
        for profile in ("agent_cu124", "paddleocr", "plottracer"):
            record = environments.get(profile) or {}
            interpreter_raw = record.get("interpreter_path")
            if not record.get("available") or not interpreter_raw:
                continue
            interpreter = Path(str(interpreter_raw)).expanduser()
            environment_root = interpreter.parent.parent
            pyvenv = environment_root / "pyvenv.cfg"
            site_entries = []
            for index, site_path in enumerate(record.get("site_packages") or []):
                site_entries.append(
                    {
                        "index": index,
                        "path_signature": _stat_signature(Path(str(site_path))),
                    }
                )
            profiles[profile] = {
                "interpreter": _stat_signature(interpreter),
                "pyvenv_cfg": _stat_signature(pyvenv),
                "pyvenv_cfg_sha256": (
                    _sha256_file(pyvenv) if pyvenv.is_file() else None
                ),
                "site_packages": site_entries,
            }
    project_local = {
        relative: (root / relative).exists()
        for relative in (".venv", ".venv-paddle", ".venv-plottracer")
    }
    payload = {
        "inventory_available": inventory_available,
        "profiles": profiles,
        "project_local_environments": project_local,
    }
    return {
        **payload,
        "snapshot_sha256": _canonical_json_sha256(payload),
    }


def _source_identity(root: Path) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        head = completed.stdout.strip() if completed.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        head = None
    try:
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain=v1", "-z"],
            capture_output=True,
            timeout=15,
            check=False,
        )
        status_bytes = status.stdout if status.returncode == 0 else b""
    except (OSError, subprocess.SubprocessError):
        status_bytes = b""
    worktree_entries = [
        entry
        for entry in status_bytes.split(b"\0")
        if entry
    ]
    refs = {
        "runtime_target": TARGET_COMBINATION_REL,
        "bootstrap_script": BOOTSTRAP_SCRIPT_REL,
        "wp6_6_baseline": WP6_6_BASELINE_REL,
        "wp6_6_mapping": WP6_6_MAPPING_REL,
        "wp6_4_5_acceptance": WP6_4_5_ACCEPTANCE_REL,
        "wp6_4_5_inventory": WP6_4_5_INVENTORY_REL,
        **{f"lock_{name}": relative for name, relative in LOCK_RELS.items()},
    }
    return {
        "project_git_head": head,
        "project_worktree_dirty": bool(worktree_entries),
        "project_worktree_entry_count": len(worktree_entries),
        "project_worktree_status_sha256": _sha256_bytes(status_bytes),
        "inputs": {
            label: _file_reference(root / relative, root=root)
            for label, relative in sorted(refs.items())
        },
    }


def _copy_build_inputs(root: Path, staging_root: Path, profile: str) -> dict[str, str]:
    relative_paths = (TARGET_COMBINATION_REL, LOCK_RELS[profile])
    copied: dict[str, str] = {}
    for relative in relative_paths:
        source = root / relative
        if not source.is_file():
            raise Stage20WP6_6_2RebuildError(
                f"build_input_missing:{relative.as_posix()}"
            )
        destination = staging_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied[relative.as_posix()] = _sha256_file(destination)
    return copied


def _extract_bootstrap_payload(output: str) -> dict[str, Any] | None:
    """Return the last bootstrap status object embedded in command output."""
    decoder = json.JSONDecoder()
    payloads: list[dict[str, Any]] = []
    cursor = 0
    while True:
        start = output.find("{", cursor)
        if start < 0:
            break
        try:
            candidate, consumed = decoder.raw_decode(output[start:])
        except json.JSONDecodeError:
            cursor = start + 1
            continue
        if (
            isinstance(candidate, dict)
            and "ok" in candidate
            and "status" in candidate
            and "profile" in candidate
        ):
            payloads.append(candidate)
        cursor = start + max(consumed, 1)
    return payloads[-1] if payloads else None


def _run_bootstrap(
    root: Path,
    staging_root: Path,
    *,
    profile: str,
    python312: Path,
    python314: Path,
    bootstrap_temp_dir: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], str, str]:
    temp_dir = bootstrap_temp_dir or (staging_root / ".build-tmp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(root / BOOTSTRAP_SCRIPT_REL),
        "--root",
        str(staging_root),
        "--profile",
        BOOTSTRAP_PROFILE[profile],
        "--python312",
        str(python312),
        "--python314",
        str(python314),
        "--json",
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "PIP_NO_CACHE_DIR": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "TMPDIR": str(temp_dir),
            "TEMP": str(temp_dir),
            "TMP": str(temp_dir),
        }
    )
    try:
        completed = subprocess.run(
            command,
            cwd=str(root),
            env=environment,
            capture_output=True,
            text=True,
            timeout=BOOTSTRAP_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        partial = _sanitize_text(
            "\n".join(
                part.decode("utf-8", errors="replace")
                if isinstance(part, bytes)
                else str(part or "")
                for part in (exc.stdout, exc.stderr)
            ),
            root,
            staging_root,
        )
        raise Stage20WP6_6_2RebuildError(
            f"bootstrap_timeout:seconds={BOOTSTRAP_TIMEOUT_SECONDS}:"
            f"{partial[-2500:]}"
        ) from exc
    output_lines = [
        line.rstrip()
        for line in ((completed.stdout or "") + (completed.stderr or "")).splitlines()
        if line.strip()
    ]
    if progress is not None:
        progress(
            f"bootstrap finished profile={profile} exit={completed.returncode}"
        )
    combined = "\n".join(output_lines)
    sanitized_log = _sanitize_text(combined + "\n", root, staging_root)
    if completed.returncode != 0:
        raise Stage20WP6_6_2RebuildError(
            f"bootstrap_failed:exit={completed.returncode}:{sanitized_log[-2500:]}"
        )
    # pip writes progress to stdout and warnings to stderr. The bootstrap JSON
    # is printed to stdout after installation, so parse that stream separately
    # instead of concatenating streams and risking trailing stderr noise.
    payload = _extract_bootstrap_payload(completed.stdout or "")
    if payload is None:
        raise Stage20WP6_6_2RebuildError("bootstrap_json_output_invalid")
    if payload.get("ok") is not True or payload.get("status") != "created_and_verified":
        raise Stage20WP6_6_2RebuildError("bootstrap_did_not_create_verified_environment")
    return payload, combined, sanitized_log


def _command_ancestry(
    commands: Sequence[str],
    *,
    lock_path: Path,
    profile: str,
    definition: Mapping[str, Any],
    staging_root: Path,
) -> dict[str, Any]:
    lock_command_found = False
    require_hashes_for_lock = False
    no_build_isolation_for_lock = False
    plottracer_commit_found = False
    unexpected_unhashed_install = False
    for command_text in commands:
        try:
            parts = shlex.split(command_text)
        except ValueError:
            unexpected_unhashed_install = True
            continue
        if "pip" not in parts or "install" not in parts:
            continue
        if "-r" in parts:
            index = parts.index("-r")
            requirement_path = parts[index + 1] if index + 1 < len(parts) else ""
            if Path(requirement_path).resolve() == lock_path.resolve():
                lock_command_found = True
                require_hashes_for_lock = "--require-hashes" in parts
                no_build_isolation_for_lock = "--no-build-isolation" in parts
                if not require_hashes_for_lock:
                    unexpected_unhashed_install = True
            elif "--require-hashes" not in parts:
                unexpected_unhashed_install = True
        elif any(part.startswith("git+") for part in parts):
            expected = str(definition.get("source_commit") or "")
            plottracer_commit_found = bool(
                profile == "plottracer"
                and expected
                and any(part.endswith("@" + expected) for part in parts)
                and "--no-deps" in parts
            )
            if not plottracer_commit_found:
                unexpected_unhashed_install = True
        elif "--require-hashes" not in parts:
            unexpected_unhashed_install = True
    return {
        "ok": bool(
            lock_command_found
            and require_hashes_for_lock
            and no_build_isolation_for_lock
            and not unexpected_unhashed_install
            and (profile != "plottracer" or plottracer_commit_found)
        ),
        "lock_command_found": lock_command_found,
        "require_hashes_for_lock": require_hashes_for_lock,
        "no_build_isolation_for_lock": no_build_isolation_for_lock,
        "plottracer_commit_found": plottracer_commit_found,
        "unexpected_unhashed_install": unexpected_unhashed_install,
        "staging_root": staging_root.name,
    }


ENVIRONMENT_PROBE_PROGRAM = r"""
import importlib.metadata as metadata
import json
import platform
import re
import site
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

profile, expected_prefix_raw, output_raw = sys.argv[1:4]
output_path = Path(output_raw)
expected_prefix = Path(expected_prefix_raw).resolve()

def normalize(value):
    return re.sub(r"[-_.]+", "-", str(value)).lower()

def portable_source(distribution):
    direct_raw = distribution.read_text("direct_url.json")
    if not direct_raw:
        return None
    try:
        payload = json.loads(direct_raw)
    except Exception:
        return {"kind": "unreadable"}
    url = str(payload.get("url") or "")
    parts = urlsplit(url)
    scheme = parts.scheme or "unknown"
    if scheme == "file":
        return {
            "kind": "file",
            "path_sha256": __import__("hashlib").sha256(
                url.encode("utf-8")
            ).hexdigest(),
        }
    if scheme.startswith("git") or payload.get("vcs_info"):
        vcs = payload.get("vcs_info") or {}
        return {
            "kind": "vcs",
            "scheme": scheme,
            "host": parts.hostname,
            "path": parts.path,
            "commit_id": vcs.get("commit_id") or payload.get("resolved_commit_id"),
            "requested_revision": vcs.get("requested_revision")
            or payload.get("requested_revision"),
        }
    return {"kind": scheme}

packages = {}
direct_sources = {}
distribution_counts = Counter()
for distribution in metadata.distributions():
    name = normalize(distribution.metadata.get("Name", ""))
    if not name:
        continue
    distribution_counts[name] += 1
    packages.setdefault(name, distribution.version)
    source = portable_source(distribution)
    if source is not None:
        direct_sources.setdefault(name, source)

actual_prefix = Path(sys.prefix).resolve()
base_prefix = Path(sys.base_prefix).resolve()
virtual_environment = actual_prefix != base_prefix
external_site_packages_count = 0
sys_path_categories = []
for raw_entry in sys.path:
    if not raw_entry:
        sys_path_categories.append("cwd")
        continue
    entry = Path(raw_entry).resolve()
    has_site_packages = any(
        part in {"site-packages", "dist-packages"} for part in entry.parts
    )
    inside_prefix = False
    try:
        entry.relative_to(actual_prefix)
        inside_prefix = True
    except ValueError:
        pass
    if has_site_packages:
        sys_path_categories.append("environment" if inside_prefix else "external_site")
        if not inside_prefix:
            external_site_packages_count += 1
    elif inside_prefix:
        sys_path_categories.append("environment")
    else:
        sys_path_categories.append("base_stdlib")

site_paths = [Path(value).resolve() for value in site.getsitepackages()]
site_packages_inside_environment = bool(site_paths)
for path in site_paths:
    try:
        path.relative_to(actual_prefix)
    except ValueError:
        site_packages_inside_environment = False
        break

pyvenv_path = actual_prefix / "pyvenv.cfg"
pyvenv_present = pyvenv_path.is_file()
pyvenv_values = {}
if pyvenv_present:
    for line in pyvenv_path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        pyvenv_values[key.strip().lower()] = value.strip()

runtime_checks = {"import_ok": False}
if profile in {"agent_cpu", "agent_cu124"}:
    import anyio
    import fastapi
    import mcp
    import sse_starlette
    import starlette
    import torch
    import torchvision
    import uvicorn
    runtime_checks = {
        "import_ok": True,
        "torch_version": torch.__version__,
        "torchvision_version": metadata.version("torchvision"),
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "fastapi_version": metadata.version("fastapi"),
        "starlette_version": metadata.version("starlette"),
        "anyio_version": metadata.version("anyio"),
        "mcp_version": metadata.version("mcp"),
        "sse_starlette_version": metadata.version("sse-starlette"),
        "uvicorn_version": metadata.version("uvicorn"),
    }
elif profile == "paddleocr":
    import cv2
    import numpy
    import paddle
    import paddleocr
    import paddlex
    runtime_checks = {
        "import_ok": True,
        "paddleocr_version": metadata.version("paddleocr"),
        "paddlex_version": metadata.version("paddlex"),
        "paddlepaddle_version": metadata.version("paddlepaddle"),
        "paddle_cuda_built": bool(paddle.is_compiled_with_cuda()),
        "numpy_version": numpy.__version__,
        "opencv_version": metadata.version("opencv-contrib-python"),
        "cv2_runtime_version": cv2.__version__,
    }
elif profile == "plottracer":
    import cv2
    import numpy
    import onnxruntime
    import plottracer
    import rapidocr
    runtime_checks = {
        "import_ok": True,
        "plottracer_version": metadata.version("plottracer"),
        "rapidocr_version": metadata.version("rapidocr"),
        "onnxruntime_version": metadata.version("onnxruntime"),
        "onnxruntime_providers": sorted(onnxruntime.get_available_providers()),
        "opencv_version": metadata.version("opencv-python"),
        "cv2_runtime_version": cv2.__version__,
        "numpy_version": numpy.__version__,
    }
else:
    raise SystemExit(f"unsupported profile: {profile}")

result = {
    "python_version": platform.python_version(),
    "python_implementation": platform.python_implementation(),
    "machine": platform.machine(),
    "platform": platform.platform(),
    "packages": dict(sorted(packages.items())),
    "package_count": len(packages),
    "direct_sources": dict(sorted(direct_sources.items())),
    "duplicate_distribution_names": sorted(
        name for name, count in distribution_counts.items() if count > 1
    ),
    "duplicate_distribution_count": sum(
        1 for count in distribution_counts.values() if count > 1
    ),
    "sys_prefix_matches_expected": actual_prefix == expected_prefix,
    "is_virtual_environment": virtual_environment,
    "base_prefix_matches_sys_prefix": actual_prefix == base_prefix,
    "external_site_packages_count": external_site_packages_count,
    "site_packages_inside_environment": site_packages_inside_environment,
    "user_site_enabled": bool(site.ENABLE_USER_SITE),
    "sys_path_categories": sys_path_categories,
    "pyvenv_cfg": {
        "present": pyvenv_present,
        "include_system_site_packages": (
            pyvenv_values.get("include-system-site-packages", "false").lower()
            == "true"
        ),
        "version": pyvenv_values.get("version") or pyvenv_values.get("version_info"),
        "implementation": pyvenv_values.get("implementation"),
        "uv": pyvenv_values.get("uv"),
    },
    "runtime_checks": runtime_checks,
}
output_path.write_text(
    json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
"""


AGENT_SMOKE_PROGRAM = r"""
import asyncio
import importlib
import json
import os
import sys
from pathlib import Path

project_root = Path(sys.argv[1]).resolve()
smoke_root = Path(sys.argv[2]).resolve()
output_path = Path(sys.argv[3]).resolve()
expected_torch = sys.argv[4]
expected_cuda = sys.argv[5]

smoke_root.mkdir(parents=True, exist_ok=True)
os.environ["MATERIAL_AGENT_JOB_DB"] = str(smoke_root / "jobs.db")
os.environ["MATERIAL_AGENT_TRACE_DB"] = str(smoke_root / "trace.db")
os.environ["MATERIAL_AGENT_PID_DIR"] = str(smoke_root / "pids")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(project_root))

import torch
if torch.__version__ != expected_torch:
    raise AssertionError(f"torch_version:{torch.__version__}!={expected_torch}")
if expected_cuda == "cpu":
    if torch.version.cuda is not None:
        raise AssertionError("cpu_profile_has_cuda_torch")
else:
    if torch.version.cuda != expected_cuda:
        raise AssertionError(f"torch_cuda:{torch.version.cuda}!={expected_cuda}")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sse_starlette.sse import EventSourceResponse

sse_app = FastAPI()
@sse_app.get("/events")
async def events():
    async def stream():
        yield {"event": "smoke", "data": "ok"}
    return EventSourceResponse(stream(), ping=0)

with TestClient(sse_app) as client:
    response = client.get("/events")
if response.status_code != 200:
    raise AssertionError("sse_status_not_200")
if "text/event-stream" not in response.headers.get("content-type", ""):
    raise AssertionError("sse_media_type_missing")
if "event: smoke" not in response.text or "data: ok" not in response.text:
    raise AssertionError("sse_payload_missing")

from agent import api as agent_api
routes = {getattr(route, "path", None) for route in agent_api.app.routes}
if "/health" not in routes or "/v1/jobs/{job_id}/events" not in routes:
    raise AssertionError("agent_routes_missing")
with TestClient(agent_api.app) as client:
    health = client.get("/health")
if health.status_code != 200 or health.json().get("status") != "ok":
    raise AssertionError("agent_health_failed")

registry = json.loads(
    (project_root / "deploy" / "mcp_registry.json").read_text(encoding="utf-8")
)
server_by_module = {
    "literature": "materials-literature",
    "property": "materials-property",
    "structure": "materials-structure",
    "materials_calc": "materials-calc",
    "matcurvs_tool": "matcurvs",
    "document_tool": "materials-document",
    "eln": "materials-eln",
}
expected_tools = {
    str(server.get("name")): len(server.get("tools") or [])
    for server in registry.get("servers") or []
}
tool_counts = {}
for module_name, server_name in server_by_module.items():
    module = importlib.import_module("mcp_servers." + module_name)
    server = getattr(module, "mcp", None)
    if server is None:
        raise AssertionError(f"mcp_server_missing:{module_name}")
    tools = asyncio.run(server.list_tools())
    tool_counts[module_name] = len(tools)
    if len(tools) != expected_tools.get(server_name):
        raise AssertionError(
            f"mcp_tool_count_mismatch:{module_name}:{len(tools)}"
            f"!={expected_tools.get(server_name)}"
        )

output_path.write_text(
    json.dumps(
        {
            "ok": True,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "sse_stream": True,
            "agent_api_import": True,
            "agent_health": True,
            "mcp_server_count": len(tool_counts),
            "mcp_tool_count": sum(tool_counts.values()),
            "mcp_tool_counts": tool_counts,
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
"""


PADDLE_SMOKE_PROGRAM = r"""
import json
import os
import sys
from pathlib import Path

project_root = Path(sys.argv[1]).resolve()
smoke_root = Path(sys.argv[2]).resolve()
output_path = Path(sys.argv[3]).resolve()
smoke_root.mkdir(parents=True, exist_ok=True)

model_root = project_root / "data" / "cache" / "paddlex" / "official_models"
model_names = [
    "PP-OCRv5_server_det",
    "PP-OCRv5_server_rec",
    "PP-LCNet_x1_0_textline_ori",
]
for name in model_names:
    model_dir = model_root / name
    if not (model_dir / "inference.pdiparams").is_file():
        raise AssertionError(f"model_weight_missing:{name}")
    if not (model_dir / "inference.yml").is_file():
        raise AssertionError(f"model_config_missing:{name}")

os.environ["HOME"] = str(smoke_root / "home")
os.environ["PADDLE_PDX_CACHE_HOME"] = str(smoke_root / "paddlex-cache")
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    doc_orientation_classify_model_name=None,
    doc_unwarping_model_name=None,
    text_detection_model_name="PP-OCRv5_server_det",
    text_detection_model_dir=str(model_root / "PP-OCRv5_server_det"),
    textline_orientation_model_name="PP-LCNet_x1_0_textline_ori",
    textline_orientation_model_dir=str(
        model_root / "PP-LCNet_x1_0_textline_ori"
    ),
    text_recognition_model_name="PP-OCRv5_server_rec",
    text_recognition_model_dir=str(model_root / "PP-OCRv5_server_rec"),
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=True,
    device="cpu",
)
image = np.full((64, 64, 3), 255, dtype=np.uint8)
image[16:48, 16:48] = 0
results = list(ocr.predict(image))
output_path.write_text(
    json.dumps(
        {
            "ok": True,
            "loaded_models": model_names,
            "loaded_model_count": len(model_names),
            "prediction_completed": True,
            "result_count": len(results),
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
"""


PLOTTRACER_SMOKE_PROGRAM = r"""
import contextlib
import io
import json
import os
import sys
from pathlib import Path

project_root = Path(sys.argv[1]).resolve()
smoke_root = Path(sys.argv[2]).resolve()
output_path = Path(sys.argv[3]).resolve()
smoke_root.mkdir(parents=True, exist_ok=True)
os.environ["HOME"] = str(smoke_root / "home")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, str(project_root))

import numpy as np
import plottracer
from rapidocr import RapidOCR

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    engine = RapidOCR()
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    image[16:48, 16:48] = 0
    result = engine(image)

from plottracer.cli import main as plottracer_main
help_code = 0
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    try:
        plottracer_main(["--help"])
    except SystemExit as exc:
        help_code = int(exc.code or 0)
if help_code != 0:
    raise AssertionError(f"plottracer_help_failed:{help_code}")

from scripts.plottracer_service import PlottracerRuntime

runtime = PlottracerRuntime()
ping = runtime.handle({"task": "ping", "request_id": "wp6-6-2"})
if ping.get("ready") is not True:
    raise AssertionError("plottracer_service_not_ready")

output_path.write_text(
    json.dumps(
        {
            "ok": True,
            "plottracer_version": getattr(plottracer, "__version__", None),
            "rapidocr_loaded": True,
            "rapidocr_inference_completed": True,
            "recognized_text_count": len(getattr(result, "txts", None) or ()),
            "cli_help_code": help_code,
            "service_ping_ready": True,
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
"""


def _run_python_probe(
    python: Path,
    program: str,
    args: Sequence[str],
    *,
    output_path: Path,
    environment: Mapping[str, str] | None = None,
    timeout: int = 300,
    root: Path,
    staging_root: Path,
    label: str,
) -> tuple[dict[str, Any], str]:
    run_env = os.environ.copy()
    run_env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
    )
    if environment:
        run_env.update(environment)
    completed = subprocess.run(
        [str(python), "-c", program, *args],
        cwd=str(staging_root),
        env=run_env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    combined = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
    sanitized = _sanitize_text(combined, root, staging_root)
    if completed.returncode != 0:
        raise Stage20WP6_6_2RebuildError(
            f"{label}_failed:exit={completed.returncode}:{sanitized[-2500:]}"
        )
    payload = _read_json(output_path, label=label)
    return payload, sanitized


def _probe_environment(
    python: Path,
    *,
    profile: str,
    expected_prefix: Path,
    output_path: Path,
    root: Path,
    staging_root: Path,
) -> tuple[dict[str, Any], str]:
    return _run_python_probe(
        python,
        ENVIRONMENT_PROBE_PROGRAM,
        [profile, str(expected_prefix), str(output_path)],
        output_path=output_path,
        environment={
            "HOME": str(staging_root / "probe-home"),
            "TMPDIR": str(staging_root / "probe-tmp"),
        },
        timeout=240,
        root=root,
        staging_root=staging_root,
        label=f"environment_probe_{profile}",
    )


def _validate_probe(
    profile: str,
    probe: Mapping[str, Any],
    lock: Mapping[str, Any],
    definition: Mapping[str, Any],
) -> dict[str, Any]:
    observed = probe.get("packages") or {}
    locked = lock.get("packages") or {}
    missing: list[str] = []
    mismatches: list[dict[str, Any]] = []
    for name, item in locked.items():
        expected = str((item or {}).get("version") or "")
        actual = observed.get(name)
        if actual is None:
            missing.append(name)
        elif str(actual) != expected:
            mismatches.append(
                {"package": name, "expected": expected, "actual": str(actual)}
            )
    allowed_extras = {"plottracer"} if profile == "plottracer" else set()
    unexpected = sorted(set(observed) - set(locked) - allowed_extras)
    expected_python = str(definition.get("python") or "")
    checks = dict(probe.get("runtime_checks") or {})
    issues: list[str] = []
    if probe.get("python_version") != expected_python:
        issues.append("python_version_mismatch")
    if missing:
        issues.append("packages_missing")
    if mismatches:
        issues.append("package_version_mismatch")
    if unexpected:
        issues.append("unexpected_packages")
    if checks.get("import_ok") is not True:
        issues.append("runtime_import_failed")
    if profile in {"agent_cpu", "agent_cu124"}:
        if checks.get("torch_version") != str(definition.get("torch") or ""):
            issues.append("torch_version_mismatch")
        if checks.get("torchvision_version") != str(
            definition.get("torchvision") or ""
        ):
            issues.append("torchvision_version_mismatch")
        if profile == "agent_cpu":
            if checks.get("torch_cuda_version") is not None:
                issues.append("cpu_profile_contains_cuda_torch")
            if checks.get("cuda_available") is not False:
                issues.append("cpu_profile_reports_cuda_available")
            cuda_runtime_packages = sorted(
                name
                for name in observed
                if (name.startswith("nvidia-") and name != "nvidia-ml-py")
                or name == "triton"
            )
            if cuda_runtime_packages:
                issues.append("cpu_profile_contains_cuda_runtime_packages")
        elif checks.get("torch_cuda_version") != "12.4":
            issues.append("cuda_profile_torch_runtime_mismatch")
    elif profile == "paddleocr":
        if checks.get("paddleocr_version") != str(
            definition.get("distribution") or ""
        ):
            issues.append("paddleocr_version_mismatch")
        if checks.get("paddlex_version") != str(definition.get("paddlex") or ""):
            issues.append("paddlex_version_mismatch")
        if checks.get("paddlepaddle_version") != str(
            definition.get("paddlepaddle") or ""
        ):
            issues.append("paddlepaddle_version_mismatch")
        if checks.get("numpy_version") != str(definition.get("numpy") or ""):
            issues.append("paddle_numpy_version_mismatch")
        if checks.get("opencv_version") != str(
            definition.get("opencv_contrib_python") or ""
        ):
            issues.append("paddle_opencv_version_mismatch")
    elif profile == "plottracer":
        if checks.get("plottracer_version") != str(
            definition.get("version") or ""
        ):
            issues.append("plottracer_version_mismatch")
        if checks.get("rapidocr_version") != str(
            definition.get("rapidocr") or ""
        ):
            issues.append("rapidocr_version_mismatch")
        if checks.get("onnxruntime_version") != str(
            definition.get("onnxruntime") or ""
        ):
            issues.append("plot_onnxruntime_version_mismatch")
        if checks.get("opencv_version") != str(
            definition.get("opencv_python") or ""
        ):
            issues.append("plot_opencv_version_mismatch")
        if checks.get("numpy_version") != str(definition.get("numpy") or ""):
            issues.append("plot_numpy_version_mismatch")
        source = (probe.get("direct_sources") or {}).get("plottracer") or {}
        expected_commit = str(definition.get("source_commit") or "")
        if expected_commit and expected_commit not in str(
            source.get("commit_id") or ""
        ):
            issues.append("plottracer_source_commit_mismatch")
    isolation_issues: list[str] = []
    pyvenv = probe.get("pyvenv_cfg") or {}
    if pyvenv.get("present") is not True:
        isolation_issues.append("pyvenv_cfg_missing")
    if pyvenv.get("include_system_site_packages") is not False:
        isolation_issues.append("system_site_packages_enabled")
    if probe.get("sys_prefix_matches_expected") is not True:
        isolation_issues.append("sys_prefix_mismatch")
    if probe.get("is_virtual_environment") is not True:
        isolation_issues.append("not_a_virtual_environment")
    if probe.get("external_site_packages_count") != 0:
        isolation_issues.append("external_site_packages_visible")
    if probe.get("site_packages_inside_environment") is not True:
        isolation_issues.append("site_packages_outside_environment")
    if probe.get("user_site_enabled") is not False:
        isolation_issues.append("user_site_enabled")
    if probe.get("duplicate_distribution_count") != 0:
        isolation_issues.append("duplicate_distributions")
    all_issues = sorted(set(issues + isolation_issues))
    return {
        "ok": not all_issues,
        "missing_packages": missing,
        "version_mismatches": mismatches,
        "unexpected_packages": unexpected,
        "isolation": {
            "ok": not isolation_issues,
            "include_system_site_packages": bool(
                pyvenv.get("include_system_site_packages")
            ),
            "pyvenv_cfg_present": bool(pyvenv.get("present")),
            "sys_prefix_matches_expected": bool(
                probe.get("sys_prefix_matches_expected")
            ),
            "is_virtual_environment": bool(
                probe.get("is_virtual_environment")
            ),
            "external_site_packages_count": int(
                probe.get("external_site_packages_count") or 0
            ),
            "site_packages_inside_environment": bool(
                probe.get("site_packages_inside_environment")
            ),
            "user_site_enabled": bool(probe.get("user_site_enabled")),
            "duplicate_distribution_count": int(
                probe.get("duplicate_distribution_count") or 0
            ),
            "issues": isolation_issues,
        },
        "issues": all_issues,
    }


def _run_pip_check(
    python: Path,
    *,
    root: Path,
    staging_root: Path,
) -> dict[str, Any]:
    run_env = os.environ.copy()
    run_env.update(
        {
            "HOME": str(staging_root / "pip-check-home"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
    )
    completed = subprocess.run(
        [str(python), "-m", "pip", "check"],
        cwd=str(staging_root),
        env=run_env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = _sanitize_text(
        (completed.stdout or "") + (completed.stderr or ""),
        root,
        staging_root,
    ).strip()
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "output": output[-2000:],
    }


def _runtime_smoke(
    python: Path,
    *,
    profile: str,
    root: Path,
    staging_root: Path,
    definition: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    smoke_root = staging_root / "smoke"
    output_path = staging_root / f"{profile}-smoke.json"
    common_env = {
        "HOME": str(smoke_root / "home"),
        "MPLCONFIGDIR": str(smoke_root / "mpl"),
        "TMPDIR": str(smoke_root / "tmp"),
        "PYTHONPATH": str(root),
    }
    if profile in {"agent_cpu", "agent_cu124"}:
        return _run_python_probe(
            python,
            AGENT_SMOKE_PROGRAM,
            [
                str(root),
                str(smoke_root),
                str(output_path),
                str(definition.get("torch") or ""),
                "cpu"
                if profile == "agent_cpu"
                else "12.4",
            ],
            output_path=output_path,
            environment=common_env,
            timeout=300,
            root=root,
            staging_root=staging_root,
            label=f"runtime_smoke_{profile}",
        )
    if profile == "paddleocr":
        return _run_python_probe(
            python,
            PADDLE_SMOKE_PROGRAM,
            [str(root), str(smoke_root), str(output_path)],
            output_path=output_path,
            environment=common_env,
            timeout=300,
            root=root,
            staging_root=staging_root,
            label="runtime_smoke_paddleocr",
        )
    if profile == "plottracer":
        return _run_python_probe(
            python,
            PLOTTRACER_SMOKE_PROGRAM,
            [str(root), str(smoke_root), str(output_path)],
            output_path=output_path,
            environment=common_env,
            timeout=300,
            root=root,
            staging_root=staging_root,
            label="runtime_smoke_plottracer",
        )
    raise Stage20WP6_6_2RebuildError(f"unsupported_profile:{profile}")


def _fingerprint(
    profile: str,
    probe: Mapping[str, Any],
    lock: Mapping[str, Any],
    definition: Mapping[str, Any],
) -> dict[str, Any]:
    payload = {
        "schema_version": FINGERPRINT_SCHEMA,
        "profile": profile,
        "python_version": probe.get("python_version"),
        "python_implementation": probe.get("python_implementation"),
        "machine": probe.get("machine"),
        "platform": probe.get("platform"),
        "lock": {
            "path": definition.get("lock_file") or lock.get("path"),
            "sha256": lock.get("sha256"),
            "package_count": lock.get("package_count"),
            "hash_count": lock.get("hash_count"),
        },
        "target": {
            "python": definition.get("python"),
            "environment": definition.get("environment"),
            "lock_file": definition.get("lock_file"),
            "torch": definition.get("torch"),
            "version": definition.get("version"),
            "source_commit": definition.get("source_commit"),
        },
        "packages": probe.get("packages") or {},
        "direct_sources": probe.get("direct_sources") or {},
        "runtime_checks": probe.get("runtime_checks") or {},
        "isolation": {
            "is_virtual_environment": bool(
                probe.get("is_virtual_environment")
            ),
            "include_system_site_packages": bool(
                (probe.get("pyvenv_cfg") or {}).get(
                    "include_system_site_packages"
                )
            ),
            "external_site_packages_count": probe.get(
                "external_site_packages_count"
            ),
            "site_packages_inside_environment": probe.get(
                "site_packages_inside_environment"
            ),
            "user_site_enabled": probe.get("user_site_enabled"),
            "duplicate_distribution_count": probe.get(
                "duplicate_distribution_count"
            ),
        },
    }
    payload["fingerprint_sha256"] = _canonical_json_sha256(payload)
    return payload


def _run_profile_rebuild(
    root: Path,
    *,
    profile: str,
    target: Mapping[str, Any],
    lock_integrity: Mapping[str, Any],
    python312: Path,
    python314: Path,
    temp_root: Path,
    bootstrap_temp_root: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    definition = dict((target.get("environments") or {}).get(profile) or {})
    environment_rel = str(definition.get("environment") or "")
    if not environment_rel:
        raise Stage20WP6_6_2RebuildError(f"target_environment_missing:{profile}")
    if progress is not None:
        progress(f"starting profile={profile} python={definition.get('python')}")
    staging_root = Path(
        tempfile.mkdtemp(prefix=f"{profile}-", dir=str(temp_root))
    )
    started = time.monotonic()
    log_text = ""
    environment_dir = staging_root / environment_rel
    external_bootstrap_temp: Path | None = None
    bootstrap_temp_storage = (
        "external_temporary"
        if bootstrap_temp_root is not None
        else "project_staging"
    )
    empty_before_install: bool | None = None
    lock_rel = LOCK_RELS[profile].as_posix()
    record: dict[str, Any] = {
        "schema_version": PROFILE_SCHEMA,
        "profile": profile,
        "status": "failed",
        "lock_integrity": dict(lock_integrity),
        "build_inputs": {},
        "dependency_resolution": {"ok": False, "package_count": 0},
        "hash_verification": {"ok": False},
        "clean_install": {"ok": False},
        "import_test": {"ok": False},
        "runtime_smoke_test": {"ok": False},
        "environment_isolation": {"ok": False},
        "reproducibility_status": "failed",
        "issues": [],
        "fingerprint": None,
    }
    try:
        build_inputs = _copy_build_inputs(root, staging_root, profile)
        record["build_inputs"] = build_inputs
        if build_inputs.get(lock_rel) != lock_integrity.get("sha256"):
            raise Stage20WP6_6_2RebuildError("staged_lock_sha256_mismatch")
        empty_before_install = not environment_dir.exists()
        if bootstrap_temp_root is not None:
            external_bootstrap_temp = Path(
                tempfile.mkdtemp(
                    prefix=f"{profile}-bootstrap-",
                    dir=str(bootstrap_temp_root),
                )
            )
            bootstrap_temp_dir = external_bootstrap_temp
        else:
            bootstrap_temp_dir = staging_root / ".build-tmp"
        bootstrap_payload, _raw_log, log_text = _run_bootstrap(
            root,
            staging_root,
            profile=profile,
            python312=python312,
            python314=python314,
            bootstrap_temp_dir=bootstrap_temp_dir,
            progress=progress,
        )
        record["clean_install"] = {
            "ok": False,
            "bootstrap_status": bootstrap_payload.get("status"),
            "empty_environment_before_install": empty_before_install,
            "environment_relative_path": environment_rel,
            "temporary_staging_created": True,
            "bootstrap_command_count": len(
                bootstrap_payload.get("commands") or []
            ),
        }
        command_audit = _command_ancestry(
            bootstrap_payload.get("commands") or [],
            lock_path=staging_root / LOCK_RELS[profile],
            profile=profile,
            definition=definition,
            staging_root=staging_root,
        )
        hash_ok = bool(
            lock_integrity.get("all_hashed")
            and command_audit.get("ok")
            and command_audit.get("require_hashes_for_lock")
            and command_audit.get("no_build_isolation_for_lock")
            and (
                profile != "plottracer"
                or command_audit.get("plottracer_commit_found")
            )
        )
        record["hash_verification"] = {
            "ok": hash_ok,
            "lock_sha256": lock_integrity.get("sha256"),
            "lock_package_count": int(
                lock_integrity.get("package_count") or 0
            ),
            "lock_hash_count": int(lock_integrity.get("hash_count") or 0),
            "require_hashes_for_lock": bool(
                command_audit.get("require_hashes_for_lock")
            ),
            "no_build_isolation_for_lock": bool(
                command_audit.get("no_build_isolation_for_lock")
            ),
            "plottracer_source_commit_pinned": bool(
                command_audit.get("plottracer_commit_found")
            ),
            "command_audit": command_audit,
        }
        python = environment_dir / "bin" / "python"
        if not python.is_file():
            raise Stage20WP6_6_2RebuildError("rebuilt_python_missing")
        probe, _probe_output = _probe_environment(
            python,
            profile=profile,
            expected_prefix=environment_dir,
            output_path=staging_root / f"{profile}-probe.json",
            root=root,
            staging_root=staging_root,
        )
        import_ok = bool(
            (probe.get("runtime_checks") or {}).get("import_ok") is True
        )
        record["import_test"] = {
            "ok": import_ok,
            "python_version": probe.get("python_version"),
            "python_implementation": probe.get("python_implementation"),
            "runtime_checks": probe.get("runtime_checks") or {},
        }
        lock = parse_runtime_lock(root / LOCK_RELS[profile])
        validation = _validate_probe(profile, probe, lock, definition)
        record["environment_isolation"] = validation["isolation"]
        record["issues"] = sorted(
            set(record.get("issues") or []) | set(validation["issues"])
        )
        pip_check = _run_pip_check(
            python,
            root=root,
            staging_root=staging_root,
        )
        dependency_ok = bool(validation["ok"] and pip_check.get("ok"))
        record["dependency_resolution"] = {
            "ok": dependency_ok,
            "missing_packages": validation["missing_packages"],
            "version_mismatches": validation["version_mismatches"],
            "unexpected_packages": validation["unexpected_packages"],
            "pip_check": pip_check,
            "package_count": int(probe.get("package_count") or 0),
        }
        fingerprint = _fingerprint(profile, probe, lock, definition)
        record["fingerprint"] = fingerprint
        smoke, _smoke_output = _runtime_smoke(
            python,
            profile=profile,
            root=root,
            staging_root=staging_root,
            definition=definition,
        )
        record["runtime_smoke_test"] = {
            **smoke,
            "ok": smoke.get("ok") is True,
        }
        issues = list(record.get("issues") or [])
        if not pip_check.get("ok"):
            issues.append("pip_check_failed")
        if smoke.get("ok") is not True:
            issues.append("runtime_smoke_failed")
        if not command_audit.get("ok"):
            issues.append("bootstrap_command_audit_failed")
        if empty_before_install is not True:
            issues.append("environment_not_empty_before_install")

        clean_install_ok = bool(
            empty_before_install is True
            and bootstrap_payload.get("status") == "created_and_verified"
            and dependency_ok
            and hash_ok
        )
        isolation = validation["isolation"]
        verified = bool(
            not issues and clean_install_ok and isolation.get("ok")
        )
        record.update(
            {
                "status": "verified" if verified else "failed",
                "clean_install": {
                    **record.get("clean_install", {}),
                    "ok": clean_install_ok,
                    "duration_seconds": round(
                        time.monotonic() - started, 3
                    ),
                },
                "reproducibility_status": (
                    "verified_clean_rebuild" if verified else "failed"
                ),
                "issues": sorted(set(issues)),
            }
        )
    except Exception as exc:
        portable = _sanitize_text(str(exc), root, staging_root)
        record["issues"] = sorted(
            set(record.get("issues") or []) | {portable}
        )
        record["status"] = "failed"
        record["reproducibility_status"] = "failed"
        if not log_text:
            log_text = portable + "\n"
        record["clean_install"] = {
            **record.get("clean_install", {}),
            "ok": False,
            "empty_environment_before_install": empty_before_install,
            "environment_relative_path": environment_rel,
            "temporary_staging_created": True,
            "duration_seconds": round(time.monotonic() - started, 3),
        }
    finally:
        staging_cleanup_ok = False
        bootstrap_temp_cleanup_ok = True
        cleanup_issues: list[str] = []
        try:
            if staging_root.exists():
                if staging_root.parent.resolve() != temp_root.resolve():
                    raise Stage20WP6_6_2RebuildError(
                        "temporary_staging_parent_mismatch"
                    )
                shutil.rmtree(staging_root)
            staging_cleanup_ok = not staging_root.exists()
        except (OSError, Stage20WP6_6_2RebuildError) as exc:
            cleanup_issues.append(
                _sanitize_text(
                    f"temporary_staging_cleanup_failed:{type(exc).__name__}:{exc}",
                    root,
                    staging_root,
                )
            )
        if external_bootstrap_temp is None:
            bootstrap_temp_cleanup_ok = staging_cleanup_ok
        if external_bootstrap_temp is not None:
            try:
                if external_bootstrap_temp.exists():
                    if (
                        bootstrap_temp_root is None
                        or external_bootstrap_temp.parent.resolve()
                        != bootstrap_temp_root.resolve()
                    ):
                        raise Stage20WP6_6_2RebuildError(
                            "bootstrap_temp_parent_mismatch"
                        )
                    shutil.rmtree(external_bootstrap_temp)
                bootstrap_temp_cleanup_ok = not external_bootstrap_temp.exists()
            except (OSError, Stage20WP6_6_2RebuildError) as exc:
                bootstrap_temp_cleanup_ok = False
                cleanup_issues.append(
                    _sanitize_text(
                        "bootstrap_temp_cleanup_failed:"
                        f"{type(exc).__name__}:{exc}",
                        root,
                        staging_root,
                    )
                )
        if cleanup_issues:
            record["issues"] = sorted(
                set(record.get("issues") or []) | set(cleanup_issues)
            )
            record["status"] = "failed"
            record["reproducibility_status"] = "failed"
        record["clean_install"] = {
            **record.get("clean_install", {}),
            "temporary_staging_cleaned": staging_cleanup_ok,
            "bootstrap_temp_storage": bootstrap_temp_storage,
            "bootstrap_temp_cleaned": bootstrap_temp_cleanup_ok,
            "duration_seconds": round(time.monotonic() - started, 3),
        }
        if progress is not None:
            progress(
                f"finished profile={profile} status={record.get('status')} "
                f"cleanup={str(staging_cleanup_ok).lower()}"
            )
    return record, log_text, definition


def _build_report(
    *,
    root: Path,
    target: Mapping[str, Any],
    source_identity: Mapping[str, Any],
    lock_integrity: Mapping[str, Any],
    profiles: Mapping[str, Any],
    existing_before: Mapping[str, Any],
    existing_after: Mapping[str, Any],
    temp_root: Path,
    artifact_digests: Mapping[str, str],
) -> dict[str, Any]:
    all_profiles_verified = all(
        (profiles.get(profile) or {}).get("status") == "verified"
        for profile in PROFILE_ORDER
    )
    locks_ok = all(
        (lock_integrity.get(profile) or {}).get("ok") is True
        for profile in PROFILE_ORDER
    )
    existing_unchanged = (
        existing_before.get("snapshot_sha256")
        == existing_after.get("snapshot_sha256")
    )
    project_envs_absent_after = not any(
        (existing_after.get("project_local_environments") or {}).values()
    )
    temp_clean = not temp_root.exists() or not any(temp_root.iterdir())
    bootstrap_temp_storage = {
        profile: ((profiles.get(profile) or {}).get("clean_install") or {}).get(
            "bootstrap_temp_storage"
        )
        or "project_staging"
        for profile in PROFILE_ORDER
    }
    bootstrap_temp_clean = all(
        ((profiles.get(profile) or {}).get("clean_install") or {}).get(
            "bootstrap_temp_cleaned"
        )
        is not False
        for profile in PROFILE_ORDER
    )
    clean_rebuild_verified = bool(
        all_profiles_verified
        and locks_ok
        and existing_unchanged
        and project_envs_absent_after
        and temp_clean
    )
    report_without_paths = {
        "schema_version": REPORT_SCHEMA,
        "generated_at": _utc_now(),
        "ok": clean_rebuild_verified,
        "status": (
            "wp6_6_2_clean_rebuild_verified"
            if clean_rebuild_verified
            else "wp6_6_2_clean_rebuild_incomplete"
        ),
        "wp6_6_2_complete": clean_rebuild_verified,
        "clean_rebuild_verified": clean_rebuild_verified,
        "blocker_id": BLOCKER_ID,
        "blocker_mandatory_id": BLOCKER_MANDATORY_ID,
        "blocker_status": "verified_resolved" if clean_rebuild_verified else "open",
        "release_ready": False,
        "release_manifest_created": False,
        "next_stage_started": False,
        "source_identity": dict(source_identity),
        "target": {
            "platform": target.get("platform") or {},
            "profile_order": list(PROFILE_ORDER),
            "profiles": {
                profile: {
                    "python": (target.get("environments") or {})
                    .get(profile, {})
                    .get("python"),
                    "environment": (target.get("environments") or {})
                    .get(profile, {})
                    .get("environment"),
                    "lock_file": (target.get("environments") or {})
                    .get(profile, {})
                    .get("lock_file"),
                }
                for profile in PROFILE_ORDER
            },
        },
        "locks": {profile: dict(lock_integrity[profile]) for profile in PROFILE_ORDER},
        "profiles": {
            profile: {
                key: value
                for key, value in (profiles.get(profile) or {}).items()
                if key != "fingerprint"
            }
            for profile in PROFILE_ORDER
        },
        "fingerprints": {
            profile: {
                "fingerprint_sha256": (
                    (profiles.get(profile) or {}).get("fingerprint") or {}
                ).get("fingerprint_sha256"),
                "package_count": len(
                    ((profiles.get(profile) or {}).get("fingerprint") or {}).get(
                        "packages"
                    )
                    or {}
                ),
            }
            for profile in PROFILE_ORDER
        },
        "existing_environment_preservation": {
            "inventory_available": bool(
                existing_before.get("inventory_available")
            ),
            "before_snapshot_sha256": existing_before.get("snapshot_sha256"),
            "after_snapshot_sha256": existing_after.get("snapshot_sha256"),
            "unchanged": existing_unchanged,
            "project_local_environments_absent_after": project_envs_absent_after,
        },
        "temporary_environment_cleanup": {
            "temp_root_relative": temp_root.relative_to(root).as_posix(),
            "removed": not temp_root.exists() or not any(temp_root.iterdir()),
            "bootstrap_temp_storage": bootstrap_temp_storage,
            "bootstrap_temp_buffers_removed": bootstrap_temp_clean,
        },
        "checks": {
            "four_profiles_verified": all_profiles_verified,
            "four_locks_exact_and_hashed": locks_ok,
            "existing_environments_unchanged": existing_unchanged,
            "project_local_environments_absent_after": project_envs_absent_after,
            "temporary_environments_removed": temp_clean,
            "bootstrap_temp_buffers_removed": bootstrap_temp_clean,
            "release_ready_remains_false": True,
        },
        "failed_checks": sorted(
            name
            for name, passed in {
                "four_profiles_verified": all_profiles_verified,
                "four_locks_exact_and_hashed": locks_ok,
                "existing_environments_unchanged": existing_unchanged,
                "project_local_environments_absent_after": project_envs_absent_after,
                "temporary_environments_removed": temp_clean,
                "bootstrap_temp_buffers_removed": bootstrap_temp_clean,
            }.items()
            if not passed
        ),
        "boundaries": {
            "existing_environments_modified": False,
            "production_services_stopped_or_restarted": False,
            "model_weights_downloaded": False,
            "model_weights_modified": False,
            "matcurvs_holdout_modified_or_executed": False,
            "production_config_or_database_modified": False,
            "formal_release_manifest_created": False,
            "git_mutated": False,
            "next_stage_started": False,
        },
        "artifacts": dict(artifact_digests),
        "note": (
            "WP6.6.2 only verifies the four locked runtime profiles. "
            "It does not resolve WP6_5-BLK-011 in the shared Agent CUDA "
            "environment and does not authorize WP6.6.3 or release."
        ),
    }
    if _report_has_personal_paths(report_without_paths):
        raise Stage20WP6_6_2RebuildError("report_contains_personal_absolute_path")
    return report_without_paths


def _short_digest(value: Any) -> str:
    text = str(value or "")
    return f"{text[:12]}…" if len(text) > 12 else text or "—"


def render_report(report: Mapping[str, Any]) -> str:
    profiles = report.get("profiles") or {}
    locks = report.get("locks") or {}
    existing = report.get("existing_environment_preservation") or {}
    lines = [
        "# Stage 20 WP6.6.2：四 profile 干净环境重建验收",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- 四个 profile 重建完成：`{str(report.get('clean_rebuild_verified')).lower()}`",
        f"- WP6.6.2 验收完成：`{str(report.get('wp6_6_2_complete')).lower()}`",
        f"- 阻断项：`{report.get('blocker_id')}` / `{report.get('blocker_status')}`",
        f"- 发布就绪：`{str(report.get('release_ready')).lower()}`",
        "- 本轮只在项目内临时目录重建并验证环境，完成后清理临时目录；不主动修改现有共享环境或启动服务。",
        "",
        "## 结果总览",
        "",
        "| Profile | Python | 锁包数 | 实际包数 | 锁与哈希 | 依赖闭包 | 导入 | 运行冒烟 | 隔离 | 结论 |",
        "| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |",
    ]
    for profile in PROFILE_ORDER:
        item = profiles.get(profile) or {}
        lock = locks.get(profile) or {}
        dep = item.get("dependency_resolution") or {}
        isolation = item.get("environment_isolation") or {}
        lines.append(
            "| `{profile}` | `{python}` | {lock_packages} | {packages} | `{lock_ok}` | `{dep_ok}` | "
            "`{import_ok}` | `{smoke_ok}` | `{isolation_ok}` | `{status}` |".format(
                profile=profile,
                python=(
                    (item.get("import_test") or {}).get("python_version") or "—"
                ),
                lock_packages=lock.get("package_count", "—"),
                packages=dep.get("package_count", "—"),
                lock_ok=str(bool(lock.get("ok"))).lower(),
                dep_ok=str(bool(dep.get("ok"))).lower(),
                import_ok=str(bool((item.get("import_test") or {}).get("ok"))).lower(),
                smoke_ok=str(
                    bool((item.get("runtime_smoke_test") or {}).get("ok"))
                ).lower(),
                isolation_ok=str(bool(isolation.get("ok"))).lower(),
                status=item.get("status") or "failed",
            )
        )
    lines.extend(
        [
            "",
            "## Profile 明细",
            "",
            "| Profile | 锁 SHA256 | 安装状态 | pip check | 用时（秒） | 未解决项 |",
            "| --- | --- | --- | --- | ---: | --- |",
        ]
    )
    for profile in PROFILE_ORDER:
        item = profiles.get(profile) or {}
        lock = locks.get(profile) or {}
        install = item.get("clean_install") or {}
        dep = item.get("dependency_resolution") or {}
        issues = item.get("issues") or []
        issue_text = "无" if not issues else "；".join(str(value) for value in issues)
        lines.append(
            "| `{profile}` | `{sha}` | `{bootstrap}` | `{pip}` | {duration} | {issues} |".format(
                profile=profile,
                sha=_short_digest(lock.get("sha256")),
                bootstrap=install.get("bootstrap_status") or "—",
                pip=str(bool((dep.get("pip_check") or {}).get("ok"))).lower(),
                duration=install.get("duration_seconds", "—"),
                issues=issue_text.replace("|", "\\|"),
            )
        )
    lines.extend(["", "运行冒烟摘要："])
    for profile in PROFILE_ORDER:
        smoke = (profiles.get(profile) or {}).get("runtime_smoke_test") or {}
        if profile in {"agent_cpu", "agent_cu124"}:
            detail = (
                f"torch={smoke.get('torch_version', '—')}, "
                f"cuda_available={str(bool(smoke.get('cuda_available'))).lower()}, "
                f"sse_stream={str(bool(smoke.get('sse_stream'))).lower()}, "
                f"MCP={smoke.get('mcp_server_count', '—')}/"
                f"{smoke.get('mcp_tool_count', '—')}"
            )
        elif profile == "paddleocr":
            detail = (
                f"模型数={smoke.get('loaded_model_count', '—')}, "
                f"推理完成={str(bool(smoke.get('prediction_completed'))).lower()}, "
                f"结果数={smoke.get('result_count', '—')}"
            )
        else:
            detail = (
                f"RapidOCR={str(bool(smoke.get('rapidocr_inference_completed'))).lower()}, "
                f"CLI help={smoke.get('cli_help_code', '—')}, "
                f"服务 ping={str(bool(smoke.get('service_ping_ready'))).lower()}"
            )
        lines.append(f"- `{profile}`：{detail}")
    lines.extend(
        [
            "",
            "## 关键验收字段",
            "",
            "| 检查项 | 结果 |",
            "| --- | --- |",
        ]
    )
    for name, passed in (report.get("checks") or {}).items():
        lines.append(f"| `{name}` | `{str(bool(passed)).lower()}` |")
    lines.extend(
        [
            "",
            "## 环境和指纹",
            "",
            f"- 已有环境快照前后一致：`{str(existing.get('unchanged')).lower()}`",
            f"- 项目内 `.venv` / `.venv-paddle` / `.venv-plottracer` 重建后不存在：`{str(existing.get('project_local_environments_absent_after')).lower()}`",
            "- 每个 profile 都从空的临时环境开始，使用 `--require-hashes` 按锁文件安装，并记录包清单和指纹；完整指纹在 `wp6_6_2_environment_fingerprints.json`。",
            "- PaddleOCR 使用项目内已存在的三个本地模型权重完成加载与推理；Plottracer 使用安装包内的 RapidOCR ONNX 权重完成加载与推理，未下载模型。",
        ]
    )
    temp_cleanup = report.get("temporary_environment_cleanup") or {}
    external_profiles = [
        profile
        for profile, storage in (
            temp_cleanup.get("bootstrap_temp_storage") or {}
        ).items()
        if storage == "external_temporary"
    ]
    if external_profiles:
        lines.append(
            "- pip 下载/构建缓冲区使用独立临时存储（"
            + "、".join(f"`{profile}`" for profile in external_profiles)
            + "），虚拟环境仍创建在项目临时目录中；每个 profile 完成后均已清理。"
        )
    failed = report.get("failed_checks") or []
    if failed:
        lines.extend(["", "## 未通过项", ""])
        lines.extend(f"- `{item}`" for item in failed)
    lines.extend(
        [
            "",
            "## 边界和后续",
            "",
            "- 本轮不改变共享 Agent CUDA 环境中的 `sse-starlette` 偏差，`WP6_5-BLK-011` 仍保持独立状态。",
            "- 本轮不启动 WP6.6.3，不执行 GPU 压力测试或模型训练，不创建正式 Release Manifest，不执行 Git 操作。",
            "- 当前 `release_ready=false`。只有人工复核完整重建证据后，才能决定是否进入下一个工作包。",
            "",
            "## 证据文件",
            "",
        ]
    )
    for path, digest in sorted((report.get("artifacts") or {}).items()):
        lines.append(f"- `{path}`：`{_short_digest(digest)}`")
    lines.append("")
    return "\n".join(lines)


def _failed_profile_record(
    profile: str,
    lock_integrity: Mapping[str, Any],
    issue: str,
) -> dict[str, Any]:
    return {
        "schema_version": PROFILE_SCHEMA,
        "profile": profile,
        "status": "failed",
        "lock_integrity": dict(lock_integrity),
        "build_inputs": {},
        "dependency_resolution": {"ok": False, "package_count": 0},
        "hash_verification": {"ok": False},
        "clean_install": {"ok": False},
        "import_test": {"ok": False},
        "runtime_smoke_test": {"ok": False},
        "environment_isolation": {"ok": False},
        "reproducibility_status": "failed",
        "issues": [issue],
        "fingerprint": None,
    }


def run_wp6_6_2_rebuild(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    overwrite: bool = False,
    python312: str | Path | None = None,
    python314: str | Path | None = None,
    temp_root: str | Path | None = None,
    bootstrap_temp_root: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP6_6_2RebuildError("project_root_missing")

    target_path = root / TARGET_COMBINATION_REL
    target = _read_json(target_path, label="runtime_target")
    environments = target.get("environments")
    if not isinstance(environments, Mapping):
        raise Stage20WP6_6_2RebuildError("runtime_target_environments_missing")

    output_base = (
        (root / output_dir).resolve()
        if output_dir is not None and not Path(output_dir).is_absolute()
        else Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (root / DEFAULT_OUTPUT_DIR_REL).resolve()
    )
    markdown = (
        (root / markdown_path).resolve()
        if markdown_path is not None and not Path(markdown_path).is_absolute()
        else Path(markdown_path).expanduser().resolve()
        if markdown_path is not None
        else (root / DEFAULT_MARKDOWN_REL).resolve()
    )
    for path in (output_base, markdown):
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise Stage20WP6_6_2RebuildError("output_outside_project_root") from exc

    profile_paths = {
        profile: output_base / PROFILE_JSON_NAME[profile]
        for profile in PROFILE_ORDER
    }
    fingerprint_path = output_base / FINGERPRINTS_NAME
    acceptance_path = output_base / ACCEPTANCE_NAME
    log_dir = output_base / LOG_DIR_NAME
    log_paths = {
        profile: log_dir / f"{profile}_install.log"
        for profile in PROFILE_ORDER
    }
    output_paths = [
        acceptance_path,
        fingerprint_path,
        markdown,
        *profile_paths.values(),
        *log_paths.values(),
    ]
    if len({path.resolve() for path in output_paths}) != len(output_paths):
        raise Stage20WP6_6_2RebuildError("output_paths_not_unique")
    resolved_output_paths = {path.resolve() for path in output_paths}
    for outer in resolved_output_paths:
        for inner in resolved_output_paths:
            if outer != inner and outer in inner.parents:
                raise Stage20WP6_6_2RebuildError(
                    "output_path_ancestor_collision"
                )
    if any(path.exists() and path.is_dir() for path in output_paths):
        raise Stage20WP6_6_2RebuildError("output_path_is_directory")
    input_paths = [target_path, *[root / rel for rel in LOCK_RELS.values()]]
    if {
        path.resolve() for path in output_paths
    } & {
        path.resolve() for path in input_paths
    }:
        raise Stage20WP6_6_2RebuildError("output_path_collides_with_input")
    if not overwrite and any(path.exists() for path in output_paths):
        raise Stage20WP6_6_2RebuildError("output_already_exists")

    temp_path = _safe_temp_root(root, temp_root)
    bootstrap_temp_path = _bootstrap_temp_root(bootstrap_temp_root)
    for path in (output_base, markdown):
        if temp_path == path or temp_path in path.parents or path in temp_path.parents:
            raise Stage20WP6_6_2RebuildError("temp_root_overlaps_output")
    if temp_path.exists() and any(temp_path.iterdir()):
        raise Stage20WP6_6_2RebuildError("temp_root_not_empty")
    if temp_path.exists():
        temp_path.rmdir()

    source_identity = _source_identity(root)
    locks = {
        profile: _lock_integrity(
            root,
            profile,
            dict(environments.get(profile) or {}),
        )
        for profile in PROFILE_ORDER
    }
    invalid_locks = [
        profile for profile, item in locks.items() if item.get("ok") is not True
    ]
    if invalid_locks:
        raise Stage20WP6_6_2RebuildError(
            "lock_integrity_failed:" + ",".join(invalid_locks)
        )
    base_python312 = _resolve_base_python(
        "3.12.4",
        python312,
        environment_name="MATERIAL_AGENT_PYTHON312",
    )
    base_python314 = _resolve_base_python(
        "3.14.10",
        python314,
        environment_name="MATERIAL_AGENT_PYTHON314",
    )
    existing_before = _existing_environment_snapshot(root)
    temp_path.mkdir(parents=True, exist_ok=True)
    profile_records: dict[str, dict[str, Any]] = {}
    logs: dict[str, str] = {}
    try:
        for profile in PROFILE_EXECUTION_ORDER:
            free_bytes = shutil.disk_usage(temp_path).free
            if free_bytes < MIN_FREE_BYTES:
                profile_records[profile] = _failed_profile_record(
                    profile,
                    locks[profile],
                    f"insufficient_disk_space:free_bytes={free_bytes}",
                )
                logs[profile] = "skipped: insufficient disk space\n"
                continue
            try:
                record, log_text, _definition = _run_profile_rebuild(
                    root,
                    profile=profile,
                    target=target,
                    lock_integrity=locks[profile],
                    python312=base_python312,
                    python314=base_python314,
                    temp_root=temp_path,
                    bootstrap_temp_root=bootstrap_temp_path,
                    progress=progress,
                )
            except Exception as exc:
                portable = _sanitize_text(str(exc), root)
                record = _failed_profile_record(
                    profile,
                    locks[profile],
                    f"profile_runner_failed:{type(exc).__name__}:{portable}",
                )
                log_text = portable + "\n"
            profile_records[profile] = record
            logs[profile] = log_text
    finally:
        if temp_path.exists() and not any(temp_path.iterdir()):
            temp_path.rmdir()
    existing_after = _existing_environment_snapshot(root)

    for profile in PROFILE_ORDER:
        if profile not in profile_records:
            profile_records[profile] = _failed_profile_record(
                profile,
                locks[profile],
                "profile_not_executed",
            )
            logs[profile] = "profile was not executed\n"

    serialized_evidence: dict[Path, str] = {}
    for profile in PROFILE_ORDER:
        serialized_evidence[log_paths[profile]] = _sanitize_text(
            logs.get(profile) or "install log unavailable\n",
            root,
        )
        serialized_evidence[profile_paths[profile]] = _json_text(
            profile_records[profile]
        )
    fingerprints = {
        "schema_version": FINGERPRINT_SCHEMA,
        "generated_at": _utc_now(),
        "profiles": {
            profile: (profile_records[profile].get("fingerprint") or {})
            for profile in PROFILE_ORDER
        },
    }
    serialized_evidence[fingerprint_path] = _json_text(fingerprints)
    evidence_digests = {
        path.relative_to(root).as_posix(): _sha256_bytes(text.encode("utf-8"))
        for path, text in serialized_evidence.items()
    }
    report = _build_report(
        root=root,
        target=target,
        source_identity=source_identity,
        lock_integrity=locks,
        profiles=profile_records,
        existing_before=existing_before,
        existing_after=existing_after,
        temp_root=temp_path,
        artifact_digests=evidence_digests,
    )
    acceptance_text = _json_text(report)
    markdown_text = render_report(report)
    serialized_evidence[acceptance_path] = acceptance_text
    serialized_evidence[markdown] = markdown_text

    for path, text in serialized_evidence.items():
        if _report_has_personal_paths(
            {"path": path.relative_to(root).as_posix(), "content": text}
        ):
            raise Stage20WP6_6_2RebuildError(
                f"artifact_contains_personal_absolute_path:"
                f"{path.relative_to(root).as_posix()}"
            )

    for path, text in serialized_evidence.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    artifact_sha256 = {
        path.relative_to(root).as_posix(): _sha256_bytes(text.encode("utf-8"))
        for path, text in serialized_evidence.items()
    }
    return {
        "ok": report["ok"],
        "status": report["status"],
        "wp6_6_2_complete": report["wp6_6_2_complete"],
        "clean_rebuild_verified": report["clean_rebuild_verified"],
        "blocker_id": BLOCKER_ID,
        "blocker_status": report["blocker_status"],
        "release_ready": False,
        "profiles": {
            profile: {
                "status": profile_records[profile].get("status"),
                "reproducibility_status": profile_records[profile].get(
                    "reproducibility_status"
                ),
                "issues": profile_records[profile].get("issues") or [],
            }
            for profile in PROFILE_ORDER
        },
        "failed_checks": report["failed_checks"],
        "artifact_paths": {
            "acceptance": acceptance_path.relative_to(root).as_posix(),
            "fingerprints": fingerprint_path.relative_to(root).as_posix(),
            "markdown": markdown.relative_to(root).as_posix(),
            "profiles": {
                profile: profile_paths[profile].relative_to(root).as_posix()
                for profile in PROFILE_ORDER
            },
            "logs": {
                profile: log_paths[profile].relative_to(root).as_posix()
                for profile in PROFILE_ORDER
            },
        },
        "artifact_sha256": artifact_sha256,
    }


__all__ = [
    "ACCEPTANCE_NAME",
    "DEFAULT_MARKDOWN_REL",
    "DEFAULT_OUTPUT_DIR_REL",
    "DEFAULT_TEMP_REL",
    "FINGERPRINTS_NAME",
    "PROFILE_ORDER",
    "Stage20WP6_6_2RebuildError",
    "render_report",
    "run_wp6_6_2_rebuild",
]
