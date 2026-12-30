"""Stage 20 WP6.4.5 clean environment rebuild and verification.

The audit creates two independent CPU environments from the committed lock
files, captures portable manifests, compares them byte-for-byte, and checks
the runtime import closure.  Temporary virtual environments are deleted after
each round; the reports contain logical project paths only.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from matcurvs_patch.runtime.stage20_wp6_environment import (
    BOOTSTRAP_SCRIPT_REL,
    DEFAULT_JSON_NAME as ENVIRONMENT_JSON_NAME,
    DEFAULT_REPORT_DIR_REL,
    LOCK_RELS,
    TARGET_COMBINATION_REL,
    Stage20WP6EnvironmentError,
    audit_wp6_4_environment,
    parse_runtime_lock,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/CLEAN_REBUILD_VERIFICATION.md")
DEFAULT_JSON_NAME = "wp6_4_clean_rebuild.json"
DEFAULT_TEMP_REL = Path(".stage20_wp645_tmp")
COMPONENT_REPORT_REL = (
    DEFAULT_REPORT_DIR_REL / "wp6_4_component_pinning.json"
)

REPORT_SCHEMA = "mat-ai/stage20-wp6.4-clean-rebuild/v1"
MANIFEST_SCHEMA = "mat-ai/stage20-wp6.4-rebuild-manifest/v1"
SUPPORTED_PROFILE = "all-cpu"
PROFILE_ENVIRONMENTS = {
    "all-cpu": ("agent_cpu", "paddleocr", "plottracer"),
}
EXPECTED_PACKAGE_COUNTS = {
    "agent_cpu": 126,
    "paddleocr": 72,
    "plottracer": 22,
}
PERSONAL_ABSOLUTE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:root|home)/[^\s\"'`]+"
)


class Stage20WP6CleanRebuildError(RuntimeError):
    """Raised when WP6.4.5 cannot safely start or write its reports."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_error_text(value: Any, staging_root: Path | None = None) -> str:
    text = str(value)
    if staging_root is not None:
        text = text.replace(str(staging_root), "<clean_rebuild_root>")
    return PERSONAL_ABSOLUTE_PATH_RE.sub("<local_path>", text)


def _canonical_json_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6CleanRebuildError(
            f"{label}_invalid:{type(exc).__name__}"
        ) from exc
    if not isinstance(payload, dict):
        raise Stage20WP6CleanRebuildError(f"{label}_not_object")
    return payload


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
        if absolute in seen:
            continue
        seen.add(absolute)
        if _python_version(absolute) == expected:
            return absolute
    raise Stage20WP6CleanRebuildError(
        f"base_python_not_found:expected={expected};"
        f"pass_explicit_argument_or_set={environment_name}"
    )


def _safe_temp_root(project_root: Path, value: str | Path | None) -> Path:
    raw = Path(value).expanduser() if value is not None else DEFAULT_TEMP_REL
    resolved = raw.resolve() if raw.is_absolute() else (project_root / raw).resolve()
    try:
        relative = resolved.relative_to(project_root)
    except ValueError as exc:
        raise Stage20WP6CleanRebuildError(
            "temporary_root_outside_project"
        ) from exc
    if not relative.parts:
        raise Stage20WP6CleanRebuildError("temporary_root_cannot_be_project_root")
    return resolved


def _validate_previous_reports(project_root: Path) -> dict[str, Any]:
    environment_path = (
        project_root
        / DEFAULT_REPORT_DIR_REL
        / ENVIRONMENT_JSON_NAME
    )
    component_path = project_root / COMPONENT_REPORT_REL
    if not environment_path.is_file():
        raise Stage20WP6CleanRebuildError("wp6_4_environment_report_missing")
    if not component_path.is_file():
        raise Stage20WP6CleanRebuildError("wp6_4_component_report_missing")

    environment = _read_json(environment_path, label="environment_report")
    component = _read_json(component_path, label="component_report")
    environment_steps = environment.get("steps") or {}
    environment_checks = environment.get("checks") or {}
    component_checks = component.get("checks") or {}
    environment_summary = environment.get("summary") or {}
    component_summary = component.get("summary") or {}
    issues: list[str] = []

    if environment.get("ok") is not True:
        issues.append("environment_report_not_ok")
    if environment.get("failed_checks"):
        issues.append("environment_report_has_failed_checks")
    expected_steps = {
        "6.4.1_target_combination",
        "6.4.2_dependency_declarations_and_locks",
        "6.4.3_controlled_environment_workflow",
    }
    if not expected_steps.issubset(environment_steps):
        issues.append("environment_report_steps_missing")
    if any(environment_steps.get(name) is not True for name in expected_steps):
        issues.append("environment_report_step_failed")
    if not environment_checks or any(
        value is False for value in environment_checks.values()
    ):
        issues.append("environment_report_check_failed")
    if environment_summary.get("undeclared_base_runtime_import_count") != 0:
        issues.append("environment_report_has_undeclared_imports")

    if component.get("ok") is not True:
        issues.append("component_report_not_ok")
    if component.get("failed_checks"):
        issues.append("component_report_has_failed_checks")
    if not component_checks or any(
        value is not True for value in component_checks.values()
    ):
        issues.append("component_report_check_failed")
    if component_summary.get("external_component_pin_count") != 4:
        issues.append("component_pin_count_is_not_four")

    return {
        "ok": not issues,
        "issues": sorted(set(issues)),
        "environment_report": {
            "path": environment_path.relative_to(project_root).as_posix(),
            "sha256": _sha256_file(environment_path),
            "status": environment.get("status"),
            "wp6_4_complete": environment.get("wp6_4_complete"),
        },
        "component_report": {
            "path": component_path.relative_to(project_root).as_posix(),
            "sha256": _sha256_file(component_path),
            "status": component.get("status"),
            "wp6_4_complete": component.get("wp6_4_complete"),
            "external_component_pin_count": component_summary.get(
                "external_component_pin_count"
            ),
        },
        "_environment": environment,
        "_component": component,
    }


def _source_identity(
    project_root: Path,
    *,
    previous_reports: Mapping[str, Any],
) -> dict[str, Any]:
    target_path = project_root / TARGET_COMBINATION_REL
    try:
        target = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6CleanRebuildError(
            f"runtime_target_invalid:{type(exc).__name__}"
        ) from exc

    component = previous_reports.get("_component") or {}
    components = component.get("components") or {}
    matcurvs = components.get("matcurvs_matdeplot") or {}
    llama = components.get("llama_server") or {}
    paddle = components.get("paddleocr") or {}
    plottracer = components.get("plottracer") or {}
    matcurvs_patches = matcurvs.get("runtime_patches") or []
    llama_binary = llama.get("binary") or {}

    lock_digests: dict[str, dict[str, Any]] = {}
    for name in PROFILE_ENVIRONMENTS[SUPPORTED_PROFILE]:
        relative = LOCK_RELS[name]
        path = project_root / relative
        lock_digests[name] = {
            "path": relative.as_posix(),
            "sha256": _sha256_file(path),
            "package_count": parse_runtime_lock(path).get("package_count"),
        }

    try:
        git_head = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        project_head = git_head.stdout.strip() if git_head.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        project_head = None

    return {
        "project_git_head": project_head,
        "runtime_target": {
            "path": TARGET_COMBINATION_REL.as_posix(),
            "sha256": _sha256_file(target_path),
        },
        "bootstrap_script": {
            "path": BOOTSTRAP_SCRIPT_REL.as_posix(),
            "sha256": _sha256_file(project_root / BOOTSTRAP_SCRIPT_REL),
        },
        "locks": lock_digests,
        "components": {
            "matcurvs_source_commit": str(
                matcurvs.get("expected_commit")
                or (target.get("runtime_components") or {})
                .get("matcurvs_source", {})
                .get("source_commit")
                or ""
            ),
            "matcurvs_runtime_patch_sha256": (
                (matcurvs_patches[0] or {}).get("patch_sha256")
                if matcurvs_patches
                else None
            ),
            "matcurvs_runtime_file_sha256": (
                (matcurvs_patches[0] or {}).get("effective_file_sha256")
                if matcurvs_patches
                else None
            ),
            "paddleocr_packages": {
                name: version
                for name, version in (paddle.get("packages") or {}).items()
            },
            "paddleocr_weights": sorted(
                (
                    {
                        "name": item.get("model"),
                        "sha256": item.get("weight_sha256"),
                    }
                    for item in (paddle.get("weights") or [])
                ),
                key=lambda item: str(item.get("name") or ""),
            ),
            "plottracer_source_commit": str(
                plottracer.get("source_commit")
                or (target.get("environments") or {})
                .get("plottracer", {})
                .get("source_commit")
                or ""
            ),
            "rapidocr_artifacts": sorted(
                (
                    {
                        "name": item.get("name"),
                        "sha256": item.get("sha256"),
                    }
                    for item in (plottracer.get("rapidocr_artifacts") or [])
                    if item.get("kind") == "model_weight"
                ),
                key=lambda item: str(item.get("name") or ""),
            ),
            "llama_server_source_commit": str(
                llama.get("source", {}).get("head")
                or (target.get("runtime_components") or {})
                .get("llama_server", {})
                .get("source_commit")
                or ""
            ),
            "llama_server_binary_sha256": (
                llama_binary.get("sha256")
                or (target.get("runtime_components") or {})
                .get("llama_server", {})
                .get("observed_binary_sha256")
            ),
        },
    }


def _copy_build_inputs(
    project_root: Path,
    staging_root: Path,
    profile: str,
) -> dict[str, str]:
    relative_paths = [
        TARGET_COMBINATION_REL,
        *[LOCK_RELS[name] for name in PROFILE_ENVIRONMENTS[profile]],
    ]
    digests: dict[str, str] = {}
    for relative in relative_paths:
        source = project_root / relative
        if not source.is_file():
            raise Stage20WP6CleanRebuildError(
                f"build_input_missing:{relative.as_posix()}"
            )
        destination = staging_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        digests[relative.as_posix()] = _sha256_file(destination)
    return digests


def _portable_command(command: list[str], staging_root: Path) -> list[str]:
    prefix = str(staging_root)
    redacted: list[str] = []
    for part in command:
        if part == prefix:
            redacted.append("<clean_rebuild_root>")
        elif part.startswith(prefix + os.sep):
            redacted.append("<clean_rebuild_root>" + part[len(prefix) :])
        else:
            redacted.append(part)
    return redacted


def _run_bootstrap(
    project_root: Path,
    staging_root: Path,
    *,
    profile: str,
    python312: Path,
    python314: Path,
    no_cache: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    temp_dir = staging_root / ".build-tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(project_root / BOOTSTRAP_SCRIPT_REL),
        "--root",
        str(staging_root),
        "--profile",
        profile,
        "--python312",
        str(python312),
        "--python314",
        str(python314),
        "--json",
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(temp_dir),
            "TEMP": str(temp_dir),
            "TMP": str(temp_dir),
        }
    )
    if no_cache:
        environment["PIP_NO_CACHE_DIR"] = "1"
    else:
        environment.pop("PIP_NO_CACHE_DIR", None)
    process = subprocess.Popen(
        command,
        cwd=str(project_root),
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    output_lines: list[str] = []
    assert process.stdout is not None
    for raw_line in process.stdout:
        line = raw_line.rstrip()
        if line:
            output_lines.append(line)
        if progress is not None:
            progress(line)
    return_code = process.wait()
    combined = "\n".join(output_lines)
    if return_code != 0:
        portable_tail = _portable_error_text(combined, staging_root)
        raise Stage20WP6CleanRebuildError(
            f"bootstrap_failed:exit={return_code}:{portable_tail[-2000:]}"
        )
    payload = None
    for index in range(len(output_lines) - 1, -1, -1):
        if not output_lines[index].lstrip().startswith("{"):
            continue
        try:
            candidate = json.loads("\n".join(output_lines[index:]))
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            payload = candidate
            break
    if payload is None:
        raise Stage20WP6CleanRebuildError("bootstrap_json_output_invalid")
    if payload.get("ok") is not True or payload.get("status") != "created_and_verified":
        raise Stage20WP6CleanRebuildError("bootstrap_did_not_create_verified_environment")
    return payload


ENVIRONMENT_PROBE_PROGRAM = r"""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
from urllib.parse import urlsplit

profile = sys.argv[1]
output_path = Path(sys.argv[2])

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
        return {"kind": "file", "path_sha256": __import__("hashlib").sha256(url.encode("utf-8")).hexdigest()}
    if scheme.startswith("git") or payload.get("vcs_info"):
        netloc = parts.hostname or ""
        path = parts.path
        safe_url = f"{scheme}://{netloc}{path}" if netloc or path else scheme
        vcs = payload.get("vcs_info") or {}
        return {
            "kind": "vcs",
            "url": safe_url,
            "commit_id": vcs.get("commit_id") or payload.get("resolved_commit_id"),
            "requested_revision": vcs.get("requested_revision") or payload.get("requested_revision"),
        }
    return {"kind": scheme if scheme else "direct"}

packages = {}
direct_sources = {}
for distribution in metadata.distributions():
    name = normalize(distribution.metadata.get("Name", ""))
    if not name:
        continue
    packages[name] = distribution.version
    source = portable_source(distribution)
    if source is not None:
        direct_sources[name] = source

result = {
    "python_version": platform.python_version(),
    "python_implementation": platform.python_implementation(),
    "machine": platform.machine(),
    "packages": dict(sorted(packages.items())),
    "direct_sources": dict(sorted(direct_sources.items())),
    "runtime_checks": {},
}

if profile == "agent_cpu":
    import torch
    result["runtime_checks"] = {
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_imported": True,
    }
elif profile == "paddleocr":
    import paddle
    import paddleocr
    result["runtime_checks"] = {
        "paddleocr_version": metadata.version("paddleocr"),
        "paddlepaddle_version": metadata.version("paddlepaddle"),
        "paddle_cuda_built": bool(paddle.is_compiled_with_cuda()),
        "paddleocr_imported": True,
    }
elif profile == "plottracer":
    import cv2
    import onnxruntime
    import plottracer
    import rapidocr
    result["runtime_checks"] = {
        "plottracer_version": metadata.version("plottracer"),
        "rapidocr_version": metadata.version("rapidocr"),
        "onnxruntime_version": metadata.version("onnxruntime"),
        "opencv_version": metadata.version("opencv-python"),
        "opencv_runtime_version": getattr(cv2, "__version__", None),
        "plottracer_imported": True,
        "rapidocr_imported": True,
        "onnxruntime_imported": True,
    }
else:
    raise SystemExit(f"unsupported profile: {profile}")

output_path.write_text(
    json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
"""


def _probe_environment(
    python: Path,
    profile: str,
    output_path: Path,
    *,
    staging_root: Path,
) -> dict[str, Any]:
    completed = subprocess.run(
        [str(python), "-c", ENVIRONMENT_PROBE_PROGRAM, profile, str(output_path)],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    if completed.returncode != 0:
        error = _portable_error_text(
            completed.stderr or completed.stdout,
            staging_root,
        )
        raise Stage20WP6CleanRebuildError(
            f"environment_probe_failed:{profile}:{error[-1600:]}"
        )
    return _read_json(output_path, label=f"probe_{profile}")


def _check_probe_against_lock(
    profile: str,
    probe: Mapping[str, Any],
    lock: Mapping[str, Any],
) -> list[str]:
    issues: list[str] = []
    observed = probe.get("packages") or {}
    locked = lock.get("packages") or {}
    for name, item in locked.items():
        expected = str((item or {}).get("version") or "")
        actual = observed.get(name)
        if actual is None:
            issues.append(f"package_missing:{profile}:{name}")
        elif str(actual) != expected:
            issues.append(
                f"package_version_mismatch:{profile}:{name}:{actual}!={expected}"
            )
    allowed_extra = {"plottracer"} if profile == "plottracer" else set()
    unexpected = sorted(set(observed) - set(locked) - allowed_extra)
    issues.extend(f"unexpected_package:{profile}:{name}" for name in unexpected)
    return issues


def _read_source_commit_from_direct(
    probe: Mapping[str, Any],
    package: str,
) -> str | None:
    direct = (probe.get("direct_sources") or {}).get(package) or {}
    if not isinstance(direct, Mapping):
        return None
    value = direct.get("commit_id")
    return str(value) if value else None


def _validate_runtime_checks(
    profile: str,
    probe: Mapping[str, Any],
    *,
    definition: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    checks = dict(probe.get("runtime_checks") or {})
    issues: list[str] = []
    if profile == "agent_cpu":
        if checks.get("torch_version") != str(definition.get("torch")):
            issues.append("cpu_torch_version_mismatch")
        if checks.get("torch_cuda_version") is not None:
            issues.append("cpu_profile_contains_cuda_torch")
        if checks.get("cuda_available") is not False:
            issues.append("cpu_profile_reports_cuda_available")
    elif profile == "paddleocr":
        if checks.get("paddleocr_version") != str(definition.get("distribution")):
            issues.append("paddleocr_version_mismatch")
        if checks.get("paddlepaddle_version") != str(definition.get("paddlepaddle")):
            issues.append("paddlepaddle_version_mismatch")
        if checks.get("paddleocr_imported") is not True:
            issues.append("paddleocr_import_failed")
    elif profile == "plottracer":
        if checks.get("plottracer_version") != str(definition.get("version")):
            issues.append("plottracer_version_mismatch")
        if checks.get("rapidocr_version") != str(definition.get("rapidocr")):
            issues.append("rapidocr_version_mismatch")
        if checks.get("onnxruntime_version") != str(definition.get("onnxruntime")):
            issues.append("onnxruntime_version_mismatch")
        if checks.get("plottracer_imported") is not True:
            issues.append("plottracer_import_failed")
        commit = _read_source_commit_from_direct(probe, "plottracer") or ""
        expected_commit = str(definition.get("source_commit") or "")
        if expected_commit and expected_commit not in commit:
            issues.append(
                f"plottracer_source_commit_mismatch:{commit or 'missing'}"
            )
        checks["plottracer_source_commit"] = commit or None
    return checks, issues


def _probe_rebuilt_environment(
    project_root: Path,
    staging_root: Path,
    *,
    profile: str,
    definition: Mapping[str, Any],
) -> dict[str, Any]:
    environment_rel = str(definition["environment"])
    environment_dir = staging_root / environment_rel
    python = environment_dir / "bin" / "python"
    if not python.is_file():
        raise Stage20WP6CleanRebuildError(
            f"rebuilt_python_missing:{profile}:{environment_rel}"
        )
    probe = _probe_environment(
        python,
        profile,
        staging_root / f"{profile}-probe.json",
        staging_root=staging_root,
    )
    lock_rel = LOCK_RELS[profile]
    lock = parse_runtime_lock(project_root / lock_rel)
    issues = _check_probe_against_lock(profile, probe, lock)
    runtime_checks, runtime_issues = _validate_runtime_checks(
        profile,
        probe,
        definition=definition,
    )
    issues.extend(runtime_issues)
    if issues:
        raise Stage20WP6CleanRebuildError(
            f"rebuilt_environment_invalid:{profile}:{','.join(sorted(set(issues)))}"
        )
    return {
        "environment": environment_rel,
        "python_version": probe.get("python_version"),
        "python_implementation": probe.get("python_implementation"),
        "machine": probe.get("machine"),
        "target_lock": {
            "path": lock_rel.as_posix(),
            "sha256": lock.get("sha256"),
            "package_count": lock.get("package_count"),
        },
        "packages": probe.get("packages") or {},
        "direct_sources": probe.get("direct_sources") or {},
        "runtime_checks": runtime_checks,
        "readiness": "verified",
    }


def _rebuild_once(
    project_root: Path,
    *,
    profile: str,
    target: Mapping[str, Any],
    source_identity: Mapping[str, Any],
    python312: Path,
    python314: Path,
    temp_root: Path,
    round_index: int,
    no_cache: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    temp_root.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(
            prefix=f"round-{round_index}-",
            dir=str(temp_root),
        )
    )
    try:
        inputs = _copy_build_inputs(project_root, staging_root, profile)
        bootstrap_result = _run_bootstrap(
            project_root,
            staging_root,
            profile=profile,
            python312=python312,
            python314=python314,
            no_cache=no_cache,
            progress=progress,
        )
        definitions = target.get("environments") or {}
        environments: dict[str, Any] = {}
        readiness: dict[str, Any] = {}
        for name in PROFILE_ENVIRONMENTS[profile]:
            definition = definitions.get(name)
            if not isinstance(definition, Mapping):
                raise Stage20WP6CleanRebuildError(
                    f"target_environment_missing:{name}"
                )
            environment = _probe_rebuilt_environment(
                project_root,
                staging_root,
                profile=name,
                definition=definition,
            )
            environments[name] = environment
            readiness[name] = environment["readiness"]
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "profile": profile,
            "platform": {
                "machine": (target.get("platform") or {}).get("machine"),
                "os": (target.get("platform") or {}).get("os"),
                "glibc": (target.get("platform") or {}).get("glibc"),
            },
            "inputs": dict(sorted(inputs.items())),
            "source_identity": dict(source_identity),
            "environments": environments,
            "component_readiness": readiness,
        }
        manifest["manifest_sha256"] = _canonical_json_sha256(manifest)
        return {
            "round": round_index,
            "ok": True,
            "bootstrap_status": bootstrap_result.get("status"),
            "manifest": manifest,
        }
    finally:
        if staging_root.parent != temp_root:
            raise Stage20WP6CleanRebuildError("unsafe_temporary_environment_cleanup")
        shutil.rmtree(staging_root, ignore_errors=False)


_MISSING = object()


def _compare_values(
    left: Any,
    right: Any,
    *,
    path: str = "",
    differences: list[dict[str, Any]] | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    if differences is None:
        differences = []
    if len(differences) >= limit:
        return differences
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            child_path = f"{path}.{key}" if path else str(key)
            _compare_values(
                left.get(key, _MISSING),
                right.get(key, _MISSING),
                path=child_path,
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
            _compare_values(
                left_item,
                right_item,
                path=f"{path}[{index}]",
                differences=differences,
                limit=limit,
            )
        return differences
    if left != right:
        differences.append(
            {
                "path": path,
                "left": None if left is _MISSING else left,
                "right": None if right is _MISSING else right,
            }
        )
    return differences


def _report_has_personal_paths(value: Any) -> bool:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return bool(PERSONAL_ABSOLUTE_PATH_RE.search(encoded))


def _build_plan(
    project_root: Path,
    *,
    profile: str,
    rounds: int,
    python312: Path,
    python314: Path,
    no_cache: bool,
) -> dict[str, Any]:
    return {
        "status": "plan_only",
        "profile": profile,
        "rounds": rounds,
        "temporary_root": DEFAULT_TEMP_REL.as_posix(),
        "environment_names": list(PROFILE_ENVIRONMENTS[profile]),
        "python_versions": {
            "python312": _python_version(python312),
            "python314": _python_version(python314),
        },
        "inputs": {
            "runtime_target": TARGET_COMBINATION_REL.as_posix(),
            "locks": [
                LOCK_RELS[name].as_posix()
                for name in PROFILE_ENVIRONMENTS[profile]
            ],
        },
        "gpu_profile": "explicit_cpu_only",
        "network_required": True,
        "package_cache_disabled": no_cache,
        "package_cache_policy": (
            "disabled_fresh_download" if no_cache else "hash_verified_cache_allowed"
        ),
    }


def audit_wp6_4_5(
    project_root: str | Path,
    *,
    profile: str = SUPPORTED_PROFILE,
    rounds: int = 2,
    python312: str | Path | None = None,
    python314: str | Path | None = None,
    temp_root: str | Path | None = None,
    no_cache: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Create two clean CPU environments and return the verification report."""
    root = Path(project_root).expanduser().resolve()
    if profile not in PROFILE_ENVIRONMENTS:
        raise Stage20WP6CleanRebuildError(
            f"unsupported_profile:{profile};supported=all-cpu"
        )
    if rounds < 2:
        raise Stage20WP6CleanRebuildError("clean_rebuild_requires_at_least_two_rounds")
    if not root.is_dir():
        raise Stage20WP6CleanRebuildError("project_root_missing")

    previous_reports = _validate_previous_reports(root)
    environment_audit = audit_wp6_4_environment(root, probe_environments=False)
    runtime_imports = environment_audit.get("runtime_imports") or {}
    base_import_ok = bool(
        runtime_imports.get("all_base_runtime_imports_declared")
    ) and not runtime_imports.get("undeclared_base_runtime_imports")

    resolved_python312 = _resolve_base_python(
        "3.12.4",
        python312,
        environment_name="MATERIAL_AGENT_PYTHON312",
    )
    resolved_python314 = _resolve_base_python(
        "3.14.10",
        python314,
        environment_name="MATERIAL_AGENT_PYTHON314",
    )
    planned_temp_root = _safe_temp_root(root, temp_root)
    source_identity = _source_identity(
        root,
        previous_reports=previous_reports,
    )
    try:
        target = _read_json(
            root / TARGET_COMBINATION_REL,
            label="runtime_target",
        )
    except Stage20WP6CleanRebuildError:
        raise

    rebuilds: list[dict[str, Any]] = []
    build_errors: list[str] = []
    for round_index in range(1, rounds + 1):
        try:
            rebuilds.append(
                _rebuild_once(
                    root,
                    profile=profile,
                    target=target,
                    source_identity=source_identity,
                    python312=resolved_python312,
                    python314=resolved_python314,
                    no_cache=no_cache,
                    temp_root=planned_temp_root,
                    round_index=round_index,
                    progress=progress,
                )
            )
        except (Stage20WP6CleanRebuildError, OSError, ValueError) as exc:
            build_errors.append(
                f"round_{round_index}:{type(exc).__name__}:"
                + _portable_error_text(exc, planned_temp_root)
            )
            break
    if planned_temp_root.exists() and not any(planned_temp_root.iterdir()):
        planned_temp_root.rmdir()

    successful_manifests = [
        item["manifest"]
        for item in rebuilds
        if item.get("ok") is True and isinstance(item.get("manifest"), Mapping)
    ]
    manifests_complete = len(successful_manifests) == rounds and rounds >= 2
    manifest_digests = [
        manifest.get("manifest_sha256")
        for manifest in successful_manifests
    ]
    comparison_differences: list[dict[str, Any]] = []
    if manifests_complete:
        baseline = successful_manifests[0]
        for candidate in successful_manifests[1:]:
            _compare_values(
                baseline,
                candidate,
                differences=comparison_differences,
            )
    clean_rebuild_match = bool(
        manifests_complete
        and len(set(manifest_digests)) == 1
        and not comparison_differences
    )

    component_ready = bool(successful_manifests) and all(
        all(value == "verified" for value in (manifest.get("component_readiness") or {}).values())
        for manifest in successful_manifests
    )
    lock_counts = {}
    for name in PROFILE_ENVIRONMENTS[profile]:
        lock = parse_runtime_lock(root / LOCK_RELS[name])
        lock_counts[name] = {
            "package_count": lock.get("package_count"),
            "all_exact": lock.get("all_exact"),
            "all_hashed": lock.get("all_hashed"),
            "issues": lock.get("issues") or [],
        }
    locks_ready = all(
        item["all_exact"] is True
        and item["all_hashed"] is True
        and not item["issues"]
        and item["package_count"] == EXPECTED_PACKAGE_COUNTS[name]
        for name, item in lock_counts.items()
    )

    report_without_checks: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "generated_at": _utc_now(),
        "scope": "Stage 20 WP6.4.5 CPU profile clean rebuild",
        "profile": profile,
        "expected_rebuild_rounds": rounds,
        "successful_rebuild_rounds": len(successful_manifests),
        "rebuilds": rebuilds,
        "build_errors": build_errors,
        "comparison": {
            "equal": clean_rebuild_match,
            "manifest_sha256": manifest_digests,
            "unique_manifest_sha256_count": len(set(manifest_digests)),
            "differences": comparison_differences,
        },
        "locks": lock_counts,
        "runtime_imports": runtime_imports,
        "previous_stage_evidence": {
            key: value
            for key, value in previous_reports.items()
            if not key.startswith("_")
        },
        "source_identity": source_identity,
        "gpu": {
            "profile": "explicit_cpu_only",
            "cuda_verified": False,
            "integrity_probe_executed": False,
            "reason": (
                "WP6.4.5 rebuilds and verifies the CPU profile; CUDA remains an "
                "optional accelerator profile and must not be reported as verified."
            ),
        },
            "dependency_cache": {
                "disabled": no_cache,
                "policy": (
                    "disabled_fresh_download"
                    if no_cache
                    else "hash_verified_cache_allowed"
                ),
            },
    }
    checks = {
        "environment_report_valid": bool(previous_reports.get("ok")),
        "component_pinning_valid": not any(
            issue.startswith("component_")
            for issue in (previous_reports.get("issues") or [])
        ),
        "dependency_locks_valid": locks_ready,
        "two_independent_rebuilds_completed": bool(
            len(successful_manifests) == rounds
            and rounds >= 2
            and not build_errors
        ),
        "clean_rebuild_manifests_match": clean_rebuild_match,
        "all_runtime_imports_declared": base_import_ok,
        "rebuilt_component_readiness_verified": component_ready,
        "cpu_only_delivery_declared": True,
        "no_personal_absolute_paths": not _report_has_personal_paths(
            report_without_checks
        ),
        "release_ready_remains_false": True,
    }
    failed_checks = sorted(name for name, passed in checks.items() if not passed)
    ok = not failed_checks
    wp6_4_complete = bool(ok)
    status = (
        "wp6_4_complete_cpu_only"
        if wp6_4_complete
        else "wp6_4_5_failed"
    )
    report = {
        **report_without_checks,
        "ok": ok,
        "status": status,
        "step": {"6.4.5_clean_rebuild_verification": ok},
        "checks": checks,
        "failed_checks": failed_checks,
        "wp6_4_complete": wp6_4_complete,
        "environment_reproducibility_ready": bool(
            ok and clean_rebuild_match and base_import_ok and component_ready
        ),
        "dependency_lock_present": all(
            item.get("all_hashed") is True
            for item in lock_counts.values()
        ),
        "undeclared_runtime_import_count": len(
            runtime_imports.get("undeclared_base_runtime_imports") or []
        ),
        "external_component_pin_count": 4
        if previous_reports.get("ok")
        else 0,
        "clean_rebuild_match": clean_rebuild_match,
        "gpu_profile": "explicit_cpu_only",
        "release_ready": False,
        "pending_steps": [] if wp6_4_complete else ["6.4.5"],
        "summary": {
            "profile": profile,
            "rebuild_round_count": rounds,
            "successful_rebuild_count": len(successful_manifests),
            "environment_count": len(PROFILE_ENVIRONMENTS[profile]),
            "manifest_sha256": manifest_digests,
            "clean_rebuild_match": clean_rebuild_match,
            "package_counts": {
                name: (item or {}).get("package_count")
                for name, item in lock_counts.items()
            },
            "gpu_profile": "explicit_cpu_only",
        },
        "boundaries": {
            "runtime_dependencies_installed": True,
            "package_cache_used": not no_cache,
            "fresh_network_downloads_forced": no_cache,
            "temporary_environments_removed": not planned_temp_root.exists()
            or not any(planned_temp_root.iterdir()),
            "models_downloaded": False,
            "model_weights_modified": False,
            "model_manifest_modified": False,
            "production_state_modified": False,
            "training_started": False,
            "holdout_executed": False,
            "release_manifest_created": False,
            "git_mutated": False,
        },
    }
    return report


def _short_digest(value: Any) -> str:
    text = str(value or "")
    return f"{text[:12]}…" if len(text) > 12 else text or "—"


def render_clean_rebuild_markdown(report: Mapping[str, Any]) -> str:
    checks = report.get("checks") or {}
    comparison = report.get("comparison") or {}
    summary = report.get("summary") or {}
    rebuilds = report.get("rebuilds") or []
    manifests = [
        item.get("manifest") or {}
        for item in rebuilds
        if isinstance(item, Mapping) and item.get("ok") is True
    ]
    lines = [
        "# Stage 20 WP6.4.5：干净环境重建与验证",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- WP6.4 整体完成：`{str(report.get('wp6_4_complete')).lower()}`",
        f"- 发布就绪：`{str(report.get('release_ready')).lower()}`",
        f"- GPU 口径：`{report.get('gpu_profile')}`（CUDA 未验证）",
        "",
        "## 验证结果",
        "",
        "| 检查项 | 结果 |",
        "| --- | --- |",
    ]
    labels = {
        "environment_report_valid": "WP6.4.1–WP6.4.3 报告有效",
        "component_pinning_valid": "WP6.4.4 组件固定有效",
        "dependency_locks_valid": "锁文件精确且含 SHA-256",
        "two_independent_rebuilds_completed": "两次独立重建完成",
        "clean_rebuild_manifests_match": "两次环境清单完全一致",
        "all_runtime_imports_declared": "基础运行时导入均有声明",
        "rebuilt_component_readiness_verified": "重建后的组件导入与版本检查通过",
        "cpu_only_delivery_declared": "明确声明 CPU-only 交付",
        "no_personal_absolute_paths": "报告不含个人绝对路径",
        "release_ready_remains_false": "发布门禁保持关闭",
    }
    for name, passed in checks.items():
        lines.append(f"| {labels.get(name, name)} | `{str(bool(passed)).lower()}` |")
    lines.extend(
        [
            "",
            "## 重建清单",
            "",
            f"- 目标 profile：`{report.get('profile')}`",
            f"- 重建轮次：{report.get('successful_rebuild_rounds')}/{report.get('expected_rebuild_rounds')}",
            f"- 环境数量：{summary.get('environment_count')}",
            f"- 清单 SHA-256：`{', '.join(_short_digest(item) for item in comparison.get('manifest_sha256') or []) or '—'}`",
            f"- 清单差异数：{len(comparison.get('differences') or [])}",
            f"- 依赖缓存策略：`{(report.get('dependency_cache') or {}).get('policy')}`",
            "",
            "| 轮次 | Python 3.12.4 | Python 3.14.10 | 包数量 | 结果 |",
            "| ---: | --- | --- | ---: | --- |",
        ]
    )
    for index, manifest in enumerate(manifests, start=1):
        environments = manifest.get("environments") or {}
        agent = (environments.get("agent_cpu") or {}).get("python_version") or "—"
        plot = (environments.get("plottracer") or {}).get("python_version") or "—"
        package_total = sum(
            len((item or {}).get("packages") or {})
            for item in environments.values()
        )
        lines.append(
            f"| {index} | {agent} | {plot} | {package_total} | `verified` |"
        )
    lines.extend(
        [
            "",
            "## 组件与输入",
            "",
            f"- MatCurvs 源码提交：`{((report.get('source_identity') or {}).get('components') or {}).get('matcurvs_source_commit') or '—'}`",
            f"- MatCurvs 运行时 patch：`{_short_digest(((report.get('source_identity') or {}).get('components') or {}).get('matcurvs_runtime_patch_sha256'))}`",
            f"- Plottracer 源码提交：`{((report.get('source_identity') or {}).get('components') or {}).get('plottracer_source_commit') or '—'}`",
            f"- llama-server 源码提交：`{((report.get('source_identity') or {}).get('components') or {}).get('llama_server_source_commit') or '—'}`",
            f"- llama-server 二进制：`{_short_digest(((report.get('source_identity') or {}).get('components') or {}).get('llama_server_binary_sha256'))}`",
            "",
            "## GPU 与边界",
            "",
            "- 本阶段交付 CPU profile：主 Agent 使用 CPU PyTorch，PaddleOCR 默认 CPU，Plottracer 使用 CPU ONNX Runtime。",
            "- 未对 CUDA profile 或当前 GPU 显存完整性做验收，因此不得把 GPU 标记为 ready。",
            "- 重建按锁文件安装依赖，所有发行包都经过 SHA-256 校验；默认允许使用本机内容寻址缓存，`--no-cache` 可强制重新联网下载。结束后删除临时虚拟环境，不修改生产模型、配置、服务、数据或 Git。",
            "- 本阶段不创建正式 Release Manifest，`release_ready` 仍为 `false`。",
            "",
            "## 复验命令",
            "",
            "```bash",
            "\"$MATERIAL_AGENT_PYTHON\" scripts/run_stage20_wp6_clean_rebuild.py \\",
            "  --profile all-cpu --rounds 2 --execute \\",
            "  --python312 /path/to/python3.12 --python314 /path/to/python3.14 \\",
            "  --no-cache \\",
            "  --overwrite --json",
            "```",
            "",
        ]
    )
    if report.get("failed_checks"):
        lines.extend(
            [
                "## 未通过项",
                "",
                *[f"- `{item}`" for item in report.get("failed_checks") or []],
                "",
            ]
        )
    if report.get("build_errors"):
        lines.extend(
            [
                "## 构建错误",
                "",
                *[f"- `{item}`" for item in report.get("build_errors") or []],
                "",
            ]
        )
    return "\n".join(lines)


def plan_wp6_4_5(
    project_root: str | Path,
    *,
    profile: str = SUPPORTED_PROFILE,
    rounds: int = 2,
    python312: str | Path | None = None,
    python314: str | Path | None = None,
    no_cache: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    if profile not in PROFILE_ENVIRONMENTS:
        raise Stage20WP6CleanRebuildError("unsupported_profile")
    if rounds < 2:
        raise Stage20WP6CleanRebuildError("clean_rebuild_requires_at_least_two_rounds")
    _validate_previous_reports(root)
    python312_path = _resolve_base_python(
        "3.12.4",
        python312,
        environment_name="MATERIAL_AGENT_PYTHON312",
    )
    python314_path = _resolve_base_python(
        "3.14.10",
        python314,
        environment_name="MATERIAL_AGENT_PYTHON314",
    )
    return _build_plan(
        root,
        profile=profile,
        rounds=rounds,
        python312=python312_path,
        python314=python314_path,
        no_cache=no_cache,
    )


def run_wp6_4_5_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    overwrite: bool = False,
    profile: str = SUPPORTED_PROFILE,
    rounds: int = 2,
    python312: str | Path | None = None,
    python314: str | Path | None = None,
    temp_root: str | Path | None = None,
    no_cache: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()

    def resolve_output(value: str | Path) -> Path:
        raw = Path(value).expanduser()
        resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise Stage20WP6CleanRebuildError(
                "output_outside_project_root"
            ) from exc
        return resolved

    report_dir = (
        resolve_output(output_dir)
        if output_dir
        else (root / DEFAULT_REPORT_DIR_REL).resolve()
    )
    markdown = (
        resolve_output(markdown_path)
        if markdown_path
        else (root / DEFAULT_MARKDOWN_REL).resolve()
    )
    json_path = report_dir / DEFAULT_JSON_NAME
    existing = [path for path in (json_path, markdown) if path.exists()]
    if existing and not overwrite:
        raise Stage20WP6CleanRebuildError(
            "output_already_exists:" + ",".join(path.name for path in existing)
        )
    report = audit_wp6_4_5(
        root,
        profile=profile,
        rounds=rounds,
        python312=python312,
        python314=python314,
        temp_root=temp_root,
        no_cache=no_cache,
        progress=progress,
    )
    report["artifacts"] = {
        "json": json_path.relative_to(root).as_posix(),
        "markdown": markdown.relative_to(root).as_posix(),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown.write_text(render_clean_rebuild_markdown(report), encoding="utf-8")
    return report


__all__ = [
    "DEFAULT_JSON_NAME",
    "DEFAULT_MARKDOWN_REL",
    "DEFAULT_REPORT_DIR_REL",
    "DEFAULT_TEMP_REL",
    "REPORT_SCHEMA",
    "SUPPORTED_PROFILE",
    "Stage20WP6CleanRebuildError",
    "audit_wp6_4_5",
    "plan_wp6_4_5",
    "render_clean_rebuild_markdown",
    "run_wp6_4_5_audit",
]
