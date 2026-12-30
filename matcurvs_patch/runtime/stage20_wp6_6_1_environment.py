"""Stage 20 WP6.6.1 read-only Agent CUDA environment deviation audit.

The work package inspects the already running Agent CUDA interpreter, its
``sys.path`` and package metadata, the hash-pinned CUDA lock file, active
services, and the project's direct ``sse-starlette`` usage.  It never creates
or edits an environment, installs packages, changes a service, or marks the
WP6_5-BLK-011 blocker resolved.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from matcurvs_patch.runtime.stage20_wp6_environment import (
    LOCK_RELS,
    REQUIREMENT_RELS,
    TARGET_COMBINATION_REL,
    parse_runtime_lock,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/WP6_6_1_ENVIRONMENT_REPORT.md")

AUDIT_NAME = "wp6_6_1_environment_audit.json"
DIFF_NAME = "wp6_6_1_dependency_diff.json"
FIX_PLAN_NAME = "wp6_6_1_fix_plan.json"
ROLLBACK_PLAN_NAME = "wp6_6_1_rollback_plan.json"

AUDIT_SCHEMA = "mat-ai/stage20-wp6.6.1-environment-audit/v1"
DIFF_SCHEMA = "mat-ai/stage20-wp6.6.1-dependency-diff/v1"
FIX_PLAN_SCHEMA = "mat-ai/stage20-wp6.6.1-fix-plan/v1"
ROLLBACK_SCHEMA = "mat-ai/stage20-wp6.6.1-rollback-plan/v1"

LOCK_REL = LOCK_RELS["agent_cu124"]
WP6_6_BASELINE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_baseline.json"
WP6_6_MAPPING_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_6_blocker_mapping.json"
WP6_5_BLOCKER_MATRIX_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_5_release_blocker_matrix.json"
WP6_4_5_ACCEPTANCE_REL = DEFAULT_OUTPUT_DIR_REL / "wp6_4_5_acceptance.json"
AGENT_API_REL = Path("agent/api.py")
BOOTSTRAP_REL = Path("scripts/bootstrap_runtime_env.py")

BLOCKER_ID = "WP6_5-BLK-011"
MANDATORY_ID = "sse_starlette_version_mismatch"
FOCUS_PACKAGES = (
    "sse-starlette",
    "fastapi",
    "starlette",
    "anyio",
    "mcp",
    "uvicorn",
)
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
PRODUCTION_SCAN_DIRS = (
    "agent",
    "mcp_servers",
    "matcurvs_patch",
    "scripts",
    "model_services",
    "materials_data_service",
)

READ_ONLY_BOUNDARIES = {
    "agent_cuda_environment_modified": False,
    "dependencies_installed_or_removed": False,
    "virtual_environment_created_or_deleted": False,
    "config_or_model_modified": False,
    "production_service_stopped_or_restarted": False,
    "gpu_inference_or_stress_test_executed": False,
    "matcurvs_holdout_modified_or_executed": False,
    "formal_release_manifest_created": False,
    "git_mutation_performed": False,
    "wp6_6_2_started": False,
}

_SENTINEL = "__MAT_AI_WP661_ENVIRONMENT__"
_NORMALIZE_RE = re.compile(r"[-_.]+")
_SECRET_FLAGS = frozenset(
    {
        "--token",
        "--api-key",
        "--apikey",
        "--authorization",
        "--password",
        "--secret",
    }
)
_SECRET_QUERY_KEYS = frozenset(
    {"token", "access_token", "api_key", "apikey", "authorization", "password", "secret"}
)

ENVIRONMENT_PROBE_PROGRAM = r"""
import contextlib
import hashlib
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

requested = json.loads(sys.argv[1])
focus_names = [re.sub(r"[-_.]+", "-", item).lower() for item in requested["focus_packages"]]


def canonical(value):
    return re.sub(r"[-_.]+", "-", str(value)).lower()


def under(path, parent):
    try:
        return os.path.commonpath(
            [os.path.abspath(str(path)), os.path.abspath(str(parent))]
        ) == os.path.abspath(str(parent))
    except (OSError, ValueError):
        return False


def package_origin(path):
    prefix = os.path.abspath(sys.prefix)
    base_prefix = os.path.abspath(sys.base_prefix)
    if prefix != base_prefix and under(path, prefix):
        return "environment"
    if under(path, base_prefix) or under(path, prefix):
        return "system_or_external"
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
            "origin_scope": package_origin(distribution_path),
        }
        if name in focus_names:
            item["requires"] = [str(value) for value in (distribution.requires or [])]
            item["requires_python"] = distribution.metadata.get("Requires-Python")
        occurrences.setdefault(name, []).append(item)
        active.setdefault(name, item)
    except Exception:
        continue

focus = {}
for name in focus_names:
    module_name = name.replace("-", "_")
    imported = False
    error_type = None
    module_path = None
    module_version = None
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            module = importlib.import_module(module_name)
        imported = True
        module_path = getattr(module, "__file__", None)
        module_version = getattr(module, "__version__", None)
    except Exception as exc:
        error_type = type(exc).__name__
    focus[name] = {
        "active": active.get(name),
        "occurrences": occurrences.get(name, []),
        "module": {
            "name": module_name,
            "imported": imported,
            "path": module_path,
            "version": module_version,
            "error_type": error_type,
        },
    }

try:
    site_packages = [os.path.abspath(value) for value in site.getsitepackages()]
except Exception:
    site_packages = []

try:
    user_site = site.getusersitepackages()
except Exception:
    user_site = None

pyvenv_path = Path(sys.prefix) / "pyvenv.cfg"
pyvenv_cfg = {
    "path": str(pyvenv_path),
    "exists": pyvenv_path.is_file(),
    "sha256": None,
    "content": None,
    "values": {},
}
if pyvenv_path.is_file():
    raw_cfg = pyvenv_path.read_bytes()
    text_cfg = raw_cfg.decode("utf-8", errors="replace")
    pyvenv_cfg["sha256"] = hashlib.sha256(raw_cfg).hexdigest()
    pyvenv_cfg["content"] = text_cfg
    values = {}
    for line in text_cfg.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    pyvenv_cfg["values"] = values

os_pretty_name = None
try:
    for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
        if line.startswith("PRETTY_NAME="):
            os_pretty_name = line.split("=", 1)[1].strip().strip('"')
            break
except OSError:
    pass

executable = os.path.abspath(sys.executable)
try:
    executable_resolved = str(Path(executable).resolve())
except OSError:
    executable_resolved = executable

payload = {
    "executable": executable,
    "executable_resolved": executable_resolved,
    "python_version": platform.python_version(),
    "python_implementation": platform.python_implementation(),
    "cwd": os.path.abspath(os.getcwd()),
    "sys_prefix": os.path.abspath(sys.prefix),
    "sys_base_prefix": os.path.abspath(sys.base_prefix),
    "is_virtual_environment": sys.prefix != sys.base_prefix,
    "pyvenv_cfg": pyvenv_cfg,
    "sys_path": [os.path.abspath(item) if item else "" for item in sys.path],
    "site_packages": site_packages,
    "user_site_enabled": bool(getattr(site, "ENABLE_USER_SITE", False)),
    "user_site": user_site,
    "no_user_site_flag": bool(sys.flags.no_user_site),
    "platform": {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "os_pretty_name": os_pretty_name,
        "glibc_version": platform.libc_ver()[1] or None,
    },
    "packages": dict(sorted(active.items())),
    "package_count": len(active),
    "distribution_occurrence_count": sum(len(values) for values in occurrences.values()),
    "duplicate_distributions": {
        name: values
        for name, values in sorted(occurrences.items())
        if len(values) > 1
    },
    "focus": focus,
}
print("__MAT_AI_WP661_ENVIRONMENT__" + json.dumps(payload, ensure_ascii=False, sort_keys=True))
"""


class Stage20WP6_6_1EnvironmentError(RuntimeError):
    """Raised when the WP6.6.1 audit cannot safely produce its evidence."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _canonical_name(value: str) -> str:
    return _NORMALIZE_RE.sub("-", str(value)).lower()


def _absolute_without_resolving(path: str | Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def _is_inside(path: str | Path, root: str | Path) -> bool:
    try:
        _absolute_without_resolving(path).relative_to(_absolute_without_resolving(root))
        return True
    except ValueError:
        return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json_text(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6_6_1EnvironmentError(
            f"{label}_invalid:{type(exc).__name__}"
        ) from exc
    if not isinstance(payload, dict):
        raise Stage20WP6_6_1EnvironmentError(f"{label}_not_object")
    return payload


def _resolve_output_path(root: Path, value: str | Path | None, default: Path) -> Path:
    candidate = Path(value).expanduser() if value is not None else default
    resolved = (
        _absolute_without_resolving(candidate)
        if candidate.is_absolute()
        else _absolute_without_resolving(root / candidate)
    )
    if not _is_inside(resolved, root):
        raise Stage20WP6_6_1EnvironmentError("output_path_outside_project")
    return resolved


def _source_evidence(root: Path, relative: Path) -> dict[str, Any]:
    path = root / relative
    return {
        "path": relative.as_posix(),
        "exists": path.is_file(),
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "sha256": _sha256_file(path) if path.is_file() else None,
    }


def probe_agent_environment(
    root: Path,
    python: str | Path,
    *,
    timeout_seconds: int = 60,
) -> dict[str, Any]:
    """Inspect an existing interpreter without installing or changing packages."""
    interpreter = _absolute_without_resolving(python)
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise Stage20WP6_6_1EnvironmentError("agent_python_missing_or_not_executable")
    request = {"focus_packages": list(FOCUS_PACKAGES), "project_root": str(root)}
    with tempfile.TemporaryDirectory(prefix="mat_ai_wp661_probe_") as temp:
        environment = os.environ.copy()
        environment.update(
            {
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "YOLO_CONFIG_DIR": temp,
                "XDG_CACHE_HOME": temp,
                "XDG_CONFIG_HOME": temp,
                "MPLCONFIGDIR": temp,
            }
        )
        try:
            completed = subprocess.run(
                [str(interpreter), "-c", ENVIRONMENT_PROBE_PROGRAM, json.dumps(request)],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env=environment,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise Stage20WP6_6_1EnvironmentError(
                f"environment_probe_failed:{type(exc).__name__}"
            ) from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip().splitlines()[-1:] or ["unknown"]
        raise Stage20WP6_6_1EnvironmentError(
            f"environment_probe_exit_{completed.returncode}:{detail[0][:300]}"
        )
    raw = None
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(_SENTINEL):
            raw = line[len(_SENTINEL) :]
            break
    if raw is None:
        raise Stage20WP6_6_1EnvironmentError("environment_probe_json_missing")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise Stage20WP6_6_1EnvironmentError("environment_probe_json_invalid") from exc
    if not isinstance(payload, dict):
        raise Stage20WP6_6_1EnvironmentError("environment_probe_not_object")
    payload["interpreter_path"] = interpreter.as_posix()
    try:
        payload["interpreter_resolved_path"] = interpreter.resolve().as_posix()
    except OSError:
        payload["interpreter_resolved_path"] = interpreter.as_posix()
    payload["probe_ok"] = True
    return payload


def _run_pip_command(
    root: Path,
    python: str | Path,
    args: Sequence[str],
    *,
    timeout_seconds: int = 60,
) -> dict[str, Any]:
    interpreter = _absolute_without_resolving(python)
    command = [str(interpreter), "-m", "pip", *args]
    with tempfile.TemporaryDirectory(prefix="mat_ai_wp661_pip_") as temp:
        environment = os.environ.copy()
        environment.update(
            {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PIP_NO_INDEX": "1",
                "PIP_DISABLE_PIP_VERSION_CHECK": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "XDG_CACHE_HOME": temp,
                "XDG_CONFIG_HOME": temp,
            }
        )
        try:
            completed = subprocess.run(
                command,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                env=environment,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "command": command,
                "returncode": None,
                "stdout": "",
                "stderr": "",
                "error": f"{type(exc).__name__}:{exc}",
            }
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
        "error": None,
    }


def _parse_requirement_declarations(root: Path) -> dict[str, Any]:
    declarations: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    for relative in REQUIREMENT_RELS:
        path = root / relative
        if not path.is_file():
            issues.append(f"missing:{relative.as_posix()}")
            continue
        for line_number, raw_line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw_line.split(" #", 1)[0].strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            match = re.match(
                r"^(?P<name>[A-Za-z0-9_.-]+)(?:\[[^]]+\])?\s*(?P<rest>.*)$",
                line,
            )
            if not match:
                issues.append(f"unparsed:{relative.as_posix()}:{line_number}")
                continue
            name = _canonical_name(match.group("name"))
            rest = match.group("rest").strip()
            version_match = re.match(r"^==\s*([^;\s]+)", rest)
            item = declarations.setdefault(
                name, {"declared_versions": [], "sources": []}
            )
            if version_match:
                version = version_match.group(1)
                if version not in item["declared_versions"]:
                    item["declared_versions"].append(version)
            item["sources"].append(relative.as_posix())
    for item in declarations.values():
        item["sources"] = sorted(set(item["sources"]))
        item["declared_versions"] = sorted(set(item["declared_versions"]))
        if len(item["declared_versions"]) > 1:
            issues.append(
                "conflicting_direct_versions:"
                + ",".join(item["declared_versions"])
            )
    return {
        "declarations": dict(sorted(declarations.items())),
        "direct_package_names": sorted(declarations),
        "issues": sorted(set(issues)),
    }


def _parse_constraint(raw: str) -> dict[str, Any] | None:
    try:
        from packaging.requirements import Requirement

        requirement = Requirement(raw)
        marker = requirement.marker
        active = marker is None or marker.evaluate({"extra": ""})
        return {
            "name": _canonical_name(requirement.name),
            "specifier": str(requirement.specifier),
            "raw": raw,
            "marker": str(marker) if marker is not None else None,
            "active_for_base_environment": bool(active),
            "parts": requirement,
        }
    except Exception:
        head, _, marker = raw.partition(";")
        marker_text = marker.strip()
        if marker_text and re.search(r"\bextra\s*==", marker_text):
            return None
        match = re.match(
            r"^([A-Za-z0-9_.-]+)(?:\[[^]]+\])?\s*(.*)$", head.strip()
        )
        if not match:
            return None
        return {
            "name": _canonical_name(match.group(1)),
            "specifier": match.group(2).strip(),
            "raw": raw,
            "marker": marker_text or None,
            "active_for_base_environment": True,
            "parts": None,
        }


def _specifier_contains(specifier: str, version: str | None) -> bool | None:
    if not specifier or not version:
        return None
    try:
        from packaging.specifiers import SpecifierSet

        return bool(SpecifierSet(specifier).contains(version, prereleases=True))
    except Exception:
        return None


def _build_constraints(
    probe: Mapping[str, Any],
    focus: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    focus_names = set(focus)
    for parent_name, detail in sorted(focus.items()):
        parent_version = detail.get("actual_version")
        for raw in detail.get("requires") or []:
            parsed = _parse_constraint(str(raw))
            if parsed is None or not parsed["active_for_base_environment"]:
                continue
            child = parsed["name"]
            if child not in focus_names:
                continue
            child_version = (focus.get(child) or {}).get("actual_version")
            satisfied = _specifier_contains(parsed["specifier"], child_version)
            records.append(
                {
                    "parent": parent_name,
                    "parent_version": parent_version,
                    "child": child,
                    "child_active_version": child_version,
                    "specifier": parsed["specifier"],
                    "raw_requirement": parsed["raw"],
                    "marker": parsed["marker"],
                    "satisfied": satisfied,
                }
            )
    return records


def _requires_python_satisfied(
    requires_python: str | None, python_version: str | None
) -> bool | None:
    if not requires_python or not python_version:
        return None
    return _specifier_contains(requires_python, python_version)


def _classify_search_path(path: str, probe: Mapping[str, Any]) -> str:
    if not path:
        return "project_cwd"
    prefix = str(probe.get("sys_prefix") or "")
    base_prefix = str(probe.get("sys_base_prefix") or "")
    is_venv = bool(probe.get("is_virtual_environment"))
    if is_venv and prefix and _is_inside(path, prefix):
        return "environment"
    if base_prefix and _is_inside(path, base_prefix):
        return "base_python"
    return "external"


def _environment_snapshot(
    root: Path,
    probe: Mapping[str, Any],
    target_environment: Mapping[str, Any],
    target_platform: Mapping[str, Any],
) -> dict[str, Any]:
    pyvenv_cfg = dict(probe.get("pyvenv_cfg") or {})
    values = pyvenv_cfg.get("values") or {}
    raw_include = values.get("include-system-site-packages")
    include_system = (
        None if raw_include is None else str(raw_include).lower() == "true"
    )
    interpreter_path = str(probe.get("interpreter_path") or probe.get("executable") or "")
    interpreter_resolved = str(
        probe.get("interpreter_resolved_path") or probe.get("executable_resolved") or ""
    )
    actual_platform = probe.get("platform") or {}
    platform_matches = (
        actual_platform.get("os_pretty_name") == target_platform.get("os")
        and actual_platform.get("machine") == target_platform.get("machine")
        and actual_platform.get("glibc_version") == target_platform.get("glibc")
    )
    sys_path = [
        {
            "order": index,
            "path": value,
            "scope": _classify_search_path(str(value), probe),
        }
        for index, value in enumerate(probe.get("sys_path") or [], start=1)
    ]
    site_packages = [
        {
            "order": index,
            "path": value,
            "scope": _classify_search_path(str(value), probe),
        }
        for index, value in enumerate(probe.get("site_packages") or [], start=1)
    ]
    return {
        "interpreter_path": interpreter_path,
        "interpreter_resolved_path": interpreter_resolved,
        "interpreter_scope": "project" if _is_inside(interpreter_path, root) else "external",
        "environment_outside_project": not _is_inside(probe.get("sys_prefix") or "", root),
        "python_version": probe.get("python_version"),
        "python_implementation": probe.get("python_implementation"),
        "expected_python_version": target_environment.get("python"),
        "python_matches_target": probe.get("python_version")
        == target_environment.get("python"),
        "pip_version": ((probe.get("packages") or {}).get("pip") or {}).get("version"),
        "sys_prefix": probe.get("sys_prefix"),
        "sys_base_prefix": probe.get("sys_base_prefix"),
        "is_virtual_environment": probe.get("is_virtual_environment"),
        "pyvenv_cfg": pyvenv_cfg,
        "include_system_site_packages": include_system,
        "user_site_enabled": probe.get("user_site_enabled"),
        "user_site": probe.get("user_site"),
        "no_user_site_flag": probe.get("no_user_site_flag"),
        "sys_path": sys_path,
        "site_packages": site_packages,
        "platform": actual_platform,
        "platform_matches_target": platform_matches,
        "visible_package_count": probe.get("package_count", 0),
        "visible_distribution_occurrence_count": probe.get(
            "distribution_occurrence_count", 0
        ),
        "duplicate_distribution_count": len(
            probe.get("duplicate_distributions") or {}
        ),
    }


def _focus_package_analysis(
    probe: Mapping[str, Any],
    lock: Mapping[str, Any],
    declarations: Mapping[str, Any],
) -> dict[str, Any]:
    lock_packages = lock.get("packages") or {}
    direct_names = set(declarations.get("direct_package_names") or [])
    focus_probe = probe.get("focus") or {}
    preliminary: dict[str, dict[str, Any]] = {}
    for name in FOCUS_PACKAGES:
        detail = focus_probe.get(name) or {}
        active = detail.get("active") or {}
        occurrences = detail.get("occurrences") or []
        module = detail.get("module") or {}
        lock_item = lock_packages.get(name) or {}
        preliminary[name] = {
            "package": name,
            "lock_version": lock_item.get("version"),
            "lock_hashes": lock_item.get("hashes") or [],
            "actual_version": active.get("version"),
            "distribution_path": active.get("distribution_path"),
            "origin_scope": active.get("origin_scope"),
            "occurrences": occurrences,
            "environment_local_occurrence": any(
                item.get("origin_scope") == "environment" for item in occurrences
            ),
            "system_occurrence": any(
                item.get("origin_scope") == "system_or_external"
                for item in occurrences
            ),
            "module": module,
            "direct_dependency": name in direct_names,
            "dependency_role": "direct" if name in direct_names else "transitive",
            "requires": active.get("requires") or [],
            "requires_python": active.get("requires_python"),
            "python_satisfies_requires_python": _requires_python_satisfied(
                active.get("requires_python"), probe.get("python_version")
            ),
            "lock_matches_actual": bool(
                lock_item.get("version")
                and active.get("version")
                and str(lock_item.get("version")) == str(active.get("version"))
            ),
        }

    constraints = _build_constraints(probe, preliminary)
    for name, item in preliminary.items():
        item["required_by"] = sorted(
            {
                entry["parent"]
                for entry in constraints
                if entry.get("child") == name and entry.get("parent") != name
            }
        )
        item["parent_constraints"] = [
            entry for entry in constraints if entry.get("child") == name
        ]
    return {"packages": preliminary, "constraints": constraints}


def _dependency_recommendation(category: str) -> str:
    mapping = {
        "version_mismatch": (
            "在受授权的隔离环境中按锁文件安装精确版本；验证通过前不得宣称运行时闭包已对齐。"
        ),
        "missing_dependency": "在隔离环境中按锁文件补齐该发行包，或明确停用依赖它的能力。",
        "expected_tooling": "属于安装工具链，单独记录，不纳入运行时锁文件差异结论。",
        "external_environment_extra": (
            "位于共享系统环境且不在锁文件中，只作环境背景记录，不计入项目锁文件闭包。"
        ),
        "unexpected_environment_extra": (
            "位于当前虚拟环境但不在锁文件中；受控重建时应移除或明确分类。"
        ),
    }
    return mapping.get(category, "需要在隔离环境复验后由人工复核。")


def _dependency_diff(
    probe: Mapping[str, Any],
    lock: Mapping[str, Any],
    focus_analysis: Mapping[str, Any],
) -> dict[str, Any]:
    lock_packages = lock.get("packages") or {}
    observed = probe.get("packages") or {}
    lock_entries: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    project_lock_packages: list[str] = []
    system_lock_packages: list[str] = []
    missing_lock_packages: list[str] = []

    for name in sorted(lock_packages):
        expected = str((lock_packages.get(name) or {}).get("version") or "")
        actual_item = observed.get(name) or {}
        actual = str(actual_item.get("version") or "") or None
        origin_scope = actual_item.get("origin_scope")
        actual_path = actual_item.get("distribution_path")
        if actual is None:
            status = "missing"
            category = "missing_dependency"
            affects_runtime = True
            missing_lock_packages.append(name)
        elif actual == expected:
            status = "matched"
            category = "matched"
            affects_runtime = False
        elif name in TOOLING_PACKAGES:
            status = "version_mismatch"
            category = "expected_tooling"
            affects_runtime = False
        else:
            status = "version_mismatch"
            category = "version_mismatch"
            affects_runtime = True
        if actual is not None:
            if origin_scope == "environment":
                project_lock_packages.append(name)
            else:
                system_lock_packages.append(name)
        entry = {
            "package": name,
            "expected_version": expected,
            "actual_version": actual,
            "status": status,
            "category": category,
            "origin_scope": origin_scope,
            "actual_path": actual_path,
            "affects_runtime_closure": affects_runtime,
        }
        lock_entries.append(entry)
        if status != "matched":
            differences.append(
                {
                    **entry,
                    "impact": (
                        "锁文件要求 "
                        + expected
                        + "，当前生效版本为 "
                        + str(actual)
                        + "。"
                        if actual is not None
                        else "锁文件要求该包，但当前解释器未发现对应发行版。"
                    ),
                    "recommendation": _dependency_recommendation(category),
                }
            )

    extra_packages: list[dict[str, Any]] = []
    for name in sorted(set(observed) - set(lock_packages)):
        item = observed.get(name) or {}
        origin_scope = item.get("origin_scope")
        if name in TOOLING_PACKAGES:
            category = "expected_tooling"
        elif origin_scope == "environment":
            category = "unexpected_environment_extra"
        else:
            category = "external_environment_extra"
        extra_packages.append(
            {
                "package": name,
                "actual_version": item.get("version"),
                "origin_scope": origin_scope,
                "actual_path": item.get("distribution_path"),
                "category": category,
                "counts_toward_project_lock_closure": False,
                "recommendation": _dependency_recommendation(category),
            }
        )

    duplicates: list[dict[str, Any]] = []
    for name, occurrences in sorted(
        (probe.get("duplicate_distributions") or {}).items()
    ):
        if not isinstance(occurrences, list) or len(occurrences) < 2:
            continue
        duplicates.append(
            {
                "package": name,
                "active": occurrences[0],
                "shadowed": occurrences[1:],
                "occurrence_count": len(occurrences),
            }
        )

    extra_by_scope = Counter(
        str(item.get("origin_scope") or "unknown") for item in extra_packages
    )
    unexpected_environment_extras = [
        item
        for item in extra_packages
        if item.get("category") == "unexpected_environment_extra"
    ]
    external_environment_extras = [
        item
        for item in extra_packages
        if item.get("category") == "external_environment_extra"
    ]
    category_counts = Counter(item.get("category") for item in differences)
    runtime_differences = [
        item for item in differences if item.get("affects_runtime_closure")
    ]
    focus = focus_analysis.get("packages") or {}
    sse_focus = focus.get("sse-starlette") or {}
    sse_diff = next(
        (item for item in differences if item.get("package") == "sse-starlette"),
        None,
    )
    if sse_diff is not None:
        unsat = [
            item
            for item in focus_analysis.get("constraints") or []
            if item.get("parent") == "sse-starlette"
            and item.get("satisfied") is False
        ]
        if unsat:
            parent = unsat[0]
            sse_diff["impact"] = (
                f"sse-starlette {sse_focus.get('actual_version')} 要求 "
                f"{parent.get('child')}{parent.get('specifier')}，但当前生效版本为 "
                f"{parent.get('child_active_version')}；这会使依赖声明不满足并触发 pip check 失败。"
            )
        sse_diff["dependency_role"] = sse_focus.get("dependency_role")
        sse_diff["required_by"] = sse_focus.get("required_by") or []
        sse_diff["module_imported"] = (
            (sse_focus.get("module") or {}).get("imported")
        )
        sse_diff["module_path"] = (sse_focus.get("module") or {}).get("path")

    return {
        "schema_version": DIFF_SCHEMA,
        "lock_file": {
            "path": lock.get("path"),
            "sha256": lock.get("sha256"),
            "package_count": lock.get("package_count"),
            "hash_count": lock.get("hash_count"),
        },
        "summary": {
            "lock_package_count": len(lock_packages),
            "visible_active_package_count": len(observed),
            "matched_lock_package_count": len(lock_packages) - len(differences),
            "missing_lock_package_count": len(missing_lock_packages),
            "version_mismatch_count": category_counts.get("version_mismatch", 0),
            "runtime_affecting_difference_count": len(runtime_differences),
            "lock_packages_provided_by_environment": len(project_lock_packages),
            "lock_packages_provided_by_system_or_external": len(
                system_lock_packages
            ),
            "extra_package_count": len(extra_packages),
            "extra_packages_by_origin": dict(sorted(extra_by_scope.items())),
            "unexpected_environment_extra_count": len(
                unexpected_environment_extras
            ),
            "external_environment_extra_count": len(external_environment_extras),
            "duplicate_distribution_count": len(duplicates),
            "runtime_closure_matches_lock": not runtime_differences,
            "exact_runtime_snapshot_matches_lock": (
                not runtime_differences and not unexpected_environment_extras
            ),
            "system_environment_extras_counted_in_project_closure": False,
        },
        "lock_package_comparison": lock_entries,
        "runtime_differences": differences,
        "lock_packages_provided_by_environment": project_lock_packages,
        "lock_packages_provided_by_system_or_external": system_lock_packages,
        "missing_lock_packages": missing_lock_packages,
        "extra_packages": extra_packages,
        "duplicate_distributions": duplicates,
    }


def _redact_command(arguments: Sequence[str]) -> list[str]:
    redacted: list[str] = []
    hide_next = False
    for argument in arguments:
        if hide_next:
            redacted.append("<redacted>")
            hide_next = False
            continue
        lowered = argument.lower()
        if lowered in _SECRET_FLAGS:
            redacted.append(argument)
            hide_next = True
            continue
        if "=" in argument:
            key, value = argument.split("=", 1)
            if key.lower().lstrip("-") in {
                item.lstrip("-") for item in _SECRET_FLAGS
            } or key.lower() in _SECRET_QUERY_KEYS:
                redacted.append(f"{key}=<redacted>")
                continue
        if argument.startswith(("http://", "https://")):
            try:
                parsed = urlsplit(argument)
                query = parse_qsl(parsed.query, keep_blank_values=True)
                safe_query = [
                    (key, "<redacted>" if key.lower() in _SECRET_QUERY_KEYS else value)
                    for key, value in query
                ]
                redacted.append(
                    urlunsplit(
                        (
                            parsed.scheme,
                            parsed.netloc,
                            parsed.path,
                            urlencode(safe_query, doseq=True),
                            parsed.fragment,
                        )
                    )
                )
                continue
            except ValueError:
                pass
        redacted.append(argument)
    return redacted


def _read_proc_link(path: Path) -> str | None:
    try:
        return os.readlink(path)
    except OSError:
        return None


def _read_proc_ppid(entry: Path) -> int | None:
    status = entry / "status"
    try:
        for line in status.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("PPid:"):
                return int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        return None
    return None


def _process_category(arguments: Sequence[str]) -> str | None:
    if not arguments:
        return None
    first_name = Path(arguments[0]).name
    if first_name in {"sh", "bash", "zsh", "dash"}:
        return None
    basenames = {Path(argument).name for argument in arguments}
    joined = " ".join(arguments)
    if "agent.api:app" in joined or "run_api.py" in basenames:
        return "agent_api"
    if "agent.agent_service" in joined or "agent.worker" in joined:
        return "agent_worker"
    if "run_mcp_http.py" in basenames:
        return "mcp_server"
    if "llama_server_manager.py" in basenames:
        return "llama_server_manager"
    return None


def _service_name(category: str, arguments: Sequence[str]) -> str:
    def option_value(flag: str) -> str | None:
        for index, argument in enumerate(arguments[:-1]):
            if argument == flag:
                return arguments[index + 1]
        return None

    if category == "mcp_server":
        return option_value("--server") or "mcp_server"
    if category == "agent_api":
        port = option_value("--port")
        return f"agent_api:{port}" if port else "agent_api"
    if category == "agent_worker":
        if "agent.agent_service" in " ".join(arguments):
            parent = option_value("--parent-pid")
            return f"agent_service:{parent}" if parent else "agent_service"
        resource = option_value("--resource-class")
        return f"agent_worker:{resource}" if resource else "agent_worker"
    return category


def scan_runtime_services(
    root: Path,
    agent_python: str | Path,
    *,
    proc_root: Path = Path("/proc"),
) -> dict[str, Any]:
    """Read ``/proc`` command lines for Agent API, worker, MCP and llama manager."""
    observed = _absolute_without_resolving(agent_python)
    services: list[dict[str, Any]] = []
    if not proc_root.is_dir():
        return {
            "proc_scan_available": False,
            "error": "proc_root_missing",
            "services": [],
            "summary": {"total": 0, "by_category": {}, "uses_observed_environment": 0},
        }
    current_pid = os.getpid()
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == current_pid:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        arguments = [
            item.decode("utf-8", errors="replace")
            for item in raw.split(b"\0")
            if item
        ]
        category = _process_category(arguments)
        if category is None:
            continue
        cwd = _read_proc_link(entry / "cwd")
        executable_path = _read_proc_link(entry / "exe")
        first = arguments[0]
        first_lower = Path(first).name.lower()
        is_python = first_lower.startswith("python")
        launch_interpreter = first if is_python else None
        absolute_launch = None
        if launch_interpreter:
            candidate = Path(launch_interpreter).expanduser()
            if candidate.is_absolute():
                absolute_launch = _absolute_without_resolving(candidate)
            elif "/" in launch_interpreter and cwd:
                absolute_launch = _absolute_without_resolving(Path(cwd) / candidate)
        uses_observed = bool(
            absolute_launch is not None and absolute_launch == observed
        ) or any(str(observed) in argument for argument in arguments)
        service_name = _service_name(category, arguments)
        services.append(
            {
                "pid": int(entry.name),
                "ppid": _read_proc_ppid(entry),
                "category": category,
                "service_name": service_name,
                "sanitized_command": _redact_command(arguments),
                "launch_interpreter": launch_interpreter,
                "launch_interpreter_resolved": (
                    absolute_launch.resolve().as_posix()
                    if absolute_launch is not None
                    else None
                ),
                "executable_path": executable_path,
                "cwd": cwd,
                "uses_observed_environment": uses_observed,
                "matches_project_root": str(root) in " ".join(arguments)
                or (bool(cwd) and _is_inside(cwd, root)),
            }
        )
    services.sort(key=lambda item: (item["category"], item["service_name"], item["pid"]))
    category_counts = Counter(item["category"] for item in services)
    observed_count = sum(
        1 for item in services if item["uses_observed_environment"]
    )
    return {
        "proc_scan_available": True,
        "error": None,
        "services": services,
        "summary": {
            "total": len(services),
            "by_category": dict(sorted(category_counts.items())),
            "uses_observed_environment": observed_count,
            "all_matched_services_use_observed_environment": bool(services)
            and observed_count == len(services),
            "affected_categories": sorted(
                {
                    item["category"]
                    for item in services
                    if item["uses_observed_environment"]
                }
            ),
        },
    }


def _scan_project_sse_usage(root: Path) -> dict[str, Any]:
    import_sites: list[dict[str, Any]] = []
    streaming_response_sites: list[str] = []
    text_event_stream_sites: list[str] = []
    scanned = 0
    parse_errors: list[str] = []
    for directory in PRODUCTION_SCAN_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            relative_parts = path.relative_to(root).parts
            parts = set(relative_parts)
            if (
                "tests" in parts
                or "__pycache__" in parts
                or any(part.startswith(".") for part in relative_parts)
            ):
                continue
            relative = path.relative_to(root).as_posix()
            if relative.startswith("matcurvs_patch/runtime/stage20_"):
                continue
            scanned += 1
            try:
                text = path.read_text(encoding="utf-8")
                tree = ast.parse(text, filename=relative)
            except (OSError, UnicodeDecodeError, SyntaxError):
                parse_errors.append(relative)
                continue
            if "text/event-stream" in text:
                text_event_stream_sites.append(relative)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "sse_starlette" or alias.name.startswith(
                            "sse_starlette."
                        ):
                            import_sites.append(
                                {"path": relative, "line": node.lineno, "module": alias.name}
                            )
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if module == "sse_starlette" or module.startswith(
                        "sse_starlette."
                    ):
                        import_sites.append(
                            {"path": relative, "line": node.lineno, "module": module}
                        )
                    if module.endswith("fastapi.responses") or module.endswith(
                        "starlette.responses"
                    ):
                        if any(alias.name == "StreamingResponse" for alias in node.names):
                            streaming_response_sites.append(relative)
    api_path = root / AGENT_API_REL
    api_text = (
        api_path.read_text(encoding="utf-8", errors="replace")
        if api_path.is_file()
        else ""
    )
    return {
        "scan_roots": list(PRODUCTION_SCAN_DIRS),
        "python_file_count": scanned,
        "parse_errors": sorted(set(parse_errors)),
        "direct_sse_starlette_import_count": len(import_sites),
        "direct_sse_starlette_imports": import_sites,
        "streaming_response_files": sorted(set(streaming_response_sites)),
        "text_event_stream_files": sorted(set(text_event_stream_sites)),
        "agent_api": {
            "path": AGENT_API_REL.as_posix(),
            "exists": api_path.is_file(),
            "uses_streaming_response": "StreamingResponse" in api_text,
            "uses_text_event_stream": "text/event-stream" in api_text,
            "imports_sse_starlette": "import sse_starlette" in api_text
            or "from sse_starlette" in api_text,
        },
        "interpretation": (
            "项目当前没有直接导入 sse_starlette；Agent API 使用 FastAPI/Starlette "
            "StreamingResponse 输出 text/event-stream。sse-starlette 仍是 mcp 的传递依赖，"
            "因此直接导入结果不能替代包闭包检查。"
        ),
    }


def _load_blocker_context(root: Path) -> dict[str, Any]:
    baseline_path = root / WP6_6_BASELINE_REL
    mapping_path = root / WP6_6_MAPPING_REL
    baseline = _read_json(baseline_path, label="wp6_6_baseline")
    mapping = _read_json(mapping_path, label="wp6_6_blocker_mapping")
    baseline_ids = {
        item.get("blocker_id")
        for item in baseline.get("blockers") or []
        if isinstance(item, dict)
    }
    mappings = mapping.get("mappings") or []
    blocker = next(
        (
            item
            for item in mappings
            if isinstance(item, dict) and item.get("blocker_id") == BLOCKER_ID
        ),
        None,
    )
    if blocker is None:
        raise Stage20WP6_6_1EnvironmentError("wp6_5_blk_011_mapping_missing")
    return {
        "blocker_id": BLOCKER_ID,
        "mandatory_id": blocker.get("mandatory_id") or MANDATORY_ID,
        "title": blocker.get("source_blocker", {}).get("title") or blocker.get("title"),
        "source_status": blocker.get("original_status"),
        "normalized_status": blocker.get("normalized_status") or "open",
        "current_status": "open",
        "owner_work_package": blocker.get("owner_work_package"),
        "related_work_packages": blocker.get("related_work_packages") or [],
        "affected_profile": blocker.get("affected_profile") or [],
        "affected_asset": blocker.get("affected_asset") or [],
        "risk_level": blocker.get("risk_level") or blocker.get("estimated_risk"),
        "required_authorization": blocker.get("required_authorization") or {},
        "acceptance_criteria": blocker.get("acceptance_criteria") or [],
        "evidence_required": blocker.get("evidence_required") or [],
        "source_refs": blocker.get("source_refs") or [],
        "present_in_wp6_6_baseline": BLOCKER_ID in baseline_ids,
        "present_in_wp6_6_blocker_mapping": True,
        "baseline_path": WP6_6_BASELINE_REL.as_posix(),
        "mapping_path": WP6_6_MAPPING_REL.as_posix(),
    }


def _compatibility_summary(
    probe: Mapping[str, Any],
    focus_analysis: Mapping[str, Any],
    pip_show: Mapping[str, Any],
    pip_check: Mapping[str, Any],
    project_usage: Mapping[str, Any],
) -> dict[str, Any]:
    constraints = focus_analysis.get("constraints") or []
    conflicts = [item for item in constraints if item.get("satisfied") is False]
    unknown = [item for item in constraints if item.get("satisfied") is None]
    package_imports = {
        name: dict((item.get("module") or {}))
        for name, item in (focus_analysis.get("packages") or {}).items()
    }
    return {
        "pip_show": {
            "returncode": pip_show.get("returncode"),
            "stdout": pip_show.get("stdout"),
            "stderr": pip_show.get("stderr"),
            "error": pip_show.get("error"),
        },
        "pip_check": {
            "returncode": pip_check.get("returncode"),
            "passed": pip_check.get("returncode") == 0,
            "stdout": pip_check.get("stdout"),
            "stderr": pip_check.get("stderr"),
            "error": pip_check.get("error"),
        },
        "focus_package_imports": package_imports,
        "all_focus_imports_succeeded": bool(package_imports)
        and all(bool(item.get("imported")) for item in package_imports.values()),
        "declared_constraints": constraints,
        "unsatisfied_constraints": conflicts,
        "evaluation_unknown_constraints": unknown,
        "pip_check_matches_detected_conflicts": (
            (pip_check.get("returncode") == 0 and not conflicts)
            or (pip_check.get("returncode") not in (None, 0) and bool(conflicts))
        ),
        "project_usage": dict(project_usage),
        "interpretation": (
            "sse-starlette 与 FastAPI/Starlette 的导入成功不代表依赖闭包通过；"
            "当前冲突由生效发行版元数据和 pip check 共同确认。"
        ),
    }


def _focus_summary_for_report(
    focus_analysis: Mapping[str, Any], lock: Mapping[str, Any]
) -> dict[str, Any]:
    packages = focus_analysis.get("packages") or {}
    sse = dict(packages.get("sse-starlette") or {})
    lock_sse = (lock.get("packages") or {}).get("sse-starlette") or {}
    sse["expected_version"] = lock_sse.get("version")
    sse["expected_hashes"] = lock_sse.get("hashes") or []
    sse["mismatch_confirmed"] = bool(
        sse.get("expected_version") and sse.get("actual_version")
        and sse.get("expected_version") != sse.get("actual_version")
    )
    sse["expected_environment_local_copy"] = sse.get("environment_local_occurrence")
    sse["system_distribution_exposed"] = sse.get("system_occurrence")
    sse["root_cause"] = (
        "Agent CUDA 共享虚拟环境启用了 system-site-packages，且环境内没有 "
        "sse-starlette 本地发行版，因此系统目录中的 sse-starlette 3.7.1 成为生效版本。"
        if sse.get("mismatch_confirmed")
        and sse.get("system_distribution_exposed")
        and not sse.get("environment_local_occurrence")
        else None
    )
    return sse


def _build_fix_plan(
    *,
    generated_at: str,
    root: Path,
    probe: Mapping[str, Any],
    lock: Mapping[str, Any],
    focus_analysis: Mapping[str, Any],
    services: Mapping[str, Any],
    dependency_diff: Mapping[str, Any],
    blocker: Mapping[str, Any],
) -> dict[str, Any]:
    packages = focus_analysis.get("packages") or {}
    focus_changes: list[dict[str, Any]] = []
    for name in FOCUS_PACKAGES:
        item = packages.get(name) or {}
        expected = item.get("lock_version")
        actual = item.get("actual_version")
        version_changed = expected is not None and actual is not None and expected != actual
        origin_change = item.get("origin_scope") != "isolated_environment"
        focus_changes.append(
            {
                "package": name,
                "before_version": actual,
                "before_origin_scope": item.get("origin_scope"),
                "target_version": expected,
                "target_origin_scope": "isolated_environment",
                "version_changes": version_changed,
                "origin_changes": origin_change,
            }
        )
    summary = services.get("summary") or {}
    current_service_categories = summary.get("by_category") or {}
    shared_service_count = int(summary.get("uses_observed_environment") or 0)
    current_service_count = int(summary.get("total") or 0)
    return {
        "schema_version": FIX_PLAN_SCHEMA,
        "generated_at": generated_at,
        "status": "proposed_awaiting_authorization",
        "blocker_id": BLOCKER_ID,
        "objective": (
            "在独立、无 system-site-packages 的 Agent CUDA 环境中按锁文件建立可复现依赖闭包，"
            "验证 sse-starlette==3.0.2、MCP 兼容性和 SSE/API 回归后再决定是否切换服务。"
        ),
        "authorization": {
            "current_step": "read_only_audit_and_plan",
            "mutation_authorized_by_this_plan": False,
            "required_before_execution": [
                "批准创建独立 Agent CUDA 虚拟环境",
                "批准按锁文件下载或使用本地缓存安装依赖",
                "批准在隔离环境中运行 API/MCP/SSE 回归测试",
                "若后续切换运行服务，另行批准服务重启窗口",
            ],
            "source_mapping_authorization": blocker.get("required_authorization") or {},
        },
        "recommended_approach": {
            "id": "isolated_agent_cu124_environment",
            "summary": (
                "先创建一个不继承系统站点目录的隔离 Agent CUDA 虚拟环境，按 "
                "deploy/requirements-agent-cu124.lock.txt 使用 --require-hashes 安装并验证。"
                "不得原地修改当前共享环境。"
            ),
            "preferred_bootstrap_profile": "agent-cu124",
            "preferred_bootstrap_script": BOOTSTRAP_REL.as_posix(),
            "preferred_isolated_location": ".venv",
            "preferred_location_note": (
                "使用仓库既有 bootstrap 默认环境；执行前必须确认 .venv 不存在。"
                "若 .venv 已存在，应停止并改用单独的受控 staging 根目录，不能覆盖。"
            ),
            "projected_command_without_execution": (
                "MATERIAL_AGENT_PYTHON312=<approved-python-3.12.4> "
                "python3 scripts/bootstrap_runtime_env.py --profile agent-cu124 "
                "--root <project-root> --json"
            ),
            "mutates_current_shared_environment": False,
            "creates_project_isolated_environment_when_authorized": True,
        },
        "pre_installation_snapshot": {
            "existing_interpreter": probe.get("interpreter_path"),
            "existing_pyvenv_cfg_sha256": (
                (probe.get("pyvenv_cfg") or {}).get("sha256")
            ),
            "lock_file": dependency_diff.get("lock_file"),
            "visible_package_count": probe.get("package_count"),
            "duplicate_distribution_count": len(
                probe.get("duplicate_distributions") or {}
            ),
            "running_service_count": summary.get("total", 0),
            "services_using_existing_environment": shared_service_count,
            "service_pids": [
                item.get("pid") for item in services.get("services") or []
            ],
            "project_isolated_environment_exists": (root / ".venv").exists(),
        },
        "expected_before_after": focus_changes,
        "current_environment_diff_summary": dependency_diff.get("summary") or {},
        "execution_steps_if_authorized": [
            {
                "step": 1,
                "action": "重新采集当前环境、锁文件、服务和 Git 状态快照，并确认快照与 WP6.6.1 审计一致。",
                "mutates_environment": False,
                "gate": "快照、锁文件 SHA-256 和现有服务清单完整。",
            },
            {
                "step": 2,
                "action": "确认 .venv 不存在、CPython 3.12.4 路径明确且 bootstrap dry-run 只创建独立环境计划。",
                "mutates_environment": False,
                "gate": "没有覆盖已有环境，没有复用 system-site-packages。",
            },
            {
                "step": 3,
                "action": "获得明确授权后，运行 bootstrap_runtime_env.py --profile agent-cu124，按锁文件安装精确版本。",
                "mutates_environment": True,
                "gate": "仅创建新的隔离环境；不修改共享 Agent CUDA 环境。",
            },
            {
                "step": 4,
                "action": "验证独立环境的 pyvenv.cfg、sys.path、锁文件闭包、sse-starlette 版本和 pip check。",
                "mutates_environment": False,
                "gate": "include-system-site-packages=false、sse-starlette==3.0.2、pip check 返回 0。",
            },
            {
                "step": 5,
                "action": "在隔离解释器下运行导入、MCP、Agent API、SSE 和相关阶段回归测试。",
                "mutates_environment": False,
                "gate": "测试通过且没有系统站点包串扰。",
            },
            {
                "step": 6,
                "action": "提交隔离验收证据和回滚结论；服务切换另行审批，不自动执行。",
                "mutates_environment": False,
                "gate": "WP6_5-BLK-011 只能依据独立复验结果更新，不能因计划或报告存在而关闭。",
            },
        ],
        "validation_plan": {
            "required_checks": [
                "隔离环境 include-system-site-packages=false",
                "隔离环境 sse-starlette==3.0.2 且发行版路径位于隔离环境",
                "pip check 返回 0",
                "fastapi、starlette、anyio、mcp、sse_starlette 导入成功",
                "sse_starlette.__version__ == '3.0.2'",
                "Agent API 与 SSE 契约回归通过",
                "MCP HTTP 与工具初始化回归通过",
                "Agent CUDA profile 在隔离环境中可导入运行，且未读取 system-site-packages",
            ],
            "suggested_commands_for_isolated_python": [
                "<isolated-python> -m pip check",
                "<isolated-python> -m pip show sse-starlette fastapi starlette anyio mcp uvicorn",
                "<isolated-python> -c \"import fastapi, starlette, anyio, mcp, sse_starlette; assert sse_starlette.__version__ == '3.0.2'\"",
                "<isolated-python> -m pytest -q agent/tests/test_sse_events.py agent/tests/test_mcp_http_middleware.py agent/tests/test_api_error_handling.py agent/tests/test_stage20_wp6_6_1_environment.py",
            ],
            "not_sufficient_alone": [
                "仅执行 import 成功不能证明依赖闭包一致。",
                "仅检查文件存在或复制 3.7.1 之外的目录不能证明哈希锁安装完成。",
                "在共享环境中替换 sse-starlette 会造成运行中服务使用不一致依赖的风险。",
            ],
        },
        "service_interruption_risk": {
            "current_running_service_count": summary.get("total", 0),
            "current_services_using_shared_environment": shared_service_count,
            "current_services_by_category": current_service_categories,
            "shared_environment_in_place_change_allowed": False,
            "in_place_risk": (
                f"当前识别到 {current_service_count} 个 Agent API、worker、MCP 或"
                " llama-server 监督器进程，其中 "
                f"{shared_service_count} 个使用该共享解释器。"
                "原地降级/替换包会改变正在运行进程的依赖闭包，且无法保证回滚前后状态一致。"
            ),
            "isolated_environment_creation_impact": (
                "对现有运行服务无重启或配置影响，仅消耗磁盘；安装和测试需单独授权。"
            ),
            "future_service_cutover": (
                "服务切换不属于 WP6.6.1 自动动作，需要单独的重启窗口、健康检查和回滚批准。"
            ),
        },
        "exit_criteria": [
            "隔离环境与当前共享环境完全分离，且未修改现有环境。",
            f"锁文件内 {lock.get('package_count')} 项包版本与隔离环境逐项匹配，pip check 返回 0。",
            "核心模块导入、Agent API、SSE 与 MCP 回归通过。",
            "形成可审计的证据摘要和人工复核记录后，才允许更新 WP6_5-BLK-011 状态。",
            "未自动进入 WP6.6.2 或执行服务切换。",
        ],
        "read_only_boundaries": dict(READ_ONLY_BOUNDARIES),
    }


def _build_rollback_plan(
    *,
    generated_at: str,
    probe: Mapping[str, Any],
    focus_analysis: Mapping[str, Any],
    services: Mapping[str, Any],
    blocker: Mapping[str, Any],
) -> dict[str, Any]:
    sse = (focus_analysis.get("packages") or {}).get("sse-starlette") or {}
    service_snapshot = [
        {
            "pid": item.get("pid"),
            "category": item.get("category"),
            "service_name": item.get("service_name"),
            "launch_interpreter": item.get("launch_interpreter"),
            "sanitized_command": item.get("sanitized_command"),
        }
        for item in services.get("services") or []
    ]
    return {
        "schema_version": ROLLBACK_SCHEMA,
        "generated_at": generated_at,
        "status": "no_change_to_rollback_current_run",
        "blocker_id": BLOCKER_ID,
        "current_environment_modified": False,
        "rollback_executed": False,
        "current_baseline_to_preserve": {
            "interpreter_path": probe.get("interpreter_path"),
            "interpreter_resolved_path": probe.get("interpreter_resolved_path"),
            "pyvenv_cfg_sha256": (probe.get("pyvenv_cfg") or {}).get("sha256"),
            "sse_starlette_actual_version": sse.get("actual_version"),
            "sse_starlette_distribution_path": sse.get("distribution_path"),
            "sse_starlette_module_path": (sse.get("module") or {}).get("path"),
            "service_snapshot": service_snapshot,
        },
        "recommended_remediation_rollback": {
            "strategy": (
                "推荐路径只创建新的隔离环境，不修改共享环境。若隔离验证失败，"
                "保留共享环境不变并将新建环境隔离/移走；若未来发生经过批准的服务切换，"
                "则把服务启动路径切回 WP6.6.1 记录的共享解释器。"
            ),
            "steps": [
                {
                    "step": 1,
                    "action": "停止或隔离本次隔离验收启动的测试进程；不停止现有生产服务。",
                    "destructive": False,
                },
                {
                    "step": 2,
                    "action": "若尚未切换生产服务，不执行任何运行环境改变；当前审计已无变更可回滚。",
                    "destructive": False,
                },
                {
                    "step": 3,
                    "action": (
                        "若已获授权创建了项目隔离环境，验证其确实是新建目录后，优先重命名到"
                        "隔离归档目录；不要在未确认路径前执行递归删除。"
                    ),
                    "destructive": True,
                    "requires_explicit_confirmation": True,
                },
                {
                    "step": 4,
                    "action": (
                        "若未来执行过服务切换，将服务启动配置恢复为审计记录的共享解释器"
                        "（" + str(probe.get("interpreter_path") or "未记录") + "），并在批准窗口内重启。"
                    ),
                    "destructive": False,
                },
                {
                    "step": 5,
                    "action": "重新运行只读 WP6.6.1 审计，比对 pyvenv.cfg、sse-starlette 路径、服务命令和锁文件指纹。",
                    "destructive": False,
                },
            ],
            "verification_after_rollback": [
                "共享解释器路径和 pyvenv.cfg SHA-256 与审计快照一致。",
                "共享环境中 sse-starlette 仍为 3.7.1，来自系统目录；已知偏差保持显式记录，不伪装为修复。",
                "Agent API、worker、MCP 和 llama-server 监督器进程恢复或保持原启动命令。",
                "没有新建环境残留被误纳入生产启动路径。",
                "再次生成审计时 WP6_5-BLK-011 仍按证据标记，不因回滚而误关闭或误升级。",
            ],
        },
        "not_allowed": [
            "删除或重装共享 Agent CUDA 环境。",
            "在共享环境中执行 pip install、pip uninstall 或版本替换。",
            "未确认目标路径时执行递归删除。",
            "在未批准的情况下重启或停止现有生产服务。",
            "把回滚方案写成“已验证回滚”；本阶段没有真实回滚执行证据。",
        ],
        "source_mapping": {
            "blocker_id": blocker.get("blocker_id"),
            "blocker_current_status": blocker.get("current_status"),
            "owner_work_package": blocker.get("owner_work_package"),
        },
        "read_only_boundaries": dict(READ_ONLY_BOUNDARIES),
    }


def _build_audit(
    *,
    generated_at: str,
    root: Path,
    probe: Mapping[str, Any],
    lock: Mapping[str, Any],
    target: Mapping[str, Any],
    focus_analysis: Mapping[str, Any],
    dependency_diff: Mapping[str, Any],
    compatibility: Mapping[str, Any],
    project_usage: Mapping[str, Any],
    services: Mapping[str, Any],
    blocker: Mapping[str, Any],
    source_evidence: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    packages = focus_analysis.get("packages") or {}
    focus = packages
    sse = _focus_summary_for_report(focus_analysis, lock)
    constraints = focus_analysis.get("constraints") or []
    unsatisfied = [item for item in constraints if item.get("satisfied") is False]
    target_environment = (target.get("environments") or {}).get("agent_cu124") or {}
    target_platform = target.get("platform") or {}
    environment = _environment_snapshot(root, probe, target_environment, target_platform)
    services_summary = services.get("summary") or {}
    pip_check = compatibility.get("pip_check") or {}
    pip_show = compatibility.get("pip_show") or {}

    source_refs_present = all(bool(item.get("exists")) for item in source_evidence.values())
    lock_has_sse = "sse-starlette" in (lock.get("packages") or {})
    lock_sse_expected = ((lock.get("packages") or {}).get("sse-starlette") or {}).get(
        "version"
    )
    checks = {
        "lock_file_exists": bool(lock.get("exists")),
        "lock_file_hash_pinned": bool(lock.get("all_hashed")),
        "lock_file_exact_versions": bool(lock.get("all_exact")),
        "lock_contains_sse_starlette": lock_has_sse,
        "lock_expects_sse_starlette_3_0_2": lock_sse_expected == "3.0.2",
        "runtime_target_lock_path_matches": (
            target_environment.get("lock_file") == LOCK_REL.as_posix()
        ),
        "all_source_refs_exist": source_refs_present,
        "blocker_mapping_present": bool(blocker.get("present_in_wp6_6_blocker_mapping")),
        "blocker_present_in_wp6_6_baseline": bool(
            blocker.get("present_in_wp6_6_baseline")
        ),
        "blocker_owned_by_wp6_6_1": blocker.get("owner_work_package") == "WP6.6.1",
        "environment_probe_completed": probe.get("probe_ok") is True,
        "focus_packages_captured": all(
            (focus.get(name) or {}).get("actual_version") for name in FOCUS_PACKAGES
        ),
        "pip_show_captured": pip_show.get("error") is None
        and pip_show.get("returncode") == 0,
        "pip_check_captured": pip_check.get("error") is None
        and pip_check.get("returncode") is not None,
        "runtime_services_scan_completed": services.get("proc_scan_available") is True
        and services.get("error") is None,
        "project_sse_import_scan_completed": not project_usage.get("parse_errors"),
        "read_only_boundaries_preserved": all(
            value is False for value in READ_ONLY_BOUNDARIES.values()
        ),
    }
    failed_audit_checks = sorted(name for name, passed in checks.items() if not passed)
    actual_sse_version = sse.get("actual_version")
    deviation_confirmed = bool(
        lock_sse_expected and actual_sse_version and lock_sse_expected != actual_sse_version
    )
    environment_checks = {
        "sse_starlette_lock_matches_actual": not deviation_confirmed,
        "system_site_packages_disabled": environment.get(
            "include_system_site_packages"
        )
        is False,
        "environment_is_isolated_inside_project": bool(
            not environment.get("environment_outside_project")
        ),
        "pip_check_passed": pip_check.get("returncode") == 0,
        "declared_constraints_all_satisfied": not unsatisfied,
        "dependency_closure_matches_lock": bool(
            (dependency_diff.get("summary") or {}).get("runtime_closure_matches_lock")
        ),
    }
    audit_complete = not failed_audit_checks
    status = (
        "audit_complete_environment_deviation_confirmed"
        if audit_complete and deviation_confirmed
        else "audit_complete_environment_matches_lock"
        if audit_complete
        else "audit_incomplete"
    )
    return {
        "schema_version": AUDIT_SCHEMA,
        "generated_at": generated_at,
        "scope": "Stage 20 WP6.6.1 read-only Agent CUDA environment deviation audit",
        "status": status,
        "ok": audit_complete,
        "wp6_6_1_audit_complete": audit_complete,
        "wp6_6_1_remediation_complete": False,
        "verified_resolved": False,
        "release_ready": False,
        "clean_rebuild_verified": False,
        "gpu_integrity_verified": False,
        "original_environment_modified": False,
        "environment_deviation_confirmed": deviation_confirmed,
        "blocker": blocker,
        "source_evidence": dict(source_evidence),
        "environment": environment,
        "focus_packages": focus,
        "sse_starlette": sse,
        "compatibility": compatibility,
        "project_usage": project_usage,
        "running_services": services,
        "dependency_diff_summary": dependency_diff.get("summary") or {},
        "observed_versions": {
            "python": probe.get("python_version"),
            "sse_starlette": actual_sse_version,
            "fastapi": (focus.get("fastapi") or {}).get("actual_version"),
            "starlette": (focus.get("starlette") or {}).get("actual_version"),
            "anyio": (focus.get("anyio") or {}).get("actual_version"),
            "mcp": (focus.get("mcp") or {}).get("actual_version"),
            "uvicorn": (focus.get("uvicorn") or {}).get("actual_version"),
        },
        "observed_declared_constraints": {
            "sse_starlette_requires_starlette": [
                item for item in constraints
                if item.get("parent") == "sse-starlette"
                and item.get("child") == "starlette"
            ],
            "sse_starlette_requires_anyio": [
                item for item in constraints
                if item.get("parent") == "sse-starlette"
                and item.get("child") == "anyio"
            ],
            "fastapi_requires_starlette": [
                item for item in constraints
                if item.get("parent") == "fastapi"
                and item.get("child") == "starlette"
            ],
            "mcp_requires_sse_starlette": [
                item for item in constraints
                if item.get("parent") == "mcp"
                and item.get("child") == "sse-starlette"
            ],
        },
        "audit_checks": checks,
        "environment_checks": environment_checks,
        "failed_audit_checks": failed_audit_checks,
        "failed_environment_checks": sorted(
            name for name, passed in environment_checks.items() if not passed
        ),
        "service_summary": services_summary,
        "read_only_boundaries": dict(READ_ONLY_BOUNDARIES),
        "metadata": {
            "project_root": root.as_posix(),
            "interpreter_path": probe.get("interpreter_path"),
            "lock_file": LOCK_REL.as_posix(),
            "wp6_6_0_baseline": WP6_6_BASELINE_REL.as_posix(),
            "wp6_6_0_mapping": WP6_6_MAPPING_REL.as_posix(),
        },
    }


def _bool_text(value: object) -> str:
    return str(bool(value)).lower()


def _markdown_escape(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _render_report(
    *,
    generated_at: str,
    audit: Mapping[str, Any],
    diff: Mapping[str, Any],
    fix_plan: Mapping[str, Any],
    rollback_plan: Mapping[str, Any],
    artifact_digests: Mapping[str, str],
) -> str:
    env = audit.get("environment") or {}
    sse = audit.get("sse_starlette") or {}
    focus = audit.get("focus_packages") or {}
    compatibility = audit.get("compatibility") or {}
    services = audit.get("running_services") or {}
    services_summary = services.get("summary") or {}
    checks = audit.get("audit_checks") or {}
    environment_checks = audit.get("environment_checks") or {}
    blocker = audit.get("blocker") or {}
    pyvenv_cfg = env.get("pyvenv_cfg") or {}
    constraint_records = compatibility.get("declared_constraints") or []
    project_usage = audit.get("project_usage") or {}
    diff_summary = diff.get("summary") or {}
    fix_summary = fix_plan.get("service_interruption_risk") or {}
    lines: list[str] = []

    lines.extend(
        [
            "# Stage 20 WP6.6.1：Agent CUDA 环境偏差治理（只读审计）",
            "",
            f"- 审计时间：`{generated_at}`",
            f"- 审计状态：`{audit.get('status')}`；审计完成：`{_bool_text(audit.get('wp6_6_1_audit_complete'))}`。",
            f"- 修复状态：`wp6_6_1_remediation_complete={_bool_text(audit.get('wp6_6_1_remediation_complete'))}`；`verified_resolved={_bool_text(audit.get('verified_resolved'))}`；`release_ready={_bool_text(audit.get('release_ready'))}`。",
            "- 本轮范围：只读检查当前 Agent CUDA 解释器、锁文件、包闭包、运行服务和项目代码；未创建或修改环境，未安装依赖，未停止或重启服务。",
            f"- 对应阻断：`{blocker.get('blocker_id')}`（{blocker.get('title') or 'Agent CUDA 环境的 sse-starlette 版本与锁文件不一致'}），当前状态保持 `{blocker.get('current_status')}`。",
            "",
            "## 1. 结论摘要",
            "",
            "当前环境存在真实的运行时依赖偏差，不能用“导入成功”掩盖：",
            "",
            "| 项目 | 当前结果 |",
            "| --- | --- |",
            f"| 锁文件要求 | `sse-starlette=={sse.get('expected_version')}` |",
            f"| 实际生效版本 | `{sse.get('actual_version')}`（来源：`{sse.get('origin_scope')}`） |",
            f"| 实际发行版路径 | `{sse.get('distribution_path')}` |",
            f"| 模块导入路径 | `{(sse.get('module') or {}).get('path')}` |",
            f"| 依赖类型 | `{sse.get('dependency_role')}`；由 `{', '.join(sse.get('required_by') or []) or '未识别'}` 引入 |",
            f"| `pip check` | 返回码 `{(compatibility.get('pip_check') or {}).get('returncode')}`；通过：`{_bool_text((compatibility.get('pip_check') or {}).get('passed'))}` |",
            f"| 运行中服务使用当前环境 | `{services_summary.get('uses_observed_environment', 0)}/{services_summary.get('total', 0)}` |",
            f"| 环境是否已修复 | `false`；WP6.6.1 只读审计不会修改共享环境 |",
            "",
            "因此，WP6.6.1 的审计与修复方案已完成，但 `WP6_5-BLK-011` 仍未关闭，"
            "`wp6_6_2` 未启动，`release_ready` 保持 `false`。",
            "",
            "## 2. 来源与环境快照",
            "",
            "| 字段 | 实测值 |",
            "| --- | --- |",
            f"| 解释器 | `{env.get('interpreter_path')}` |",
            f"| 解析后 Python | `{env.get('interpreter_resolved_path')}` |",
            f"| Python / 实现 | `{env.get('python_version')}` / `{env.get('python_implementation')}` |",
            f"| pip | `{env.get('pip_version')}` |",
            f"| `sys.prefix` | `{env.get('sys_prefix')}` |",
            f"| `sys.base_prefix` | `{env.get('sys_base_prefix')}` |",
            f"| 环境是否在项目内 | `{_bool_text(not env.get('environment_outside_project'))}` |",
            f"| `include-system-site-packages` | `{_bool_text(env.get('include_system_site_packages'))}` |",
            f"| 用户站点启用 | `{_bool_text(env.get('user_site_enabled'))}` |",
            f"| `sys.path` 条目数 / 可见发行版数 | `{len(env.get('sys_path') or [])}` / `{env.get('visible_package_count')}` |",
            f"| `pyvenv.cfg` SHA-256 | `{pyvenv_cfg.get('sha256')}` |",
            "",
            "`sys.path` 按实际搜索顺序记录：",
            "",
            "| 顺序 | 路径 | 范围 |",
            "| ---: | --- | --- |",
        ]
    )
    for item in env.get("sys_path") or []:
        lines.append(
            f"| {item.get('order')} | `{_markdown_escape(item.get('path') or '<cwd>')}` | `{item.get('scope')}` |"
        )
    lines.extend(
        [
            "",
            "`pyvenv.cfg` 关键值：",
            "",
            "```text",
            str(pyvenv_cfg.get("content") or "").rstrip(),
            "```",
            "",
            "## 3. 依赖差异与兼容性",
            "",
            "| 包 | 锁文件 | 当前生效 | 来源 | 直接/传递 | 导入 | 结论 |",
            "| --- | ---: | ---: | --- | --- | :---: | --- |",
        ]
    )
    for name in FOCUS_PACKAGES:
        item = focus.get(name) or {}
        module = item.get("module") or {}
        lines.append(
            "| "
            f"`{name}` | `{item.get('lock_version')}` | `{item.get('actual_version')}` | "
            f"`{item.get('origin_scope')}` | `{item.get('dependency_role')}` | "
            f"`{_bool_text(module.get('imported'))}` | "
            f"`{'匹配' if item.get('lock_matches_actual') else '不一致'}` |"
        )
    lines.extend(
        [
            "",
            "- 依赖差异总数："
            f"`{diff_summary.get('runtime_affecting_difference_count')}` 项影响运行时闭包；"
            f"锁文件 `{diff_summary.get('lock_package_count')}` 项中，"
            f"`{diff_summary.get('lock_packages_provided_by_environment')}` 项来自当前虚拟环境，"
            f"`{diff_summary.get('lock_packages_provided_by_system_or_external')}` 项由系统/外部环境提供。",
            "- 共享系统环境额外包有 "
            f"`{(diff_summary.get('extra_packages_by_origin') or {}).get('system_or_external', 0)}` 项，"
            "已单列且不计入项目锁文件闭包。",
            "- 当前冲突声明如下；`satisfied=false` 才会阻止依赖闭包验收：",
            "",
            "| 父包 | 约束 | 子包当前版本 | 满足 |",
            "| --- | --- | ---: | :---: |",
        ]
    )
    for item in constraint_records:
        if item.get("parent") not in {"sse-starlette", "fastapi", "mcp"}:
            continue
        lines.append(
            f"| `{item.get('parent')} {item.get('parent_version')}` | "
            f"`{item.get('child')} {item.get('specifier')}` | "
            f"`{item.get('child_active_version')}` | `{_bool_text(item.get('satisfied'))}` |"
        )
    lines.extend(
        [
            "",
            f"`pip check` 原始输出：`{_markdown_escape((compatibility.get('pip_check') or {}).get('stdout') or '')}`。",
            "",
            "项目直接导入扫描结果：",
            "",
            f"- `sse_starlette` 直接导入：`{project_usage.get('direct_sse_starlette_import_count')}` 处。",
            f"- Agent API 使用 `StreamingResponse`：`{_bool_text((project_usage.get('agent_api') or {}).get('uses_streaming_response'))}`；使用 `text/event-stream`：`{_bool_text((project_usage.get('agent_api') or {}).get('uses_text_event_stream'))}`。",
            "- 当前 `sse-starlette` 是 `mcp` 的传递依赖；项目没有直接导入它，也不能据此判定依赖闭包无问题。",
            "",
            "## 4. 运行服务与影响边界",
            "",
            "| 类别 | 数量 | 使用当前共享环境 |",
            "| --- | ---: | ---: |",
        ]
    )
    by_category = services_summary.get("by_category") or {}
    for category in sorted(by_category):
        count = sum(
            1
            for item in services.get("services") or []
            if item.get("category") == category
            and item.get("uses_observed_environment")
        )
        lines.append(f"| `{category}` | {by_category.get(category)} | {count} |")
    lines.extend(
        [
            f"| 合计 | {services_summary.get('total', 0)} | {services_summary.get('uses_observed_environment', 0)} |",
            "",
            "当前运行中的 Agent API、Agent service、MCP 服务和 llama-server 监督器共享该解释器。",
            "本轮只读取它们的命令行与解释器路径，没有停止、重启或改写服务配置。",
            "直接原地替换共享环境中的包会影响运行中服务，因此修复方案只建议新建隔离环境，服务切换另行审批。",
            "",
            "## 5. 修复方案（尚未执行）",
            "",
            f"- 方案文件：`docs/release/stage20/wp6_model_dependencies/wp6_6_1_fix_plan.json`。",
            f"- 推荐路径：`{((fix_plan.get('recommended_approach') or {}).get('id'))}`，完整隔离，不使用 `system-site-packages`，按锁文件使用 `--require-hashes` 安装。",
            f"- 当前是否修改共享环境：`{_bool_text((fix_plan.get('recommended_approach') or {}).get('mutates_current_shared_environment'))}`。",
            f"- 当前服务风险：{fix_summary.get('in_place_risk')}",
            f"- 执行前授权：{fix_plan.get('authorization', {}).get('mutation_authorized_by_this_plan') is True and '已授权' or '未授权；需用户明确批准后另行执行'}。",
            "- 方案文件包含逐步操作、预期版本变化、验证命令、服务中断风险和停止条件；本轮没有执行其中的安装步骤。",
            "",
            "## 6. 回滚方案",
            "",
            "- 本轮没有修改任何环境，因此当前没有需要回滚的变更。",
            "- 未来若获授权创建隔离环境，回滚只处理新建隔离环境，不触碰共享环境；若未来切换服务，再按批准的启动路径切回并复验。",
            "- 回滚方案明确禁止删除或重装共享 Agent CUDA 环境，也禁止在未确认路径时执行递归删除。",
            "",
            "## 7. 验收状态与下一步",
            "",
            "| 检查 | 结果 |",
            "| --- | :---: |",
            f"| 审计采集完整 | `{_bool_text(checks.get('environment_probe_completed') and checks.get('runtime_services_scan_completed') and not audit.get('failed_audit_checks'))}` |",
            f"| `sse-starlette` 与锁文件一致 | `{_bool_text(environment_checks.get('sse_starlette_lock_matches_actual'))}` |",
            f"| 运行时依赖闭包一致 | `{_bool_text(environment_checks.get('dependency_closure_matches_lock'))}` |",
            f"| `pip check` 通过 | `{_bool_text(environment_checks.get('pip_check_passed'))}` |",
            f"| 当前共享环境已修改 | `false` |",
            f"| `WP6_5-BLK-011` 已解决 | `false` |",
            f"| `WP6.6.2` 已启动 | `false` |",
            "",
            "下一步需要用户明确授权，才可创建隔离 Agent CUDA 环境并按锁文件安装。"
            "在隔离验收和人工复核完成前，不关闭 `WP6_5-BLK-011`，不进入 WP6.6.2，不创建正式 Release Manifest。",
            "",
            "## 8. 证据文件",
            "",
            "| 文件 | SHA-256 |",
            "| --- | --- |",
        ]
    )
    evidence_paths = [
        (DEFAULT_OUTPUT_DIR_REL / AUDIT_NAME).as_posix(),
        (DEFAULT_OUTPUT_DIR_REL / DIFF_NAME).as_posix(),
        (DEFAULT_OUTPUT_DIR_REL / FIX_PLAN_NAME).as_posix(),
        (DEFAULT_OUTPUT_DIR_REL / ROLLBACK_PLAN_NAME).as_posix(),
    ]
    for path_text in evidence_paths:
        lines.append(f"| `{path_text}` | `{artifact_digests.get(path_text)}` |")
    lines.extend(
        [
            "",
            "本报告自身不写入自身摘要；正文中列出的四份 JSON 是本次审计的机器可读证据。",
            "",
        ]
    )
    return "\n".join(lines)


def run_stage20_wp6_6_1_environment(
    project_root: str | Path = ROOT,
    *,
    agent_python: str | Path,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run the WP6.6.1 read-only audit and write five evidence artifacts."""
    root = _absolute_without_resolving(project_root)
    if not root.is_dir():
        raise Stage20WP6_6_1EnvironmentError("project_root_missing")
    agent_python_path = _absolute_without_resolving(agent_python)
    if not agent_python_path.is_file():
        raise Stage20WP6_6_1EnvironmentError("agent_python_missing")

    output_directory = _resolve_output_path(
        root, output_dir, DEFAULT_OUTPUT_DIR_REL
    )
    report_path = _resolve_output_path(root, markdown_path, DEFAULT_MARKDOWN_REL)
    output_paths = [
        output_directory / AUDIT_NAME,
        output_directory / DIFF_NAME,
        output_directory / FIX_PLAN_NAME,
        output_directory / ROLLBACK_PLAN_NAME,
        report_path,
    ]
    if len(set(output_paths)) != len(output_paths):
        raise Stage20WP6_6_1EnvironmentError("output_paths_not_unique")

    required_sources = [
        WP6_6_BASELINE_REL,
        WP6_6_MAPPING_REL,
        WP6_5_BLOCKER_MATRIX_REL,
        WP6_4_5_ACCEPTANCE_REL,
        LOCK_REL,
        TARGET_COMBINATION_REL,
        AGENT_API_REL,
        BOOTSTRAP_REL,
        *REQUIREMENT_RELS,
    ]
    for source in required_sources:
        if (root / source).resolve() in {path.resolve() for path in output_paths}:
            raise Stage20WP6_6_1EnvironmentError("output_path_collides_with_input")
    if not overwrite and any(path.exists() for path in output_paths):
        raise Stage20WP6_6_1EnvironmentError("report_files_exist")

    source_evidence = {
        relative.as_posix(): _source_evidence(root, relative)
        for relative in required_sources
    }
    missing_sources = [
        path for path, item in source_evidence.items() if not item.get("exists")
    ]
    if missing_sources:
        raise Stage20WP6_6_1EnvironmentError(
            "required_source_missing:" + ",".join(missing_sources)
        )

    target = _read_json(root / TARGET_COMBINATION_REL, label="runtime_target")
    lock = parse_runtime_lock(root / LOCK_REL)
    lock["path"] = LOCK_REL.as_posix()
    blocker = _load_blocker_context(root)
    declarations = _parse_requirement_declarations(root)
    generated_at = _utc_now()

    probe = probe_agent_environment(root, agent_python_path)
    pip_show = _run_pip_command(root, agent_python_path, ["show", *FOCUS_PACKAGES])
    pip_check = _run_pip_command(root, agent_python_path, ["check"])
    services = scan_runtime_services(root, agent_python_path)
    project_usage = _scan_project_sse_usage(root)
    focus_analysis = _focus_package_analysis(probe, lock, declarations)
    dependency_diff = _dependency_diff(probe, lock, focus_analysis)
    compatibility = _compatibility_summary(
        probe,
        focus_analysis,
        pip_show,
        pip_check,
        project_usage,
    )
    fix_plan = _build_fix_plan(
        generated_at=generated_at,
        root=root,
        probe=probe,
        lock=lock,
        focus_analysis=focus_analysis,
        services=services,
        dependency_diff=dependency_diff,
        blocker=blocker,
    )
    rollback_plan = _build_rollback_plan(
        generated_at=generated_at,
        probe=probe,
        focus_analysis=focus_analysis,
        services=services,
        blocker=blocker,
    )
    audit = _build_audit(
        generated_at=generated_at,
        root=root,
        probe=probe,
        lock=lock,
        target=target,
        focus_analysis=focus_analysis,
        dependency_diff=dependency_diff,
        compatibility=compatibility,
        project_usage=project_usage,
        services=services,
        blocker=blocker,
        source_evidence=source_evidence,
    )

    serialized = {
        output_paths[0]: _json_text(audit),
        output_paths[1]: _json_text(dependency_diff),
        output_paths[2]: _json_text(fix_plan),
        output_paths[3]: _json_text(rollback_plan),
    }
    artifact_digests = {
        path.relative_to(root).as_posix(): _sha256_text(text)
        for path, text in serialized.items()
    }
    report_text = _render_report(
        generated_at=generated_at,
        audit=audit,
        diff=dependency_diff,
        fix_plan=fix_plan,
        rollback_plan=rollback_plan,
        artifact_digests=artifact_digests,
    )
    serialized[output_paths[4]] = report_text

    output_directory.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    for path, text in serialized.items():
        path.write_text(text, encoding="utf-8")

    artifact_paths = {
        "environment_audit": output_paths[0].relative_to(root).as_posix(),
        "dependency_diff": output_paths[1].relative_to(root).as_posix(),
        "fix_plan": output_paths[2].relative_to(root).as_posix(),
        "rollback_plan": output_paths[3].relative_to(root).as_posix(),
        "markdown_report": output_paths[4].relative_to(root).as_posix(),
    }
    return {
        "ok": audit.get("ok") is True,
        "status": audit.get("status"),
        "wp6_6_1_audit_complete": audit.get("wp6_6_1_audit_complete") is True,
        "wp6_6_1_remediation_complete": False,
        "verified_resolved": False,
        "release_ready": False,
        "environment_deviation_confirmed": audit.get(
            "environment_deviation_confirmed"
        ),
        "blocker_id": BLOCKER_ID,
        "blocker_status": "open",
        "artifact_paths": artifact_paths,
        "artifact_sha256": {
            **artifact_digests,
            artifact_paths["markdown_report"]: _sha256_text(report_text),
        },
        "failed_audit_checks": audit.get("failed_audit_checks") or [],
        "failed_environment_checks": audit.get("failed_environment_checks") or [],
        "observed_versions": audit.get("observed_versions") or {},
        "service_summary": audit.get("service_summary") or {},
    }

