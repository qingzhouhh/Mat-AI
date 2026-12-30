"""Stage 20 WP6.4.1-WP6.4.3 runtime reproducibility checks.

This module establishes the fixed target combinations, exact dependency
locks and controlled environment workflow required before the external
component pinning in WP6.4.4 and clean rebuilds in WP6.4.5.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
TARGET_COMBINATION_REL = Path("deploy/environments/runtime-targets.json")
REQUIREMENT_RELS = (
    Path("deploy/requirements-core.txt"),
    Path("deploy/requirements-api.txt"),
    Path("deploy/requirements-vision.txt"),
    Path("deploy/requirements-agent.txt"),
    Path("deploy/requirements-model-download.txt"),
    Path("deploy/requirements-dev.txt"),
)
DIRECT_RUNTIME_REL = frozenset(
    {
        Path("deploy/requirements-core.txt"),
        Path("deploy/requirements-api.txt"),
        Path("deploy/requirements-vision.txt"),
    }
)
LOCK_RELS = {
    "agent_cu124": Path("deploy/requirements-agent-cu124.lock.txt"),
    "agent_cpu": Path("deploy/requirements-agent-cpu.lock.txt"),
    "paddleocr": Path("deploy/requirements-paddle.lock.txt"),
    "plottracer": Path("deploy/requirements-plottracer.lock.txt"),
}
BOOTSTRAP_SCRIPT_REL = Path("scripts/bootstrap_runtime_env.py")
RUNTIME_LOCATOR_REL = Path("scripts/lib_runtime_python.sh")
CONFIG_EXAMPLE_REL = Path("config.example.json")

DEFAULT_REPORT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/ENVIRONMENT_REPRODUCIBILITY.md")
DEFAULT_JSON_NAME = "wp6_4_environment_reproducibility.json"

REPORT_SCHEMA = "mat-ai/stage20-wp6.4-environment-reproducibility/v1"
TARGET_SCHEMA = "mat-ai/stage20-wp6.4-runtime-targets/v1"

REQUIRED_GROUP_DECLARATIONS = {
    "deploy/requirements-core.txt": ("jsonschema", "polars", "pyarrow"),
    "deploy/requirements-api.txt": ("anyio", "starlette"),
    "deploy/requirements-vision.txt": ("accelerate", "ultralytics", "torchvision"),
}
PACKAGE_HASH_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
PERSONAL_ABSOLUTE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:root|home)/[A-Za-z0-9_.-]+"
)
ENV_PROBE_PROGRAM = r"""
import importlib.metadata as metadata
import json
import platform
import sys

try:
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
except ImportError:
    # A clean controlled environment always has pip, while top-level
    # ``packaging`` is not a declared dependency of every profile.
    from pip._vendor.packaging.markers import default_environment
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name

roots = json.loads(sys.argv[1])
environment = default_environment()
active = {}
verified = {}
queue = []

def add(specifier):
    requirement = Requirement(specifier)
    name = canonicalize_name(requirement.name)
    extras = set(requirement.extras)
    previous = active.setdefault(name, set())
    if name not in verified or not extras.issubset(previous):
        previous.update(extras)
        queue.append(name)

for root in roots:
    add(root)

while queue:
    name = queue.pop(0)
    try:
        distribution = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        verified[name] = None
        continue
    verified[name] = distribution.version
    for raw in distribution.requires or []:
        try:
            requirement = Requirement(raw)
        except Exception:
            continue
        matched = False
        for extra in ["", *sorted(active.get(name, set()))]:
            try:
                marker = requirement.marker
                if marker is None or marker.evaluate({**environment, "extra": extra}):
                    matched = True
                    break
            except Exception:
                continue
        if not matched:
            continue
        child = canonicalize_name(requirement.name)
        extras = set(requirement.extras)
        previous = active.setdefault(child, set())
        if child not in verified or not extras.issubset(previous):
            previous.update(extras)
            queue.append(child)

print(json.dumps({
    "python_version": platform.python_version(),
    "packages": verified,
    "missing": sorted(name for name, version in verified.items() if version is None),
}))
"""


class Stage20WP6EnvironmentError(RuntimeError):
    """Raised when the WP6.4 environment artifacts cannot be audited safely."""


def _utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_name(value: str) -> str:
    try:
        from packaging.utils import canonicalize_name

        return canonicalize_name(value)
    except Exception:
        return re.sub(r"[-_.]+", "-", value).lower()


def _logical_lines(text: str) -> list[str]:
    """Join pip requirement continuations while preserving comments."""
    logical: list[str] = []
    pending = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped and not pending:
            continue
        pending = f"{pending} {stripped}".strip() if pending else stripped
        if pending.endswith("\\"):
            pending = pending[:-1].rstrip()
            continue
        if pending:
            logical.append(pending)
            pending = ""
    if pending:
        logical.append(pending)
    return logical


def _parse_requirement_statement(statement: str) -> dict[str, Any] | None:
    try:
        from packaging.requirements import InvalidRequirement, Requirement

        try:
            requirement = Requirement(statement)
        except InvalidRequirement as exc:
            raise Stage20WP6EnvironmentError(
                f"invalid_requirement:{statement}:{exc}"
            ) from exc
        name = requirement.name
        specifiers = [str(item) for item in requirement.specifier]
        extras = sorted(requirement.extras)
    except ImportError:
        # The bootstrap entry point may run before project dependencies are
        # installed. Lock files use the deliberately small name==version form.
        match = re.fullmatch(
            r"(?P<name>[A-Za-z0-9_.-]+)(?:\[(?P<extras>[^]]+)\])?"
            r"(?P<specifier>[^;]*)",
            statement.strip(),
        )
        if not match:
            raise Stage20WP6EnvironmentError(
                f"invalid_requirement:{statement}"
            ) from None
        name = match.group("name")
        specifier_text = match.group("specifier").strip()
        specifiers = [part.strip() for part in specifier_text.split(",") if part.strip()]
        extras = sorted(
            item.strip()
            for item in str(match.group("extras") or "").split(",")
            if item.strip()
        )
    exact_pin = (
        len(specifiers) == 1
        and specifiers[0].startswith("==")
        and "*" not in specifiers[0]
    )
    version = specifiers[0][2:] if exact_pin else None
    return {
        "requirement": statement,
        "name": name,
        "canonical_name": _canonical_name(name),
        "version": version,
        "specifier": ",".join(specifiers),
        "exact_pin": exact_pin,
        "extras": extras,
    }


def parse_requirement_file(path: Path) -> dict[str, Any]:
    """Parse a requirements file without executing includes."""
    if not path.is_file():
        return {
            "path": path.as_posix(),
            "exists": False,
            "sha256": None,
            "includes": [],
            "declarations": [],
            "issues": ["file_missing"],
        }
    includes: list[str] = []
    declarations: list[dict[str, Any]] = []
    issues: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.split(" #", 1)[0].strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("-r "):
            includes.append(stripped[3:].strip())
            continue
        if stripped.startswith("-"):
            continue
        parsed = _parse_requirement_statement(stripped)
        if parsed is not None:
            declarations.append(parsed)
            if not parsed["exact_pin"]:
                issues.append(f"not_exactly_pinned:{parsed['canonical_name']}")
    return {
        "path": path.as_posix(),
        "exists": True,
        "sha256": _sha256_file(path),
        "includes": includes,
        "declarations": declarations,
        "issues": sorted(set(issues)),
    }


def parse_runtime_lock(path: Path) -> dict[str, Any]:
    """Parse a hash-pinned pip lock file and return its package inventory."""
    if not path.is_file():
        return {
            "path": path.as_posix(),
            "exists": False,
            "sha256": None,
            "extra_index_urls": [],
            "packages": {},
            "package_count": 0,
            "hash_count": 0,
            "all_exact": False,
            "all_hashed": False,
            "issues": ["file_missing"],
        }
    extra_indexes: list[str] = []
    packages: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    hash_count = 0
    for logical in _logical_lines(path.read_text(encoding="utf-8")):
        if logical.startswith("#"):
            continue
        try:
            tokens = shlex.split(logical, comments=True)
        except ValueError as exc:
            issues.append(f"invalid_shell_tokens:{exc}")
            continue
        if not tokens:
            continue
        first = tokens[0]
        if first in {"--extra-index-url", "--index-url"}:
            if len(tokens) != 2:
                issues.append(f"invalid_index_option:{logical}")
            elif first == "--extra-index-url":
                extra_indexes.append(tokens[1])
            continue
        if first.startswith("-"):
            issues.append(f"unsupported_option:{first}")
            continue
        try:
            parsed = _parse_requirement_statement(first)
        except Stage20WP6EnvironmentError as exc:
            issues.append(str(exc))
            continue
        assert parsed is not None
        if not parsed["exact_pin"]:
            issues.append(f"not_exactly_pinned:{parsed['canonical_name']}")
        if parsed["extras"]:
            issues.append(f"lock_entry_has_extras:{parsed['canonical_name']}")
        hashes: list[str] = []
        for token in tokens[1:]:
            if not token.startswith("--hash="):
                issues.append(f"unsupported_lock_option:{token}")
                continue
            digest = token.split("=", 1)[1]
            if not PACKAGE_HASH_RE.fullmatch(digest):
                issues.append(f"invalid_sha256:{parsed['canonical_name']}")
            else:
                hashes.append(digest)
        hash_count += len(hashes)
        if not hashes:
            issues.append(f"missing_hash:{parsed['canonical_name']}")
        canonical = parsed["canonical_name"]
        if canonical in packages:
            issues.append(f"duplicate_package:{canonical}")
            continue
        packages[canonical] = {
            "name": parsed["name"],
            "version": parsed["version"],
            "hashes": hashes,
        }
    return {
        "path": path.as_posix(),
        "exists": True,
        "sha256": _sha256_file(path),
        "extra_index_urls": sorted(set(extra_indexes)),
        "packages": packages,
        "package_count": len(packages),
        "hash_count": hash_count,
        "all_exact": bool(packages)
        and all(item["version"] for item in packages.values()),
        "all_hashed": bool(packages)
        and all(item["hashes"] for item in packages.values()),
        "issues": sorted(set(issues)),
    }


def _find_personal_paths(paths: Iterable[Path]) -> list[str]:
    findings: list[str] = []
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if PERSONAL_ABSOLUTE_PATH_RE.search(text):
            findings.append(path.as_posix())
    return sorted(set(findings))


def _scope_label(root: Path, value: str | Path | None) -> str | None:
    if not value:
        return None
    candidate = Path(str(value)).expanduser()
    if not candidate.is_absolute():
        candidate = (root / candidate).resolve()
    else:
        candidate = candidate.resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return "external"
    return "project"


def _runtime_import_check(
    root: Path,
    declared_packages: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    from matcurvs_patch.runtime.stage20_wp6_model_dependencies import (
        MODULE_TO_DISTRIBUTION,
        _dependency_import_scan,
    )

    scan = _dependency_import_scan(root)
    undeclared: list[dict[str, Any]] = []
    for item in scan.get("third_party_imports") or []:
        if not item.get("base_runtime_import"):
            continue
        module = str(item.get("module") or "")
        distribution = _canonical_name(
            str(item.get("distribution") or MODULE_TO_DISTRIBUTION.get(module, module))
        )
        if distribution not in declared_packages:
            undeclared.append(
                {
                    "module": module,
                    "distribution": distribution,
                    "sources": item.get("sources", []),
                }
            )
    return {
        "python_file_count": scan.get("python_file_count", 0),
        "parse_error_count": len(scan.get("parse_errors") or []),
        "undeclared_base_runtime_imports": undeclared,
        "all_base_runtime_imports_declared": not undeclared
        and not (scan.get("parse_errors") or []),
    }


def _probe_closure(
    python: str | Path,
    roots: Iterable[str],
    *,
    timeout_seconds: int = 30,
) -> dict[str, Any]:
    executable = Path(python).expanduser()
    try:
        # Do not resolve the interpreter symlink.  In a virtual environment,
        # bin/python normally points at the base interpreter; resolving it
        # loses pyvenv.cfg and silently probes the wrong site-packages tree.
        absolute = Path(os.path.abspath(os.fspath(executable)))
        completed = subprocess.run(
            [str(absolute), "-c", ENV_PROBE_PROGRAM, json.dumps(list(roots))],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if completed.returncode != 0:
        return {
            "ok": False,
            "error": completed.stderr.strip()[-2000:] or "probe_failed",
        }
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"invalid_probe_json:{exc}"}
    if not isinstance(payload, dict):
        return {"ok": False, "error": "invalid_probe_payload"}
    packages = payload.get("packages")
    if not isinstance(packages, dict):
        return {"ok": False, "error": "missing_probe_packages"}
    payload["ok"] = not payload.get("missing")
    return payload


def _compare_probe_closure(
    lock: Mapping[str, Any],
    probe: Mapping[str, Any],
    *,
    allowed_source_packages: Iterable[str] = (),
    build_only_packages: Iterable[str] = (),
) -> dict[str, Any]:
    """Compare a probe result while retaining failures that occurred before it."""
    if not isinstance(probe.get("packages"), dict):
        return {
            "ok": False,
            "error": probe.get("error") or "probe_failed",
            "missing_probe_roots": [
                _canonical_name(name) for name in (probe.get("missing") or [])
            ],
        }
    comparison = _compare_closure(
        lock,
        probe,
        allowed_source_packages=allowed_source_packages,
        build_only_packages=build_only_packages,
    )
    if probe.get("python_version"):
        comparison["python_version"] = probe["python_version"]
    if probe.get("missing"):
        comparison["missing_probe_roots"] = sorted(
            _canonical_name(name) for name in probe.get("missing") or []
        )
    if probe.get("error"):
        comparison["probe_error"] = str(probe["error"])
    if probe.get("missing") or probe.get("error") or probe.get("ok") is False:
        comparison["ok"] = False
    return comparison


def _compare_closure(
    lock: Mapping[str, Any],
    probe: Mapping[str, Any],
    *,
    allowed_source_packages: Iterable[str] = (),
    build_only_packages: Iterable[str] = (),
) -> dict[str, Any]:
    locked = set((lock.get("packages") or {}).keys())
    probe_packages = {
        _canonical_name(name): version
        for name, version in (probe.get("packages") or {}).items()
    }
    observed = {
        name for name, version in probe_packages.items() if version is not None
    }
    allowed_source = {_canonical_name(name) for name in allowed_source_packages}
    build_only = {_canonical_name(name) for name in build_only_packages}
    pipeline_packages = {"pip"}
    missing_from_observed = sorted(
        locked - observed - pipeline_packages - build_only
    )
    missing_from_lock = sorted(
        observed - locked - allowed_source - pipeline_packages
    )
    version_mismatches: list[dict[str, str]] = []
    for name in sorted((locked & observed) - pipeline_packages):
        expected = str((lock["packages"][name] or {}).get("version"))
        actual = str(probe_packages[name])
        if expected != actual:
            version_mismatches.append(
                {"package": name, "lock": expected, "observed": actual}
            )
    return {
        "ok": not missing_from_observed
        and not missing_from_lock
        and not version_mismatches,
        "missing_from_observed": missing_from_observed,
        "missing_from_lock": missing_from_lock,
        "version_mismatches": version_mismatches,
        "observed_package_count": len(observed),
    }


def _validate_target_combination(root: Path) -> tuple[dict[str, Any], list[str]]:
    path = root / TARGET_COMBINATION_REL
    if not path.is_file():
        return {}, ["target_combination_missing"]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, [f"target_combination_invalid:{type(exc).__name__}"]
    issues: list[str] = []
    if payload.get("schema_version") != TARGET_SCHEMA:
        issues.append("target_schema_mismatch")
    if payload.get("status") != "fixed_target_combination":
        issues.append("target_status_mismatch")
    if payload.get("release_ready") is not False:
        issues.append("target_release_ready_must_be_false")
    if payload.get("scope") != "linux-x86_64":
        issues.append("target_scope_mismatch")
    platform = payload.get("platform") or {}
    if platform.get("machine") != "x86_64":
        issues.append("target_machine_mismatch")
    if platform.get("glibc") != "2.35":
        issues.append("target_glibc_mismatch")
    environments = payload.get("environments") or {}
    expected_python = {
        "agent_cpu": "3.12.4",
        "agent_cu124": "3.12.4",
        "paddleocr": "3.12.4",
        "plottracer": "3.14.10",
    }
    for name, python_version in expected_python.items():
        item = environments.get(name)
        if not isinstance(item, dict):
            issues.append(f"target_environment_missing:{name}")
            continue
        if item.get("python") != python_version:
            issues.append(f"target_python_mismatch:{name}")
        lock_rel = item.get("lock_file")
        if not lock_rel or not (root / lock_rel).is_file():
            issues.append(f"target_lock_missing:{name}")
    if (environments.get("agent_cpu") or {}).get("torch") != "2.5.1+cpu":
        issues.append("target_cpu_torch_mismatch")
    if (environments.get("agent_cu124") or {}).get("torch") != "2.5.1+cu124":
        issues.append("target_cuda_torch_mismatch")
    if (environments.get("plottracer") or {}).get("version") != "0.2.0":
        issues.append("target_plottracer_version_mismatch")
    if not payload.get("fallback_policy"):
        issues.append("target_fallback_policy_missing")
    return payload, issues


def _duplicate_direct_requirements(
    requirement_reports: Mapping[Path, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    combined: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    for relative in DIRECT_RUNTIME_REL:
        for item in requirement_reports.get(relative, {}).get("declarations", []):
            canonical = item["canonical_name"]
            previous = combined.get(canonical)
            if previous and previous["version"] != item["version"]:
                issues.append(f"conflicting_direct_requirement:{canonical}")
                continue
            combined[canonical] = item
    return combined, issues


def _check_lock_roots(
    locked: Mapping[str, Any],
    *,
    label: str,
    required_versions: Mapping[str, str],
) -> list[str]:
    issues: list[str] = []
    packages = locked.get("packages") or {}
    for name, expected in required_versions.items():
        canonical = _canonical_name(name)
        actual = (packages.get(canonical) or {}).get("version")
        if actual is None:
            issues.append(f"{label}_missing_package:{canonical}")
        elif actual != expected:
            issues.append(
                f"{label}_version_mismatch:{canonical}:{actual}!={expected}"
            )
    return issues


def audit_wp6_4_environment(
    project_root: str | Path,
    *,
    main_python: str | Path | None = None,
    paddle_python: str | Path | None = None,
    plottracer_python: str | Path | None = None,
    probe_environments: bool = True,
) -> dict[str, Any]:
    """Audit WP6.4.1-WP6.4.3 without downloading, installing or modifying data."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP6EnvironmentError("project_root_missing")

    target, target_issues = _validate_target_combination(root)
    requirement_reports: dict[Path, dict[str, Any]] = {}
    for relative in REQUIREMENT_RELS:
        parsed = parse_requirement_file(root / relative)
        parsed["path"] = relative.as_posix()
        requirement_reports[relative] = parsed
    requirement_issues: list[str] = []
    for relative, report in requirement_reports.items():
        requirement_issues.extend(
            f"{relative.as_posix()}:{issue}" for issue in report["issues"]
        )
    for relative_text, required_names in REQUIRED_GROUP_DECLARATIONS.items():
        group_report = requirement_reports.get(Path(relative_text), {})
        declared = {
            item["canonical_name"]
            for item in group_report.get("declarations", [])
        }
        for name in required_names:
            if _canonical_name(name) not in declared:
                requirement_issues.append(
                    f"required_direct_declaration_missing:{relative_text}:{name}"
                )
    direct_packages, duplicate_issues = _duplicate_direct_requirements(
        requirement_reports
    )
    requirement_issues.extend(duplicate_issues)
    requirement_issues = sorted(set(requirement_issues))

    locks: dict[str, dict[str, Any]] = {}
    for name, relative in LOCK_RELS.items():
        parsed = parse_runtime_lock(root / relative)
        parsed["path"] = relative.as_posix()
        locks[name] = parsed
    lock_issues: list[str] = []
    for name, report in locks.items():
        lock_issues.extend(f"{name}:{issue}" for issue in report["issues"])
        if not report["exists"]:
            continue
        if not report["all_hashed"]:
            lock_issues.append(f"{name}:lock_not_fully_hash_pinned")
        if report["package_count"] == 0:
            lock_issues.append(f"{name}:empty_lock")

    core_api_vision_direct = {
        *_packages_for_group(requirement_reports, "deploy/requirements-core.txt"),
        *_packages_for_group(requirement_reports, "deploy/requirements-api.txt"),
        *_packages_for_group(requirement_reports, "deploy/requirements-vision.txt"),
    }
    for profile in ("agent_cu124", "agent_cpu"):
        lock = locks[profile]
        for name in sorted(core_api_vision_direct):
            if name not in lock["packages"]:
                lock_issues.append(f"{profile}:direct_requirement_missing:{name}")
                continue
            expected = direct_packages.get(name, {}).get("version")
            actual = lock["packages"][name]["version"]
            if expected and actual and actual.split("+", 1)[0] != expected:
                lock_issues.append(
                    f"{profile}:direct_version_mismatch:{name}:{actual}!={expected}"
                )

    cu124 = locks["agent_cu124"]
    cpu = locks["agent_cpu"]
    lock_issues.extend(
        _check_lock_roots(
            cu124,
            label="agent_cu124",
            required_versions={"torch": "2.5.1+cu124", "torchvision": "0.20.1+cu124"},
        )
    )
    lock_issues.extend(
        _check_lock_roots(
            cpu,
            label="agent_cpu",
            required_versions={"torch": "2.5.1+cpu", "torchvision": "0.20.1+cpu"},
        )
    )
    if any(
        (name.startswith("nvidia-") and name != "nvidia-ml-py")
        or name == "triton"
        for name in cpu["packages"]
    ):
        lock_issues.append("agent_cpu:unexpected_cuda_packages")
    for profile in ("agent_cu124", "agent_cpu"):
        if not any(
            "download.pytorch.org/whl/" in url
            for url in locks[profile].get("extra_index_urls", [])
        ):
            lock_issues.append(f"{profile}:torch_index_missing")

    target_environments = target.get("environments") or {}
    paddle_expected = target_environments.get("paddleocr") or {}
    plottracer_expected = target_environments.get("plottracer") or {}
    lock_issues.extend(
        _check_lock_roots(
            locks["paddleocr"],
            label="paddleocr",
            required_versions={
                "paddleocr": str(paddle_expected.get("distribution") or ""),
                "paddlex": str(paddle_expected.get("paddlex") or ""),
                "paddlepaddle": str(paddle_expected.get("paddlepaddle") or ""),
                "numpy": str(paddle_expected.get("numpy") or ""),
                "opencv-contrib-python": str(
                    paddle_expected.get("opencv_contrib_python") or ""
                ),
            },
        )
    )
    lock_issues.extend(
        _check_lock_roots(
            locks["plottracer"],
            label="plottracer",
            required_versions={
                "rapidocr": str(plottracer_expected.get("rapidocr") or ""),
                "onnxruntime": str(plottracer_expected.get("onnxruntime") or ""),
                "opencv-python": str(
                    plottracer_expected.get("opencv_python") or ""
                ),
                "numpy": str(plottracer_expected.get("numpy") or ""),
                "uv-build": "0.13.13",
            },
        )
    )
    if "plottracer" in locks["plottracer"]["packages"]:
        lock_issues.append("plottracer:source_package_must_not_be_pypi_locked")

    import_check = _runtime_import_check(root, direct_packages)

    config_path = root / CONFIG_EXAMPLE_REL
    config_relative_issues: list[str] = []
    if not config_path.is_file():
        config_relative_issues.append("config_example_missing")
    else:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            config_relative_issues.append(f"config_example_invalid:{type(exc).__name__}")
            config = {}
        matcurvs = config.get("matcurvs") if isinstance(config, dict) else {}
        expected_paths = {
            "plottracer_bin": ".venv-plottracer/bin/plottracer",
            "rapid_ocr_python": ".venv-plottracer/bin/python",
            "paddle_ocr_python": ".venv-paddle/bin/python",
            "paddle_ocr_cache_home": "data/cache/paddlex",
        }
        for key, expected in expected_paths.items():
            actual = str((matcurvs or {}).get(key) or "")
            if actual != expected:
                config_relative_issues.append(f"config_path_mismatch:{key}")

    bootstrap_path = root / BOOTSTRAP_SCRIPT_REL
    locator_path = root / RUNTIME_LOCATOR_REL
    controlled_issues: list[str] = []
    if not bootstrap_path.is_file():
        controlled_issues.append("bootstrap_script_missing")
    elif not os.access(bootstrap_path, os.X_OK):
        controlled_issues.append("bootstrap_script_not_executable")
    if not locator_path.is_file():
        controlled_issues.append("runtime_locator_missing")
    else:
        locator_text = locator_path.read_text(encoding="utf-8", errors="replace")
        for marker in (".venv/bin/python", ".venv-paddle/bin/python", ".venv-plottracer/bin/python"):
            if marker not in locator_text:
                controlled_issues.append(f"runtime_locator_missing_default:{marker}")
    personal_paths = _find_personal_paths(
        [
            root / TARGET_COMBINATION_REL,
            root / BOOTSTRAP_SCRIPT_REL,
            root / RUNTIME_LOCATOR_REL,
            root / CONFIG_EXAMPLE_REL,
            *[root / relative for relative in LOCK_RELS.values()],
        ]
    )
    if personal_paths:
        controlled_issues.append("unregistered_absolute_personal_paths")

    closure_checks: dict[str, Any] = {}
    selected_main = main_python or sys.executable
    if probe_environments:
        main_roots = sorted(
            item["name"] for item in direct_packages.values()
        )
        main_probe = _probe_closure(selected_main, main_roots)
        observed_torch = (
            (main_probe.get("packages") or {}).get("torch") or ""
        )
        profile = "agent_cu124" if str(observed_torch).endswith("+cu124") else (
            "agent_cpu" if str(observed_torch).endswith("+cpu") else "unknown"
        )
        if profile in locks:
            comparison = _compare_probe_closure(
                locks[profile],
                main_probe,
                build_only_packages=("wheel",),
            )
            comparison["profile"] = profile
            closure_checks["agent"] = comparison
        else:
            closure_checks["agent"] = {
                "ok": False,
                "profile": profile,
                "error": (
                    f"unexpected_torch_version:{observed_torch}"
                    if observed_torch
                    else main_probe.get("error") or "torch_missing"
                ),
                "missing_probe_roots": sorted(
                    _canonical_name(name)
                    for name in (main_probe.get("missing") or [])
                ),
            }
        if paddle_python:
            paddle_probe = _probe_closure(
                paddle_python,
                [
                    "paddleocr",
                    "paddlepaddle",
                    "numpy",
                    "opencv-contrib-python",
                ],
            )
            closure_checks["paddleocr"] = _compare_probe_closure(
                locks["paddleocr"],
                paddle_probe,
            )
        else:
            closure_checks["paddleocr"] = {"ok": None, "status": "not_probed"}
        if plottracer_python:
            plottracer_probe = _probe_closure(plottracer_python, ["plottracer[ocr]"])
            closure_checks["plottracer"] = _compare_probe_closure(
                locks["plottracer"],
                plottracer_probe,
                allowed_source_packages=("plottracer",),
                build_only_packages=("uv-build",),
            )
        else:
            closure_checks["plottracer"] = {"ok": None, "status": "not_probed"}
    else:
        closure_checks = {
            name: {"ok": None, "status": "not_probed"}
            for name in ("agent", "paddleocr", "plottracer")
        }

    closure_ok = all(
        item.get("ok") is not False for item in closure_checks.values()
    )
    checks = {
        "target_combination_fixed": not target_issues,
        "direct_requirements_exact": not requirement_issues,
        "runtime_imports_declared": bool(
            import_check["all_base_runtime_imports_declared"]
        ),
        "lock_files_hash_pinned": not lock_issues,
        "controlled_environment_rules_present": not controlled_issues
        and not config_relative_issues,
        "observed_environment_closure_matches": closure_ok
        if probe_environments
        else None,
        "no_personal_absolute_paths": not personal_paths,
    }
    failed_checks = [name for name, passed in checks.items() if passed is False]
    environment_presence = {
        "agent": (root / ".venv").is_dir(),
        "paddleocr": (root / ".venv-paddle").is_dir(),
        "plottracer": (root / ".venv-plottracer").is_dir(),
    }
    target_file_sha256 = (
        _sha256_file(root / TARGET_COMBINATION_REL)
        if (root / TARGET_COMBINATION_REL).is_file()
        else None
    )
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "generated_at": _utc_now(),
        "status": (
            "wp6_4_1_to_3_complete_clean_rebuild_pending"
            if not failed_checks
            else "wp6_4_1_to_3_incomplete"
        ),
        "ok": not failed_checks,
        "scope": ["6.4.1", "6.4.2", "6.4.3"],
        "wp6_4_complete": False,
        "release_ready": False,
        "steps": {
            "6.4.1_target_combination": not target_issues,
            "6.4.2_dependency_declarations_and_locks": not requirement_issues
            and not lock_issues,
            "6.4.3_controlled_environment_workflow": not controlled_issues
            and not config_relative_issues,
        },
        "checks": checks,
        "failed_checks": failed_checks,
        "issues": {
            "target": target_issues,
            "requirements": requirement_issues,
            "locks": lock_issues,
            "controlled_environment": controlled_issues,
            "config_example": config_relative_issues,
            "unregistered_absolute_paths": personal_paths,
        },
        "summary": {
            "direct_package_declaration_count": sum(
                len(item["declarations"]) for item in requirement_reports.values()
            ),
            "direct_exact_pin_count": sum(
                sum(1 for entry in item["declarations"] if entry["exact_pin"])
                for item in requirement_reports.values()
            ),
            "agent_cu124_package_count": cu124["package_count"],
            "agent_cpu_package_count": cpu["package_count"],
            "paddleocr_package_count": locks["paddleocr"]["package_count"],
            "plottracer_package_count": locks["plottracer"]["package_count"],
            "lock_hash_count": sum(
                item["hash_count"] for item in locks.values()
            ),
            "undeclared_base_runtime_import_count": len(
                import_check["undeclared_base_runtime_imports"]
            ),
            "project_environment_count": sum(environment_presence.values()),
            "observed_closure_probe_count": sum(
                1 for item in closure_checks.values() if item.get("ok") is not None
            ),
        },
        "runtime_imports": import_check,
        "locks": {
            name: {
                key: value
                for key, value in item.items()
                if key != "packages"
            }
            for name, item in locks.items()
        },
        "closure_checks": closure_checks,
        "environment_presence": environment_presence,
        "observations": {
            "current_python_scope": _scope_label(root, sys.executable),
            "current_python_version": sys.version.split()[0],
            "closure_probe_scopes": {
                "agent": _scope_label(root, selected_main) if probe_environments else None,
                "paddleocr": _scope_label(root, paddle_python)
                if probe_environments and paddle_python
                else None,
                "plottracer": _scope_label(root, plottracer_python)
                if probe_environments and plottracer_python
                else None,
            },
            "project_venv_created_in_this_step": False,
            "clean_rebuild_performed": False,
            "gpu_integrity_rechecked": False,
        },
        "pending_steps": ["6.4.4", "6.4.5"],
        "boundaries": {
            "downloads_performed": False,
            "dependencies_installed": False,
            "models_modified": False,
            "model_manifest_modified": False,
            "production_state_modified": False,
            "training_started": False,
            "holdout_executed": False,
            "git_mutated": False,
        },
        "target_file": {
            "path": TARGET_COMBINATION_REL.as_posix(),
            "sha256": target_file_sha256,
        },
        "target_combination": {
            "path": TARGET_COMBINATION_REL.as_posix(),
            "sha256": target_file_sha256,
            "scope": target.get("scope"),
            "platform": target.get("platform") or {},
            "hardware_reference": target.get("hardware_reference") or {},
            "environments": target.get("environments") or {},
            "runtime_components": target.get("runtime_components") or {},
            "fallback_policy": target.get("fallback_policy") or {},
        },
    }
    return report


def _packages_for_group(
    reports: Mapping[Path, dict[str, Any]], relative: str | Path
) -> set[str]:
    report = reports.get(Path(relative), {})
    return {item["canonical_name"] for item in report.get("declarations", [])}


def render_environment_markdown(report: Mapping[str, Any]) -> str:
    """Render a compact operator-facing summary for WP6.4.1-WP6.4.3."""
    summary = report.get("summary") or {}
    checks = report.get("checks") or {}
    lines = [
        "# Stage 20 WP6.4.1–WP6.4.3：运行环境复现进展",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- 范围：6.4.1 固定目标组合、6.4.2 依赖声明与锁定、6.4.3 受控运行环境。",
        f"- WP6.4 整体完成：`{str(report.get('wp6_4_complete')).lower()}`；后续步骤：{', '.join(report.get('pending_steps') or [])}。",
        f"- 发布就绪：`{str(report.get('release_ready')).lower()}`。",
        "",
        "## 本轮结果",
        "",
        "| 检查项 | 结果 |",
        "| --- | --- |",
    ]
    labels = {
        "target_combination_fixed": "固定目标组合",
        "direct_requirements_exact": "直接依赖已精确声明",
        "runtime_imports_declared": "运行时直接导入均有声明",
        "lock_files_hash_pinned": "锁文件覆盖精确版本与 SHA-256",
        "controlled_environment_rules_present": "项目内受控环境规则完整",
        "observed_environment_closure_matches": "观测环境与锁文件一致",
        "no_personal_absolute_paths": "不含个人绝对路径",
    }
    for key, label in labels.items():
        value = checks.get(key)
        rendered = "not_probed" if value is None else str(bool(value)).lower()
        lines.append(f"| {label} | {rendered} |")
    lines.extend(
        [
            "",
            f"- 锁文件 SHA-256 哈希总数：{summary.get('lock_hash_count')}。",
            f"- 已探测环境数：{summary.get('observed_closure_probe_count')}；"
            f"项目内受控环境数：{summary.get('project_environment_count')}。",
            "",
            "## 固定组合与锁文件",
            "",
        ]
    )
    target_combination = report.get("target_combination") or {}
    platform = target_combination.get("platform") or {}
    hardware = target_combination.get("hardware_reference") or {}
    target_environments = target_combination.get("environments") or {}
    plottracer_target = target_environments.get("plottracer") or {}
    lines.extend(
        [
            f"- 目标平台：{platform.get('os')} / {platform.get('machine')} / glibc {platform.get('glibc')}。",
            f"- CUDA 目标：{hardware.get('cuda')}，参考 GPU 为 {hardware.get('gpu')}；CUDA 是可选的，失败时进入 CPU profile。",
            f"- Plottracer：{plottracer_target.get('version')}，源码固定到 `{plottracer_target.get('source_commit')}`。",
            "",
            "| 环境 | Python | 锁文件 | 包数量 | 用途 |",
            "| --- | --- | --- | ---: | --- |",
            "| `.venv` CUDA | 3.12.4 | `deploy/requirements-agent-cu124.lock.txt` | "
            f"{summary.get('agent_cu124_package_count')} | 主 Agent、API/MCP、视觉与模型服务；CUDA 12.4 可选 |",
            "| `.venv` CPU | 3.12.4 | `deploy/requirements-agent-cpu.lock.txt` | "
            f"{summary.get('agent_cpu_package_count')} | 无 GPU 或 GPU 不可用时的主 Agent 回退 |",
            "| `.venv-paddle` | 3.12.4 | `deploy/requirements-paddle.lock.txt` | "
            f"{summary.get('paddleocr_package_count')} | PaddleOCR 3.8.0 / PaddlePaddle 3.2.1 |",
            "| `.venv-plottracer` | 3.14.10 | `deploy/requirements-plottracer.lock.txt` | "
            f"{summary.get('plottracer_package_count')} | Plottracer 0.2.0 与 RapidOCR，源码固定到提交 |",
            "",
            "目标清单在 `deploy/environments/runtime-targets.json`。所有锁文件都是 "
            "`name==version` 加 SHA-256；发布安装应使用锁文件而不是 `requirements-*.txt`。",
            "",
            "## 环境闭包探测",
            "",
        ]
    )
    closure_checks = report.get("closure_checks") or {}
    if closure_checks:
        lines.extend(
            [
                "| 环境 | 结果 | 锁中未观测 | 观测到但未锁定 | 版本差异 |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for name, item in closure_checks.items():
            result = item.get("ok")
            rendered = (
                "not_probed"
                if result is None
                else ("passed" if result else "failed")
            )
            missing_observed = ", ".join(item.get("missing_from_observed") or []) or "—"
            missing_lock = ", ".join(item.get("missing_from_lock") or []) or "—"
            mismatches = ", ".join(
                f"{entry.get('package')}({entry.get('lock')}→{entry.get('observed')})"
                for entry in (item.get("version_mismatches") or [])
            ) or "—"
            lines.append(
                f"| {name} | {rendered} | {missing_observed} | "
                f"{missing_lock} | {mismatches} |"
            )
        scopes = (report.get("observations") or {}).get("closure_probe_scopes") or {}
        scope_text = ", ".join(
            f"{name}={value}" for name, value in scopes.items() if value
        )
        if scope_text:
            lines.extend(["", f"探测来源范围：{scope_text}。"])
        lines.extend(
            [
                "",
                "闭包比对不把安装器与构建期包当作运行时缺失：主 Agent 忽略 `pip`/`wheel`，"
                "PaddleOCR 忽略 `pip`，Plottracer 忽略 `pip`/`uv-build`。",
            ]
        )
        lines.append("")
    lines.extend(
        [
            "## 使用方式",
            "",
            "先准备目标版本解释器：主环境和 PaddleOCR 使用 Python 3.12.4，Plottracer 使用 Python 3.14.10。",
            "",
            "```bash",
            "# 先检查计划，不创建目录、不执行安装",
            "\"$MATERIAL_AGENT_PYTHON\" scripts/bootstrap_runtime_env.py \\",
            "  --profile all-cu124 \\",
            "  --python312 /path/to/python3.12 \\",
            "  --python314 /path/to/python3.14 \\",
            "  --dry-run",
            "",
            "# 创建受控环境并按哈希安装",
            "\"$MATERIAL_AGENT_PYTHON\" scripts/bootstrap_runtime_env.py \\",
            "  --profile all-cu124 \\",
            "  --python312 /path/to/python3.12 \\",
            "  --python314 /path/to/python3.14",
            "```",
            "",
            "无 CUDA 的机器使用 `--profile all-cpu`。只安装一部分时用 "
            "`agent-cu124`、`agent-cpu`、`paddleocr` 或 `plottracer`。"
            "脚本默认创建项目根目录下的 `.venv`、`.venv-paddle` 和 `.venv-plottracer`；"
            "这些目录已被 Git 忽略。",
            "",
            "启动前检查受控环境：",
            "",
            "```bash",
            "\"$MATERIAL_AGENT_PYTHON\" scripts/bootstrap_runtime_env.py \\",
            "  --profile agent-cu124 --verify-only",
            "```",
            "",
            "外部组件没有安装时，启动脚本会保持其 `unavailable` 状态并进入已有降级链路；"
            "PaddleOCR 和 Plottracer 只使用显式配置或项目内默认路径，不会从随机 `PATH` 中选择解释器。",
            "",
            "## 降级边界",
            "",
            "- CUDA 不可用：使用 CPU profile，文本与确定性功能继续；需要 CUDA 的模型能力标记为不可用。",
            "- PaddleOCR 缺失：坐标轴 OCR 和依赖它的字段返回不可用或 `needs_review`，确定性计算继续。",
            "- Plottracer 缺失：曲线提取走已有轻量/OpenCV 降级，并同步标记能力状态。",
            "- 对话模型不可用：页面、REST、MCP 与确定性工具继续可用，模型问答返回不可用。",
            "",
            "## 尚未完成",
            "",
            "- 6.4.4：固定 MatCurvs/MatDeplot、PaddleOCR、Plottracer 和 llama-server 的干净来源、构建参数与制品摘要。",
            "- 6.4.5：从锁文件执行两次独立干净重建，对比环境清单，并在授权后复验 GPU 显存完整性。",
            "- 本轮没有创建正式 Release Manifest；`release_ready` 仍为 `false`。",
            "",
        ]
    )
    issues = report.get("issues") or {}
    if any(issues.values()):
        lines.extend(["## 当前问题", ""])
        for group, values in issues.items():
            if not values:
                continue
            lines.append(f"- `{group}`：`{'`, `'.join(str(value) for value in values)}`")
        lines.append("")
    return "\n".join(lines)


def run_wp6_4_1_to_3_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    overwrite: bool = False,
    main_python: str | Path | None = None,
    paddle_python: str | Path | None = None,
    plottracer_python: str | Path | None = None,
    probe_environments: bool = True,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    def resolve_output(value: str | Path) -> Path:
        raw = Path(value).expanduser()
        resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise Stage20WP6EnvironmentError("output_outside_project_root") from exc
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
        raise Stage20WP6EnvironmentError(
            "output_already_exists:" + ",".join(path.name for path in existing)
        )
    report = audit_wp6_4_environment(
        root,
        main_python=main_python,
        paddle_python=paddle_python,
        plottracer_python=plottracer_python,
        probe_environments=probe_environments,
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
    markdown.write_text(render_environment_markdown(report), encoding="utf-8")
    return report


__all__ = [
    "DEFAULT_JSON_NAME",
    "DEFAULT_MARKDOWN_REL",
    "DEFAULT_REPORT_DIR_REL",
    "LOCK_RELS",
    "REPORT_SCHEMA",
    "REQUIREMENT_RELS",
    "Stage20WP6EnvironmentError",
    "TARGET_COMBINATION_REL",
    "audit_wp6_4_environment",
    "parse_requirement_file",
    "parse_runtime_lock",
    "render_environment_markdown",
    "run_wp6_4_1_to_3_audit",
]
