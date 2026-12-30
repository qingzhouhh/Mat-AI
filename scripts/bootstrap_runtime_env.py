#!/usr/bin/env python3
"""Create and verify the WP6.4 project-controlled runtime environments.

The script is intentionally separate from service startup. It creates the
ignored project-local virtual environments, installs only the hash-locked
dependency files, and installs Plottracer from its pinned source commit.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.runtime.stage20_wp6_environment import (  # noqa: E402
    TARGET_COMBINATION_REL,
    Stage20WP6EnvironmentError,
    parse_runtime_lock,
)


PROFILE_ALIASES = {
    "agent-cpu": ("agent_cpu",),
    "agent-cu124": ("agent_cu124",),
    "paddle": ("paddleocr",),
    "paddleocr": ("paddleocr",),
    "plot": ("plottracer",),
    "plottracer": ("plottracer",),
    "all-cpu": ("agent_cpu", "paddleocr", "plottracer"),
    "all-cuda": ("agent_cu124", "paddleocr", "plottracer"),
    "all-cu124": ("agent_cu124", "paddleocr", "plottracer"),
}
PROBE_PROGRAM = r"""
import importlib.metadata as metadata
import json
import platform
import re

def normalize(value):
    return re.sub(r"[-_.]+", "-", str(value)).lower()

packages = {}
direct_urls = {}
for distribution in metadata.distributions():
    name = normalize(distribution.metadata.get("Name", ""))
    if not name:
        continue
    packages[name] = distribution.version
    try:
        direct_raw = distribution.read_text("direct_url.json")
        if direct_raw:
            direct_urls[name] = json.loads(direct_raw)
    except Exception:
        pass
print(json.dumps({
    "python_version": platform.python_version(),
    "packages": packages,
    "direct_urls": direct_urls,
}))
"""


class BootstrapError(RuntimeError):
    """Raised when a controlled environment cannot be created or verified."""


def _python_version(python: Path) -> str | None:
    try:
        completed = subprocess.run(
            [str(python), "-c", "import platform; print(platform.python_version())"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    value = completed.stdout.strip().splitlines()
    return value[-1].strip() if value else None


def _resolve_python(
    expected_version: str,
    *,
    explicit: str | None,
    environment_name: str,
) -> Path:
    major_minor = ".".join(expected_version.split(".")[:2])
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_value = os.environ.get(environment_name)
    if env_value:
        candidates.append(Path(env_value).expanduser())
    current = Path(sys.executable).expanduser()
    if _python_version(current) == expected_version:
        candidates.append(current)
    found = shutil.which(f"python{major_minor}")
    if found:
        candidates.append(Path(found))
    checked: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in checked:
            continue
        checked.add(resolved)
        actual = _python_version(resolved)
        if actual == expected_version:
            return resolved
        if explicit and candidate == Path(explicit).expanduser():
            break
    raise BootstrapError(
        f"python_version_not_found:need={expected_version};"
        f"pass=--python{major_minor.replace('.', '')} or set {environment_name}"
    )


def _environment_path(root: Path, value: str) -> Path:
    raw = Path(value)
    if raw.is_absolute():
        raise BootstrapError(f"environment_path_must_be_project_relative:{value}")
    resolved = (root / raw).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise BootstrapError("environment_path_outside_project") from exc
    return resolved


def _run_command(
    command: list[str],
    *,
    dry_run: bool,
    commands: list[list[str]],
) -> None:
    commands.append(command)
    if dry_run:
        return
    environment = os.environ.copy()
    executable = Path(command[0]).expanduser()
    if executable.parent.name == "bin":
        environment["PATH"] = os.pathsep.join(
            [str(executable.parent.resolve()), environment.get("PATH", "")]
        )
    completed = subprocess.run(command, check=False, env=environment)
    if completed.returncode != 0:
        raise BootstrapError(
            f"command_failed:{completed.returncode}:{shlex.join(command)}"
        )


def _pin_requirement_lines(lock: dict[str, Any], names: list[str]) -> str:
    lines: list[str] = []
    packages = lock.get("packages") or {}
    for name in names:
        canonical = name.lower().replace("_", "-")
        item = packages.get(canonical)
        if not item:
            raise BootstrapError(f"preinstall_package_missing_from_lock:{canonical}")
        hashes = list(item.get("hashes") or [])
        if not hashes:
            raise BootstrapError(f"preinstall_package_missing_hash:{canonical}")
        lines.append(f"{item['name']}=={item['version']} \\")
        for index, digest in enumerate(hashes):
            suffix = " \\" if index < len(hashes) - 1 else ""
            lines.append(f"    --hash={digest}{suffix}")
    return "\n".join(lines) + "\n"


def _install_bootstrap_packages(
    python: Path,
    environment_dir: Path,
    *,
    profile: str,
    lock: dict[str, Any],
    dry_run: bool,
    commands: list[list[str]],
) -> None:
    requirements_path = environment_dir / ".mat-ai-bootstrap-requirements.txt"
    command = [
        str(python),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--require-hashes",
        "--no-deps",
        "-r",
        str(requirements_path),
    ]
    if dry_run:
        _run_command(command, dry_run=True, commands=commands)
        return
    requirements_path.write_text(
        _pin_requirement_lines(lock, _bootstrap_packages(profile, lock)),
        encoding="utf-8",
    )
    try:
        _run_command(command, dry_run=False, commands=commands)
    finally:
        requirements_path.unlink(missing_ok=True)


def _validated_lock(root: Path, definition: dict[str, Any]) -> dict[str, Any]:
    lock_path = root / str(definition["lock_file"])
    lock = parse_runtime_lock(lock_path)
    if (
        not lock.get("exists")
        or not lock.get("all_exact")
        or not lock.get("all_hashed")
        or lock.get("issues")
    ):
        raise BootstrapError(f"controlled_lock_invalid:{definition['lock_file']}")
    return lock


def _bootstrap_packages(profile: str, lock: dict[str, Any]) -> list[str]:
    """Select hash-locked build tools that must exist before no-isolation installs."""
    packages = lock.get("packages") or {}
    names = ["pip"]
    for name in ("setuptools", "wheel"):
        if name in packages:
            names.append(name)
    if profile == "plottracer":
        names.append("uv-build")
    return list(dict.fromkeys(names))


def _probe_environment(python: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [str(python), "-c", PROBE_PROGRAM],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if completed.returncode != 0:
        raise BootstrapError(
            "environment_probe_failed:" + (completed.stderr.strip()[-1000:] or "unknown")
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise BootstrapError(f"environment_probe_invalid_json:{exc}") from exc
    if not isinstance(payload, dict):
        raise BootstrapError("environment_probe_invalid_payload")
    return payload


def _verify_profile(
    root: Path,
    profile: str,
    definition: dict[str, Any],
    environment_dir: Path,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    python = environment_dir / "bin" / "python"
    if not python.is_file() or not os.access(python, os.X_OK):
        raise BootstrapError(f"environment_python_missing:{environment_dir}")
    expected_python = str(definition["python"])
    actual_python = _python_version(python)
    if actual_python != expected_python:
        raise BootstrapError(
            f"environment_python_mismatch:{profile}:{actual_python}!={expected_python}"
        )
    lock_path = root / str(definition["lock_file"])
    lock = parse_runtime_lock(lock_path)
    if (
        not lock.get("exists")
        or not lock.get("all_exact")
        or not lock.get("all_hashed")
        or lock.get("issues")
    ):
        raise BootstrapError(f"controlled_lock_invalid:{definition['lock_file']}")
    probe = _probe_environment(python)
    observed = {
        name.lower().replace("_", "-"): version
        for name, version in (probe.get("packages") or {}).items()
    }
    mismatches: list[dict[str, str]] = []
    missing: list[str] = []
    for name, locked in (lock.get("packages") or {}).items():
        actual = observed.get(name)
        if actual is None:
            missing.append(name)
        elif actual != locked["version"]:
            mismatches.append(
                {"package": name, "expected": str(locked["version"]), "actual": str(actual)}
            )
    if missing or mismatches:
        raise BootstrapError(
            "installed_packages_do_not_match_lock:"
            + json.dumps({"missing": missing, "mismatches": mismatches}, ensure_ascii=False)
        )

    runtime_checks: dict[str, Any] = {}
    if profile.startswith("agent_"):
        runtime = subprocess.run(
            [
                str(python),
                "-c",
                (
                    "import json,torch;"
                    "print(json.dumps({'version':torch.__version__,"
                    "'cuda_version':torch.version.cuda,"
                    "'cuda_available':bool(torch.cuda.is_available())}))"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if runtime.returncode != 0:
            raise BootstrapError(
                "torch_runtime_check_failed:" + runtime.stderr.strip()[-1000:]
            )
        torch_state = json.loads(runtime.stdout)
        expected_torch = str(definition["torch"])
        if torch_state.get("version") != expected_torch:
            raise BootstrapError(
                f"torch_version_mismatch:{torch_state.get('version')}!={expected_torch}"
            )
        if profile == "agent_cu124" and torch_state.get("cuda_version") != "12.4":
            raise BootstrapError("torch_cuda_runtime_mismatch")
        if profile == "agent_cpu" and torch_state.get("cuda_version") is not None:
            raise BootstrapError("torch_cpu_profile_contains_cuda_build")
        runtime_checks["torch"] = torch_state
    elif profile == "paddleocr":
        module_check = subprocess.run(
            [str(python), "-c", "import importlib.metadata as m; import paddleocr, paddle; print(m.version('paddleocr'), m.version('paddlepaddle'))"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if module_check.returncode != 0:
            raise BootstrapError(
                "paddle_runtime_check_failed:" + module_check.stderr.strip()[-1000:]
            )
        runtime_checks["paddleocr"] = module_check.stdout.strip()
    elif profile == "plottracer":
        module_check = subprocess.run(
            [str(python), "-c", "import plottracer, rapidocr, onnxruntime, cv2; print('ok')"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if module_check.returncode != 0:
            raise BootstrapError(
                "plottracer_runtime_check_failed:" + module_check.stderr.strip()[-1000:]
            )
        expected_version = str(definition.get("version") or "")
        if observed.get("plottracer") != expected_version:
            raise BootstrapError(
                f"plottracer_version_mismatch:{observed.get('plottracer')}!={expected_version}"
            )
        direct_url = (probe.get("direct_urls") or {}).get("plottracer") or {}
        vcs_info = direct_url.get("vcs_info") if isinstance(direct_url, dict) else None
        commit = str((vcs_info or {}).get("commit_id") or "")
        expected_commit = str(definition.get("source_commit") or "")
        if not commit.startswith(expected_commit) and expected_commit not in commit:
            raise BootstrapError(
                f"plottracer_source_commit_mismatch:{commit}!={expected_commit}"
            )
        runtime_checks["plottracer"] = {
            "module_import": "ok",
            "commit_id": commit,
        }
    if verbose:
        print(
            f"verified {profile}: python={actual_python} "
            f"packages={len(lock['packages'])} lock={definition['lock_file']}"
        )
    return {
        "profile": profile,
        "python": actual_python,
        "environment": environment_dir.relative_to(root).as_posix(),
        "lock_file": str(definition["lock_file"]),
        "lock_sha256": lock.get("sha256"),
        "package_count": lock.get("package_count"),
        "runtime_checks": runtime_checks,
    }


def _bootstrap_one(
    root: Path,
    profile: str,
    definition: dict[str, Any],
    *,
    python312: str | None,
    python314: str | None,
    dry_run: bool,
    verify_only: bool,
    recreate: bool,
    commands: list[list[str]],
) -> dict[str, Any]:
    environment_dir = _environment_path(root, str(definition["environment"]))
    python_version = str(definition["python"])
    if verify_only:
        return _verify_profile(root, profile, definition, environment_dir)
    needs_create = recreate or not environment_dir.exists()
    if needs_create:
        if recreate and environment_dir.exists() and not dry_run:
            # Explicit --recreate is the only path that removes an environment.
            # --dry-run must always remain read-only.
            shutil.rmtree(environment_dir)
        explicit = python312 if python_version.startswith("3.12") else python314
        env_name = (
            "MATERIAL_AGENT_PYTHON312"
            if python_version.startswith("3.12")
            else "MATERIAL_AGENT_PYTHON314"
        )
        base_python = _resolve_python(
            python_version,
            explicit=explicit,
            environment_name=env_name,
        )
        _run_command(
            [str(base_python), "-m", "venv", str(environment_dir)],
            dry_run=dry_run,
            commands=commands,
        )
    if dry_run:
        python = environment_dir / "bin" / "python"
        if needs_create:
            commands.append([str(python), "-m", "pip", "--version"])
        lock = _validated_lock(root, definition)
        _install_bootstrap_packages(
            python,
            environment_dir,
            profile=profile,
            lock=lock,
            dry_run=True,
            commands=commands,
        )
        commands.append(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--require-hashes",
                "--no-build-isolation",
                "-r",
                str(root / str(definition["lock_file"])),
            ]
        )
        if profile == "plottracer":
            commands.append(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--no-deps",
                    "--no-build-isolation",
                    f"git+{definition['source_repository']}@{definition['source_commit']}",
                ]
            )
        return {
            "profile": profile,
            "environment": environment_dir.relative_to(root).as_posix(),
            "lock_file": str(definition["lock_file"]),
            "status": "dry_run",
        }

    python = environment_dir / "bin" / "python"
    if not python.is_file():
        raise BootstrapError(f"environment_python_missing_after_create:{environment_dir}")
    lock = _validated_lock(root, definition)
    _install_bootstrap_packages(
        python,
        environment_dir,
        profile=profile,
        lock=lock,
        dry_run=False,
        commands=commands,
    )
    _run_command(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--require-hashes",
            "--no-build-isolation",
            "-r",
            str(root / str(definition["lock_file"])),
        ],
        dry_run=False,
        commands=commands,
    )
    if profile == "plottracer":
        _run_command(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-deps",
                "--no-build-isolation",
                f"git+{definition['source_repository']}@{definition['source_commit']}",
            ],
            dry_run=False,
            commands=commands,
        )
    verified = _verify_profile(root, profile, definition, environment_dir)
    marker = {
        "schema_version": "mat-ai/runtime-environment-profile/v1",
        "profile": profile,
        "python": verified["python"],
        "lock_file": verified["lock_file"],
        "lock_sha256": verified["lock_sha256"],
        "target_file": TARGET_COMBINATION_REL.as_posix(),
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    (environment_dir / ".mat-ai-environment-profile.json").write_text(
        json.dumps(marker, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return verified


def _load_target(root: Path) -> dict[str, Any]:
    path = root / TARGET_COMBINATION_REL
    if not path.is_file():
        raise BootstrapError(f"target_combination_missing:{TARGET_COMBINATION_REL}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BootstrapError(f"target_combination_invalid:{type(exc).__name__}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("environments"), dict):
        raise BootstrapError("target_combination_invalid_payload")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        required=True,
        choices=sorted(PROFILE_ALIASES),
        help="Runtime profile to create or verify.",
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--python312", help="Path to the exact CPython 3.12.4 base interpreter.")
    parser.add_argument("--python314", help="Path to the exact CPython 3.14.10 base interpreter.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    if args.dry_run and args.verify_only:
        parser.error("--dry-run and --verify-only cannot be combined")
    if args.verify_only and args.recreate:
        parser.error("--verify-only and --recreate cannot be combined")

    root = args.root.expanduser().resolve()
    commands: list[list[str]] = []
    try:
        target = _load_target(root)
        selected = PROFILE_ALIASES[args.profile]
        profiles = [
            _bootstrap_one(
                root,
                profile,
                target["environments"][profile],
                python312=args.python312,
                python314=args.python314,
                dry_run=args.dry_run,
                verify_only=args.verify_only,
                recreate=args.recreate,
                commands=commands,
            )
            for profile in selected
        ]
        payload = {
            "ok": True,
            "status": "dry_run" if args.dry_run else ("verified" if args.verify_only else "created_and_verified"),
            "profile": args.profile,
            "profiles": profiles,
            "commands": [shlex.join(command) for command in commands],
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"status={payload['status']} profile={args.profile}")
            if args.dry_run:
                for command in payload["commands"]:
                    print(command)
        return 0
    except (BootstrapError, Stage20WP6EnvironmentError, OSError) as exc:
        payload = {
            "ok": False,
            "status": "failed",
            "profile": args.profile,
            "error": f"{type(exc).__name__}: {exc}",
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(payload["error"], file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
