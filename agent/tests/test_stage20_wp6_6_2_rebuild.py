from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess

import pytest

import matcurvs_patch.runtime.stage20_wp6_6_2_rebuild as rebuild
from matcurvs_patch.runtime.stage20_wp6_environment import (
    LOCK_RELS,
    TARGET_COMBINATION_REL,
    parse_runtime_lock,
)


ROOT = Path(__file__).resolve().parents[2]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _fixture_project(tmp_path: Path) -> tuple[Path, dict]:
    project = tmp_path / "project"
    target = project / TARGET_COMBINATION_REL
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / TARGET_COMBINATION_REL, target)
    for relative in LOCK_RELS.values():
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    bootstrap = project / rebuild.BOOTSTRAP_SCRIPT_REL
    bootstrap.parent.mkdir(parents=True, exist_ok=True)
    bootstrap.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    return project, json.loads(target.read_text(encoding="utf-8"))


def _target_definition() -> dict:
    return json.loads((ROOT / TARGET_COMBINATION_REL).read_text(encoding="utf-8"))


def _valid_probe(
    profile: str,
    definition: dict,
    lock: dict,
) -> dict:
    packages = {
        name: str(item["version"])
        for name, item in (lock.get("packages") or {}).items()
    }
    if profile == "plottracer":
        packages["plottracer"] = str(definition["version"])
    direct_sources = {}
    if profile == "plottracer":
        direct_sources["plottracer"] = {
            "kind": "vcs",
            "commit_id": str(definition["source_commit"]),
        }
    if profile in {"agent_cpu", "agent_cu124"}:
        cuda_version = None if profile == "agent_cpu" else "12.4"
        runtime_checks = {
            "import_ok": True,
            "torch_version": str(definition["torch"]),
            "torchvision_version": str(definition["torchvision"]),
            "torch_cuda_version": cuda_version,
            "cuda_available": False,
        }
    elif profile == "paddleocr":
        runtime_checks = {
            "import_ok": True,
            "paddleocr_version": str(definition["distribution"]),
            "paddlex_version": str(definition["paddlex"]),
            "paddlepaddle_version": str(definition["paddlepaddle"]),
            "numpy_version": str(definition["numpy"]),
            "opencv_version": str(definition["opencv_contrib_python"]),
        }
    else:
        runtime_checks = {
            "import_ok": True,
            "plottracer_version": str(definition["version"]),
            "rapidocr_version": str(definition["rapidocr"]),
            "onnxruntime_version": str(definition["onnxruntime"]),
            "opencv_version": str(definition["opencv_python"]),
            "numpy_version": str(definition["numpy"]),
        }
    return {
        "python_version": str(definition["python"]),
        "python_implementation": "CPython",
        "machine": "x86_64",
        "platform": "Linux",
        "packages": packages,
        "package_count": len(packages),
        "direct_sources": direct_sources,
        "duplicate_distribution_count": 0,
        "sys_prefix_matches_expected": True,
        "is_virtual_environment": True,
        "external_site_packages_count": 0,
        "site_packages_inside_environment": True,
        "user_site_enabled": False,
        "pyvenv_cfg": {
            "present": True,
            "include_system_site_packages": False,
        },
        "runtime_checks": runtime_checks,
    }


def _profile_record(profile: str, lock: dict, *, failed: bool = False) -> dict:
    return {
        "schema_version": rebuild.PROFILE_SCHEMA,
        "profile": profile,
        "status": "failed" if failed else "verified",
        "lock_integrity": lock,
        "build_inputs": {},
        "dependency_resolution": {
            "ok": not failed,
            "package_count": int(lock.get("package_count") or 0),
        },
        "hash_verification": {"ok": True},
        "clean_install": {
            "ok": not failed,
            "bootstrap_status": "created_and_verified",
            "duration_seconds": 1.25,
        },
        "import_test": {"ok": True, "python_version": "3.12.4"},
        "runtime_smoke_test": {"ok": not failed},
        "environment_isolation": {"ok": True},
        "reproducibility_status": (
            "failed" if failed else "verified_clean_rebuild"
        ),
        "issues": ["synthetic_failure"] if failed else [],
        "fingerprint": {
            "fingerprint_sha256": "f" * 64,
            "packages": {},
        },
    }


def test_runtime_probe_programs_compile() -> None:
    for name in (
        "ENVIRONMENT_PROBE_PROGRAM",
        "AGENT_SMOKE_PROGRAM",
        "PADDLE_SMOKE_PROGRAM",
        "PLOTTRACER_SMOKE_PROGRAM",
    ):
        source = getattr(rebuild, name)
        compile(source, f"<{name}>", "exec")


def test_run_bootstrap_parses_status_after_pip_output_and_stderr(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    bootstrap = project / rebuild.BOOTSTRAP_SCRIPT_REL
    bootstrap.parent.mkdir(parents=True, exist_ok=True)
    bootstrap.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    status = {
        "ok": True,
        "status": "created_and_verified",
        "profile": "agent-cpu",
        "profiles": [{"profile": "agent_cpu"}],
        "commands": ["python -m pip install --require-hashes -r lock.txt"],
    }
    stdout = (
        "Collecting packages...\n"
        + json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True)
        + "\nWARNING: stdout warning after status\n"
    )
    stderr = "WARNING: pip stderr warning\n"
    captured: dict[str, object] = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=stdout,
            stderr=stderr,
        )

    monkeypatch.setattr(rebuild.subprocess, "run", fake_run)
    payload, raw, sanitized = rebuild._run_bootstrap(
        project,
        tmp_path / "staging",
        profile="agent_cpu",
        python312=Path("/fake/python312"),
        python314=Path("/fake/python314"),
    )
    assert payload == status
    assert "Collecting packages" in raw
    assert "WARNING: pip stderr warning" in sanitized
    assert captured["env"]["PIP_NO_CACHE_DIR"] == "1"


def test_run_bootstrap_rejects_missing_status_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    bootstrap = project / rebuild.BOOTSTRAP_SCRIPT_REL
    bootstrap.parent.mkdir(parents=True, exist_ok=True)
    bootstrap.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="pip completed without a status payload\n",
            stderr="",
        )

    monkeypatch.setattr(rebuild.subprocess, "run", fake_run)
    with pytest.raises(
        rebuild.Stage20WP6_6_2RebuildError,
        match="bootstrap_json_output_invalid",
    ):
        rebuild._run_bootstrap(
            project,
            tmp_path / "staging",
            profile="agent_cpu",
            python312=Path("/fake/python312"),
            python314=Path("/fake/python314"),
        )


def test_bootstrap_temp_root_validation(tmp_path: Path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    assert rebuild._bootstrap_temp_root(None) is None
    assert rebuild._bootstrap_temp_root(external) == external.resolve()
    with pytest.raises(
        rebuild.Stage20WP6_6_2RebuildError,
        match="bootstrap_temp_root_missing",
    ):
        rebuild._bootstrap_temp_root(tmp_path / "missing")
    with pytest.raises(
        rebuild.Stage20WP6_6_2RebuildError,
        match="bootstrap_temp_root_too_broad",
    ):
        rebuild._bootstrap_temp_root(Path("/"))


def test_lock_integrity_is_exact_hashed_and_cpu_boundary_is_clean() -> None:
    target = _target_definition()
    for profile in rebuild.PROFILE_ORDER:
        result = rebuild._lock_integrity(
            ROOT,
            profile,
            target["environments"][profile],
        )
        assert result["ok"] is True
        assert result["all_exact"] is True
        assert result["all_hashed"] is True
        assert result["package_count"] > 0
        assert result["hash_count"] >= result["package_count"]
        assert result["issues"] == []
    cpu = rebuild._lock_integrity(
        ROOT,
        "agent_cpu",
        target["environments"]["agent_cpu"],
    )
    assert cpu["cpu_lock_cuda_runtime_packages"] == []
    assert cpu["nvidia_ml_py_is_pure_client"] is True


def test_command_ancestry_requires_hash_lock_and_pinned_plottracer() -> None:
    lock_path = ROOT / LOCK_RELS["agent_cpu"]
    cpu_command = shlex.join(
        [
            "python",
            "-m",
            "pip",
            "install",
            "--require-hashes",
            "--no-build-isolation",
            "-r",
            str(lock_path),
        ]
    )
    cpu = rebuild._command_ancestry(
        [cpu_command],
        lock_path=lock_path,
        profile="agent_cpu",
        definition={},
        staging_root=Path("/project/.stage"),
    )
    assert cpu["ok"] is True
    assert cpu["require_hashes_for_lock"] is True
    missing_hashes = rebuild._command_ancestry(
        [cpu_command.replace("--require-hashes", "")],
        lock_path=lock_path,
        profile="agent_cpu",
        definition={},
        staging_root=Path("/project/.stage"),
    )
    assert missing_hashes["ok"] is False
    assert missing_hashes["unexpected_unhashed_install"] is True

    definition = {"source_commit": "a" * 40}
    plottracer_command = shlex.join(
        [
            "python",
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-build-isolation",
            f"git+https://example.invalid/plottracer.git@{'a' * 40}",
        ]
    )
    plottracer_lock = ROOT / LOCK_RELS["plottracer"]
    plottracer = rebuild._command_ancestry(
        [
            cpu_command.replace(str(lock_path), str(plottracer_lock)),
            plottracer_command,
        ],
        lock_path=plottracer_lock,
        profile="plottracer",
        definition=definition,
        staging_root=Path("/project/.stage"),
    )
    assert plottracer["ok"] is True
    assert plottracer["plottracer_commit_found"] is True
    wrong_commit = rebuild._command_ancestry(
        [plottracer_command.replace("a" * 40, "b" * 40)],
        lock_path=plottracer_lock,
        profile="plottracer",
        definition=definition,
        staging_root=Path("/project/.stage"),
    )
    assert wrong_commit["ok"] is False


@pytest.mark.parametrize("profile", rebuild.PROFILE_ORDER)
def test_validate_probe_accepts_exact_profile(profile: str) -> None:
    target = _target_definition()
    definition = target["environments"][profile]
    lock = parse_runtime_lock(ROOT / LOCK_RELS[profile])
    probe = _valid_probe(profile, definition, lock)
    result = rebuild._validate_probe(profile, probe, lock, definition)
    assert result["ok"] is True
    assert result["isolation"]["ok"] is True


def test_validate_probe_rejects_isolation_and_version_failures() -> None:
    target = _target_definition()
    definition = target["environments"]["agent_cpu"]
    lock = parse_runtime_lock(ROOT / LOCK_RELS["agent_cpu"])
    base = _valid_probe("agent_cpu", definition, lock)
    mutations = [
        ("include_system_site_packages", True, "isolation"),
        ("external_site_packages_count", 1, "isolation"),
        ("site_packages_inside_environment", False, "isolation"),
        ("user_site_enabled", True, "isolation"),
        ("duplicate_distribution_count", 1, "isolation"),
        ("is_virtual_environment", False, "isolation"),
        ("python_version", "3.12.3", "dependency"),
    ]
    for key, value, expected_group in mutations:
        probe = json.loads(json.dumps(base))
        if key == "include_system_site_packages":
            probe["pyvenv_cfg"][key] = value
        else:
            probe[key] = value
        result = rebuild._validate_probe("agent_cpu", probe, lock, definition)
        assert result["ok"] is False
        if expected_group == "isolation":
            assert result["isolation"]["ok"] is False
        else:
            assert result["issues"]
    cuda_probe = json.loads(json.dumps(base))
    cuda_probe["runtime_checks"]["torch_cuda_version"] = "12.4"
    result = rebuild._validate_probe(
        "agent_cpu", cuda_probe, lock, definition
    )
    assert "cpu_profile_contains_cuda_torch" in result["issues"]


@pytest.mark.parametrize(
    ("profile", "expected_cuda"),
    [("agent_cpu", "cpu"), ("agent_cu124", "12.4")],
)
def test_runtime_smoke_passes_explicit_cuda_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile: str,
    expected_cuda: str,
) -> None:
    captured: dict[str, object] = {}

    def fake_probe(*args, **kwargs):
        captured["args"] = args[2]
        return {"ok": True}, ""

    monkeypatch.setattr(rebuild, "_run_python_probe", fake_probe)
    _, target = _fixture_project(tmp_path / "fixture")
    definition = target["environments"][profile]
    smoke, _ = rebuild._runtime_smoke(
        tmp_path / "python",
        profile=profile,
        root=ROOT,
        staging_root=tmp_path / "stage",
        definition=definition,
    )
    assert smoke["ok"] is True
    assert captured["args"][-1] == expected_cuda


@pytest.mark.parametrize("profile", rebuild.PROFILE_ORDER)
@pytest.mark.parametrize("use_external_bootstrap_temp", [False, True])
def test_profile_rebuild_success_cleans_temp_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    profile: str,
    use_external_bootstrap_temp: bool,
) -> None:
    project, target = _fixture_project(tmp_path / "project_fixture")
    definition = target["environments"][profile]
    lock = parse_runtime_lock(project / LOCK_RELS[profile])
    lock_integrity = rebuild._lock_integrity(project, profile, definition)
    temp_root = tmp_path / "stage-root"
    temp_root.mkdir()
    bootstrap_temp_root = tmp_path / "bootstrap-root"
    bootstrap_temp_root.mkdir()

    def fake_bootstrap(
        root: Path,
        staging_root: Path,
        *,
        profile: str,
        python312: Path,
        python314: Path,
        bootstrap_temp_dir: Path | None = None,
        progress=None,
    ):
        assert bootstrap_temp_dir is not None
        bootstrap_temp_dir.mkdir(parents=True, exist_ok=True)
        (bootstrap_temp_dir / "wheel.tmp").write_text("temporary", encoding="utf-8")
        if use_external_bootstrap_temp:
            assert bootstrap_temp_dir.parent == bootstrap_temp_root.resolve()
        else:
            assert bootstrap_temp_dir == staging_root / ".build-tmp"
        env_dir = staging_root / str(definition["environment"])
        python = env_dir / "bin" / "python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_text("#!/bin/sh\n", encoding="utf-8")
        lock_target = staging_root / LOCK_RELS[profile]
        commands = [
            shlex.join(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
                    "--require-hashes",
                    "--no-build-isolation",
                    "-r",
                    str(lock_target),
                ]
            )
        ]
        if profile == "plottracer":
            commands.append(
                shlex.join(
                    [
                        str(python),
                        "-m",
                        "pip",
                        "install",
                        "--no-deps",
                        "--no-build-isolation",
                        "git+https://example.invalid/plottracer.git@"
                        + str(definition["source_commit"]),
                    ]
                )
            )
        return (
            {
                "ok": True,
                "status": "created_and_verified",
                "commands": commands,
            },
            "bootstrap log",
            "bootstrap log\n",
        )

    def fake_environment_probe(
        python: Path,
        *,
        profile: str,
        expected_prefix: Path,
        output_path: Path,
        root: Path,
        staging_root: Path,
    ):
        assert expected_prefix == staging_root / str(definition["environment"])
        return _valid_probe(profile, definition, lock), ""

    monkeypatch.setattr(rebuild, "_run_bootstrap", fake_bootstrap)
    monkeypatch.setattr(rebuild, "_probe_environment", fake_environment_probe)
    monkeypatch.setattr(
        rebuild,
        "_run_pip_check",
        lambda *args, **kwargs: {"ok": True, "returncode": 0, "output": ""},
    )
    monkeypatch.setattr(
        rebuild,
        "_runtime_smoke",
        lambda *args, **kwargs: (
            {"ok": True, "profile": profile},
            "",
        ),
    )

    record, log_text, returned_definition = rebuild._run_profile_rebuild(
        project,
        profile=profile,
        target=target,
        lock_integrity=lock_integrity,
        python312=Path("/fake/python312"),
        python314=Path("/fake/python314"),
        temp_root=temp_root,
        bootstrap_temp_root=(
            bootstrap_temp_root if use_external_bootstrap_temp else None
        ),
    )
    assert record["status"] == "verified"
    assert record["reproducibility_status"] == "verified_clean_rebuild"
    assert record["clean_install"]["ok"] is True
    assert record["clean_install"]["temporary_staging_cleaned"] is True
    assert record["clean_install"]["bootstrap_temp_storage"] == (
        "external_temporary" if use_external_bootstrap_temp else "project_staging"
    )
    assert record["clean_install"]["bootstrap_temp_cleaned"] is True
    assert record["hash_verification"]["ok"] is True
    assert record["runtime_smoke_test"]["ok"] is True
    assert record["issues"] == []
    assert returned_definition == definition
    assert log_text == "bootstrap log\n"
    assert list(temp_root.iterdir()) == []
    assert list(bootstrap_temp_root.iterdir()) == []


def test_profile_rebuild_records_cleanup_failure_without_masking(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project, target = _fixture_project(tmp_path / "project_cleanup")
    definition = target["environments"]["plottracer"]
    lock = parse_runtime_lock(project / LOCK_RELS["plottracer"])
    lock_integrity = rebuild._lock_integrity(project, "plottracer", definition)
    temp_root = tmp_path / "stage-root"
    temp_root.mkdir()

    def fake_bootstrap(root: Path, staging_root: Path, **kwargs):
        env_dir = staging_root / ".venv-plottracer"
        (env_dir / "bin").mkdir(parents=True, exist_ok=True)
        (env_dir / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
        return (
            {
                "ok": True,
                "status": "created_and_verified",
                "commands": [
                    shlex.join(
                        [
                            "python",
                            "-m",
                            "pip",
                            "install",
                            "--require-hashes",
                            "--no-build-isolation",
                            "-r",
                            str(staging_root / LOCK_RELS["plottracer"]),
                        ]
                    ),
                    shlex.join(
                        [
                            "python",
                            "-m",
                            "pip",
                            "install",
                            "--no-deps",
                            "--no-build-isolation",
                            "git+https://example.invalid/plottracer.git@"
                            + str(definition["source_commit"]),
                        ]
                    ),
                ],
            },
            "log",
            "log\n",
        )

    monkeypatch.setattr(rebuild, "_run_bootstrap", fake_bootstrap)
    monkeypatch.setattr(
        rebuild,
        "_probe_environment",
        lambda *args, **kwargs: (
            _valid_probe("plottracer", definition, lock),
            "",
        ),
    )
    monkeypatch.setattr(
        rebuild,
        "_run_pip_check",
        lambda *args, **kwargs: {"ok": True, "returncode": 0, "output": ""},
    )
    monkeypatch.setattr(
        rebuild,
        "_runtime_smoke",
        lambda *args, **kwargs: ({"ok": True}, ""),
    )

    def fail_cleanup(path: Path, *args, **kwargs):
        raise OSError("synthetic cleanup failure")

    monkeypatch.setattr(rebuild.shutil, "rmtree", fail_cleanup)
    record, _, _ = rebuild._run_profile_rebuild(
        project,
        profile="plottracer",
        target=target,
        lock_integrity=lock_integrity,
        python312=Path("/fake/python312"),
        python314=Path("/fake/python314"),
        temp_root=temp_root,
    )
    assert record["status"] == "failed"
    assert record["clean_install"]["temporary_staging_cleaned"] is False
    assert any(
        "temporary_staging_cleanup_failed" in issue
        for issue in record["issues"]
    )


def _install_runner_mocks(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_profile: str | None = None,
    raise_profile: str | None = None,
) -> None:
    snapshot = {
        "inventory_available": False,
        "profiles": {},
        "project_local_environments": {
            ".venv": False,
            ".venv-paddle": False,
            ".venv-plottracer": False,
        },
        "snapshot_sha256": "a" * 64,
    }
    monkeypatch.setattr(
        rebuild,
        "_source_identity",
        lambda root: {
            "project_git_head": "b" * 40,
            "project_worktree_dirty": True,
            "project_worktree_entry_count": 1,
            "project_worktree_status_sha256": "c" * 64,
            "inputs": {},
        },
    )
    monkeypatch.setattr(
        rebuild, "_existing_environment_snapshot", lambda root: snapshot
    )
    monkeypatch.setattr(
        rebuild,
        "_resolve_base_python",
        lambda expected, explicit, environment_name: Path(
            f"/fake/python-{expected}"
        ),
    )

    def fake_profile(
        root: Path,
        *,
        profile: str,
        target: dict,
        lock_integrity: dict,
        **kwargs,
    ):
        if raise_profile == profile:
            raise RuntimeError("synthetic runner failure")
        return (
            _profile_record(
                profile,
                lock_integrity,
                failed=fail_profile == profile,
            ),
            f"log for {profile}\n",
            target["environments"][profile],
        )

    monkeypatch.setattr(rebuild, "_run_profile_rebuild", fake_profile)


def test_run_builds_complete_verified_acceptance_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project, _ = _fixture_project(tmp_path)
    _install_runner_mocks(monkeypatch)
    result = rebuild.run_wp6_6_2_rebuild(
        project,
        python312="/fake/python312",
        python314="/fake/python314",
    )
    assert result["ok"] is True
    assert result["clean_rebuild_verified"] is True
    assert result["release_ready"] is False
    assert result["blocker_status"] == "verified_resolved"
    assert not (project / rebuild.DEFAULT_TEMP_REL).exists()
    artifact_paths = result["artifact_paths"]
    assert artifact_paths["acceptance"] == (
        rebuild.DEFAULT_OUTPUT_DIR_REL / rebuild.ACCEPTANCE_NAME
    ).as_posix()
    acceptance_path = project / artifact_paths["acceptance"]
    acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))
    assert acceptance["clean_rebuild_verified"] is True
    assert acceptance["release_ready"] is False
    assert "acceptance_sha256" not in acceptance
    for relative, digest in result["artifact_sha256"].items():
        actual = hashlib.sha256(
            (project / relative).read_bytes()
        ).hexdigest()
        assert digest == actual
    markdown = (project / artifact_paths["markdown"]).read_text(
        encoding="utf-8"
    )
    assert "WP6.6.2" in markdown
    assert "release_ready=false" in markdown
    assert "/root/" not in markdown
    for profile_path in artifact_paths["profiles"].values():
        text = (project / profile_path).read_text(encoding="utf-8")
        assert "/root/" not in text


def test_run_keeps_clean_rebuild_false_when_any_profile_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project, _ = _fixture_project(tmp_path)
    _install_runner_mocks(monkeypatch, fail_profile="paddleocr")
    result = rebuild.run_wp6_6_2_rebuild(
        project,
        python312="/fake/python312",
        python314="/fake/python314",
    )
    assert result["ok"] is False
    assert result["clean_rebuild_verified"] is False
    assert result["blocker_status"] == "open"
    assert result["release_ready"] is False
    assert (project / result["artifact_paths"]["acceptance"]).is_file()


def test_run_records_profile_runner_exception_and_still_writes_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project, _ = _fixture_project(tmp_path)
    _install_runner_mocks(monkeypatch, raise_profile="plottracer")
    result = rebuild.run_wp6_6_2_rebuild(
        project,
        python312="/fake/python312",
        python314="/fake/python314",
    )
    assert result["clean_rebuild_verified"] is False
    assert result["profiles"]["plottracer"]["status"] == "failed"
    assert any(
        "profile_runner_failed" in issue
        for issue in result["profiles"]["plottracer"]["issues"]
    )
    assert (project / result["artifact_paths"]["markdown"]).is_file()


def test_run_refuses_overwrite_collisions_outside_temp_and_personal_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project, _ = _fixture_project(tmp_path)
    _install_runner_mocks(monkeypatch)
    rebuild.run_wp6_6_2_rebuild(
        project,
        python312="/fake/python312",
        python314="/fake/python314",
    )
    with pytest.raises(
        rebuild.Stage20WP6_6_2RebuildError, match="output_already_exists"
    ):
        rebuild.run_wp6_6_2_rebuild(
            project,
            python312="/fake/python312",
            python314="/fake/python314",
        )
    with pytest.raises(
        rebuild.Stage20WP6_6_2RebuildError, match="output_path_collides"
    ):
        rebuild.run_wp6_6_2_rebuild(
            project,
            markdown_path=LOCK_RELS["agent_cpu"],
            overwrite=True,
            python312="/fake/python312",
            python314="/fake/python314",
        )
    with pytest.raises(
        rebuild.Stage20WP6_6_2RebuildError, match="temp_root_outside_project"
    ):
        rebuild.run_wp6_6_2_rebuild(
            project,
            temp_root=tmp_path / "outside",
            overwrite=True,
            python312="/fake/python312",
            python314="/fake/python314",
        )
    with pytest.raises(
        rebuild.Stage20WP6_6_2RebuildError, match="temp_root_overlaps_output"
    ):
        rebuild.run_wp6_6_2_rebuild(
            project,
            temp_root="docs",
            overwrite=True,
            python312="/fake/python312",
            python314="/fake/python314",
        )

    monkeypatch.setattr(
        rebuild,
        "_source_identity",
        lambda root: {
            "project_git_head": "b" * 40,
            "project_git_path": "/root/private/project",
            "inputs": {},
        },
    )
    with pytest.raises(
        rebuild.Stage20WP6_6_2RebuildError,
        match="report_contains_personal_absolute_path",
    ):
        rebuild.run_wp6_6_2_rebuild(
            project,
            overwrite=True,
            python312="/fake/python312",
            python314="/fake/python314",
        )
