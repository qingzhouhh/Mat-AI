from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import matcurvs_patch.runtime.stage20_wp6_environment as wp6
from scripts import bootstrap_runtime_env as bootstrap
from matcurvs_patch.runtime.stage20_wp6_environment import (
    LOCK_RELS,
    REQUIREMENT_RELS,
    TARGET_COMBINATION_REL,
    Stage20WP6EnvironmentError,
    audit_wp6_4_environment,
    parse_requirement_file,
    parse_runtime_lock,
    run_wp6_4_1_to_3_audit,
)


ROOT = Path(__file__).resolve().parents[2]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _fixture_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    tracked_inputs = [
        TARGET_COMBINATION_REL,
        wp6.BOOTSTRAP_SCRIPT_REL,
        wp6.RUNTIME_LOCATOR_REL,
        wp6.CONFIG_EXAMPLE_REL,
        *REQUIREMENT_RELS,
        *LOCK_RELS.values(),
    ]
    for relative in tracked_inputs:
        source = ROOT / relative
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return project


def _fake_python(path: Path, version: str) -> Path:
    path.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\n' '{version}'\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def test_bootstrap_commands_prepend_environment_bin_to_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_python = tmp_path / "base" / "bin" / "python3.14"
    base_python.parent.mkdir(parents=True)
    base_python.write_text("#!/bin/sh\n", encoding="utf-8")
    environment_dir = tmp_path / "controlled-env"
    python = environment_dir / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(base_python)
    observed: dict[str, object] = {}

    def fake_run(command: list[str], *, check: bool, env: dict[str, str]) -> object:
        observed["command"] = command
        observed["check"] = check
        observed["path"] = env["PATH"]
        return type("Completed", (), {"returncode": 0})()

    monkeypatch.setattr(bootstrap.subprocess, "run", fake_run)
    commands: list[list[str]] = []
    bootstrap._run_command(
        [str(python), "-m", "pip", "--version"],
        dry_run=False,
        commands=commands,
    )

    assert commands == [[str(python), "-m", "pip", "--version"]]
    assert observed["check"] is False
    assert str(python.parent.resolve()) in str(observed["path"]).split(os.pathsep)


def test_bootstrap_probe_reads_direct_url_from_distribution_metadata(
    tmp_path: Path,
) -> None:
    site_packages = tmp_path / "site-packages"
    dist_info = site_packages / "demo_package-1.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: demo-package\nVersion: 1.0\n",
        encoding="utf-8",
    )
    (dist_info / "direct_url.json").write_text(
        json.dumps(
            {
                "url": "https://example.invalid/demo.git",
                "vcs_info": {
                    "vcs": "git",
                    "commit_id": "a" * 40,
                },
            }
        ),
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(site_packages), environment.get("PYTHONPATH", "")]
    )

    completed = subprocess.run(
        [sys.executable, "-c", bootstrap.PROBE_PROGRAM],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["direct_urls"]["demo-package"]["vcs_info"]["commit_id"] == "a" * 40


def test_wp6_4_static_audit_passes_while_clean_rebuild_and_release_stay_open() -> None:
    report = audit_wp6_4_environment(ROOT, probe_environments=False)

    assert report["ok"] is True
    assert report["status"] == "wp6_4_1_to_3_complete_clean_rebuild_pending"
    assert report["steps"] == {
        "6.4.1_target_combination": True,
        "6.4.2_dependency_declarations_and_locks": True,
        "6.4.3_controlled_environment_workflow": True,
    }
    assert report["checks"]["observed_environment_closure_matches"] is None
    assert report["wp6_4_complete"] is False
    assert report["release_ready"] is False
    assert report["pending_steps"] == ["6.4.4", "6.4.5"]
    assert report["target_combination"]["scope"] == "linux-x86_64"
    assert report["summary"]["agent_cu124_package_count"] == 139
    assert report["summary"]["agent_cpu_package_count"] == 126
    assert report["summary"]["paddleocr_package_count"] == 72
    assert report["summary"]["plottracer_package_count"] == 22
    assert report["summary"]["lock_hash_count"] == 407
    assert report["summary"]["undeclared_base_runtime_import_count"] == 0
    assert all(not Path(item["path"]).is_absolute() for item in report["locks"].values())


def test_wp6_4_runtime_lock_files_are_exact_and_hash_pinned() -> None:
    expected_counts = {
        "agent_cu124": 139,
        "agent_cpu": 126,
        "paddleocr": 72,
        "plottracer": 22,
    }
    parsed = {
        name: parse_runtime_lock(ROOT / relative)
        for name, relative in LOCK_RELS.items()
    }

    for name, lock in parsed.items():
        assert lock["exists"] is True
        assert lock["all_exact"] is True
        assert lock["all_hashed"] is True
        assert lock["issues"] == []
        assert lock["package_count"] == expected_counts[name]
        assert all(item["hashes"] for item in lock["packages"].values())

    assert sum(lock["hash_count"] for lock in parsed.values()) == 407
    cu124 = parsed["agent_cu124"]
    cpu = parsed["agent_cpu"]
    assert cu124["packages"]["torch"]["version"] == "2.5.1+cu124"
    assert cu124["packages"]["torchvision"]["version"] == "0.20.1+cu124"
    assert cpu["packages"]["torch"]["version"] == "2.5.1+cpu"
    assert cpu["packages"]["torchvision"]["version"] == "0.20.1+cpu"
    assert not any(
        (name.startswith("nvidia-") and name != "nvidia-ml-py") or name == "triton"
        for name in cpu["packages"]
    )
    assert cpu["packages"]["nvidia-ml-py"]["version"] == "13.615.71"
    assert any("whl/cu124" in url for url in cu124["extra_index_urls"])
    assert any("whl/cpu" in url for url in cpu["extra_index_urls"])

    paddle = parsed["paddleocr"]
    assert paddle["packages"]["paddleocr"]["version"] == "3.8.0"
    assert paddle["packages"]["paddlepaddle"]["version"] == "3.2.1"
    assert paddle["packages"]["numpy"]["version"] == "2.3.5"

    plottracer = parsed["plottracer"]
    assert "plottracer" not in plottracer["packages"]
    assert plottracer["packages"]["numpy"]["version"] == "2.5.5"
    assert plottracer["packages"]["uv-build"]["version"] == "0.13.13"


def test_wp6_4_direct_dependency_groups_are_exact_and_complete() -> None:
    reports = {
        relative: parse_requirement_file(ROOT / relative)
        for relative in REQUIREMENT_RELS
    }
    required = {
        "deploy/requirements-core.txt": {
            "jsonschema",
            "polars",
            "pyarrow",
        },
        "deploy/requirements-api.txt": {"anyio", "starlette"},
        "deploy/requirements-vision.txt": {
            "accelerate",
            "torchvision",
            "ultralytics",
        },
    }
    for relative, report in reports.items():
        assert report["exists"] is True
        assert report["issues"] == []
        assert all(item["exact_pin"] for item in report["declarations"])

    for relative, expected in required.items():
        declared = {
            item["canonical_name"]
            for item in reports[Path(relative)]["declarations"]
        }
        assert expected <= declared

    declarations = [
        item
        for report in reports.values()
        for item in report["declarations"]
    ]
    assert len(declarations) == 41
    assert all(item["exact_pin"] for item in declarations)


def test_wp6_4_closure_comparison_reports_exact_differences() -> None:
    lock = {
        "packages": {
            "alpha": {"version": "1.0"},
            "build-helper": {"version": "2.0"},
        }
    }
    matching = wp6._compare_closure(
        lock,
        {"packages": {"alpha": "1.0"}},
        build_only_packages=("build-helper",),
    )
    assert matching["ok"] is True
    assert matching["missing_from_observed"] == []

    mismatched = wp6._compare_closure(
        lock,
        {"packages": {"alpha": "1.1"}},
        build_only_packages=("build-helper",),
    )
    assert mismatched["ok"] is False
    assert mismatched["version_mismatches"] == [
        {"package": "alpha", "lock": "1.0", "observed": "1.1"}
    ]

    failed_probe = wp6._compare_probe_closure(
        lock,
        {"packages": {"alpha": None}, "missing": ["alpha"], "ok": False},
        build_only_packages=("build-helper",),
    )
    assert failed_probe["ok"] is False
    assert failed_probe["missing_from_observed"] == ["alpha"]
    assert failed_probe["missing_probe_roots"] == ["alpha"]


def test_wp6_4_target_requires_plottracer_version(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    target_path = project / TARGET_COMBINATION_REL
    target = json.loads(target_path.read_text(encoding="utf-8"))
    target["environments"]["plottracer"]["version"] = "0.3.0"
    _write_json(target_path, target)

    _, issues = wp6._validate_target_combination(project)

    assert "target_plottracer_version_mismatch" in issues


def test_wp6_4_lock_parser_rejects_missing_hashes_ranges_and_duplicates(
    tmp_path: Path,
) -> None:
    lock_path = tmp_path / "broken.lock.txt"
    digest = "a" * 64
    lock_path.write_text(
        "alpha==1.0\n"
        f"alpha==1.0 --hash=sha256:{digest}\n"
        f"beta>=2.0 --hash=sha256:{digest}\n",
        encoding="utf-8",
    )

    parsed = parse_runtime_lock(lock_path)

    assert "missing_hash:alpha" in parsed["issues"]
    assert "duplicate_package:alpha" in parsed["issues"]
    assert "not_exactly_pinned:beta" in parsed["issues"]
    assert parsed["all_exact"] is False
    assert parsed["all_hashed"] is False


def test_wp6_4_component_locator_uses_only_explicit_or_project_defaults() -> None:
    completed = subprocess.run(
        [
            "/bin/bash",
            "-c",
            (
                'source "$1"; '
                'mat_ai_resolve_paddle_python "$2" ""; '
                'mat_ai_resolve_plottracer_python "$2" ""; '
                'mat_ai_resolve_paddle_python "$2" "/explicit/python"'
            ),
            "_",
            str(ROOT / wp6.RUNTIME_LOCATOR_REL),
            str(ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines() == [
        str(ROOT / ".venv-paddle" / "bin" / "python"),
        str(ROOT / ".venv-plottracer" / "bin" / "python"),
        "/explicit/python",
    ]


def test_wp6_4_bootstrap_dry_run_does_not_create_environments(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    python312 = _fake_python(tmp_path / "python3.12", "3.12.4")
    python314 = _fake_python(tmp_path / "python3.14", "3.14.10")
    script = ROOT / "scripts" / "bootstrap_runtime_env.py"

    cpu_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--root",
            str(project),
            "--profile",
            "all-cpu",
            "--python312",
            str(python312),
            "--python314",
            str(python314),
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    cuda_run = subprocess.run(
        [
            sys.executable,
            str(script),
            "--root",
            str(project),
            "--profile",
            "agent-cu124",
            "--python312",
            str(python312),
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert cpu_run.returncode == 0, cpu_run.stderr
    assert cuda_run.returncode == 0, cuda_run.stderr
    cpu_payload = json.loads(cpu_run.stdout)
    cuda_payload = json.loads(cuda_run.stdout)
    assert cpu_payload["status"] == "dry_run"
    assert cuda_payload["status"] == "dry_run"
    assert any(
        "requirements-agent-cpu.lock.txt" in command
        for command in cpu_payload["commands"]
    )
    assert any(
        "requirements-agent-cu124.lock.txt" in command
        for command in cuda_payload["commands"]
    )
    install_commands = [
        command for command in cuda_payload["commands"] if "install" in command
    ]
    assert install_commands
    assert all("--require-hashes" in command for command in install_commands)
    assert not (project / ".venv").exists()
    assert not (project / ".venv-paddle").exists()
    assert not (project / ".venv-plottracer").exists()


def test_wp6_4_bootstrap_dry_run_recreate_does_not_delete_environment(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    sentinel = project / ".venv" / "keep.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("keep", encoding="utf-8")
    python312 = _fake_python(tmp_path / "python3.12", "3.12.4")

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "bootstrap_runtime_env.py"),
            "--root",
            str(project),
            "--profile",
            "agent-cpu",
            "--python312",
            str(python312),
            "--recreate",
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "dry_run"
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_wp6_4_report_writer_and_cli_preserve_release_boundaries(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    script = ROOT / "scripts" / "run_stage20_wp6_environment.py"
    command = [
        sys.executable,
        str(script),
        "--root",
        str(project),
        "--no-probe",
        "--overwrite",
        "--json",
    ]

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    stdout_report = json.loads(completed.stdout)
    saved_json = (
        project
        / wp6.DEFAULT_REPORT_DIR_REL
        / wp6.DEFAULT_JSON_NAME
    )
    saved_markdown = project / wp6.DEFAULT_MARKDOWN_REL
    disk_report = json.loads(saved_json.read_text(encoding="utf-8"))
    markdown = saved_markdown.read_text(encoding="utf-8")

    assert stdout_report["ok"] is True
    assert stdout_report["wp6_4_complete"] is False
    assert stdout_report["release_ready"] is False
    assert stdout_report["pending_steps"] == ["6.4.4", "6.4.5"]
    assert disk_report["artifacts"] == {
        "json": (
            wp6.DEFAULT_REPORT_DIR_REL / wp6.DEFAULT_JSON_NAME
        ).as_posix(),
        "markdown": wp6.DEFAULT_MARKDOWN_REL.as_posix(),
    }
    assert "not_probed" in markdown
    assert "6.4.4" in markdown and "6.4.5" in markdown
    assert "release_ready` 仍为 `false`" in markdown

    duplicate = subprocess.run(
        [part for part in command if part != "--overwrite"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert duplicate.returncode == 2
    assert "output_already_exists" in json.loads(duplicate.stdout)["error"]


def test_wp6_4_rejects_personal_paths_and_outputs_outside_project(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    lock_path = project / LOCK_RELS["agent_cpu"]
    lock_path.write_text(
        lock_path.read_text(encoding="utf-8") + "# /home/alice/private/runtime\n",
        encoding="utf-8",
    )

    report = audit_wp6_4_environment(project, probe_environments=False)
    assert "no_personal_absolute_paths" in report["failed_checks"]
    assert (
        "unregistered_absolute_personal_paths"
        in report["issues"]["controlled_environment"]
    )

    outside = tmp_path / "outside"
    with pytest.raises(Stage20WP6EnvironmentError, match="output_outside_project_root"):
        run_wp6_4_1_to_3_audit(
            project,
            output_dir=outside,
            overwrite=True,
            probe_environments=False,
        )
    assert not outside.exists()
