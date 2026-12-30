from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import matcurvs_patch.runtime.stage20_wp6_clean_rebuild as wp6
from matcurvs_patch.runtime.stage20_wp6_clean_rebuild import (
    DEFAULT_JSON_NAME,
    DEFAULT_MARKDOWN_REL,
    DEFAULT_REPORT_DIR_REL,
    Stage20WP6CleanRebuildError,
    _compare_values,
    _report_has_personal_paths,
    _run_bootstrap,
    audit_wp6_4_5,
    run_wp6_4_5_audit,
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
    target = project / "deploy/environments/runtime-targets.json"
    source_target = ROOT / "deploy/environments/runtime-targets.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_target, target)
    for relative in (
        "deploy/requirements-agent-cpu.lock.txt",
        "deploy/requirements-paddle.lock.txt",
        "deploy/requirements-plottracer.lock.txt",
        "scripts/bootstrap_runtime_env.py",
    ):
        source = ROOT / relative
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    environment_report = {
        "ok": True,
        "status": "wp6_4_1_to_3_complete_clean_rebuild_pending",
        "wp6_4_complete": False,
        "steps": {
            "6.4.1_target_combination": True,
            "6.4.2_dependency_declarations_and_locks": True,
            "6.4.3_controlled_environment_workflow": True,
        },
        "checks": {
            "target_combination_fixed": True,
            "direct_requirements_exact": True,
        },
        "failed_checks": [],
        "summary": {"undeclared_base_runtime_import_count": 0},
    }
    component_report = {
        "ok": True,
        "status": "wp6_4_4_complete_clean_rebuild_pending",
        "wp6_4_complete": False,
        "checks": {
            "external_component_pin_count_is_four": True,
            "matcurvs_source_pinned": True,
            "paddleocr_component_pinned": True,
            "plottracer_component_pinned": True,
            "llama_server_component_pinned": True,
        },
        "failed_checks": [],
        "summary": {"external_component_pin_count": 4},
        "components": {
            "matcurvs_matdeplot": {
                "expected_commit": "a" * 40,
                "runtime_patches": [
                    {
                        "patch_sha256": "b" * 64,
                        "effective_file_sha256": "c" * 64,
                    }
                ],
            },
            "paddleocr": {
                "packages": {"paddleocr": "3.8.0", "paddlepaddle": "3.2.1"},
                "weights": [],
            },
            "plottracer": {
                "source_commit": "d" * 40,
                "rapidocr_artifacts": [],
            },
            "llama_server": {
                "source": {"head": "e" * 40},
                "binary": {"sha256": "f" * 64},
            },
        },
    }
    _write_json(
        project
        / DEFAULT_REPORT_DIR_REL
        / "wp6_4_environment_reproducibility.json",
        environment_report,
    )
    _write_json(
        project / DEFAULT_REPORT_DIR_REL / "wp6_4_component_pinning.json",
        component_report,
    )
    return project


def _manifest() -> dict:
    manifest = {
        "schema_version": wp6.MANIFEST_SCHEMA,
        "profile": "all-cpu",
        "platform": {
            "machine": "x86_64",
            "os": "Ubuntu 22.04.4 LTS",
            "glibc": "2.35",
        },
        "inputs": {
            "deploy/environments/runtime-targets.json": "1" * 64,
            "deploy/requirements-agent-cpu.lock.txt": "2" * 64,
            "deploy/requirements-paddle.lock.txt": "3" * 64,
            "deploy/requirements-plottracer.lock.txt": "4" * 64,
        },
        "source_identity": {"components": {"plottracer_source_commit": "d" * 40}},
        "environments": {
            "agent_cpu": {
                "environment": ".venv",
                "python_version": "3.12.4",
                "packages": {"torch": "2.5.1+cpu"},
                "runtime_checks": {"cuda_available": False},
                "readiness": "verified",
            },
            "paddleocr": {
                "environment": ".venv-paddle",
                "python_version": "3.12.4",
                "packages": {"paddleocr": "3.8.0"},
                "runtime_checks": {"paddleocr_imported": True},
                "readiness": "verified",
            },
            "plottracer": {
                "environment": ".venv-plottracer",
                "python_version": "3.14.10",
                "packages": {"plottracer": "0.2.0"},
                "runtime_checks": {"plottracer_imported": True},
                "readiness": "verified",
            },
        },
        "component_readiness": {
            "agent_cpu": "verified",
            "paddleocr": "verified",
            "plottracer": "verified",
        },
    }
    manifest["manifest_sha256"] = wp6._canonical_json_sha256(manifest)
    return manifest


def test_wp6_4_5_bootstrap_parser_reads_pretty_json_after_progress(tmp_path: Path) -> None:
    project = tmp_path / "project"
    scripts = project / "scripts"
    scripts.mkdir(parents=True)
    fake_bootstrap = scripts / "bootstrap_runtime_env.py"
    fake_bootstrap.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os\n"
        "print('verified agent_cpu: python=3.12.4 packages=125')\n"
        "print('Collecting demo')\n"
        "assert os.environ['PIP_NO_CACHE_DIR'] == '1'\n"
        "print(json.dumps({'ok': True, 'status': 'created_and_verified'}, indent=2))\n",
        encoding="utf-8",
    )
    staging = tmp_path / "staging"
    staging.mkdir()
    payload = _run_bootstrap(
        project,
        staging,
        profile="all-cpu",
        python312=Path("/bin/python3"),
        python314=Path("/bin/python3"),
        no_cache=True,
    )
    assert payload["ok"] is True
    assert payload["status"] == "created_and_verified"


def test_wp6_4_5_comparison_reports_exact_paths_and_no_duplicate_entries() -> None:
    left = {"a": {"b": 1}, "items": [1, 2]}
    right = {"a": {"b": 2}, "items": [1, 3]}
    differences = _compare_values(left, right)
    assert differences == [
        {"path": "a.b", "left": 1, "right": 2},
        {"path": "items[1]", "left": 2, "right": 3},
    ]
    assert _compare_values(left, left) == []


def test_wp6_4_5_audit_requires_two_identical_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    monkeypatch.setattr(
        wp6,
        "audit_wp6_4_environment",
        lambda *_args, **_kwargs: {
            "runtime_imports": {
                "all_base_runtime_imports_declared": True,
                "undeclared_base_runtime_imports": [],
            }
        },
    )
    monkeypatch.setattr(
        wp6,
        "_resolve_base_python",
        lambda expected, *_args, **_kwargs: Path(f"/bin/python{expected}"),
    )
    monkeypatch.setattr(
        wp6,
        "_rebuild_once",
        lambda *_args, round_index, **_kwargs: {
            "round": round_index,
            "ok": True,
            "bootstrap_status": "created_and_verified",
            "manifest": _manifest(),
        },
    )

    report = audit_wp6_4_5(project, rounds=2)

    assert report["ok"] is True
    assert report["status"] == "wp6_4_complete_cpu_only"
    assert report["wp6_4_complete"] is True
    assert report["environment_reproducibility_ready"] is True
    assert report["clean_rebuild_match"] is True
    assert report["release_ready"] is False
    assert report["gpu_profile"] == "explicit_cpu_only"
    assert report["comparison"]["differences"] == []
    assert report["comparison"]["unique_manifest_sha256_count"] == 1
    assert report["boundaries"]["runtime_dependencies_installed"] is True
    assert report["boundaries"]["package_cache_used"] is True
    assert report["boundaries"]["fresh_network_downloads_forced"] is False
    assert report["boundaries"]["release_manifest_created"] is False


def test_wp6_4_5_mismatched_rebuild_blocks_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    monkeypatch.setattr(
        wp6,
        "audit_wp6_4_environment",
        lambda *_args, **_kwargs: {
            "runtime_imports": {
                "all_base_runtime_imports_declared": True,
                "undeclared_base_runtime_imports": [],
            }
        },
    )
    monkeypatch.setattr(
        wp6,
        "_resolve_base_python",
        lambda expected, *_args, **_kwargs: Path(f"/bin/python{expected}"),
    )

    def fake_rebuild(*_args, round_index: int, **_kwargs: object) -> dict:
        manifest = _manifest()
        if round_index == 2:
            manifest["environments"]["agent_cpu"]["packages"]["torch"] = "other"
            manifest["manifest_sha256"] = wp6._canonical_json_sha256(
                {key: value for key, value in manifest.items() if key != "manifest_sha256"}
            )
        return {"round": round_index, "ok": True, "manifest": manifest}

    monkeypatch.setattr(wp6, "_rebuild_once", fake_rebuild)
    report = audit_wp6_4_5(project, rounds=2)

    assert report["ok"] is False
    assert report["wp6_4_complete"] is False
    assert report["clean_rebuild_match"] is False
    assert "clean_rebuild_manifests_match" in report["failed_checks"]
    assert any(
        item["path"] == "environments.agent_cpu.packages.torch"
        for item in report["comparison"]["differences"]
    )
    assert report["release_ready"] is False


def test_wp6_4_5_build_error_is_sanitized(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    monkeypatch.setattr(
        wp6,
        "audit_wp6_4_environment",
        lambda *_args, **_kwargs: {
            "runtime_imports": {
                "all_base_runtime_imports_declared": True,
                "undeclared_base_runtime_imports": [],
            }
        },
    )
    monkeypatch.setattr(
        wp6,
        "_resolve_base_python",
        lambda expected, *_args, **_kwargs: Path(f"/bin/python{expected}"),
    )

    def fail_rebuild(*_args, **_kwargs: object) -> dict:
        raise Stage20WP6CleanRebuildError("failed under /root/private/environment")

    monkeypatch.setattr(wp6, "_rebuild_once", fail_rebuild)
    report = audit_wp6_4_5(project, rounds=2)

    assert report["ok"] is False
    assert report["status"] == "wp6_4_5_failed"
    assert report["wp6_4_complete"] is False
    assert report["release_ready"] is False
    assert report["build_errors"]
    assert "/root/private" not in json.dumps(report, ensure_ascii=False)
    assert "two_independent_rebuilds_completed" in report["failed_checks"]


def test_wp6_4_5_writer_preserves_boundaries_and_rejects_duplicate_or_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    report = {
        "ok": True,
        "status": "wp6_4_complete_cpu_only",
        "wp6_4_complete": True,
        "release_ready": False,
        "gpu_profile": "explicit_cpu_only",
        "checks": {"clean_rebuild_manifests_match": True},
        "failed_checks": [],
        "comparison": {
            "equal": True,
            "manifest_sha256": ["1" * 64, "1" * 64],
            "differences": [],
        },
        "rebuilds": [],
        "source_identity": {"components": {}},
        "summary": {"environment_count": 3},
    }
    monkeypatch.setattr(wp6, "audit_wp6_4_5", lambda *_args, **_kwargs: dict(report))

    saved = run_wp6_4_5_audit(project)
    json_path = project / DEFAULT_REPORT_DIR_REL / DEFAULT_JSON_NAME
    markdown_path = project / DEFAULT_MARKDOWN_REL
    assert saved["artifacts"] == {
        "json": json_path.relative_to(project).as_posix(),
        "markdown": markdown_path.relative_to(project).as_posix(),
    }
    assert json_path.is_file() and markdown_path.is_file()
    assert "CUDA 未验证" in markdown_path.read_text(encoding="utf-8")
    assert "release_ready` 仍为 `false`" in markdown_path.read_text(encoding="utf-8")

    with pytest.raises(Stage20WP6CleanRebuildError, match="output_already_exists"):
        run_wp6_4_5_audit(project)
    outside = tmp_path / "outside"
    with pytest.raises(Stage20WP6CleanRebuildError, match="output_outside_project_root"):
        run_wp6_4_5_audit(project, output_dir=outside, overwrite=True)
    assert not outside.exists()


def test_wp6_4_5_cli_plan_is_read_only(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    python312 = tmp_path / "python3.12"
    python314 = tmp_path / "python3.14"
    python312.write_text("#!/usr/bin/env bash\nprintf '3.12.4\\n'\n", encoding="utf-8")
    python314.write_text("#!/usr/bin/env bash\nprintf '3.14.10\\n'\n", encoding="utf-8")
    python312.chmod(0o755)
    python314.chmod(0o755)
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_stage20_wp6_clean_rebuild.py"),
            "--root",
            str(project),
            "--python312",
            str(python312),
            "--python314",
            str(python314),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    plan = json.loads(completed.stdout)
    assert plan["status"] == "plan_only"
    assert plan["gpu_profile"] == "explicit_cpu_only"
    assert plan["package_cache_disabled"] is False
    assert not (project / DEFAULT_REPORT_DIR_REL / DEFAULT_JSON_NAME).exists()


def test_wp6_4_5_personal_path_guard_and_cleanup_target() -> None:
    assert _report_has_personal_paths({"message": "/root/private/value"}) is True
    assert _report_has_personal_paths({"path": "deploy/requirements.lock.txt"}) is False
    with pytest.raises(Stage20WP6CleanRebuildError, match="temporary_root_cannot_be_project_root"):
        wp6._safe_temp_root(Path("/tmp/project"), ".")
