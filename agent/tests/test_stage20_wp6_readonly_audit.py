from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import pytest

import matcurvs_patch.runtime.stage20_wp6_readonly_audit as wp6
from matcurvs_patch.runtime.stage20_wp6_readonly_audit import (
    DEFAULT_OUTPUT_DIR_REL,
    INVENTORY_SCHEMA,
    Stage20WP6ReadonlyAuditError,
    audit_bootstrap_plan,
    audit_lockfiles,
    compare_environment_to_lock,
    compare_inventory_snapshots,
    run_wp6_4_5_readonly_audit,
)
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    for relative in (
        TARGET_COMBINATION_REL,
        *LOCK_RELS.values(),
        Path("scripts/bootstrap_runtime_env.py"),
    ):
        source = ROOT / relative
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return project


def _fake_snapshot() -> dict[str, object]:
    return {
        "schema_version": INVENTORY_SCHEMA,
        "audit_mode": "read_only_existing_environment",
        "project_environment_presence": {
            ".venv": False,
            ".venv-paddle": False,
            ".venv-plottracer": False,
        },
        "environments": {
            "agent_cu124": {
                "available": True,
                "python_version": "3.12.4",
                "python_matches_target": True,
                "pip_version": "24.0",
                "interpreter_path": "/fixture/agent/python",
                "interpreter_scope": "external",
                "system_site_packages_enabled": True,
                "package_count": 3,
                "duplicate_distribution_count": 0,
                "lock_comparison": {
                    "locked_package_count": 3,
                    "missing": [],
                    "version_mismatches": [
                        {
                            "package": "sse-starlette",
                            "expected": "3.0.2",
                            "actual": "3.7.1",
                            "environment": "agent_cu124",
                            "category": "version_mismatch",
                            "affects_runtime": True,
                            "origin_scope": "system_or_external",
                            "recommendation": "Use the exact locked version in a controlled environment before claiming runtime closure verification.",
                        }
                    ],
                    "extra_packages": [],
                    "runtime_difference_count": 1,
                    "runtime_closure_matches": False,
                },
            },
            "agent_cpu": {
                "available": False,
                "reason": "no_existing_standalone_cpu_environment",
                "previous_closure_evidence": {"available": True},
            },
            "paddleocr": {
                "available": True,
                "python_version": "3.12.4",
                "python_matches_target": True,
                "pip_version": "24.0",
                "interpreter_path": "/fixture/paddle/python",
                "interpreter_scope": "external",
                "system_site_packages_enabled": False,
                "package_count": 2,
                "duplicate_distribution_count": 0,
                "lock_comparison": {
                    "locked_package_count": 2,
                    "missing": [],
                    "version_mismatches": [],
                    "extra_packages": [],
                    "runtime_difference_count": 0,
                    "runtime_closure_matches": True,
                },
            },
            "plottracer": {
                "available": True,
                "python_version": "3.14.10",
                "python_matches_target": True,
                "pip_version": None,
                "interpreter_path": "/fixture/plottracer/python",
                "interpreter_scope": "external",
                "system_site_packages_enabled": False,
                "package_count": 2,
                "duplicate_distribution_count": 0,
                "lock_comparison": {
                    "locked_package_count": 2,
                    "missing": [],
                    "version_mismatches": [],
                    "extra_packages": [],
                    "runtime_difference_count": 0,
                    "runtime_closure_matches": True,
                },
            },
        },
        "assets": {
            "ok": True,
            "summary": {"external_component_pin_count": 4},
            "components": {},
            "checks": {},
            "failed_checks": [],
        },
        "snapshot_sha256": "a" * 64,
    }


def test_wp6_4_5_lockfile_audit_covers_four_locks_and_cuda_boundary() -> None:
    report = audit_lockfiles(ROOT)

    assert report["ok"] is True
    assert report["summary"] == {
        "lock_file_count": 4,
        "package_entry_count": 359,
        "sha256_hash_target_count": 407,
        "all_exact": True,
        "all_hashed": True,
    }
    expected = {
        "agent_cpu": (
            "201d6ed636ad30de4d9e6ab7749e563b74a1779cdced2f766c538a35eaecd337",
            126,
            140,
        ),
        "agent_cu124": (
            "2d4f0d14fba8f327ef51eb1d05cae213cf7ed3519a6bd4c05fe32f81abd6c9d9",
            139,
            153,
        ),
        "paddleocr": (
            "5af6889742ebd49a8b2d6b717ba9dae9462d53a697cf80b56aa0f430c6cc013b",
            72,
            88,
        ),
        "plottracer": (
            "a6f1087d0df2e15565aae5196abc3f63d10dfa766c4e78ab53e74c0da26d8eab",
            22,
            26,
        ),
    }
    for profile, (sha256, package_count, hash_count) in expected.items():
        lock = report["locks"][profile]
        assert lock["sha256"] == sha256
        assert lock["package_count"] == package_count
        assert lock["hash_count"] == hash_count
        assert lock["version_pin_rate"] == 1.0
        assert lock["hash_coverage_rate"] == 1.0
        assert lock["package_names_normalized"] is True
        assert lock["duplicate_packages"] == []
        assert lock["issues"] == []

    boundary = report["cpu_cuda_boundary"]
    assert boundary["cpu_cuda_runtime_packages"] == []
    assert boundary["cpu_triton_present"] is False
    assert boundary["cpu_nvidia_ml_py_present"] is True
    assert boundary["cuda_only_package_count"] == 13


def test_wp6_4_5_compare_classifies_runtime_tooling_optional_and_system_differences() -> None:
    agent = compare_environment_to_lock(
        profile="agent_cu124",
        packages={
            "pip": {"version": "24.0", "origin_scope": "environment"},
            "sse-starlette": {
                "version": "3.7.1",
                "origin_scope": "system_or_external",
            },
            "extra-local": {"version": "1.0", "origin_scope": "environment"},
            "extra-system": {
                "version": "2.0",
                "origin_scope": "system_or_external",
            },
        },
        lock_packages={
            "pip": {"version": "26.3"},
            "sse-starlette": {"version": "3.0.2"},
        },
    )
    assert agent["missing"] == []
    assert [
        (item["package"], item["category"], item["affects_runtime"])
        for item in agent["version_mismatches"]
    ] == [
        ("pip", "expected_tooling", False),
        ("sse-starlette", "version_mismatch", True),
    ]
    assert agent["runtime_difference_count"] == 1
    assert agent["runtime_closure_matches"] is False
    assert all(
        item["recommendation"]
        for item in [
            *agent["missing"],
            *agent["version_mismatches"],
            *agent["extra_packages"],
        ]
    )
    assert {
        item["package"]: item["category"] for item in agent["extra_packages"]
    } == {
        "extra-local": "unexpected_extra",
        "extra-system": "system_dependency",
    }

    paddle = compare_environment_to_lock(
        profile="paddleocr",
        packages={"pip": {"version": "24.0", "origin_scope": "environment"}},
        lock_packages={"pip": {"version": "26.3"}},
    )
    assert paddle["runtime_closure_matches"] is True
    assert paddle["version_mismatches"][0]["category"] == "expected_tooling"

    plottracer = compare_environment_to_lock(
        profile="plottracer",
        packages={
            "plottracer": {"version": "0.2.0", "origin_scope": "environment"},
            "pypdfium2": {"version": "5.0.0", "origin_scope": "environment"},
        },
        lock_packages={
            "pip": {"version": "26.0"},
            "uv-build": {"version": "0.13.13"},
        },
    )
    assert plottracer["runtime_closure_matches"] is True
    assert {
        item["package"]: item["category"] for item in plottracer["missing"]
    } == {"pip": "expected_tooling", "uv-build": "expected_tooling"}
    assert {
        item["package"]: item["category"] for item in plottracer["extra_packages"]
    } == {
        "plottracer": "external_runtime",
        "pypdfium2": "optional_dependency",
    }


def test_wp6_4_5_current_agent_lock_requires_sse_starlette_3_0_2() -> None:
    lock = parse_runtime_lock(ROOT / LOCK_RELS["agent_cu124"])
    assert lock["packages"]["sse-starlette"]["version"] == "3.0.2"


def test_wp6_4_5_equal_readonly_snapshots_do_not_claim_clean_rebuild() -> None:
    round1 = {"snapshot_sha256": "a" * 64, "environments": {"agent": {"v": 1}}}
    round2 = deepcopy(round1)

    comparison = compare_inventory_snapshots(round1, round2)

    assert comparison["equal"] is True
    assert comparison["difference_count"] == 0
    assert comparison["clean_rebuild_verified"] is False
    assert "not evidence of a clean environment rebuild" in comparison["interpretation"]


def test_wp6_4_5_bootstrap_dry_run_preserves_environment_presence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)

    def fake_dry_run(
        _root: Path,
        *,
        alias: str,
        python312: Path | None,
        python314: Path | None,
    ) -> dict[str, object]:
        del python312, python314
        profile = {
            "agent-cpu": "agent_cpu",
            "agent-cu124": "agent_cu124",
            "paddleocr": "paddleocr",
            "plottracer": "plottracer",
        }[alias]
        lock_rel = LOCK_RELS[profile].as_posix()
        return {
            "ok": True,
            "status": "dry_run",
            "commands": [
                "pip install --no-deps --require-hashes -r deploy/requirements-bootstrap.lock.txt",
                f"pip install --require-hashes -r {lock_rel}",
            ],
        }

    monkeypatch.setattr(wp6, "_run_bootstrap_dry_run", fake_dry_run)
    report = audit_bootstrap_plan(project, execute_dry_run=True)

    assert report["ok"] is True
    assert report["checks"]["dry_run_recreate_preserved_environment_presence"] is True
    assert report["environment_presence_before"] == report["environment_presence_after"]
    assert all(
        item["exact_lock_install_uses_require_hashes"] is True
        for item in report["dry_runs"].values()
    )


def test_wp6_4_5_report_records_partial_status_and_never_claims_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    snapshot = _fake_snapshot()
    required = dict(
        agent_python=Path("/fixture/agent/python"),
        paddle_python=Path("/fixture/paddle/python"),
        plottracer_python=Path("/fixture/plottracer/python"),
        matcurvs_repo=Path("/fixture/matcurvs"),
        llama_source=Path("/fixture/llama-source"),
        llama_binary=Path("/fixture/llama-server"),
        llama_build_dir=Path("/fixture/llama-build"),
        paddle_cache=Path("/fixture/paddle-cache"),
        plottracer_source=Path("/fixture/plottracer-source"),
    )
    monkeypatch.setattr(
        wp6,
        "audit_bootstrap_plan",
        lambda *_args, **_kwargs: {
            "ok": True,
            "checks": {
                "target_lock_selection_correct": True,
                "dry_runs_use_exact_locks_and_require_hashes": True,
                "environment_paths_confined_to_project": True,
                "dry_run_recreate_preserved_environment_presence": True,
                "no_dependency_install_bypasses_lock": True,
            },
            "failed_checks": [],
        },
    )
    monkeypatch.setattr(
        wp6,
        "collect_inventory_snapshot",
        lambda *_args, **_kwargs: deepcopy(snapshot),
    )
    monkeypatch.setattr(
        wp6,
        "_read_gpu_record",
        lambda: {
            "device_name": "fixture-gpu",
            "driver_version": "fixture-driver",
            "memory_total": "24 GiB",
            "gpu_integrity_reverified": False,
            "cuda_inference_rechecked": False,
            "gpu_stress_test_executed": False,
        },
    )

    report = run_wp6_4_5_readonly_audit(project, **required)

    report_dir = project / DEFAULT_OUTPUT_DIR_REL
    acceptance_path = report_dir / "wp6_4_5_acceptance.json"
    manifest_path = report_dir / "wp6_4_5_artifact_manifest.json"
    acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert report["audit_completed"] is True
    assert report["ok"] is False
    assert report["status"] == "partially_verified"
    assert report["clean_rebuild_verified"] is False
    assert report["wp6_4_complete"] is False
    assert report["release_ready"] is False
    assert report["failed_checks"] == [
        "agent_cuda_environment_runtime_closure_matches_lock"
    ]
    assert report["unresolved_environment_differences"] == [
        {
            "profile": "agent_cu124",
            "package": "sse-starlette",
            "expected": "3.0.2",
            "actual": "3.7.1",
            "category": "version_mismatch",
            "origin_scope": "system_or_external",
            "recommendation": "Use the exact locked version in a controlled environment before claiming runtime closure verification.",
        }
    ]
    assert acceptance["clean_rebuild_verified"] is False
    assert acceptance["boundaries"]["project_environment_created"] is False
    assert acceptance["boundaries"]["dependencies_installed"] is False
    assert acceptance["boundaries"]["gpu_integrity_reverified"] is False
    assert acceptance["deferred_checks"] == [
        "gpu_memory_integrity_reverification",
        "cuda_inference_reverification",
        "llama_server_gpu_startup",
        "clean_environment_rebuild",
    ]
    assert acceptance["gpu"]["device_name"] == "fixture-gpu"
    assert not (project / ".venv").exists()
    assert not (project / ".venv-paddle").exists()
    assert not (project / ".venv-plottracer").exists()

    for artifact in manifest["artifacts"].values():
        path = project / artifact["path"]
        assert path.is_file()
        assert artifact["sha256"] == _sha256(path)
    assert "project_environment_created" not in manifest["artifacts"]

    with pytest.raises(Stage20WP6ReadonlyAuditError, match="report_files_exist"):
        run_wp6_4_5_readonly_audit(project, **required)


def test_wp6_4_5_rejects_output_paths_outside_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    required = dict(
        agent_python=None,
        paddle_python=Path("/fixture/paddle/python"),
        plottracer_python=Path("/fixture/plottracer/python"),
        matcurvs_repo=Path("/fixture/matcurvs"),
        llama_source=Path("/fixture/llama-source"),
        llama_binary=Path("/fixture/llama-server"),
        llama_build_dir=None,
        paddle_cache=Path("/fixture/paddle-cache"),
        plottracer_source=Path("/fixture/plottracer-source"),
    )
    monkeypatch.setattr(
        wp6,
        "audit_lockfiles",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("path validation must happen before auditing")
        ),
    )

    with pytest.raises(Stage20WP6ReadonlyAuditError, match="output_path_outside_project"):
        run_wp6_4_5_readonly_audit(
            project,
            output_dir=tmp_path / "outside",
            markdown_path=tmp_path / "outside.md",
            **required,
        )
