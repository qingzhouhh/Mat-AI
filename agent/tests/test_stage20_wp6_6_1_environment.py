from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import pytest

import matcurvs_patch.runtime.stage20_wp6_6_1_environment as wp6
import scripts.run_stage20_wp6_6_1_environment as wp6_runner
from matcurvs_patch.runtime.stage20_wp6_environment import (
    REQUIREMENT_RELS,
    TARGET_COMBINATION_REL,
)
from matcurvs_patch.runtime.stage20_wp6_6_1_environment import (
    AUDIT_NAME,
    DEFAULT_MARKDOWN_REL,
    DEFAULT_OUTPUT_DIR_REL,
    DIFF_NAME,
    FIX_PLAN_NAME,
    ROLLBACK_PLAN_NAME,
    Stage20WP6_6_1EnvironmentError,
    run_stage20_wp6_6_1_environment,
)


ROOT = Path(__file__).resolve().parents[2]
HASH = "a" * 64


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_project(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "project"
    project.mkdir()
    for relative in REQUIREMENT_RELS:
        source = ROOT / relative
        destination = project / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    target = {
        "schema_version": "mat-ai/stage20-wp6.4-runtime-targets/v1",
        "platform": {
            "os": "Ubuntu 22.04.4 LTS",
            "machine": "x86_64",
            "glibc": "2.35",
        },
        "environments": {
            "agent_cu124": {
                "python": "3.12.4",
                "environment": ".venv",
                "lock_file": "deploy/requirements-agent-cu124.lock.txt",
            }
        },
    }
    _write_json(project / TARGET_COMBINATION_REL, target)

    lock_lines = [
        ("sse-starlette", "3.0.2"),
        ("fastapi", "0.115.14"),
        ("starlette", "0.46.2"),
        ("anyio", "4.16.0"),
        ("mcp", "2.3.0"),
        ("uvicorn", "0.56.0"),
        ("pip", "24.1"),
        ("extra-locked", "1.0.0"),
    ]
    lock_path = project / wp6.LOCK_REL
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        "".join(
            f"{name}=={version} --hash=sha256:{HASH}\n"
            for name, version in lock_lines
        ),
        encoding="utf-8",
    )

    _write_json(
        project / wp6.WP6_6_BASELINE_REL,
        {"blockers": [{"blocker_id": wp6.BLOCKER_ID}]},
    )
    _write_json(
        project / wp6.WP6_6_MAPPING_REL,
        {
            "mappings": [
                {
                    "blocker_id": wp6.BLOCKER_ID,
                    "mandatory_id": wp6.MANDATORY_ID,
                    "original_status": "blocked",
                    "normalized_status": "open",
                    "owner_work_package": "WP6.6.1",
                    "related_work_packages": ["WP6.6.2", "WP6.6.5"],
                    "affected_profile": ["chat", "full_demo", "project_models"],
                    "affected_asset": ["runtime:python", "dependency-lock:agent_cu124"],
                    "risk_level": "critical",
                    "source_blocker": {
                        "title": "Agent CUDA 环境的 sse-starlette 版本与锁文件不一致"
                    },
                    "required_authorization": {
                        "required": True,
                        "types": ["isolated_environment_creation_authorization"],
                    },
                    "acceptance_criteria": ["隔离环境中 sse-starlette==3.0.2"],
                    "evidence_required": ["environment_snapshot_before"],
                    "source_refs": ["docs/release/stage20/WP6_4_5_ENVIRONMENT_AUDIT.md"],
                }
            ]
        },
    )
    _write_json(project / wp6.WP6_5_BLOCKER_MATRIX_REL, {"blockers": []})
    _write_json(project / wp6.WP6_4_5_ACCEPTANCE_REL, {"status": "partially_verified"})
    _write_json(project / wp6.BOOTSTRAP_REL, {"placeholder": True})

    agent_dir = project / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    (agent_dir / "api.py").write_text(
        "from fastapi.responses import StreamingResponse\n"
        "MEDIA_TYPE = 'text/event-stream'\n"
        "def stream():\n    return StreamingResponse(iter(()), media_type=MEDIA_TYPE)\n",
        encoding="utf-8",
    )
    python = project / "fixture-venv/bin/python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    python.chmod(0o755)
    return project, python


def _distribution(version: str, origin: str, path: str) -> dict[str, object]:
    return {
        "version": version,
        "origin_scope": origin,
        "distribution_path": path,
    }


def _fake_probe(root: Path, python: Path, **_kwargs: object) -> dict[str, object]:
    env_site = "/fixture/local-llama/venv/lib/python3.12/site-packages"
    system_site = "/fixture/miniconda3/lib/python3.12/site-packages"
    packages = {
        "sse-starlette": _distribution(
            "3.7.1",
            "system_or_external",
            f"{system_site}/sse_starlette-3.7.1.dist-info",
        ),
        "fastapi": _distribution(
            "0.115.14",
            "environment",
            f"{env_site}/fastapi-0.115.14.dist-info",
        ),
        "starlette": _distribution(
            "0.46.2",
            "environment",
            f"{env_site}/starlette-0.46.2.dist-info",
        ),
        "anyio": _distribution(
            "4.16.0",
            "environment",
            f"{env_site}/anyio-4.16.0.dist-info",
        ),
        "mcp": _distribution(
            "2.3.0",
            "system_or_external",
            f"{system_site}/mcp-2.3.0.dist-info",
        ),
        "uvicorn": _distribution(
            "0.56.0",
            "system_or_external",
            f"{system_site}/uvicorn-0.56.0.dist-info",
        ),
        "pip": _distribution(
            "24.1",
            "environment",
            f"{env_site}/pip-24.1.dist-info",
        ),
        "extra-locked": _distribution(
            "1.0.0",
            "system_or_external",
            f"{system_site}/extra_locked-1.0.0.dist-info",
        ),
        "project-extra": _distribution(
            "1.0.0",
            "environment",
            f"{env_site}/project_extra-1.0.0.dist-info",
        ),
        "system-extra": _distribution(
            "2.0.0",
            "system_or_external",
            f"{system_site}/system_extra-2.0.0.dist-info",
        ),
    }
    focus = {
        "sse-starlette": {
            "active": {
                **packages["sse-starlette"],
                "requires": [
                    "starlette>=0.49.1",
                    "anyio>=4.7.0",
                    "uvicorn>=0.34.0; extra == 'examples'",
                ],
                "requires_python": ">=3.11",
            },
            "occurrences": [packages["sse-starlette"]],
            "module": {
                "name": "sse_starlette",
                "imported": True,
                "path": f"{system_site}/sse_starlette/__init__.py",
                "version": "3.7.1",
                "error_type": None,
            },
        },
        "fastapi": {
            "active": {
                **packages["fastapi"],
                "requires": ["starlette<0.47.0,>=0.40.0"],
                "requires_python": ">=3.8",
            },
            "occurrences": [packages["fastapi"]],
            "module": {
                "name": "fastapi",
                "imported": True,
                "path": f"{env_site}/fastapi/__init__.py",
                "version": "0.115.14",
                "error_type": None,
            },
        },
        "starlette": {
            "active": {
                **packages["starlette"],
                "requires": ["anyio<5,>=3.6.2"],
                "requires_python": ">=3.9",
            },
            "occurrences": [
                packages["starlette"],
                _distribution(
                    "1.10.0",
                    "system_or_external",
                    f"{system_site}/starlette-1.10.0.dist-info",
                ),
            ],
            "module": {
                "name": "starlette",
                "imported": True,
                "path": f"{env_site}/starlette/__init__.py",
                "version": "0.46.2",
                "error_type": None,
            },
        },
        "anyio": {
            "active": {
                **packages["anyio"],
                "requires": ["idna>=2.8"],
                "requires_python": ">=3.10",
            },
            "occurrences": [
                packages["anyio"],
                _distribution(
                    "4.16.0",
                    "system_or_external",
                    f"{system_site}/anyio-4.16.0.dist-info",
                ),
            ],
            "module": {
                "name": "anyio",
                "imported": True,
                "path": f"{env_site}/anyio/__init__.py",
                "version": None,
                "error_type": None,
            },
        },
        "mcp": {
            "active": {
                **packages["mcp"],
                "requires": [
                    "sse-starlette>=3.0.0",
                    "starlette>=0.27",
                    "anyio>=4.9",
                    "uvicorn>=0.31.1",
                ],
                "requires_python": ">=3.10",
            },
            "occurrences": [packages["mcp"]],
            "module": {
                "name": "mcp",
                "imported": True,
                "path": f"{system_site}/mcp/__init__.py",
                "version": None,
                "error_type": None,
            },
        },
        "uvicorn": {
            "active": {
                **packages["uvicorn"],
                "requires": ["click>=7.0"],
                "requires_python": ">=3.11",
            },
            "occurrences": [packages["uvicorn"]],
            "module": {
                "name": "uvicorn",
                "imported": True,
                "path": f"{system_site}/uvicorn/__init__.py",
                "version": "0.56.0",
                "error_type": None,
            },
        },
    }
    pyvenv_text = (
        "home = /fixture/miniconda3/bin\n"
        "include-system-site-packages = true\n"
        "version = 3.12.4\n"
    )
    return {
        "probe_ok": True,
        "executable": python.as_posix(),
        "executable_resolved": "/fixture/miniconda3/bin/python3.12",
        "interpreter_path": python.as_posix(),
        "interpreter_resolved_path": "/fixture/miniconda3/bin/python3.12",
        "python_version": "3.12.4",
        "python_implementation": "CPython",
        "cwd": root.as_posix(),
        "sys_prefix": "/fixture/local-llama/venv",
        "sys_base_prefix": "/fixture/miniconda3",
        "is_virtual_environment": True,
        "pyvenv_cfg": {
            "path": "/fixture/local-llama/venv/pyvenv.cfg",
            "exists": True,
            "sha256": "b" * 64,
            "content": pyvenv_text,
            "values": {
                "home": "/fixture/miniconda3/bin",
                "include-system-site-packages": "true",
                "version": "3.12.4",
            },
        },
        "sys_path": [
            "",
            f"{env_site}",
            f"{system_site}",
        ],
        "site_packages": [env_site, system_site],
        "user_site_enabled": True,
        "user_site": "/fixture/user-site",
        "no_user_site_flag": False,
        "platform": {
            "system": "Linux",
            "release": "fixture",
            "machine": "x86_64",
            "os_pretty_name": "Ubuntu 22.04.4 LTS",
            "glibc_version": "2.35",
        },
        "packages": packages,
        "package_count": len(packages),
        "distribution_occurrence_count": len(packages) + 2,
        "duplicate_distributions": {
            "starlette": focus["starlette"]["occurrences"],
            "anyio": focus["anyio"]["occurrences"],
        },
        "focus": focus,
    }


def _patch_environment(
    monkeypatch: pytest.MonkeyPatch,
    project: Path,
    python: Path,
) -> list[list[str]]:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        wp6,
        "probe_agent_environment",
        lambda root, interpreter, **_kwargs: _fake_probe(root, Path(interpreter)),
    )

    def fake_pip(
        root: Path,
        interpreter: str | Path,
        args: list[str] | tuple[str, ...],
        **_kwargs: object,
    ) -> dict[str, object]:
        del root, interpreter
        call = list(args)
        calls.append(call)
        if call and call[0] == "show":
            return {
                "command": ["python", "-m", "pip", *call],
                "returncode": 0,
                "stdout": "Name: sse-starlette\nVersion: 3.7.1",
                "stderr": "",
                "error": None,
            }
        if call and call[0] == "check":
            return {
                "command": ["python", "-m", "pip", *call],
                "returncode": 1,
                "stdout": (
                    "sse-starlette 3.7.1 has requirement starlette>=0.49.1, "
                    "but you have starlette 0.46.2."
                ),
                "stderr": "",
                "error": None,
            }
        return {
            "command": ["python", "-m", "pip", *call],
            "returncode": 0,
            "stdout": "",
            "stderr": "",
            "error": None,
        }

    monkeypatch.setattr(wp6, "_run_pip_command", fake_pip)

    services = {
        "proc_scan_available": True,
        "error": None,
        "services": [
            {
                "pid": 101,
                "ppid": 1,
                "category": "agent_api",
                "service_name": "agent_api:8090",
                "sanitized_command": [python.as_posix(), "-m", "uvicorn", "agent.api:app"],
                "launch_interpreter": python.as_posix(),
                "launch_interpreter_resolved": "/fixture/miniconda3/bin/python3.12",
                "executable_path": "/fixture/miniconda3/bin/python3.12",
                "cwd": project.as_posix(),
                "uses_observed_environment": True,
                "matches_project_root": True,
            },
            {
                "pid": 102,
                "ppid": 1,
                "category": "agent_api",
                "service_name": "agent_api:8091",
                "sanitized_command": [python.as_posix(), "-m", "uvicorn", "agent.api:app"],
                "launch_interpreter": python.as_posix(),
                "launch_interpreter_resolved": "/fixture/miniconda3/bin/python3.12",
                "executable_path": "/fixture/miniconda3/bin/python3.12",
                "cwd": project.as_posix(),
                "uses_observed_environment": True,
                "matches_project_root": True,
            },
            {
                "pid": 103,
                "ppid": 1,
                "category": "agent_worker",
                "service_name": "agent_worker",
                "sanitized_command": [python.as_posix(), "-m", "agent.agent_service"],
                "launch_interpreter": python.as_posix(),
                "launch_interpreter_resolved": "/fixture/miniconda3/bin/python3.12",
                "executable_path": "/fixture/miniconda3/bin/python3.12",
                "cwd": project.as_posix(),
                "uses_observed_environment": True,
                "matches_project_root": True,
            },
            {
                "pid": 104,
                "ppid": 1,
                "category": "mcp_server",
                "service_name": "literature",
                "sanitized_command": [python.as_posix(), "scripts/run_mcp_http.py"],
                "launch_interpreter": python.as_posix(),
                "launch_interpreter_resolved": "/fixture/miniconda3/bin/python3.12",
                "executable_path": "/fixture/miniconda3/bin/python3.12",
                "cwd": project.as_posix(),
                "uses_observed_environment": True,
                "matches_project_root": True,
            },
        ],
        "summary": {
            "total": 4,
            "by_category": {
                "agent_api": 2,
                "agent_worker": 1,
                "mcp_server": 1,
            },
            "uses_observed_environment": 4,
            "all_matched_services_use_observed_environment": True,
            "affected_categories": ["agent_api", "agent_worker", "mcp_server"],
        },
    }
    monkeypatch.setattr(
        wp6,
        "scan_runtime_services",
        lambda *_args, **_kwargs: services,
    )
    return calls


def test_wp6_6_1_audits_deviation_and_never_claims_fixed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, python = _fixture_project(tmp_path)
    mapping_path = project / wp6.WP6_6_MAPPING_REL
    mapping_before = _sha256(mapping_path)
    calls = _patch_environment(monkeypatch, project, python)

    report = run_stage20_wp6_6_1_environment(
        project,
        agent_python=python,
    )

    assert calls == [["show", *wp6.FOCUS_PACKAGES], ["check"]]
    assert report["ok"] is True
    assert report["status"] == "audit_complete_environment_deviation_confirmed"
    assert report["wp6_6_1_audit_complete"] is True
    assert report["wp6_6_1_remediation_complete"] is False
    assert report["verified_resolved"] is False
    assert report["release_ready"] is False
    assert report["blocker_id"] == wp6.BLOCKER_ID
    assert report["blocker_status"] == "open"
    assert report["failed_audit_checks"] == []
    assert report["observed_versions"]["sse_starlette"] == "3.7.1"
    assert report["observed_versions"]["starlette"] == "0.46.2"

    artifact_paths = report["artifact_paths"]
    expected_paths = {
        "environment_audit": (DEFAULT_OUTPUT_DIR_REL / AUDIT_NAME).as_posix(),
        "dependency_diff": (DEFAULT_OUTPUT_DIR_REL / DIFF_NAME).as_posix(),
        "fix_plan": (DEFAULT_OUTPUT_DIR_REL / FIX_PLAN_NAME).as_posix(),
        "rollback_plan": (DEFAULT_OUTPUT_DIR_REL / ROLLBACK_PLAN_NAME).as_posix(),
        "markdown_report": DEFAULT_MARKDOWN_REL.as_posix(),
    }
    assert artifact_paths == expected_paths
    for label, relative in artifact_paths.items():
        path = project / relative
        assert path.is_file()
        assert report["artifact_sha256"][relative] == _sha256(path)

    audit = json.loads((project / artifact_paths["environment_audit"]).read_text())
    diff = json.loads((project / artifact_paths["dependency_diff"]).read_text())
    fix_plan = json.loads((project / artifact_paths["fix_plan"]).read_text())
    rollback = json.loads((project / artifact_paths["rollback_plan"]).read_text())
    markdown = (project / artifact_paths["markdown_report"]).read_text()

    assert audit["status"] == "audit_complete_environment_deviation_confirmed"
    assert audit["blocker"]["blocker_id"] == wp6.BLOCKER_ID
    assert audit["blocker"]["current_status"] == "open"
    assert audit["original_environment_modified"] is False
    assert all(value is False for value in audit["read_only_boundaries"].values())
    assert audit["environment"]["include_system_site_packages"] is True
    assert audit["environment"]["user_site_enabled"] is True
    assert audit["environment"]["environment_outside_project"] is True
    assert audit["environment"]["pyvenv_cfg"]["sha256"] == "b" * 64
    assert [item["scope"] for item in audit["environment"]["sys_path"]] == [
        "project_cwd",
        "environment",
        "base_python",
    ]

    sse = audit["sse_starlette"]
    assert sse["expected_version"] == "3.0.2"
    assert sse["actual_version"] == "3.7.1"
    assert sse["expected_hashes"] == [f"sha256:{HASH}"]
    assert sse["origin_scope"] == "system_or_external"
    assert sse["dependency_role"] == "transitive"
    assert sse["required_by"] == ["mcp"]
    assert sse["mismatch_confirmed"] is True
    assert sse["expected_environment_local_copy"] is False
    assert sse["system_distribution_exposed"] is True
    assert "system-site-packages" in sse["root_cause"]

    summary = diff["summary"]
    assert summary["lock_package_count"] == 8
    assert summary["visible_active_package_count"] == 10
    assert summary["matched_lock_package_count"] == 7
    assert summary["missing_lock_package_count"] == 0
    assert summary["version_mismatch_count"] == 1
    assert summary["runtime_affecting_difference_count"] == 1
    assert summary["lock_packages_provided_by_environment"] == 4
    assert summary["lock_packages_provided_by_system_or_external"] == 4
    assert summary["extra_package_count"] == 2
    assert summary["extra_packages_by_origin"] == {
        "environment": 1,
        "system_or_external": 1,
    }
    assert summary["system_environment_extras_counted_in_project_closure"] is False
    assert summary["runtime_closure_matches_lock"] is False
    assert len(diff["runtime_differences"]) == 1
    sse_diff = diff["runtime_differences"][0]
    assert sse_diff["package"] == "sse-starlette"
    assert sse_diff["expected_version"] == "3.0.2"
    assert sse_diff["actual_version"] == "3.7.1"
    assert sse_diff["actual_path"].endswith("sse_starlette-3.7.1.dist-info")
    assert sse_diff["category"] == "version_mismatch"
    assert sse_diff["affects_runtime_closure"] is True
    assert sse_diff["dependency_role"] == "transitive"
    assert sse_diff["required_by"] == ["mcp"]
    assert sse_diff["module_imported"] is True
    assert "starlette>=0.49.1" in sse_diff["impact"]
    assert sse_diff["recommendation"]
    extra_categories = {
        item["package"]: item["category"] for item in diff["extra_packages"]
    }
    assert extra_categories == {
        "project-extra": "unexpected_environment_extra",
        "system-extra": "external_environment_extra",
    }
    assert all(
        item["counts_toward_project_lock_closure"] is False
        for item in diff["extra_packages"]
    )

    compatibility = audit["compatibility"]
    assert compatibility["pip_check"]["returncode"] == 1
    assert compatibility["pip_check"]["passed"] is False
    assert compatibility["all_focus_imports_succeeded"] is True
    assert compatibility["pip_check_matches_detected_conflicts"] is True
    unsatisfied = compatibility["unsatisfied_constraints"]
    assert len(unsatisfied) == 1
    assert unsatisfied[0]["parent"] == "sse-starlette"
    assert unsatisfied[0]["child"] == "starlette"
    assert unsatisfied[0]["specifier"] == ">=0.49.1"
    assert unsatisfied[0]["satisfied"] is False
    fastapi_constraint = next(
        item
        for item in compatibility["declared_constraints"]
        if item["parent"] == "fastapi" and item["child"] == "starlette"
    )
    assert fastapi_constraint["satisfied"] is True
    mcp_constraint = next(
        item
        for item in compatibility["declared_constraints"]
        if item["parent"] == "mcp" and item["child"] == "sse-starlette"
    )
    assert mcp_constraint["satisfied"] is True

    assert audit["project_usage"]["direct_sse_starlette_import_count"] == 0
    assert audit["project_usage"]["agent_api"]["uses_streaming_response"] is True
    assert audit["project_usage"]["agent_api"]["uses_text_event_stream"] is True
    assert audit["running_services"]["summary"]["total"] == 4
    assert audit["running_services"]["summary"]["uses_observed_environment"] == 4
    assert audit["service_summary"]["by_category"] == {
        "agent_api": 2,
        "agent_worker": 1,
        "mcp_server": 1,
    }

    assert fix_plan["status"] == "proposed_awaiting_authorization"
    assert fix_plan["recommended_approach"]["id"] == "isolated_agent_cu124_environment"
    assert (
        fix_plan["recommended_approach"]["mutates_current_shared_environment"]
        is False
    )
    assert fix_plan["authorization"]["mutation_authorized_by_this_plan"] is False
    sse_change = next(
        item
        for item in fix_plan["expected_before_after"]
        if item["package"] == "sse-starlette"
    )
    assert sse_change["before_version"] == "3.7.1"
    assert sse_change["target_version"] == "3.0.2"
    assert sse_change["version_changes"] is True
    assert fix_plan["service_interruption_risk"]["shared_environment_in_place_change_allowed"] is False
    assert fix_plan["service_interruption_risk"]["current_services_using_shared_environment"] == 4

    assert rollback["current_environment_modified"] is False
    assert rollback["rollback_executed"] is False
    assert rollback["status"] == "no_change_to_rollback_current_run"
    assert any("共享 Agent CUDA 环境" in item for item in rollback["not_allowed"])

    assert "WP6_5-BLK-011" in markdown
    assert "3.7.1" in markdown
    assert "3.0.2" in markdown
    assert "pip check" in markdown
    assert "wp6_6_2" in markdown.lower()
    assert "wp6_6_1_remediation_complete=false" in markdown
    for relative in (
        (DEFAULT_OUTPUT_DIR_REL / AUDIT_NAME).as_posix(),
        (DEFAULT_OUTPUT_DIR_REL / DIFF_NAME).as_posix(),
        (DEFAULT_OUTPUT_DIR_REL / FIX_PLAN_NAME).as_posix(),
        (DEFAULT_OUTPUT_DIR_REL / ROLLBACK_PLAN_NAME).as_posix(),
    ):
        assert report["artifact_sha256"][relative] in markdown

    assert _sha256(mapping_path) == mapping_before


def test_wp6_6_1_requires_overwrite_and_refuses_input_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project, python = _fixture_project(tmp_path)
    _patch_environment(monkeypatch, project, python)
    run_stage20_wp6_6_1_environment(project, agent_python=python)

    with pytest.raises(Stage20WP6_6_1EnvironmentError, match="report_files_exist"):
        run_stage20_wp6_6_1_environment(project, agent_python=python)

    mapping_path = project / wp6.WP6_6_MAPPING_REL
    original = _sha256(mapping_path)
    with pytest.raises(
        Stage20WP6_6_1EnvironmentError,
        match="output_path_collides_with_input",
    ):
        run_stage20_wp6_6_1_environment(
            project,
            agent_python=python,
            markdown_path=wp6.WP6_6_MAPPING_REL,
            overwrite=True,
        )
    assert _sha256(mapping_path) == original

    report = run_stage20_wp6_6_1_environment(
        project,
        agent_python=python,
        overwrite=True,
    )
    assert report["wp6_6_1_audit_complete"] is True


def test_wp6_6_1_scan_runtime_services_reads_proc_and_redacts_tokens(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    observed_python = tmp_path / "venv/bin/python"
    observed_python.parent.mkdir(parents=True)
    observed_python.write_text("#!/bin/sh\n", encoding="utf-8")
    proc = tmp_path / "proc"
    api = proc / "123"
    api.mkdir(parents=True)
    (api / "cmdline").write_bytes(
        (
            str(observed_python)
            + "\0-m\0uvicorn\0agent.api:app\0--port\08090\0"
            "--host\0https://example.test/x?token=secret\0"
            "--api-key\0very-secret\0"
        ).encode()
    )
    (api / "cwd").symlink_to(project)
    (api / "exe").symlink_to("/fixture/miniconda3/bin/python3.12")

    mcp = proc / "124"
    mcp.mkdir()
    (mcp / "cmdline").write_bytes(
        (
            str(observed_python)
            + "\0scripts/run_mcp_http.py\0--server\0literature\0--port\08106\0"
        ).encode()
    )
    (mcp / "cwd").symlink_to(project)
    (mcp / "exe").symlink_to("/fixture/miniconda3/bin/python3.12")

    wrapper = proc / "125"
    wrapper.mkdir()
    (wrapper / "cmdline").write_bytes(b"/bin/sh\0-c\0python scripts/run_mcp_http.py\0")

    report = wp6.scan_runtime_services(
        project,
        observed_python,
        proc_root=proc,
    )

    assert report["proc_scan_available"] is True
    assert report["error"] is None
    assert report["summary"]["total"] == 2
    assert report["summary"]["by_category"] == {
        "agent_api": 1,
        "mcp_server": 1,
    }
    assert report["summary"]["uses_observed_environment"] == 2
    api_record = next(
        item for item in report["services"] if item["category"] == "agent_api"
    )
    assert api_record["service_name"] == "agent_api:8090"
    assert api_record["uses_observed_environment"] is True
    assert api_record["cwd"] == project.as_posix()
    assert any(
        "token=%3Credacted%3E" in item
        for item in api_record["sanitized_command"]
    )
    assert "<redacted>" in api_record["sanitized_command"]
    assert not any("very-secret" in item for item in api_record["sanitized_command"])
    mcp_record = next(
        item for item in report["services"] if item["category"] == "mcp_server"
    )
    assert mcp_record["service_name"] == "literature"


def test_wp6_6_1_cli_preserves_virtualenv_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_python = tmp_path / "base/bin/python"
    base_python.parent.mkdir(parents=True)
    base_python.write_text("#!/bin/sh\n", encoding="utf-8")
    base_python.chmod(0o755)
    virtualenv_python = tmp_path / "venv/bin/python"
    virtualenv_python.parent.mkdir(parents=True)
    virtualenv_python.symlink_to(base_python)

    observed: dict[str, object] = {}

    def fake_run(
        root: Path,
        *,
        agent_python: Path,
        **_kwargs: object,
    ) -> dict[str, object]:
        observed["root"] = root
        observed["agent_python"] = agent_python
        return {
            "ok": True,
            "status": "audit_complete_environment_deviation_confirmed",
            "wp6_6_1_audit_complete": True,
            "wp6_6_1_remediation_complete": False,
            "verified_resolved": False,
            "release_ready": False,
            "failed_audit_checks": [],
            "artifact_paths": {},
            "artifact_sha256": {},
        }

    monkeypatch.setattr(wp6_runner, "run_stage20_wp6_6_1_environment", fake_run)

    exit_code = wp6_runner.main(
        [
            "--root",
            str(tmp_path),
            "--agent-python",
            str(virtualenv_python),
            "--json",
        ]
    )

    assert exit_code == 0
    assert observed["root"] == tmp_path.resolve()
    passed_python = observed["agent_python"]
    assert isinstance(passed_python, Path)
    assert passed_python == virtualenv_python
    assert passed_python.is_symlink()


def test_wp6_6_1_project_scan_detects_direct_import_when_present(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    (project / "agent").mkdir(parents=True)
    (project / "mcp_servers").mkdir(parents=True)
    (project / "agent/api.py").write_text(
        "from fastapi.responses import StreamingResponse\n"
        "MEDIA = 'text/event-stream'\n",
        encoding="utf-8",
    )
    (project / "mcp_servers/server.py").write_text(
        "from sse_starlette.sse import EventSourceResponse\n",
        encoding="utf-8",
    )

    report = wp6._scan_project_sse_usage(project)

    assert report["direct_sse_starlette_import_count"] == 1
    assert report["direct_sse_starlette_imports"][0]["path"] == "mcp_servers/server.py"
    assert report["agent_api"]["uses_streaming_response"] is True
    assert report["agent_api"]["uses_text_event_stream"] is True
    assert report["agent_api"]["imports_sse_starlette"] is False

