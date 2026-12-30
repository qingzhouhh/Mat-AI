from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from matcurvs_patch.runtime import stage20_wp6_release_governance as wp6_5


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_SOURCE = ROOT / "deploy/model_assets.manifest.json"

MISSING_MODEL_IDS = {
    "rag-qwen3-embedding-0-6b",
    "rag-bge-reranker-v2-m3",
    "official-matcurvs-foreground",
    "official-matcurvs-subfigure",
}
MISSING_MODEL_ASSET_IDS = {f"model:{item}" for item in MISSING_MODEL_IDS}
RAG_MODEL_IDS = {
    "rag-qwen3-embedding-0-6b",
    "rag-bge-reranker-v2-m3",
}
DIRECTORY_MODEL_IDS = {
    "vision-qwen3-vl-4b",
    "vision-qwen2-5-vl-7b",
}
MANDATORY_IDS = {
    "sse_starlette_version_mismatch",
    "clean_rebuild_not_verified",
    "gpu_integrity_not_verified",
    "independent_human_holdout_missing",
    "formal_release_manifest_missing",
    "verified_rollback_missing",
    "data_production_authorization_incomplete",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fake_component_report(paths: dict[str, Path]) -> dict[str, object]:
    weights = []
    for name in (
        "PP-OCRv5_server_det",
        "PP-OCRv5_server_rec",
        "PP-LCNet_x1_0_textline_ori",
    ):
        weight = paths["paddle_cache"] / "official_models" / name / "inference.pdiparams"
        _write_text(weight, f"ocr:{name}\n")
        weights.append(
            {
                "model": name,
                "role": "recognized fixture weight",
                "weight_path": weight.as_posix(),
                "weight_sha256": _sha256_file(weight),
                "weight_size_bytes": weight.stat().st_size,
            }
        )
    rapidocr_root = paths["plottracer_python"].parent.parent / "lib/python3.12/site-packages/rapidocr"
    config = rapidocr_root / "models/models.yaml"
    _write_text(config, "fixture: true\n")
    return {
        "ok": True,
        "components": {
            "matcurvs_matdeplot": {
                "git": {"head": "a" * 40, "worktree_clean": False},
                "expected_commit": "a" * 40,
                "pinning_checks": {"training_and_local_data_excluded": True},
                "runtime_source_materialization": {"ok": True},
            },
            "paddleocr": {
                "version": "3.8.0",
                "weights": weights,
            },
            "plottracer": {
                "version": "0.2.0",
                "source_commit": "b" * 40,
                "source_repository": "https://example.invalid/plottracer",
                "source_snapshot": {
                    "git_metadata_present": False,
                    "tree": {
                        "sha256": "c" * 64,
                        "file_count": 2,
                        "total_bytes": 12,
                    },
                },
                "rapidocr_artifacts": [
                    {
                        "kind": "config",
                        "name": "models/models.yaml",
                        "size_bytes": config.stat().st_size,
                        "sha256": _sha256_file(config),
                    }
                ],
                "packages": {"rapidocr": "3.9.2"},
            },
            "llama_server": {
                "ok": True,
                "version_probe": {"version": "1.1.1-dev", "build": 13150},
                "source": {"head": "d" * 40},
                "build_options_sha256": "e" * 64,
                "shared_libraries": [
                    {
                        "resolved_name": "libfixture.so",
                        "size_bytes": 18,
                        "sha256": "f" * 64,
                        "soname": "libfixture.so",
                        "scope": "build",
                    }
                ],
                "system_dependencies": [],
            },
        },
    }


def _create_fixture(tmp_path: Path) -> dict[str, object]:
    project = tmp_path / "project"
    project.mkdir()
    external = tmp_path / "external"
    external.mkdir()

    manifest = json.loads(MANIFEST_SOURCE.read_text(encoding="utf-8"))
    _write_json(project / "deploy/model_assets.manifest.json", manifest)
    _write_text(project / "LICENSE", "Apache License 2.0\n")
    _write_text(project / "THIRD_PARTY_NOTICES.md", "Partial fixture notices.\n")

    external_axis = external / "models/axisLine.pt"
    _write_text(external_axis, "external-axis-weight\n")
    for raw in manifest.get("assets") or []:
        model_id = str(raw.get("id") or "")
        if model_id in RAG_MODEL_IDS:
            continue
        declared_path = str((raw.get("paths") or [""])[0])
        target = project / declared_path
        if model_id == "matcurvs-axis-yolo":
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(external_axis)
        elif model_id in DIRECTORY_MODEL_IDS:
            target.mkdir(parents=True, exist_ok=True)
            _write_text(target / "README.md", "License: Apache-2.0\n")
            _write_text(target / "config.json", "{}\n")
        else:
            _write_text(target, f"fixture-weight:{model_id}\n")

    matcurvs_repo = external / "matcurvs"
    _write_text(matcurvs_repo / "LICENSE", "MIT License\n")
    _write_text(matcurvs_repo / "runtime.py", "RUNTIME = 1\n")
    _write_text(matcurvs_repo / ".git/HEAD", "ref: refs/heads/main\n")
    _write_text(matcurvs_repo / "datasets/local.csv", "x,y\n1,2\n")
    _write_text(matcurvs_repo / "training/foreground/train.py", "TRAIN = 1\n")

    plottracer_source = external / "plottracer-source"
    _write_text(plottracer_source / "LICENSE", "LGPL-3.0\n")
    _write_text(plottracer_source / "COPYING", "GPL-3.0\n")
    llama_source = external / "llama-source"
    _write_text(llama_source / "LICENSE", "MIT License\n")
    llama_binary = external / "llama-build/bin/llama-server"
    _write_text(llama_binary, "fixture-llama-server\n")
    _write_text(llama_binary.parent / "libfixture.so", "fixture-shared-lib\n")
    llama_build = external / "llama-build"
    _write_text(llama_build / "CMakeCache.txt", "CMAKE_BUILD_TYPE:STRING=Release\n")

    paddle_env = external / "paddle-env"
    paddle_python = paddle_env / "bin/python"
    _write_text(paddle_python, "fixture-python\n")
    _write_text(
        paddle_env / "lib/python3.12/site-packages/paddleocr-3.8.0.dist-info/METADATA",
        "Name: paddleocr\nVersion: 3.8.0\nLicense: Apache-2.0\n",
    )
    plottracer_env = external / "plottracer-env"
    plottracer_python = plottracer_env / "bin/python"
    _write_text(plottracer_python, "fixture-python\n")
    _write_text(
        plottracer_env / "lib/python3.12/site-packages/plottracer-0.2.0.dist-info/METADATA",
        "Name: plottracer\nVersion: 0.2.0\nLicense: LGPL-3.0-or-later\n",
    )
    _write_text(
        plottracer_env / "lib/python3.12/site-packages/rapidocr-3.9.2.dist-info/METADATA",
        "Name: rapidocr\nVersion: 3.9.2\nLicense: Apache-2.0\n",
    )
    paddle_cache = external / "paddle-cache"
    paddle_cache.mkdir()

    paths = {
        "project": project,
        "external": external,
        "external_axis": external_axis,
        "matcurvs_repo": matcurvs_repo,
        "plottracer_source": plottracer_source,
        "llama_source": llama_source,
        "llama_binary": llama_binary,
        "llama_build": llama_build,
        "paddle_python": paddle_python,
        "plottracer_python": plottracer_python,
        "paddle_cache": paddle_cache,
    }
    component_report = _fake_component_report(paths)

    data_sources = {
        "schema_version": "mat-ai/stage20-data-access-matrix/v1",
        "sources": [
            {
                "dataset_id": dataset_id,
                "dataset_name": dataset_id.replace("_", " ").title(),
                "highest_approved_level": "local_only",
                "license": {
                    "license_status": "recognized",
                    "review_status": "pending_review",
                    "license_verified": False,
                    "summary": "fixture terms",
                },
                "usage_rights": {
                    "training_allowed": "pending_review",
                    "redistribution": "pending_review",
                    "download_allowed": "allowed_with_conditions",
                },
                "pending_rights_components": ["paper_images"],
                "evidence_sources": {"input_files": []},
            }
            for dataset_id in ("materials_project", "jarvis", "starrydata2")
        ],
    }
    _write_json(project / "docs/release/stage20/data_source_access_matrix.json", data_sources)
    _write_json(
        project / "docs/release/stage20/release_candidate_inventory.json",
        {
            "candidate_id": "candidate-fixture",
            "candidate_digest": "1" * 64,
            "assets": [],
        },
    )
    _write_json(
        project / "docs/release/stage20/wp6_model_dependencies/wp6_1_model_asset_audit.json",
        {"status": "accepted"},
    )
    _write_json(
        project / "docs/release/stage20/wp6_model_dependencies/wp6_3_license_review_matrix.json",
        {"status": "blocked", "subjects": []},
    )
    _write_json(
        project / "docs/release/stage20/wp6_model_dependencies/wp6_3_release_admission_policy.json",
        {"profiles": []},
    )
    _write_json(
        project / "docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json",
        {
            "status": "partially_verified",
            "wp6_4_complete": False,
            "clean_rebuild_verified": False,
            "gpu_integrity_reverified": False,
            "release_ready": False,
        },
    )
    _write_json(
        project / "docs/release/stage20/wp6_model_dependencies/wp6_4_5_environment_inventory_round1.json",
        {
            "environments": {
                "agent_cu124": {
                    "available": True,
                    "interpreter_path": str(paddle_python),
                    "python_version": "3.12.4",
                }
            }
        },
    )
    _write_json(
        project / "docs/release/stage20/wp6_model_dependencies/wp6_4_5_asset_integrity.json",
        {"status": "partially_verified"},
    )
    _write_json(
        project / "docs/release/stage20/wp6_model_dependencies/wp6_4_5_lockfile_audit.json",
        {"locks": {}},
    )
    _write_json(
        project / "data/reports/stage8/live_model_acceptance.json",
        {"status": "accepted", "all_inference_ok": True, "models": []},
    )
    for relative, payload in {
        "data/reports/stage7/stage7_acceptance.json": {"status": "accepted", "trace_id": "trace-7"},
        "data/reports/stage8/stage8_acceptance.json": {"status": "accepted", "trace_id": "trace-8"},
        "data/reports/stage10/stage10_material_model_acceptance.json": {"status": "accepted"},
        "data/reports/stage18/stage18_acceptance.json": {"status": "accepted"},
        "data/reports/stage19/stage19_acceptance.json": {"status": "blocked"},
        "data/reports/stage19/stage19_model_extension_audit.json": {"status": "blocked"},
        "docs/release/stage20/stage20_git_change_inventory.json": {"status": "recorded"},
        "docs/release/stage20/wp6_model_dependencies/wp6_final_acceptance.json": {
            "status": "blocked",
            "tests": {"passed": 1},
            "security_checks": {"passed": 1},
        },
    }.items():
        _write_json(project / relative, payload)

    return {
        "project": project,
        "paths": paths,
        "component_report": component_report,
    }


@pytest.fixture
def wp6_5_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    fixture = _create_fixture(tmp_path)
    component_report = fixture["component_report"]

    def fake_components(_root: Path, **_kwargs: object) -> dict[str, object]:
        return component_report  # type: ignore[return-value]

    monkeypatch.setattr(wp6_5, "audit_wp6_4_components", fake_components)
    monkeypatch.setattr(
        wp6_5,
        "_git_state",
        lambda _root: {
            "available": True,
            "head": "9" * 40,
            "branch": "main",
            "worktree_clean": False,
            "status_entry_count": 2,
            "status_sha256": "8" * 64,
            "captured_before_wp6_5_reports_written": True,
        },
    )
    return fixture


def _run(fixture: dict[str, object], *, overwrite: bool = True) -> dict[str, object]:
    project = fixture["project"]
    paths = fixture["paths"]
    assert isinstance(project, Path)
    assert isinstance(paths, dict)
    return wp6_5.run_stage20_wp6_release_governance(
        project,
        matcurvs_repo=paths["matcurvs_repo"],
        llama_source=paths["llama_source"],
        llama_binary=paths["llama_binary"],
        llama_build_dir=paths["llama_build"],
        paddle_python=paths["paddle_python"],
        plottracer_python=paths["plottracer_python"],
        paddle_cache=paths["paddle_cache"],
        plottracer_source=paths["plottracer_source"],
        overwrite=overwrite,
    )


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_self_digest(payload: dict[str, object], field: str) -> None:
    recorded = payload[field]
    unsigned = dict(payload)
    unsigned.pop(field)
    expected = hashlib.sha256(
        json.dumps(
            unsigned,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert recorded == expected


def test_wp6_5_generates_bound_asset_governance_without_release_approval(
    wp6_5_fixture: dict[str, object],
) -> None:
    project = wp6_5_fixture["project"]
    paths = wp6_5_fixture["paths"]
    assert isinstance(project, Path)
    assert isinstance(paths, dict)
    tracked = [
        project / "deploy/model_assets.manifest.json",
        project / "docs/release/stage20/release_candidate_inventory.json",
        project / "docs/release/stage20/data_source_access_matrix.json",
        project / "LICENSE",
        paths["external_axis"],
        paths["matcurvs_repo"] / "runtime.py",
        paths["llama_binary"],
        paths["paddle_python"],
    ]
    before = {item.as_posix(): _sha256_file(item) for item in tracked}

    report = _run(wp6_5_fixture)

    assert report["status"] == "blocked"
    assert report["ok"] is True
    assert report["audit_completed"] is True
    assert report["wp6_5_audit_complete"] is True
    assert report["release_ready"] is False
    assert report["release_manifest"] is False
    assert report["formal_release_manifest_created"] is False
    assert report["wp7_started"] is False
    assert report["failed_checks"] == []

    summary = report["summary"]
    assert summary["asset_ids_unique"] is True
    assert summary["required_fields_complete"] is True
    assert summary["existing_asset_fingerprint_complete"] is True
    assert summary["missing_assets_marked_missing"] is True
    assert summary["model_asset_count"] == 18
    assert summary["existing_model_asset_count"] == 14
    assert summary["missing_model_asset_count"] == 4
    assert summary["release_eligible_count"] == 0
    assert summary["profile_admitted_count"] == 0

    inventory = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.INVENTORY_NAME
    )
    _assert_self_digest(inventory, "inventory_digest")
    assets = {item["asset_id"]: item for item in inventory["assets"]}
    assert len(assets) == len(inventory["assets"])
    model_assets = {
        asset_id: item
        for asset_id, item in assets.items()
        if item["asset_type"] == "model"
    }
    assert len(model_assets) == 18
    assert all(item["release_eligible"] is False for item in model_assets.values())
    for asset_id in MISSING_MODEL_ASSET_IDS:
        assert model_assets[asset_id]["fingerprint_status"] == "missing"
        assert model_assets[asset_id]["release_eligibility"] == "missing"
    paddle_models = [
        item for asset_id, item in model_assets.items() if asset_id.startswith("model:paddleocr-")
    ]
    assert len(paddle_models) == 3
    assert all(item["fingerprint_status"] == "verified" for item in paddle_models)
    assert all(item["manifest_registered"] is False for item in paddle_models)

    binding = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.BINDING_NAME
    )
    _assert_self_digest(binding, "binding_digest")
    assert binding["model_binding_count"] == 18
    axis_binding = next(
        item
        for item in binding["model_bindings"]
        if item["asset_id"] == "model:matcurvs-axis-yolo"
    )
    assert axis_binding["symlink_components"] == ["models/axisLine.pt"]
    assert axis_binding["resolved_path"] == paths["external_axis"].as_posix()
    assert axis_binding["content_sha256"] == _sha256_file(paths["external_axis"])
    assert axis_binding["runtime_dependency_verified"] is False
    assert axis_binding["release_binding"] is False

    license_matrix = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.LICENSE_NAME
    )
    _assert_self_digest(license_matrix, "matrix_digest")
    assert license_matrix["policy"]["fail_closed"] is True
    assert license_matrix["summary"]["model_asset_subject_count"] == 18
    assert license_matrix["summary"]["approved_for_release_count"] == 0
    assert license_matrix["summary"]["release_eligible_count"] == 0
    assert all(item["release_eligible"] is False for item in license_matrix["subjects"])
    chat_license = next(
        item for item in license_matrix["subjects"] if item["subject_id"] == "chat-qwen3-14b-q4-k-m"
    )
    assert chat_license["license_name"] == "UNVERIFIED"
    assert chat_license["decision"] == "requires_authorization"

    evidence = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.EVIDENCE_NAME
    )
    _assert_self_digest(evidence, "evidence_digest")

    profiles = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.PROFILE_DELTA_NAME
    )
    _assert_self_digest(profiles, "profile_delta_digest")
    assert profiles["summary"]["admitted_count"] == 0
    assert {item["scope_decision"] for item in profiles["profiles"]} >= {
        "blocked",
        "excluded_unavailable",
        "excluded_out_of_scope",
    }
    assert all(
        not str(value).startswith("model:model:")
        for item in profiles["profiles"]
        for values in item["failed_gates"].values()
        for value in values
    )

    blockers = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.BLOCKER_NAME
    )
    _assert_self_digest(blockers, "blocker_matrix_digest")
    preservation = blockers["mandatory_preservation"]
    assert {item["mandatory_id"] for item in preservation} == MANDATORY_IDS
    assert {item["group"] for item in preservation} == {1, 2, 3, 4, 5, 6}
    assert all(item["present_in_current_matrix"] is True for item in preservation)
    assert blockers["summary"]["mandatory_blockers_preserved"] is True
    external_blocker = next(
        item for item in blockers["blockers"] if item["blocker_id"] == "WP6_5-BLK-001"
    )
    assert "model:matcurvs-axis-yolo" in external_blocker["asset_or_capability"]

    candidate_binding = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.CANDIDATE_BINDING_NAME
    )
    _assert_self_digest(candidate_binding, "binding_file_digest")
    assert candidate_binding["release_manifest"] is False
    assert candidate_binding["official"] is False
    assert candidate_binding["release_eligible_asset_count"] == 0
    assert len(candidate_binding["bindings"]) == len(inventory["assets"])

    preflight = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.PREFLIGHT_JSON_NAME
    )
    assert preflight["release_ready"] is False
    assert preflight["release_manifest"] is False
    assert preflight["candidate_kind"] == "wp6_5_preflight_not_release_manifest"
    assert all(item["admitted"] is False for item in preflight["profile_admission"])

    acceptance = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.ACCEPTANCE_NAME
    )
    assert acceptance["release_ready"] is False
    for name, ref in acceptance["artifact_sha256"].items():
        assert name in {
            "unified_inventory",
            "model_runtime_binding",
            "license_matrix",
            "historical_evidence",
            "blocker_matrix",
            "profile_delta",
            "candidate_binding",
            "release_candidate_audit",
        }
        assert _sha256_file(project / ref["path"]) == ref["sha256"]

    artifact_manifest = _load(
        project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.ARTIFACT_MANIFEST_NAME
    )
    assert artifact_manifest["release_manifest"] is False
    for ref in artifact_manifest["artifacts"].values():
        assert _sha256_file(project / ref["path"]) == ref["sha256"]

    assert before == {item.as_posix(): _sha256_file(item) for item in tracked}


def test_wp6_5_requires_explicit_overwrite(wp6_5_fixture: dict[str, object]) -> None:
    _run(wp6_5_fixture, overwrite=True)
    with pytest.raises(wp6_5.Stage20WP6ReleaseGovernanceError, match="report_files_exist"):
        _run(wp6_5_fixture, overwrite=False)

    report = _run(wp6_5_fixture, overwrite=True)
    assert report["release_ready"] is False


def test_wp6_5_matcurvs_tree_excludes_git_datasets_and_training_inputs(
    wp6_5_fixture: dict[str, object],
) -> None:
    project = wp6_5_fixture["project"]
    paths = wp6_5_fixture["paths"]
    assert isinstance(project, Path)
    assert isinstance(paths, dict)
    matcurvs_repo = paths["matcurvs_repo"]

    _run(wp6_5_fixture, overwrite=True)
    inventory_path = project / wp6_5.DEFAULT_OUTPUT_DIR_REL / wp6_5.INVENTORY_NAME
    first = next(
        item
        for item in _load(inventory_path)["assets"]
        if item["asset_id"] == "runtime:matcurvs-source"
    )["tree_sha256"]

    _write_text(matcurvs_repo / ".git/INDEX", "ignored-git-metadata\n")
    _write_text(matcurvs_repo / "datasets/local.csv", "x,y\n9,9\n")
    _write_text(matcurvs_repo / "training/foreground/train.py", "TRAIN = 99\n")
    _run(wp6_5_fixture, overwrite=True)
    second = next(
        item
        for item in _load(inventory_path)["assets"]
        if item["asset_id"] == "runtime:matcurvs-source"
    )["tree_sha256"]
    assert second == first

    _write_text(matcurvs_repo / "runtime.py", "RUNTIME = 2\n")
    _run(wp6_5_fixture, overwrite=True)
    third = next(
        item
        for item in _load(inventory_path)["assets"]
        if item["asset_id"] == "runtime:matcurvs-source"
    )["tree_sha256"]
    assert third != first


def test_wp6_5_cli_help_is_available() -> None:
    script = ROOT / "scripts/run_stage20_wp6_release_governance.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "--paddle-python" in completed.stdout
    assert "--overwrite" in completed.stdout
