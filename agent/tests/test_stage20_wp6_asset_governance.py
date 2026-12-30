from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import pytest

import matcurvs_patch.runtime.stage20_wp6_model_dependencies as wp6_audit
from matcurvs_patch.runtime.stage20_wp6_asset_governance import (
    ACCEPTANCE_NAME,
    ADMISSION_POLICY_NAME,
    DEFAULT_FINAL_OUTPUT_DIR_REL,
    DEFAULT_OUTPUT_DIR_REL,
    GOVERNANCE_MARKDOWN_NAME,
    GOVERNANCE_MATRIX_NAME,
    LICENSE_MATRIX_NAME,
    PATH_GOVERNANCE_NAME,
    Stage20WP6GovernanceError,
    run_stage20_wp6_asset_governance,
)


ROOT = Path(__file__).resolve().parents[2]
BASE_MANIFEST_PATH = ROOT / "deploy/model_assets.manifest.json"

EXTERNAL_ID_PREFIXES = (
    "chat-qwen3-14b-q4-k-m",
    "vision-qwen3-vl-4b",
    "vision-qwen2-5-vl-7b",
    "matcurvs-axis-yolo",
    "matcurvs-legend-yolo",
    "band-gap-rf-model",
    "band-gap-rf-metadata",
)
FALLBACK_ASSET_IDS = {
    "project-foreground-hybrid",
    "project-instance-router",
}
MISSING_ASSET_IDS = {
    "rag-qwen3-embedding-0-6b",
    "rag-bge-reranker-v2-m3",
}
DIRECTORY_ASSET_IDS = {
    "vision-qwen3-vl-4b",
    "vision-qwen2-5-vl-7b",
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _create_single_asset(path: Path, asset_id: str) -> bytes:
    payload = f"fixture-weight:{asset_id}".encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def _create_directory_asset(path: Path, asset_id: str) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _write_json(path / "config.json", {"fixture_asset": asset_id})
    (path / "model.safetensors").write_bytes(
        f"fixture-directory-weight:{asset_id}".encode("utf-8")
    )


def _fixture_project(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "project"
    project.mkdir()
    external_models = tmp_path / "external-models"
    external_models.mkdir()

    manifest = json.loads(BASE_MANIFEST_PATH.read_text(encoding="utf-8"))
    assets = deepcopy(manifest["assets"])
    for raw in assets:
        asset_id = str(raw["id"])
        if asset_id in MISSING_ASSET_IDS:
            continue
        if asset_id in EXTERNAL_ID_PREFIXES:
            declared = Path(str(raw["paths"][0]))
            suffix = Path(*declared.parts[1:]) if declared.parts[0] == "models" else declared
            target = external_models / suffix
            if asset_id in DIRECTORY_ASSET_IDS:
                _create_directory_asset(target, asset_id)
                raw["bytes"] = None
                raw["sha256"] = None
            else:
                payload = _create_single_asset(target, asset_id)
                raw["bytes"] = len(payload)
                raw["sha256"] = _sha256_bytes(payload)
            continue
        if asset_id in FALLBACK_ASSET_IDS:
            target = project / str(raw["paths"][1])
        else:
            target = project / str(raw["paths"][0])
        payload = _create_single_asset(target, asset_id)
        raw["bytes"] = len(payload)
        raw["sha256"] = _sha256_bytes(payload)

    manifest["assets"] = assets
    _write_json(project / "deploy/model_assets.manifest.json", manifest)
    (project / "models").symlink_to(external_models, target_is_directory=True)

    for cache_name in (
        "PP-LCNet_x1_0_textline_ori",
        "PP-OCRv5_server_det",
        "PP-OCRv5_server_rec",
    ):
        cache_dir = project / "data/cache/paddlex/official_models" / cache_name
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "inference.pdiparams").write_bytes(
            f"fixture-paddle:{cache_name}".encode("utf-8")
        )
        (cache_dir / "inference.yml").write_text("fixture: true\n", encoding="utf-8")

    _write_json(
        project / "config.example.json",
        {
            "ollama": {"backend": "llama-server"},
            "llama_server": {"gpu_layers": 26, "context_size": 8192},
            "matcurvs": {
                "instance_router_enabled": True,
                "foreground_threshold": 0.3,
                "use_plottracer": True,
                "count_primary_model": "qwen2.5-vl-7b",
                "count_verifier_model": "qwen3-vl-4b",
            },
            "retrieval": {"use_dense": True, "use_reranker": True},
        },
    )
    _write_json(
        project / "data/reports/stage12/mlip_availability.json",
        {"status": "requires_live_model"},
    )
    _write_json(
        project / "data/reports/stage12/active_learning_contract.json",
        {"status": "requires_live_dataset"},
    )
    _write_json(
        project / "data/reports/stage12/structure_runtime_probe.json",
        {"status": "verified", "engine": "pymatgen"},
    )
    _write_json(
        project / "data/reports/stage12/bandgap_runtime_probe.json",
        {"status": "verified", "mode": "cpu"},
    )

    _write_text(
        project / "agent/runtime_fixture.py",
        "import json\nimport pytest\n\nVALUE = json.dumps({'ok': True})\n",
    )
    pip_version = importlib.metadata.version("pip")
    _write_text(
        project / "deploy/requirements-core.txt",
        f"pip=={pip_version}\npackaging>=20\n",
    )
    for name in (
        "requirements-api.txt",
        "requirements-vision.txt",
        "requirements-agent.txt",
        "requirements-model-download.txt",
        "requirements-dev.txt",
    ):
        _write_text(project / "deploy" / name, "# empty fixture\n")
    return project, external_models


def _fake_llama_component(root: Path, config: dict[str, object]) -> dict[str, object]:
    del root, config
    return {
        "available": False,
        "configured_path": {"configured": False},
        "version_text": None,
        "binary_scope": None,
        "ollama_available": False,
    }


@pytest.fixture(autouse=True)
def _fast_wp6_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        wp6_audit,
        "_torch_snapshot",
        lambda: {
            "installed": True,
            "version": "fixture-torch",
            "cuda_version": "fixture-cuda",
            "cuda_available": True,
            "device_count": 1,
            "gpu_names": ["fixture-gpu"],
            "cudnn_version": 1,
        },
    )
    monkeypatch.setattr(wp6_audit, "_nvidia_smi", lambda: [])
    monkeypatch.setattr(wp6_audit, "_llama_server_component", _fake_llama_component)


def _prepare_wp6_reports(tmp_path: Path) -> tuple[Path, Path]:
    project, external_models = _fixture_project(tmp_path)
    wp6 = wp6_audit.run_stage20_wp6_audit(
        project,
        overwrite=True,
        hash_content=True,
    )
    assert wp6["wp6_audit_complete"] is True
    assert wp6["release_ready"] is False
    return project, external_models


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_wp6_3_writes_governance_plan_and_preserves_model_inputs(
    tmp_path: Path,
) -> None:
    project, external_models = _prepare_wp6_reports(tmp_path)
    tracked = [
        project / "deploy/model_assets.manifest.json",
        project / "docs/release/stage20/model_asset_inventory.json",
        project / "docs/release/stage20/wp6_model_dependencies/wp6_acceptance.json",
        external_models / "axisLine.pt",
        external_models / "band_gap_rf.pkl",
        project / "config.example.json",
    ]
    before = {path.as_posix(): _sha256_file(path) for path in tracked}

    report = run_stage20_wp6_asset_governance(project, overwrite=True)

    assert report["status"] == "wp6_3_governance_plan_complete_release_blocked"
    assert report["ok"] is True
    assert report["wp6_3_plan_complete"] is True
    assert report["release_ready"] is False
    assert report["model_files_modified"] is False
    assert report["manifest_modified"] is False
    assert report["production_state_modified"] is False
    assert report["downloads_performed"] is False
    assert report["training_started"] is False
    assert report["failed_checks"] == []

    assert report["summary"] == {
        "manifest_asset_count": 13,
        "external_symlink_asset_count": 7,
        "fallback_path_asset_count": 2,
        "missing_asset_count": 2,
        "not_bundled_asset_count": 2,
        "runtime_cache_asset_count": 3,
        "license_review_subject_count": 18,
        "license_verified_count": 0,
        "profile_count": 5,
        "blocked_profile_count": 5,
        "release_eligible_subject_count": 0,
    }

    expected = (
        DEFAULT_OUTPUT_DIR_REL / PATH_GOVERNANCE_NAME,
        DEFAULT_OUTPUT_DIR_REL / LICENSE_MATRIX_NAME,
        DEFAULT_OUTPUT_DIR_REL / ADMISSION_POLICY_NAME,
        DEFAULT_OUTPUT_DIR_REL / ACCEPTANCE_NAME,
        DEFAULT_FINAL_OUTPUT_DIR_REL / GOVERNANCE_MATRIX_NAME,
        DEFAULT_FINAL_OUTPUT_DIR_REL / GOVERNANCE_MARKDOWN_NAME,
    )
    assert all((project / relative).is_file() for relative in expected)
    acceptance = _load(project / DEFAULT_OUTPUT_DIR_REL / ACCEPTANCE_NAME)
    assert acceptance["release_ready"] is False
    for name, artifact in acceptance["artifacts"].items():
        if name == "acceptance":
            continue
        assert _sha256_file(project / artifact["path"]) == artifact["sha256"]
    assert before == {path.as_posix(): _sha256_file(path) for path in tracked}


def test_wp6_3_path_plan_accounts_for_symlinks_fallbacks_and_missing_assets(
    tmp_path: Path,
) -> None:
    project, _ = _prepare_wp6_reports(tmp_path)
    run_stage20_wp6_asset_governance(project, overwrite=True)

    report = _load(project / DEFAULT_OUTPUT_DIR_REL / PATH_GOVERNANCE_NAME)
    summary = report["summary"]
    assert summary["external_symlink_asset_count"] == 7
    assert summary["fallback_path_asset_count"] == 2
    assert summary["project_relative_asset_count"] == 2
    assert summary["missing_path_asset_count"] == 2
    assert summary["path_contract_satisfied_count"] == 2
    assert set(summary["external_symlink_asset_ids"]) == set(EXTERNAL_ID_PREFIXES)
    assert set(summary["fallback_path_asset_ids"]) == FALLBACK_ASSET_IDS
    assert set(summary["missing_path_asset_ids"]) == MISSING_ASSET_IDS

    assets = {item["asset_id"]: item for item in report["assets"]}
    chat = assets["chat-qwen3-14b-q4-k-m"]
    assert chat["classification"] == "external_symlink"
    assert "resolved_outside_project_root" in chat["risk_codes"]
    assert chat["target_path_policy"]["repository_symlink_allowed"] is False
    assert chat["path_contract_satisfied"] is False

    foreground = assets["project-foreground-hybrid"]
    assert foreground["classification"] == "fallback_path"
    assert foreground["first_declared_path_exists"] is False
    assert "fallback_path_selected" in foreground["risk_codes"]

    evidence = assets["evidence-fusion-ranker-v3"]
    assert evidence["classification"] == "project_relative"
    assert evidence["path_contract_satisfied"] is True

    rag = assets["rag-qwen3-embedding-0-6b"]
    assert rag["classification"] == "missing"
    assert any("placeholder" in action for action in rag["required_actions"])
    assert rag["path_contract_satisfied"] is False


def test_wp6_3_license_matrix_never_promotes_unverified_assets(
    tmp_path: Path,
) -> None:
    project, _ = _prepare_wp6_reports(tmp_path)
    run_stage20_wp6_asset_governance(project, overwrite=True)

    matrix = _load(project / DEFAULT_OUTPUT_DIR_REL / LICENSE_MATRIX_NAME)
    summary = matrix["summary"]
    assert summary["subject_count"] == 18
    assert summary["manifest_asset_count"] == 13
    assert summary["not_bundled_component_count"] == 2
    assert summary["runtime_cache_asset_count"] == 3
    assert summary["license_verified_count"] == 0
    assert summary["pending_review_count"] == 18
    assert summary["blocked_release_count"] == 18

    for item in matrix["subjects"]:
        assert item["license_verified"] is False
        assert item["license_status"] != "approved"
        assert item["commercial_use_decision"] == "pending_review"
        assert item["redistribution_decision"] == "pending_review"
        assert item["attribution_requirement"] == "pending_review"
        assert item["required_evidence"]
        assert item["release_decision"] in {"blocked", "not_admitted"}

    by_id = {item["subject_id"]: item for item in matrix["subjects"]}
    official = by_id["official-matcurvs-foreground"]
    assert official["presence_status"] == "not_bundled"
    assert official["priority"] == "scope_conditional"
    assert "official_reproduction_scope_not_authorized" in official["reason_codes"]
    cache = by_id["paddleocr-pp-ocrv5-server-det"]
    assert cache["license_status"] == "pending_review_unregistered_cache"
    assert "runtime_cache_not_registered_in_model_manifest" in cache["reason_codes"]


def test_wp6_3_admission_policy_blocks_every_current_profile(tmp_path: Path) -> None:
    project, _ = _prepare_wp6_reports(tmp_path)
    run_stage20_wp6_asset_governance(project, overwrite=True)

    policy = _load(project / DEFAULT_OUTPUT_DIR_REL / ADMISSION_POLICY_NAME)
    assert policy["policy"]["release_ready"] is False
    assert policy["summary"]["profile_count"] == 5
    assert policy["summary"]["admitted_profile_count"] == 0
    assert policy["summary"]["blocked_profile_count"] == 5
    assert policy["summary"]["release_eligible_subject_count"] == 0
    profiles = {item["profile"]: item for item in policy["profiles"]}

    chat = profiles["chat"]
    assert chat["admitted"] is False
    assert chat["current_decision"] == "blocked_path_and_license"
    assert chat["path_failure_ids"] == ["chat-qwen3-14b-q4-k-m"]
    assert chat["license_failure_ids"] == ["chat-qwen3-14b-q4-k-m"]

    full = profiles["full_demo"]
    assert full["required_asset_count"] == 11
    assert full["present_asset_count"] == 11
    assert len(full["path_failure_ids"]) == 9
    assert set(full["digest_failure_ids"]) == DIRECTORY_ASSET_IDS
    assert len(full["license_failure_ids"]) == 11

    project_models = profiles["project_models"]
    assert project_models["required_asset_count"] == 8
    assert len(project_models["path_failure_ids"]) == 6

    rag = profiles["rag"]
    assert rag["admitted"] is False
    assert rag["current_decision"] == "blocked_missing_asset_and_license"
    assert set(rag["missing_asset_ids"]) == MISSING_ASSET_IDS

    official = profiles["official_matcurvs_reproduction"]
    assert official["admitted"] is False
    assert official["current_decision"] == "blocked_not_bundled_and_license"
    assert official["required_asset_count"] == 2
    assert official["present_asset_count"] == 0

    assert all(item["release_eligible"] is False for item in policy["subjects"])


def test_wp6_3_refuses_overwrite_and_rejects_stale_inputs(tmp_path: Path) -> None:
    project, _ = _prepare_wp6_reports(tmp_path)
    run_stage20_wp6_asset_governance(project, overwrite=True)
    target = project / DEFAULT_OUTPUT_DIR_REL / ACCEPTANCE_NAME
    before = target.read_bytes()

    with pytest.raises(Stage20WP6GovernanceError, match="output_already_exists"):
        run_stage20_wp6_asset_governance(project, overwrite=False)
    assert target.read_bytes() == before

    manifest_path = project / "deploy/model_assets.manifest.json"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        Stage20WP6GovernanceError,
        match="model_inventory_manifest_sha256_mismatch",
    ):
        run_stage20_wp6_asset_governance(project, overwrite=True)


def test_wp6_3_rejects_tampered_wp6_artifact(tmp_path: Path) -> None:
    project, _ = _prepare_wp6_reports(tmp_path)
    report = project / "docs/release/stage20/wp6_model_dependencies/wp6_1_model_asset_audit.json"
    report.write_text(report.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(
        Stage20WP6GovernanceError,
        match="wp6_artifact_digest_mismatch:wp6_1",
    ):
        run_stage20_wp6_asset_governance(project, overwrite=True)


def test_wp6_3_rejects_output_directory_outside_project(tmp_path: Path) -> None:
    project, _ = _prepare_wp6_reports(tmp_path)
    outside = tmp_path / "outside"
    with pytest.raises(Stage20WP6GovernanceError, match="output_outside_project_root"):
        run_stage20_wp6_asset_governance(project, output_dir=outside, overwrite=True)
    assert not outside.exists()


def test_wp6_3_cli_emits_machine_readable_status(tmp_path: Path) -> None:
    project, _ = _prepare_wp6_reports(tmp_path)
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_stage20_wp6_asset_governance.py"),
            "--root",
            str(project),
            "--overwrite",
            "--json",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["status"] == "wp6_3_governance_plan_complete_release_blocked"
    assert payload["ok"] is True
    assert payload["release_ready"] is False
    assert payload["summary"]["external_symlink_asset_count"] == 7
    assert payload["summary"]["blocked_profile_count"] == 5
    assert payload["failed_checks"] == []
