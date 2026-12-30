from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import matcurvs_patch.runtime.stage20_wp6_model_dependencies as wp6
from matcurvs_patch.runtime.stage20_wp6_model_dependencies import (
    ACCEPTANCE_NAME,
    DEFAULT_FINAL_OUTPUT_DIR_REL,
    DEFAULT_OUTPUT_DIR_REL,
    MANIFEST_REL,
    MODEL_AUDIT_MARKDOWN_NAME,
    MODEL_INVENTORY_NAME,
    RUNTIME_AUDIT_MARKDOWN_NAME,
    RUNTIME_INVENTORY_NAME,
    WP6_1_NAME,
    WP6_2_NAME,
    Stage20WP6Error,
    audit_wp6_model_assets,
    audit_wp6_runtime_dependencies,
    run_stage20_wp6_audit,
)


ROOT = Path(__file__).resolve().parents[2]
BASE_MANIFEST_PATH = ROOT / "deploy/model_assets.manifest.json"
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


def _fixture_project(tmp_path: Path) -> Path:
    """Build a small project that preserves the real manifest's asset identities."""
    project = tmp_path / "project"
    project.mkdir()
    manifest = json.loads(BASE_MANIFEST_PATH.read_text(encoding="utf-8"))
    assets = deepcopy(manifest["assets"])

    for raw in assets:
        asset_id = str(raw["id"])
        if asset_id in MISSING_ASSET_IDS:
            continue
        relative = Path(str(raw["paths"][0]))
        target = project / relative
        if asset_id in DIRECTORY_ASSET_IDS:
            target.mkdir(parents=True, exist_ok=True)
            _write_json(target / "config.json", {"fixture_asset": asset_id})
            (target / "model.safetensors").write_bytes(
                f"fixture-directory-weight:{asset_id}".encode("utf-8")
            )
            raw["bytes"] = None
            raw["sha256"] = None
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = f"fixture-weight:{asset_id}".encode("utf-8")
            if asset_id == "band-gap-rf-metadata":
                payload = (
                    json.dumps({"fixture_asset": asset_id}, ensure_ascii=False) + "\n"
                ).encode("utf-8")
            target.write_bytes(payload)
            raw["bytes"] = len(payload)
            raw["sha256"] = _sha256_bytes(payload)

    manifest["assets"] = assets
    _write_json(project / MANIFEST_REL, manifest)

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

    cache_dir = project / "data/cache/paddlex/official_models/PP-Test"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "inference.pdiparams").write_bytes(b"fixture-paddle-weight")
    (cache_dir / "inference.yml").write_text("fixture: true\n", encoding="utf-8")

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
    return project


def _asset_by_id(report: dict[str, object], asset_id: str) -> dict[str, object]:
    assets = report["assets"]
    assert isinstance(assets, list)
    return next(
        item for item in assets if isinstance(item, dict) and item["model_id"] == asset_id
    )


def _capability_by_id(report: dict[str, object], capability_id: str) -> dict[str, object]:
    capabilities = report["capability_matrix"]
    assert isinstance(capabilities, list)
    return next(
        item
        for item in capabilities
        if isinstance(item, dict) and item["capability_id"] == capability_id
    )


@pytest.fixture(autouse=True)
def _fast_runtime_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        wp6,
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
    monkeypatch.setattr(wp6, "_nvidia_smi", lambda: [])


def test_wp6_model_inventory_accounts_for_all_assets_and_missing_rag(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)

    report = audit_wp6_model_assets(project, hash_content=True)

    assert report["ok"] is True
    assert report["status"] == "wp6_1_model_asset_audit_complete"
    assert report["summary"]["manifest_asset_count"] == 13
    assert report["summary"]["existing_manifest_asset_count"] == 11
    assert report["summary"]["missing_manifest_asset_count"] == 2
    assert set(report["summary"]["missing_manifest_asset_ids"]) == MISSING_ASSET_IDS
    assert report["summary"]["single_file_asset_count"] == 9
    assert report["summary"]["directory_asset_count"] == 2
    assert report["summary"]["content_fingerprint_count"] == 11
    assert report["summary"]["runtime_cached_weight_asset_count"] == 1
    assert report["summary"]["runtime_cached_weight_fingerprint_count"] == 1
    assert report["summary"]["not_bundled_asset_count"] == 2
    assert report["release_ready"] is False
    assert report["downloads_performed"] is False
    assert report["training_started"] is False
    assert report["model_files_modified"] is False

    for asset_id in MISSING_ASSET_IDS:
        asset = _asset_by_id(report, asset_id)
        assert asset["exists"] is False
        assert asset["computed_sha256"] is None
        assert asset["verification_status"] == "missing"
        assert f"{asset_id}:missing" in asset["release_blockers"]
        capability = _capability_by_id(report, asset_id)
        assert capability["implementation_class"] == "optional_missing_model"
        assert capability["status"] == "optional_missing_with_fallback"

    cached = report["runtime_cached_assets"]
    assert isinstance(cached, list)
    assert len(cached) == 1
    assert cached[0]["weight_sha256"] == _sha256_bytes(b"fixture-paddle-weight")
    assert cached[0]["fingerprint_scope"] == "directory_tree_sha256"
    assert cached[0]["model_registry"]["registered"] is False


def test_wp6_single_file_and_directory_tree_fingerprints_are_content_sensitive(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    first = audit_wp6_model_assets(project, hash_content=True)

    axis = _asset_by_id(first, "matcurvs-axis-yolo")
    axis_path = project / "models/axisLine.pt"
    assert axis["computed_sha256"] == _sha256_file(axis_path)
    assert axis["hash_matches_declared"] is True
    assert axis["fingerprint_scope"] == "file_sha256"

    vision = _asset_by_id(first, "vision-qwen3-vl-4b")
    vision_dir = project / "models/Qwen3-VL-4B-Instruct"
    assert vision["fingerprint_scope"] == "directory_tree_sha256"
    assert vision["fingerprint_file_count"] == 2
    assert vision["computed_sha256"]
    assert {item["path"] for item in vision["fingerprint_files"]} == {
        "config.json",
        "model.safetensors",
    }
    for item in vision["fingerprint_files"]:
        assert item["sha256"] == _sha256_file(vision_dir / item["path"])

    original_tree_sha = vision["computed_sha256"]
    (vision_dir / "model.safetensors").write_bytes(b"changed-directory-weight")
    second = audit_wp6_model_assets(project, hash_content=True)
    assert _asset_by_id(second, "vision-qwen3-vl-4b")["computed_sha256"] != original_tree_sha

    changed_axis = _asset_by_id(second, "matcurvs-axis-yolo")
    assert changed_axis["computed_sha256"] == _sha256_file(axis_path)


def test_wp6_binds_bandgap_evidence_to_current_weight_digest(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    model_path = project / "models/band_gap_rf.pkl"
    model_sha = _sha256_file(model_path)
    _write_json(
        project / "data/reports/stage19/stage19_model_extension_audit.json",
        {
            "bandgap_probe": {
                "model_sha256": model_sha,
                "prediction": 5.362,
                "status": "verified",
                "uncertainty_status": "unavailable",
                "unit": "eV",
            }
        },
    )
    _write_json(
        project / "data/reports/stage10/stage10_material_model_acceptance.json",
        {
            "independent_evaluation": {
                "status": "verified",
                "model": {"sha256": model_sha},
                "dataset": {"expanded_count": 3415},
                "metrics": {"r2": 0.61513030545548, "mae": 0.7307091133620377},
                "uncertainty_status": "unavailable",
                "license_status": "review_required",
            }
        },
    )

    report = audit_wp6_model_assets(project, hash_content=True)
    bandgap = _asset_by_id(report, "band-gap-rf-model")
    evidence = bandgap["inference_evidence"]

    assert evidence["available"] is True
    assert evidence["runtime_verified"] is True
    assert evidence["content_digest_bound_in_evidence"] is True
    assert evidence["binding"] == "reported_content_digest_matches_current_asset"
    assert evidence["reported_model_sha256"] == model_sha
    assert evidence["prediction"] == 5.362
    assert evidence["release_bound"] is False
    assert evidence["evaluation"]["content_digest_matches_current_asset"] is True
    assert evidence["evaluation"]["n_samples"] == 3415
    assert evidence["evaluation"]["license_status"] == "review_required"

    other_asset = _asset_by_id(report, "matcurvs-axis-yolo")
    assert other_asset["inference_evidence"]["release_bound"] is False
    assert report["release_ready"] is False


def test_wp6_separates_deterministic_and_interface_only_capabilities(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    report = audit_wp6_model_assets(project, hash_content=True)

    mlip = _capability_by_id(report, "mlip")
    active = _capability_by_id(report, "active-learning")
    structure = _capability_by_id(report, "crystal-structure")
    metadata = _capability_by_id(report, "band-gap-rf-metadata")

    assert mlip["implementation_class"] == "interface_only"
    assert mlip["status"] == "requires_live_model"
    assert mlip["model_id"] is None
    assert active["implementation_class"] == "interface_only"
    assert active["status"] == "requires_live_dataset"
    assert structure["implementation_class"] == "deterministic_algorithm"
    assert structure["status"] == "implemented_deterministic"
    assert metadata["implementation_class"] == "metadata_artifact"
    assert metadata["model_id"] == "band-gap-rf-metadata"


def test_wp6_flags_external_symlinks_licenses_and_declared_hash_mismatch(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    external_models = tmp_path / "external-models"
    shutil.move(str(project / "models"), str(external_models))
    (project / "models").symlink_to(external_models, target_is_directory=True)

    manifest_path = project / MANIFEST_REL
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    axis = next(item for item in manifest["assets"] if item["id"] == "matcurvs-axis-yolo")
    axis["sha256"] = "0" * 64
    axis["bytes"] = 1
    _write_json(manifest_path, manifest)

    report = audit_wp6_model_assets(project, hash_content=True)

    assert report["summary"]["symlink_asset_count"] >= 7
    assert report["summary"]["resolved_outside_project_count"] >= 7
    assert report["summary"]["declared_sha256_mismatch_count"] == 1
    assert report["checks"]["license_status_not_overstated"] is True
    assert report["release_ready"] is False

    axis_result = _asset_by_id(report, "matcurvs-axis-yolo")
    assert axis_result["resolved_path_scope"] == "external"
    assert axis_result["hash_matches_declared"] is False
    assert "matcurvs-axis-yolo:declared_sha256_mismatch" in report["blockers"]
    assert "matcurvs-axis-yolo:declared_size_mismatch" in report["blockers"]
    assert "matcurvs-axis-yolo:resolved_outside_project_root" in report["blockers"]
    assert "matcurvs-axis-yolo:license_review_required" in report["blockers"]
    assert axis_result["license"]["verified"] is False


def test_wp6_runtime_audit_reports_unlocked_environment_and_undeclared_imports(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)

    report = audit_wp6_runtime_dependencies(project, hash_content=True)

    assert report["wp6_2_runtime_dependency_audit_complete"] is True
    assert report["status"] == (
        "wp6_2_runtime_dependency_audit_complete_reproducibility_blocked"
    )
    assert report["release_ready"] is False
    assert report["dependency_reproducibility_ready"] is False
    assert report["environment"]["torch"]["installed"] is True
    assert report["dependency_lock"]["lockfile_present"] is False
    assert report["dependency_lock"]["exact_pin_count"] == 1
    assert report["dependency_lock"]["range_or_unpinned_count"] == 1
    assert report["dependency_lock"]["dependency_reproducibility_ready"] is False
    assert "dependency_lockfile_missing" in report["blockers"]
    assert "requirements_not_exact_pinned" in report["blockers"]
    assert "project_local_venv_missing" in report["blockers"]
    assert "runtime_imports_undeclared:pytest" in report["blockers"]

    undeclared = {item["module"]: item for item in report["undeclared_runtime_imports"]}
    assert "pytest" in undeclared
    assert undeclared["pytest"]["severity"] == "blocking_requirement_gap"
    assert undeclared["pytest"]["import_sources"] == ["agent/runtime_fixture.py"]

    component_names = {item["component"] for item in report["runtime_components"]}
    assert component_names == {
        "llama-server",
        "paddleocr",
        "plottracer",
        "matcurvs-source",
    }


def test_wp6_complete_run_writes_reports_without_modifying_inputs(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    tracked = [
        MANIFEST_REL,
        Path("models/axisLine.pt"),
        Path("models/Qwen3-VL-4B-Instruct/model.safetensors"),
        Path("data/cache/paddlex/official_models/PP-Test/inference.pdiparams"),
        Path("deploy/requirements-core.txt"),
        Path("config.example.json"),
    ]
    before = {relative.as_posix(): _sha256_file(project / relative) for relative in tracked}

    report = run_stage20_wp6_audit(project, overwrite=True, hash_content=True)

    assert report["status"] == "wp6_audit_complete_release_blocked"
    assert report["ok"] is True
    assert report["wp6_audit_complete"] is True
    assert report["wp6_1_model_asset_audit_complete"] is True
    assert report["wp6_2_runtime_dependency_audit_complete"] is True
    assert report["release_ready"] is False
    assert report["production_state_modified"] is False
    assert report["downloads_performed"] is False
    assert report["training_started"] is False
    assert report["model_files_modified"] is False
    assert report["monitored_inputs_unchanged"] is True
    assert report["failed_checks"] == []

    expected = (
        DEFAULT_OUTPUT_DIR_REL / WP6_1_NAME,
        DEFAULT_OUTPUT_DIR_REL / WP6_2_NAME,
        DEFAULT_OUTPUT_DIR_REL / ACCEPTANCE_NAME,
        DEFAULT_FINAL_OUTPUT_DIR_REL / MODEL_INVENTORY_NAME,
        DEFAULT_FINAL_OUTPUT_DIR_REL / RUNTIME_INVENTORY_NAME,
        DEFAULT_FINAL_OUTPUT_DIR_REL / MODEL_AUDIT_MARKDOWN_NAME,
        DEFAULT_FINAL_OUTPUT_DIR_REL / RUNTIME_AUDIT_MARKDOWN_NAME,
    )
    assert all((project / relative).is_file() for relative in expected)

    acceptance = json.loads(
        (project / DEFAULT_OUTPUT_DIR_REL / ACCEPTANCE_NAME).read_text(encoding="utf-8")
    )
    assert acceptance["release_ready"] is False
    for name, artifact in acceptance["artifacts"].items():
        if name == "acceptance":
            continue
        assert _sha256_file(project / artifact["path"]) == artifact["sha256"]

    assert before == {
        relative.as_posix(): _sha256_file(project / relative) for relative in tracked
    }


def test_wp6_refuses_to_overwrite_existing_artifacts(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    run_stage20_wp6_audit(project, overwrite=True, hash_content=True)
    target = project / DEFAULT_OUTPUT_DIR_REL / ACCEPTANCE_NAME
    before = target.read_bytes()

    with pytest.raises(Stage20WP6Error, match="output_already_exists"):
        run_stage20_wp6_audit(project, overwrite=False, hash_content=True)

    assert target.read_bytes() == before


def test_wp6_rejects_output_directory_outside_project(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    outside = tmp_path / "outside-output"

    with pytest.raises(Stage20WP6Error, match="output_outside_project_root"):
        run_stage20_wp6_audit(
            project,
            output_dir=outside,
            overwrite=True,
            hash_content=False,
        )

    assert not outside.exists()


def test_wp6_cli_emits_machine_readable_status(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_stage20_wp6_audit.py"),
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
    assert payload["release_ready"] is False
    assert payload["downloads_performed"] is False
    assert payload["training_started"] is False
    assert payload["model_files_modified"] is False
    assert payload["wp6_1_status"] == "wp6_1_model_asset_audit_complete"
    assert payload["wp6_2_status"] == (
        "wp6_2_runtime_dependency_audit_complete_reproducibility_blocked"
    )
    assert all(
        isinstance(artifact, dict) and artifact.get("path")
        for artifact in payload["artifacts"].values()
    )
