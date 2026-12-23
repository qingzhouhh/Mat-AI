from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "deploy" / "model_assets.manifest.json"
SCRIPT = ROOT / "scripts" / "verify_model_assets.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("verify_model_assets", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_asset_manifest_is_project_relative_and_never_in_git():
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "materials-agent/model-assets/v1"
    assets = payload["assets"]
    assert assets
    assert len({asset["id"] for asset in assets}) == len(assets)
    assert all(asset["distribution"]["in_git"] is False for asset in assets)
    for asset in assets:
        assert asset["profiles"]
        assert asset["paths"]
        for value in asset["paths"]:
            path = Path(value)
            assert not path.is_absolute()
            assert ".." not in path.parts


def test_project_models_are_downloaded_individually_from_the_public_hf_root():
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert "release_package" not in payload
    assert "project_models" in payload["profiles"]

    expected = {
        "matcurvs-axis-yolo": "axisLine.pt",
        "matcurvs-legend-yolo": "legend.pt",
        "project-foreground-hybrid": "mask2foremer_l1_q12_d3_h256_best.pt",
        "project-instance-router": "instance_router_best.pt",
        "evidence-fusion-ranker-v3": "evidence_fusion_ranker_v3.json",
        "curve-connection-scorer-v1": "curve_connection_scorer_v1.json",
        "band-gap-rf-model": "band_gap_rf.pkl",
        "band-gap-rf-metadata": "band_gap_meta.json",
    }
    assets = {asset["id"]: asset for asset in payload["assets"]}
    for asset_id, artifact in expected.items():
        asset = assets[asset_id]
        assert "project_models" in asset["profiles"]
        download = asset["download"]
        assert download["kind"] == "huggingface-model"
        assert download["repository"] == "qingzhouhh/Mat-AI-model"
        assert download["revision"] == "9160926db05cac46cee0528a3612a918d8e36b8e"
        assert download["artifacts"] == [artifact]


def test_verify_asset_checks_presence_size_and_hash(tmp_path):
    module = _load_script()
    content = b"model-bytes"
    target = tmp_path / "models" / "sample.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    asset = {
        "id": "sample",
        "role": "test",
        "paths": ["models/missing.bin", "models/sample.bin"],
        "bytes": len(content),
        "sha256": digest,
    }

    result = module.verify_asset(asset, tmp_path, verify_hash=True)
    assert result["status"] == "ok"
    assert result["path"] == "models/sample.bin"
    assert result["sha256_verified"] is True

    wrong_hash = {**asset, "sha256": "0" * 64}
    result = module.verify_asset(wrong_hash, tmp_path, verify_hash=True)
    assert result["status"] == "hash_mismatch"

    wrong_size = {**asset, "bytes": len(content) + 1}
    result = module.verify_asset(wrong_size, tmp_path)
    assert result["status"] == "size_mismatch"


def test_verify_asset_maps_models_to_external_directory(tmp_path):
    module = _load_script()
    project = tmp_path / "project"
    external = tmp_path / "external-models"
    project.mkdir()
    external.mkdir()
    model_bytes = b"external-checkpoint"
    (external / "axisLine.pt").write_bytes(model_bytes)
    metadata = project / "data" / "models" / "ranker.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(b"{}")

    model_asset = {
        "id": "axis",
        "role": "axis detector",
        "paths": ["models/axisLine.pt"],
        "bytes": len(model_bytes),
        "sha256": hashlib.sha256(model_bytes).hexdigest(),
    }
    model_result = module.verify_asset(
        model_asset,
        project,
        external_models_dir=external,
        verify_hash=True,
    )
    assert model_result["status"] == "ok"
    assert model_result["path"] == "models/axisLine.pt"
    assert model_result["sha256_verified"] is True

    ranker_asset = {
        "id": "ranker",
        "role": "ranker",
        "paths": ["data/models/ranker.json"],
        "bytes": 2,
    }
    ranker_result = module.verify_asset(
        ranker_asset,
        project,
        external_models_dir=external,
    )
    assert ranker_result["status"] == "ok"
    assert ranker_result["path"] == "data/models/ranker.json"


def test_verify_manifest_reports_missing_without_forcing_optional_assets(tmp_path):
    module = _load_script()
    manifest = {
        "schema_version": "materials-agent/model-assets/v1",
        "profiles": {"demo": {"description": "test"}},
        "assets": [{
            "id": "missing-model",
            "role": "test",
            "paths": ["models/not-present.pt"],
            "profiles": ["demo"],
        }],
    }

    result = module.verify_manifest(manifest, profile="demo", root=tmp_path)
    assert result["ok"] is False
    assert result["summary"] == {"missing": 1}
    assert result["assets"][0]["status"] == "missing"


def test_verify_asset_rejects_absolute_and_parent_paths(tmp_path):
    module = _load_script()
    asset = {
        "id": "unsafe",
        "role": "test",
        "paths": ["/tmp/absolute.pt", "../outside.pt"],
    }

    result = module.verify_asset(asset, tmp_path)
    assert result["status"] == "missing"
    assert len(result["invalid_paths"]) == 2
