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
