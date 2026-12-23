from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "download_model_assets.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("download_model_assets", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest(assets: list[dict], *, release_repo: str = "owner/private-assets") -> dict:
    return {
        "schema_version": "materials-agent/model-assets/v1",
        "release_package": {
            "repository": release_repo,
            "revision": "release-v1",
        },
        "profiles": {
            "chat": {"description": "chat"},
            "full_demo": {"description": "full"},
        },
        "assets": assets,
    }


def test_resolve_within_root_rejects_traversal_and_symlink_escape(tmp_path):
    module = _load_script()
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(module.UnsafeAssetPath):
        module.resolve_within_root(root, "../outside/model.pt")
    with pytest.raises(module.UnsafeAssetPath):
        module.resolve_within_root(root, "/tmp/model.pt")

    (root / "models").symlink_to(outside, target_is_directory=True)
    with pytest.raises(module.UnsafeAssetPath):
        module.resolve_within_root(root, "models/model.pt")


def test_dry_run_filters_profile_and_does_not_create_directories(tmp_path):
    module = _load_script()
    manifest = _manifest(
        [
            {
                "id": "chat-model",
                "role": "chat",
                "source": {
                    "kind": "huggingface-model",
                    "repository": "owner/chat-model",
                    "revision": "abc123",
                },
                "paths": ["models/chat.gguf"],
                "profiles": ["chat"],
            },
            {
                "id": "demo-model",
                "role": "demo",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/demo.pt"],
                "profiles": ["full_demo"],
            },
        ]
    )

    result = module.download_assets(
        manifest,
        profile="chat",
        root=tmp_path / "deployment",
        dry_run=True,
    )

    assert result["accepted"] is True
    assert result["asset_count"] == 1
    assert result["assets"][0]["id"] == "chat-model"
    assert result["assets"][0]["status"] == "planned"
    assert result["assets"][0]["source"]["revision"] == "abc123"
    assert not (tmp_path / "deployment").exists()


def test_local_release_copies_verified_file_and_omits_hf_cache(tmp_path):
    module = _load_script()
    release = tmp_path / "release"
    payload = b"verified-checkpoint"
    file_path = release / "models" / "sample.pt"
    file_path.parent.mkdir(parents=True)
    file_path.write_bytes(payload)

    directory_asset = release / "models" / "vision-model"
    directory_asset.mkdir(parents=True)
    (directory_asset / "config.json").write_text('{"model": true}', encoding="utf-8")
    cache_file = directory_asset / ".cache" / "huggingface" / "download" / "state"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text("transient", encoding="utf-8")

    manifest = _manifest(
        [
            {
                "id": "sample-checkpoint",
                "role": "test",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/sample.pt"],
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "profiles": ["full_demo"],
            },
            {
                "id": "vision-directory",
                "role": "test",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/vision-model"],
                "profiles": ["full_demo"],
            },
        ]
    )
    deployment = tmp_path / "deployment"

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        local_release_dir=release,
    )

    assert result["accepted"] is True
    assert (deployment / "models" / "sample.pt").read_bytes() == payload
    assert (deployment / "models" / "vision-model" / "config.json").is_file()
    assert not (deployment / "models" / "vision-model" / ".cache").exists()


def test_hash_mismatch_keeps_existing_target_and_reports_error(tmp_path):
    module = _load_script()
    release = tmp_path / "release"
    release_file = release / "models" / "sample.pt"
    release_file.parent.mkdir(parents=True)
    release_file.write_bytes(b"tampered")

    deployment = tmp_path / "deployment"
    destination = deployment / "models" / "sample.pt"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"old")

    manifest = _manifest(
        [
            {
                "id": "sample-checkpoint",
                "role": "test",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/sample.pt"],
                "bytes": len(b"expected"),
                "sha256": hashlib.sha256(b"expected").hexdigest(),
                "profiles": ["full_demo"],
            }
        ]
    )

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        local_release_dir=release,
        force=True,
    )

    assert result["accepted"] is False
    assert result["assets"][0]["status"] == "error"
    assert destination.read_bytes() == b"old"


def test_project_release_uses_configured_hf_repository_and_revision(tmp_path):
    module = _load_script()
    payload = b"project-checkpoint"
    calls: list[dict] = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        destination = Path(kwargs["local_dir"]) / "models" / "project.pt"
        destination.parent.mkdir(parents=True)
        destination.write_bytes(payload)
        return str(Path(kwargs["local_dir"]))

    manifest = _manifest(
        [
            {
                "id": "project-checkpoint",
                "role": "test",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/project.pt"],
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "profiles": ["full_demo"],
            }
        ]
    )
    deployment = tmp_path / "deployment"

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        snapshot_download_fn=fake_snapshot_download,
    )

    assert result["accepted"] is True
    assert calls[0]["repo_id"] == "owner/private-assets"
    assert calls[0]["revision"] == "release-v1"
    assert calls[0]["allow_patterns"] == ["models/project.pt"]
    assert (deployment / "models" / "project.pt").read_bytes() == payload


def test_unpinned_revision_and_missing_optional_source_are_reported(tmp_path):
    module = _load_script()
    manifest = _manifest(
        [
            {
                "id": "unpinned",
                "role": "test",
                "source": {
                    "kind": "huggingface-model",
                    "repository": "owner/unpinned",
                    "revision": "unrecorded-local-snapshot",
                },
                "paths": ["models/unpinned.bin"],
                "profiles": ["chat"],
            },
            {
                "id": "licensed-upstream",
                "role": "test",
                "source": {"kind": "project-adapted-upstream-checkpoint"},
                "paths": ["models/axis.pt"],
                "profiles": ["chat"],
            },
        ]
    )
    deployment = tmp_path / "deployment"

    strict = module.download_assets(manifest, profile="chat", root=deployment)
    relaxed = module.download_assets(
        manifest,
        profile="chat",
        root=deployment,
        allow_missing=True,
    )

    assert strict["accepted"] is False
    assert strict["summary"] == {"error": 1, "unavailable": 1}
    assert "not pinned" in strict["assets"][0]["detail"]
    assert relaxed["accepted"] is False  # the unpinned revision remains a hard failure


def test_real_manifest_pins_public_revisions_and_release_repository():
    payload = json.loads((ROOT / "deploy" / "model_assets.manifest.json").read_text(encoding="utf-8"))
    assert payload["release_package"]["repository"] == "qingzhouhh/Mat-AI-model-assets"
    assert payload["release_package"]["revision"] == "main"
    assert payload["release_package"]["visibility"] == "private-until-verified"
    for asset in payload["assets"]:
        if asset["source"]["kind"] == "huggingface-model":
            assert asset["source"]["revision"] != "unrecorded-local-snapshot"
            assert len(asset["source"]["revision"]) == 40


def test_public_sample_checksums_match_committed_samples():
    sample_root = ROOT / "examples" / "sample_data"
    checksum_lines = (sample_root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(checksum_lines) == 4
    for line in checksum_lines:
        expected, relative = line.split("  ", 1)
        data = (sample_root / relative).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
