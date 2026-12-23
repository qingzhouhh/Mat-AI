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


def _manifest(assets: list[dict]) -> dict:
    return {
        "schema_version": "materials-agent/model-assets/v1",
        "profiles": {
            "chat": {"description": "chat"},
            "full_demo": {"description": "full"},
            "project_models": {"description": "project files"},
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


def test_external_models_dir_maps_models_and_keeps_other_paths_in_project(tmp_path):
    module = _load_script()
    project = tmp_path / "project"
    models = tmp_path / "model-store"
    project.mkdir()
    models.mkdir()
    chat_payload = b"external-model"
    (models / "chat.gguf").write_bytes(chat_payload)
    project_file = project / "data" / "ranker.json"
    project_file.parent.mkdir(parents=True)
    project_file.write_bytes(b"{}")

    manifest = _manifest(
        [
            {
                "id": "external-chat",
                "role": "chat",
                "source": {
                    "kind": "huggingface-model",
                    "repository": "owner/chat",
                    "revision": "abc123",
                },
                "paths": ["models/chat.gguf"],
                "bytes": len(chat_payload),
                "sha256": hashlib.sha256(chat_payload).hexdigest(),
                "profiles": ["chat"],
            },
            {
                "id": "project-json",
                "role": "ranker",
                "source": {"kind": "project-trained-json-model"},
                "paths": ["data/ranker.json"],
                "bytes": 2,
                "sha256": hashlib.sha256(b"{}").hexdigest(),
                "profiles": ["chat"],
            },
        ]
    )

    result = module.download_assets(
        manifest,
        profile="chat",
        root=project,
        external_models_dir=models,
        verify_hash=True,
    )

    assert result["ok"] is True
    assert result["summary"] == {"already_present": 2}
    assert result["assets"][0]["path"] == "models/chat.gguf"
    assert result["assets"][1]["path"] == "data/ranker.json"


def test_download_source_can_be_separate_from_scientific_provenance(tmp_path):
    module = _load_script()
    payload = b"project-checkpoint"
    asset = {
        "id": "project-checkpoint",
        "role": "checkpoint",
        "source": {"kind": "project-trained-checkpoint"},
        "download": {
            "kind": "huggingface-model",
            "repository": "qingzhouhh/Mat-AI-model",
            "revision": "9160926db05cac46cee0528a3612a918d8e36b8e",
            "artifacts": ["model.pt"],
        },
        "paths": ["models/model.pt"],
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "profiles": ["project_models"],
    }
    calls = []

    def fake_download(**kwargs):
        calls.append(kwargs)
        target = Path(kwargs["local_dir"]) / "model.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return kwargs["local_dir"]

    result = module.download_asset(
        asset,
        root=tmp_path,
        verify_hash=True,
        snapshot_download_fn=fake_download,
    )

    assert result["status"] == "ok"
    assert result["source"]["repository"] == "qingzhouhh/Mat-AI-model"
    assert calls[0]["allow_patterns"] == ["model.pt"]
    assert (tmp_path / "models" / "model.pt").read_bytes() == payload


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
    assert result["assets"][0]["status"] == "planned"
    assert result["assets"][0]["source"]["revision"] == "abc123"
    assert not (tmp_path / "deployment").exists()


def test_directory_download_omits_hugging_face_cache(tmp_path):
    module = _load_script()
    config = b'{"model": true}'
    asset = {
        "id": "vision-directory",
        "role": "vision",
        "source": {
            "kind": "huggingface-model",
            "repository": "owner/vision",
            "revision": "abc123",
        },
        "paths": ["models/vision"],
        "bytes": len(config),
        "profiles": ["full_demo"],
    }

    def fake_download(**kwargs):
        root = Path(kwargs["local_dir"])
        (root / "config.json").parent.mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_bytes(config)
        cache = root / ".cache" / "huggingface" / "download" / "state"
        cache.parent.mkdir(parents=True)
        cache.write_text("transient", encoding="utf-8")
        return kwargs["local_dir"]

    result = module.download_assets(
        _manifest([asset]),
        profile="full_demo",
        root=tmp_path,
        verify_hash=True,
        snapshot_download_fn=fake_download,
    )

    assert result["ok"] is True
    assert (tmp_path / "models" / "vision" / "config.json").read_bytes() == config
    assert not (tmp_path / "models" / "vision" / ".cache").exists()


def test_hash_mismatch_keeps_existing_target_when_force_is_not_used(tmp_path):
    module = _load_script()
    destination = tmp_path / "models" / "sample.pt"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"old")
    asset = {
        "id": "sample-checkpoint",
        "role": "test",
        "source": {
            "kind": "huggingface-model",
            "repository": "owner/model",
            "revision": "abc123",
        },
        "paths": ["models/sample.pt"],
        "bytes": len(b"expected"),
        "sha256": hashlib.sha256(b"expected").hexdigest(),
        "profiles": ["full_demo"],
    }

    result = module.download_assets(
        _manifest([asset]),
        profile="full_demo",
        root=tmp_path,
        verify_hash=True,
        snapshot_download_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("a conflicting file must not trigger a download")
        ),
    )

    assert result["accepted"] is False
    assert result["assets"][0]["status"] == "conflict"
    assert destination.read_bytes() == b"old"


def test_existing_fallback_path_is_reused_without_downloading_primary(tmp_path):
    module = _load_script()
    payload = b"verified-fallback-checkpoint"
    fallback = (
        tmp_path
        / "training_runs"
        / "foreground"
        / "checkpoint.pt"
    )
    fallback.parent.mkdir(parents=True)
    fallback.write_bytes(payload)
    asset = {
        "id": "foreground",
        "role": "segmentation",
        "source": {
            "kind": "huggingface-model",
            "repository": "owner/model",
            "revision": "abc123",
        },
        "paths": [
            "models/checkpoint.pt",
            "training_runs/foreground/checkpoint.pt",
        ],
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "profiles": ["full_demo"],
    }

    result = module.download_assets(
        _manifest([asset]),
        profile="full_demo",
        root=tmp_path,
        verify_hash=True,
        snapshot_download_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("a verified fallback path must not trigger a download")
        ),
    )

    assert result["ok"] is True
    assert result["assets"][0]["status"] == "already_present"
    assert result["assets"][0]["path"] == "training_runs/foreground/checkpoint.pt"
    assert not (tmp_path / "models" / "checkpoint.pt").exists()


def test_unpinned_revision_and_missing_source_are_reported(tmp_path):
    module = _load_script()
    assets = [
        {
            "id": "unpinned",
            "role": "chat",
            "source": {
                "kind": "huggingface-model",
                "repository": "owner/chat",
                "revision": "unrecorded-local-snapshot",
            },
            "paths": ["models/chat.gguf"],
            "profiles": ["chat"],
        },
        {
            "id": "no-public-source",
            "role": "local",
            "source": {"kind": "project-trained-checkpoint"},
            "paths": ["models/local.pt"],
            "profiles": ["chat"],
        },
    ]

    result = module.download_assets(
        _manifest(assets),
        profile="chat",
        root=tmp_path,
        allow_missing=True,
    )

    assert result["accepted"] is False
    assert result["summary"] == {"error": 1, "missing_source": 1}
    assert "revision is not pinned" in result["assets"][0]["detail"]


def test_real_manifest_pins_public_revisions_and_project_model_sources():
    payload = json.loads(
        (ROOT / "deploy" / "model_assets.manifest.json").read_text(encoding="utf-8")
    )
    assert "release_package" not in payload
    assert "project_models" in payload["profiles"]
    for asset in payload["assets"]:
        download = asset.get("download") or asset["source"]
        assert download["kind"] == "huggingface-model"
        assert download["revision"] != "unrecorded-local-snapshot"
        assert len(download["revision"]) == 40


def test_public_sample_checksums_match_committed_samples():
    sample_root = ROOT / "examples" / "sample_data"
    checksum_lines = (sample_root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(checksum_lines) == 4
    for line in checksum_lines:
        expected, relative = line.split("  ", 1)
        data = (sample_root / relative).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
