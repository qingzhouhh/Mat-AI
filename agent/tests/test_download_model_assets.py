from __future__ import annotations

import hashlib
import io
import importlib.util
import json
import tarfile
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


def _manifest(
    assets: list[dict],
    *,
    release_repo: str = "owner/private-assets",
    with_bundle: bool = False,
) -> dict:
    payload = {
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
    if with_bundle:
        payload["release_package"]["bundle"] = {
            "format": "tar.gz",
            "archive_path": "bundle/Mat-AI-model-assets-v2.tar.gz",
            "members_from_source_kinds": [
                "project-trained-checkpoint",
                "project-trained-json-model",
                "project-trained-model-artifact",
            ],
            "include_public_upstream_models": False,
            "include_unverified_upstream_weights": False,
        }
    return payload


def _write_tar_gz(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, mode="w:gz") as archive:
        for name, payload in sorted(members.items()):
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(payload))


def _bundled_assets() -> tuple[list[dict], dict[str, bytes]]:
    payloads = {
        "models/project.pt": b"project-checkpoint",
        "data/models/ranker.json": b'{"weights": [1]}',
    }
    assets = [
        {
            "id": "project-checkpoint",
            "role": "checkpoint",
            "source": {"kind": "project-trained-checkpoint"},
            "paths": ["models/project.pt"],
            "bytes": len(payloads["models/project.pt"]),
            "sha256": hashlib.sha256(payloads["models/project.pt"]).hexdigest(),
            "profiles": ["full_demo"],
        },
        {
            "id": "ranker",
            "role": "ranker",
            "source": {"kind": "project-trained-json-model"},
            "paths": ["data/models/ranker.json"],
            "bytes": len(payloads["data/models/ranker.json"]),
            "sha256": hashlib.sha256(payloads["data/models/ranker.json"]).hexdigest(),
            "profiles": ["full_demo"],
        },
    ]
    return assets, payloads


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
    payload = b"external-model"
    external_file = models / "chat.gguf"
    external_file.write_bytes(payload)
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
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "profiles": ["chat"],
            },
            {
                "id": "project-json",
                "role": "ranker",
                "source": {"kind": "project-trained-json-model"},
                "paths": ["data/ranker.json"],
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


def test_local_release_archive_installs_verified_bundle(tmp_path):
    module = _load_script()
    assets, payloads = _bundled_assets()
    manifest = _manifest(assets, with_bundle=True)
    archive = tmp_path / "Mat-AI-model-assets-v2.tar.gz"
    _write_tar_gz(archive, payloads)
    deployment = tmp_path / "deployment"

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        local_release_archive=archive,
        verify_hash=True,
    )

    assert result["accepted"] is True
    assert result["ok"] is True
    assert result["summary"] == {"ok": 2}
    assert result["bundle"]["archive_source"] == "local"
    assert result["bundle"]["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert all(
        asset["source"]["kind"] == "project-release-bundle"
        for asset in result["assets"]
    )
    for relative, expected in payloads.items():
        assert (deployment / relative).read_bytes() == expected


def test_project_release_downloads_bundle_once_and_verifies_checksums(tmp_path):
    module = _load_script()
    assets, payloads = _bundled_assets()
    manifest = _manifest(assets, with_bundle=True)
    archive_relative = "bundle/Mat-AI-model-assets-v2.tar.gz"
    source_archive = tmp_path / "source.tar.gz"
    _write_tar_gz(source_archive, payloads)
    archive_bytes = source_archive.read_bytes()
    archive_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    calls: list[dict] = []

    def fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        local_dir = Path(kwargs["local_dir"])
        target = local_dir / archive_relative
        target.parent.mkdir(parents=True)
        target.write_bytes(archive_bytes)
        (local_dir / "SHA256SUMS").write_text(
            f"{archive_sha256}  {archive_relative}\n", encoding="utf-8"
        )
        return str(local_dir)

    deployment = tmp_path / "deployment"
    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        snapshot_download_fn=fake_snapshot_download,
    )

    assert result["accepted"] is True
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "owner/private-assets"
    assert calls[0]["revision"] == "release-v1"
    assert calls[0]["allow_patterns"] == [archive_relative, "SHA256SUMS"]
    assert result["bundle"]["sha256_verified"] is True
    assert result["bundle"]["sha256"] == archive_sha256
    for relative, expected in payloads.items():
        assert (deployment / relative).read_bytes() == expected


def test_bundle_dry_run_reports_archive_without_network_or_directories(tmp_path):
    module = _load_script()
    assets, _ = _bundled_assets()
    manifest = _manifest(assets, with_bundle=True)
    deployment = tmp_path / "deployment"

    def unexpected_download(**kwargs):
        raise AssertionError("dry-run must not download")

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        dry_run=True,
        snapshot_download_fn=unexpected_download,
    )

    assert result["accepted"] is True
    assert result["summary"] == {"planned": 2}
    assert result["bundle"]["archive"] == "bundle/Mat-AI-model-assets-v2.tar.gz"
    assert not deployment.exists()


def test_bundle_archive_rejects_traversal_and_symlink_members(tmp_path):
    module = _load_script()
    traversal = tmp_path / "traversal.tar.gz"
    _write_tar_gz(traversal, {"../escape.pt": b"escape"})
    with pytest.raises(module.ModelAssetError, match="unsafe model bundle member"):
        module._extract_bundle_archive(traversal, tmp_path / "traversal-out")

    symlink = tmp_path / "symlink.tar.gz"
    with tarfile.open(symlink, mode="w:gz") as archive:
        info = tarfile.TarInfo(name="models/link.pt")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        archive.addfile(info)
    with pytest.raises(module.ModelAssetError, match="unsupported model bundle member type"):
        module._extract_bundle_archive(symlink, tmp_path / "symlink-out")


def test_bundle_hash_mismatch_keeps_target_and_cannot_be_allowed_missing(tmp_path):
    module = _load_script()
    assets, _ = _bundled_assets()
    manifest = _manifest(assets, with_bundle=True)
    archive = tmp_path / "tampered.tar.gz"
    tampered = {
        "models/project.pt": b"tampered-checkpoint",
        "data/models/ranker.json": b'{"weights": [1]}',
    }
    _write_tar_gz(archive, tampered)
    deployment = tmp_path / "deployment"
    target = deployment / "models" / "project.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        local_release_archive=archive,
        force=True,
        allow_missing=True,
    )

    assert result["accepted"] is False
    assert result["summary"] == {"error": 2}
    assert target.read_bytes() == b"old"
    assert "integrity check" in result["assets"][0]["detail"]


def test_remote_bundle_requires_checksum_manifest(tmp_path):
    module = _load_script()
    assets, payloads = _bundled_assets()
    manifest = _manifest(assets, with_bundle=True)
    archive_relative = "bundle/Mat-AI-model-assets-v2.tar.gz"

    def fake_snapshot_download(**kwargs):
        local_dir = Path(kwargs["local_dir"])
        target = local_dir / archive_relative
        target.parent.mkdir(parents=True)
        _write_tar_gz(target, payloads)
        return str(local_dir)

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=tmp_path / "deployment",
        snapshot_download_fn=fake_snapshot_download,
        allow_missing=True,
    )

    assert result["accepted"] is False
    assert result["summary"] == {"error": 2}
    assert "SHA256SUMS" in result["assets"][0]["detail"]


def test_bundle_policy_rejects_public_upstream_kind_when_disabled():
    module = _load_script()
    assets, _ = _bundled_assets()
    manifest = _manifest(assets, with_bundle=True)
    manifest["release_package"]["bundle"]["members_from_source_kinds"] = [
        "huggingface-model"
    ]

    with pytest.raises(module.ModelAssetError, match="public upstream models"):
        module._bundle_settings(manifest)


def test_bundle_policy_allows_explicit_unverified_weights_and_model_artifacts(tmp_path):
    module = _load_script()
    payloads = {
        "models/axis.pt": b"axis-checkpoint",
        "models/band_gap_rf.pkl": b"band-gap-forest",
    }
    assets = [
        {
            "id": "axis",
            "role": "axis",
            "source": {"kind": "project-adapted-upstream-checkpoint"},
            "paths": ["models/axis.pt"],
            "bytes": len(payloads["models/axis.pt"]),
            "sha256": hashlib.sha256(payloads["models/axis.pt"]).hexdigest(),
            "profiles": ["full_demo"],
        },
        {
            "id": "band-gap",
            "role": "band-gap",
            "source": {"kind": "project-trained-model-artifact"},
            "paths": ["models/band_gap_rf.pkl"],
            "bytes": len(payloads["models/band_gap_rf.pkl"]),
            "sha256": hashlib.sha256(payloads["models/band_gap_rf.pkl"]).hexdigest(),
            "profiles": ["full_demo"],
        },
    ]
    manifest = _manifest(assets, with_bundle=True)
    manifest["release_package"]["bundle"]["members_from_source_kinds"] = [
        "project-adapted-upstream-checkpoint",
        "project-trained-model-artifact",
    ]
    manifest["release_package"]["bundle"]["include_unverified_upstream_weights"] = True
    archive = tmp_path / "Mat-AI-model-assets-v2.tar.gz"
    _write_tar_gz(archive, payloads)
    deployment = tmp_path / "deployment"

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        local_release_archive=archive,
        verify_hash=True,
    )

    assert result["ok"] is True
    assert result["summary"] == {"ok": 2}
    for relative, expected in payloads.items():
        assert (deployment / relative).read_bytes() == expected
        assert result["assets"][[a["path"] for a in result["assets"]].index(relative)]["source"]["kind"] == "project-release-bundle"


def test_remote_bundle_is_skipped_when_all_members_already_exist(tmp_path):
    module = _load_script()
    assets, payloads = _bundled_assets()
    manifest = _manifest(assets, with_bundle=True)
    deployment = tmp_path / "deployment"
    for relative, payload in payloads.items():
        target = deployment / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

    def unexpected_download(**kwargs):
        raise AssertionError("complete local project assets must not trigger a bundle download")

    result = module.download_assets(
        manifest,
        profile="full_demo",
        root=deployment,
        verify_hash=True,
        snapshot_download_fn=unexpected_download,
    )

    assert result["ok"] is True
    assert result["summary"] == {"already_present": 2}
    assert "bundle" not in result


def test_real_manifest_pins_public_revisions_and_release_repository():
    payload = json.loads((ROOT / "deploy" / "model_assets.manifest.json").read_text(encoding="utf-8"))
    assert payload["release_package"]["repository"] == "qingzhouhh/Mat-AI-model-assets"
    assert payload["release_package"]["revision"] == "main"
    assert payload["release_package"]["visibility"] == "private-until-verified"
    assert payload["release_package"]["bundle"]["format"] == "tar.gz"
    assert (
        payload["release_package"]["bundle"]["archive_path"]
        == "bundle/Mat-AI-model-assets-v2.tar.gz"
    )
    assert payload["release_package"]["bundle"]["include_public_upstream_models"] is False
    assert payload["release_package"]["bundle"]["include_unverified_upstream_weights"] is True
    assert "project-adapted-upstream-checkpoint" in payload["release_package"]["included_source_kinds"]
    assert "project-trained-model-artifact" in payload["release_package"]["included_source_kinds"]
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
