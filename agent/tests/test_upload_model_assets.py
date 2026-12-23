from __future__ import annotations

import hashlib
import importlib.util
import json
import tarfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "upload_model_assets.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("upload_model_assets", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest(assets: list[dict]) -> dict:
    return {
        "schema_version": "materials-agent/model-assets/v1",
        "release_package": {
            "repository": "owner/private-assets",
            "revision": "main",
            "included_source_kinds": [
                "project-trained-checkpoint",
                "project-trained-json-model",
                "project-trained-model-artifact",
            ],
        },
        "assets": assets,
    }


def test_plan_selects_only_project_assets_and_uses_release_destination(tmp_path):
    module = _load_script()
    checkpoint = tmp_path / "training_runs" / "run" / "checkpoint.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    small_model = tmp_path / "data" / "models" / "ranker.json"
    small_model.parent.mkdir(parents=True)
    small_model.write_bytes(b'{"weights": [1]}')

    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt", "training_runs/run/checkpoint.pt"],
                "bytes": len(b"checkpoint"),
                "sha256": hashlib.sha256(b"checkpoint").hexdigest(),
                "license": {"spdx": "UNVERIFIED"},
            },
            {
                "id": "ranker",
                "role": "ranker",
                "source": {"kind": "project-trained-json-model"},
                "paths": ["data/models/ranker.json"],
                "bytes": len(b'{"weights": [1]}'),
                "sha256": hashlib.sha256(b'{"weights": [1]}').hexdigest(),
                "license": {"spdx": "UNVERIFIED"},
            },
            {
                "id": "public-upstream",
                "role": "upstream",
                "source": {"kind": "huggingface-model"},
                "paths": ["models/upstream.gguf"],
            },
            {
                "id": "unverified-upstream-weights",
                "role": "axis",
                "source": {"kind": "project-adapted-upstream-checkpoint"},
                "paths": ["models/axis.pt"],
            },
        ]
    )

    plan, files = module.build_upload_plan(manifest, root=tmp_path)

    assert plan["ok"] is True
    assert plan["repository"] == "owner/private-assets"
    assert plan["private"] is True
    assert plan["asset_count"] == 2
    assert [asset["id"] for asset in plan["assets"]] == ["foreground", "ranker"]
    assert plan["assets"][0]["source"] == "training_runs/run/checkpoint.pt"
    assert plan["assets"][0]["repo_path"] == "models/foreground.pt"
    assert [item["repo_path"] for item in files] == [
        "models/foreground.pt",
        "data/models/ranker.json",
    ]


def test_plan_uses_external_models_dir_for_models_paths(tmp_path):
    module = _load_script()
    project = tmp_path / "project"
    external = tmp_path / "models-store"
    project.mkdir()
    external.mkdir()
    payload = b"external-checkpoint"
    (external / "foreground.pt").write_bytes(payload)
    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt"],
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ]
    )

    plan, files = module.build_upload_plan(
        manifest,
        root=project,
        external_models_dir=external,
    )

    assert plan["ok"] is True
    assert files[0]["source"] == "models/foreground.pt"
    assert files[0]["sha256"] == hashlib.sha256(payload).hexdigest()


def test_plan_blocks_hash_mismatch(tmp_path):
    module = _load_script()
    target = tmp_path / "models" / "foreground.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"tampered")
    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt"],
                "bytes": len(b"tampered"),
                "sha256": hashlib.sha256(b"expected").hexdigest(),
            }
        ]
    )

    plan, files = module.build_upload_plan(manifest, root=tmp_path)

    assert plan["ok"] is False
    assert files == []
    assert plan["assets"][0]["status"] == "error"
    assert "SHA-256 mismatch" in plan["assets"][0]["detail"]


def test_execute_upload_creates_private_repo_and_single_commit(tmp_path):
    module = _load_script()
    target = tmp_path / "models" / "foreground.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"foreground")
    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt"],
                "bytes": len(b"foreground"),
                "sha256": hashlib.sha256(b"foreground").hexdigest(),
                "license": {"spdx": "UNVERIFIED"},
            }
        ]
    )
    plan, files = module.build_upload_plan(manifest, root=tmp_path)

    class FakeApi:
        def __init__(self):
            self.repo_request = None
            self.commit_request = None

        def create_repo(self, **kwargs):
            self.repo_request = kwargs

        def create_commit(self, **kwargs):
            self.commit_request = kwargs
            return {"commit_url": "https://example.invalid/commit"}

    api = FakeApi()

    def operation_factory(**kwargs):
        return kwargs

    result = module.execute_upload_plan(
        plan,
        files,
        api=api,
        operation_factory=operation_factory,
        bundle_output=tmp_path / "Mat-AI-model-assets-v2.tar.gz",
    )

    assert result["ok"] is True
    assert result["uploaded"] is True
    assert api.repo_request["private"] is True
    assert api.repo_request["exist_ok"] is True
    repo_paths = [item["path_in_repo"] for item in api.commit_request["operations"]]
    assert repo_paths == [
        "bundle/Mat-AI-model-assets-v2.tar.gz",
        "README.md",
        "MODEL_CARD.md",
        "LICENSE_AND_PROVENANCE.md",
        "RELEASE_MANIFEST.json",
        "SHA256SUMS",
    ]
    archive_path = tmp_path / "Mat-AI-model-assets-v2.tar.gz"
    with tarfile.open(archive_path, mode="r:gz") as archive:
        members = archive.getmembers()
        assert [member.name for member in members] == ["models/foreground.pt"]
        extracted = archive.extractfile(members[0])
        assert extracted is not None
        assert extracted.read() == b"foreground"


def test_bundle_archive_is_deterministic_and_rejects_unsafe_members(tmp_path):
    module = _load_script()
    payload = b"deterministic-checkpoint"
    source = tmp_path / "training_runs" / "run" / "checkpoint.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(payload)
    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt", "training_runs/run/checkpoint.pt"],
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ]
    )
    plan, files = module.build_upload_plan(manifest, root=tmp_path)
    first = module.build_bundle_archive(plan, files, tmp_path / "first.tar.gz")
    second = module.build_bundle_archive(plan, files, tmp_path / "second.tar.gz")

    assert first["sha256"] == second["sha256"]
    assert (tmp_path / "first.tar.gz").read_bytes() == (tmp_path / "second.tar.gz").read_bytes()
    assert module._safe_archive_member_name("../escape.pt") is None
    assert module._safe_archive_member_name("/absolute.pt") is None
    assert module._safe_archive_member_name("models\\escape.pt") is None


def test_execute_upload_rejects_download_mirror_endpoint(monkeypatch, tmp_path):
    module = _load_script()
    target = tmp_path / "models" / "foreground.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"foreground")
    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt"],
                "bytes": len(b"foreground"),
                "sha256": hashlib.sha256(b"foreground").hexdigest(),
            }
        ]
    )
    plan, files = module.build_upload_plan(manifest, root=tmp_path)
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")

    result = module.execute_upload_plan(plan, files)

    assert result["ok"] is False
    assert result["uploaded"] is False
    assert "downloads only" in result["error"]


def test_execute_upload_blocks_existing_public_repository(tmp_path):
    module = _load_script()
    target = tmp_path / "models" / "foreground.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"foreground")
    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt"],
                "bytes": len(b"foreground"),
                "sha256": hashlib.sha256(b"foreground").hexdigest(),
            }
        ]
    )
    plan, files = module.build_upload_plan(manifest, root=tmp_path)

    class FakeRepoInfo:
        private = False

    class FakeApi:
        def create_repo(self, **kwargs):
            return None

        def repo_info(self, **kwargs):
            return FakeRepoInfo()

        def create_commit(self, **kwargs):
            raise AssertionError("commit must not run for a public repository")

    result = module.execute_upload_plan(
        plan,
        files,
        api=FakeApi(),
        operation_factory=lambda **kwargs: kwargs,
    )

    assert result["ok"] is False
    assert result["uploaded"] is False
    assert "changed back to private" in result["error"]


def test_bundle_policy_blocks_upstream_kind_when_flag_is_disabled(tmp_path):
    module = _load_script()
    target = tmp_path / "models" / "axis.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"axis")
    manifest = _manifest(
        [
            {
                "id": "axis",
                "role": "axis",
                "source": {"kind": "project-adapted-upstream-checkpoint"},
                "paths": ["models/axis.pt"],
                "bytes": len(b"axis"),
                "sha256": hashlib.sha256(b"axis").hexdigest(),
            }
        ]
    )
    manifest["release_package"]["bundle"] = {
        "members_from_source_kinds": ["project-adapted-upstream-checkpoint"],
        "include_public_upstream_models": False,
        "include_unverified_upstream_weights": False,
    }

    with pytest.raises(ValueError, match="unverified upstream weights"):
        module.build_upload_plan(manifest, root=tmp_path)


def test_bundle_policy_allows_explicit_private_adapted_and_model_artifacts(tmp_path):
    module = _load_script()
    axis = tmp_path / "models" / "axis.pt"
    band_gap = tmp_path / "models" / "band_gap_rf.pkl"
    axis.parent.mkdir(parents=True)
    axis.write_bytes(b"axis")
    band_gap.write_bytes(b"forest")
    manifest = _manifest(
        [
            {
                "id": "axis",
                "role": "axis",
                "source": {"kind": "project-adapted-upstream-checkpoint"},
                "paths": ["models/axis.pt"],
                "bytes": len(b"axis"),
                "sha256": hashlib.sha256(b"axis").hexdigest(),
                "license": {"spdx": "UNVERIFIED"},
            },
            {
                "id": "band-gap",
                "role": "band-gap",
                "source": {"kind": "project-trained-model-artifact"},
                "paths": ["models/band_gap_rf.pkl"],
                "bytes": len(b"forest"),
                "sha256": hashlib.sha256(b"forest").hexdigest(),
                "license": {"spdx": "UNVERIFIED"},
            },
        ]
    )
    manifest["release_package"]["bundle"] = {
        "members_from_source_kinds": [
            "project-adapted-upstream-checkpoint",
            "project-trained-model-artifact",
        ],
        "include_public_upstream_models": False,
        "include_unverified_upstream_weights": True,
    }

    plan, files = module.build_upload_plan(manifest, root=tmp_path)

    assert plan["ok"] is True
    assert plan["private"] is True
    assert [asset["id"] for asset in plan["assets"]] == ["axis", "band-gap"]
    assert [item["repo_path"] for item in files] == [
        "models/axis.pt",
        "models/band_gap_rf.pkl",
    ]


def test_real_manifest_private_bundle_selects_expected_assets_only():
    module = _load_script()
    manifest = module.load_manifest(module.DEFAULT_MANIFEST)

    selected = module.select_project_assets(manifest)
    selected_ids = {asset["id"] for asset in selected}
    bundle = manifest["release_package"]["bundle"]

    assert bundle["archive_path"] == "bundle/Mat-AI-model-assets-v2.tar.gz"
    assert bundle["include_public_upstream_models"] is False
    assert bundle["include_unverified_upstream_weights"] is True
    assert selected_ids == {
        "matcurvs-axis-yolo",
        "matcurvs-legend-yolo",
        "project-foreground-hybrid",
        "project-instance-router",
        "evidence-fusion-ranker-v3",
        "curve-connection-scorer-v1",
        "band-gap-rf-model",
        "band-gap-rf-metadata",
    }
    assert all(asset["source"]["kind"] != "huggingface-model" for asset in selected)


def test_execute_upload_omits_local_paths_from_release_metadata(tmp_path):
    module = _load_script()
    target = tmp_path / "models" / "foreground.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"foreground")
    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt"],
                "bytes": len(b"foreground"),
                "sha256": hashlib.sha256(b"foreground").hexdigest(),
            }
        ]
    )
    plan, files = module.build_upload_plan(manifest, root=tmp_path)
    captured: dict[str, str] = {}

    class FakeApi:
        def create_repo(self, **kwargs):
            return None

        def create_commit(self, **kwargs):
            for operation in kwargs["operations"]:
                if operation["path_in_repo"] != result_archive_path:
                    captured[operation["path_in_repo"]] = Path(
                        operation["path_or_fileobj"]
                    ).read_text(encoding="utf-8")
            return {"commit_url": "https://example.invalid/commit"}

    result_archive_path = plan["bundle"]["archive_path"]
    result = module.execute_upload_plan(
        plan,
        files,
        api=FakeApi(),
        operation_factory=lambda **kwargs: kwargs,
    )

    assert result["ok"] is True
    assert "local_path" not in result["archive"]
    assert "source_path" not in result["archive"]
    release_manifest = json.loads(captured["RELEASE_MANIFEST.json"])
    assert "local_path" not in release_manifest["bundle"]["archive"]
    assert "source_path" not in release_manifest["bundle"]["archive"]
    assert release_manifest["bundle"]["archive"]["sha256"] == result["archive"]["sha256"]
    assert result["archive"]["sha256"] in captured["MODEL_CARD.md"]


def test_execute_upload_requires_https_official_endpoint(monkeypatch, tmp_path):
    module = _load_script()
    target = tmp_path / "models" / "foreground.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"foreground")
    manifest = _manifest(
        [
            {
                "id": "foreground",
                "role": "foreground",
                "source": {"kind": "project-trained-checkpoint"},
                "paths": ["models/foreground.pt"],
                "bytes": len(b"foreground"),
                "sha256": hashlib.sha256(b"foreground").hexdigest(),
            }
        ]
    )
    plan, files = module.build_upload_plan(manifest, root=tmp_path)
    monkeypatch.setenv("HF_ENDPOINT", "http://huggingface.co")

    result = module.execute_upload_plan(plan, files)

    assert result["ok"] is False
    assert result["uploaded"] is False
    assert "official https://huggingface.co" in result["error"]
