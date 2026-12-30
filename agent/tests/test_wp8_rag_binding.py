from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

from mcp_servers import literature
from matcurvs_patch.runtime.model_bindings import (
    bind_rag_runtime_models,
    bind_runtime_model,
)


ROOT = Path(__file__).resolve().parents[2]


def test_rag_config_and_manifest_resolve_to_the_same_real_directories() -> None:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

    bindings = bind_rag_runtime_models(ROOT, config)

    embedding = bindings["embedding"]
    reranker = bindings["reranker"]
    assert embedding.ok is True
    assert reranker.ok is True
    assert embedding.asset_id == "rag-qwen3-embedding-0-6b"
    assert reranker.asset_id == "rag-bge-reranker-v2-m3"
    assert Path(embedding.resolved_path).is_dir()
    assert Path(reranker.resolved_path).is_dir()
    assert embedding.manifest_paths == ("models/Qwen3-Embedding-0.6B",)
    assert reranker.manifest_paths == ("models/BAAI-bge-reranker-v2-m3",)
    assert embedding.manifest_revision
    assert reranker.manifest_revision
    assert embedding.resolution_source == "manifest_plus_runtime_config_storage_root"
    assert reranker.resolution_source == "manifest_plus_runtime_config_storage_root"


def test_runtime_binding_uses_manifest_relative_path_under_external_storage(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    external = tmp_path / "external-models"
    model_dir = external / "demo-model"
    model_dir.mkdir(parents=True)
    manifest = {
        "assets": [{
            "id": "rag-demo",
            "paths": ["models/demo-model"],
            "source": {"repository": "example/demo", "revision": "abc123"},
            "license": {"spdx": "Apache-2.0"},
        }]
    }
    manifest_path = project / "deploy/model_assets.manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    binding = bind_runtime_model(
        project,
        model_dir,
        asset_id="rag-demo",
        config_key="retrieval.embedding_model",
    )

    assert binding.ok is True
    assert binding.resolved_path == str(model_dir.resolve())
    assert binding.manifest_revision == "abc123"
    assert binding.license_spdx == "Apache-2.0"


def test_missing_bound_rag_model_reports_explicit_degradation() -> None:
    literature._SEMANTIC_CACHE.clear()
    cfg = {
        "retrieval": {
            "use_dense": True,
            "use_reranker": False,
            "semantic_index_dir": "data/semantic_index_qwen3_0.6b",
            "embedding_model": "/tmp/mat-ai-model-does-not-exist/Qwen3-Embedding-0.6B",
            "reranker_model": "unused",
        }
    }
    with (
        mock.patch("torch.cuda.is_available", return_value=False),
        mock.patch.dict(
            "os.environ",
            {"MATERIAL_AGENT_ALLOW_CPU_SEMANTIC_RETRIEVAL": "true"},
            clear=False,
        ),
    ):
        components, status = literature._semantic_components(cfg)
    assert components == (None, None, None)
    assert status["degraded"] is True
    assert status["degradation_reasons"] == ["embedding_model_missing"]
    assert status["retrieval_mode"] == "bm25_only"
