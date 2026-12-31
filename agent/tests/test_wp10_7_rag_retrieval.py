from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from agent.retriever import build_index, load_index_cached
from agent.semantic_retrieval import (
    DenseIndex,
    DenseIndexIntegrityError,
    build_dense_index,
)
from matcurvs_patch.model_optimization.rag_retrieval_optimization import (
    ModelFactories,
    apply_metadata_filter,
    audit_index_consistency,
    bind_result_citation,
    build_controlled_queries,
    deduplicate_ranked_chunks,
    evaluate_ranked_results,
    load_rag_retrieval_contract,
    verify_result_citation,
    weighted_reciprocal_rank_fusion,
    write_wp10_7_rag_retrieval,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_wp10_7_contract_keeps_human_gold_and_release_closed() -> None:
    _, config = load_rag_retrieval_contract(PROJECT_ROOT)

    assert config["scope"]["human_gold_available"] is False
    assert config["scope"]["controlled_reference_kind"].endswith(
        "not_human_gold"
    )
    assert config["claim_boundaries"] == {
        "human_gold_claimed": False,
        "independent_relevance_gold_available": False,
        "scientific_validation_complete": False,
        "model_promotion_allowed": False,
        "production_retrieval_modified": False,
        "release_ready": False,
        "wp10_8_started": False,
    }
    assert config["candidate_gate"]["candidate_arm_id"] in {
        item["arm_id"] for item in config["arms"]
    }
    assert config["candidate_gate"]["minimum_recall_ratio_to_baseline"] == 1.0


def test_weighted_rrf_respects_fusion_weight_order() -> None:
    bm25 = ["a", "b", "c"]
    dense = ["c", "b", "a"]

    equal = dict(weighted_reciprocal_rank_fusion([
        (bm25, 0.5),
        (dense, 0.5),
    ]))
    dense_heavy = dict(weighted_reciprocal_rank_fusion([
        (bm25, 0.2),
        (dense, 0.8),
    ]))
    bm25_heavy = dict(weighted_reciprocal_rank_fusion([
        (bm25, 0.8),
        (dense, 0.2),
    ]))

    assert equal["a"] == pytest.approx(equal["c"])
    assert dense_heavy["c"] > dense_heavy["a"]
    assert bm25_heavy["a"] > bm25_heavy["c"]


def test_metadata_filter_fails_closed_for_missing_fields() -> None:
    chunk = {
        "year": 2021,
        "journal": "硅酸盐学报",
        "doi": "10.1234/example",
        "title": "Garnet phosphor study",
    }

    assert apply_metadata_filter(
        chunk,
        {
            "year_min": 2020,
            "journal_contains": "学报",
            "has_doi": True,
        },
    )
    with pytest.raises(ValueError, match="unsupported metadata filters"):
        apply_metadata_filter(chunk, {"authors_contains": "Zhang"})

    missing = dict(chunk)
    missing.pop("journal")
    assert not apply_metadata_filter(
        missing,
        {"journal_contains": "硅酸盐"},
    )


def test_exact_text_deduplication_keeps_highest_ranked_evidence() -> None:
    chunks = {
        1: {"chunk_id": 1, "text": "Same evidence", "source": "/a.md"},
        2: {"chunk_id": 2, "text": " same   evidence ", "source": "/b.md"},
        3: {"chunk_id": 3, "text": "Other evidence", "source": "/c.md"},
    }

    ids, diagnostics = deduplicate_ranked_chunks(
        [1, 2, 3],
        chunks,
        policy="exact_text",
    )

    assert ids == [1, 3]
    assert diagnostics["removed_count"] == 1


def test_rank_metrics_do_not_double_count_duplicate_evidence_groups() -> None:
    rows = [
        {"evidence_group_id": "x", "citation_valid": True},
        {"evidence_group_id": "a", "citation_valid": True},
        {"evidence_group_id": "a", "citation_valid": True},
        {"evidence_group_id": "b", "citation_valid": True},
    ]

    metrics = evaluate_ranked_results(
        rows,
        relevant_evidence_groups={"a", "b"},
        k_values=[1, 3, 4],
    )

    assert metrics["recall_at_3"] == pytest.approx(0.5)
    assert metrics["mrr_at_3"] == pytest.approx(0.5)
    assert metrics["recall_at_4"] == pytest.approx(1.0)
    assert metrics["evidence_hit_at_1"] == 0.0
    assert metrics["citation_accuracy"] == 1.0


def test_citation_binding_validates_tampering_without_leaking_paths() -> None:
    chunk = {
        "chunk_id": 7,
        "text": "Quantum materials evidence",
        "source": "/root/private/paper.md",
        "title": "Paper",
        "year": 2024,
    }

    citation = bind_result_citation(chunk)
    assert verify_result_citation(citation, chunk)["ok"] is True
    assert "/root/" not in json.dumps(citation, ensure_ascii=False)

    tampered = dict(citation)
    tampered["text_sha256"] = "0" * 64
    verification = verify_result_citation(tampered, chunk)
    assert verification["ok"] is False
    assert "citation_mismatch:text_sha256" in verification["errors"]


def test_index_audit_reports_missing_dense_and_duplicate_text() -> None:
    chunks = [
        {
            "chunk_id": 0,
            "text": "same   text",
            "source": "/a.md",
            "title": "Same",
        },
        {
            "chunk_id": 1,
            "text": "same text",
            "source": "/b.md",
            "title": "Same",
        },
        {
            "chunk_id": 2,
            "text": "unique text",
            "source": "/b.md",
            "title": "Other",
        },
    ]
    dense = {
        "chunk_ids": [0, 1],
        "sources": ["/a.md", "/b.md"],
        "dimension": 4,
        "metric": "cosine",
    }
    dense_embeddings = np.ones((2, 4), dtype=np.float32)
    dense_embeddings[1, :] = np.nan

    audit = audit_index_consistency(
        chunks,
        dense,
        dense_embeddings.shape,
        dense_embeddings=dense_embeddings,
    )

    assert audit["comparison"]["missing_dense_chunk_ids"] == [2]
    assert audit["comparison"]["index_consistency_verified"] is False
    assert audit["dense"]["numeric_integrity"][
        "nonfinite_vector_count"
    ] == 1
    assert audit["duplicates"]["normalized_text_duplicate_group_count"] == 1
    assert audit["duplicates"]["cross_source_duplicate_group_count"] == 1


@pytest.mark.parametrize(
    ("embeddings", "metadata_patch", "expected_reason"),
    [
        (
            np.asarray([[1.0, 0.0], [np.nan, 1.0]], dtype=np.float32),
            {},
            "nonfinite_embeddings",
        ),
        (
            np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
            {},
            "zero_norm_embeddings",
        ),
        (
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            {"dimension": 3},
            "metadata_dimension_mismatch",
        ),
        (
            np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            {"count": 1},
            "metadata_count_mismatch",
        ),
    ],
)
def test_dense_index_loader_fails_closed_for_corrupt_vector_contract(
    tmp_path: Path,
    embeddings: np.ndarray,
    metadata_patch: dict[str, object],
    expected_reason: str,
) -> None:
    index_dir = tmp_path / "dense"
    index_dir.mkdir()
    np.save(index_dir / "embeddings.npy", embeddings)
    metadata: dict[str, object] = {
        "count": 2,
        "dimension": 2,
        "chunk_ids": [10, 11],
        "sources": ["a.md", "b.md"],
    }
    metadata.update(metadata_patch)
    (index_dir / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(DenseIndexIntegrityError) as raised:
        DenseIndex(index_dir)

    assert expected_reason in raised.value.reason_codes


def test_dense_index_builder_rejects_invalid_vectors_before_commit(
    tmp_path: Path,
) -> None:
    class InvalidEmbedder:
        model_path = "fixture-embedding-model"

        def embed(self, texts, *, is_query=False, batch_size=16):
            rows = len(list(texts))
            return np.full((rows, 4), np.nan, dtype=np.float32)

    output = tmp_path / "dense"
    chunks = [
        {"chunk_id": 1, "text": "first", "source": "a.md"},
        {"chunk_id": 2, "text": "second", "source": "b.md"},
    ]

    with pytest.raises(DenseIndexIntegrityError, match="nonfinite_embeddings"):
        build_dense_index(chunks, InvalidEmbedder(), output)  # type: ignore[arg-type]

    assert not (output / "embeddings.npy").exists()
    assert not (output / "metadata.json").exists()


def test_dense_index_builder_writes_verified_metadata(tmp_path: Path) -> None:
    class ValidEmbedder:
        model_path = "fixture-embedding-model"

        def embed(self, texts, *, is_query=False, batch_size=16):
            rows = len(list(texts))
            values = np.zeros((rows, 4), dtype=np.float32)
            values[:, 0] = 1.0
            return values

    output = tmp_path / "dense"
    chunks = [
        {"chunk_id": 1, "text": "first", "source": "a.md"},
        {"chunk_id": 2, "text": "second", "source": "b.md"},
    ]

    metadata = build_dense_index(
        chunks,
        ValidEmbedder(),  # type: ignore[arg-type]
        output,
    )
    loaded = DenseIndex(output)

    assert metadata["integrity"]["verified"] is True
    assert metadata["integrity"]["nonfinite_vector_count"] == 0
    assert metadata["integrity"]["zero_norm_vector_count"] == 0
    assert loaded.integrity["verified"] is True


def test_controlled_queries_resolve_from_real_corpus_without_paths() -> None:
    _, config = load_rag_retrieval_contract(PROJECT_ROOT)
    index = load_index_cached(PROJECT_ROOT / "data/index.json")
    dense = json.loads(
        (PROJECT_ROOT / "data/semantic_index_qwen3_0.6b/metadata.json").read_text()
    )

    queries = build_controlled_queries(
        index["chunks"],
        set(dense["chunk_ids"]),
        config,
    )

    assert len(queries) == 12
    assert all(item["dense_target_coverage"] == 1.0 for item in queries)
    assert all("/root/" not in item["query"] for item in queries)


class _FakeEmbedder:
    def embed(self, texts, *, is_query=False, batch_size=16):
        rows = []
        for _ in texts:
            rows.append([1.0, 0.0, 0.0, 0.0])
        return np.asarray(rows, dtype=np.float32)


class _FakeReranker:
    max_length = 512

    def score(self, query, passages, *, batch_size=16):
        return [0.9 if "target" in text.lower() else 0.1 for text in passages]


def _write_fixture_project(
    root: Path,
    *,
    allow_isolated_rebuild: bool = False,
) -> tuple[Path, ModelFactories]:
    (root / "deploy").mkdir(parents=True)
    (root / "models/embed").mkdir(parents=True)
    (root / "models/rerank").mkdir(parents=True)
    (root / "data/dense").mkdir(parents=True)
    (root / "configs").mkdir()

    embed_weight = root / "models/embed/model.safetensors"
    rerank_weight = root / "models/rerank/model.safetensors"
    embed_weight.write_bytes(b"embedding-weight")
    rerank_weight.write_bytes(b"reranker-weight")

    manifest = {
        "assets": [
            {
                "id": "rag-qwen3-embedding-0-6b",
                "paths": ["models/embed"],
                "source": {
                    "repository": "Qwen/Qwen3-Embedding-0.6B",
                    "revision": "rev-embed",
                },
                "license": {"spdx": "Apache-2.0"},
            },
            {
                "id": "rag-bge-reranker-v2-m3",
                "paths": ["models/rerank"],
                "source": {
                    "repository": "BAAI/bge-reranker-v2-m3",
                    "revision": "rev-rerank",
                },
                "license": {"spdx": "Apache-2.0"},
            },
        ]
    }
    (root / "deploy/model_assets.manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    runtime_config = {
        "paths": {"index_file": "data/index.json"},
        "retrieval": {
            "embedding_model": "models/embed",
            "reranker_model": "models/rerank",
            "semantic_index_dir": "data/dense",
            "use_dense": True,
            "use_reranker": True,
            "coarse_k": 10,
            "rerank_k": 5,
        },
    }
    (root / "config.json").write_text(
        json.dumps(runtime_config),
        encoding="utf-8",
    )
    chunks = [
        {
            "chunk_id": 0,
            "text": "target material evidence one",
            "source": "paper-a.md",
            "title": "Target study",
            "doi": "10.1/target",
            "year": 2024,
        },
        {
            "chunk_id": 1,
            "text": "target material evidence two",
            "source": "paper-a.md",
            "title": "Target study",
            "doi": "10.1/target",
            "year": 2024,
        },
        {
            "chunk_id": 2,
            "text": "unrelated evidence about ceramics",
            "source": "paper-b.md",
            "title": "Other study",
        },
        {
            "chunk_id": 3,
            "text": "target material evidence one",
            "source": "paper-c.md",
            "title": "Target study",
            "doi": "10.1/target",
            "year": 2024,
        },
    ]
    index = build_index(chunks)
    (root / "data/index.json").write_text(
        json.dumps(index, ensure_ascii=False),
        encoding="utf-8",
    )
    embeddings = np.zeros((len(chunks), 4), dtype=np.float32)
    embeddings[:, 0] = 1.0
    np.save(root / "data/dense/embeddings.npy", embeddings)
    dense_metadata = {
        "model": str(root / "models/embed"),
        "dimension": 4,
        "count": len(chunks),
        "chunk_ids": [item["chunk_id"] for item in chunks],
        "sources": [item["source"] for item in chunks],
        "metric": "cosine",
        "max_chars": 4000,
    }
    (root / "data/dense/metadata.json").write_text(
        json.dumps(dense_metadata),
        encoding="utf-8",
    )
    config = {
        "schema_version": "mat-ai/wp10.7-rag-retrieval-config/v1",
        "stage": "WP10.7",
        "scope": {
            "index_file": "data/index.json",
            "dense_index_dir": "data/dense",
            "runtime_config_file": "config.json",
            "controlled_reference_kind": "controlled_corpus_derived_title_reference_not_human_gold",
            "evaluation_unit": "query",
            "human_gold_available": False,
            "not_evaluated_in_this_stage": ["independent_human_relevance_labels"],
        },
        "source_integrity": {},
        "historical_references": [],
        "model_assets": [
            {
                "key": "embedding",
                "asset_id": "rag-qwen3-embedding-0-6b",
                "weight_filename": "model.safetensors",
                "expected_bytes": embed_weight.stat().st_size,
                "expected_sha256": _sha256(embed_weight),
                "manifest_repository": "Qwen/Qwen3-Embedding-0.6B",
                "manifest_revision": "rev-embed",
                "license_spdx": "Apache-2.0",
            },
            {
                "key": "reranker",
                "asset_id": "rag-bge-reranker-v2-m3",
                "weight_filename": "model.safetensors",
                "expected_bytes": rerank_weight.stat().st_size,
                "expected_sha256": _sha256(rerank_weight),
                "manifest_repository": "BAAI/bge-reranker-v2-m3",
                "manifest_revision": "rev-rerank",
                "license_spdx": "Apache-2.0",
            },
        ],
        "benchmark": {
            "reference_kind": "controlled_corpus_derived_title_reference_not_human_gold",
            "queries": [
                {
                    "query_id": "q1",
                    "query": "target material property",
                    "target_title": "Target study",
                }
            ],
            "out_of_corpus_control": {
                "query_id": "negative",
                "query": "unseen XZQ-2099",
                "expected_behavior": "needs_review",
            },
        },
        "evaluation": {
            "k_values": [1, 3, 5],
            "primary_k": 3,
            "dense_alignment_sample_size": 3,
            "dense_alignment_min_cosine": 0.995,
            "citation_accuracy_minimum": 1.0,
        },
        "dense_index_policy": {
            "preserve_source_index": True,
            "allow_isolated_rebuild_on_failure": allow_isolated_rebuild,
            "isolated_directory": "isolated_dense_index",
            "batch_size": 2,
            "max_chars": 4000,
        },
        "arms": [
            {
                "arm_id": "bm25_only",
                "retriever": "bm25",
                "coarse_k": 10,
                "dedup": "none",
            },
            {
                "arm_id": "hybrid_rerank",
                "retriever": "hybrid",
                "fusion_weights": {"bm25": 0.5, "dense": 0.5},
                "rank_constant": 60,
                "coarse_k": 10,
                "rerank_n": 5,
                "rerank_max_length": 512,
                "dedup": "none",
            },
            {
                "arm_id": "hybrid_rerank_dedup",
                "retriever": "hybrid",
                "fusion_weights": {"bm25": 0.5, "dense": 0.5},
                "rank_constant": 60,
                "coarse_k": 10,
                "rerank_n": 5,
                "rerank_max_length": 512,
                "dedup": "exact_text",
            },
        ],
        "metadata_filter_controls": [
            {
                "control_id": "title_filter",
                "query_id": "q1",
                "filters": {"title_contains": "Target", "year_min": 2024},
                "expect_target_retained": True,
            }
        ],
        "candidate_gate": {
            "comparison_baseline_arm_id": "bm25_only",
            "candidate_arm_id": "hybrid_rerank_dedup",
            "primary_k": 3,
            "minimum_mrr_ratio_to_baseline": 1.0,
            "minimum_ndcg_ratio_to_baseline": 1.0,
            "minimum_evidence_hit_rate_ratio_to_baseline": 1.0,
            "minimum_citation_accuracy": 1.0,
            "maximum_latency_ratio_to_baseline": 1000.0,
            "maximum_p95_latency_seconds": 8.0,
        },
        "claim_boundaries": {},
    }
    config_path = root / "configs/test.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    factories = ModelFactories(
        embedder=lambda _path: _FakeEmbedder(),
        reranker=lambda _path: _FakeReranker(),
    )
    return config_path, factories


def test_wp10_7_write_and_verify_with_isolated_fixture(tmp_path: Path) -> None:
    project = tmp_path / "project"
    config_path, factories = _write_fixture_project(project)
    audit_dir = tmp_path / "audit"

    result = write_wp10_7_rag_retrieval(
        project,
        audit_dir,
        config_path=config_path,
        model_factories=factories,
    )

    assert result["ok"] is True
    assert result["verification"]["ok"] is True
    assert result["model_promotion_allowed"] is False
    assert result["wp10_8_started"] is False
    acceptance = json.loads(
        (audit_dir / "WP10_7_ACCEPTANCE.json").read_text(encoding="utf-8")
    )
    report = json.loads(
        (audit_dir / "WP10_7_RAG_RETRIEVAL.json").read_text(encoding="utf-8")
    )
    assert acceptance["wp10_7_rag_retrieval_complete"] is True
    assert acceptance["human_gold_evaluation_complete"] is False
    assert acceptance["unsupported_claim_rate_evaluated"] is False
    assert acceptance["real_model_inference_executed"] is False
    assert report["metric_boundaries"]["unsupported_claim_rate"] is None
    assert report["boundary"]["scientific_validation_complete"] is False
    assert report["candidate_decision"]["model_promotion_allowed"] is False
    assert "/root/" not in json.dumps(report, ensure_ascii=False)


def test_wp10_7_rebuilds_only_an_isolated_evaluation_index_when_source_is_bad(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    config_path, factories = _write_fixture_project(
        project,
        allow_isolated_rebuild=True,
    )
    source_embeddings = project / "data/dense/embeddings.npy"
    # Corrupt the source vectors while leaving its metadata and BM25 index intact.
    np.save(
        source_embeddings,
        np.full((4, 4), np.nan, dtype=np.float32),
    )
    source_hash = _sha256(source_embeddings)
    audit_dir = tmp_path / "audit"

    result = write_wp10_7_rag_retrieval(
        project,
        audit_dir,
        config_path=config_path,
        model_factories=factories,
    )

    assert result["ok"] is True
    acceptance = json.loads(
        (audit_dir / "WP10_7_ACCEPTANCE.json").read_text(encoding="utf-8")
    )
    report = json.loads(
        (audit_dir / "WP10_7_RAG_RETRIEVAL.json").read_text(encoding="utf-8")
    )
    assert acceptance["source_index_consistency_verified"] is False
    assert acceptance["evaluation_index_consistency_verified"] is True
    assert acceptance["isolated_dense_index_rebuild_executed"] is True
    assert acceptance["source_dense_model_alignment_verified"] is False
    assert acceptance["dense_model_alignment_verified"] is True
    assert acceptance["production_dense_index_modified"] is False
    assert report["comparison_dense_index"]["used_for_experiments"] == (
        "isolated_audit_rebuild"
    )
    assert report["index_audit"]["dense"]["numeric_integrity"][
        "nonfinite_vector_count"
    ] == 4
    assert _sha256(source_embeddings) == source_hash
    isolated = np.load(audit_dir / "isolated_dense_index/embeddings.npy")
    assert isolated.shape == (4, 4)
    assert np.isfinite(isolated).all()
    manifest = json.loads(
        (audit_dir / "ARTIFACT_MANIFEST.json").read_text(encoding="utf-8")
    )
    manifest_paths = {item["path"] for item in manifest["artifacts"]}
    assert "isolated_dense_index/embeddings.npy" in manifest_paths
    assert "isolated_dense_index/metadata.json" in manifest_paths
    assert "/root/" not in json.dumps(report, ensure_ascii=False)
