from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock

from mcp_servers import literature


def test_semantic_fallback_reports_insufficient_cuda_memory() -> None:
    literature._SEMANTIC_CACHE.clear()
    cfg = {
        "retrieval": {
            "use_dense": True,
            "use_reranker": True,
            "semantic_index_dir": "unused",
            "embedding_model": "unused",
            "reranker_model": "unused",
        }
    }
    gib = 1024 ** 3
    with (
        mock.patch("torch.cuda.is_available", return_value=True),
        mock.patch(
            "torch.cuda.mem_get_info",
            return_value=(int(0.1 * gib), 24 * gib),
        ),
    ):
        components, status = literature._semantic_components(cfg)
    assert components == (None, None, None)
    assert status["retrieval_mode"] == "bm25_only"
    assert status["degraded"] is True
    assert status["degradation_reasons"] == ["insufficient_cuda_memory"]
    assert status["cuda_free_gib"] == 0.1


def test_semantic_fallback_reports_missing_dense_index() -> None:
    literature._SEMANTIC_CACHE.clear()
    cfg = {
        "retrieval": {
            "use_dense": True,
            "use_reranker": False,
            "semantic_index_dir": "path-that-does-not-exist",
            "embedding_model": "unused",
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
        _, status = literature._semantic_components(cfg)
    assert status["degraded"] is True
    assert status["degradation_reasons"] == ["dense_index_missing"]


def test_bm25_fallback_marks_tool_result_degraded() -> None:
    literature.clear_search_cache()
    with tempfile.TemporaryDirectory() as directory:
        index_file = Path(directory) / "index.json"
        index_file.write_text(
            json.dumps({
                "algorithm": "tfidf-bm25-v1",
                "chunks": [{"chunk_id": 1, "text": "NaCl", "source": "x.md"}],
            }),
            encoding="utf-8",
        )
        status = {
            "requested_dense": True,
            "requested_reranker": True,
            "dense_loaded": False,
            "reranker_loaded": False,
            "degraded": True,
            "degradation_reasons": ["insufficient_cuda_memory"],
            "retrieval_mode": "bm25_only",
        }
        bm25 = [{
            "chunk_id": 1,
            "text": "NaCl",
            "source": "x.md",
            "score": 1.0,
        }]
        bm25_mock = mock.Mock(return_value=bm25)
        with (
            mock.patch.object(
                literature,
                "_load_config",
                return_value={
                    "paths": {"index_file": str(index_file)},
                    "retrieval": {},
                },
            ),
            mock.patch.object(
                literature,
                "_semantic_components",
                return_value=((None, None, None), status),
            ),
            mock.patch.object(
                literature,
                "bm25_search",
                bm25_mock,
            ),
        ):
            response = literature.search_literature("NaCl", top_k=3)
            cached = literature.search_literature("NaCl", top_k=3)
    literature.clear_search_cache()
    assert response["status"] == "degraded"
    assert response["fallback_used"] is True
    assert response["fallback_reason"] == "insufficient_cuda_memory"
    assert response["meta"]["retrieval_mode"] == "bm25_only"
    assert response["meta"]["cache_hit"] is False
    diagnostics = response["meta"]["retrieval_diagnostics"]
    assert diagnostics["requested"] == ["bm25", "dense", "rerank"]
    assert diagnostics["executed"] == ["bm25"]
    assert diagnostics["effective_mode"] == "bm25_only"
    assert diagnostics["fallback_reasons"] == ["insufficient_cuda_memory"]
    assert diagnostics["cache_hit"] is False
    assert cached["meta"]["cache_hit"] is True
    cached_diagnostics = cached["meta"]["retrieval_diagnostics"]
    assert cached_diagnostics["executed"] == []
    assert cached_diagnostics["cache_hit"] is True
    assert cached_diagnostics["cached_execution"]["executed"] == ["bm25"]
    assert bm25_mock.call_count == 1


def test_retrieval_diagnostics_keep_fresh_and_cached_execution_distinct() -> None:
    literature.clear_search_cache()
    with tempfile.TemporaryDirectory() as directory:
        index_file = Path(directory) / "index.json"
        index_file.write_text(
            json.dumps({
                "algorithm": "tfidf-bm25-v1",
                "chunks": [
                    {"chunk_id": 1, "text": "NaCl rock salt", "source": "a.md"},
                    {"chunk_id": 2, "text": "NaCl XRD", "source": "b.md"},
                ],
            }),
            encoding="utf-8",
        )
        status = {
            "requested_dense": True,
            "requested_reranker": True,
            "dense_loaded": True,
            "reranker_loaded": True,
            "degraded": False,
            "degradation_reasons": [],
            "retrieval_mode": "hybrid_full",
        }
        hybrid = mock.Mock(return_value=(
            [{
                "chunk_id": 1,
                "text": "NaCl rock salt",
                "source": "a.md",
                "score": 0.9,
            }],
            {
                "algorithm": "bm25+dense-rrf+bge-rerank",
                "retrieval_mode": "hybrid_full",
                "bm25_candidates": 2,
                "dense_candidates": 1,
                "fused_candidates": 2,
                "dense_available": True,
                "reranker": True,
                "rrf": True,
                "dense_executed": True,
                "reranker_executed": True,
            },
        ))
        with (
            mock.patch.object(
                literature,
                "_load_config",
                return_value={
                    "paths": {"index_file": str(index_file)},
                    "retrieval": {
                        "use_dense": True,
                        "use_reranker": True,
                    },
                },
            ),
            mock.patch.object(
                literature,
                "_semantic_components",
                return_value=((object(), object(), object()), status),
            ),
            mock.patch.object(
                literature,
                "bm25_search",
                return_value=[
                    {"chunk_id": 1, "text": "NaCl rock salt", "source": "a.md", "score": 1.0},
                    {"chunk_id": 2, "text": "NaCl XRD", "source": "b.md", "score": 0.8},
                ],
            ),
            mock.patch.object(literature, "hybrid_search", hybrid),
        ):
            fresh = literature.search_literature("NaCl", top_k=3)
            cached = literature.search_literature("NaCl", top_k=3)
    literature.clear_search_cache()
    fresh_diag = fresh["meta"]["retrieval_diagnostics"]
    assert fresh_diag["requested"] == ["bm25", "dense", "rerank"]
    assert fresh_diag["executed"] == ["bm25", "dense", "rerank"]
    assert fresh_diag["effective_mode"] == "hybrid_full"
    assert fresh_diag["fallback_reasons"] == []
    assert fresh_diag["cache_hit"] is False
    cached_diag = cached["meta"]["retrieval_diagnostics"]
    assert cached_diag["executed"] == []
    assert cached_diag["cache_hit"] is True
    assert cached_diag["cached_execution"] == {
        "executed": ["bm25", "dense", "rerank"],
        "effective_mode": "hybrid_full",
        "degraded": False,
    }
    assert hybrid.call_count == 1


def test_search_grounds_missing_entity_and_discards_neighbours() -> None:
    literature.clear_search_cache()
    with tempfile.TemporaryDirectory() as directory:
        index_file = Path(directory) / "index.json"
        index_file.write_text(
            json.dumps({
                "algorithm": "tfidf-bm25-v1",
                "chunks": [{
                    "chunk_id": 1,
                    "text": "荧光材料与发光机理",
                    "source": "neighbour.md",
                }],
            }),
            encoding="utf-8",
        )
        status = {
            "requested_dense": False,
            "requested_reranker": False,
            "dense_loaded": False,
            "reranker_loaded": False,
            "degraded": False,
            "degradation_reasons": [],
            "retrieval_mode": "bm25_only",
        }
        with (
            mock.patch.object(
                literature,
                "_load_config",
                return_value={
                    "paths": {"index_file": str(index_file)},
                    "retrieval": {},
                },
            ),
            mock.patch.object(
                literature,
                "_semantic_components",
                return_value=((None, None, None), status),
            ),
            mock.patch.object(
                literature,
                "bm25_search",
                return_value=[{
                    "chunk_id": 1,
                    "text": "荧光材料与发光机理",
                    "source": "neighbour.md",
                    "score": 1.0,
                }],
            ),
        ):
            response = literature.search_literature(
                "刘建军课题组做什么的",
                top_k=3,
            )
    literature.clear_search_cache()
    grounding = response["meta"]["entity_grounding"]
    assert response["results"] == []
    assert grounding["action"] == "entity_not_in_local_corpus"
    assert grounding["missing_entities"] == ["刘建军课题组"]
    assert grounding["discarded_results"] == 1
    assert "未收录" in response["caveat"]
    assert response["status"] == "needs_review"
    assert response["outcome_class"] == "out_of_corpus"
    assert response["results"] == []


def test_search_fails_closed_for_unsupported_out_of_corpus_concept_query() -> None:
    literature.clear_search_cache()
    with tempfile.TemporaryDirectory() as directory:
        index_file = Path(directory) / "index.json"
        index_file.write_text(
            json.dumps({
                "algorithm": "tfidf-bm25-v1",
                "chunks": [{
                    "chunk_id": 1,
                    "text": "过渡金属配合物的磁耦合机制与光学性质。",
                    "source": "neighbour.md",
                }],
                "df": {"超导": 0, "机制": 1},
                "avgdl": 20.0,
            }),
            encoding="utf-8",
        )
        status = {
            "requested_dense": False,
            "requested_reranker": False,
            "dense_loaded": False,
            "reranker_loaded": False,
            "degraded": False,
            "degradation_reasons": [],
            "retrieval_mode": "bm25_only",
        }
        with (
            mock.patch.object(
                literature,
                "_load_config",
                return_value={
                    "paths": {"index_file": str(index_file)},
                    "retrieval": {},
                },
            ),
            mock.patch.object(
                literature,
                "_semantic_components",
                return_value=((None, None, None), status),
            ),
            mock.patch.object(
                literature,
                "bm25_search",
                return_value=[{
                    "chunk_id": 1,
                    "title": "过渡金属配合物",
                    "text": "过渡金属配合物的磁耦合机制与光学性质。",
                    "source": "neighbour.md",
                    "score": 26.0,
                }],
            ),
        ):
            response = literature.search_literature(
                "火星土壤超导机制 量子纠缠",
                top_k=5,
            )
    literature.clear_search_cache()
    assert response["results"] == []
    assert response["status"] == "needs_review"
    assert response["outcome_class"] == "out_of_corpus"
    assert response["review_required"] is True
    assert response["evidence_sufficiency"] == "out_of_corpus"
    assert response["meta"]["out_of_corpus_reason"] == (
        "low_lexical_and_reranker_support"
    )
    assessment = response["meta"]["out_of_corpus_assessment"]
    assert assessment["out_of_corpus"] is True
    assert assessment["returned_count"] == 0
    assert assessment["weighted_lexical_coverage"] < 0.20
    assert "拒绝返回" in response["caveat"]


def test_search_does_not_reject_supported_concept_query_without_entities() -> None:
    literature.clear_search_cache()
    with tempfile.TemporaryDirectory() as directory:
        index_file = Path(directory) / "index.json"
        text = "荧光粉浓度猝灭与发光材料结构之间的关系。"
        index_file.write_text(
            json.dumps({
                "algorithm": "tfidf-bm25-v1",
                "chunks": [{
                    "chunk_id": 1,
                    "text": text,
                    "source": "fluorescence.md",
                }],
                "df": {},
                "avgdl": 20.0,
            }),
            encoding="utf-8",
        )
        status = {
            "requested_dense": False,
            "requested_reranker": False,
            "dense_loaded": False,
            "reranker_loaded": False,
            "degraded": False,
            "degradation_reasons": [],
            "retrieval_mode": "bm25_only",
        }
        with (
            mock.patch.object(
                literature,
                "_load_config",
                return_value={
                    "paths": {"index_file": str(index_file)},
                    "retrieval": {},
                },
            ),
            mock.patch.object(
                literature,
                "_semantic_components",
                return_value=((None, None, None), status),
            ),
            mock.patch.object(
                literature,
                "bm25_search",
                return_value=[{
                    "chunk_id": 1,
                    "title": "荧光粉浓度猝灭",
                    "text": text,
                    "source": "fluorescence.md",
                    "score": 75.0,
                }],
            ),
        ):
            response = literature.search_literature(
                "为什么荧光粉会发生浓度猝灭",
                top_k=5,
            )
    literature.clear_search_cache()
    assert len(response["results"]) == 1
    assert response.get("outcome_class") != "out_of_corpus"
    assessment = response["meta"].get("out_of_corpus_assessment") or {}
    assert assessment.get("out_of_corpus") is False
    assert assessment.get("weighted_lexical_coverage", 0.0) >= 0.20


def test_search_enriches_author_metadata_for_entity_grounding(
    tmp_path: Path,
) -> None:
    literature.clear_search_cache()
    paper_dir = tmp_path / "paper_batches"
    paper_dir.mkdir()
    source = paper_dir / "paper.md"
    source.write_text(
        """# 高功率密度激发荧光材料

> source: /tmp/paper.pdf

[p.1]

高功率密度激发荧光材料

张曦月 张乐 孙炳恒 陈浩

摘要：研究反常热猝灭、高功率密度激发和材料结构稳定性之间的关系。
关键词：荧光材料；热猝灭；高功率密度
""",
        encoding="utf-8",
    )
    index_file = tmp_path / "index.json"
    index_file.write_text(
        json.dumps({
            "algorithm": "tfidf-bm25-v1",
            "chunks": [{"chunk_id": 1, "text": "热猝灭", "source": str(source)}],
        }),
        encoding="utf-8",
    )
    status = {
        "requested_dense": False,
        "requested_reranker": False,
        "dense_loaded": False,
        "reranker_loaded": False,
        "degraded": False,
        "degradation_reasons": [],
        "retrieval_mode": "bm25_only",
    }
    with (
        mock.patch.object(
            literature,
            "_load_config",
            return_value={
                "paths": {"index_file": str(index_file)},
                "retrieval": {},
            },
        ),
        mock.patch.object(
            literature,
            "_semantic_components",
            return_value=((None, None, None), status),
        ),
        mock.patch.object(
            literature,
            "bm25_search",
            return_value=[{
                "chunk_id": 1,
                "text": "热猝灭",
                "source": str(source),
                "score": 1.0,
            }],
        ),
    ):
        response = literature.search_literature("孙炳恒是做什么材料的", top_k=3)
    literature.clear_search_cache()
    assert response["results"]
    hit = response["results"][0]
    assert hit["title"] == "高功率密度激发荧光材料"
    assert "孙炳恒" in hit["authors"]
    assert hit["abstract"] == "研究反常热猝灭、高功率密度激发和材料结构稳定性之间的关系。"
    assert hit["keywords"] == ["荧光材料", "热猝灭", "高功率密度"]
    assert hit["source_document"] == "/tmp/paper.pdf"
    assert response["meta"]["entity_grounding"]["action"] == "grounded"


def test_semantic_warmup_warms_loaded_components() -> None:
    class _Embedder:
        def embed(self, *args, **kwargs):
            return [[1.0]]

    class _Dense:
        def search(self, *args, **kwargs):
            return []

    class _Reranker:
        def score(self, *args, **kwargs):
            return [0.5]

    status = {
        "dense_loaded": True,
        "reranker_loaded": True,
        "degraded": False,
    }
    with (
        mock.patch.object(
            literature,
            "_load_config",
            return_value={
                "paths": {"index_file": "missing-index-for-warmup.json"}
            },
        ),
        mock.patch.object(
            literature,
            "_semantic_components",
            return_value=((_Dense(), _Embedder(), _Reranker()), status),
        ),
    ):
        result = literature.warmup_semantic_retrieval()
    assert result["warmed"] == {
        "index_chunks": 0,
        "embedding": True,
        "reranker": True,
    }
