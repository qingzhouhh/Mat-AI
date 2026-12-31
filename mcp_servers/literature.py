"""文献 RAG MCP server —— 检索本地材料文献切片，返回带引用溯源的证据。

工具契约：
- name: search_literature
- effects: [read]   data_class: [internal, confidential]
- idempotent: true   authorization: public（本地只读）

检索算法（##20261215 qing.zhou [PROJECT-ONLY]）：BM25 为必选底座；显存和模型
允许时追加 Qwen3-Embedding dense 召回、RRF 融合和 BGE reranker。任何模型不可用
都会显式降级为 BM25 并返回机器码，而不是假装走了完整 hybrid。
"""
from __future__ import annotations

import copy
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp_servers._compat import make_server, register_tools, run_stdio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.retriever import (  # noqa: E402
    load_index_cached,
    search as bm25_search,
    tokenize as tokenize_query,
)
from agent.entity_grounding import (  # noqa: E402
    ground_results,
)
from agent.literature_metadata import (  # noqa: E402
    enrich_result_metadata,
)
from agent.semantic_retrieval import (  # noqa: E402
    BGEReranker,
    DenseIndex,
    DenseIndexIntegrityError,
    Qwen3Embedder,
    hybrid_search,
)
from matcurvs_patch.runtime.model_bindings import (  # noqa: E402
    bind_rag_runtime_models,
)
from agent.service_queue import (  # noqa: E402
    ServiceQueueTimeout,
    service_slot,
)

_SEMANTIC_CACHE: dict[str, object] = {}
_SEMANTIC_CACHE_AT: dict[str, float] = {}
_SEARCH_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_SEARCH_CACHE_LOCK = threading.RLock()
_SEARCH_CACHE_MAX_ITEMS = 128
_ONLINE_RATE_LOCK = threading.Lock()
_ONLINE_LAST_REQUEST: dict[str, float] = {}
_ONLINE_PROVIDERS = {"openalex", "crossref", "arxiv", "europe_pmc"}
_ONLINE_MIN_INTERVAL_SECONDS = 0.2


def _semantic_degrade_retry_seconds() -> float:
    try:
        return max(
            0.0,
            float(os.environ.get(
                "MATERIAL_AGENT_SEMANTIC_DEGRADE_RETRY_SECONDS",
                "30",
            )),
        )
    except ValueError:
        return 30.0


def _cached_semantic_result(cache_key: str) -> tuple[tuple[Any, Any, Any], dict[str, Any]] | None:
    """Return a cached model state, retrying transient OOM after a short TTL."""
    cached = _SEMANTIC_CACHE.get(cache_key)
    if not isinstance(cached, tuple) or len(cached) != 2:
        return None
    components, status = cached
    if not isinstance(status, dict):
        return None
    transient = any(
        "cuda_memory" in str(reason) or "cuda_out_of_memory" in str(reason)
        for reason in status.get("degradation_reasons") or []
    )
    if transient:
        created = float(_SEMANTIC_CACHE_AT.get(cache_key, 0.0))
        if time.monotonic() - created >= _semantic_degrade_retry_seconds():
            _SEMANTIC_CACHE.pop(cache_key, None)
            _SEMANTIC_CACHE_AT.pop(cache_key, None)
            return None
    return components, status


def _path_identity(path: Path) -> list[int] | None:
    """Return a cheap identity that changes when an atomic file is replaced."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return [int(stat.st_size), int(stat.st_mtime_ns), int(stat.st_ino)]


def _load_config() -> dict[str, Any]:
    return json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def _normalized_query(query: str) -> str:
    return re.sub(r"\s+", " ", str(query or "").strip().lower())


def _query_support_terms(query: str) -> list[str]:
    """Extract surface terms that can support an out-of-corpus decision."""
    terms: list[str] = []
    for term in tokenize_query(query):
        if re.fullmatch(r"[\u4e00-\u9fff]+", term):
            if len(term) < 2:
                continue
        elif not (term.isascii() and len(term) >= 2):
            continue
        if term not in terms:
            terms.append(term)
    return terms


def _out_of_corpus_assessment(
    query: str,
    results: list[dict[str, Any]],
    index: dict[str, Any],
    retrieval_meta: dict[str, Any],
) -> dict[str, Any] | None:
    """Flag conservative OOC cases using lexical coverage and reranker scores.

    This is an uncalibrated fail-closed guard, not a relevance gold metric.
    Dense/reranker scores alone are insufficient: a semantic neighbour can
    receive a positive score for an unknown topic.  A query is flagged only
    when distinctive query terms are mostly absent from the returned evidence
    and the reranker (when it ran) also finds no meaningful support.
    """
    terms = _query_support_terms(query)
    df = index.get("df")
    chunks = index.get("chunks")
    if not terms or not isinstance(df, dict) or not isinstance(chunks, list):
        return None
    document_count = len(chunks)
    if document_count <= 0:
        return None
    haystack = "\n".join(
        f"{item.get('title') or ''}\n{item.get('text') or ''}"
        for item in results
        if isinstance(item, dict)
    ).lower()
    matched_terms = [term for term in terms if term in haystack]

    def _idf(term: str) -> float:
        frequency = max(0, min(int(df.get(term) or 0), document_count))
        return math.log(
            1.0
            + (document_count - frequency + 0.5)
            / (frequency + 0.5)
        )

    total_weight = sum(_idf(term) for term in terms)
    matched_weight = sum(_idf(term) for term in matched_terms)
    weighted_coverage = (
        matched_weight / total_weight if total_weight > 0 else 0.0
    )
    rerank_scores: list[float] = []
    for item in results:
        try:
            score = float(item.get("rerank_score"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(score):
            rerank_scores.append(score)
    top_rerank = max(rerank_scores) if rerank_scores else None
    lexical_low = weighted_coverage < 0.20
    rerank_low = top_rerank is not None and top_rerank < 0.05
    no_reranker_low = (
        top_rerank is None
        and len(terms) >= 2
        and lexical_low
    )
    flagged = bool(lexical_low and (rerank_low or no_reranker_low))
    return {
        "schema_version": "literature-ooc-assessment/v1",
        "status": "uncalibrated_fail_closed_heuristic",
        "out_of_corpus": flagged,
        "support_term_count": len(terms),
        "matched_terms": matched_terms[:32],
        "binary_lexical_coverage": round(
            len(matched_terms) / len(terms), 4
        ),
        "weighted_lexical_coverage": round(weighted_coverage, 4),
        "top_rerank_score": (
            round(top_rerank, 6) if top_rerank is not None else None
        ),
        "thresholds": {
            "minimum_weighted_lexical_coverage": 0.20,
            "minimum_top_rerank_score": 0.05,
        },
        "retrieval_mode": retrieval_meta.get("retrieval_mode"),
    }


def _search_cache_key(
    query: str,
    top_k: int,
    index_file: Path,
    semantic_status: dict[str, Any],
) -> tuple[Any, ...]:
    stat = index_file.stat()
    return (
        _normalized_query(query),
        int(top_k),
        str(index_file.resolve()),
        int(stat.st_mtime_ns),
        int(stat.st_size),
        tuple(semantic_status.get("degradation_reasons") or []),
        bool(semantic_status.get("dense_loaded")),
        bool(semantic_status.get("reranker_loaded")),
    )


def clear_search_cache() -> None:
    """Clear the process-local result cache (used by tests and admin tools)."""
    with _SEARCH_CACHE_LOCK:
        _SEARCH_CACHE.clear()


def _requested_retrieval_stages(semantic_status: dict[str, Any]) -> list[str]:
    """Return the retrieval stages requested by configuration, always with BM25."""
    requested = ["bm25"]
    if semantic_status.get("requested_dense"):
        requested.append("dense")
    if semantic_status.get("requested_reranker"):
        requested.append("rerank")
    return requested


def _retrieval_diagnostics(
    semantic_status: dict[str, Any],
    meta: dict[str, Any],
    *,
    cache_hit: bool = False,
    cached_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Separate configured retrieval intent from stages executed by this call.

    ##20261220 qing.zhou [PROJECT-ONLY] [OBSERVABILITY] [GENERALIZABLE]
    Existing flat fields such as ``algorithm`` and ``dense_available`` remain
    compatible.  This block answers a stricter operational question: what did
    the user configure, what actually ran for this request, and why did a
    requested stage fall back?  On a result-cache hit no retrieval stage runs,
    so ``executed`` is empty and the previous execution is preserved under
    ``cached_execution`` instead of being replayed as a fresh model call.
    """
    requested = _requested_retrieval_stages(semantic_status)
    effective_mode = str(meta.get("retrieval_mode") or "bm25_only")
    dense_executed = bool(meta.get("dense_executed", meta.get("dense_available")))
    reranker_executed = bool(meta.get("reranker_executed", meta.get("reranker")))
    fresh_executed = ["bm25"]
    if dense_executed:
        fresh_executed.append("dense")
    if reranker_executed:
        fresh_executed.append("rerank")
    reasons = list(dict.fromkeys(
        str(reason)
        for reason in (semantic_status.get("degradation_reasons") or [])
        if str(reason)
    ))
    diagnostics: dict[str, Any] = {
        "schema_version": "mat-ai/retrieval-diagnostics/v1",
        "requested": requested,
        "executed": [] if cache_hit else fresh_executed,
        "effective_mode": effective_mode,
        "fallback_reasons": reasons,
        "degraded": bool(semantic_status.get("degraded") or reasons),
        "cache_hit": bool(cache_hit),
        "dense_loaded": bool(semantic_status.get("dense_loaded")),
        "reranker_loaded": bool(semantic_status.get("reranker_loaded")),
        "dense_executed": False if cache_hit else dense_executed,
        "reranker_executed": False if cache_hit else reranker_executed,
        "bm25_candidates": int(meta.get("bm25_candidates") or 0),
        "dense_candidates": int(meta.get("dense_candidates") or 0),
    }
    if cache_hit:
        previous = cached_diagnostics or {}
        diagnostics["cached_execution"] = {
            "executed": list(previous.get("executed") or []),
            "effective_mode": str(
                previous.get("effective_mode") or effective_mode
            ),
            "degraded": bool(previous.get("degraded", False)),
        }
    return diagnostics


def _semantic_components_with_admission(
    cfg: dict[str, Any],
) -> tuple[tuple[Any, Any, Any], dict[str, Any]]:
    """Load semantic components through the shared retrieval admission slot."""
    retrieval = cfg.get("retrieval", {})
    requested = bool(
        retrieval.get("use_dense") or retrieval.get("use_reranker")
    )
    if not requested:
        return _semantic_components(cfg)
    timeout = float(os.environ.get(
        "MATERIAL_AGENT_RETRIEVAL_QUEUE_TIMEOUT_SECONDS",
        "120",
    ))
    try:
        with service_slot(
            "retrieval",
            timeout_seconds=timeout,
            request_id="search_literature:semantic_load",
        ) as admission:
            components, status = _semantic_components(cfg)
            status = copy.deepcopy(status)
            status["queue_admission"] = {
                "service": "retrieval",
                "wait_ms": admission["wait_ms"],
                "slot_count": admission["slot_count"],
            }
            return components, status
    except ServiceQueueTimeout as exc:
        return (None, None, None), {
            "requested_dense": bool(retrieval.get("use_dense")),
            "requested_reranker": bool(retrieval.get("use_reranker")),
            "dense_loaded": False,
            "reranker_loaded": False,
            "degraded": True,
            "degradation_reasons": ["retrieval_queue_timeout"],
            "retrieval_mode": "bm25_only",
            "queue_timeout": {
                "waited_seconds": exc.waited_seconds,
                "capacity": exc.capacity,
            },
        }


def _semantic_components(
    cfg: dict[str, Any],
) -> tuple[tuple[Any, Any, Any], dict[str, Any]]:
    """Load optional dense/reranker components and return auditable status.

    ##20261214 qing.zhou [PROJECT-ONLY]
    A semantic fallback must never look like a successful hybrid retrieval.
    Every early return therefore carries a machine-readable reason code.
    """
    retrieval = cfg.get("retrieval", {})
    requested_dense = bool(retrieval.get("use_dense"))
    requested_reranker = bool(retrieval.get("use_reranker"))
    status: dict[str, Any] = {
        "requested_dense": requested_dense,
        "requested_reranker": requested_reranker,
        "dense_loaded": False,
        "reranker_loaded": False,
        "degraded": False,
        "degradation_reasons": [],
        "cuda_free_gib": None,
        "cuda_min_free_gib": None,
    }
    if not requested_dense and not requested_reranker:
        status["retrieval_mode"] = "bm25_only"
        return (None, None, None), status

    allow_cpu = os.environ.get(
        "MATERIAL_AGENT_ALLOW_CPU_SEMANTIC_RETRIEVAL",
        "false",
    ).lower() in {"1", "true", "yes"}
    minimum_free = float(
        os.environ.get(
            "MATERIAL_AGENT_RETRIEVAL_CUDA_MIN_FREE_GIB",
            "1.5",
        )
    )
    status["cuda_min_free_gib"] = minimum_free
    cache_key = json.dumps(
        {
            "retrieval": retrieval,
            "allow_cpu": allow_cpu,
            "minimum_free_gib": minimum_free,
            "dense_index_files": {
                "metadata": _path_identity(
                    ROOT
                    / str(retrieval.get("semantic_index_dir") or "")
                    / "metadata.json"
                ),
                "embeddings": _path_identity(
                    ROOT
                    / str(retrieval.get("semantic_index_dir") or "")
                    / "embeddings.npy"
                ),
            },
        },
        sort_keys=True,
    )
    cached = _cached_semantic_result(cache_key)
    if cached is not None:
        return cached

    def degraded(reason: str) -> tuple[tuple[Any, Any, Any], dict[str, Any]]:
        status["degraded"] = True
        status["degradation_reasons"] = [reason]
        status["retrieval_mode"] = "bm25_only"
        components = (None, None, None)
        result = (components, status)
        _SEMANTIC_CACHE[cache_key] = result
        _SEMANTIC_CACHE_AT[cache_key] = time.monotonic()
        return result

    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if not cuda_available and not allow_cpu:
            return degraded("cuda_unavailable")
        if cuda_available:
            free_bytes, _ = torch.cuda.mem_get_info()
            status["cuda_free_gib"] = round(
                free_bytes / (1024 ** 3),
                3,
            )
            if free_bytes / (1024 ** 3) < minimum_free:
                return degraded("insufficient_cuda_memory")
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}".lower()
        reason = (
            "cuda_out_of_memory"
            if "out of memory" in error_text
            else "torch_cuda_probe_failed"
        )
        return degraded(reason)

    dense_index = None
    embedder = None
    reranker = None
    reasons: list[str] = []
    try:
        bindings = bind_rag_runtime_models(ROOT, cfg)
    except Exception:
        bindings = {}
    if requested_dense:
        try:
            index_dir = ROOT / retrieval["semantic_index_dir"]
            binding = bindings.get("embedding")
            model_path = (
                Path(binding.resolved_path)
                if binding is not None and binding.ok
                else Path(retrieval["embedding_model"])
            )
            if not (index_dir / "metadata.json").is_file():
                reasons.append("dense_index_missing")
            elif binding is not None and not binding.ok:
                reasons.append(
                    "embedding_model_missing"
                    if binding.status == "missing"
                    else "embedding_model_binding_invalid"
                )
            elif not model_path.is_dir():
                reasons.append("embedding_model_missing")
            else:
                dense_index = DenseIndex(index_dir)
                embedder = Qwen3Embedder(model_path)
        except DenseIndexIntegrityError as exc:
            dense_index = None
            embedder = None
            reasons.append("dense_index_integrity_failed")
            reasons.extend(exc.reason_codes)
            status["dense_integrity_errors"] = list(exc.reason_codes)
        except Exception as exc:
            dense_index = None
            embedder = None
            error_text = f"{type(exc).__name__}: {exc}".lower()
            reasons.append(
                "dense_cuda_out_of_memory"
                if "out of memory" in error_text
                else "dense_component_load_failed"
            )
    if requested_reranker:
        try:
            binding = bindings.get("reranker")
            model_path = (
                Path(binding.resolved_path)
                if binding is not None and binding.ok
                else Path(retrieval["reranker_model"])
            )
            if binding is not None and not binding.ok:
                reasons.append(
                    "reranker_model_missing"
                    if binding.status == "missing"
                    else "reranker_model_binding_invalid"
                )
            elif not model_path.is_dir():
                reasons.append("reranker_model_missing")
            else:
                reranker = BGEReranker(model_path)
        except Exception as exc:
            reranker = None
            error_text = f"{type(exc).__name__}: {exc}".lower()
            reasons.append(
                "reranker_cuda_out_of_memory"
                if "out of memory" in error_text
                else "reranker_load_failed"
            )

    components = (dense_index, embedder, reranker)
    dense_ready = dense_index is not None and embedder is not None
    status["dense_loaded"] = dense_ready
    status["reranker_loaded"] = reranker is not None
    status["degraded"] = bool(reasons)
    status["degradation_reasons"] = list(dict.fromkeys(reasons))
    if dense_ready and reranker is not None:
        status["retrieval_mode"] = "hybrid_full"
    elif dense_ready:
        status["retrieval_mode"] = "hybrid_dense_only"
    elif reranker is not None:
        status["retrieval_mode"] = "bm25_rerank"
    else:
        status["retrieval_mode"] = "bm25_only"
    result = (components, status)
    _SEMANTIC_CACHE[cache_key] = result
    _SEMANTIC_CACHE_AT[cache_key] = time.monotonic()
    return result


def search_literature(
    query: str,
    top_k: int = 5,
    index_path: str | None = None,
    embed_model: str | None = None,  # 兼容旧签名，已不使用
    base_url: str | None = None,     # 兼容旧签名，已不使用
) -> dict[str, Any]:
    """检索与 query 最相关的本地文献片段。

    Returns a dict with `results` (list of {text, source, score, chunk_id})
    and `meta` (index size, algorithm). 所有数值证据都带 source 以便溯源。
    """
    cfg = _load_config()
    idx_file = Path(index_path or ROOT / cfg["paths"]["index_file"])
    if not idx_file.exists():
        return {
            "results": [],
            "meta": {"error": "index_not_built", "hint": "请先运行 python scripts/build_index.py"},
        }

    requested = max(int(top_k or 0), 3)
    retrieval_cfg = cfg.get("retrieval", {})
    coarse_k = max(
        requested,
        int(retrieval_cfg.get("coarse_k", 30)),
    )
    (dense_index, embedder, reranker), semantic_status = (
        _semantic_components_with_admission(cfg)
    )
    semantic_status = copy.deepcopy(semantic_status)
    cache_key = _search_cache_key(
        query,
        requested,
        idx_file,
        semantic_status,
    )
    with _SEARCH_CACHE_LOCK:
        cached = _SEARCH_CACHE.get(cache_key)
        if cached is not None:
            _SEARCH_CACHE.move_to_end(cache_key)
            response = copy.deepcopy(cached)
            response_meta = response.setdefault("meta", {})
            response_meta["cache_hit"] = True
            response_meta["retrieval_diagnostics"] = _retrieval_diagnostics(
                semantic_status,
                response_meta,
                cache_hit=True,
                cached_diagnostics=response_meta.get("retrieval_diagnostics"),
            )
            return response

    index = load_index_cached(idx_file)
    chunks = index.get("chunks", [])
    if not chunks:
        return {"results": [], "meta": {"error": "empty_index"}}

    bm25_results = bm25_search(query, index, coarse_k)
    if dense_index is not None or reranker is not None:
        retrieval_timeout = float(os.environ.get(
            "MATERIAL_AGENT_RETRIEVAL_QUEUE_TIMEOUT_SECONDS",
            "120",
        ))
        try:
            with service_slot(
                "retrieval",
                timeout_seconds=retrieval_timeout,
                request_id="search_literature:hybrid",
            ) as admission:
                results, meta = hybrid_search(
                    query,
                    chunks,
                    bm25_results,
                    dense_index,
                    embedder,
                    reranker,
                    top_k=requested,
                    coarse_k=coarse_k,
                    rerank_k=max(
                        requested,
                        int(retrieval_cfg.get("rerank_k", 20)),
                    ),
                )
                meta["queue_admission"] = {
                    "service": "retrieval",
                    "wait_ms": admission["wait_ms"],
                    "slot_count": admission["slot_count"],
                }
        except ServiceQueueTimeout as exc:
            # Admission failure is a real degraded path, never a silent
            # success.  BM25 remains available and keeps the request useful.
            results = bm25_results[:requested]
            meta = {
                "algorithm": index.get("algorithm", "unknown"),
                "retrieval_mode": "bm25_only",
                "dense_available": False,
                "reranker": False,
                "rrf": False,
                "dense_executed": False,
                "reranker_executed": False,
                "bm25_candidates": len(bm25_results[:coarse_k]),
                "dense_candidates": 0,
                "fused_candidates": 0,
                "queue_timeout": {
                    "waited_seconds": exc.waited_seconds,
                    "capacity": exc.capacity,
                },
            }
            semantic_status["degraded"] = True
            semantic_status["retrieval_mode"] = "bm25_only"
            semantic_status["degradation_reasons"] = list(dict.fromkeys([
                *(semantic_status.get("degradation_reasons") or []),
                "retrieval_queue_timeout",
            ]))
    else:
        results = bm25_results[:requested]
        meta = {
            "algorithm": index.get("algorithm", "unknown"),
            "retrieval_mode": "bm25_only",
            "dense_available": False,
            "reranker": False,
            "rrf": False,
            "dense_executed": False,
            "reranker_executed": False,
            "bm25_candidates": len(bm25_results[:coarse_k]),
            "dense_candidates": 0,
            "fused_candidates": 0,
        }
    # Preserve document provenance and verify query entities against the
    # retrieved evidence.  A missing person/team/institution/formula/material
    # must be reported as absent, never attributed to a semantic neighbour.
    results = enrich_result_metadata(results)
    results, entity_grounding = ground_results(query, results)
    meta["entity_grounding"] = entity_grounding
    out_of_corpus_reason: str | None = None
    if entity_grounding.get("action") == "entity_not_in_local_corpus":
        out_of_corpus_reason = "entity_not_in_local_corpus"
    elif entity_grounding.get("action") == "no_named_entity" and results:
        assessment = _out_of_corpus_assessment(
            query,
            results,
            index,
            meta,
        )
        if assessment is not None:
            assessment["candidate_count"] = len(results)
            assessment["returned_count"] = len(results)
            meta["out_of_corpus_assessment"] = assessment
            if assessment.get("out_of_corpus"):
                out_of_corpus_reason = "low_lexical_and_reranker_support"
                assessment["returned_count"] = 0
                results = []
    if out_of_corpus_reason:
        meta["out_of_corpus_reason"] = out_of_corpus_reason
    response: dict[str, Any] = {
        "results": results,
        "meta": {
            "index_size": len(chunks),
            "cache_hit": False,
            "corpus_mode": "local_static_snapshot",
            "freshness_verified": False,
            **semantic_status,
            **meta,
        },
    }
    if entity_grounding.get("action") == "entity_not_in_local_corpus":
        missing = "、".join(entity_grounding.get("missing_entities") or [])
        response["caveat"] = (
            f"本地静态文献库未收录实体“{missing or '未知实体'}”；"
            "已丢弃仅语义相近但未包含该实体的片段。"
        )
    elif out_of_corpus_reason == "low_lexical_and_reranker_support":
        response["caveat"] = (
            "本地静态文献库未发现足够的词面覆盖与重排支持；"
            "已拒绝返回仅语义相近但无法支持该查询的片段。"
        )
    elif entity_grounding.get("action") == "partial_entity_match":
        missing = "、".join(entity_grounding.get("missing_entities") or [])
        response["caveat"] = (
            f"仅部分查询实体在本地证据中出现；未命中：{missing or '未知实体'}。"
        )
    if semantic_status.get("degraded"):
        reasons = semantic_status.get("degradation_reasons") or []
        response["degradation_reasons"] = list(dict.fromkeys(reasons))
        response.update({
            "status": "degraded",
            "caveat": (
                (response.get("caveat") + " " if response.get("caveat") else "")
                + "Semantic retrieval degraded; results use "
                f"{meta.get('retrieval_mode', 'bm25_only')} "
                f"({', '.join(reasons) or 'unknown_reason'})"
            ),
            "fallback_used": True,
            "fallback_tool": meta.get("retrieval_mode", "bm25_only"),
            "fallback_reason": ",".join(reasons),
        })
    if out_of_corpus_reason:
        response.update({
            "status": "needs_review",
            "outcome_class": "out_of_corpus",
            "review_required": True,
            "evidence_sufficiency": "out_of_corpus",
        })
    response["meta"]["retrieval_diagnostics"] = _retrieval_diagnostics(
        semantic_status,
        response["meta"],
    )
    with _SEARCH_CACHE_LOCK:
        _SEARCH_CACHE[cache_key] = copy.deepcopy(response)
        _SEARCH_CACHE.move_to_end(cache_key)
        while len(_SEARCH_CACHE) > _SEARCH_CACHE_MAX_ITEMS:
            _SEARCH_CACHE.popitem(last=False)
    return response


# ##20261215 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
# Optional open-source online sources remain separate from local RAG so online
# metadata never silently replaces the auditable local snapshot.
# ---------- Optional open-source online literature search ----------
# The default search_literature() path above stays local and fast. Online
# providers are explicit, provider-isolated, rate-limited and return their own
# provenance so an online result can never be confused with a local snapshot.
def _online_throttle(provider: str) -> None:
    with _ONLINE_RATE_LOCK:
        now = time.monotonic()
        last = _ONLINE_LAST_REQUEST.get(provider, 0.0)
        wait = max(0.0, _ONLINE_MIN_INTERVAL_SECONDS - (now - last))
        _ONLINE_LAST_REQUEST[provider] = now + wait
    if wait > 0:
        time.sleep(wait)


def _online_headers() -> dict[str, str]:
    contact = os.environ.get("MATERIAL_AGENT_ONLINE_CONTACT", "").strip()
    suffix = f" ({contact})" if contact else ""
    return {
        "User-Agent": f"Mat-AI-Literature/1.0{suffix}",
        "Accept": "application/json, application/atom+xml, text/xml;q=0.9, */*;q=0.5",
    }


def _online_read(url: str, provider: str, timeout: float) -> bytes:
    _online_throttle(provider)
    request = urllib.request.Request(url, headers=_online_headers())
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(4 * 1024 * 1024 + 1)
    if len(data) > 4 * 1024 * 1024:
        raise RuntimeError("online_response_too_large")
    return data


def _online_json(url: str, provider: str, timeout: float) -> dict[str, Any]:
    payload = json.loads(_online_read(url, provider, timeout).decode("utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("online_response_not_object")
    return payload


def _clean_abstract(value: Any, limit: int = 2000) -> str | None:
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] if text else None


def _first_int(value: Any) -> int | None:
    try:
        return int(str(value)[:4]) if value is not None else None
    except (TypeError, ValueError):
        return None


def _normalize_doi(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    text = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.I)
    return text.rstrip(".").lower() or None


def _openalex_abstract(index: Any) -> str | None:
    if not isinstance(index, dict):
        return None
    pairs: list[tuple[int, str]] = []
    for word, positions in index.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            try:
                pairs.append((int(position), str(word)))
            except (TypeError, ValueError):
                continue
    if not pairs:
        return None
    return _clean_abstract(" ".join(word for _, word in sorted(pairs)))


def _online_record(
    *,
    source: str,
    source_id: str | None,
    title: str | None,
    doi: str | None = None,
    url: str | None = None,
    year: int | None = None,
    published_at: str | None = None,
    authors: list[str] | None = None,
    abstract: str | None = None,
    license_value: Any = None,
    fetched_at: str,
) -> dict[str, Any]:
    return {
        "source": source,
        "source_id": source_id,
        "title": _clean_abstract(title, 500) or "",
        "doi": _normalize_doi(doi),
        "url": url,
        "year": year,
        "published_at": published_at,
        "authors": (authors or [])[:12],
        "abstract": _clean_abstract(abstract),
        "license": (
            str(license_value)[:240]
            if license_value is not None
            and license_value != ""
            and license_value != []
            and license_value != {}
            else None
        ),
        "fetched_at": fetched_at,
        "corpus_mode": "online_open_sources",
        "freshness_verified": True,
    }


def _search_openalex(
    query: str,
    limit: int,
    since_year: int | None,
    timeout: float,
    fetched_at: str,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "search": query,
        "per-page": limit,
        "select": (
            "id,display_name,doi,publication_year,publication_date,"
            "primary_location,authorships,abstract_inverted_index,open_access"
        ),
    }
    if since_year:
        params["filter"] = f"from_publication_date:{int(since_year)}-01-01"
    mailto = os.environ.get("MATERIAL_AGENT_ONLINE_CONTACT", "").strip()
    if mailto:
        params["mailto"] = mailto
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    payload = _online_json(url, "openalex", timeout)
    results = []
    for item in payload.get("results") or []:
        primary = item.get("primary_location") or {}
        oa = item.get("open_access") or {}
        authors = [
            str(((author.get("author") or {}).get("display_name") or "")).strip()
            for author in (item.get("authorships") or [])
        ]
        results.append(_online_record(
            source="openalex",
            source_id=str(item.get("id") or "").rsplit("/", 1)[-1] or None,
            title=item.get("display_name"),
            doi=item.get("doi"),
            url=(primary.get("landing_page_url") or oa.get("oa_url") or item.get("doi")),
            year=_first_int(item.get("publication_year")),
            published_at=item.get("publication_date"),
            authors=[name for name in authors if name],
            abstract=_openalex_abstract(item.get("abstract_inverted_index")),
            license_value=oa.get("oa_status") or primary.get("license"),
            fetched_at=fetched_at,
        ))
    return results


def _search_crossref(
    query: str,
    limit: int,
    since_year: int | None,
    timeout: float,
    fetched_at: str,
) -> list[dict[str, Any]]:
    params: dict[str, Any] = {
        "query": query,
        "rows": limit,
        "select": "DOI,title,author,issued,published,abstract,URL,license,container-title",
    }
    if since_year:
        params["filter"] = f"from-pub-date:{int(since_year)}-01-01"
    mailto = os.environ.get("MATERIAL_AGENT_ONLINE_CONTACT", "").strip()
    if mailto:
        params["mailto"] = mailto
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    payload = _online_json(url, "crossref", timeout)
    message = payload.get("message") or {}
    results = []
    for item in message.get("items") or []:
        titles = item.get("title") or []
        title = titles[0] if isinstance(titles, list) and titles else None
        authors = []
        for author in item.get("author") or []:
            name = " ".join(
                value for value in (author.get("given"), author.get("family"))
                if value
            ).strip()
            if name:
                authors.append(name)
        date_value = (item.get("issued") or item.get("published") or {}).get("date-parts") or []
        year = None
        if date_value and isinstance(date_value[0], list) and date_value[0]:
            year = _first_int(date_value[0][0])
        licenses = item.get("license") or []
        license_value = licenses[0].get("URL") if licenses and isinstance(licenses[0], dict) else None
        results.append(_online_record(
            source="crossref",
            source_id=item.get("DOI"),
            title=title,
            doi=item.get("DOI"),
            url=item.get("URL"),
            year=year,
            published_at=None,
            authors=authors,
            abstract=item.get("abstract"),
            license_value=license_value,
            fetched_at=fetched_at,
        ))
    return results


def _search_arxiv(
    query: str,
    limit: int,
    since_year: int | None,
    timeout: float,
    fetched_at: str,
) -> list[dict[str, Any]]:
    params = {
        "search_query": f'all:"{query}"',
        "start": 0,
        "max_results": max(limit * 2, limit),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    root = ET.fromstring(_online_read(url, "arxiv", timeout))
    atom = "{http://www.w3.org/2005/Atom}"
    arxiv = "{http://arxiv.org/schemas/atom}"
    results = []
    for entry in root.findall(f"{atom}entry"):
        title = (entry.findtext(f"{atom}title") or "").strip()
        published = (entry.findtext(f"{atom}published") or "").strip()
        year = _first_int(published)
        if since_year and year and year < int(since_year):
            continue
        authors = [
            (author.findtext(f"{atom}name") or "").strip()
            for author in entry.findall(f"{atom}author")
        ]
        entry_url = None
        for link in entry.findall(f"{atom}link"):
            if link.attrib.get("rel") == "alternate":
                entry_url = link.attrib.get("href")
                break
        identifier = (entry.findtext(f"{atom}id") or "").strip()
        source_id = identifier.rsplit("/", 1)[-1] if identifier else None
        results.append(_online_record(
            source="arxiv",
            source_id=source_id,
            title=title,
            doi=entry.findtext(f"{arxiv}doi"),
            url=entry_url or identifier,
            year=year,
            published_at=published,
            authors=[name for name in authors if name],
            abstract=entry.findtext(f"{atom}summary"),
            license_value=None,
            fetched_at=fetched_at,
        ))
        if len(results) >= limit:
            break
    return results


def _search_europe_pmc(
    query: str,
    limit: int,
    since_year: int | None,
    timeout: float,
    fetched_at: str,
) -> list[dict[str, Any]]:
    query_text = query
    if since_year:
        query_text = (
            f"({query}) AND (FIRST_PDATE:[{int(since_year)}-01-01 TO 3000-12-31])"
        )
    params = {
        "query": query_text,
        "format": "json",
        "pageSize": limit,
        "resultType": "core",
    }
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(params)
    payload = _online_json(url, "europe_pmc", timeout)
    items = ((payload.get("resultList") or {}).get("result") or [])
    results = []
    for item in items:
        source = str(item.get("source") or "MED")
        identifier = str(item.get("id") or item.get("pmid") or item.get("pmcid") or "")
        results.append(_online_record(
            source="europe_pmc",
            source_id=f"{source}:{identifier}" if identifier else None,
            title=item.get("title"),
            doi=item.get("doi"),
            url=(
                f"https://europepmc.org/article/{source}/{identifier}"
                if identifier
                else None
            ),
            year=_first_int(item.get("pubYear") or item.get("firstPublicationDate")),
            published_at=item.get("firstPublicationDate"),
            authors=[
                value.strip()
                for value in str(item.get("authorString") or "").split(",")
                if value.strip()
            ],
            abstract=item.get("abstractText"),
            license_value=item.get("license") or item.get("licenseType"),
            fetched_at=fetched_at,
        ))
    return results


def _online_provider_search(
    provider: str,
    query: str,
    limit: int,
    since_year: int | None,
    timeout: float,
    fetched_at: str,
) -> list[dict[str, Any]]:
    handlers = {
        "openalex": _search_openalex,
        "crossref": _search_crossref,
        "arxiv": _search_arxiv,
        "europe_pmc": _search_europe_pmc,
    }
    handler = handlers.get(provider)
    if handler is None:
        raise ValueError(f"unsupported_online_provider:{provider}")
    return handler(query, limit, since_year, timeout, fetched_at)


def _online_dedup_key(item: dict[str, Any]) -> str:
    doi = _normalize_doi(item.get("doi"))
    if doi:
        return f"doi:{doi}"
    title = re.sub(r"[^a-z0-9]+", "", str(item.get("title") or "").lower())
    return f"title:{title}"


def search_online_literature(
    query: str,
    top_k: int = 5,
    providers: str = "openalex,crossref,arxiv,europe_pmc",
    since_year: int | None = None,
    timeout_seconds: float = 8.0,
) -> dict[str, Any]:
    """Search free/open online sources with per-provider isolation.

    This is separate from the local ``search_literature`` tool. It records
    corpus_mode=online_open_sources and freshness_verified=true only when at
    least one provider request actually succeeded.
    """
    text = str(query or "").strip()
    if not text:
        return {
            "status": "error",
            "error": "query_required",
            "results": [],
            "source": "online_open_sources",
            "meta": {"corpus_mode": "online_open_sources", "freshness_verified": False},
        }
    requested_limit = max(1, min(20, int(top_k or 5)))
    per_provider = min(10, max(2, requested_limit))
    timeout = max(2.0, min(15.0, float(timeout_seconds or 8.0)))
    selected = list(dict.fromkeys(
        part.strip().lower()
        for part in str(providers or "").split(",")
        if part.strip()
    ))
    if not selected:
        selected = ["openalex", "crossref", "arxiv", "europe_pmc"]
    fetched_at = datetime.now(timezone.utc).isoformat()
    provider_status: dict[str, dict[str, Any]] = {}
    provider_results: dict[str, list[dict[str, Any]]] = {}

    def run(provider: str) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
        if provider not in _ONLINE_PROVIDERS:
            return provider, {
                "status": "error",
                "error": "unsupported_provider",
                "count": 0,
                "latency_ms": 0.0,
            }, []
        started = time.monotonic()
        try:
            records = _online_provider_search(
                provider,
                text,
                per_provider,
                since_year,
                timeout,
                fetched_at,
            )
            return provider, {
                "status": "ok",
                "error": None,
                "count": len(records),
                "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
            }, records
        except Exception as exc:
            return provider, {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "count": 0,
                "latency_ms": round((time.monotonic() - started) * 1000.0, 2),
            }, []

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, min(4, len(selected)))
    ) as executor:
        futures = [executor.submit(run, provider) for provider in selected]
        for future in concurrent.futures.as_completed(futures):
            provider, status_info, records = future.result()
            provider_status[provider] = status_info
            provider_results[provider] = records

    # Round-robin across providers, then DOI/title deduplication. This avoids
    # one provider's ranking dominating the merged list.
    candidates: list[dict[str, Any]] = []
    max_bucket = max((len(provider_results.get(p, [])) for p in selected), default=0)
    for rank in range(max_bucket):
        for provider in selected:
            bucket = provider_results.get(provider, [])
            if rank < len(bucket):
                candidates.append(bucket[rank])
    deduped: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for item in candidates:
        key = _online_dedup_key(item)
        if key in by_key:
            existing = by_key[key]
            existing.setdefault("also_found_in", [])
            if item["source"] not in existing["also_found_in"]:
                existing["also_found_in"].append(item["source"])
            continue
        by_key[key] = item
        deduped.append(item)
        if len(deduped) >= requested_limit:
            break
    successful = sum(
        1 for value in provider_status.values() if value.get("status") == "ok"
    )
    failed = sum(
        1 for value in provider_status.values() if value.get("status") != "ok"
    )
    status = "ok" if failed == 0 else "degraded" if successful else "error"
    return {
        "status": status,
        "query": text,
        "results": deduped,
        "providers": {
            provider: provider_status[provider]
            for provider in selected
        },
        "source": "online_open_sources",
        "meta": {
            "corpus_mode": "online_open_sources",
            "freshness_verified": successful > 0,
            "retrieved_at": fetched_at,
            "requested_providers": selected,
            "successful_providers": successful,
            "failed_providers": failed,
            "since_year": since_year,
            "timeout_seconds": timeout,
            "local_knowledge_used": False,
        },
        "error": (
            "all_online_providers_failed"
            if successful == 0
            else None
        ),
    }


def warmup_semantic_retrieval() -> dict[str, Any]:
    """Load and warm optional retrieval models before the first user request."""
    cfg = _load_config()
    index_file = ROOT / cfg["paths"]["index_file"]
    loaded_chunks = 0
    if index_file.is_file():
        loaded_chunks = len(
            load_index_cached(index_file).get("chunks", [])
        )
    (dense_index, embedder, reranker), status = (
        _semantic_components_with_admission(cfg)
    )
    result = {
        **status,
        "warmed": {
            "index_chunks": loaded_chunks,
            "embedding": False,
            "reranker": False,
        },
    }
    if embedder is not None:
        try:
            vector = embedder.embed(
                ["材料文献检索预热"],
                is_query=True,
                batch_size=1,
            )[0]
            if dense_index is not None:
                dense_index.search(vector, top_k=1)
            result["warmed"]["embedding"] = True
        except Exception:
            result["warmed"]["embedding"] = False
    if reranker is not None:
        try:
            reranker.score("材料文献检索预热", ["材料科学文献片段"])
            result["warmed"]["reranker"] = True
        except Exception:
            result["warmed"]["reranker"] = False
    return result


warmup_server = warmup_semantic_retrieval


# ---- MCP server 注册 ----
mcp = make_server("materials-literature")
register_tools(mcp, {
    "search_literature_tool": search_literature,
    "search_online_literature": search_online_literature,
})


if __name__ == "__main__":
    run_stdio(mcp)
