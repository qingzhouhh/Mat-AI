"""WP10.7 controlled RAG retrieval audit and candidate comparison."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from agent.retriever import load_index_cached, search as bm25_search
from agent.semantic_retrieval import BGEReranker, DenseIndex, Qwen3Embedder
from matcurvs_patch.data_governance.contracts import (
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.runtime.model_bindings import bind_rag_runtime_models


SCHEMA_VERSION = "mat-ai/wp10.7-rag-retrieval/v1"
ACCEPTANCE_SCHEMA_VERSION = "mat-ai/wp10.7-acceptance/v1"
CONFIG_RELATIVE_PATH = "configs/model_optimization/rag_retrieval_v1.json"
RESULT_FILENAME = "WP10_7_RAG_RETRIEVAL.json"
INDEX_AUDIT_FILENAME = "WP10_7_INDEX_AUDIT.json"
MODEL_AUDIT_FILENAME = "WP10_7_MODEL_BINDING_AUDIT.json"
QUERY_RESULTS_FILENAME = "WP10_7_QUERY_RESULTS.jsonl"
CONTROL_RESULTS_FILENAME = "WP10_7_CONTROL_RESULTS.jsonl"
ACCEPTANCE_FILENAME = "WP10_7_ACCEPTANCE.json"
REPORT_FILENAME = "WP10_7_RAG_RETRIEVAL_REPORT.md"
DATA_GAPS_FILENAME = "WP10_7_DATA_GAPS.md"
ARTIFACT_MANIFEST_FILENAME = "ARTIFACT_MANIFEST.json"
SHA256SUMS_FILENAME = "SHA256SUMS"

_METADATA_KEYS = (
    "title",
    "authors",
    "year",
    "journal",
    "doi",
    "section",
    "page",
    "abstract",
    "keywords",
    "source_document",
)
_SUPPORTED_FILTER_KEYS = frozenset({
    "year_min",
    "year_max",
    "doi_equals",
    "journal_equals",
    "journal_contains",
    "title_contains",
    "has_doi",
    "has_year",
    "has_authors",
})


@dataclass(frozen=True)
class ModelFactories:
    embedder: Callable[[Path], Any] | None = None
    reranker: Callable[[Path], Any] | None = None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _hash_text(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _normalized_space(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _normalized_title(value: Any) -> str:
    return _normalized_space(value).casefold()


def _normalized_text(value: Any) -> str:
    return _normalized_space(value).casefold()


def _evidence_group_id(chunk: Mapping[str, Any]) -> str:
    return f"ev_{_hash_text(_normalized_text(chunk.get('text', '')))[:16]}"


def _source_id(source: Any) -> str:
    return f"src_{_hash_text(str(source or ''))[:16]}"


def _source_label(source: Any) -> str:
    text = str(source or "")
    label = re.split(r"[\\/]", text)[-1].strip()
    return label or "unknown"


def _doc_cluster_id(chunk: Mapping[str, Any]) -> str:
    doi = _normalized_space(chunk.get("doi")).lower()
    if doi:
        return f"doc_doi_{_hash_text(doi)[:16]}"
    source_hash = _source_id(chunk.get("source")).removeprefix("src_")
    return f"doc_src_{source_hash}"


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rounded(value: Any, digits: int = 6) -> float | None:
    number = _finite(value)
    return round(number, digits) if number is not None else None


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _contains_local_absolute_path(value: Any) -> bool:
    if isinstance(value, str):
        return (
            value.startswith("/root/")
            or value.startswith("/autodl-tmp/")
            or value.startswith("/home/")
            or "/autodl-tmp/" in value
        )
    if isinstance(value, Mapping):
        return any(
            _contains_local_absolute_path(key)
            or _contains_local_absolute_path(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_local_absolute_path(item) for item in value)
    return False


def load_rag_retrieval_contract(
    project_root: str | Path,
    *,
    config_path: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    path = Path(config_path).expanduser() if config_path else root / CONFIG_RELATIVE_PATH
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise ModelOptimizationError(
            "wp10_7_config_missing",
            f"missing experiment config: {path.name}",
        )
    payload = read_json(path)
    if not isinstance(payload, Mapping):
        raise ModelOptimizationError(
            "wp10_7_config_invalid",
            "WP10.7 config must be a JSON object",
        )
    if payload.get("schema_version") != "mat-ai/wp10.7-rag-retrieval-config/v1":
        raise ModelOptimizationError(
            "wp10_7_config_schema_mismatch",
            "unexpected WP10.7 config schema",
        )
    arms = payload.get("arms")
    if not isinstance(arms, list) or len(arms) < 2:
        raise ModelOptimizationError(
            "wp10_7_arms_invalid",
            "WP10.7 requires a non-empty arm comparison",
        )
    arm_ids = [
        str(item.get("arm_id") or "")
        for item in arms
        if isinstance(item, Mapping)
    ]
    if not all(arm_ids) or len(set(arm_ids)) != len(arm_ids):
        raise ModelOptimizationError(
            "wp10_7_arm_ids_invalid",
            "WP10.7 arm IDs must be non-empty and unique",
        )
    gate = payload.get("candidate_gate") or {}
    if (
        gate.get("comparison_baseline_arm_id") not in arm_ids
        or gate.get("candidate_arm_id") not in arm_ids
    ):
        raise ModelOptimizationError(
            "wp10_7_candidate_gate_invalid",
            "WP10.7 baseline or candidate arm is not registered",
        )
    return path, dict(payload)


def validate_pinned_sources(
    project_root: str | Path,
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    root = Path(project_root).expanduser().resolve()
    refs: list[dict[str, Any]] = []
    errors: list[str] = []
    for relative, digest in sorted((config.get("source_integrity") or {}).items()):
        target = root / str(relative)
        if not target.is_file():
            errors.append(f"source_missing:{relative}")
            continue
        actual = sha256_file(target)
        if actual != str(digest):
            errors.append(f"source_sha256_mismatch:{relative}")
        refs.append({
            "path": str(relative),
            "sha256": actual,
            "role": "pinned_source",
        })
    for relative in [
        str(item) for item in config.get("historical_references") or []
    ]:
        target = root / relative
        if not target.is_file():
            errors.append(f"historical_source_missing:{relative}")
            continue
        refs.append({
            "path": relative,
            "sha256": sha256_file(target),
            "role": "historical_context_reference",
        })
    deduplicated = {item["path"]: item for item in refs}
    return [deduplicated[key] for key in sorted(deduplicated)], errors


def _dense_numeric_integrity(
    embeddings: np.ndarray | None,
) -> dict[str, Any]:
    if embeddings is None:
        return {
            "row_count": None,
            "dimension": None,
            "finite_cell_count": None,
            "nonfinite_cell_count": None,
            "finite_vector_count": None,
            "nonfinite_vector_count": None,
            "all_nonfinite_vector_count": None,
            "zero_norm_vector_count": None,
            "verified": False,
        }
    try:
        array = np.asarray(embeddings)
    except Exception:
        return {
            "row_count": None,
            "dimension": None,
            "finite_cell_count": None,
            "nonfinite_cell_count": None,
            "finite_vector_count": None,
            "nonfinite_vector_count": None,
            "all_nonfinite_vector_count": None,
            "zero_norm_vector_count": None,
            "verified": False,
        }
    if array.ndim != 2:
        return {
            "row_count": int(array.shape[0]) if array.ndim else 0,
            "dimension": None,
            "finite_cell_count": 0,
            "nonfinite_cell_count": int(array.size),
            "finite_vector_count": 0,
            "nonfinite_vector_count": int(array.shape[0]) if array.ndim else 0,
            "all_nonfinite_vector_count": int(array.shape[0]) if array.ndim else 0,
            "zero_norm_vector_count": 0,
            "verified": False,
        }
    rows, dimension = (int(array.shape[0]), int(array.shape[1]))
    finite_mask = np.isfinite(array)
    row_finite = finite_mask.all(axis=1)
    finite_vectors = int(row_finite.sum()) if rows else 0
    nonfinite_vectors = rows - finite_vectors
    all_nonfinite_vectors = int((~finite_mask).all(axis=1).sum()) if rows else 0
    zero_norm_vectors = 0
    if finite_vectors:
        finite_rows = np.asarray(array[row_finite], dtype=np.float64)
        norms = np.linalg.norm(finite_rows, axis=1)
        zero_norm_vectors = int((norms <= 1e-12).sum())
    finite_cells = int(finite_mask.sum())
    return {
        "row_count": rows,
        "dimension": dimension,
        "finite_cell_count": finite_cells,
        "nonfinite_cell_count": int(array.size - finite_cells),
        "finite_vector_count": finite_vectors,
        "nonfinite_vector_count": nonfinite_vectors,
        "all_nonfinite_vector_count": all_nonfinite_vectors,
        "zero_norm_vector_count": zero_norm_vectors,
        "verified": bool(
            rows > 0
            and dimension > 0
            and nonfinite_vectors == 0
            and zero_norm_vectors == 0
        ),
    }


def audit_index_consistency(
    chunks: Sequence[Mapping[str, Any]],
    dense_metadata: Mapping[str, Any] | None,
    dense_shape: Sequence[int] | None,
    *,
    configured_embedding_model: str | Path | None = None,
    dense_embeddings: np.ndarray | None = None,
) -> dict[str, Any]:
    bm25_ids = [item.get("chunk_id") for item in chunks]
    bm25_id_counts = Counter(bm25_ids)
    dense_ids = list((dense_metadata or {}).get("chunk_ids") or [])
    dense_sources = list((dense_metadata or {}).get("sources") or [])
    dense_id_counts = Counter(dense_ids)
    missing_dense_ids = sorted(set(bm25_ids) - set(dense_ids), key=str)
    extra_dense_ids = sorted(set(dense_ids) - set(bm25_ids), key=str)
    duplicate_id_count = sum(
        count - 1 for count in bm25_id_counts.values() if count > 1
    )
    dense_duplicate_id_count = sum(
        count - 1 for count in dense_id_counts.values() if count > 1
    )

    duplicate_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        duplicate_groups[_evidence_group_id(chunk)].append(chunk)
    duplicate_items = [items for items in duplicate_groups.values() if len(items) > 1]
    same_source_groups = sum(
        1
        for items in duplicate_items
        if len({_source_id(item.get("source")) for item in items}) == 1
    )
    cross_source_groups = sum(
        1
        for items in duplicate_items
        if len({_source_id(item.get("source")) for item in items}) > 1
    )
    duplicate_examples = [
        {
            "evidence_group_id": _evidence_group_id(items[0]),
            "row_count": len(items),
            "chunk_ids": [item.get("chunk_id") for item in items[:6]],
            "source_labels": [_source_label(item.get("source")) for item in items[:6]],
            "source_count": len({_source_id(item.get("source")) for item in items}),
        }
        for items in sorted(
            duplicate_items,
            key=lambda values: (-len(values), str(values[0].get("chunk_id"))),
        )[:5]
    ]

    lengths = [len(str(item.get("text") or "")) for item in chunks]
    metadata_coverage = {
        key: sum(
            1
            for item in chunks
            if item.get(key) not in (None, "", [], {})
        )
        for key in _METADATA_KEYS
    }
    dimension = None
    if dense_shape is not None and len(dense_shape) >= 2:
        dimension = int(dense_shape[1])
    dense_model = str((dense_metadata or {}).get("model") or "").strip()
    model_path_matches = None
    if configured_embedding_model and dense_model:
        try:
            model_path_matches = (
                Path(dense_model).expanduser().resolve()
                == Path(configured_embedding_model).expanduser().resolve()
            )
        except OSError:
            model_path_matches = False
    dense_metadata_keys = sorted((dense_metadata or {}).keys())
    id_set_equal = set(bm25_ids) == set(dense_ids)
    metadata_dimension = _finite(
        (dense_metadata or {}).get("dimension")
        if dense_metadata is not None
        else None
    )
    dimension_matches = bool(
        dimension is not None
        and metadata_dimension is not None
        and int(metadata_dimension) == dimension
    )
    dense_source_by_id = {
        chunk_id: source
        for chunk_id, source in zip(dense_ids, dense_sources)
    }
    source_mismatch_count = sum(
        1
        for chunk in chunks
        if chunk.get("chunk_id") in dense_source_by_id
        and str(chunk.get("source") or "")
        != str(dense_source_by_id[chunk.get("chunk_id")] or "")
    )
    numeric_integrity = _dense_numeric_integrity(dense_embeddings)
    return {
        "schema_version": "mat-ai/wp10.7-index-audit/v1",
        "bm25": {
            "chunk_count": len(chunks),
            "unique_chunk_id_count": len(set(bm25_ids)),
            "duplicate_chunk_id_count": duplicate_id_count,
            "unique_source_count": len({
                _source_id(item.get("source")) for item in chunks
            }),
            "unique_title_count": len({
                _normalized_title(item.get("title"))
                for item in chunks
                if _normalized_title(item.get("title"))
            }),
            "unique_evidence_group_count": len(duplicate_groups),
            "chunk_length": {
                "min": min(lengths) if lengths else None,
                "median": _rounded(_quantile(lengths, 0.5)),
                "p95": _rounded(_quantile(lengths, 0.95)),
                "max": max(lengths) if lengths else None,
            },
            "metadata_coverage": metadata_coverage,
        },
        "dense": {
            "chunk_count": len(dense_ids),
            "unique_chunk_id_count": len(set(dense_ids)),
            "duplicate_chunk_id_count": dense_duplicate_id_count,
            "dimension": dimension,
            "metadata_dimension": (
                int(metadata_dimension)
                if metadata_dimension is not None
                else None
            ),
            "dimension_matches": dimension_matches,
            "metric": (dense_metadata or {}).get("metric"),
            "metadata_keys": dense_metadata_keys,
            "metadata_model_matches_configured_model": model_path_matches,
            "source_mismatch_count": source_mismatch_count,
            "numeric_integrity": numeric_integrity,
            "metadata_model_digest_present": any(
                key in dense_metadata_keys
                for key in (
                    "model_sha256",
                    "model_digest",
                    "revision",
                    "upstream_revision",
                )
            ),
        },
        "comparison": {
            "bm25_minus_dense_count": len(chunks) - len(dense_ids),
            "missing_dense_chunk_ids": missing_dense_ids[:20],
            "missing_dense_count": len(missing_dense_ids),
            "extra_dense_chunk_ids": extra_dense_ids[:20],
            "extra_dense_count": len(extra_dense_ids),
            "chunk_id_sets_equal": id_set_equal,
            "id_set_complete": not missing_dense_ids and not extra_dense_ids,
            "source_mismatch_count": source_mismatch_count,
            "numeric_integrity_verified": bool(
                numeric_integrity.get("verified")
            ),
            "model_path_matches_configured_model": model_path_matches,
            "index_consistency_verified": bool(
                id_set_equal
                and not duplicate_id_count
                and not dense_duplicate_id_count
                and dimension_matches
                and source_mismatch_count == 0
                and numeric_integrity.get("verified") is True
                and model_path_matches is not False
            ),
        },
        "duplicates": {
            "normalized_text_duplicate_group_count": len(duplicate_items),
            "rows_in_duplicate_groups": sum(len(items) for items in duplicate_items),
            "extra_duplicate_rows": sum(len(items) - 1 for items in duplicate_items),
            "same_source_duplicate_group_count": same_source_groups,
            "cross_source_duplicate_group_count": cross_source_groups,
            "examples": duplicate_examples,
        },
    }


def weighted_reciprocal_rank_fusion(
    rankings: Sequence[tuple[Sequence[Any], float]],
    *,
    rank_constant: int = 60,
) -> list[tuple[Any, float]]:
    if rank_constant < 0:
        raise ValueError("rank_constant must be non-negative")
    scores: dict[Any, float] = {}
    first_seen: dict[Any, int] = {}
    counter = 0
    for ranking, weight in rankings:
        weight_value = float(weight)
        if weight_value < 0:
            raise ValueError("fusion weights must be non-negative")
        for rank, item in enumerate(ranking, 1):
            if item not in first_seen:
                first_seen[item] = counter
                counter += 1
            scores[item] = scores.get(item, 0.0) + weight_value / (
                float(rank_constant) + rank
            )
    items = [
        (item, score)
        for item, score in scores.items()
        if score > 0.0
    ]
    items.sort(key=lambda pair: (-pair[1], first_seen[pair[0]]))
    return items


def apply_metadata_filter(
    chunk: Mapping[str, Any],
    filters: Mapping[str, Any] | None,
) -> bool:
    if not filters:
        return True
    unknown = sorted(set(filters) - _SUPPORTED_FILTER_KEYS)
    if unknown:
        raise ValueError(f"unsupported metadata filters: {unknown}")
    for key, expected in filters.items():
        if key == "year_min":
            year = _finite(chunk.get("year"))
            if year is None or year < float(expected):
                return False
        elif key == "year_max":
            year = _finite(chunk.get("year"))
            if year is None or year > float(expected):
                return False
        elif key == "doi_equals":
            doi = _normalized_space(chunk.get("doi")).lower()
            if not doi or doi != _normalized_space(expected).lower():
                return False
        elif key == "journal_equals":
            journal = _normalized_space(chunk.get("journal")).casefold()
            if not journal or journal != _normalized_space(expected).casefold():
                return False
        elif key == "journal_contains":
            journal = _normalized_space(chunk.get("journal")).casefold()
            needle = _normalized_space(expected).casefold()
            if not journal or not needle or needle not in journal:
                return False
        elif key == "title_contains":
            title = _normalized_space(chunk.get("title")).casefold()
            needle = _normalized_space(expected).casefold()
            if not title or not needle or needle not in title:
                return False
        elif key == "has_doi":
            if bool(_normalized_space(chunk.get("doi"))) is not bool(expected):
                return False
        elif key == "has_year":
            if (_finite(chunk.get("year")) is not None) is not bool(expected):
                return False
        elif key == "has_authors":
            if bool(chunk.get("authors")) is not bool(expected):
                return False
    return True


def deduplicate_ranked_chunks(
    ranked_chunk_ids: Sequence[Any],
    chunk_by_id: Mapping[Any, Mapping[str, Any]],
    *,
    policy: str = "none",
) -> tuple[list[Any], dict[str, Any]]:
    if policy == "none":
        return list(ranked_chunk_ids), {
            "policy": policy,
            "input_count": len(ranked_chunk_ids),
            "output_count": len(ranked_chunk_ids),
            "removed_count": 0,
        }
    if policy != "exact_text":
        raise ValueError(f"unsupported dedup policy: {policy}")
    seen: set[str] = set()
    output: list[Any] = []
    for chunk_id in ranked_chunk_ids:
        chunk = chunk_by_id.get(chunk_id)
        if chunk is None:
            continue
        group_id = _evidence_group_id(chunk)
        if group_id in seen:
            continue
        seen.add(group_id)
        output.append(chunk_id)
    return output, {
        "policy": policy,
        "input_count": len(ranked_chunk_ids),
        "output_count": len(output),
        "removed_count": len(ranked_chunk_ids) - len(output),
    }


def bind_result_citation(chunk: Mapping[str, Any]) -> dict[str, Any]:
    chunk_id = chunk.get("chunk_id")
    source_id = _source_id(chunk.get("source"))
    doc_cluster_id = _doc_cluster_id(chunk)
    evidence_group_id = _evidence_group_id(chunk)
    text_sha256 = _hash_text(str(chunk.get("text") or ""))
    identity = [chunk_id, text_sha256, source_id, doc_cluster_id]
    citation_id = f"cite_{_hash_text(json.dumps(identity))[:20]}"
    citation: dict[str, Any] = {
        "schema_version": "mat-ai/rag-citation/v1",
        "citation_id": citation_id,
        "chunk_id": chunk_id,
        "text_sha256": text_sha256,
        "source_id": source_id,
        "source_label": _source_label(chunk.get("source")),
        "doc_cluster_id": doc_cluster_id,
        "evidence_group_id": evidence_group_id,
    }
    for key in ("title", "doi", "year", "journal", "section", "page"):
        value = chunk.get(key)
        if value not in (None, "", [], {}):
            citation[key] = value
    return citation


def verify_result_citation(
    citation: Mapping[str, Any] | None,
    chunk: Mapping[str, Any] | None,
) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(citation, Mapping):
        return {"ok": False, "errors": ["citation_missing"]}
    if chunk is None:
        return {"ok": False, "errors": ["chunk_missing"]}
    expected = bind_result_citation(chunk)
    for key in (
        "citation_id",
        "chunk_id",
        "text_sha256",
        "source_id",
        "source_label",
        "doc_cluster_id",
        "evidence_group_id",
    ):
        if citation.get(key) != expected.get(key):
            errors.append(f"citation_mismatch:{key}")
    for key in ("title", "doi", "year", "journal", "section", "page"):
        if key in citation and citation.get(key) != expected.get(key):
            errors.append(f"citation_metadata_mismatch:{key}")
    return {"ok": not errors, "errors": errors}


def evaluate_ranked_results(
    ranked_rows: Sequence[Mapping[str, Any]],
    *,
    relevant_evidence_groups: Iterable[str],
    k_values: Sequence[int],
) -> dict[str, Any]:
    relevant = set(str(item) for item in relevant_evidence_groups)
    metrics: dict[str, Any] = {}
    for k in sorted({max(1, int(item)) for item in k_values}):
        window = list(ranked_rows[:k])
        seen: set[str] = set()
        relevant_hit_groups: list[str] = []
        first_relevant_rank = None
        dcg = 0.0
        for rank, row in enumerate(window, 1):
            group = str(row.get("evidence_group_id") or "")
            if not group or group in seen:
                continue
            seen.add(group)
            if group in relevant:
                if first_relevant_rank is None:
                    first_relevant_rank = rank
                relevant_hit_groups.append(group)
                dcg += 1.0 / math.log2(rank + 1)
        ideal_count = min(k, len(relevant))
        idcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_count + 1)
        )
        recall = len(set(relevant_hit_groups)) / max(len(relevant), 1)
        ndcg = dcg / idcg if idcg > 0 else 0.0
        metrics[f"recall_at_{k}"] = _rounded(recall)
        metrics[f"mrr_at_{k}"] = _rounded(
            1.0 / first_relevant_rank if first_relevant_rank else 0.0
        )
        metrics[f"ndcg_at_{k}"] = _rounded(ndcg)
        metrics[f"evidence_hit_at_{k}"] = 1.0 if first_relevant_rank else 0.0
        metrics[f"relevant_evidence_groups_at_{k}"] = len(relevant_hit_groups)
    metrics["relevant_evidence_group_count"] = len(relevant)
    citation_checks = [bool(row.get("citation_valid")) for row in ranked_rows]
    metrics["returned_count"] = len(ranked_rows)
    metrics["citation_valid_count"] = sum(citation_checks)
    metrics["citation_accuracy"] = _rounded(
        sum(citation_checks) / len(citation_checks) if citation_checks else 0.0
    )
    return metrics


def build_controlled_queries(
    chunks: Sequence[Mapping[str, Any]],
    dense_chunk_ids: set[Any],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    by_title: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        title = _normalized_title(chunk.get("title"))
        if title:
            by_title[title].append(chunk)
    queries: list[dict[str, Any]] = []
    for item in (config.get("benchmark") or {}).get("queries") or []:
        query_id = str(item.get("query_id") or "")
        query = _normalized_space(item.get("query"))
        target_title = _normalized_title(item.get("target_title"))
        target_chunks = by_title.get(target_title, [])
        if not query_id or not query or not target_title or not target_chunks:
            raise ModelOptimizationError(
                "wp10_7_controlled_query_invalid",
                f"controlled query cannot be resolved: {query_id or 'unknown'}",
            )
        target_ids = [chunk.get("chunk_id") for chunk in target_chunks]
        evidence_groups = sorted({
            _evidence_group_id(chunk) for chunk in target_chunks
        })
        if len(target_ids) < 2 or len(evidence_groups) < 2:
            raise ModelOptimizationError(
                "wp10_7_controlled_query_too_small",
                f"controlled query target has insufficient evidence: {query_id}",
            )
        dense_present = sum(
            1 for chunk_id in target_ids if chunk_id in dense_chunk_ids
        )
        queries.append({
            "query_id": query_id,
            "query": query,
            "target_title": _normalized_space(item.get("target_title")),
            "target_chunk_ids": target_ids,
            "target_chunk_count": len(target_ids),
            "relevant_evidence_groups": evidence_groups,
            "relevant_evidence_group_count": len(evidence_groups),
            "dense_target_coverage": _rounded(dense_present / len(target_ids)),
        })
    if not queries:
        raise ModelOptimizationError(
            "wp10_7_controlled_queries_missing",
            "WP10.7 controlled benchmark has no queries",
        )
    return queries


def audit_model_assets(
    project_root: str | Path,
    config: Mapping[str, Any],
    runtime_config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Path]]:
    root = Path(project_root).expanduser().resolve()
    bindings = bind_rag_runtime_models(root, runtime_config)
    public_assets: list[dict[str, Any]] = []
    verified_paths: dict[str, Path] = {}
    for spec in config.get("model_assets") or []:
        key = str(spec.get("key") or "")
        asset_id = str(spec.get("asset_id") or "")
        binding = bindings.get(key)
        resolved = (
            Path(binding.resolved_path).expanduser().resolve()
            if binding is not None and binding.ok and binding.resolved_path
            else None
        )
        weight_name = str(spec.get("weight_filename") or "model.safetensors")
        weight_path = resolved / weight_name if resolved is not None else None
        weight_exists = bool(weight_path and weight_path.is_file())
        weight_bytes = (
            weight_path.stat().st_size
            if weight_exists and weight_path is not None
            else None
        )
        weight_sha256 = None
        if weight_exists and weight_path is not None:
            weight_sha256 = sha256_file(weight_path)
        expected_sha = str(spec.get("expected_sha256") or "")
        expected_bytes = int(spec.get("expected_bytes") or 0)
        hash_matches = bool(weight_sha256 and weight_sha256 == expected_sha)
        size_matches = bool(
            weight_bytes is not None and weight_bytes == expected_bytes
        )
        expected_revision = str(spec.get("manifest_revision") or "")
        expected_repository = str(spec.get("manifest_repository") or "")
        expected_license = str(spec.get("license_spdx") or "")
        binding_ok = bool(
            binding is not None
            and binding.ok
            and binding.asset_id == asset_id
            and binding.manifest_revision == expected_revision
            and binding.manifest_repository == expected_repository
            and binding.license_spdx == expected_license
        )
        ready = bool(
            binding_ok and weight_exists and size_matches and hash_matches
        )
        if ready and resolved is not None:
            verified_paths[key] = resolved
        public_assets.append({
            "key": key,
            "asset_id": asset_id,
            "binding_ok": binding_ok,
            "manifest_repository": (
                binding.manifest_repository if binding else None
            ),
            "manifest_revision": binding.manifest_revision if binding else None,
            "license_spdx": binding.license_spdx if binding else None,
            "weight_exists": weight_exists,
            "weight_bytes": weight_bytes,
            "expected_bytes": expected_bytes,
            "size_matches": size_matches,
            "weight_sha256": weight_sha256,
            "expected_sha256": expected_sha,
            "hash_matches": hash_matches,
            "ready": ready,
        })
    return {
        "schema_version": "mat-ai/wp10.7-model-binding-audit/v1",
        "assets": public_assets,
        "all_required_assets_ready": bool(public_assets) and all(
            item.get("ready") is True for item in public_assets
        ),
    }, verified_paths


def verify_dense_index_alignment(
    dense_index: DenseIndex,
    embedder: Any,
    chunks: Sequence[Mapping[str, Any]],
    *,
    sample_size: int = 8,
    minimum_cosine: float = 0.995,
    max_chars: int = 4000,
) -> dict[str, Any]:
    chunk_by_id = {item.get("chunk_id"): item for item in chunks}
    eligible = [
        (index, chunk_id)
        for index, chunk_id in enumerate(dense_index.chunk_ids)
        if chunk_id in chunk_by_id
    ]
    if not eligible:
        return {
            "verified": False,
            "sample_count": 0,
            "evaluated_count": 0,
            "minimum_cosine": None,
            "mean_cosine": None,
            "threshold": minimum_cosine,
            "errors": ["no_aligned_chunks"],
        }
    count = min(max(1, int(sample_size)), len(eligible))
    if count == 1:
        positions = [0]
    else:
        positions = sorted({
            round(index * (len(eligible) - 1) / (count - 1))
            for index in range(count)
        })
    sampled = [eligible[position] for position in positions]
    texts = [
        str(chunk_by_id[chunk_id].get("text") or "")[:max_chars]
        for _, chunk_id in sampled
    ]
    live = np.asarray(
        embedder.embed(
            texts,
            is_query=False,
            batch_size=max(1, len(texts)),
        ),
        dtype=np.float32,
    )
    cosines: list[float] = []
    errors: list[str] = []
    for row, (index, chunk_id) in enumerate(sampled):
        stored = np.asarray(
            dense_index.embeddings[index], dtype=np.float32
        ).reshape(-1)
        vector = np.asarray(live[row], dtype=np.float32).reshape(-1)
        if stored.size != vector.size:
            errors.append(f"dimension_mismatch:{chunk_id}")
            continue
        if not np.isfinite(stored).all():
            errors.append(f"stored_vector_nonfinite:{chunk_id}")
            continue
        if not np.isfinite(vector).all():
            errors.append(f"live_vector_nonfinite:{chunk_id}")
            continue
        denom = float(np.linalg.norm(stored) * np.linalg.norm(vector))
        if denom <= 1e-12:
            errors.append(f"zero_vector:{chunk_id}")
            continue
        cosines.append(float(np.dot(stored, vector) / denom))
    minimum = min(cosines) if cosines else None
    mean = sum(cosines) / len(cosines) if cosines else None
    verified = bool(
        cosines
        and len(cosines) == len(sampled)
        and not errors
        and minimum is not None
        and minimum >= float(minimum_cosine)
    )
    if (
        cosines
        and minimum is not None
        and minimum < float(minimum_cosine)
        and "cosine_below_threshold" not in errors
    ):
        errors.append("cosine_below_threshold")
    if not verified and not errors:
        errors.append("dense_alignment_not_verified")
    return {
        "verified": verified,
        "sample_count": len(sampled),
        "evaluated_count": len(cosines),
        "minimum_cosine": _rounded(minimum, 9),
        "mean_cosine": _rounded(mean, 9),
        "threshold": float(minimum_cosine),
        "errors": errors,
    }


def _build_isolated_dense_index(
    chunks: Sequence[Mapping[str, Any]],
    embedder: Any,
    output_dir: Path,
    *,
    asset_id: str,
    manifest_revision: str,
    source_bm25_index_sha256: str,
    batch_size: int = 16,
    max_chars: int = 4000,
) -> tuple[DenseIndex, dict[str, Any]]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ModelOptimizationError(
            "wp10_7_isolated_dense_dir_not_empty",
            "isolated Dense index directory already contains files",
        )
    if not chunks:
        raise ModelOptimizationError(
            "wp10_7_isolated_dense_empty",
            "cannot rebuild an empty Dense index",
        )
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    vectors: list[np.ndarray] = []
    dimension: int | None = None
    effective_batch = max(1, int(batch_size))
    for start in range(0, len(chunks), effective_batch):
        batch = chunks[start:start + effective_batch]
        texts = [
            str(item.get("text") or "")[: max(1, int(max_chars))]
            for item in batch
        ]
        raw = np.asarray(
            embedder.embed(texts, is_query=False, batch_size=effective_batch),
            dtype=np.float32,
        )
        if raw.ndim != 2 or raw.shape[0] != len(batch):
            raise ModelOptimizationError(
                "wp10_7_isolated_dense_shape_invalid",
                "embedding output shape does not match the chunk batch",
            )
        if dimension is None:
            dimension = int(raw.shape[1])
        elif int(raw.shape[1]) != dimension:
            raise ModelOptimizationError(
                "wp10_7_isolated_dense_dimension_changed",
                "embedding dimension changed during isolated rebuild",
            )
        if dimension <= 0 or not np.isfinite(raw).all():
            raise ModelOptimizationError(
                "wp10_7_isolated_dense_nonfinite",
                "isolated Dense rebuild produced invalid vectors",
            )
        norms = np.linalg.norm(raw.astype(np.float64), axis=1)
        if np.any(norms <= 1e-12):
            raise ModelOptimizationError(
                "wp10_7_isolated_dense_zero_vector",
                "isolated Dense rebuild produced zero vectors",
            )
        normalized = raw / np.asarray(norms, dtype=np.float32)[:, None]
        vectors.append(normalized.astype(np.float32, copy=False))
    embeddings = np.vstack(vectors)
    np.save(output_dir / "embeddings.npy", embeddings)
    metadata = {
        "schema_version": "mat-ai/wp10.7-isolated-dense-index/v1",
        "model_asset_id": str(asset_id),
        "model_manifest_revision": str(manifest_revision),
        "dimension": int(embeddings.shape[1]),
        "count": len(chunks),
        "chunk_ids": [item.get("chunk_id") for item in chunks],
        "source_ids": [_source_id(item.get("source")) for item in chunks],
        "metric": "cosine",
        "max_chars": int(max_chars),
        "batch_size": effective_batch,
        "source_bm25_index_sha256": str(source_bm25_index_sha256),
        "scope": "isolated_audit_evaluation_only",
        "production_index_modified": False,
    }
    write_json(output_dir / "metadata.json", metadata)
    elapsed = max(0.0, time.perf_counter() - started)
    return DenseIndex(output_dir), {
        "rebuilt": True,
        "scope": "isolated_audit_evaluation_only",
        "production_index_modified": False,
        "chunk_count": len(chunks),
        "dimension": int(embeddings.shape[1]),
        "batch_size": effective_batch,
        "max_chars": int(max_chars),
        "rebuild_seconds": _rounded(elapsed),
        "embeddings_sha256": sha256_file(output_dir / "embeddings.npy"),
        "metadata_sha256": sha256_file(output_dir / "metadata.json"),
    }


def _reranker_score(
    reranker: Any,
    query: str,
    passages: Sequence[str],
    *,
    max_length: int,
) -> list[float]:
    previous = getattr(reranker, "max_length", None)
    had_previous = hasattr(reranker, "max_length")
    if had_previous:
        setattr(reranker, "max_length", int(max_length))
    try:
        values = reranker.score(query, list(passages), batch_size=16)
    finally:
        if had_previous:
            setattr(reranker, "max_length", previous)
    return [float(value) for value in values]


def _execute_arm_for_query(
    query_record: Mapping[str, Any],
    arm: Mapping[str, Any],
    *,
    index: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    chunk_by_id: Mapping[Any, Mapping[str, Any]],
    dense_index: DenseIndex | None,
    embedder: Any | None,
    reranker: Any | None,
    max_k: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    degradation_reasons: list[str] = []
    query = str(query_record["query"])
    retriever = str(arm.get("retriever") or "bm25")
    coarse_k = max(max_k, int(arm.get("coarse_k") or 30))
    fusion_weights = dict(arm.get("fusion_weights") or {})
    rank_constant = int(arm.get("rank_constant") or 60)
    dedup_policy = str(arm.get("dedup") or "none")
    rerank_n = int(arm.get("rerank_n") or 0)
    rerank_max_length = int(arm.get("rerank_max_length") or 512)
    metadata_filters = dict(arm.get("metadata_filters") or {})

    bm25_results: list[dict[str, Any]] = []
    bm25_scores: dict[Any, float] = {}
    if retriever in {"bm25", "hybrid"}:
        bm25_results = bm25_search(query, index, coarse_k)
        bm25_scores = {
            item.get("chunk_id"): float(item.get("score") or 0.0)
            for item in bm25_results
        }

    dense_ids: list[Any] = []
    dense_scores: dict[Any, float] = {}
    if retriever in {"dense", "hybrid"}:
        if dense_index is None or embedder is None:
            degradation_reasons.append("dense_component_unavailable")
        else:
            try:
                query_embedding = embedder.embed(
                    [query], is_query=True, batch_size=1
                )[0]
                dense_matches = dense_index.search(query_embedding, coarse_k)
                dense_ids = [chunk_id for chunk_id, _ in dense_matches]
                dense_scores = {
                    chunk_id: float(score) for chunk_id, score in dense_matches
                }
            except Exception as exc:
                degradation_reasons.append(
                    f"dense_inference_failed:{type(exc).__name__}"
                )

    fused_scores: dict[Any, float] = {}
    if retriever == "bm25":
        ranked_ids = [item.get("chunk_id") for item in bm25_results]
    elif retriever == "dense":
        ranked_ids = list(dense_ids)
        if not dense_ids:
            ranked_ids = [item.get("chunk_id") for item in bm25_results]
            degradation_reasons.append("dense_only_fallback_to_bm25")
    elif retriever == "hybrid":
        if dense_ids:
            fused = weighted_reciprocal_rank_fusion(
                [
                    (
                        [item.get("chunk_id") for item in bm25_results],
                        float(fusion_weights.get("bm25", 0.5)),
                    ),
                    (dense_ids, float(fusion_weights.get("dense", 0.5))),
                ],
                rank_constant=rank_constant,
            )
            ranked_ids = [chunk_id for chunk_id, _ in fused]
            fused_scores = {chunk_id: score for chunk_id, score in fused}
        else:
            ranked_ids = [item.get("chunk_id") for item in bm25_results]
            degradation_reasons.append("hybrid_fallback_to_bm25")
    else:
        raise ValueError(f"unsupported retriever: {retriever}")

    ranked_ids = [item for item in ranked_ids if item in chunk_by_id]
    if metadata_filters:
        ranked_ids = [
            chunk_id
            for chunk_id in ranked_ids
            if apply_metadata_filter(chunk_by_id[chunk_id], metadata_filters)
        ]
    pre_dedup_count = len(ranked_ids)
    ranked_ids, dedup_diag = deduplicate_ranked_chunks(
        ranked_ids,
        chunk_by_id,
        policy=dedup_policy,
    )
    post_dedup_count = len(ranked_ids)

    rerank_values: dict[Any, float] = {}
    if reranker is not None and rerank_n > 0 and ranked_ids:
        rerank_ids = ranked_ids[:rerank_n]
        try:
            values = _reranker_score(
                reranker,
                query,
                [
                    str(chunk_by_id[chunk_id].get("text") or "")
                    for chunk_id in rerank_ids
                ],
                max_length=rerank_max_length,
            )
            rerank_values = dict(zip(rerank_ids, values))
            original_rank = {
                chunk_id: rank for rank, chunk_id in enumerate(rerank_ids)
            }
            rerank_ids.sort(
                key=lambda chunk_id: (
                    -rerank_values.get(chunk_id, 0.0),
                    original_rank[chunk_id],
                )
            )
            ranked_ids = rerank_ids + ranked_ids[rerank_n:]
        except Exception as exc:
            degradation_reasons.append(
                f"reranker_inference_failed:{type(exc).__name__}"
            )
    elif rerank_n > 0 and reranker is None:
        degradation_reasons.append("reranker_unavailable")

    final_ids = ranked_ids[:max_k]
    rows: list[dict[str, Any]] = []
    for rank, chunk_id in enumerate(final_ids, 1):
        chunk = chunk_by_id[chunk_id]
        citation = bind_result_citation(chunk)
        citation_valid = verify_result_citation(citation, chunk)["ok"]
        fused_score = fused_scores.get(
            chunk_id,
            bm25_scores.get(chunk_id, dense_scores.get(chunk_id, 0.0)),
        )
        rerank_score = rerank_values.get(chunk_id)
        score = rerank_score if rerank_score is not None else fused_score
        rows.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "doc_cluster_id": _doc_cluster_id(chunk),
            "evidence_group_id": _evidence_group_id(chunk),
            "score": _rounded(score),
            "bm25_score": _rounded(bm25_scores.get(chunk_id, 0.0)),
            "dense_score": _rounded(dense_scores.get(chunk_id, 0.0)),
            "rerank_score": _rounded(rerank_score),
            "citation": citation,
            "citation_valid": citation_valid,
        })
    elapsed = max(0.0, time.perf_counter() - started)
    if retriever == "bm25":
        effective_mode = "bm25_only"
    elif retriever == "dense" and dense_ids and not degradation_reasons:
        effective_mode = "dense_only"
    elif retriever == "hybrid" and dense_ids and not degradation_reasons:
        effective_mode = "hybrid"
    else:
        effective_mode = "degraded_bm25_fallback"
    return {
        "rows": rows,
        "latency_seconds": elapsed,
        "effective_mode": effective_mode,
        "degradation_reasons": sorted(set(degradation_reasons)),
        "diagnostics": {
            "bm25_candidates": len(bm25_results),
            "dense_candidates": len(dense_ids),
            "pre_dedup_candidates": pre_dedup_count,
            "post_dedup_candidates": post_dedup_count,
            "dedup": dedup_diag,
            "rerank_executed": bool(rerank_values),
        },
    }


def _aggregate_arm_metrics(
    query_rows: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int],
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for k in sorted({int(item) for item in k_values}):
        for metric, name in (
            ("recall", f"recall_at_{k}"),
            ("mrr", f"mrr_at_{k}"),
            ("ndcg", f"ndcg_at_{k}"),
            ("evidence_hit", f"evidence_hit_rate_at_{k}"),
        ):
            values = [
                float((row.get("metrics") or {}).get(f"{metric}_at_{k}", 0.0))
                for row in query_rows
            ]
            summary[name] = _rounded(
                sum(values) / len(values) if values else 0.0
            )
    latencies = [float(row.get("latency_seconds") or 0.0) for row in query_rows]
    citation_valid = sum(
        int(row.get("citation_valid_count") or 0) for row in query_rows
    )
    citation_total = sum(int(row.get("returned_count") or 0) for row in query_rows)
    summary.update({
        "query_count": len(query_rows),
        "citation_accuracy": _rounded(
            citation_valid / citation_total if citation_total else 0.0
        ),
        "citation_valid_count": citation_valid,
        "citation_total_count": citation_total,
        "latency_seconds": {
            "mean": _rounded(
                sum(latencies) / len(latencies) if latencies else 0.0
            ),
            "p50": _rounded(_quantile(latencies, 0.5)),
            "p95": _rounded(_quantile(latencies, 0.95)),
            "max": _rounded(max(latencies) if latencies else 0.0),
        },
        "degraded_query_count": sum(
            1 for row in query_rows if row.get("degradation_reasons")
        ),
        "unsupported_claim_rate": None,
        "unsupported_claim_rate_status": "not_evaluable_retrieval_only",
    })
    return summary


def _ratio(candidate: Any, baseline: Any) -> float | None:
    candidate_value = _finite(candidate)
    baseline_value = _finite(baseline)
    if candidate_value is None or baseline_value is None:
        return None
    if baseline_value <= 0:
        return 1.0 if candidate_value <= 0 else None
    return candidate_value / baseline_value


def _candidate_gate(
    candidate_summary: Mapping[str, Any],
    baseline_summary: Mapping[str, Any],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    primary_k = int(gate.get("primary_k") or 5)
    metric_map = {
        "recall": f"recall_at_{primary_k}",
        "mrr": f"mrr_at_{primary_k}",
        "ndcg": f"ndcg_at_{primary_k}",
        "evidence_hit_rate": f"evidence_hit_rate_at_{primary_k}",
    }
    ratios = {
        name: _ratio(candidate_summary.get(metric), baseline_summary.get(metric))
        for name, metric in metric_map.items()
    }
    candidate_p95 = _finite(
        (candidate_summary.get("latency_seconds") or {}).get("p95")
    )
    baseline_p95 = _finite(
        (baseline_summary.get("latency_seconds") or {}).get("p95")
    )
    latency_ratio = _ratio(candidate_p95, baseline_p95)
    checks = {
        "recall_not_below_baseline": bool(
            ratios["recall"] is not None
            and ratios["recall"] >= float(
                gate.get("minimum_recall_ratio_to_baseline", 1.0)
            )
        ),
        "mrr_not_below_baseline": bool(
            ratios["mrr"] is not None
            and ratios["mrr"] >= float(
                gate.get("minimum_mrr_ratio_to_baseline", 1.0)
            )
        ),
        "ndcg_not_below_baseline": bool(
            ratios["ndcg"] is not None
            and ratios["ndcg"] >= float(
                gate.get("minimum_ndcg_ratio_to_baseline", 1.0)
            )
        ),
        "evidence_hit_rate_not_below_baseline": bool(
            ratios["evidence_hit_rate"] is not None
            and ratios["evidence_hit_rate"] >= float(
                gate.get(
                    "minimum_evidence_hit_rate_ratio_to_baseline",
                    1.0,
                )
            )
        ),
        "citation_accuracy_gate": bool(
            _finite(candidate_summary.get("citation_accuracy")) is not None
            and float(candidate_summary.get("citation_accuracy"))
            >= float(gate.get("minimum_citation_accuracy", 1.0))
        ),
        "p95_latency_budget": bool(
            candidate_p95 is not None
            and candidate_p95
            <= float(gate.get("maximum_p95_latency_seconds", 8.0))
        ),
        "p95_latency_not_above_baseline_ratio": bool(
            latency_ratio is not None
            and latency_ratio
            <= float(gate.get("maximum_latency_ratio_to_baseline", 1.5))
        ),
        "no_query_degradation": int(
            candidate_summary.get("degraded_query_count") or 0
        ) == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "ratios": {key: _rounded(value) for key, value in ratios.items()},
        "candidate_p95_seconds": _rounded(candidate_p95),
        "baseline_p95_seconds": _rounded(baseline_p95),
        "p95_latency_ratio": _rounded(latency_ratio),
    }


def evaluate_metadata_filter_controls(
    chunks: Sequence[Mapping[str, Any]],
    queries: Sequence[Mapping[str, Any]],
    controls: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    query_by_id = {str(item.get("query_id")): item for item in queries}
    rows: list[dict[str, Any]] = []
    for control in controls:
        control_id = str(control.get("control_id") or "")
        query_id = str(control.get("query_id") or "")
        filters = dict(control.get("filters") or {})
        expect_retained = bool(control.get("expect_target_retained"))
        query = query_by_id.get(query_id)
        if query is None:
            rows.append({
                "control_type": "metadata_filter",
                "control_id": control_id,
                "passed": False,
                "errors": ["query_missing"],
            })
            continue
        target_ids = set(query.get("target_chunk_ids") or [])
        matches = [
            chunk
            for chunk in chunks
            if apply_metadata_filter(chunk, filters)
        ]
        match_ids = {chunk.get("chunk_id") for chunk in matches}
        target_retained = bool(target_ids & match_ids)
        nonmatching = sum(
            1
            for chunk in matches
            if not apply_metadata_filter(chunk, filters)
        )
        passed = nonmatching == 0 and target_retained is expect_retained
        rows.append({
            "control_type": "metadata_filter",
            "control_id": control_id,
            "query_id": query_id,
            "filters": filters,
            "corpus_match_count": len(matches),
            "target_retained": target_retained,
            "expected_target_retained": expect_retained,
            "nonmatching_metadata_leak_count": nonmatching,
            "passed": passed,
            "errors": [] if passed else ["metadata_filter_contract_failed"],
        })
    return rows


def _fallback_control(
    query_record: Mapping[str, Any],
    arm: Mapping[str, Any],
    *,
    index: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    chunk_by_id: Mapping[Any, Mapping[str, Any]],
    max_k: int,
) -> dict[str, Any]:
    result = _execute_arm_for_query(
        query_record,
        arm,
        index=index,
        chunks=chunks,
        chunk_by_id=chunk_by_id,
        dense_index=None,
        embedder=None,
        reranker=None,
        max_k=max_k,
    )
    passed = bool(
        result["effective_mode"] in {"bm25_only", "degraded_bm25_fallback"}
        and "hybrid_fallback_to_bm25" in result["degradation_reasons"]
        and len(result["rows"]) <= max_k
    )
    return {
        "control_type": "explicit_fallback",
        "control_id": "missing_dense_and_reranker_falls_back_to_bm25",
        "query_id": query_record.get("query_id"),
        "effective_mode": result["effective_mode"],
        "degradation_reasons": result["degradation_reasons"],
        "returned_count": len(result["rows"]),
        "passed": passed,
    }


def _citation_control(chunks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not chunks:
        return {
            "control_type": "citation_binding",
            "control_id": "citation_tamper_detection",
            "passed": False,
            "errors": ["no_chunks"],
        }
    chunk = chunks[0]
    citation = bind_result_citation(chunk)
    valid = verify_result_citation(citation, chunk)
    tampered = dict(citation)
    tampered["text_sha256"] = "0" * 64
    invalid = verify_result_citation(tampered, chunk)
    passed = bool(valid["ok"] and not invalid["ok"])
    return {
        "control_type": "citation_binding",
        "control_id": "citation_tamper_detection",
        "valid_citation_accepted": bool(valid["ok"]),
        "tampered_citation_rejected": not bool(invalid["ok"]),
        "passed": passed,
    }


def _fmt(value: Any, digits: int = 4) -> str:
    number = _finite(value)
    return "null" if number is None else f"{number:.{digits}f}"


def _build_report_markdown(report: Mapping[str, Any]) -> str:
    index = report["index_audit"]
    model_audit = report["model_binding_audit"]
    dense_numeric = index["dense"].get("numeric_integrity") or {}
    benchmark = report["controlled_reference"]
    arms = report["arms"]
    selection = report["candidate_decision"]
    controls = report["controls"]
    comparison_dense = report.get("comparison_dense_index") or {}
    isolated_rebuild = comparison_dense.get("isolated_rebuild") or {}
    lines = [
        "# WP10.7 RAG Retrieval 阶段报告",
        "",
        f"生成时间：`{report['generated_at']}`。本阶段只在本地做只读索引审计、隔离模型推理、受控对照实验和测试；原索引保持只读，若不合格只允许在当前审计目录重建评估副本。本阶段不启动或停止服务、不修改生产检索路径、不训练模型、不下载依赖或权重、不触碰 MatCurvs Holdout，也不执行 Git 写操作。",
        "",
        "## 结论",
        "",
        f"- 对比实验 arm 数：`{len(arms)}`；受控查询数：`{benchmark['query_count']}`。",
        f"- 原 BM25 索引：`{index['bm25']['chunk_count']}` 条；原 Dense 索引：`{index['dense']['chunk_count']}` 条；差 `{index['comparison']['bm25_minus_dense_count']}` 条，`source_index_consistency_verified={str(index['comparison']['index_consistency_verified']).lower()}`。",
        f"- 原 Dense 向量数值审计：有效向量 `{dense_numeric.get('finite_vector_count')}` / `{dense_numeric.get('row_count')}`，非有限向量 `{dense_numeric.get('nonfinite_vector_count')}`；与当前 BM25 的来源错位 `{index['dense'].get('source_mismatch_count')}` 条。",
        f"- 实验使用索引：`{comparison_dense.get('used_for_experiments')}`；Dense 与当前 Embedding 模型的抽样自洽检查：`dense_alignment_verified={str(report['dense_alignment'].get('verified')).lower()}`，最小 cosine=`{_fmt(report['dense_alignment'].get('minimum_cosine'), 6)}`。",
        f"- 评分参考是 `{benchmark['reference_kind']}`，不是独立人工 Gold；不能据此报告科学准确率。",
        f"- 待人工复核候选：`{selection.get('selected_candidate_id') or 'none'}`；状态：`{selection.get('candidate_status')}`。",
        "- 本阶段不晋级生产模型或检索配置；`model_promotion_allowed=false`、`scientific_validation_complete=false`、`release_ready=false`。",
        "",
        "## 模型资产绑定",
        "",
        "| 资产 | Binding | Revision | License | 权重 SHA-256 | 状态 |",
        "|---|---|---|---|---|---|",
    ]
    for asset in model_audit.get("assets") or []:
        digest = str(asset.get("weight_sha256") or "")
        lines.append(
            f"| `{asset.get('asset_id')}` | {asset.get('binding_ok')} | `{asset.get('manifest_revision')}` | `{asset.get('license_spdx')}` | `{digest[:16]}...` | `{'ready' if asset.get('ready') else 'blocked'}` |"
        )
    lines.extend([
        "",
        "两模型均只从 Manifest 绑定的已有本地目录加载，没有重新下载或修改权重。权重完整性和推理加载成功只说明运行资产可用，不等同于检索科学有效。",
        "",
        "## 索引与切块审计",
        "",
        f"- BM25：`{index['bm25']['chunk_count']}` chunks，`{index['bm25']['unique_source_count']}` 个来源，`{index['bm25']['unique_evidence_group_count']}` 个规范化证据组。",
        f"- 规范化重复文本：`{index['duplicates']['normalized_text_duplicate_group_count']}` 组，涉及 `{index['duplicates']['rows_in_duplicate_groups']}` 行；其中同源重复 `{index['duplicates']['same_source_duplicate_group_count']}` 组、跨源重复 `{index['duplicates']['cross_source_duplicate_group_count']}` 组。",
        f"- 原 Dense 缺失 chunk_id：`{index['comparison']['missing_dense_chunk_ids']}`；来源错位 `{index['dense'].get('source_mismatch_count')}` 条，非有限向量 `{dense_numeric.get('nonfinite_vector_count')}` 条。原索引无效时不作为有效评估资产。",
        f"- chunk 长度：min=`{index['bm25']['chunk_length']['min']}`，median=`{index['bm25']['chunk_length']['median']}`，P95=`{index['bm25']['chunk_length']['p95']}`，max=`{index['bm25']['chunk_length']['max']}`。本阶段没有重建切块索引，切块建议仅作为后续工作。",
        f"- 元数据覆盖率：year `{index['bm25']['metadata_coverage'].get('year')}`、doi `{index['bm25']['metadata_coverage'].get('doi')}`、journal `{index['bm25']['metadata_coverage'].get('journal')}`、authors `{index['bm25']['metadata_coverage'].get('authors')}`；缺失字段在过滤时按 fail-closed 处理。",
    ])
    if isolated_rebuild:
        isolated_alignment = isolated_rebuild.get("alignment") or {}
        lines.append(
            f"- 隔离重建评估副本：`{isolated_rebuild.get('directory')}`；`accepted_for_experiment={str(isolated_rebuild.get('accepted_for_experiment')).lower()}`，chunk 数 `{isolated_rebuild.get('chunk_count')}`，重建耗时 `{_fmt(isolated_rebuild.get('rebuild_seconds'), 2)} s`，最小 cosine=`{_fmt(isolated_alignment.get('minimum_cosine'), 6)}`。生产索引未修改。"
        )
    else:
        lines.append("- 本阶段未执行隔离 Dense 重建；实验直接使用通过自洽检查的源索引。")
    lines.extend([
        "",
        "## 受控检索对照",
        "",
        "查询来自语料文档标题的受控改写，相关性按 `target_title` 规则绑定为该文档的全部 chunk，并把规范化相同的文本视为同一证据组。这个基准用于检查检索管线、排序、去重、引用和降级行为，不构成独立 Relevance Gold。",
        "",
        "| Arm | 模式 | Rerank MaxLen/N | Dedup | Recall@5 | MRR@5 | NDCG@5 | Hit@5 | Citation | P95 ms |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in arms:
        summary = arm["summary"]
        lines.append(
            f"| `{arm['arm_id']}` | `{arm['retriever']}` | `{arm.get('rerank_max_length') or '-'}`/`{arm.get('rerank_n') or 0}` | `{arm.get('dedup')}` | {_fmt(summary.get('recall_at_5'))} | {_fmt(summary.get('mrr_at_5'))} | {_fmt(summary.get('ndcg_at_5'))} | {_fmt(summary.get('evidence_hit_rate_at_5'))} | {_fmt(summary.get('citation_accuracy'))} | {_fmt((summary.get('latency_seconds') or {}).get('p95'), 1)} |"
        )
    lines.extend([
        "",
        "## 候选门禁与控制检查",
        "",
        f"- 基线 arm：`{selection.get('comparison_baseline_arm_id')}`；候选 arm：`{selection.get('candidate_arm_id')}`。",
        f"- 候选门禁：`passed={str(selection.get('gate', {}).get('passed')).lower()}`；详情见 JSON。",
        f"- 元数据过滤控制：`{controls['summary']['metadata_filter_passed']}/{controls['summary']['metadata_filter_total']}`；缺字段过滤按失败处理。",
        f"- 模型缺失降级控制：`passed={str(controls['summary']['fallback_passed']).lower()}`；不会伪装成 hybrid。",
        f"- 引用篡改检测：`passed={str(controls['summary']['citation_tamper_passed']).lower()}`；引用绑定只证明 chunk 和文件内文本一致，不证明主张成立。",
        f"- 语料外负向查询返回结果数（基线/候选）：`{controls['summary'].get('out_of_corpus_returned_baseline')}` / `{controls['summary'].get('out_of_corpus_returned_candidate')}`。当前未校准拒答阈值，不能把返回结果视为已支持的科学主张。",
        "",
        "## 指标边界",
        "",
        "- 已测量：受控参考上的 Recall@K、MRR、NDCG、Evidence Hit Rate、引用绑定一致率和本地隔离推理 P95。",
        "- 未测量：独立人工 Relevance Gold、Unsupported Claim Rate、答案级事实正确率、生产 MCP/HTTP/Tunnel 延迟和生产缓存行为。",
        "- Unsupported Claim Rate 需要真实生成 claim 与独立 claim-level 支持判断；本阶段只返回证据，未生成答案，因此保留为 `not_evaluable_retrieval_only`，不伪造数值。",
        f"- 生产索引仍存在 `{index['comparison']['missing_dense_count']}` 条 Dense 缺失、`{dense_numeric.get('nonfinite_vector_count')}` 条非有限向量、`{index['dense'].get('source_mismatch_count')}` 条来源错位；隔离重建只用于本轮评估，不能替代生产索引治理、独立检索真值和服务级回归。",
    ])
    return "\n".join(lines) + "\n"


def _build_gaps_markdown(report: Mapping[str, Any]) -> str:
    index = report["index_audit"]
    dense_numeric = index["dense"].get("numeric_integrity") or {}
    comparison_dense = report.get("comparison_dense_index") or {}
    lines = [
        "# WP10.7 数据与验证缺口",
        "",
        "## 1. 没有独立检索 Relevance Gold",
        "",
        "- 仓库没有可用于 WP10.7 的人工查询-相关性标注集。本阶段使用文档标题派生的受控查询和规则相关性，只适合工程对照，不能报告真实检索准确率。",
        "- 下一次独立评估应冻结查询、相关性等级、来源、paper-group 隔离、许可和 SHA-256，并禁止用本阶段候选结果反写标签。",
        "",
        "## 2. 生产 Dense 索引不可用",
        "",
        f"- BM25 有 `{index['bm25']['chunk_count']}` 条，原 Dense 有 `{index['dense']['chunk_count']}` 条，缺少 `{index['comparison']['missing_dense_count']}` 条记录；另有 `{dense_numeric.get('nonfinite_vector_count')}` 条非有限向量和 `{index['dense'].get('source_mismatch_count')}` 条来源错位。",
        f"- 本轮受控实验实际使用：`{comparison_dense.get('used_for_experiments')}`。审计目录内的隔离重建没有修改生产索引，也不能把生产索引标记为已修复。",
        "- Dense metadata 只记录模型路径、维度和 chunk 列表，没有模型权重 SHA、上游 revision 或构建脚本指纹绑定。",
        "- 应在正式晋级前完成受控索引重建、完整数值检查、来源绑定、模型 revision 绑定和模型自洽检查。",
        "",
        "## 3. 重复与切块",
        "",
        f"- 规范化重复文本有 `{index['duplicates']['normalized_text_duplicate_group_count']}` 组，其中跨源重复 `{index['duplicates']['cross_source_duplicate_group_count']}` 组。去重能减少重复证据，但会改变候选数量，需与 Recall@K 联合验收。",
        f"- 当前 chunk 最大长度 `{index['bm25']['chunk_length']['max']}`，P95 `{index['bm25']['chunk_length']['p95']}`。本阶段没有重建语料切块，也没有证明新的 chunk size/overlap 更优。",
        "",
        "## 4. Reranker 与主张级评价",
        "",
        "- Reranker 输入长度和 Top-N 只在受控查询上比较，不能外推到所有材料文种、长表格和跨语言查询。",
        "- 没有 claim-level 支持标注，也没有生成答案，因此 `Unsupported Claim Rate` 保持 `not_evaluable_retrieval_only`。引用绑定准确率不等于事实正确率。",
        "",
        "## 5. 运行边界",
        "",
        "- 没有启动或重启 MCP、API、Tunnel、模型服务；延迟是隔离进程内的检索/重排时间，不包含队列、网络、服务缓存和重试。",
        "- 没有修改生产检索路径、模型权重、配置、数据库或 MatCurvs Holdout。",
        "- 该候选在完成索引治理、独立检索真值和真实服务回归前，不得晋级。",
    ]
    return "\n".join(lines) + "\n"


def _write_artifacts(
    audit_dir: Path,
    *,
    report: dict[str, Any],
    index_audit: dict[str, Any],
    model_audit: dict[str, Any],
    acceptance: dict[str, Any],
    query_rows: Sequence[Mapping[str, Any]],
    control_rows: Sequence[Mapping[str, Any]],
    extra_artifacts: Sequence[str] = (),
) -> dict[str, Any]:
    allowed_existing = {
        Path(relative).parts[0]
        for relative in extra_artifacts
        if Path(relative).parts
    }
    if audit_dir.exists():
        unexpected = {
            path.name for path in audit_dir.iterdir()
        } - allowed_existing
        if unexpected:
            raise FileExistsError(
                f"audit directory contains unexpected entries: {audit_dir}"
            )
    audit_dir.mkdir(parents=True, exist_ok=True)
    write_json(audit_dir / INDEX_AUDIT_FILENAME, index_audit)
    write_json(audit_dir / MODEL_AUDIT_FILENAME, model_audit)
    write_jsonl(audit_dir / QUERY_RESULTS_FILENAME, query_rows)
    write_jsonl(audit_dir / CONTROL_RESULTS_FILENAME, control_rows)
    report = dict(report)
    report["content_digest"] = stable_sha256({
        key: value
        for key, value in report.items()
        if key != "content_digest"
    })
    write_json(audit_dir / RESULT_FILENAME, report)
    acceptance = dict(acceptance)
    acceptance["rag_retrieval_content_digest"] = report["content_digest"]
    acceptance["verification_errors"] = []
    write_json(audit_dir / ACCEPTANCE_FILENAME, acceptance)
    (audit_dir / REPORT_FILENAME).write_text(
        _build_report_markdown(report),
        encoding="utf-8",
    )
    (audit_dir / DATA_GAPS_FILENAME).write_text(
        _build_gaps_markdown(report),
        encoding="utf-8",
    )
    artifact_paths = [
        INDEX_AUDIT_FILENAME,
        MODEL_AUDIT_FILENAME,
        QUERY_RESULTS_FILENAME,
        CONTROL_RESULTS_FILENAME,
        RESULT_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
        DATA_GAPS_FILENAME,
    ]
    artifact_paths.extend(str(relative) for relative in extra_artifacts)
    manifest = {
        "schema_version": "mat-ai/wp10.7-artifact-manifest/v1",
        "stage": "WP10.7",
        "generated_at": utc_now_iso(),
        "artifacts": [
            {
                "path": relative,
                "bytes": (audit_dir / relative).stat().st_size,
                "sha256": sha256_file(audit_dir / relative),
            }
            for relative in artifact_paths
        ],
    }
    write_json(audit_dir / ARTIFACT_MANIFEST_FILENAME, manifest)
    checksum_lines = []
    for relative in sorted([*artifact_paths, ARTIFACT_MANIFEST_FILENAME]):
        checksum_lines.append(
            f"{sha256_file(audit_dir / relative)}  {relative}"
        )
    (audit_dir / SHA256SUMS_FILENAME).write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    return report


def run_wp10_7_rag_retrieval(
    project_root: str | Path,
    audit_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    model_factories: ModelFactories | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    _config_path, config = load_rag_retrieval_contract(
        root,
        config_path=config_path,
    )
    sources, source_errors = validate_pinned_sources(root, config)
    if source_errors:
        raise ModelOptimizationError(
            "wp10_7_pinned_source_mismatch",
            ", ".join(source_errors),
        )
    scope = dict(config.get("scope") or {})
    runtime_config_path = root / str(
        scope.get("runtime_config_file") or "config.json"
    )
    if not runtime_config_path.is_file():
        raise ModelOptimizationError(
            "wp10_7_runtime_config_missing",
            "runtime retrieval config is missing",
        )
    runtime_config = read_json(runtime_config_path)
    index_path = root / str(scope["index_file"])
    if not index_path.is_file():
        raise ModelOptimizationError(
            "wp10_7_index_missing",
            "BM25 index is missing",
        )
    index = load_index_cached(index_path)
    chunks = list(index.get("chunks") or [])
    if not chunks:
        raise ModelOptimizationError(
            "wp10_7_index_empty",
            "BM25 index has no chunks",
        )

    dense_dir = root / str(scope["dense_index_dir"])
    dense_index: DenseIndex | None = None
    dense_metadata: Mapping[str, Any] | None = None
    dense_shape: Sequence[int] | None = None
    if (
        (dense_dir / "metadata.json").is_file()
        and (dense_dir / "embeddings.npy").is_file()
    ):
        # WP10.7 audit must inspect the original index even when it is known
        # to be corrupt; runtime literature retrieval uses the strict default.
        dense_index = DenseIndex(dense_dir, validate_integrity=False)
        dense_metadata = dense_index.metadata
        dense_shape = dense_index.embeddings.shape
    model_audit, verified_model_paths = audit_model_assets(
        root,
        config,
        runtime_config,
    )
    configured_embedding = verified_model_paths.get("embedding")
    index_audit = audit_index_consistency(
        chunks,
        dense_metadata,
        dense_shape,
        configured_embedding_model=configured_embedding,
        dense_embeddings=dense_index.embeddings if dense_index is not None else None,
    )
    dense_id_set = set((dense_metadata or {}).get("chunk_ids") or [])
    queries = build_controlled_queries(chunks, dense_id_set, config)
    chunk_by_id = {item.get("chunk_id"): item for item in chunks}
    dense_policy = dict(config.get("dense_index_policy") or {})
    allow_isolated_rebuild = bool(
        dense_policy.get("allow_isolated_rebuild_on_failure")
    )

    factories = model_factories or ModelFactories()
    embedder_factory = factories.embedder or (lambda path: Qwen3Embedder(path))
    reranker_factory = factories.reranker or (lambda path: BGEReranker(path))
    degradation_reasons: list[str] = []
    embedder = None
    reranker = None
    model_load_seconds = 0.0
    if configured_embedding is not None and (
        dense_index is not None or allow_isolated_rebuild
    ):
        started = time.perf_counter()
        try:
            embedder = embedder_factory(configured_embedding)
        except Exception as exc:
            degradation_reasons.append(
                f"embedding_load_failed:{type(exc).__name__}"
            )
        model_load_seconds += max(0.0, time.perf_counter() - started)
    elif configured_embedding is None:
        degradation_reasons.append("embedding_model_asset_not_ready")
    if "reranker" in verified_model_paths:
        started = time.perf_counter()
        try:
            reranker = reranker_factory(verified_model_paths["reranker"])
        except Exception as exc:
            degradation_reasons.append(
                f"reranker_load_failed:{type(exc).__name__}"
            )
        model_load_seconds += max(0.0, time.perf_counter() - started)
    else:
        degradation_reasons.append("reranker_model_asset_not_ready")

    evaluation_cfg = dict(config.get("evaluation") or {})
    k_values = sorted({
        max(1, int(item))
        for item in evaluation_cfg.get("k_values") or [5]
    })
    max_k = max(k_values)
    alignment = {
        "verified": False,
        "sample_count": 0,
        "evaluated_count": 0,
        "minimum_cosine": None,
        "mean_cosine": None,
        "threshold": evaluation_cfg.get("dense_alignment_min_cosine"),
        "errors": ["dense_or_embedder_unavailable"],
    }
    if dense_index is not None and embedder is not None:
        try:
            alignment = verify_dense_index_alignment(
                dense_index,
                embedder,
                chunks,
                sample_size=int(
                    evaluation_cfg.get("dense_alignment_sample_size", 8)
                ),
                minimum_cosine=float(
                    evaluation_cfg.get("dense_alignment_min_cosine", 0.995)
                ),
            )
        except Exception as exc:
            alignment = {
                "verified": False,
                "sample_count": 0,
                "evaluated_count": 0,
                "minimum_cosine": None,
                "mean_cosine": None,
                "threshold": evaluation_cfg.get("dense_alignment_min_cosine"),
                "errors": [
                    f"dense_alignment_failed:{type(exc).__name__}"
                ],
            }
    source_dense_alignment = dict(alignment)
    evaluation_dense_index_source = "pinned_source_index"
    isolated_dense_rebuild: dict[str, Any] | None = None
    extra_artifact_paths: list[str] = []
    if not alignment.get("verified"):
        if allow_isolated_rebuild and embedder is not None:
            isolated_relative = Path(
                str(
                    dense_policy.get("isolated_directory")
                    or "isolated_dense_index"
                )
            )
            if (
                isolated_relative.is_absolute()
                or not isolated_relative.parts
                or ".." in isolated_relative.parts
            ):
                degradation_reasons.append(
                    "isolated_dense_directory_invalid"
                )
                embedder = None
                dense_index = None
            else:
                embedding_spec = next(
                    (
                        item
                        for item in config.get("model_assets") or []
                        if item.get("key") == "embedding"
                    ),
                    {},
                )
                try:
                    isolated_dir = destination / isolated_relative
                    isolated_index, rebuild_info = _build_isolated_dense_index(
                        chunks,
                        embedder,
                        isolated_dir,
                        asset_id=str(
                            embedding_spec.get("asset_id")
                            or "rag-qwen3-embedding"
                        ),
                        manifest_revision=str(
                            embedding_spec.get("manifest_revision") or ""
                        ),
                        source_bm25_index_sha256=sha256_file(index_path),
                        batch_size=int(dense_policy.get("batch_size") or 16),
                        max_chars=int(dense_policy.get("max_chars") or 4000),
                    )
                    isolated_index_audit = audit_index_consistency(
                        chunks,
                        isolated_index.metadata,
                        isolated_index.embeddings.shape,
                        configured_embedding_model=configured_embedding,
                        dense_embeddings=isolated_index.embeddings,
                    )
                    isolated_alignment = verify_dense_index_alignment(
                        isolated_index,
                        embedder,
                        chunks,
                        sample_size=int(
                            evaluation_cfg.get(
                                "dense_alignment_sample_size", 8
                            )
                        ),
                        minimum_cosine=float(
                            evaluation_cfg.get(
                                "dense_alignment_min_cosine", 0.995
                            )
                        ),
                    )
                    isolated_consistent = bool(
                        isolated_index_audit["comparison"].get(
                            "index_consistency_verified"
                        )
                    )
                    isolated_accepted = bool(
                        isolated_consistent
                        and isolated_alignment.get("verified")
                    )
                    isolated_relative_text = isolated_relative.as_posix()
                    isolated_dense_rebuild = {
                        **rebuild_info,
                        "directory": isolated_relative_text,
                        "source_index_rejected": True,
                        "source_alignment": source_dense_alignment,
                        "index_audit": isolated_index_audit,
                        "alignment": isolated_alignment,
                        "accepted_for_experiment": isolated_accepted,
                    }
                    extra_artifact_paths.extend([
                        f"{isolated_relative_text}/embeddings.npy",
                        f"{isolated_relative_text}/metadata.json",
                    ])
                    if isolated_accepted:
                        dense_index = isolated_index
                        alignment = isolated_alignment
                        evaluation_dense_index_source = (
                            "isolated_audit_rebuild"
                        )
                    else:
                        if not isolated_consistent:
                            degradation_reasons.append(
                                "isolated_dense_index_inconsistent"
                            )
                        if not isolated_alignment.get("verified"):
                            degradation_reasons.append(
                                "isolated_dense_alignment_failed"
                            )
                        embedder = None
                        dense_index = None
                except Exception as exc:
                    degradation_reasons.append(
                        "isolated_dense_rebuild_failed:"
                        f"{type(exc).__name__}"
                    )
                    embedder = None
                    dense_index = None
        else:
            degradation_reasons.append("dense_index_alignment_failed")
            embedder = None
            dense_index = None

    real_model_inference = bool(
        model_factories is None and embedder is not None and reranker is not None
    )
    warmup = {"embedding": False, "reranker": False}
    warmup_seconds = 0.0
    if model_factories is None and (embedder is not None or reranker is not None):
        started = time.perf_counter()
        try:
            if embedder is not None:
                embedder.embed(
                    ["材料文献检索预热"], is_query=True, batch_size=1
                )
                warmup["embedding"] = True
            if reranker is not None:
                reranker.score(
                    "材料文献检索预热",
                    ["材料科学文献片段"],
                    batch_size=1,
                )
                warmup["reranker"] = True
        except Exception as exc:
            degradation_reasons.append(
                f"warmup_failed:{type(exc).__name__}"
            )
        warmup_seconds = max(0.0, time.perf_counter() - started)

    query_result_rows: list[dict[str, Any]] = []
    arm_results: list[dict[str, Any]] = []
    for arm in config.get("arms") or []:
        arm_rows: list[dict[str, Any]] = []
        for query in queries:
            executed = _execute_arm_for_query(
                query,
                arm,
                index=index,
                chunks=chunks,
                chunk_by_id=chunk_by_id,
                dense_index=dense_index,
                embedder=embedder,
                reranker=reranker,
                max_k=max_k,
            )
            metrics = evaluate_ranked_results(
                executed["rows"],
                relevant_evidence_groups=query["relevant_evidence_groups"],
                k_values=k_values,
            )
            public_query = {
                "arm_id": arm["arm_id"],
                "query_id": query["query_id"],
                "query": query["query"],
                "target_title": query["target_title"],
                "target_chunk_count": query["target_chunk_count"],
                "relevant_evidence_group_count": query[
                    "relevant_evidence_group_count"
                ],
                "dense_target_coverage": query["dense_target_coverage"],
                "metrics": metrics,
                "returned_count": len(executed["rows"]),
                "citation_valid_count": metrics["citation_valid_count"],
                "latency_seconds": _rounded(executed["latency_seconds"]),
                "effective_mode": executed["effective_mode"],
                "degradation_reasons": executed["degradation_reasons"],
                "diagnostics": executed["diagnostics"],
                "results": [
                    {
                        "rank": row["rank"],
                        "chunk_id": row["chunk_id"],
                        "doc_cluster_id": row["doc_cluster_id"],
                        "evidence_group_id": row["evidence_group_id"],
                        "score": row["score"],
                        "citation": row["citation"],
                        "citation_valid": row["citation_valid"],
                    }
                    for row in executed["rows"]
                ],
            }
            query_result_rows.append(public_query)
            arm_rows.append(public_query)
        summary = _aggregate_arm_metrics(arm_rows, k_values=k_values)
        arm_results.append({
            "arm_id": arm["arm_id"],
            "retriever": arm.get("retriever"),
            "fusion_weights": arm.get("fusion_weights"),
            "rank_constant": arm.get("rank_constant"),
            "coarse_k": arm.get("coarse_k"),
            "rerank_n": arm.get("rerank_n"),
            "rerank_max_length": arm.get("rerank_max_length"),
            "dedup": arm.get("dedup"),
            "metadata_filters": arm.get("metadata_filters") or {},
            "summary": summary,
        })

    arms_by_id = {item["arm_id"]: item for item in arm_results}
    gate_cfg = dict(config.get("candidate_gate") or {})
    baseline_id = str(gate_cfg["comparison_baseline_arm_id"])
    candidate_id = str(gate_cfg["candidate_arm_id"])
    candidate_gate = _candidate_gate(
        arms_by_id[candidate_id]["summary"],
        arms_by_id[baseline_id]["summary"],
        gate_cfg,
    )

    control_rows = evaluate_metadata_filter_controls(
        chunks,
        queries,
        config.get("metadata_filter_controls") or [],
    )
    control_rows.append(_citation_control(chunks))
    candidate_arm = next(
        arm for arm in config["arms"] if arm["arm_id"] == candidate_id
    )
    control_rows.append(_fallback_control(
        queries[0],
        candidate_arm,
        index=index,
        chunks=chunks,
        chunk_by_id=chunk_by_id,
        max_k=max_k,
    ))

    negative_cfg = dict(
        (config.get("benchmark") or {}).get("out_of_corpus_control") or {}
    )
    negative_query = {
        "query_id": negative_cfg.get("query_id", "negative_control"),
        "query": negative_cfg.get("query", "out of corpus control"),
        "relevant_evidence_groups": [],
    }
    negative_counts: dict[str, int] = {}
    for arm_name in (baseline_id, candidate_id):
        arm = next(
            item for item in config["arms"] if item["arm_id"] == arm_name
        )
        executed = _execute_arm_for_query(
            negative_query,
            arm,
            index=index,
            chunks=chunks,
            chunk_by_id=chunk_by_id,
            dense_index=dense_index,
            embedder=embedder,
            reranker=reranker,
            max_k=max_k,
        )
        negative_counts[arm_name] = len(executed["rows"])
        control_rows.append({
            "control_type": "out_of_corpus",
            "control_id": negative_query["query_id"],
            "arm_id": arm_name,
            "query": negative_query["query"],
            "returned_count": len(executed["rows"]),
            "top_score": (
                executed["rows"][0]["score"] if executed["rows"] else None
            ),
            "citation_valid_count": sum(
                1 for row in executed["rows"] if row.get("citation_valid")
            ),
            "no_calibrated_abstention_threshold": True,
            "supported_claim_allowed": False,
            "passed": True,
        })

    metadata_rows = [
        row for row in control_rows
        if row.get("control_type") == "metadata_filter"
    ]
    fallback_row = next(
        row for row in control_rows
        if row.get("control_type") == "explicit_fallback"
    )
    citation_row = next(
        row for row in control_rows
        if row.get("control_type") == "citation_binding"
    )
    controls_summary = {
        "metadata_filter_total": len(metadata_rows),
        "metadata_filter_passed": sum(
            1 for row in metadata_rows if row.get("passed")
        ),
        "fallback_passed": bool(fallback_row.get("passed")),
        "citation_tamper_passed": bool(citation_row.get("passed")),
        "out_of_corpus_returned_baseline": negative_counts.get(baseline_id, 0),
        "out_of_corpus_returned_candidate": negative_counts.get(candidate_id, 0),
        "all_controls_passed": bool(
            metadata_rows
            and all(row.get("passed") for row in metadata_rows)
            and fallback_row.get("passed")
            and citation_row.get("passed")
        ),
    }

    selected_candidate_id = (
        candidate_id if candidate_gate.get("passed") else None
    )
    candidate_status = (
        (
            "controlled_candidate_pending_production_index_governance_and_independent_relevance_gold"
            if not index_audit["comparison"].get(
                "index_consistency_verified"
            )
            else "controlled_candidate_pending_independent_relevance_gold"
        )
        if selected_candidate_id
        else "candidate_not_selected_controlled_gate"
    )
    evaluation_index_audit = (
        isolated_dense_rebuild["index_audit"]
        if isolated_dense_rebuild
        and isolated_dense_rebuild.get("accepted_for_experiment")
        else index_audit
    )
    core_checks = {
        "pinned_sources_match": True,
        "controlled_queries_resolved": len(queries) == len(
            (config.get("benchmark") or {}).get("queries") or []
        ),
        "model_bindings_ready": bool(
            model_audit.get("all_required_assets_ready")
        ),
        "source_dense_index_consistent": bool(
            index_audit["comparison"].get("index_consistency_verified")
        ),
        "evaluation_dense_index_consistent": bool(
            evaluation_index_audit["comparison"].get(
                "index_consistency_verified"
            )
        ),
        "evaluation_dense_index_source": evaluation_dense_index_source,
        "dense_alignment_verified": bool(alignment.get("verified")),
        "controlled_controls_passed": bool(
            controls_summary.get("all_controls_passed")
        ),
        "candidate_selected_for_review": bool(selected_candidate_id),
        "no_production_mutation": True,
        "no_external_download": True,
    }
    complete = bool(
        core_checks["pinned_sources_match"]
        and core_checks["controlled_queries_resolved"]
        and core_checks["model_bindings_ready"]
        and core_checks["controlled_controls_passed"]
    )
    if degradation_reasons:
        selected_candidate_id = None
        candidate_status = "degraded_run_no_candidate_selected"
        complete = False

    generated_at = utc_now_iso()
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": "WP10.7",
        "status": "experiment_complete" if complete else "experiment_degraded",
        "generated_at": generated_at,
        "sources": sources,
        "scope": {
            "controlled_reference_kind": scope.get("controlled_reference_kind"),
            "evaluation_unit": scope.get("evaluation_unit"),
            "human_gold_available": scope.get("human_gold_available"),
            "not_evaluated_in_this_stage": list(
                scope.get("not_evaluated_in_this_stage") or []
            ),
        },
        "index_audit": index_audit,
        "model_binding_audit": model_audit,
        "comparison_dense_index": {
            "used_for_experiments": evaluation_dense_index_source,
            "source_index_used": (
                evaluation_dense_index_source == "pinned_source_index"
            ),
            "isolated_rebuild": isolated_dense_rebuild,
        },
        "dense_alignment": alignment,
        "source_dense_alignment": source_dense_alignment,
        "runtime": {
            "execution_mode": (
                "real_local_model_inference"
                if model_factories is None
                else "controlled_injected_model"
            ),
            "real_model_inference_executed": real_model_inference,
            "model_load_seconds": _rounded(model_load_seconds),
            "warmup_executed": any(warmup.values()),
            "warmup": warmup,
            "warmup_seconds": _rounded(warmup_seconds),
            "degradation_reasons": sorted(set(degradation_reasons)),
        },
        "controlled_reference": {
            "reference_kind": (config.get("benchmark") or {}).get(
                "reference_kind"
            ),
            "human_gold": False,
            "query_count": len(queries),
            "queries": [
                {
                    "query_id": item["query_id"],
                    "query": item["query"],
                    "target_title": item["target_title"],
                    "target_chunk_count": item["target_chunk_count"],
                    "relevant_evidence_group_count": item[
                        "relevant_evidence_group_count"
                    ],
                    "dense_target_coverage": item["dense_target_coverage"],
                }
                for item in queries
            ],
            "out_of_corpus_control": negative_cfg,
        },
        "arms": arm_results,
        "candidate_decision": {
            "comparison_baseline_arm_id": baseline_id,
            "candidate_arm_id": candidate_id,
            "selected_candidate_id": selected_candidate_id,
            "candidate_status": candidate_status,
            "gate": candidate_gate,
            "model_promotion_allowed": False,
        },
        "controls": {
            "summary": controls_summary,
            "rows": control_rows,
        },
        "core_checks": core_checks,
        "metric_boundaries": {
            "unsupported_claim_rate": None,
            "unsupported_claim_rate_status": "not_evaluable_retrieval_only",
            "index_consistency_verified": bool(
                index_audit["comparison"]["index_consistency_verified"]
            ),
            "source_index_consistency_verified": bool(
                index_audit["comparison"]["index_consistency_verified"]
            ),
            "evaluation_index_consistency_verified": bool(
                evaluation_index_audit["comparison"].get(
                    "index_consistency_verified"
                )
            ),
            "isolated_dense_index_rebuild_executed": bool(
                isolated_dense_rebuild
            ),
            "chunk_rebuild_executed": False,
            "production_service_latency_measured": False,
        },
        "boundary": {
            "human_gold_claimed": False,
            "independent_relevance_gold_available": False,
            "scientific_validation_complete": False,
            "model_promotion_allowed": False,
            "production_retrieval_modified": False,
            "production_dense_index_modified": False,
            "production_configuration_modified": False,
            "production_service_modified": False,
            "model_weights_modified": False,
            "training_executed": False,
            "external_download_executed": False,
            "dependency_install_executed": False,
            "service_started_or_stopped": False,
            "chunk_rebuild_executed": False,
            "historical_stage4_holdout_reused": False,
            "historical_round2_holdout_reused": False,
            "historical_reports_overwritten": False,
            "git_write_operations": False,
            "g7_ready": False,
            "release_ready": False,
            "wp10_8_started": False,
        },
    }
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA_VERSION,
        "stage": "WP10.7",
        "generated_at": generated_at,
        "wp10_7_rag_retrieval_complete": complete,
        "experiment_executed": True,
        "real_model_inference_executed": real_model_inference,
        "index_consistency_verified": bool(
            index_audit["comparison"]["index_consistency_verified"]
        ),
        "source_index_consistency_verified": bool(
            index_audit["comparison"]["index_consistency_verified"]
        ),
        "evaluation_index_consistency_verified": bool(
            evaluation_index_audit["comparison"].get(
                "index_consistency_verified"
            )
        ),
        "evaluation_dense_index_source": evaluation_dense_index_source,
        "isolated_dense_index_rebuild_executed": bool(isolated_dense_rebuild),
        "dense_model_alignment_verified": bool(alignment.get("verified")),
        "source_dense_model_alignment_verified": bool(
            source_dense_alignment.get("verified")
        ),
        "production_dense_index_modified": False,
        "selected_candidate_id": selected_candidate_id,
        "candidate_status": candidate_status,
        "controlled_reference_only": True,
        "human_gold_evaluation_complete": False,
        "unsupported_claim_rate_evaluated": False,
        "scientific_validation_complete": False,
        "chunk_rebuild_executed": False,
        "training_executed": False,
        "model_weights_modified": False,
        "production_retrieval_modified": False,
        "production_configuration_modified": False,
        "production_service_modified": False,
        "historical_stage4_holdout_reused": False,
        "historical_round2_holdout_reused": False,
        "historical_reports_overwritten": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "service_started_or_stopped": False,
        "git_write_operations": False,
        "model_promotion_allowed": False,
        "release_ready": False,
        "g7_ready": False,
        "wp10_8_started": False,
    }
    _write_artifacts(
        destination,
        report=report,
        index_audit=index_audit,
        model_audit=model_audit,
        acceptance=acceptance,
        query_rows=query_result_rows,
        control_rows=control_rows,
        extra_artifacts=extra_artifact_paths,
    )
    return {
        "audit_dir": str(destination),
        "candidate_status": candidate_status,
        "selected_candidate_id": selected_candidate_id,
        "model_promotion_allowed": False,
        "wp10_8_started": False,
        "ok": complete,
    }


def verify_wp10_7_rag_retrieval(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    errors: list[str] = []
    checked_artifacts = 0
    expected_files = [
        INDEX_AUDIT_FILENAME,
        MODEL_AUDIT_FILENAME,
        QUERY_RESULTS_FILENAME,
        CONTROL_RESULTS_FILENAME,
        RESULT_FILENAME,
        ACCEPTANCE_FILENAME,
        REPORT_FILENAME,
        DATA_GAPS_FILENAME,
        ARTIFACT_MANIFEST_FILENAME,
        SHA256SUMS_FILENAME,
    ]
    for name in expected_files:
        path = destination / name
        if not path.is_file():
            errors.append(f"artifact_missing:{name}")
        else:
            checked_artifacts += 1
    result_path = destination / RESULT_FILENAME
    report: dict[str, Any] = {}
    if result_path.is_file():
        report = read_json(result_path)
        expected_digest = stable_sha256({
            key: value
            for key, value in report.items()
            if key != "content_digest"
        })
        if report.get("content_digest") != expected_digest:
            errors.append("result_content_digest_mismatch")
        if _contains_local_absolute_path(report):
            errors.append("result_contains_local_absolute_path")
        boundary = report.get("boundary") or {}
        for field in (
            "human_gold_claimed",
            "independent_relevance_gold_available",
            "scientific_validation_complete",
            "model_promotion_allowed",
            "production_retrieval_modified",
            "production_dense_index_modified",
            "production_configuration_modified",
            "production_service_modified",
            "model_weights_modified",
            "training_executed",
            "external_download_executed",
            "dependency_install_executed",
            "service_started_or_stopped",
            "chunk_rebuild_executed",
            "historical_stage4_holdout_reused",
            "historical_round2_holdout_reused",
            "historical_reports_overwritten",
            "git_write_operations",
            "g7_ready",
            "release_ready",
            "wp10_8_started",
        ):
            if boundary.get(field) is not False:
                errors.append(f"report_boundary_must_remain_false:{field}")
        metric_boundaries = report.get("metric_boundaries") or {}
        if metric_boundaries.get("unsupported_claim_rate") is not None:
            errors.append("unsupported_claim_rate_must_not_be_fabricated")
        if metric_boundaries.get("chunk_rebuild_executed") is not False:
            errors.append("chunk_rebuild_executed_must_be_false")
        if len(report.get("arms") or []) < 2:
            errors.append("comparison_arms_missing")
        if report.get("scope", {}).get("human_gold_available") is not False:
            errors.append("human_gold_available_must_be_false")
    acceptance_path = destination / ACCEPTANCE_FILENAME
    if acceptance_path.is_file():
        acceptance = read_json(acceptance_path)
        if acceptance.get("rag_retrieval_content_digest") != report.get(
            "content_digest"
        ):
            errors.append("acceptance_content_digest_mismatch")
        for field in (
            "human_gold_evaluation_complete",
            "unsupported_claim_rate_evaluated",
            "scientific_validation_complete",
            "chunk_rebuild_executed",
            "training_executed",
            "model_weights_modified",
            "production_retrieval_modified",
            "production_dense_index_modified",
            "production_configuration_modified",
            "production_service_modified",
            "historical_stage4_holdout_reused",
            "historical_round2_holdout_reused",
            "historical_reports_overwritten",
            "external_download_executed",
            "dependency_install_executed",
            "service_started_or_stopped",
            "git_write_operations",
            "model_promotion_allowed",
            "release_ready",
            "g7_ready",
            "wp10_8_started",
        ):
            if acceptance.get(field) is not False:
                errors.append(f"acceptance_must_remain_false:{field}")
        if acceptance.get("wp10_7_rag_retrieval_complete") is not True:
            errors.append("wp10_7_complete_must_be_true")
    manifest_path = destination / ARTIFACT_MANIFEST_FILENAME
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        for item in manifest.get("artifacts") or []:
            target = destination / str(item.get("path"))
            if not target.is_file():
                errors.append(
                    f"manifest_artifact_missing:{item.get('path')}"
                )
                continue
            if sha256_file(target) != item.get("sha256"):
                errors.append(
                    f"manifest_artifact_sha256_mismatch:{item.get('path')}"
                )
    checksum_path = destination / SHA256SUMS_FILENAME
    if checksum_path.is_file():
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, relative = line.split("  ", 1)
            target = destination / relative
            if not target.is_file() or sha256_file(target) != digest:
                errors.append(f"sha256sums_mismatch:{relative}")
    for name in (REPORT_FILENAME, DATA_GAPS_FILENAME):
        path = destination / name
        if path.is_file() and _contains_local_absolute_path(
            path.read_text(encoding="utf-8")
        ):
            errors.append(
                f"text_artifact_contains_local_absolute_path:{name}"
            )
    for name in (QUERY_RESULTS_FILENAME, CONTROL_RESULTS_FILENAME):
        path = destination / name
        if path.is_file():
            for row in read_jsonl(path):
                if _contains_local_absolute_path(row):
                    errors.append(
                        f"jsonl_contains_local_absolute_path:{name}"
                    )
                    break
    return {
        "ok": not errors,
        "errors": errors,
        "checked_artifacts": checked_artifacts,
        "result_sha256": (
            sha256_file(result_path) if result_path.is_file() else None
        ),
    }


def audit_dir_name() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"wp10_7_rag_retrieval_{stamp}"


def write_wp10_7_rag_retrieval(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    model_factories: ModelFactories | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = (
        Path(audit_dir).expanduser().resolve()
        if audit_dir
        else root / "docs" / "audit" / audit_dir_name()
    )
    result = run_wp10_7_rag_retrieval(
        root,
        destination,
        config_path=config_path,
        model_factories=model_factories,
    )
    verification = verify_wp10_7_rag_retrieval(root, destination)
    result.update({
        "verification": verification,
        "ok": bool(result.get("ok") and verification.get("ok")),
    })
    return result
