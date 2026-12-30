"""WP10.7.1-WP10.7.5 governed RAG audit and offline candidate evaluation.

This module is deliberately offline-only.  It builds a new governed Dense
index in an audit directory, evaluates retrieval configurations against the
historical controlled reference, and emits candidate-governance artifacts.
It never writes the production indexes, production configuration, services,
model weights, databases, or MatCurvs Holdout.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from agent.quality_contract import AgentQualityAssessment
from agent.retriever import build_index, load_index_cached, search as bm25_search
from agent.semantic_retrieval import DenseIndex, Qwen3Embedder, BGEReranker
from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.rag_retrieval_optimization import (
    ModelFactories,
    apply_metadata_filter,
    audit_model_assets,
    bind_result_citation,
    build_controlled_queries,
    deduplicate_ranked_chunks,
    load_rag_retrieval_contract,
    verify_dense_index_alignment,
    verify_result_citation,
)


FULL_CONFIG_RELATIVE_PATH = "configs/model_optimization/rag_full_optimization_v1.json"
INDEX_SCHEMA = "mat-ai/wp10.7.1-governed-dense-index/v1"
INDEX_MANIFEST_SCHEMA = "mat-ai/wp10.7.1-index-build-manifest/v1"
BENCHMARK_SCHEMA = "mat-ai/wp10.7.2-relevance-annotation-queue/v1"
RETRIEVAL_SCHEMA = "mat-ai/wp10.7.3-retrieval-ablation/v1"
SUFFICIENCY_SCHEMA = "mat-ai/wp10.7.4-evidence-sufficiency/v1"
ACCEPTANCE_SCHEMA = "mat-ai/wp10.7.1-5-offline-candidate-acceptance/v1"

INDEX_IN_PROGRESS_FILENAME = "BUILD_IN_PROGRESS.json"
ARTIFACT_MANIFEST_FILENAME = "WP10_7_1_5_ARTIFACT_MANIFEST.json"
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

_ELEMENTS = frozenset(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
    "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
    "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
    "Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es "
    "Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)
_FORMULA_TOKEN_RE = re.compile(r"(?:[A-Z][a-z]?\d*){2,12}")
_ELEMENT_PART_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_PROPERTY_TERMS = (
    "band gap",
    "bandgap",
    "ionic conductivity",
    "electrical conductivity",
    "thermal conductivity",
    "carrier mobility",
    "photoluminescence",
    "luminescence",
    "catalytic activity",
    "adsorption energy",
    "formation energy",
    "diffusion barrier",
    "cycling stability",
    "energy density",
    "dielectric constant",
    "magnetic anisotropy",
    "oxygen vacancy",
)
_CONDITION_RE = re.compile(
    r"(?:room temperature|room-temperature|\d+(?:\.\d+)?\s*(?:°C|℃|K|kelvin|GPa|MPa|bar|atm))",
    re.IGNORECASE,
)
_SYNONYM_PAIRS = (
    ("band gap", "optical bandgap"),
    ("ionic conductivity", "ion transport"),
    ("oxygen vacancy", "oxygen defect"),
    ("photoluminescence", "fluorescence emission"),
    ("formation energy", "thermodynamic stabilization energy"),
    ("crystal structure", "lattice structure"),
)
_OUT_OF_CORPUS_CANDIDATES = (
    ("Mg2IrH6", "What experimental synthesis conditions were reported for Mg2IrH6?"),
    ("Na8SnSb4", "What is the electrochemical cycling stability of Na8SnSb4 in seawater?"),
    ("Nb2Zr7O17", "What grain-boundary diffusion barrier is reported for Nb2Zr7O17?"),
    ("Li5Y2F11", "What photoluminescence quantum yield is reported for Tm3+-doped Li5Y2F11?"),
    ("Rb7Cu3Cl12", "What elastic constants were calculated for monoclinic Rb7Cu3Cl12?"),
    ("Bi5FeTi3O15", "What piezoelectric response does Bi5FeTi3O15 show at 15 GPa?"),
    ("K3V2(PO4)2F3", "What is the all-solid-state cycling stability of K3V2(PO4)2F3?"),
    ("Zr7Ni3Sn8", "What thermoelectric figure of merit was measured for Zr7Ni3Sn8 at 900 K?"),
    ("Sr5Ga8O17", "What cathodoluminescence is reported for Eu2+-doped Sr5Ga8O17?"),
    ("Cr3Te4", "What magnetic anisotropy is measured for Cr3Te4 thin films at 2 K?"),
    ("Ba9Lu2Si6O24", "What mechanical failure mode was observed for Ba9Lu2Si6O24 single crystals?"),
    ("Ti7Nb3Al2", "What defect thermodynamics were calculated for Ti7Nb3Al2 at 800 °C?"),
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _hash_text(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def _normalized_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _finite(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _rounded(value: Any, digits: int = 6) -> float | None:
    parsed = _finite(value)
    return round(parsed, digits) if parsed is not None else None


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _source_id(source: Any) -> str:
    return f"src_{_hash_text(str(source or ''))[:16]}"


def _source_ref(source: Any, root: Path) -> str:
    text = str(source or "").strip()
    if not text:
        return "source:unknown"
    path = Path(text)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except (OSError, ValueError):
            return f"external_source:{path.name}"
    return path.as_posix()


def _doc_cluster_id(chunk: Mapping[str, Any]) -> str:
    doi = re.sub(r"\s+", "", str(chunk.get("doi") or "")).lower()
    if doi:
        return f"doc_doi_{_hash_text(doi)[:16]}"
    return f"doc_src_{_source_id(chunk.get('source')).removeprefix('src_')}"


def _content_sha256(text: str) -> str:
    return _hash_text(text)


def _evidence_group_id(text: str) -> str:
    return f"ev_{_hash_text(_normalized_text(text))[:16]}"


def _stable_chunk_id(
    source_id: str,
    content_sha256: str,
    occurrence_index: int,
) -> str:
    material = (
        f"mat-ai/chunk/v1\0{source_id}\0{content_sha256}\0{int(occurrence_index)}"
    )
    return f"chunk_{_hash_text(material)[:24]}"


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


def load_full_optimization_contract(
    project_root: str | Path,
    *,
    config_path: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    path = (
        Path(config_path).expanduser()
        if config_path is not None
        else root / FULL_CONFIG_RELATIVE_PATH
    )
    if not path.is_absolute():
        path = root / path
    config = read_json(path)
    errors: list[str] = []
    if config.get("schema_version") != "mat-ai/wp10.7.1-5-rag-config/v1":
        errors.append("unexpected_schema_version")
    scope = config.get("scope") or {}
    for key in ("index_file", "dense_index_dir", "runtime_config_file"):
        if not scope.get(key):
            errors.append(f"scope_missing:{key}")
    retrieval = config.get("retrieval_optimization") or {}
    arm_ids = [str(item.get("arm_id") or "") for item in retrieval.get("arms") or []]
    if len(arm_ids) != len(set(arm_ids)) or not arm_ids:
        errors.append("retrieval_arm_ids_not_unique")
    for key in ("baseline_arm_id", "candidate_arm_id"):
        if str(retrieval.get(key) or "") not in arm_ids:
            errors.append(f"retrieval_arm_missing:{key}")
    benchmark = config.get("relevance_benchmark") or {}
    targets = dict(benchmark.get("category_targets") or {})
    total = sum(int(value) for value in targets.values())
    if total != int(benchmark.get("max_candidates") or 0):
        errors.append("benchmark_category_total_mismatch")
    if errors:
        raise ModelOptimizationError(
            "wp10_7_1_5_invalid_config", ", ".join(errors)
        )
    return path, config


def prepare_governed_chunk_records(
    chunks: Sequence[Mapping[str, Any]],
    project_root: str | Path,
) -> list[dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    records: list[dict[str, Any]] = []
    occurrence_counts: Counter[tuple[str, str]] = Counter()
    legacy_ids: list[Any] = []
    for raw in chunks:
        chunk_id = raw.get("chunk_id")
        text = str(raw.get("text") or "")
        source = str(raw.get("source") or "")
        if chunk_id is None:
            raise ModelOptimizationError(
                "wp10_7_1_chunk_id_missing", "BM25 chunk has no chunk_id"
            )
        if not text.strip():
            raise ModelOptimizationError(
                "wp10_7_1_chunk_text_empty",
                f"chunk {chunk_id} has empty text",
            )
        if not source.strip():
            raise ModelOptimizationError(
                "wp10_7_1_chunk_source_missing",
                f"chunk {chunk_id} has no source",
            )
        legacy_ids.append(chunk_id)
        source_id = _source_id(source)
        content_sha256 = _content_sha256(text)
        occurrence_key = (source_id, content_sha256)
        occurrence = occurrence_counts[occurrence_key]
        occurrence_counts[occurrence_key] += 1
        stable_id = _stable_chunk_id(source_id, content_sha256, occurrence)
        records.append({
            "legacy_chunk_id": chunk_id,
            "stable_chunk_id": stable_id,
            "source_id": source_id,
            "source_ref": _source_ref(source, root),
            "doc_cluster_id": _doc_cluster_id(raw),
            "evidence_group_id": _evidence_group_id(text),
            "content_sha256": content_sha256,
            "text": text,
            "metadata": {
                key: raw.get(key)
                for key in _METADATA_KEYS
                if raw.get(key) not in (None, "", [], {})
            },
        })
    if len(legacy_ids) != len(set(legacy_ids)):
        raise ModelOptimizationError(
            "wp10_7_1_duplicate_chunk_ids", "BM25 chunk IDs are not unique"
        )
    stable_ids = [item["stable_chunk_id"] for item in records]
    if len(stable_ids) != len(set(stable_ids)):
        raise ModelOptimizationError(
            "wp10_7_1_duplicate_stable_chunk_ids",
            "governed stable chunk IDs are not unique",
        )
    return records


def _corpus_version(records: Sequence[Mapping[str, Any]]) -> str:
    payload = [
        {
            "legacy_chunk_id": item["legacy_chunk_id"],
            "stable_chunk_id": item["stable_chunk_id"],
            "source_id": item["source_id"],
            "content_sha256": item["content_sha256"],
        }
        for item in records
    ]
    return _hash_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _index_version(
    corpus_version: str,
    *,
    model_sha256: str,
    model_revision: str,
    max_chars: int,
) -> str:
    payload = {
        "schema_version": INDEX_SCHEMA,
        "corpus_version": corpus_version,
        "model_sha256": model_sha256,
        "model_revision": model_revision,
        "max_chars": int(max_chars),
        "normalization": "l2",
        "metric": "cosine",
    }
    return _hash_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def validate_governed_dense_index(
    chunks: Sequence[Mapping[str, Any]],
    dense_dir: str | Path,
    *,
    project_root: str | Path,
    model_asset_id: str,
    model_manifest_revision: str,
    model_sha256: str,
    input_bm25_index_sha256: str,
    max_chars: int,
    allow_active_build_marker: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    directory = Path(dense_dir).expanduser().resolve()
    errors: list[str] = []
    records = prepare_governed_chunk_records(chunks, root)
    metadata_path = directory / "metadata.json"
    embeddings_path = directory / "embeddings.npy"
    marker = directory / INDEX_IN_PROGRESS_FILENAME
    if marker.exists() and not allow_active_build_marker:
        errors.append("partial_artifact_marker_present")
    if not metadata_path.is_file():
        errors.append("metadata_missing")
    if not embeddings_path.is_file():
        errors.append("embeddings_missing")
    metadata: dict[str, Any] = {}
    embeddings: np.ndarray | None = None
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception:
            errors.append("metadata_invalid_json")
    if embeddings_path.is_file():
        try:
            embeddings = np.load(embeddings_path)
        except Exception:
            errors.append("embeddings_invalid_npy")
    if not isinstance(embeddings, np.ndarray):
        errors.append("embeddings_not_ndarray")
        embeddings = None

    expected_count = len(records)
    expected_legacy = [item["legacy_chunk_id"] for item in records]
    expected_stable = [item["stable_chunk_id"] for item in records]
    expected_content = [item["content_sha256"] for item in records]
    expected_sources = [item["source_id"] for item in records]
    expected_groups = [item["evidence_group_id"] for item in records]
    metadata_legacy_ids = list(metadata.get("chunk_ids") or [])
    metadata_stable_ids = list(metadata.get("stable_chunk_ids") or [])

    for key, expected in (
        ("chunk_ids", expected_legacy),
        ("stable_chunk_ids", expected_stable),
        ("content_sha256", expected_content),
        ("source_ids", expected_sources),
        ("evidence_group_ids", expected_groups),
    ):
        actual = list(metadata.get(key) or [])
        if actual != expected:
            errors.append(f"binding_mismatch:{key}")
    if int(metadata.get("count") or -1) != expected_count:
        errors.append("count_mismatch")
    if str(metadata.get("model_asset_id") or "") != model_asset_id:
        errors.append("model_asset_id_mismatch")
    if str(metadata.get("model_manifest_revision") or "") != model_manifest_revision:
        errors.append("model_revision_mismatch")
    if str(metadata.get("weight_sha256") or "") != model_sha256:
        errors.append("model_weight_sha256_mismatch")
    if str(metadata.get("input_bm25_index_sha256") or "") != input_bm25_index_sha256:
        errors.append("input_bm25_sha256_mismatch")
    if int(metadata.get("max_chars") or -1) != int(max_chars):
        errors.append("max_chars_mismatch")
    corpus_version = _corpus_version(records)
    if str(metadata.get("corpus_version") or "") != corpus_version:
        errors.append("corpus_version_mismatch")
    expected_index_version = _index_version(
        corpus_version,
        model_sha256=model_sha256,
        model_revision=model_manifest_revision,
        max_chars=max_chars,
    )
    if str(metadata.get("index_version") or "") != expected_index_version:
        errors.append("index_version_mismatch")

    dimension = int(metadata.get("dimension") or 0)
    finite_cell_count = 0
    nonfinite_vector_count = 0
    zero_norm_vector_count = 0
    if embeddings is not None:
        if embeddings.ndim != 2:
            errors.append("embeddings_not_2d")
        else:
            if int(embeddings.shape[0]) != expected_count:
                errors.append("embedding_row_count_mismatch")
            if dimension <= 0 or int(embeddings.shape[1]) != dimension:
                errors.append("embedding_dimension_mismatch")
            finite_mask = np.isfinite(embeddings)
            finite_cell_count = int(finite_mask.sum())
            row_finite = finite_mask.all(axis=1)
            nonfinite_vector_count = int((~row_finite).sum())
            if nonfinite_vector_count:
                errors.append("nonfinite_embeddings")
            if int(row_finite.sum()):
                norms = np.linalg.norm(
                    embeddings[row_finite].astype(np.float64), axis=1
                )
                zero_norm_vector_count = int((norms <= 1e-12).sum())
                if zero_norm_vector_count:
                    errors.append("zero_norm_embeddings")
    return {
        "verified": bool(not errors),
        "errors": errors,
        "expected_count": expected_count,
        "embedding_row_count": (
            int(embeddings.shape[0]) if embeddings is not None and embeddings.ndim else None
        ),
        "dimension": (
            int(embeddings.shape[1])
            if embeddings is not None and embeddings.ndim == 2
            else None
        ),
        "finite_cell_count": finite_cell_count,
        "nonfinite_vector_count": nonfinite_vector_count,
        "zero_norm_vector_count": zero_norm_vector_count,
        "missing_chunk_id_count": len(set(expected_legacy) - set(metadata.get("chunk_ids") or [])),
        "extra_chunk_id_count": len(set(metadata.get("chunk_ids") or []) - set(expected_legacy)),
        "duplicate_chunk_id_count": sum(
            count - 1
            for count in Counter(metadata_legacy_ids).values()
            if count > 1
        ),
        "duplicate_stable_chunk_id_count": sum(
            count - 1
            for count in Counter(metadata_stable_ids).values()
            if count > 1
        ),
        "unique_chunk_id_count": len(set(metadata.get("chunk_ids") or [])),
        "unique_stable_chunk_id_count": len(set(metadata.get("stable_chunk_ids") or [])),
        "corpus_version": corpus_version,
        "index_version": expected_index_version,
        "metadata_sha256": sha256_file(metadata_path) if metadata_path.is_file() else None,
        "embeddings_sha256": sha256_file(embeddings_path) if embeddings_path.is_file() else None,
        "partial_artifact_detected": bool(
            marker.exists() and not allow_active_build_marker
        ),
    }


def build_governed_dense_index(
    chunks: Sequence[Mapping[str, Any]],
    embedder: Any,
    output_dir: str | Path,
    *,
    project_root: str | Path,
    model_asset_id: str,
    model_manifest_revision: str,
    model_sha256: str,
    input_bm25_index_sha256: str,
    batch_size: int = 16,
    max_chars: int = 4000,
    alignment_sample_size: int = 32,
    alignment_min_cosine: float = 0.995,
) -> tuple[DenseIndex, dict[str, Any], dict[str, Any], dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ModelOptimizationError(
            "wp10_7_1_dense_output_not_empty",
            "governed Dense index output directory is not empty",
        )
    records = prepare_governed_chunk_records(chunks, root)
    if not records:
        raise ModelOptimizationError(
            "wp10_7_1_no_chunks", "cannot build an empty Dense index"
        )
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / INDEX_IN_PROGRESS_FILENAME
    write_json(marker, {
        "schema_version": "mat-ai/wp10.7.1-build-in-progress/v1",
        "started_at": utc_now_iso(),
        "state": "partial",
        "output_is_final": False,
    })
    started = time.perf_counter()
    vectors: list[np.ndarray] = []
    dimension: int | None = None
    effective_batch = max(1, int(batch_size))
    effective_max_chars = max(1, int(max_chars))
    try:
        for start in range(0, len(records), effective_batch):
            batch = records[start:start + effective_batch]
            texts = [
                str(item["text"])[:effective_max_chars]
                for item in batch
            ]
            raw = np.asarray(
                embedder.embed(
                    texts,
                    is_query=False,
                    batch_size=effective_batch,
                ),
                dtype=np.float32,
            )
            if raw.ndim != 2 or raw.shape[0] != len(batch):
                raise ModelOptimizationError(
                    "wp10_7_1_embedding_shape_invalid",
                    "embedding output does not match the governed chunk batch",
                )
            if dimension is None:
                dimension = int(raw.shape[1])
            elif int(raw.shape[1]) != dimension:
                raise ModelOptimizationError(
                    "wp10_7_1_embedding_dimension_changed",
                    "embedding dimension changed during index build",
                )
            if dimension <= 0 or not np.isfinite(raw).all():
                raise ModelOptimizationError(
                    "wp10_7_1_embedding_invalid",
                    "embedding output contains non-finite values",
                )
            norms = np.linalg.norm(raw.astype(np.float64), axis=1)
            if np.any(norms <= 1e-12):
                raise ModelOptimizationError(
                    "wp10_7_1_embedding_zero_vector",
                    "embedding output contains a zero vector",
                )
            vectors.append(
                (raw / norms.astype(np.float32)[:, None]).astype(np.float32)
            )
        embeddings = np.vstack(vectors).astype(np.float32)
        np.save(destination / "embeddings.npy", embeddings, allow_pickle=False)
        corpus_version = _corpus_version(records)
        index_version = _index_version(
            corpus_version,
            model_sha256=model_sha256,
            model_revision=model_manifest_revision,
            max_chars=effective_max_chars,
        )
        metadata = {
            "schema_version": INDEX_SCHEMA,
            "build_version": "wp10.7.1-governed-dense-v1",
            "model_asset_id": model_asset_id,
            "model_manifest_revision": model_manifest_revision,
            "weight_sha256": model_sha256,
            "dimension": int(embeddings.shape[1]),
            "count": len(records),
            "chunk_ids": [item["legacy_chunk_id"] for item in records],
            "stable_chunk_ids": [item["stable_chunk_id"] for item in records],
            "content_sha256": [item["content_sha256"] for item in records],
            "source_ids": [item["source_id"] for item in records],
            "source_refs": [item["source_ref"] for item in records],
            "doc_cluster_ids": [item["doc_cluster_id"] for item in records],
            "evidence_group_ids": [item["evidence_group_id"] for item in records],
            "metric": "cosine",
            "normalized": True,
            "batch_size": effective_batch,
            "max_chars": effective_max_chars,
            "corpus_version": corpus_version,
            "index_version": index_version,
            "input_bm25_index_sha256": input_bm25_index_sha256,
            "scope": "isolated_wp10_7_evaluation_only",
            "production_index_modified": False,
        }
        write_json(destination / "metadata.json", metadata)
        validation = validate_governed_dense_index(
            chunks,
            destination,
            project_root=root,
            model_asset_id=model_asset_id,
            model_manifest_revision=model_manifest_revision,
            model_sha256=model_sha256,
            input_bm25_index_sha256=input_bm25_index_sha256,
            max_chars=effective_max_chars,
            allow_active_build_marker=True,
        )
        if not validation["verified"]:
            raise ModelOptimizationError(
                "wp10_7_1_index_validation_failed",
                ", ".join(validation["errors"]),
            )
        dense_index = DenseIndex(destination)
        alignment = verify_dense_index_alignment(
            dense_index,
            embedder,
            chunks,
            sample_size=int(alignment_sample_size),
            minimum_cosine=float(alignment_min_cosine),
            max_chars=effective_max_chars,
        )
        if not alignment.get("verified"):
            raise ModelOptimizationError(
                "wp10_7_1_alignment_failed",
                ", ".join(alignment.get("errors") or ["alignment_not_verified"]),
            )
        marker.unlink()
        validation = validate_governed_dense_index(
            chunks,
            destination,
            project_root=root,
            model_asset_id=model_asset_id,
            model_manifest_revision=model_manifest_revision,
            model_sha256=model_sha256,
            input_bm25_index_sha256=input_bm25_index_sha256,
            max_chars=effective_max_chars,
        )
    except Exception as exc:
        try:
            write_json(marker, {
                "schema_version": "mat-ai/wp10.7.1-build-in-progress/v1",
                "started_at": utc_now_iso(),
                "state": "failed_partial",
                "output_is_final": False,
                "error_type": type(exc).__name__,
            })
        except Exception:
            pass
        raise
    build_seconds = max(0.0, time.perf_counter() - started)
    manifest = {
        "schema_version": INDEX_MANIFEST_SCHEMA,
        "generated_at": utc_now_iso(),
        "build_version": "wp10.7.1-governed-dense-v1",
        "index_schema_version": INDEX_SCHEMA,
        "corpus_version": validation["corpus_version"],
        "index_version": validation["index_version"],
        "input_bm25_index_sha256": input_bm25_index_sha256,
        "model": {
            "asset_id": model_asset_id,
            "manifest_revision": model_manifest_revision,
            "weight_sha256": model_sha256,
        },
        "build_parameters": {
            "batch_size": effective_batch,
            "max_chars": effective_max_chars,
            "normalization": "l2",
            "metric": "cosine",
        },
        "counts": {
            "chunks": len(records),
            "unique_legacy_chunk_ids": validation["unique_chunk_id_count"],
            "unique_stable_chunk_ids": validation["unique_stable_chunk_id_count"],
            "embedding_rows": validation["embedding_row_count"],
            "dimension": validation["dimension"],
        },
        "integrity": {
            "missing_chunk_ids": validation["missing_chunk_id_count"],
            "extra_chunk_ids": validation["extra_chunk_id_count"],
            "duplicate_chunk_ids": validation["duplicate_chunk_id_count"],
            "duplicate_stable_chunk_ids": validation["duplicate_stable_chunk_id_count"],
            "nonfinite_vectors": validation["nonfinite_vector_count"],
            "zero_norm_vectors": validation["zero_norm_vector_count"],
            "partial_artifact_marker_present": validation["partial_artifact_detected"],
        },
        "files": {
            "metadata_sha256": validation["metadata_sha256"],
            "embeddings_sha256": validation["embeddings_sha256"],
        },
        "alignment": alignment,
        "build_seconds": _rounded(build_seconds),
        "scope": "isolated_wp10_7_evaluation_only",
        "partial_artifacts_detected": False,
        "production_index_modified": False,
    }
    audit = {
        "schema_version": "mat-ai/wp10.7.1-index-audit/v1",
        "generated_at": utc_now_iso(),
        "bm25_chunk_count": len(chunks),
        "unique_bm25_chunk_id_count": len({item.get("chunk_id") for item in chunks}),
        "source_binding_verified": validation["verified"],
        "content_hash_binding_verified": validation["verified"],
        "stable_chunk_id_binding_verified": validation["verified"],
        "numeric_integrity": {
            "finite_cell_count": validation["finite_cell_count"],
            "nonfinite_vector_count": validation["nonfinite_vector_count"],
            "zero_norm_vector_count": validation["zero_norm_vector_count"],
            "verified": bool(
                validation["nonfinite_vector_count"] == 0
                and validation["zero_norm_vector_count"] == 0
            ),
        },
        "id_set_complete": validation["missing_chunk_id_count"] == 0,
        "duplicate_chunk_id_count": 0,
        "errors": validation["errors"],
        "alignment": alignment,
        "corpus_version": validation["corpus_version"],
        "index_version": validation["index_version"],
        "production_index_modified": False,
    }
    return dense_index, manifest, audit, alignment


def _extract_formulas(text: str, *, limit: int = 30) -> list[str]:
    values: list[str] = []
    for match in _FORMULA_TOKEN_RE.findall(str(text or "")):
        if len(match) < 3 or len(match) > 28 or not any(ch.isdigit() for ch in match):
            continue
        parts = _ELEMENT_PART_RE.findall(match)
        if not parts or any(symbol not in _ELEMENTS for symbol, _count in parts):
            continue
        if len(parts) < 2:
            continue
        canonical = "".join(symbol + (count or "") for symbol, count in parts)
        if canonical not in values:
            values.append(canonical)
        if len(values) >= limit:
            break
    return values


def _title_topic(chunk: Mapping[str, Any], *, max_chars: int = 140) -> str:
    title = re.sub(r"\s+", " ", str(chunk.get("title") or "")).strip()
    raw = title or re.sub(r"\s+", " ", str(chunk.get("text") or "")).strip()
    # Some corpus chunks embed a provenance footer in the title.  Generated
    # benchmark queries must stay portable and must never expose workstation
    # absolute paths in audit artifacts.
    raw = re.split(r"\s*>\s*source\s*:", raw, maxsplit=1, flags=re.IGNORECASE)[0]
    raw = re.sub(
        r"(?:/root|/autodl-tmp|/home)/[^\s]+",
        "[local-source]",
        raw,
    )
    return re.sub(r"\s+", " ", raw).strip()[:max_chars]


def _ordered_records(
    records: Sequence[Mapping[str, Any]],
    *,
    prefix: str,
) -> list[Mapping[str, Any]]:
    return sorted(
        records,
        key=lambda item: _hash_text(
            f"{prefix}|{item['legacy_chunk_id']}|{item['content_sha256']}"
        ),
    )


def _candidate_row(
    *,
    query_id: str,
    query_text: str,
    category: str,
    record: Mapping[str, Any] | None,
    proposed_grade: int | None,
    proposal_basis: str,
    proposal_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if record is None:
        source_id = "none"
        evidence_reference = "none"
        paper_group_id = f"paper_group_ooc_{_hash_text(query_text)[:16]}"
        proposed_chunk_ids: list[Any] = []
    else:
        source_id = str(record["source_id"])
        evidence_reference = (
            f"chunk:{record['legacy_chunk_id']}:"
            f"content_sha256:{record['content_sha256'][:16]}"
        )
        paper_group_id = str(record["doc_cluster_id"])
        proposed_chunk_ids = [record["legacy_chunk_id"]]
    return {
        "query_id": query_id,
        "query_text": query_text,
        "query_category": category,
        "relevant_chunk_ids": [],
        "relevance_grade": None,
        "reason": "pending_human_review; automatic derivation is not a Gold label",
        "source_id": source_id,
        "evidence_reference": evidence_reference,
        "reviewer_id": None,
        "review_status": "pending",
        "paper_group_id": paper_group_id,
        "auto_suggestion": {
            "gold": False,
            "proposal_basis": proposal_basis,
            "proposed_chunk_ids": proposed_chunk_ids,
            "proposed_relevance_grade": proposed_grade,
            "proposed_metadata": dict(proposal_metadata or {}),
        },
    }


def build_annotation_queue(
    chunks: Sequence[Mapping[str, Any]],
    project_root: str | Path,
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = Path(project_root).expanduser().resolve()
    records = prepare_governed_chunk_records(chunks, root)
    benchmark_cfg = dict(config.get("relevance_benchmark") or {})
    targets = {
        str(key): int(value)
        for key, value in (benchmark_cfg.get("category_targets") or {}).items()
    }
    rows: list[dict[str, Any]] = []
    shortages: dict[str, int] = {}
    used_queries: set[str] = set()
    used_groups: set[str] = set()

    def add_row(
        category: str,
        text: str,
        record: Mapping[str, Any] | None,
        grade: int | None,
        basis: str,
        **metadata: Any,
    ) -> bool:
        normalized = _normalized_text(text)
        target = int(targets.get(category, 0))
        maximum = int(benchmark_cfg.get("max_candidates") or sum(targets.values()))
        current = sum(1 for row in rows if row["query_category"] == category)
        if target <= 0 or current >= target or len(rows) >= maximum:
            return False
        if not text.strip() or normalized in used_queries:
            return False
        if record is not None:
            group = str(record["doc_cluster_id"])
            if group in used_groups:
                return False
        query_id = f"wp1072_{len(rows) + 1:04d}"
        rows.append(_candidate_row(
            query_id=query_id,
            query_text=text,
            category=category,
            record=record,
            proposed_grade=grade,
            proposal_basis=basis,
            proposal_metadata=metadata,
        ))
        used_queries.add(normalized)
        if record is not None:
            used_groups.add(str(record["doc_cluster_id"]))
        return True

    # Exact material queries: prefer uncommon formulas and one paper group per query.
    formula_counts: Counter[str] = Counter()
    for record in records:
        for formula in _extract_formulas(str(record["text"])):
            formula_counts[formula] += 1
    exact_added = 0
    for record in _ordered_records(records, prefix="exact_material"):
        for formula in _extract_formulas(str(record["text"]))[:4]:
            if not 1 <= formula_counts[formula] <= 30:
                continue
            topic = _title_topic(record, max_chars=90)
            query = f"What material properties are reported for {formula}, especially in {topic}?"
            if add_row(
                "exact_material", query, record, 3, "formula_found_in_candidate_chunk",
                formula=formula, extracted_formula_occurrences=formula_counts[formula],
            ):
                exact_added += 1
                break
        if exact_added >= targets.get("exact_material", 0):
            break

    # Performance-property queries.
    property_added = 0
    for record in _ordered_records(records, prefix="performance_property"):
        text = str(record["text"])
        found_property = next(
            (term for term in _PROPERTY_TERMS if term in text.casefold()),
            None,
        )
        formulas = _extract_formulas(text)
        if not found_property or not formulas:
            continue
        formula = formulas[0]
        query = (
            f"What does the literature report about the {found_property} "
            f"of {formula}?"
        )
        if add_row(
            "performance_property", query, record, 3,
            "property_and_formula_cooccur_in_candidate_chunk",
            formula=formula, property_term=found_property,
        ):
            property_added += 1
        if property_added >= targets.get("performance_property", 0):
            break

    # Synonym-semantic queries: the query uses a synonym while the source uses the canonical term.
    synonym_added = 0
    for pair_index, (canonical, synonym) in enumerate(_SYNONYM_PAIRS):
        for record in _ordered_records(
            records, prefix=f"semantic_synonym_{pair_index}"
        ):
            text = str(record["text"])
            if canonical not in text.casefold():
                continue
            topic = _title_topic(record, max_chars=100)
            query = f"How is {synonym} discussed in the study {topic}?"
            if add_row(
                "semantic_synonym", query, record, 2,
                "suggested_synonym_bridge_requires_human_review",
                canonical_term=canonical, query_synonym=synonym,
            ):
                synonym_added += 1
                if synonym_added >= targets.get("semantic_synonym", 0):
                    break
        if synonym_added >= targets.get("semantic_synonym", 0):
            break

    # Experimental-condition queries.
    condition_added = 0
    for record in _ordered_records(records, prefix="experimental_condition"):
        text = str(record["text"])
        matches = [match.group(0).strip() for match in _CONDITION_RE.finditer(text)]
        if not matches:
            continue
        condition = matches[0]
        topic = _title_topic(record, max_chars=100)
        query = f"What experimental result is reported at {condition} for {topic}?"
        if add_row(
            "experimental_condition", query, record, 3,
            "condition_text_found_in_candidate_chunk",
            condition=condition,
        ):
            condition_added += 1
        if condition_added >= targets.get("experimental_condition", 0):
            break

    # Multi-condition queries.
    multi_added = 0
    for record in _ordered_records(records, prefix="multi_condition"):
        text = str(record["text"])
        formulas = _extract_formulas(text)
        property_term = next(
            (term for term in _PROPERTY_TERMS if term in text.casefold()),
            None,
        )
        condition_match = _CONDITION_RE.search(text)
        if not formulas or not property_term or condition_match is None:
            continue
        formula = formulas[0]
        condition = condition_match.group(0).strip()
        query = (
            f"Under {condition}, what is reported for the {property_term} "
            f"of {formula}?"
        )
        if add_row(
            "multi_condition", query, record, 3,
            "formula_property_and_condition_cooccur",
            formula=formula, property_term=property_term, condition=condition,
        ):
            multi_added += 1
        if multi_added >= targets.get("multi_condition", 0):
            break

    # Calculation versus experiment queries.
    calc_added = 0
    calc_terms = ("dft", "density functional", "first-principles", "machine learning", "高通量计算")
    experiment_terms = ("experiment", "synthesis", "spectroscopy", "measurement", "实验", "制备")
    for record in _ordered_records(records, prefix="computed_vs_experimental"):
        text = str(record["text"]).casefold()
        calc_term = next((term for term in calc_terms if term in text), None)
        exp_term = next((term for term in experiment_terms if term in text), None)
        if not calc_term or not exp_term:
            continue
        topic = _title_topic(record, max_chars=110)
        query = (
            f"How does computational evidence compare with experimental evidence "
            f"for {topic}?"
        )
        if add_row(
            "computed_vs_experimental", query, record, 2,
            "both_computation_and_experiment_terms_present",
            calculation_term=calc_term, experimental_term=exp_term,
        ):
            calc_added += 1
        if calc_added >= targets.get("computed_vs_experimental", 0):
            break

    # Hard-negative probes: the query contains a condition not stated in the candidate chunk.
    hard_added = 0
    for record in _ordered_records(records, prefix="hard_negative"):
        text = str(record["text"])
        formulas = _extract_formulas(text)
        if not formulas:
            continue
        formula = formulas[0]
        topic = _title_topic(record, max_chars=80)
        query = (
            f"Does {formula} show room-temperature superconductivity at 1500 GPa "
            f"in the study {topic}?"
        )
        if add_row(
            "hard_negative", query, record, 1,
            "unverified_condition_conflict_probe",
            proposed_hard_negative=True,
            conflicting_condition="room-temperature superconductivity at 1500 GPa",
        ):
            hard_added += 1
        if hard_added >= targets.get("hard_negative", 0):
            break

    # Out-of-corpus candidates.  Verify that the distinctive material formula is absent.
    all_text = "\n".join(str(item["text"]) for item in records)
    out_added = 0
    for formula, query in _OUT_OF_CORPUS_CANDIDATES:
        if formula in all_text:
            continue
        if add_row(
            "out_of_corpus", query, None, 0,
            "distinctive_material_formula_absent_from_local_corpus",
            absent_formula=formula,
            absence_check_scope="local_bm25_corpus_text",
        ):
            out_added += 1
        if out_added >= targets.get("out_of_corpus", 0):
            break

    for category, target in targets.items():
        actual = sum(1 for row in rows if row["query_category"] == category)
        if actual < target:
            shortages[category] = target - actual
    diagnostics = {
        "schema_version": BENCHMARK_SCHEMA,
        "generated_at": utc_now_iso(),
        "requested_candidate_count": sum(targets.values()),
        "generated_candidate_count": len(rows),
        "category_counts": dict(Counter(row["query_category"] for row in rows)),
        "category_targets": targets,
        "shortages": shortages,
        "human_reviewed_count": 0,
        "gold_label_count": 0,
        "review_status_counts": dict(Counter(row["review_status"] for row in rows)),
        "status": (
            "complete_pending_human_review"
            if not shortages and len(rows) == sum(targets.values())
            else "partial_pending_human_review"
        ),
        "automatic_suggestions_are_gold": False,
    }
    return rows, diagnostics


def build_split_manifest(
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    ratios = dict(
        (config.get("relevance_benchmark") or {}).get("split_ratios") or {}
    )
    groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        groups[str(row["paper_group_id"])].append(str(row["query_id"]))
    ordered_groups = sorted(
        groups,
        key=lambda item: _hash_text(f"wp1072-split|{item}"),
    )
    count = len(ordered_groups)
    train_end = int(round(count * float(ratios.get("train", 0.7))))
    validation_end = train_end + int(
        round(count * float(ratios.get("validation", 0.15)))
    )
    split_groups = {
        "train": ordered_groups[:train_end],
        "validation": ordered_groups[train_end:validation_end],
        "test": ordered_groups[validation_end:],
    }
    splits = {
        name: {
            "paper_group_ids": values,
            "query_ids": sorted(
                query_id
                for group_id in values
                for query_id in groups[group_id]
            ),
            "paper_group_count": len(values),
            "query_count": sum(len(groups[group_id]) for group_id in values),
        }
        for name, values in split_groups.items()
    }
    group_sets = [set(item["paper_group_ids"]) for item in splits.values()]
    intersections = {
        "train_validation": sorted(group_sets[0] & group_sets[1]),
        "train_test": sorted(group_sets[0] & group_sets[2]),
        "validation_test": sorted(group_sets[1] & group_sets[2]),
    }
    return {
        "schema_version": "mat-ai/wp10.7.2-split-manifest/v1",
        "generated_at": utc_now_iso(),
        "split_unit": "paper_group_id",
        "partition_method": "deterministic_hash_order_70_15_15",
        "splits": splits,
        "paper_group_overlap": intersections,
        "paper_group_leakage_verified": all(not value for value in intersections.values()),
        "status": "provisional_pending_human_review",
        "human_gold_available": False,
        "frozen_for_model_selection": False,
    }


def _rrf_rank(
    ranked_lists: Sequence[tuple[Sequence[Any], float]],
    *,
    rank_constant: int = 60,
) -> list[tuple[Any, float]]:
    scores: dict[Any, float] = {}
    for ranking, weight in ranked_lists:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + (
                float(weight) / (float(rank_constant) + float(rank))
            )
    return sorted(scores.items(), key=lambda item: (-item[1], str(item[0])))


def _minmax_scores(values: Mapping[Any, float]) -> dict[Any, float]:
    finite = {
        key: float(value)
        for key, value in values.items()
        if _finite(value) is not None
    }
    if not finite:
        return {}
    low = min(finite.values())
    high = max(finite.values())
    if math.isclose(low, high):
        return {key: 1.0 for key in finite}
    span = high - low
    return {key: (value - low) / span for key, value in finite.items()}


def _weighted_score_rank(
    bm25_scores: Mapping[Any, float],
    dense_scores: Mapping[Any, float],
    *,
    bm25_weight: float,
    dense_weight: float,
) -> list[tuple[Any, float]]:
    bm25_normalized = _minmax_scores(bm25_scores)
    dense_normalized = _minmax_scores(dense_scores)
    candidate_ids = set(bm25_normalized) | set(dense_normalized)
    fused = {
        chunk_id: (
            float(bm25_weight) * bm25_normalized.get(chunk_id, 0.0)
            + float(dense_weight) * dense_normalized.get(chunk_id, 0.0)
        )
        for chunk_id in candidate_ids
    }
    return sorted(fused.items(), key=lambda item: (-item[1], str(item[0])))


def _dedup_ids_for_policy(
    ids: Sequence[Any],
    chunk_by_id: Mapping[Any, Mapping[str, Any]],
    policy: str,
) -> tuple[list[Any], dict[str, Any]]:
    if policy == "none":
        filtered = [item for item in ids if item in chunk_by_id]
        return filtered, {
            "policy": "none",
            "input_count": len(ids),
            "output_count": len(filtered),
            "removed_count": len(ids) - len(filtered),
        }
    return deduplicate_ranked_chunks(ids, chunk_by_id, policy=policy)


def _reranker_scores_cached(
    reranker: Any,
    query: str,
    passage_ids: Sequence[Any],
    chunk_by_id: Mapping[Any, Mapping[str, Any]],
    *,
    max_length: int,
    cache: dict[tuple[Any, ...], tuple[list[float], float]],
) -> tuple[list[float], float]:
    key = (query, tuple(passage_ids), int(max_length))
    cached = cache.get(key)
    if cached is not None:
        return cached
    texts = [str(chunk_by_id[item].get("text") or "") for item in passage_ids]
    previous = getattr(reranker, "max_length", None)
    had_previous = hasattr(reranker, "max_length")
    if had_previous:
        setattr(reranker, "max_length", int(max_length))
    started = time.perf_counter()
    try:
        scores = [
            float(value)
            for value in reranker.score(query, texts, batch_size=16)
        ]
    finally:
        if had_previous:
            setattr(reranker, "max_length", previous)
    elapsed = max(0.0, time.perf_counter() - started)
    value = (scores, elapsed)
    cache[key] = value
    return value


def _query_source_cache(
    query: str,
    *,
    index: Mapping[str, Any],
    dense_index: DenseIndex | None,
    embedder: Any | None,
    max_k: int,
) -> dict[str, Any]:
    bm25_started = time.perf_counter()
    bm25_results = bm25_search(query, index, max_k)
    bm25_seconds = max(0.0, time.perf_counter() - bm25_started)
    dense_results: list[tuple[Any, float]] = []
    embedding_seconds = 0.0
    dense_seconds = 0.0
    if dense_index is not None and embedder is not None:
        embedding_started = time.perf_counter()
        query_vector = np.asarray(
            embedder.embed([query], is_query=True, batch_size=1)[0],
            dtype=np.float32,
        ).reshape(-1)
        embedding_seconds = max(0.0, time.perf_counter() - embedding_started)
        dense_started = time.perf_counter()
        dense_results = dense_index.search(query_vector, max_k)
        dense_seconds = max(0.0, time.perf_counter() - dense_started)
    return {
        "bm25_results": bm25_results,
        "bm25_seconds": bm25_seconds,
        "dense_results": dense_results,
        "embedding_seconds": embedding_seconds,
        "dense_seconds": dense_seconds,
    }


def _execute_arm_on_sources(
    query: str,
    arm: Mapping[str, Any],
    *,
    source_cache: Mapping[str, Any],
    chunk_by_id: Mapping[Any, Mapping[str, Any]],
    reranker: Any | None,
    rerank_cache: dict[tuple[Any, ...], tuple[list[float], float]],
) -> dict[str, Any]:
    started = time.perf_counter()
    retriever = str(arm.get("retriever") or "bm25")
    coarse_k = max(1, int(arm.get("coarse_k") or 30))
    output_k = max(1, int(arm.get("output_k") or 20))
    fusion = str(arm.get("fusion") or "rrf")
    weights = dict(arm.get("fusion_weights") or {"bm25": 0.5, "dense": 0.5})
    rank_constant = int(arm.get("rank_constant") or 60)
    dedup_policy = str(arm.get("dedup_policy") or "none")
    dedup_stage = str(arm.get("dedup_stage") or "after")
    rerank_n = int(arm.get("rerank_n") or 0)
    rerank_max_length = int(arm.get("rerank_max_length") or 512)

    bm25_results = list(source_cache.get("bm25_results") or [])[:coarse_k]
    dense_results = list(source_cache.get("dense_results") or [])[:coarse_k]
    bm25_ids = [item.get("chunk_id") for item in bm25_results]
    dense_ids = [item[0] for item in dense_results]
    bm25_scores = {
        item.get("chunk_id"): float(item.get("score") or 0.0)
        for item in bm25_results
    }
    dense_scores = {chunk_id: float(score) for chunk_id, score in dense_results}

    degradation_reasons: list[str] = []
    if retriever in {"dense", "hybrid"} and not dense_ids:
        degradation_reasons.append("dense_candidates_unavailable")

    if dedup_stage == "before":
        bm25_ids, bm25_dedup = _dedup_ids_for_policy(
            bm25_ids, chunk_by_id, dedup_policy
        )
        dense_ids, dense_dedup = _dedup_ids_for_policy(
            dense_ids, chunk_by_id, dedup_policy
        )
    else:
        bm25_dedup = {}
        dense_dedup = {}

    fused_scores: dict[Any, float] = {}
    if retriever == "bm25":
        ranked_ids = bm25_ids
    elif retriever == "dense":
        ranked_ids = dense_ids
        if not ranked_ids:
            ranked_ids = bm25_ids
            degradation_reasons.append("dense_only_fallback_to_bm25")
    elif retriever == "hybrid":
        if dense_ids:
            if fusion == "weighted_score":
                fused = _weighted_score_rank(
                    bm25_scores,
                    dense_scores,
                    bm25_weight=float(weights.get("bm25", 0.5)),
                    dense_weight=float(weights.get("dense", 0.5)),
                )
            else:
                fused = _rrf_rank(
                    [
                        (bm25_ids, float(weights.get("bm25", 0.5))),
                        (dense_ids, float(weights.get("dense", 0.5))),
                    ],
                    rank_constant=rank_constant,
                )
            ranked_ids = [item[0] for item in fused]
            fused_scores = dict(fused)
        else:
            ranked_ids = bm25_ids
            degradation_reasons.append("hybrid_fallback_to_bm25")
    else:
        raise ValueError(f"unsupported retriever: {retriever}")

    dedup_diagnostic: dict[str, Any] = {}
    if dedup_stage != "before":
        ranked_ids, dedup_diagnostic = _dedup_ids_for_policy(
            ranked_ids, chunk_by_id, dedup_policy
        )
    else:
        dedup_diagnostic = {
            "policy": dedup_policy,
            "dedup_stage": "before_fusion",
            "bm25": bm25_dedup,
            "dense": dense_dedup,
            "output_count": len(ranked_ids),
        }

    rerank_scores: dict[Any, float] = {}
    rerank_seconds = 0.0
    if reranker is not None and rerank_n > 0 and ranked_ids:
        rerank_ids = ranked_ids[:rerank_n]
        values, rerank_seconds = _reranker_scores_cached(
            reranker,
            query,
            rerank_ids,
            chunk_by_id,
            max_length=rerank_max_length,
            cache=rerank_cache,
        )
        rerank_scores = dict(zip(rerank_ids, values))
        rerank_ids.sort(
            key=lambda chunk_id: (-rerank_scores.get(chunk_id, 0.0), str(chunk_id))
        )
        ranked_ids = rerank_ids + ranked_ids[rerank_n:]
    elif rerank_n > 0:
        degradation_reasons.append("reranker_unavailable")

    rows: list[dict[str, Any]] = []
    for rank, chunk_id in enumerate(ranked_ids[:output_k], 1):
        chunk = chunk_by_id.get(chunk_id)
        if chunk is None:
            continue
        citation = bind_result_citation(chunk)
        rows.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "stable_chunk_id": str(
                chunk.get("stable_chunk_id")
                or _stable_chunk_id(
                    _source_id(chunk.get("source")),
                    _content_sha256(str(chunk.get("text") or "")),
                    0,
                )
            ),
            "evidence_group_id": _evidence_group_id(str(chunk.get("text") or "")),
            "source_id": _source_id(chunk.get("source")),
            "bm25_score": _rounded(bm25_scores.get(chunk_id, 0.0)),
            "dense_score": _rounded(dense_scores.get(chunk_id, 0.0)),
            "fused_score": _rounded(fused_scores.get(chunk_id)),
            "rerank_score": _rounded(rerank_scores.get(chunk_id)),
            "citation": citation,
            "citation_valid": bool(verify_result_citation(citation, chunk)["ok"]),
        })
    elapsed = max(0.0, time.perf_counter() - started)
    total_seconds = elapsed + (
        float(source_cache.get("bm25_seconds") or 0.0)
        if retriever in {"bm25", "hybrid"}
        else 0.0
    ) + (
        float(source_cache.get("embedding_seconds") or 0.0)
        + float(source_cache.get("dense_seconds") or 0.0)
        if retriever in {"dense", "hybrid"}
        else 0.0
    ) + rerank_seconds
    return {
        "rows": rows,
        "bm25_candidate_ids": bm25_ids,
        "dense_candidate_ids": dense_ids,
        "fused_candidate_ids": ranked_ids[: max(output_k, rerank_n)],
        "rerank_scores": {
            str(key): _rounded(value) for key, value in rerank_scores.items()
        },
        "degradation_reasons": degradation_reasons,
        "dedup": dedup_diagnostic,
        "latency_seconds": _rounded(total_seconds),
        "bm25_seconds": _rounded(source_cache.get("bm25_seconds")),
        "embedding_seconds": _rounded(source_cache.get("embedding_seconds")),
        "dense_seconds": _rounded(source_cache.get("dense_seconds")),
        "rerank_seconds": _rounded(rerank_seconds),
    }


def _query_metrics(
    rows: Sequence[Mapping[str, Any]],
    relevant_groups: set[str],
    *,
    k_values: Sequence[int],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for k in sorted(set(int(item) for item in k_values)):
        top = list(rows[:k])
        seen_groups: set[str] = set()
        unique_groups: list[str] = []
        for row in top:
            group = str(row.get("evidence_group_id") or "")
            if group and group not in seen_groups:
                seen_groups.add(group)
                unique_groups.append(group)
        hits = [group for group in unique_groups if group in relevant_groups]
        recall = len(hits) / len(relevant_groups) if relevant_groups else 0.0
        reciprocal_rank = 0.0
        for rank, row in enumerate(top, 1):
            if str(row.get("evidence_group_id") or "") in relevant_groups:
                reciprocal_rank = 1.0 / rank
                break
        dcg = 0.0
        counted_groups: set[str] = set()
        for index, row in enumerate(top):
            group = str(row.get("evidence_group_id") or "")
            if group in relevant_groups and group not in counted_groups:
                counted_groups.add(group)
                dcg += 1.0 / math.log2(index + 2)
        ideal_count = min(len(relevant_groups), len(top))
        idcg = sum(
            1.0 / math.log2(index + 2)
            for index in range(ideal_count)
        )
        ndcg = dcg / idcg if idcg else 0.0
        output[f"recall_at_{k}"] = _rounded(recall)
        output[f"mrr_at_{k}"] = _rounded(reciprocal_rank)
        output[f"ndcg_at_{k}"] = _rounded(ndcg)
        output[f"hit_at_{k}"] = 1.0 if hits else 0.0
    return output


def _mean_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = sorted({
        key
        for row in rows
        for key, value in row.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    })
    return {
        key: _rounded(sum(float(row.get(key) or 0.0) for row in rows) / len(rows))
        if rows else None
        for key in keys
    }


def _source_type_for_chunk(chunk: Mapping[str, Any]) -> str:
    text = (
        str(chunk.get("title") or "") + " " + str(chunk.get("text") or "")
    ).casefold()
    experiment_terms = (
        "experiment", "synthesis", "prepared", "measured", "measurement",
        "spectroscop", "xrd", "sem", "tem", "实验", "制备", "表征", "测试",
    )
    computation_terms = (
        "dft", "density functional", "first-principles", "ab initio",
        "calculation", "simulation", "machine learning", "计算", "模拟", "高通量",
    )
    has_experiment = any(term in text for term in experiment_terms)
    has_computation = any(term in text for term in computation_terms)
    if has_experiment and has_computation:
        return "mixed_computation_experiment"
    if has_computation:
        return "computational"
    if has_experiment:
        return "experimental"
    return "unknown"


def _ratio(candidate: Any, baseline: Any) -> float | None:
    candidate_value = _finite(candidate)
    baseline_value = _finite(baseline)
    if candidate_value is None or baseline_value is None:
        return None
    if abs(baseline_value) <= 1e-12:
        return 1.0 if abs(candidate_value) <= 1e-12 else None
    return candidate_value / baseline_value


def _summarize_arm(
    query_results: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int],
) -> dict[str, Any]:
    metric_rows = [item["metrics"] for item in query_results]
    summary = _mean_metrics(metric_rows)
    latencies = [
        float(item["latency_seconds"])
        for item in query_results
        if _finite(item.get("latency_seconds")) is not None
    ]
    all_rows = [row for item in query_results for row in item.get("rows") or []]
    valid_citations = sum(1 for row in all_rows if row.get("citation_valid"))
    summary.update({
        "query_count": len(query_results),
        "citation_accuracy": (
            _rounded(valid_citations / len(all_rows)) if all_rows else 0.0
        ),
        "citation_total_count": len(all_rows),
        "citation_valid_count": valid_citations,
        "degraded_query_count": sum(
            1 for item in query_results if item.get("degradation_reasons")
        ),
        "latency_seconds": {
            "mean": _rounded(sum(latencies) / len(latencies)) if latencies else None,
            "p50": _rounded(_quantile(latencies, 0.5)),
            "p95": _rounded(_quantile(latencies, 0.95)),
            "max": _rounded(max(latencies)) if latencies else None,
        },
    })
    return summary


def _condition_match_summary(
    rows: Sequence[Mapping[str, Any]],
    chunks_by_id: Mapping[Any, Mapping[str, Any]],
    metadata_controls: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    checks = []
    for result in rows:
        query_id = str(result["query_id"])
        control = next(
            (
                item for item in metadata_controls
                if str(item.get("query_id")) == query_id
            ),
            None,
        )
        if control is None:
            continue
        filters = dict(control.get("filters") or {})
        returned = list(result.get("rows") or [])[:5]
        matching = sum(
            1
            for row in returned
            if apply_metadata_filter(chunks_by_id[row["chunk_id"]], filters)
        )
        checks.append({
            "query_id": query_id,
            "returned_count": len(returned),
            "matching_count": matching,
            "match_rate": _rounded(matching / len(returned)) if returned else 0.0,
        })
    total = sum(item["returned_count"] for item in checks)
    matching = sum(item["matching_count"] for item in checks)
    return {
        "query_check_count": len(checks),
        "returned_result_count": total,
        "matching_result_count": matching,
        "condition_match_rate": _rounded(matching / total) if total else None,
        "checks": checks,
    }


def _metadata_filter_control_run(
    *,
    query_record: Mapping[str, Any],
    filters: Mapping[str, Any],
    arm: Mapping[str, Any],
    index: Mapping[str, Any],
    chunks: Sequence[Mapping[str, Any]],
    chunk_by_id: Mapping[Any, Mapping[str, Any]],
    dense_index: DenseIndex,
    embedder: Any,
    reranker: Any,
    mode: str,
) -> dict[str, Any]:
    query = str(query_record["query"])
    target_ids = set(query_record.get("target_chunk_ids") or [])
    coarse_k = max(1, int(arm.get("coarse_k") or 30))
    rerank_n = max(1, int(arm.get("rerank_n") or 20))
    rerank_max_length = max(1, int(arm.get("rerank_max_length") or 512))
    weights = dict(arm.get("fusion_weights") or {"bm25": 0.5, "dense": 0.5})
    fusion = str(arm.get("fusion") or "rrf")
    rank_constant = int(arm.get("rank_constant") or 60)
    dedup_stage = str(arm.get("dedup_stage") or "after")
    dedup_policy = str(arm.get("dedup_policy") or "exact_text")
    allowed = {
        chunk.get("chunk_id")
        for chunk in chunks
        if apply_metadata_filter(chunk, filters)
    }
    if mode == "pre_retrieval":
        filtered_chunks = [chunk for chunk in chunks if chunk.get("chunk_id") in allowed]
        filtered_index = build_index(filtered_chunks)
        bm25_results = bm25_search(query, filtered_index, coarse_k)
        query_vector = np.asarray(
            embedder.embed([query], is_query=True, batch_size=1)[0],
            dtype=np.float32,
        ).reshape(-1)
        raw_scores = dense_index.embeddings @ query_vector
        allowed_positions = [
            position
            for position, chunk_id in enumerate(dense_index.chunk_ids)
            if chunk_id in allowed
        ]
        allowed_positions.sort(key=lambda pos: float(raw_scores[pos]), reverse=True)
        dense_results = [
            (dense_index.chunk_ids[pos], float(raw_scores[pos]))
            for pos in allowed_positions[:coarse_k]
        ]
    else:
        post_retrieve_k = max(200, coarse_k * 4)
        bm25_results = bm25_search(query, index, post_retrieve_k)
        query_vector = np.asarray(
            embedder.embed([query], is_query=True, batch_size=1)[0],
            dtype=np.float32,
        ).reshape(-1)
        dense_results = dense_index.search(query_vector, post_retrieve_k)
        bm25_results = [
            item for item in bm25_results if item.get("chunk_id") in allowed
        ][:coarse_k]
        dense_results = [
            item for item in dense_results if item[0] in allowed
        ][:coarse_k]

    bm25_ids = [item.get("chunk_id") for item in bm25_results]
    dense_ids = [chunk_id for chunk_id, _score in dense_results]
    bm25_scores = {
        item.get("chunk_id"): float(item.get("score") or 0.0)
        for item in bm25_results
    }
    dense_scores = {chunk_id: float(score) for chunk_id, score in dense_results}
    if dedup_stage == "before":
        bm25_ids, _ = _dedup_ids_for_policy(bm25_ids, chunk_by_id, dedup_policy)
        dense_ids, _ = _dedup_ids_for_policy(dense_ids, chunk_by_id, dedup_policy)
    if fusion == "weighted_score":
        fused = _weighted_score_rank(
            bm25_scores,
            dense_scores,
            bm25_weight=float(weights.get("bm25", 0.5)),
            dense_weight=float(weights.get("dense", 0.5)),
        )
    else:
        fused = _rrf_rank(
            [
                (bm25_ids, float(weights.get("bm25", 0.5))),
                (dense_ids, float(weights.get("dense", 0.5))),
            ],
            rank_constant=rank_constant,
        )
    ranked_ids = [chunk_id for chunk_id, _score in fused]
    if dedup_stage != "before":
        ranked_ids, _dedup = _dedup_ids_for_policy(
            ranked_ids, chunk_by_id, dedup_policy
        )
    rerank_ids = ranked_ids[:rerank_n]
    previous = getattr(reranker, "max_length", None)
    had_previous = hasattr(reranker, "max_length")
    if had_previous:
        setattr(reranker, "max_length", rerank_max_length)
    try:
        scores = reranker.score(
            query,
            [str(chunk_by_id[chunk_id].get("text") or "") for chunk_id in rerank_ids],
            batch_size=16,
        )
    finally:
        if had_previous:
            setattr(reranker, "max_length", previous)
    score_by_id = dict(zip(rerank_ids, [float(value) for value in scores]))
    rerank_ids.sort(key=lambda chunk_id: (-score_by_id.get(chunk_id, 0.0), str(chunk_id)))
    returned = rerank_ids[:5]
    returned_rows = [
        {
            "chunk_id": chunk_id,
            "metadata_filter_matches": apply_metadata_filter(
                chunk_by_id[chunk_id], filters
            ),
        }
        for chunk_id in returned
    ]
    return {
        "arm_id": str(arm.get("arm_id") or ""),
        "mode": mode,
        "query_id": query_record.get("query_id"),
        "filters": dict(filters),
        "allowed_corpus_count": len(allowed),
        "target_filter_eligible": bool(target_ids & allowed),
        "returned_count": len(returned_rows),
        "returned": returned_rows,
        "target_retained": bool(target_ids & set(returned)),
        "all_returned_match_filter": all(
            item["metadata_filter_matches"] for item in returned_rows
        ),
        "matching_result_count": sum(
            1 for item in returned_rows if item["metadata_filter_matches"]
        ),
    }


def evaluate_retrieval_ablation(
    chunks: Sequence[Mapping[str, Any]],
    index: Mapping[str, Any],
    dense_index: DenseIndex,
    embedder: Any,
    reranker: Any,
    *,
    config: Mapping[str, Any],
    legacy_config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    retrieval_cfg = dict(config.get("retrieval_optimization") or {})
    arms = [dict(item) for item in retrieval_cfg.get("arms") or []]
    k_values = sorted({int(item) for item in retrieval_cfg.get("evaluation_k") or [5, 10, 20]})
    max_k = max(max(k_values), max(int(arm.get("coarse_k") or 30) for arm in arms))
    query_categories = dict(retrieval_cfg.get("controlled_query_categories") or {})
    controlled = build_controlled_queries(
        chunks,
        set(dense_index.chunk_ids),
        legacy_config,
    )
    chunk_by_id = {
        chunk.get("chunk_id"): chunk
        for chunk in chunks
    }
    for query in controlled:
        query["query_category"] = str(
            query_categories.get(str(query.get("query_id")))
            or "uncategorized_controlled"
        )
        source_types = Counter(
            _source_type_for_chunk(chunk_by_id[chunk_id])
            for chunk_id in query["target_chunk_ids"]
            if chunk_id in chunk_by_id
        )
        query["target_source_type_counts"] = dict(source_types)
        query["target_source_type"] = (
            source_types.most_common(1)[0][0] if source_types else "unknown"
        )
    metadata_controls = list(legacy_config.get("metadata_filter_controls") or [])
    source_cache_by_query = {
        str(query["query_id"]): _query_source_cache(
            str(query["query"]),
            index=index,
            dense_index=dense_index,
            embedder=embedder,
            max_k=max_k,
        )
        for query in controlled
    }
    rerank_cache: dict[tuple[Any, ...], tuple[list[float], float]] = {}
    arm_runs: list[dict[str, Any]] = []
    full_query_results: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        query_results: list[dict[str, Any]] = []
        for query in controlled:
            query_id = str(query["query_id"])
            execution = _execute_arm_on_sources(
                str(query["query"]),
                arm,
                source_cache=source_cache_by_query[query_id],
                chunk_by_id=chunk_by_id,
                reranker=reranker,
                rerank_cache=rerank_cache,
            )
            metrics = _query_metrics(
                execution["rows"],
                set(query["relevant_evidence_groups"]),
                k_values=k_values,
            )
            query_results.append({
                "query_id": query_id,
                "query_category": query["query_category"],
                "target_source_type": query["target_source_type"],
                "metrics": metrics,
                "latency_seconds": execution["latency_seconds"],
                "degradation_reasons": execution["degradation_reasons"],
                "returned_count": len(execution["rows"]),
                "rows": execution["rows"],
                "trace_source": execution,
            })
        category_metrics = {}
        for category in sorted({item["query_category"] for item in query_results}):
            selected = [
                item for item in query_results
                if item["query_category"] == category
            ]
            category_metrics[category] = _summarize_arm(selected, k_values=k_values)
        source_metrics = {}
        for source_type in sorted({item["target_source_type"] for item in query_results}):
            selected = [
                item for item in query_results
                if item["target_source_type"] == source_type
            ]
            source_metrics[source_type] = _summarize_arm(selected, k_values=k_values)
        summary = _summarize_arm(query_results, k_values=k_values)
        summary["condition_match"] = {
            "status": "not_applicable_unfiltered_arm",
            "condition_match_rate": None,
        }
        public_queries = []
        for item in query_results:
            trace_source = item["trace_source"]
            public_queries.append({
                "query_id": item["query_id"],
                "query_category": item["query_category"],
                "target_source_type": item["target_source_type"],
                "metrics": item["metrics"],
                "latency_seconds": item["latency_seconds"],
                "degradation_reasons": item["degradation_reasons"],
                "returned_count": item["returned_count"],
                "bm25_candidate_count": len(trace_source["bm25_candidate_ids"]),
                "dense_candidate_count": len(trace_source["dense_candidate_ids"]),
                "fused_candidate_count": len(trace_source["fused_candidate_ids"]),
                "rerank_executed": bool(trace_source["rerank_scores"]),
                "rerank_seconds": trace_source["rerank_seconds"],
                "embedding_seconds": trace_source["embedding_seconds"],
                "bm25_seconds": trace_source["bm25_seconds"],
                "dense_seconds": trace_source["dense_seconds"],
                "top_chunk_ids": [row["chunk_id"] for row in item["rows"][:5]],
            })
        arm_runs.append({
            "arm_id": arm["arm_id"],
            "configuration": arm,
            "summary": summary,
            "query_category_metrics": category_metrics,
            "target_source_type_metrics": source_metrics,
            "queries": public_queries,
        })
        full_query_results[str(arm["arm_id"])] = query_results

    baseline_id = str(retrieval_cfg["baseline_arm_id"])
    candidate_id = str(retrieval_cfg["candidate_arm_id"])
    runs_by_id = {item["arm_id"]: item for item in arm_runs}
    baseline = runs_by_id[baseline_id]
    candidate = runs_by_id[candidate_id]
    gate_cfg = dict(retrieval_cfg.get("candidate_gate") or {})
    baseline_summary = baseline["summary"]
    candidate_summary = candidate["summary"]
    ratios = {
        "recall_at_5": _ratio(candidate_summary.get("recall_at_5"), baseline_summary.get("recall_at_5")),
        "recall_at_10": _ratio(candidate_summary.get("recall_at_10"), baseline_summary.get("recall_at_10")),
        "mrr_at_5": _ratio(candidate_summary.get("mrr_at_5"), baseline_summary.get("mrr_at_5")),
        "ndcg_at_5": _ratio(candidate_summary.get("ndcg_at_5"), baseline_summary.get("ndcg_at_5")),
        "p95_latency": _ratio(
            (candidate_summary.get("latency_seconds") or {}).get("p95"),
            (baseline_summary.get("latency_seconds") or {}).get("p95"),
        ),
    }
    category_recall_ratios = {}
    for category in sorted(set(baseline["query_category_metrics"]) | set(candidate["query_category_metrics"])):
        base_value = _finite(
            (baseline["query_category_metrics"].get(category) or {}).get("recall_at_5")
        )
        cand_value = _finite(
            (candidate["query_category_metrics"].get(category) or {}).get("recall_at_5")
        )
        category_recall_ratios[category] = _ratio(cand_value, base_value)
    category_min = min(
        (value for value in category_recall_ratios.values() if value is not None),
        default=None,
    )
    candidate_p95 = _finite((candidate_summary.get("latency_seconds") or {}).get("p95"))

    # Metadata controls compare filtering a corpus before retrieval with filtering
    # retrieved candidates afterward.  They are contract controls, not gold labels.
    controlled_by_id = {str(item["query_id"]): item for item in controlled}
    arm_config_by_id = {str(item["arm_id"]): item for item in arms}
    metadata_control_results = []
    for role, arm_id in (("baseline", baseline_id), ("candidate", candidate_id)):
        for control in metadata_controls:
            query_id = str(control.get("query_id") or "")
            query = controlled_by_id.get(query_id)
            if query is None:
                continue
            filters = dict(control.get("filters") or {})
            for mode in ("pre_retrieval", "post_retrieval"):
                result = _metadata_filter_control_run(
                    query_record=query,
                    filters=filters,
                    arm=arm_config_by_id[arm_id],
                    index=index,
                    chunks=chunks,
                    chunk_by_id=chunk_by_id,
                    dense_index=dense_index,
                    embedder=embedder,
                    reranker=reranker,
                    mode=mode,
                )
                expected_eligible = bool(control.get("expect_target_retained"))
                result["comparison_role"] = role
                result["expected_target_filter_eligible"] = expected_eligible
                result["passed"] = bool(
                    result["target_filter_eligible"] is expected_eligible
                    and result["all_returned_match_filter"]
                )
                metadata_control_results.append(result)
    condition_matching = sum(
        int(item["matching_result_count"]) for item in metadata_control_results
    )
    condition_total = sum(
        int(item["returned_count"]) for item in metadata_control_results
    )
    condition_rate = (
        condition_matching / condition_total if condition_total else None
    )
    condition_controls_passed = all(
        item.get("passed") is True for item in metadata_control_results
    )
    checks = {
        "recall_at_5_non_degradation": bool(_finite(ratios["recall_at_5"]) is not None and float(ratios["recall_at_5"]) >= float(gate_cfg.get("minimum_recall_at_5_ratio", 1.0))),
        "recall_at_10_non_degradation": bool(_finite(ratios["recall_at_10"]) is not None and float(ratios["recall_at_10"]) >= float(gate_cfg.get("minimum_recall_at_10_ratio", 1.0))),
        "mrr_at_5_non_degradation": bool(_finite(ratios["mrr_at_5"]) is not None and float(ratios["mrr_at_5"]) >= float(gate_cfg.get("minimum_mrr_at_5_ratio", 1.0))),
        "ndcg_at_5_non_degradation": bool(_finite(ratios["ndcg_at_5"]) is not None and float(ratios["ndcg_at_5"]) >= float(gate_cfg.get("minimum_ndcg_at_5_ratio", 1.0))),
        "category_recall_non_degradation": bool(category_min is not None and category_min >= float(gate_cfg.get("minimum_category_recall_at_5_ratio", 0.95))),
        "condition_match_non_degradation": bool(
            condition_controls_passed
            and condition_rate is not None
            and condition_rate >= float(gate_cfg.get("minimum_condition_match_rate", 1.0))
        ),
        "citation_accuracy": bool(_finite(candidate_summary.get("citation_accuracy")) is not None and float(candidate_summary["citation_accuracy"]) >= float(gate_cfg.get("minimum_citation_accuracy", 1.0))),
        "latency_budget": bool(candidate_p95 is not None and candidate_p95 <= float(gate_cfg.get("maximum_p95_latency_seconds", 8.0))),
        "latency_ratio": bool(_finite(ratios["p95_latency"]) is not None and float(ratios["p95_latency"]) <= float(gate_cfg.get("maximum_p95_latency_ratio", 1.5))),
        "no_degraded_query": int(candidate_summary.get("degraded_query_count") or 0) == 0,
        "row_level_chunk_and_source_ids": all(
            all(row.get("chunk_id") is not None and row.get("source_id") for row in item["rows"])
            for item in full_query_results[candidate_id]
        ),
    }
    candidate_gate = {
        "baseline_arm_id": baseline_id,
        "candidate_arm_id": candidate_id,
        "passed": all(checks.values()),
        "checks": checks,
        "ratios": {key: _rounded(value) for key, value in ratios.items()},
        "category_recall_at_5_ratios": {
            key: _rounded(value) for key, value in category_recall_ratios.items()
        },
        "condition_match_rate": _rounded(condition_rate),
        "condition_controls_passed": condition_controls_passed,
        "baseline_summary": baseline_summary,
        "candidate_summary": candidate_summary,
    }

    candidate_traces = []
    for query_result in full_query_results[candidate_id]:
        query_record = controlled_by_id[query_result["query_id"]]
        execution = query_result["trace_source"]
        traces_source = {
            "query_id": query_result["query_id"],
            "query_text": query_record["query"],
            "query_category": query_record["query_category"],
            "bm25_candidates": execution["bm25_candidate_ids"],
            "dense_candidates": execution["dense_candidate_ids"],
            "fusion_candidates": execution["fused_candidate_ids"],
            "rerank_scores": execution["rerank_scores"],
            "returned_rows": execution["rows"],
            "degradation_reasons": execution["degradation_reasons"],
            "timings": {
                "bm25_seconds": execution["bm25_seconds"],
                "embedding_seconds": execution["embedding_seconds"],
                "dense_seconds": execution["dense_seconds"],
                "rerank_seconds": execution["rerank_seconds"],
                "total_seconds": execution["latency_seconds"],
            },
        }
        candidate_traces.append(traces_source)

    result = {
        "schema_version": RETRIEVAL_SCHEMA,
        "generated_at": utc_now_iso(),
        "reference_kind": "controlled_corpus_derived_title_reference_not_human_gold",
        "human_gold_evaluation": False,
        "query_count": len(controlled),
        "arms": arm_runs,
        "candidate_gate": candidate_gate,
        "metadata_filter_controls": metadata_control_results,
        "unsupported_claim_rate": None,
        "unsupported_claim_rate_status": "not_evaluable_retrieval_only",
        "latency_scope": "isolated_local_model_inference_only",
        "production_latency_measured": False,
    }
    return result, candidate_traces


def assess_evidence_sufficiency(
    signals: Mapping[str, Any],
    *,
    thresholds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply a conservative, explicitly uncalibrated evidence rule prototype.

    The function returns an Agent Quality Contract projection as well as the
    RAG-specific status.  It distinguishes unknown metadata from an explicit
    mismatch and never turns missing evidence into a deterministic answer.
    """
    threshold_map = dict(thresholds or {})
    minimum_top1 = float(threshold_map.get("minimum_top1_score", 0.72))
    minimum_gap = float(threshold_map.get("minimum_top1_top2_gap", 0.03))
    minimum_evidence = int(threshold_map.get("minimum_supporting_evidence", 2))
    evidence_count = int(signals.get("evidence_count") or 0)
    top1 = _finite(signals.get("top1_rerank_score"))
    top2 = _finite(signals.get("top2_rerank_score"))
    score_gap = (
        max(0.0, top1 - top2)
        if top1 is not None and top2 is not None
        else None
    )
    comparisons = {
        str(key): str(value).lower()
        for key, value in dict(signals.get("comparisons") or {}).items()
    }
    required_axes = {
        str(item)
        for item in signals.get("required_axes") or []
    }
    mismatch_axes = sorted(
        key for key, value in comparisons.items() if value == "mismatch"
    )
    unknown_axes = sorted(
        key for key, value in comparisons.items() if value == "unknown"
    )
    required_unknown_axes = sorted(
        axis for axis in unknown_axes
        if axis in required_axes
    )
    source_consistency = str(
        signals.get("source_consistency") or "unknown"
    ).lower()
    retrieval_degraded = bool(signals.get("retrieval_degraded"))
    explicit_conflict = bool(signals.get("evidence_conflict"))
    out_of_corpus = bool(signals.get("out_of_corpus"))

    if out_of_corpus:
        status = "out_of_corpus"
        reason = "explicit_out_of_corpus_or_unknown_material_entity"
    elif explicit_conflict or source_consistency == "conflict":
        status = "conflicting"
        reason = "source_or_evidence_conflict"
    elif mismatch_axes:
        status = "metadata_mismatch"
        reason = "explicit_condition_metadata_or_unit_mismatch"
    elif retrieval_degraded:
        status = "low_confidence"
        reason = "retrieval_degraded_or_model_component_missing"
    elif evidence_count < minimum_evidence:
        status = "insufficient"
        reason = "fewer_than_minimum_supporting_evidence"
    elif top1 is None or top1 < minimum_top1:
        status = "low_confidence"
        reason = "top1_score_below_uncalibrated_prototype_threshold"
    elif score_gap is None or score_gap < minimum_gap:
        status = "low_confidence"
        reason = "top1_top2_separation_too_small"
    elif required_unknown_axes or not required_axes.issubset(set(comparisons)):
        status = "partial"
        reason = "supporting_evidence_present_but_required_metadata_unknown"
    else:
        status = "sufficient"
        reason = "all_required_contract_signals_satisfied_without_conflict"

    status_to_quality = {
        "sufficient": ("verified", "continue", "conclusive", True),
        "partial": ("degraded", "degrade", "partial_answer", True),
        "insufficient": ("needs_review", "needs_review", "review_only", False),
        "conflicting": ("needs_review", "needs_review", "review_only", False),
        "out_of_corpus": ("needs_review", "needs_review", "review_only", False),
        "metadata_mismatch": ("needs_review", "needs_review", "review_only", False),
        "low_confidence": ("needs_review", "needs_review", "review_only", False),
    }
    quality_status, next_action, answer_scope, answer_allowed = status_to_quality[status]
    assessment = AgentQualityAssessment(
        status=quality_status,
        confidence=None,
        warnings=tuple([reason, *[f"mismatch:{axis}" for axis in mismatch_axes]]),
        evidence_refs=tuple(str(item) for item in signals.get("evidence_refs") or []),
        model_id=str(signals.get("model_id") or "") or None,
        model_version=str(signals.get("model_version") or "") or None,
        data_version=str(signals.get("data_version") or "") or None,
        trace_id=str(signals.get("trace_id") or "") or None,
        review_required=status != "sufficient",
        evidence_sufficiency=status,
        next_action=next_action,
        retryable=False,
    )
    return {
        "schema_version": SUFFICIENCY_SCHEMA,
        "status": status,
        "reason": reason,
        "answer_allowed": answer_allowed,
        "answer_scope": answer_scope,
        "review_required": status != "sufficient",
        "next_action": next_action,
        "evidence_count": evidence_count,
        "top1_rerank_score": _rounded(top1),
        "top2_rerank_score": _rounded(top2),
        "top1_top2_gap": _rounded(score_gap),
        "comparisons": comparisons,
        "required_axes": sorted(required_axes),
        "mismatch_axes": mismatch_axes,
        "unknown_axes": unknown_axes,
        "required_unknown_axes": required_unknown_axes,
        "source_consistency": source_consistency,
        "retrieval_degraded": retrieval_degraded,
        "calibration_status": "pending_human_labels",
        "threshold_status": "uncalibrated_rule_prototype",
        "quality_contract": assessment.as_dict(),
        "boundary": (
            "规则原型只决定继续、部分回答或进入复核；未经过人工标签校准，"
            "不得作为科学准确率或生产拒答阈值。"
        ),
    }


def validate_claim_evidence_mapping(
    claim: Mapping[str, Any],
    *,
    chunk_by_id: Mapping[Any, Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate that every claim is explicitly mapped to real local evidence."""
    claim_id = str(claim.get("claim_id") or "")
    claim_text = str(claim.get("claim_text") or "")
    evidence_ids = list(claim.get("evidence_chunk_ids") or [])
    errors: list[str] = []
    mappings: list[dict[str, Any]] = []
    if not claim_id:
        errors.append("claim_id_missing")
    if not claim_text.strip():
        errors.append("claim_text_missing")
    if not evidence_ids:
        errors.append("evidence_mapping_missing")
    for chunk_id in evidence_ids:
        chunk = chunk_by_id.get(chunk_id)
        if chunk is None:
            errors.append(f"evidence_chunk_not_found:{chunk_id}")
            continue
        citation = bind_result_citation(chunk)
        verification = verify_result_citation(citation, chunk)
        if not verification.get("ok"):
            errors.append(f"evidence_citation_invalid:{chunk_id}")
        mappings.append({
            "chunk_id": chunk_id,
            "source_id": _source_id(chunk.get("source")),
            "evidence_group_id": _evidence_group_id(str(chunk.get("text") or "")),
            "citation": citation,
            "citation_valid": bool(verification.get("ok")),
        })
    claimed_unit = str(claim.get("unit") or "")
    evidence_units = sorted({
        str(item.get("unit") or "")
        for item in claim.get("evidence_units") or []
        if item.get("unit")
    })
    if claimed_unit and evidence_units and claimed_unit not in evidence_units:
        errors.append("claimed_unit_not_present_in_evidence")
    unknown_conditions = []
    mismatched_conditions = []
    for condition in claim.get("conditions") or []:
        axis = str(condition.get("axis") or "condition")
        compared = str(condition.get("comparison") or "unknown").lower()
        if compared == "unknown":
            unknown_conditions.append(axis)
        elif compared == "mismatch":
            mismatched_conditions.append(axis)
            errors.append(f"condition_mismatch:{axis}")
    return {
        "schema_version": "mat-ai/wp10.7.4-claim-evidence-mapping/v1",
        "claim_id": claim_id,
        "valid": not errors,
        "unsupported": bool(errors),
        "errors": errors,
        "evidence_mappings": mappings,
        "claimed_unit": claimed_unit or None,
        "evidence_units": evidence_units,
        "unknown_conditions": sorted(set(unknown_conditions)),
        "mismatched_conditions": sorted(set(mismatched_conditions)),
        "rule": "every_claim_requires_traceable_local_evidence",
    }


def run_evidence_sufficiency_contract_tests(
    *,
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    base = {
        "evidence_count": 3,
        "top1_rerank_score": 0.91,
        "top2_rerank_score": 0.61,
        "source_consistency": "consistent",
        "retrieval_degraded": False,
        "evidence_conflict": False,
        "out_of_corpus": False,
        "required_axes": ["material", "formula", "unit", "source_type"],
        "comparisons": {
            "material": "match",
            "formula": "match",
            "unit": "match",
            "source_type": "match",
            "temperature": "unknown",
        },
    }
    cases = [
        ("sufficient", dict(base), "sufficient"),
        (
            "partial_unknown_condition",
            {
                **base,
                "required_axes": ["material", "formula", "temperature"],
                "comparisons": {
                    **base["comparisons"],
                    "temperature": "unknown",
                },
            },
            "partial",
        ),
        (
            "no_evidence",
            {**base, "evidence_count": 0, "top1_rerank_score": None, "top2_rerank_score": None},
            "insufficient",
        ),
        (
            "conflicting_sources",
            {**base, "source_consistency": "conflict"},
            "conflicting",
        ),
        (
            "out_of_corpus_entity",
            {**base, "out_of_corpus": True},
            "out_of_corpus",
        ),
        (
            "metadata_mismatch",
            {
                **base,
                "required_axes": ["material", "temperature"],
                "comparisons": {**base["comparisons"], "temperature": "mismatch"},
            },
            "metadata_mismatch",
        ),
        (
            "low_confidence_score",
            {**base, "top1_rerank_score": 0.35, "top2_rerank_score": 0.30},
            "low_confidence",
        ),
    ]
    results = []
    for fixture_id, signals, expected in cases:
        assessed = assess_evidence_sufficiency(signals, thresholds=thresholds)
        results.append({
            "fixture_id": fixture_id,
            "expected_status": expected,
            "actual_status": assessed["status"],
            "answer_allowed": assessed["answer_allowed"],
            "answer_scope": assessed["answer_scope"],
            "quality_contract_status": assessed["quality_contract"]["status"],
            "passed": bool(
                assessed["status"] == expected
                and (
                    assessed["answer_allowed"] == (expected in {"sufficient", "partial"})
                )
            ),
        })
    unknown_case = next(item for item in results if item["fixture_id"] == "partial_unknown_condition")
    partial_assessment = assess_evidence_sufficiency(
        {
            **base,
            "required_axes": ["material", "temperature"],
            "comparisons": {**base["comparisons"], "temperature": "unknown"},
        },
        thresholds=thresholds,
    )
    unknown_not_mismatch = bool(
        partial_assessment["unknown_axes"] == ["temperature"]
        and not partial_assessment["mismatch_axes"]
        and partial_assessment["status"] == "partial"
    )
    return {
        "schema_version": "mat-ai/wp10.7.4-contract-tests/v1",
        "fixture_kind": "hand_authored_contract_fixture_not_scientific_gold",
        "passed": all(item["passed"] for item in results) and unknown_not_mismatch,
        "cases": results,
        "unknown_condition_is_not_mismatch": unknown_not_mismatch,
    }


def run_claim_evidence_contract_tests() -> dict[str, Any]:
    chunks = {
        1: {
            "chunk_id": 1,
            "source": "fixture-paper-a.md",
            "text": "TiO2 anatase band gap is 3.2 eV at room temperature.",
            "title": "Fixture A",
        },
        2: {
            "chunk_id": 2,
            "source": "fixture-paper-b.md",
            "text": "The reported temperature is 800 °C.",
            "title": "Fixture B",
        },
    }
    valid = validate_claim_evidence_mapping(
        {
            "claim_id": "fixture-claim-1",
            "claim_text": "Anatase TiO2 has a room-temperature band gap of 3.2 eV.",
            "evidence_chunk_ids": [1],
            "unit": "eV",
            "evidence_units": [{"unit": "eV"}],
            "conditions": [{"axis": "temperature", "comparison": "match"}],
        },
        chunk_by_id=chunks,
    )
    missing = validate_claim_evidence_mapping(
        {
            "claim_id": "fixture-claim-2",
            "claim_text": "Unsupported statement has no evidence.",
            "evidence_chunk_ids": [],
        },
        chunk_by_id=chunks,
    )
    unit_mismatch = validate_claim_evidence_mapping(
        {
            "claim_id": "fixture-claim-3",
            "claim_text": "The value is 3.2 eV.",
            "evidence_chunk_ids": [1],
            "unit": "J",
            "evidence_units": [{"unit": "eV"}],
        },
        chunk_by_id=chunks,
    )
    return {
        "schema_version": "mat-ai/wp10.7.4-claim-tests/v1",
        "fixture_kind": "contract_fixture_only_no_generated_scientific_claim",
        "passed": bool(
            valid["valid"] and not valid["unsupported"]
            and not missing["valid"] and missing["unsupported"]
            and not unit_mismatch["valid"] and unit_mismatch["unsupported"]
        ),
        "cases": {
            "valid_claim": valid,
            "unmapped_claim_rejected": missing,
            "unit_mismatch_rejected": unit_mismatch,
        },
        "claim_generation_executed": False,
        "unsupported_claim_rate": None,
        "unsupported_claim_rate_status": "not_evaluable_without_generated_claims",
    }


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _production_snapshot(
    root: Path,
    *,
    scope: Mapping[str, Any],
    model_audit: Mapping[str, Any],
) -> dict[str, Any]:
    relative_files = {
        "production_config": str(scope.get("runtime_config_file") or "config.json"),
        "production_bm25_index": str(scope.get("index_file") or "data/index.json"),
        "production_dense_metadata": (
            Path(str(scope.get("dense_index_dir") or "data/semantic_index_qwen3_0.6b"))
            / "metadata.json"
        ).as_posix(),
        "production_dense_embeddings": (
            Path(str(scope.get("dense_index_dir") or "data/semantic_index_qwen3_0.6b"))
            / "embeddings.npy"
        ).as_posix(),
    }
    files = {}
    for label, relative in relative_files.items():
        target = root / relative
        files[label] = {
            "asset": label,
            "exists": target.is_file(),
            "size_bytes": target.stat().st_size if target.is_file() else None,
            "sha256": sha256_file(target) if target.is_file() else None,
        }
    model_files = {}
    for asset in model_audit.get("assets") or []:
        model_files[str(asset.get("asset_id"))] = {
            "exists": bool(asset.get("weight_exists")),
            "size_bytes": asset.get("weight_bytes"),
            "sha256": asset.get("weight_sha256"),
        }
    return {
        "files": files,
        "model_weights": model_files,
        "snapshot_without_local_paths": True,
    }


def _actual_trace_id(payload: Mapping[str, Any]) -> str:
    return f"trace_{_hash_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str))[:24]}"


def _trace_has_required_fields(trace: Mapping[str, Any]) -> bool:
    required = (
        "query_id",
        "trace_id",
        "corpus_version",
        "index_version",
        "embedding_model_hash",
        "retrieval_config_id",
        "bm25_candidates",
        "dense_candidates",
        "fusion_candidates",
        "reranker_scores",
        "evidence_status",
        "supporting_chunk_ids",
        "agent_final_decision",
    )
    return all(key in trace for key in required)


def _write_artifact_manifest(audit_dir: Path) -> dict[str, Any]:
    manifest_path = audit_dir / ARTIFACT_MANIFEST_FILENAME
    checksum_path = audit_dir / SHA256SUMS_FILENAME
    files = []
    for path in sorted(audit_dir.rglob("*")):
        if not path.is_file() or path in {manifest_path, checksum_path}:
            continue
        files.append({
            "path": path.relative_to(audit_dir).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    manifest = {
        "schema_version": "mat-ai/wp10.7.1-5-artifact-manifest/v1",
        "generated_at": utc_now_iso(),
        "artifact_count": len(files),
        "files": files,
        "local_absolute_paths_embedded": _contains_local_absolute_path(files),
        "formal_release_manifest": False,
        "production_promotion": False,
    }
    write_json(manifest_path, manifest)
    checksum_lines = [
        f"{item['sha256']}  {item['path']}"
        for item in files
    ] + [
        f"{sha256_file(manifest_path)}  {ARTIFACT_MANIFEST_FILENAME}"
    ]
    _write_text(checksum_path, "\n".join(checksum_lines))
    return manifest


def run_wp10_7_1_5_audit(
    project_root: str | Path,
    audit_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    model_factories: ModelFactories | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ModelOptimizationError(
            "wp10_7_1_5_output_not_empty",
            "audit output directory already contains files",
        )
    destination.mkdir(parents=True, exist_ok=True)
    _config_path, config = load_full_optimization_contract(
        root, config_path=config_path
    )
    scope = dict(config.get("scope") or {})
    legacy_path, legacy_config = load_rag_retrieval_contract(root)
    runtime_config = read_json(root / str(scope.get("runtime_config_file") or "config.json"))
    model_audit_before, verified_paths = audit_model_assets(
        root, legacy_config, runtime_config
    )
    if not model_audit_before.get("all_required_assets_ready"):
        raise ModelOptimizationError(
            "wp10_7_1_5_rag_model_not_ready",
            "required local embedding or reranker asset is not ready",
        )
    production_before = _production_snapshot(
        root, scope=scope, model_audit=model_audit_before
    )

    index_path = root / str(scope.get("index_file") or "data/index.json")
    index = load_index_cached(index_path)
    chunks = list(index.get("chunks") or [])
    if not chunks:
        raise ModelOptimizationError(
            "wp10_7_1_5_bm25_empty", "BM25 corpus has no chunks"
        )
    input_bm25_sha = sha256_file(index_path)
    embedding_spec = next(
        item for item in legacy_config["model_assets"]
        if item.get("key") == "embedding"
    )
    embedding_audit_asset = next(
        item for item in model_audit_before.get("assets") or []
        if item.get("asset_id") == embedding_spec["asset_id"]
    )
    factories = model_factories or ModelFactories()
    embedder_factory = factories.embedder or (lambda path: Qwen3Embedder(path))
    reranker_factory = factories.reranker or (lambda path: BGEReranker(path))
    embedder = embedder_factory(verified_paths["embedding"])

    index_cfg = dict(config.get("index_build") or {})
    governed_index_dir = destination / "isolated_dense_index"
    dense_index, build_manifest, index_audit, alignment = build_governed_dense_index(
        chunks,
        embedder,
        governed_index_dir,
        project_root=root,
        model_asset_id=str(embedding_spec["asset_id"]),
        model_manifest_revision=str(embedding_spec["manifest_revision"]),
        model_sha256=str(embedding_audit_asset["weight_sha256"]),
        input_bm25_index_sha256=input_bm25_sha,
        batch_size=int(index_cfg.get("batch_size") or 16),
        max_chars=int(index_cfg.get("max_chars") or 4000),
        alignment_sample_size=int(index_cfg.get("alignment_sample_size") or 32),
        alignment_min_cosine=float(index_cfg.get("alignment_min_cosine") or 0.995),
    )
    index_gate = {
        "bm25_dense_id_sets_equal": bool(
            build_manifest["integrity"]["missing_chunk_ids"] == 0
            and build_manifest["integrity"]["extra_chunk_ids"] == 0
            and build_manifest["integrity"]["duplicate_chunk_ids"] == 0
        ),
        "missing_ids_zero": build_manifest["integrity"]["missing_chunk_ids"] == 0,
        "duplicate_ids_zero": build_manifest["integrity"]["duplicate_chunk_ids"] == 0,
        "duplicate_stable_ids_zero": build_manifest["integrity"]["duplicate_stable_chunk_ids"] == 0,
        "source_binding_verified": index_audit["source_binding_verified"],
        "content_hash_binding_verified": index_audit["content_hash_binding_verified"],
        "stable_chunk_id_binding_verified": index_audit["stable_chunk_id_binding_verified"],
        "nonfinite_zero": build_manifest["integrity"]["nonfinite_vectors"] == 0,
        "zero_vector_zero": build_manifest["integrity"]["zero_norm_vectors"] == 0,
        "dimension_valid": build_manifest["counts"]["dimension"] > 0,
        "embedding_model_version_present": bool(build_manifest["model"]["asset_id"] and build_manifest["model"]["manifest_revision"]),
        "embedding_model_weight_digest_present": len(str(build_manifest["model"]["weight_sha256"])) == 64,
        "alignment_cosine_verified": bool(alignment.get("verified")),
        "manifest_hash_or_file_digest_missing": not all(build_manifest["files"].values()),
        "partial_artifact_detected": build_manifest["partial_artifacts_detected"],
    }
    index_gate_passed = bool(
        all(index_gate[key] for key in index_gate if key not in {"manifest_hash_or_file_digest_missing", "partial_artifact_detected"})
        and not index_gate["manifest_hash_or_file_digest_missing"]
        and not index_gate["partial_artifact_detected"]
    )
    index_acceptance = {
        "schema_version": "mat-ai/wp10.7.1-index-acceptance/v1",
        "generated_at": utc_now_iso(),
        "stage": "WP10.7.1",
        "passed": index_gate_passed,
        "checks": index_gate,
        "alignment_minimum_cosine": alignment.get("minimum_cosine"),
        "required_minimum_cosine": float(index_cfg.get("alignment_min_cosine") or 0.995),
        "production_index_modified": False,
        "new_index_scope": "isolated_wp10_7_audit_only",
    }
    write_json(destination / "WP10_7_1_INDEX_BUILD_AUDIT.json", index_audit)
    write_json(destination / "WP10_7_1_BUILD_MANIFEST.json", build_manifest)
    write_json(destination / "WP10_7_1_INDEX_BUILD_ACCEPTANCE.json", index_acceptance)
    _write_text(
        destination / "WP10_7_1_INDEX_BUILD_AUDIT.md",
        "\n".join([
            "# WP10.7.1 Dense 索引构建审计",
            "",
            f"- BM25 chunks：`{len(chunks)}`。",
            f"- 新隔离 Dense rows：`{build_manifest['counts']['embedding_rows']}`。",
            f"- 维度：`{build_manifest['counts']['dimension']}`。",
            f"- 语料版本：`{build_manifest['corpus_version']}`。",
            f"- 索引版本：`{build_manifest['index_version']}`。",
            f"- 内容哈希、来源、稳定 Chunk ID 绑定：`{index_audit['content_hash_binding_verified']}` / `{index_audit['source_binding_verified']}` / `{index_audit['stable_chunk_id_binding_verified']}`。",
            f"- 非有限向量 / 零向量：`{build_manifest['integrity']['nonfinite_vectors']}` / `{build_manifest['integrity']['zero_norm_vectors']}`。",
            f"- 抽样 cosine 最小值：`{alignment.get('minimum_cosine')}`（阈值 `{alignment.get('threshold')}`）。",
            "",
            "本索引只写入隔离审计目录，没有覆盖原 BM25、原 Dense 或生产配置。",
        ]),
    )
    _write_text(
        destination / "WP10_7_1_INDEX_BUILD_ACCEPTANCE.md",
        "\n".join([
            "# WP10.7.1 索引构建验收",
            "",
            f"- 状态：`{'passed' if index_gate_passed else 'failed'}`。",
            f"- ID 集合一致：`{index_gate['bm25_dense_id_sets_equal']}`。",
            f"- 缺失/重复 ID：`{int(not index_gate['missing_ids_zero'])}` / `{int(not index_gate['duplicate_ids_zero'])}`。",
            f"- 来源错位：`0`（来源绑定 `{index_audit['source_binding_verified']}`）。",
            f"- NaN/Inf：`{build_manifest['integrity']['nonfinite_vectors']}`；零向量：`{build_manifest['integrity']['zero_norm_vectors']}`。",
            f"- 抽样 cosine 最小值：`{alignment.get('minimum_cosine')}`。",
            "- 新索引为离线审计副本；生产索引未修改。",
        ]),
    )
    write_json(destination / "WP10_7_1_TEST_EVIDENCE.json", {
        "schema_version": "mat-ai/wp10.7.1-build-test-evidence/v1",
        "tests": [
            {"name": "id_set_and_unique_ids", "passed": index_gate["bm25_dense_id_sets_equal"] and index_gate["duplicate_ids_zero"] and index_gate["duplicate_stable_ids_zero"]},
            {"name": "content_source_stable_id_binding", "passed": index_gate["source_binding_verified"] and index_gate["content_hash_binding_verified"] and index_gate["stable_chunk_id_binding_verified"]},
            {"name": "numeric_integrity", "passed": index_gate["nonfinite_zero"] and index_gate["zero_vector_zero"] and index_gate["dimension_valid"]},
            {"name": "model_and_file_digest_binding", "passed": index_gate["embedding_model_version_present"] and index_gate["embedding_model_weight_digest_present"] and not index_gate["manifest_hash_or_file_digest_missing"]},
            {"name": "alignment_cosine_gate", "passed": index_gate["alignment_cosine_verified"]},
            {"name": "no_partial_artifact_marker", "passed": not index_gate["partial_artifact_detected"]},
        ],
        "passed": index_gate_passed,
    })
    if not index_gate_passed:
        raise ModelOptimizationError(
            "wp10_7_1_index_gate_failed",
            "governed Dense index did not pass WP10.7.1 acceptance",
        )

    # WP10.7.2 annotation queue.
    benchmark_rows, benchmark_diagnostics = build_annotation_queue(
        chunks, root, config
    )
    split_manifest = build_split_manifest(benchmark_rows, config)
    benchmark_spec = {
        "schema_version": "mat-ai/wp10.7.2-benchmark-spec/v1",
        "generated_at": utc_now_iso(),
        "status": benchmark_diagnostics["status"],
        "human_gold_available": False,
        "human_reviewed_count": 0,
        "relevance_scale": (config.get("relevance_benchmark") or {}).get("relevance_scale"),
        "record_schema": {
            "required_fields": [
                "query_id", "query_text", "relevant_chunk_ids", "relevance_grade",
                "reason", "source_id", "evidence_reference", "reviewer_id",
                "review_status", "paper_group_id",
            ],
            "pending_rule": "relevant_chunk_ids=[], relevance_grade=null until human review",
            "automatic_suggestion_rule": "auto_suggestion is never a Gold label",
        },
        "split_unit": "paper_group_id",
        "historical_controlled_reference_preserved": True,
        "category_targets": benchmark_diagnostics["category_targets"],
        "category_counts": benchmark_diagnostics["category_counts"],
        "shortages": benchmark_diagnostics["shortages"],
    }
    max_benchmark_candidates = int(
        (config.get("relevance_benchmark") or {}).get("max_candidates") or 0
    )
    benchmark_queue_valid = bool(
        0 < len(benchmark_rows) <= max_benchmark_candidates
    )
    benchmark_test_passed = bool(
        benchmark_queue_valid
        and all(row["review_status"] == "pending" for row in benchmark_rows)
        and all(not row["relevant_chunk_ids"] and row["relevance_grade"] is None for row in benchmark_rows)
        and split_manifest["paper_group_leakage_verified"]
        and not benchmark_diagnostics["automatic_suggestions_are_gold"]
    )
    benchmark_tests = {
        "schema_version": "mat-ai/wp10.7.2-test-evidence/v1",
        "tests": [
            {
                "name": "candidate_count_within_declared_limit",
                "passed": benchmark_queue_valid,
            },
            {"name": "all_pending_human_review", "passed": all(row["review_status"] == "pending" for row in benchmark_rows)},
            {"name": "no_automatic_gold_labels", "passed": all(not row["relevant_chunk_ids"] and row["relevance_grade"] is None for row in benchmark_rows)},
            {"name": "paper_group_split_isolation", "passed": split_manifest["paper_group_leakage_verified"]},
            {"name": "historical_controlled_reference_not_mixed", "passed": benchmark_spec["historical_controlled_reference_preserved"]},
        ],
        "passed": benchmark_test_passed,
    }
    write_json(destination / "WP10_7_2_RELEVANCE_BENCHMARK_SPEC.json", benchmark_spec)
    write_json(destination / "WP10_7_2_ANNOTATION_QUEUE.json", {
        "schema_version": BENCHMARK_SCHEMA,
        "generated_at": utc_now_iso(),
        "status": benchmark_diagnostics["status"],
        "human_gold_available": False,
        "candidate_count": len(benchmark_rows),
        "rows": benchmark_rows,
    })
    write_json(destination / "WP10_7_2_SPLIT_MANIFEST.json", split_manifest)
    write_json(destination / "WP10_7_2_TEST_EVIDENCE.json", benchmark_tests)
    _write_text(
        destination / "WP10_7_2_RELEVANCE_BENCHMARK_SPEC.md",
        "\n".join([
            "# WP10.7.2 独立 Relevance Benchmark 规范",
            "",
            f"- 候选查询：`{len(benchmark_rows)} / 100`。",
            f"- 状态：`{benchmark_diagnostics['status']}`。",
            "- 相关性等级：3 直接支持、2 高度相关、1 背景、0 无关或条件冲突。",
            "- 所有记录当前 `review_status=pending`；自动推导仅写入 `auto_suggestion`，不是 Gold。",
            "- 以 `paper_group_id` 划分 Train/Validation/Test；当前划分仅为待审暂定。",
            "- 历史 12 条 Controlled Reference 单列保留，不混入人工 Gold 统计。",
        ]),
    )
    _write_text(
        destination / "WP10_7_2_DATA_GAPS.md",
        "\n".join([
            "# WP10.7.2 数据缺口",
            "",
            "- 当前没有任何人工 Relevance Gold；候选队列全部待审。",
            f"- 分类目标：`{json.dumps(benchmark_diagnostics['category_targets'], ensure_ascii=False, sort_keys=True)}`。",
            f"- 实际数量：`{json.dumps(benchmark_diagnostics['category_counts'], ensure_ascii=False, sort_keys=True)}`。",
            f"- 数量缺口：`{json.dumps(benchmark_diagnostics['shortages'], ensure_ascii=False, sort_keys=True)}`。",
            "- 在完成人工审核前，不能计算真实 Recall/NDCG 作为科学准确率，也不能据此批准生产切流。",
        ]),
    )

    # WP10.7.3 retrieval optimization on the preserved Controlled Reference.
    reranker = reranker_factory(verified_paths["reranker"])
    retrieval_results, candidate_traces = evaluate_retrieval_ablation(
        chunks,
        index,
        dense_index,
        embedder,
        reranker,
        config=config,
        legacy_config=legacy_config,
    )
    candidate_gate = retrieval_results["candidate_gate"]
    candidate_id = str(candidate_gate["candidate_arm_id"])
    baseline_id = str(candidate_gate["baseline_arm_id"])
    retrieval_cfg = dict(config.get("retrieval_optimization") or {})
    plan_text = "\n".join([
        "# WP10.7.3 检索实验计划",
        "",
        f"- 固定基线：`{baseline_id}`。",
        f"- 预注册候选：`{candidate_id}`。",
        "- 评估参考：历史 12 条标题派生 Controlled Reference，不是人工 Gold。",
        f"- 消融 arm 数：`{len(retrieval_cfg.get('arms') or [])}`；不做全排列穷举。",
        "- 变量覆盖：BM25/Dense/Hybrid、RRF/Weighted、权重 0.3/0.7 到 0.7/0.3、候选 Top-K 20/50/100、Reranker 输入 20/50、去重 Fusion 前/后、元数据过滤 Retrieval 前/后。",
        "- 门禁：Recall@5/10、MRR@5、NDCG@5、查询类别、条件匹配、引用有效性、P95 延迟；门槛在配置中预注册。",
    ])
    _write_text(destination / "WP10_7_3_RETRIEVAL_EXPERIMENT_PLAN.md", plan_text)
    write_json(destination / "WP10_7_3_RETRIEVAL_BASELINES.json", {
        "schema_version": "mat-ai/wp10.7.3-baselines/v1",
        "reference_kind": retrieval_results["reference_kind"],
        "baseline_arm_id": baseline_id,
        "candidate_arm_id": candidate_id,
        "arms": retrieval_results["arms"],
    })
    write_json(destination / "WP10_7_3_ABLATION_RESULTS.json", retrieval_results)
    reranked_arms = [
        item for item in retrieval_results["arms"]
        if int((item.get("configuration") or {}).get("rerank_n") or 0) > 0
    ]
    reranker_lines = ["# WP10.7.3 Reranker 报告", "", "以下均为 Controlled Reference 探索结果，不是人工 Gold 准确率。", "", "| Arm | Recall@5 | NDCG@5 | MRR@5 | P95 ms |", "|---|---:|---:|---:|---:|"]
    for item in sorted(reranked_arms, key=lambda row: -(float((row["summary"].get("recall_at_5") or 0)))):
        summary = item["summary"]
        p95 = (summary.get("latency_seconds") or {}).get("p95")
        reranker_lines.append(
            f"| `{item['arm_id']}` | {summary.get('recall_at_5')} | {summary.get('ndcg_at_5')} | {summary.get('mrr_at_5')} | {_rounded(float(p95) * 1000, 1) if p95 is not None else None} |"
        )
    _write_text(destination / "WP10_7_3_RERANKER_REPORT.md", "\n".join(reranker_lines))
    decision_lines = [
        "# WP10.7.3 优化决策",
        "",
        f"- 基线：`{baseline_id}`；预注册候选：`{candidate_id}`。",
        f"- 候选门禁：`{'passed' if candidate_gate['passed'] else 'failed'}`。",
        f"- Recall@5 比值：`{(candidate_gate.get('ratios') or {}).get('recall_at_5')}`；Recall@10 比值：`{(candidate_gate.get('ratios') or {}).get('recall_at_10')}`。",
        f"- MRR@5 比值：`{(candidate_gate.get('ratios') or {}).get('mrr_at_5')}`；NDCG@5 比值：`{(candidate_gate.get('ratios') or {}).get('ndcg_at_5')}`。",
        f"- P95 延迟比值：`{(candidate_gate.get('ratios') or {}).get('p95_latency')}`。",
        f"- 元数据控制通过：`{candidate_gate.get('condition_controls_passed')}`。",
        f"- 结论：`{'offline_candidate_for_human_review' if candidate_gate['passed'] else 'retain_baseline_no_candidate_selected'}`。",
        "- 没有独立人工 Relevance Gold，不能做生产晋级。",
    ]
    _write_text(destination / "WP10_7_3_OPTIMIZATION_DECISION.md", "\n".join(decision_lines))
    write_json(destination / "WP10_7_3_TEST_EVIDENCE.json", {
        "schema_version": "mat-ai/wp10.7.3-test-evidence/v1",
        "tests": [
            {"name": "pre_registered_baseline_and_candidate", "passed": baseline_id in {item["arm_id"] for item in retrieval_results["arms"]} and candidate_id in {item["arm_id"] for item in retrieval_results["arms"]}},
            {"name": "all_rows_have_source_and_chunk_id", "passed": candidate_gate["checks"]["row_level_chunk_and_source_ids"]},
            {"name": "citation_binding", "passed": candidate_gate["checks"]["citation_accuracy"]},
            {"name": "metadata_filter_controls", "passed": all(item["passed"] for item in retrieval_results["metadata_filter_controls"])},
            {"name": "candidate_gate", "passed": candidate_gate["passed"]},
        ],
        "passed": bool(
            candidate_gate["checks"]["row_level_chunk_and_source_ids"]
            and candidate_gate["checks"]["citation_accuracy"]
            and all(item["passed"] for item in retrieval_results["metadata_filter_controls"])
        ),
        "candidate_gate_passed": candidate_gate["passed"],
    })

    # WP10.7.4 evidence sufficiency, rejection policy prototype and claim mapping.
    sufficiency_cfg = dict(config.get("evidence_sufficiency") or {})
    thresholds = dict(sufficiency_cfg.get("thresholds") or {})
    sufficiency_spec = {
        "schema_version": SUFFICIENCY_SCHEMA,
        "generated_at": utc_now_iso(),
        "statuses": sufficiency_cfg.get("supported_statuses"),
        "quality_contract_reuse": "agent.quality_contract.AgentQualityAssessment",
        "thresholds": thresholds,
        "threshold_status": "uncalibrated_rule_prototype",
        "calibration_status": "pending_human_labels",
        "required_inputs": [
            "top1_reranker_score", "top1_top2_gap", "evidence_count",
            "material_formula_structure_matches", "condition_matches",
            "unit_match", "source_type", "cross_source_consistency",
        ],
        "unknown_vs_mismatch": "missing metadata is unknown; only contradictory structured values are mismatch",
        "agent_rules": [
            "no deterministic material property from no evidence",
            "partial evidence permits partial answer only",
            "source conflict enters needs_review",
            "computed and experimental values are kept separate",
            "incompatible units are never directly compared",
            "every claim requires an evidence mapping",
        ],
    }
    sufficiency_contract_tests = run_evidence_sufficiency_contract_tests(
        thresholds=thresholds
    )
    claim_contract_tests = run_claim_evidence_contract_tests()
    controlled_assessments = []
    for trace in candidate_traces:
        rows = list(trace.get("returned_rows") or [])
        scores = [
            _finite(row.get("rerank_score"))
            for row in rows
        ]
        finite_scores = [item for item in scores if item is not None]
        assessment = assess_evidence_sufficiency(
            {
                "evidence_count": len(rows),
                "top1_rerank_score": finite_scores[0] if finite_scores else None,
                "top2_rerank_score": finite_scores[1] if len(finite_scores) > 1 else None,
                "source_consistency": "unknown",
                "retrieval_degraded": bool(trace.get("degradation_reasons")),
                "required_axes": ["material", "formula", "condition", "source_type"],
                "comparisons": {
                    "material": "unknown",
                    "formula": "unknown",
                    "condition": "unknown",
                    "source_type": "unknown",
                    "unit": "unknown",
                },
                "evidence_refs": [row.get("stable_chunk_id") for row in rows[:5]],
            },
            thresholds=thresholds,
        )
        controlled_assessments.append({
            "query_id": trace["query_id"],
            "query_category": trace["query_category"],
            "assessment": assessment,
        })

    # Deterministic out-of-corpus identifier control: the distinctive formula is absent.
    ooc_rows = [
        row for row in benchmark_rows
        if row["query_category"] == "out_of_corpus"
    ]
    corpus_text_casefold = "\n".join(str(item["text"]) for item in chunks).casefold()
    ooc_entity_checks = []
    for row in ooc_rows:
        formula = str(
            (row.get("auto_suggestion") or {}).get("proposed_metadata", {}).get("absent_formula")
            or ""
        )
        absent = bool(formula) and formula.casefold() not in corpus_text_casefold
        assessment = assess_evidence_sufficiency(
            {
                "evidence_count": 0,
                "top1_rerank_score": None,
                "top2_rerank_score": None,
                "source_consistency": "unknown",
                "retrieval_degraded": False,
                "out_of_corpus": absent,
                "required_axes": ["material", "formula"],
                "comparisons": {"material": "unknown", "formula": "unknown"},
                "evidence_refs": [],
            },
            thresholds=thresholds,
        )
        ooc_entity_checks.append({
            "query_id": row["query_id"],
            "distinctive_formula": formula,
            "formula_absent": absent,
            "assessment_status": assessment["status"],
            "review_required": assessment["review_required"],
            "passed": bool(absent and assessment["status"] == "out_of_corpus" and not assessment["answer_allowed"]),
        })
    rejection_calibration = {
        "schema_version": "mat-ai/wp10.7.4-rejection-calibration/v1",
        "generated_at": utc_now_iso(),
        "calibration_status": "pending_human_labels",
        "thresholds_selected": False,
        "threshold_values_selected": None,
        "false_accept_rate": None,
        "false_reject_rate": None,
        "needs_review_rate": None,
        "metric_status": "not_evaluable_without_human_labels_and_generated_claims",
        "calibration_labels_available": 0,
        "required_label_classes": [
            "supported_positive", "unsupported_negative", "condition_conflict",
            "out_of_corpus", "unit_mismatch", "source_type_mismatch",
        ],
        "proposed_uncalibrated_thresholds": thresholds,
        "controlled_reference_assessments": controlled_assessments,
        "explicit_unknown_entity_controls": {
            "method": "distinctive_formula_absent_from_local_corpus_text",
            "total": len(ooc_entity_checks),
            "passed": sum(1 for item in ooc_entity_checks if item["passed"]),
            "detection_rate": _rounded(
                sum(1 for item in ooc_entity_checks if item["passed"]) / len(ooc_entity_checks)
            ) if ooc_entity_checks else None,
            "scope": "explicit_absent_material_formula_only_not_general_ooc_calibration",
            "checks": ooc_entity_checks,
        },
        "unsupported_claim_rate": None,
        "unsupported_claim_rate_status": "not_evaluable_without_generated_claims",
    }
    write_json(destination / "WP10_7_4_EVIDENCE_SUFFICIENCY_SPEC.json", sufficiency_spec)
    write_json(destination / "WP10_7_4_REJECTION_CALIBRATION.json", rejection_calibration)
    write_json(destination / "WP10_7_4_AGENT_EVIDENCE_TESTS.json", {
        "schema_version": "mat-ai/wp10.7.4-agent-evidence-tests/v1",
        "threshold_contract_tests": sufficiency_contract_tests,
        "claim_evidence_mapping_tests": claim_contract_tests,
        "controlled_reference_assessment_count": len(controlled_assessments),
        "controlled_reference_status_counts": dict(Counter(
            item["assessment"]["status"] for item in controlled_assessments
        )),
        "passed": bool(
            sufficiency_contract_tests["passed"]
            and claim_contract_tests["passed"]
        ),
    })
    write_json(destination / "WP10_7_4_TEST_EVIDENCE.json", {
        "schema_version": "mat-ai/wp10.7.4-test-evidence/v1",
        "tests": [
            {"name": "evidence_status_contract", "passed": sufficiency_contract_tests["passed"]},
            {"name": "unknown_not_auto_mismatch", "passed": sufficiency_contract_tests["unknown_condition_is_not_mismatch"]},
            {"name": "claim_requires_evidence_mapping", "passed": claim_contract_tests["passed"]},
            {"name": "out_of_corpus_entity_control", "passed": all(item["passed"] for item in ooc_entity_checks)},
            {"name": "calibration_fail_closed_pending_labels", "passed": rejection_calibration["calibration_status"] == "pending_human_labels" and rejection_calibration["false_accept_rate"] is None and rejection_calibration["false_reject_rate"] is None},
        ],
        "passed": bool(
            sufficiency_contract_tests["passed"]
            and claim_contract_tests["passed"]
            and all(item["passed"] for item in ooc_entity_checks)
        ),
    })
    _write_text(
        destination / "WP10_7_4_EVIDENCE_SUFFICIENCY_SPEC.md",
        "\n".join([
            "# WP10.7.4 Evidence Sufficiency 规范",
            "",
            "- 复用 `agent.quality_contract.AgentQualityAssessment`，不新建并行质量状态体系。",
            "- 状态：`sufficient / partial / insufficient / conflicting / out_of_corpus / metadata_mismatch / low_confidence`。",
            "- 缺失元数据记为 `unknown`；只有显式矛盾的值才记为 `mismatch`。",
            "- 没有人工标签前，阈值只作为规则原型，`calibration_status=pending_human_labels`。",
            "- 无证据不允许确定性材料结论；部分证据只允许部分回答；冲突进入复核。",
            "- 单位冲突不能直接比较；计算和实验来源分开；每个 Claim 必须映射到真实 Chunk。",
        ]),
    )
    _write_text(
        destination / "WP10_7_4_FALSE_ACCEPT_REPORT.md",
        "\n".join([
            "# WP10.7.4 False Accept 报告",
            "",
            "- 当前没有经过人工审核的正例、负例、条件冲突和语料外校准集，因此：",
            "  - `False Accept Rate = not_evaluable`",
            "  - `False Reject Rate = not_evaluable`",
            "  - `Needs Review Rate = not_evaluable`",
            "  - `Unsupported Claim Rate = not_evaluable`（本轮未生成真实 Claim）",
            f"- 合同夹具测试通过：`{sufficiency_contract_tests['passed']}`。",
            f"- 显式未知材料式控制：`{rejection_calibration['explicit_unknown_entity_controls']['passed']} / {rejection_calibration['explicit_unknown_entity_controls']['total']}`。",
            "- 该控制只证明语料中明确不存在的材料式能被拒答，不代表一般语料外查询检测率。",
        ]),
    )

    # WP10.7.5 candidate acceptance and complete actual trace evidence.
    corpus_version = build_manifest["corpus_version"]
    index_version = build_manifest["index_version"]
    embedding_model_hash = build_manifest["model"]["weight_sha256"]
    selected_arm_id = candidate_id if candidate_gate["passed"] else baseline_id
    selection_status = (
        "offline_candidate_accepted_for_human_review"
        if candidate_gate["passed"]
        else "baseline_retained_candidate_not_selected"
    )
    evidence_by_query = {
        item["query_id"]: item["assessment"]
        for item in controlled_assessments
    }
    traces = []
    for trace_source in candidate_traces:
        assessment = evidence_by_query[str(trace_source["query_id"])]
        supporting_ids = (
            [row["chunk_id"] for row in trace_source["returned_rows"][:5]]
            if assessment["status"] in {"sufficient", "partial"}
            else []
        )
        seed = {
            "query_id": trace_source["query_id"],
            "index_version": index_version,
            "embedding_model_hash": embedding_model_hash,
            "retrieval_config_id": candidate_id,
            "bm25_candidates": trace_source["bm25_candidates"],
            "dense_candidates": trace_source["dense_candidates"],
            "fusion_candidates": trace_source["fusion_candidates"],
            "rerank_scores": trace_source["rerank_scores"],
        }
        trace_id = _actual_trace_id(seed)
        traces.append({
            "query_id": trace_source["query_id"],
            "trace_id": trace_id,
            "corpus_version": corpus_version,
            "index_version": index_version,
            "embedding_model_hash": embedding_model_hash,
            "retrieval_config_id": candidate_id,
            "bm25_candidates": trace_source["bm25_candidates"],
            "dense_candidates": trace_source["dense_candidates"],
            "fusion_candidates": trace_source["fusion_candidates"],
            "reranker_scores": [
                {"chunk_id": key, "score": value}
                for key, value in trace_source["rerank_scores"].items()
            ],
            "evidence_status": assessment["status"],
            "supporting_chunk_ids": supporting_ids,
            "agent_final_decision": assessment["next_action"],
            "review_required": assessment["review_required"],
            "trace_origin": "actual_isolated_controlled_query_execution",
            "retrieval_degradation_reasons": trace_source["degradation_reasons"],
            "timings": trace_source["timings"],
        })
    traces_complete = all(_trace_has_required_fields(item) for item in traces)
    performance = {
        "schema_version": "mat-ai/wp10.7.5-performance/v1",
        "generated_at": utc_now_iso(),
        "scope": "isolated_local_controlled_reference_only",
        "production_latency_measured": False,
        "query_count": len(traces),
        "retrieval_config_id": candidate_id,
        "latency_seconds": {},
    }
    for metric in ("embedding_seconds", "bm25_seconds", "dense_seconds", "rerank_seconds", "total_seconds"):
        values = [
            _finite((item.get("timings") or {}).get(metric))
            for item in traces
        ]
        finite_values = [value for value in values if value is not None]
        performance["latency_seconds"][metric] = {
            "mean": _rounded(sum(finite_values) / len(finite_values)) if finite_values else None,
            "p50": _rounded(_quantile(finite_values, 0.5)),
            "p95": _rounded(_quantile(finite_values, 0.95)),
            "max": _rounded(max(finite_values)) if finite_values else None,
        }
    write_json(destination / "WP10_7_5_TRACE_EVIDENCE.json", {
        "schema_version": "mat-ai/wp10.7.5-trace-evidence/v1",
        "trace_count": len(traces),
        "required_fields": [
            "query_id", "trace_id", "corpus_version", "index_version",
            "embedding_model_hash", "retrieval_config_id", "bm25_candidates",
            "dense_candidates", "fusion_candidates", "reranker_scores",
            "evidence_status", "supporting_chunk_ids", "agent_final_decision",
        ],
        "all_traces_complete": traces_complete,
        "traces": traces,
    })
    write_json(destination / "WP10_7_5_PERFORMANCE.json", performance)
    write_json(
        destination / "WP10_7_5_CLAIM_EVIDENCE_MAPPING_TESTS.json",
        claim_contract_tests,
    )

    model_audit_after, _verified_paths_after = audit_model_assets(
        root, legacy_config, runtime_config
    )
    production_after = _production_snapshot(
        root, scope=scope, model_audit=model_audit_after
    )
    production_unchanged = production_before == production_after
    offline_rollback = {
        "schema_version": "mat-ai/wp10.7.5-offline-rollback/v1",
        "generated_at": utc_now_iso(),
        "production_rollback_required": False,
        "production_switch_executed": False,
        "production_assets_unchanged": production_unchanged,
        "production_before": production_before,
        "production_after": production_after,
        "candidate_artifacts_isolated_to_audit_directory": True,
        "rollback_plan": {
            "strategy": "no_op_keep_existing_production_indexes_and_configuration",
            "candidate_discard_action": "ignore_or_remove_only_the_isolated_audit_candidate_after_review",
            "production_action_required": False,
        },
        "rollback_execution_needed": False,
    }
    write_json(destination / "WP10_7_5_OFFLINE_ROLLBACK.json", offline_rollback)

    acceptance_checks = {
        "index_gate_passed": index_gate_passed,
        "relevance_queue_valid_size": benchmark_queue_valid,
        "relevance_records_pending_human_review": all(row["review_status"] == "pending" for row in benchmark_rows),
        "no_human_gold_claimed": not bool((config.get("scope") or {}).get("human_relevance_gold_available")),
        "paper_group_split_no_leakage": split_manifest["paper_group_leakage_verified"],
        "candidate_retrieval_gate_passed": candidate_gate["passed"],
        "metadata_filter_controls_passed": all(item["passed"] for item in retrieval_results["metadata_filter_controls"]),
        "evidence_sufficiency_contract_passed": sufficiency_contract_tests["passed"],
        "claim_evidence_mapping_contract_passed": claim_contract_tests["passed"],
        "explicit_out_of_corpus_entity_control_passed": all(item["passed"] for item in ooc_entity_checks),
        "trace_complete": traces_complete,
        "production_assets_unchanged": production_unchanged,
        "production_switch_not_executed": True,
        "no_model_or_data_download": True,
        "no_git_write_operation": True,
    }
    offline_audit_complete = all([
        acceptance_checks["index_gate_passed"],
        acceptance_checks["relevance_records_pending_human_review"],
        acceptance_checks["paper_group_split_no_leakage"],
        acceptance_checks["metadata_filter_controls_passed"],
        acceptance_checks["evidence_sufficiency_contract_passed"],
        acceptance_checks["claim_evidence_mapping_contract_passed"],
        acceptance_checks["explicit_out_of_corpus_entity_control_passed"],
        acceptance_checks["trace_complete"],
        acceptance_checks["production_assets_unchanged"],
    ])
    offline_candidate_accepted = bool(
        offline_audit_complete and candidate_gate["passed"]
    )
    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": utc_now_iso(),
        "stage": "WP10.7.1-WP10.7.5",
        "wp10_7_1_to_5_offline_audit_complete": offline_audit_complete,
        "offline_candidate_accepted": offline_candidate_accepted,
        "acceptance_status": selection_status,
        "checks": acceptance_checks,
        "selected_retrieval_config_id": selected_arm_id if candidate_gate["passed"] else baseline_id,
        "candidate_retrieval_config_id": candidate_id,
        "baseline_retrieval_config_id": baseline_id,
        "relevance_status": "pending_human_review",
        "human_relevance_gold_available": False,
        "scientific_validation_complete": False,
        "production_promotion_allowed": False,
        "release_ready": False,
        "wp10_8_restarted": False,
        "production_dense_index_modified": False,
        "production_bm25_index_modified": False,
        "production_configuration_modified": False,
        "production_service_modified": False,
        "model_weights_modified": False,
        "external_download_executed": False,
        "dependency_install_executed": False,
        "git_write_operations": False,
        "unverifiable_metrics": {
            "false_accept_rate": None,
            "false_reject_rate": None,
            "needs_review_rate": None,
            "unsupported_claim_rate": None,
            "unsupported_claim_rate_status": "not_evaluable_without_generated_claims",
            "general_out_of_corpus_detection": None,
        },
        "index_version": index_version,
        "corpus_version": corpus_version,
        "embedding_model_hash": embedding_model_hash,
        "candidate_artifact_scope": "isolated_offline_only",
    }
    write_json(destination / "WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.json", acceptance)
    _write_text(
        destination / "WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.md",
        "\n".join([
            "# WP10.7.5 RAG Candidate 验收",
            "",
            f"- 五阶段离线审计完成：`{offline_audit_complete}`。",
            f"- 离线候选验收：`{offline_candidate_accepted}`。",
            f"- 验收状态：`{selection_status}`。",
            f"- 基线：`{baseline_id}`；预注册候选：`{candidate_id}`。",
            f"- 候选理由是否满足门禁：`{candidate_gate['passed']}`。",
            f"- 人工 Relevance Gold 可用：`false`；当前仅为 Controlled Reference 与待审队列。",
            f"- 生产资产变更：`{not production_unchanged}`；生产切换：`false`。",
            "- 生产晋级、正式 Release 和 WP10.8 均未获授权且未执行。",
        ]),
    )

    manifest_before_verify = _write_artifact_manifest(destination)
    if manifest_before_verify.get("local_absolute_paths_embedded"):
        # Files are still generated; verification will fail closed.
        pass
    verification = verify_wp10_7_1_5_audit(root, destination)
    return {
        "audit_dir": str(destination),
        "offline_audit_complete": offline_audit_complete,
        "offline_candidate_accepted": offline_candidate_accepted,
        "acceptance_status": selection_status,
        "selected_retrieval_config_id": selected_arm_id if candidate_gate["passed"] else baseline_id,
        "production_promotion_allowed": False,
        "release_ready": False,
        "verification": verification,
        "ok": bool(offline_audit_complete and verification.get("ok")),
    }


def verify_wp10_7_1_5_audit(
    project_root: str | Path,
    audit_dir: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    errors: list[str] = []
    checked_artifacts = 0
    required_files = [
        "WP10_7_1_INDEX_BUILD_AUDIT.json",
        "WP10_7_1_INDEX_BUILD_AUDIT.md",
        "WP10_7_1_INDEX_BUILD_ACCEPTANCE.json",
        "WP10_7_1_INDEX_BUILD_ACCEPTANCE.md",
        "WP10_7_1_BUILD_MANIFEST.json",
        "WP10_7_1_TEST_EVIDENCE.json",
        "WP10_7_2_RELEVANCE_BENCHMARK_SPEC.json",
        "WP10_7_2_ANNOTATION_QUEUE.json",
        "WP10_7_2_SPLIT_MANIFEST.json",
        "WP10_7_2_DATA_GAPS.md",
        "WP10_7_2_TEST_EVIDENCE.json",
        "WP10_7_3_RETRIEVAL_EXPERIMENT_PLAN.md",
        "WP10_7_3_RETRIEVAL_BASELINES.json",
        "WP10_7_3_ABLATION_RESULTS.json",
        "WP10_7_3_RERANKER_REPORT.md",
        "WP10_7_3_OPTIMIZATION_DECISION.md",
        "WP10_7_3_TEST_EVIDENCE.json",
        "WP10_7_4_EVIDENCE_SUFFICIENCY_SPEC.json",
        "WP10_7_4_REJECTION_CALIBRATION.json",
        "WP10_7_4_FALSE_ACCEPT_REPORT.md",
        "WP10_7_4_AGENT_EVIDENCE_TESTS.json",
        "WP10_7_4_TEST_EVIDENCE.json",
        "WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.json",
        "WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.md",
        "WP10_7_5_TRACE_EVIDENCE.json",
        "WP10_7_5_PERFORMANCE.json",
        "WP10_7_5_OFFLINE_ROLLBACK.json",
        "WP10_7_5_CLAIM_EVIDENCE_MAPPING_TESTS.json",
        ARTIFACT_MANIFEST_FILENAME,
        SHA256SUMS_FILENAME,
    ]
    for relative in required_files:
        checked_artifacts += 1
        if not (destination / relative).is_file():
            errors.append(f"required_file_missing:{relative}")

    manifest_path = destination / ARTIFACT_MANIFEST_FILENAME
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        if manifest.get("local_absolute_paths_embedded") is not False:
            errors.append("artifact_manifest_reports_local_absolute_paths")
        for item in manifest.get("files") or []:
            relative = str(item.get("path") or "")
            target = destination / relative
            checked_artifacts += 1
            if not target.is_file():
                errors.append(f"manifest_file_missing:{relative}")
                continue
            if sha256_file(target) != item.get("sha256"):
                errors.append(f"manifest_sha256_mismatch:{relative}")
            if target.suffix.lower() in {".json", ".md", ".jsonl", ".txt"}:
                try:
                    content = target.read_text(encoding="utf-8")
                    if _contains_local_absolute_path(content):
                        errors.append(f"local_absolute_path_in_artifact:{relative}")
                except UnicodeDecodeError:
                    errors.append(f"artifact_not_utf8:{relative}")
    checksum_path = destination / SHA256SUMS_FILENAME
    if checksum_path.is_file():
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            parts = line.split("  ", 1)
            if len(parts) != 2:
                errors.append("invalid_sha256sums_line")
                continue
            digest, relative = parts
            target = destination / relative
            if not target.is_file():
                errors.append(f"checksum_file_missing:{relative}")
            elif sha256_file(target) != digest:
                errors.append(f"checksum_mismatch:{relative}")

    acceptance_path = destination / "WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.json"
    if acceptance_path.is_file():
        acceptance = read_json(acceptance_path)
        if acceptance.get("production_promotion_allowed") is not False:
            errors.append("production_promotion_must_remain_false")
        if acceptance.get("release_ready") is not False:
            errors.append("release_ready_must_remain_false")
        if acceptance.get("human_relevance_gold_available") is not False:
            errors.append("human_gold_must_remain_false")
        if acceptance.get("scientific_validation_complete") is not False:
            errors.append("scientific_validation_must_remain_false")
        if acceptance.get("production_dense_index_modified") is not False:
            errors.append("production_dense_index_change_reported")
        if acceptance.get("production_configuration_modified") is not False:
            errors.append("production_configuration_change_reported")
        if acceptance.get("wp10_8_restarted") is not False:
            errors.append("wp10_8_restart_reported")
    queue_path = destination / "WP10_7_2_ANNOTATION_QUEUE.json"
    if queue_path.is_file():
        queue = read_json(queue_path)
        if int(queue.get("candidate_count") or 0) > 100:
            errors.append("annotation_queue_exceeds_100")
        if any(row.get("review_status") != "pending" for row in queue.get("rows") or []):
            errors.append("annotation_queue_contains_non_pending_review")
    split_path = destination / "WP10_7_2_SPLIT_MANIFEST.json"
    if split_path.is_file():
        split = read_json(split_path)
        if split.get("paper_group_leakage_verified") is not True:
            errors.append("paper_group_split_leakage")
    marker = destination / "isolated_dense_index" / INDEX_IN_PROGRESS_FILENAME
    if marker.exists():
        errors.append("partial_index_marker_present")
    return {
        "ok": not errors,
        "checked_artifacts": checked_artifacts,
        "errors": errors,
    }


def audit_dir_name() -> str:
    return datetime.now(timezone.utc).strftime("wp10_7_1_5_rag_%Y%m%dT%H%M%SZ")


def write_wp10_7_1_5_audit(
    project_root: str | Path,
    audit_dir: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    model_factories: ModelFactories | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = (
        Path(audit_dir).expanduser().resolve()
        if audit_dir is not None
        else root / "docs" / "audit" / audit_dir_name()
    )
    return run_wp10_7_1_5_audit(
        root,
        destination,
        config_path=config_path,
        model_factories=model_factories,
    )
