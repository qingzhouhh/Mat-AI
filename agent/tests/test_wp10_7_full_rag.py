from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from matcurvs_patch.data_governance.contracts import read_json, write_json
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError
from matcurvs_patch.model_optimization.rag_full_optimization import (
    _contains_local_absolute_path,
    _actual_trace_id,
    _query_metrics,
    _title_topic,
    _trace_has_required_fields,
    _write_artifact_manifest,
    assess_evidence_sufficiency,
    build_annotation_queue,
    build_governed_dense_index,
    build_split_manifest,
    prepare_governed_chunk_records,
    validate_claim_evidence_mapping,
    validate_governed_dense_index,
    verify_wp10_7_1_5_audit,
)


class DeterministicEmbedder:
    def embed(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 16,
    ) -> np.ndarray:
        del is_query, batch_size
        rows = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vector = np.frombuffer(digest[:16], dtype=np.uint8).astype(np.float32) + 1.0
            rows.append(vector / np.linalg.norm(vector))
        return np.asarray(rows, dtype=np.float32)


class InvalidEmbedder:
    def __init__(self, value: float) -> None:
        self.value = value

    def embed(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = 16,
    ) -> np.ndarray:
        del is_query, batch_size
        return np.full((len(texts), 4), self.value, dtype=np.float32)


def _chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": 11,
            "title": "Lithium iron phosphate electrolyte study",
            "text": "LiFePO4 has a measured room-temperature ionic conductivity of 2.1 mS cm-1.",
            "source": "papers/li.pdf",
            "doi": "10.1000/li",
            "section": "Results",
        },
        {
            "chunk_id": 23,
            "title": "Titanium dioxide band edge analysis",
            "text": "Anatase TiO2 has an optical band gap of 3.2 eV at room temperature.",
            "source": "papers/tio2.pdf",
            "doi": "10.1000/tio2",
            "section": "Results",
        },
        {
            "chunk_id": 31,
            "title": "Electrolyte conductivity transport study",
            "text": "Oxygen vacancy defects change ion transport in perovskite oxide films.",
            "source": "papers/perovskite.pdf",
            "doi": "10.1000/perovskite",
            "section": "Discussion",
        },
    ]


def _build_index(tmp_path: Path) -> tuple[Path, Any, dict[str, Any]]:
    output = tmp_path / "dense"
    _, manifest, _, _ = build_governed_dense_index(
        _chunks(),
        DeterministicEmbedder(),
        output,
        project_root=tmp_path,
        model_asset_id="embedding-fixture",
        model_manifest_revision="rev-1",
        model_sha256="a" * 64,
        input_bm25_index_sha256="b" * 64,
        batch_size=2,
        max_chars=200,
        alignment_sample_size=3,
        alignment_min_cosine=0.995,
    )
    return output, DeterministicEmbedder(), manifest


def test_governed_chunk_ids_are_stable_unique_and_content_bound(tmp_path: Path) -> None:
    chunks = _chunks()
    first = prepare_governed_chunk_records(chunks, tmp_path)
    second = prepare_governed_chunk_records(chunks, tmp_path)
    assert [item["stable_chunk_id"] for item in first] == [
        item["stable_chunk_id"] for item in second
    ]
    assert len({item["stable_chunk_id"] for item in first}) == len(first)
    assert all(len(item["content_sha256"]) == 64 for item in first)

    changed = json.loads(json.dumps(chunks))
    changed[1]["text"] += " Additional sentence."
    changed_records = prepare_governed_chunk_records(changed, tmp_path)
    assert changed_records[1]["content_sha256"] != first[1]["content_sha256"]
    assert changed_records[1]["stable_chunk_id"] != first[1]["stable_chunk_id"]

    duplicate = [chunks[0], dict(chunks[0], chunk_id=12)]
    duplicate_records = prepare_governed_chunk_records(duplicate, tmp_path)
    assert duplicate_records[0]["stable_chunk_id"] != duplicate_records[1]["stable_chunk_id"]


def test_governed_dense_index_binds_ids_hashes_source_and_model(tmp_path: Path) -> None:
    output, embedder, manifest = _build_index(tmp_path)
    metadata = read_json(output / "metadata.json")
    assert manifest["integrity"]["missing_chunk_ids"] == 0
    assert manifest["integrity"]["duplicate_chunk_ids"] == 0
    assert manifest["integrity"]["nonfinite_vectors"] == 0
    assert manifest["integrity"]["zero_norm_vectors"] == 0
    assert manifest["alignment"]["minimum_cosine"] == pytest.approx(1.0)
    assert metadata["model_asset_id"] == "embedding-fixture"
    assert metadata["weight_sha256"] == "a" * 64
    assert metadata["chunk_ids"] == [11, 23, 31]
    assert metadata["source_ids"] and metadata["content_sha256"]
    validated = validate_governed_dense_index(
        _chunks(),
        output,
        project_root=tmp_path,
        model_asset_id="embedding-fixture",
        model_manifest_revision="rev-1",
        model_sha256="a" * 64,
        input_bm25_index_sha256="b" * 64,
        max_chars=200,
    )
    assert validated["verified"] is True
    assert validated["errors"] == []


@pytest.mark.parametrize("value", [float("nan"), 0.0])
def test_dense_build_fails_closed_for_invalid_vectors(
    tmp_path: Path, value: float
) -> None:
    output = tmp_path / f"dense-{value}"
    with pytest.raises(ModelOptimizationError):
        build_governed_dense_index(
            _chunks(),
            InvalidEmbedder(value),
            output,
            project_root=tmp_path,
            model_asset_id="embedding-fixture",
            model_manifest_revision="rev-1",
            model_sha256="a" * 64,
            input_bm25_index_sha256="b" * 64,
        )
    marker = read_json(output / "BUILD_IN_PROGRESS.json")
    assert marker["state"] == "failed_partial"
    assert marker["output_is_final"] is False


def test_index_validation_detects_duplicate_id_and_tampered_content(tmp_path: Path) -> None:
    output, _, _ = _build_index(tmp_path)
    metadata_path = output / "metadata.json"
    metadata = read_json(metadata_path)
    metadata["chunk_ids"][1] = metadata["chunk_ids"][0]
    write_json(metadata_path, metadata)
    validated = validate_governed_dense_index(
        _chunks(),
        output,
        project_root=tmp_path,
        model_asset_id="embedding-fixture",
        model_manifest_revision="rev-1",
        model_sha256="a" * 64,
        input_bm25_index_sha256="b" * 64,
        max_chars=200,
    )
    assert validated["verified"] is False
    assert validated["duplicate_chunk_id_count"] == 1
    assert "binding_mismatch:chunk_ids" in validated["errors"]

    (output / "BUILD_IN_PROGRESS.json").write_text("{}", encoding="utf-8")
    partial = validate_governed_dense_index(
        _chunks(),
        output,
        project_root=tmp_path,
        model_asset_id="embedding-fixture",
        model_manifest_revision="rev-1",
        model_sha256="a" * 64,
        input_bm25_index_sha256="b" * 64,
        max_chars=200,
    )
    assert partial["partial_artifact_detected"] is True
    assert "partial_artifact_marker_present" in partial["errors"]


def test_annotation_queue_is_bounded_pending_and_never_claims_gold(tmp_path: Path) -> None:
    config = {
        "relevance_benchmark": {
            "max_candidates": 2,
            "category_targets": {"exact_material": 1, "out_of_corpus": 1},
        }
    }
    rows, diagnostics = build_annotation_queue(_chunks(), tmp_path, config)
    assert len(rows) == 2
    assert diagnostics["status"] == "complete_pending_human_review"
    assert diagnostics["automatic_suggestions_are_gold"] is False
    assert all(row["review_status"] == "pending" for row in rows)
    assert all(row["relevant_chunk_ids"] == [] for row in rows)
    assert all(row["relevance_grade"] is None for row in rows)
    assert all(row["auto_suggestion"]["gold"] is False for row in rows)

    split = build_split_manifest(rows, config)
    assert split["paper_group_leakage_verified"] is True
    assert all(not overlap for overlap in split["paper_group_overlap"].values())


def test_annotation_queue_reports_real_shortage_without_duplication(tmp_path: Path) -> None:
    config = {
        "relevance_benchmark": {
            "max_candidates": 100,
            "category_targets": {"out_of_corpus": 100},
        }
    }
    rows, diagnostics = build_annotation_queue(
        [{
            "chunk_id": 1,
            "title": "Unrelated fixture",
            "text": "A generic discussion without a distinctive material formula.",
            "source": "papers/generic.pdf",
        }],
        tmp_path,
        config,
    )
    assert 0 < len(rows) < 100
    assert diagnostics["status"] == "partial_pending_human_review"
    assert diagnostics["shortages"]["out_of_corpus"] == 100 - len(rows)
    assert len({row["query_text"] for row in rows}) == len(rows)


def test_synonym_annotation_generation_continues_until_target(tmp_path: Path) -> None:
    chunks = [
        {
            "chunk_id": index,
            "title": f"Band-edge study {index}",
            "text": f"Band gap measurement reported in a distinct sample {index}.",
            "source": f"papers/synonym_{index}.pdf",
        }
        for index in range(1, 13)
    ]
    config = {
        "relevance_benchmark": {
            "max_candidates": 12,
            "category_targets": {"semantic_synonym": 12},
        }
    }
    rows, diagnostics = build_annotation_queue(chunks, tmp_path, config)
    assert len(rows) == 12
    assert diagnostics["status"] == "complete_pending_human_review"
    assert {row["query_category"] for row in rows} == {"semantic_synonym"}
    assert len({row["paper_group_id"] for row in rows}) == 12


def test_generated_query_topic_strips_local_provenance_paths() -> None:
    chunk = {
        "title": "# Fixture study > source: /root/private/document.json?",
        "text": "Irrelevant fallback text.",
    }
    topic = _title_topic(chunk)
    assert topic == "# Fixture study"
    assert _contains_local_absolute_path(topic) is False

    fallback = _title_topic({"text": "Study in /home/private/paper.md"})
    assert _contains_local_absolute_path(fallback) is False


def test_evidence_sufficiency_reuses_quality_contract_and_distinguishes_unknown() -> None:
    base = {
        "evidence_count": 3,
        "top1_rerank_score": 0.91,
        "top2_rerank_score": 0.61,
        "source_consistency": "consistent",
        "retrieval_degraded": False,
        "evidence_conflict": False,
        "out_of_corpus": False,
        "required_axes": ["material", "formula", "unit"],
        "comparisons": {"material": "match", "formula": "match", "unit": "match"},
        "evidence_refs": ["chunk:1", "chunk:2", "chunk:3"],
    }
    sufficient = assess_evidence_sufficiency(base)
    assert sufficient["status"] == "sufficient"
    assert sufficient["answer_allowed"] is True
    assert sufficient["quality_contract"]["schema_version"] == "materials-agent/agent-quality/v1"

    partial = assess_evidence_sufficiency({
        **base,
        "required_axes": ["material", "temperature"],
        "comparisons": {"material": "match", "temperature": "unknown"},
    })
    assert partial["status"] == "partial"
    assert partial["unknown_axes"] == ["temperature"]
    assert partial["mismatch_axes"] == []

    mismatch = assess_evidence_sufficiency({
        **base,
        "required_axes": ["material", "temperature"],
        "comparisons": {"material": "match", "temperature": "mismatch"},
    })
    assert mismatch["status"] == "metadata_mismatch"
    assert mismatch["answer_allowed"] is False

    out = assess_evidence_sufficiency({**base, "out_of_corpus": True})
    assert out["status"] == "out_of_corpus"
    assert out["answer_allowed"] is False


def test_evidence_sufficiency_covers_fail_closed_statuses() -> None:
    base = {
        "evidence_count": 3,
        "top1_rerank_score": 0.91,
        "top2_rerank_score": 0.61,
        "source_consistency": "consistent",
        "retrieval_degraded": False,
        "evidence_conflict": False,
        "out_of_corpus": False,
        "required_axes": ["material", "formula", "unit"],
        "comparisons": {"material": "match", "formula": "match", "unit": "match"},
        "evidence_refs": ["chunk:1", "chunk:2", "chunk:3"],
    }
    cases = [
        ({**base, "evidence_count": 0}, "insufficient"),
        ({**base, "evidence_conflict": True}, "conflicting"),
        ({**base, "retrieval_degraded": True}, "low_confidence"),
        ({**base, "top1_rerank_score": 0.35, "top2_rerank_score": 0.30}, "low_confidence"),
        (
            {
                **base,
                "required_axes": ["material", "temperature"],
                "comparisons": {"material": "match", "temperature": "mismatch"},
            },
            "metadata_mismatch",
        ),
    ]
    for signals, expected in cases:
        assessed = assess_evidence_sufficiency(signals)
        assert assessed["status"] == expected
        assert assessed["answer_allowed"] is False
        assert assessed["quality_contract"]["status"] == "needs_review"
        assert assessed["quality_contract"]["evidence_sufficiency"] == expected

    partial = assess_evidence_sufficiency({
        **base,
        "required_axes": ["material", "temperature"],
        "comparisons": {"material": "match", "temperature": "unknown"},
    })
    assert partial["status"] == "partial"
    assert partial["unknown_axes"] == ["temperature"]
    assert partial["mismatch_axes"] == []
    assert partial["quality_contract"]["status"] == "degraded"


def test_claim_evidence_mapping_rejects_unmapped_and_incompatible_units() -> None:
    chunks = {
        1: {
            "chunk_id": 1,
            "source": "papers/tio2.pdf",
            "text": "TiO2 has a band gap of 3.2 eV.",
        }
    }
    valid = validate_claim_evidence_mapping(
        {
            "claim_id": "c1",
            "claim_text": "TiO2 has a 3.2 eV band gap.",
            "evidence_chunk_ids": [1],
            "unit": "eV",
            "evidence_units": [{"unit": "eV"}],
        },
        chunk_by_id=chunks,
    )
    assert valid["valid"] is True

    unsupported = validate_claim_evidence_mapping(
        {"claim_id": "c2", "claim_text": "No evidence.", "evidence_chunk_ids": []},
        chunk_by_id=chunks,
    )
    assert unsupported["valid"] is False
    assert "evidence_mapping_missing" in unsupported["errors"]

    unit_mismatch = validate_claim_evidence_mapping(
        {
            "claim_id": "c3",
            "claim_text": "TiO2 band gap is 3.2 J.",
            "evidence_chunk_ids": [1],
            "unit": "J",
            "evidence_units": [{"unit": "eV"}],
        },
        chunk_by_id=chunks,
    )
    assert unit_mismatch["valid"] is False
    assert "claimed_unit_not_present_in_evidence" in unit_mismatch["errors"]


def _required_audit_files() -> list[str]:
    return [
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
    ]


def _minimal_audit(tmp_path: Path) -> Path:
    audit = tmp_path / "audit"
    audit.mkdir()
    for relative in _required_audit_files():
        payload = "{}" if relative.endswith(".json") else "# Fixture"
        (audit / relative).write_text(payload + "\n", encoding="utf-8")
    write_json(audit / "WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.json", {
        "production_promotion_allowed": False,
        "release_ready": False,
        "human_relevance_gold_available": False,
        "scientific_validation_complete": False,
        "production_dense_index_modified": False,
        "production_configuration_modified": False,
        "wp10_8_restarted": False,
    })
    write_json(audit / "WP10_7_2_ANNOTATION_QUEUE.json", {
        "candidate_count": 1,
        "rows": [{"review_status": "pending"}],
    })
    write_json(audit / "WP10_7_2_SPLIT_MANIFEST.json", {
        "paper_group_leakage_verified": True,
    })
    _write_artifact_manifest(audit)
    return audit


def test_verification_detects_artifact_tampering(tmp_path: Path) -> None:
    audit = _minimal_audit(tmp_path)
    assert verify_wp10_7_1_5_audit(tmp_path, audit)["ok"] is True

    target = audit / "WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.json"
    payload = read_json(target)
    payload["release_ready"] = True
    write_json(target, payload)
    result = verify_wp10_7_1_5_audit(tmp_path, audit)
    assert result["ok"] is False
    assert any(error.startswith("manifest_sha256_mismatch") for error in result["errors"])
    assert "release_ready_must_remain_false" in result["errors"]


def test_trace_fields_and_id_are_derived_from_real_payload() -> None:
    payload = {"query_id": "q1", "ranked": [1, 2]}
    trace = {
        "query_id": "q1",
        "trace_id": _actual_trace_id(payload),
        "corpus_version": "corpus",
        "index_version": "index",
        "embedding_model_hash": "a" * 64,
        "retrieval_config_id": "arm",
        "bm25_candidates": [1, 2],
        "dense_candidates": [2, 1],
        "fusion_candidates": [2, 1],
        "reranker_scores": [{"chunk_id": 2, "score": 0.9}],
        "evidence_status": "sufficient",
        "supporting_chunk_ids": [2],
        "agent_final_decision": "answer",
    }
    assert _actual_trace_id(payload) == trace["trace_id"]
    assert len(trace["trace_id"]) == len("trace_") + 24
    assert _trace_has_required_fields(trace) is True
    assert _trace_has_required_fields({k: v for k, v in trace.items() if k != "trace_id"}) is False


def test_query_metrics_count_each_relevant_evidence_group_once() -> None:
    rows = [
        {"evidence_group_id": "ev_a", "chunk_id": 1},
        {"evidence_group_id": "ev_a", "chunk_id": 2},
        {"evidence_group_id": "ev_b", "chunk_id": 3},
    ]
    metrics = _query_metrics(rows, {"ev_a"}, k_values=(3,))
    assert metrics["recall_at_3"] == 1.0
    assert metrics["mrr_at_3"] == 1.0
    assert metrics["ndcg_at_3"] == 1.0
