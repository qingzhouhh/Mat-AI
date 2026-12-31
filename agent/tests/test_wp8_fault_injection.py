from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agent.artifacts import LocalArtifactStore
from agent.execution.tool_executor import ToolExecutor
from agent.execution.timeout_policy import ToolCallTimeout
from agent.quality_contract import assess_tool_quality
from agent.research_readiness import assess_extraction_result
from agent.review_store import get_review_readonly, register_review
from agent.semantic_retrieval import DenseIndex, hybrid_search
from agent.stage18_acceptance import run_stage18_job_recovery_audit
from agent.tool_contracts import ToolCallPolicy
from materials_data_service.contracts import PRODUCTION_ACCESS_MODE
from materials_data_service.service import MaterialsDataService
from mcp_servers import document_tool, literature


ROOT = Path(__file__).resolve().parents[2]


def _policy(*, max_attempts: int = 1, retryable: tuple[str, ...] = ()) -> ToolCallPolicy:
    return ToolCallPolicy(
        timeout_seconds=1,
        max_attempts=max_attempts,
        retry_backoff_seconds=0.0,
        retryable_outcomes=frozenset(retryable),
        read_only=True,
        idempotent=True,
    )


def test_fault_pdf_missing_and_corrupt_fail_closed(tmp_path: Path) -> None:
    missing = document_tool.extract_pdf_document(
        str(tmp_path / "missing.pdf"),
        output_dir=str(tmp_path / "missing-output"),
    )
    assert missing["status"] == "error"
    assert missing["error"] == "pdf_not_found"

    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"this is not a pdf")
    executor = ToolExecutor(
        tools={"extract_pdf_document": document_tool.extract_pdf_document},
        policies={"extract_pdf_document": _policy()},
        retry_sleep=lambda _attempt, _backoff: None,
    )
    envelope = executor.execute(
        "extract_pdf_document",
        {"pdf_path": str(corrupt), "output_dir": str(tmp_path / "corrupt-output")},
    )
    assert envelope["status"] == "error"
    assert envelope["error"]["code"] in {"handler_error", "invalid_input"}
    assert assess_tool_quality(envelope).answer_allowed is False


def test_fault_tool_timeout_retries_then_fails_closed() -> None:
    def timeout_runner(
        _function: Any,
        _kwargs: dict[str, Any],
        *,
        tool_name: str,
        timeout_seconds: float,
    ) -> Any:
        raise ToolCallTimeout(tool_name, timeout_seconds)

    executor = ToolExecutor(
        tools={"timeout_fixture": lambda **_: {"status": "ok"}},
        policies={
            "timeout_fixture": _policy(
                max_attempts=2,
                retryable=("model_failure",),
            )
        },
        retry_sleep=lambda _attempt, _backoff: None,
        timeout_runner=timeout_runner,
    )
    envelope = executor.execute("timeout_fixture", {})
    assert envelope["status"] == "error"
    assert envelope["attempts"] == 2
    assert envelope["error"]["code"] == "tool_timeout"
    quality = assess_tool_quality(envelope, attempts=2, max_attempts=2)
    assert quality.status == "failed"
    assert quality.next_action == "fail"
    assert quality.answer_allowed is False


def test_fault_embedding_load_failure_degrades_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    literature._SEMANTIC_CACHE.clear()
    cfg = copy.deepcopy(literature._load_config())
    cfg["retrieval"]["use_dense"] = True
    cfg["retrieval"]["use_reranker"] = False
    monkeypatch.setenv("MATERIAL_AGENT_ALLOW_CPU_SEMANTIC_RETRIEVAL", "true")
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    def failed_embedder(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("embedding model load failed")

    monkeypatch.setattr(literature, "DenseIndex", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(literature, "Qwen3Embedder", failed_embedder)
    components, status = literature._semantic_components(cfg)
    assert components == (None, None, None)
    assert status["degraded"] is True
    assert status["degradation_reasons"] == ["dense_component_load_failed"]
    assert status["retrieval_mode"] == "bm25_only"
    literature._SEMANTIC_CACHE.clear()


def test_fault_corrupt_dense_index_degrades_before_loading_embedder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    literature._SEMANTIC_CACHE.clear()
    cfg = copy.deepcopy(literature._load_config())
    index_dir = tmp_path / "dense"
    model_dir = tmp_path / "embed-model"
    index_dir.mkdir()
    model_dir.mkdir()
    np.save(
        index_dir / "embeddings.npy",
        np.asarray([[1.0, 0.0], [np.nan, 1.0]], dtype=np.float32),
    )
    (index_dir / "metadata.json").write_text(
        json.dumps({
            "count": 2,
            "dimension": 2,
            "chunk_ids": [1, 2],
            "sources": ["a.md", "b.md"],
        }),
        encoding="utf-8",
    )
    cfg["retrieval"].update({
        "use_dense": True,
        "use_reranker": False,
        "semantic_index_dir": str(index_dir),
        "embedding_model": str(model_dir),
    })
    monkeypatch.setenv("MATERIAL_AGENT_ALLOW_CPU_SEMANTIC_RETRIEVAL", "true")
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr(literature, "bind_rag_runtime_models", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        literature,
        "Qwen3Embedder",
        lambda *_args, **_kwargs: pytest.fail("embedder must not load for corrupt index"),
    )

    components, status = literature._semantic_components(cfg)

    assert components == (None, None, None)
    assert status["degraded"] is True
    assert status["retrieval_mode"] == "bm25_only"
    assert "dense_index_integrity_failed" in status["degradation_reasons"]
    assert "nonfinite_embeddings" in status["dense_integrity_errors"]
    literature._SEMANTIC_CACHE.clear()


def test_semantic_cache_invalidates_when_dense_index_is_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    literature._SEMANTIC_CACHE.clear()
    index_dir = tmp_path / "dense"
    model_dir = tmp_path / "embed-model"
    index_dir.mkdir()
    model_dir.mkdir()
    np.save(
        index_dir / "embeddings.npy",
        np.eye(2, dtype=np.float32),
    )
    metadata = {
        "count": 2,
        "dimension": 2,
        "chunk_ids": [1, 2],
        "sources": ["a.md", "b.md"],
    }
    (index_dir / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    cfg = copy.deepcopy(literature._load_config())
    cfg["retrieval"].update({
        "use_dense": True,
        "use_reranker": False,
        "semantic_index_dir": str(index_dir),
        "embedding_model": str(model_dir),
    })
    loads: list[str] = []

    class FakeDenseIndex:
        def __init__(self, path: Path):
            loads.append(str(path))

    class FakeEmbedder:
        def __init__(self, *_args: Any, **_kwargs: Any):
            pass

    monkeypatch.setenv("MATERIAL_AGENT_ALLOW_CPU_SEMANTIC_RETRIEVAL", "true")
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr(literature, "bind_rag_runtime_models", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(literature, "DenseIndex", FakeDenseIndex)
    monkeypatch.setattr(literature, "Qwen3Embedder", FakeEmbedder)

    literature._semantic_components(cfg)
    replacement = tmp_path / "metadata.replacement.json"
    replacement.write_text(json.dumps(metadata), encoding="utf-8")
    replacement.replace(index_dir / "metadata.json")
    literature._semantic_components(cfg)

    assert len(loads) == 2
    literature._SEMANTIC_CACHE.clear()


def test_fault_reranker_load_failure_degrades_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    literature._SEMANTIC_CACHE.clear()
    cfg = copy.deepcopy(literature._load_config())
    cfg["retrieval"]["use_dense"] = False
    cfg["retrieval"]["use_reranker"] = True
    monkeypatch.setenv("MATERIAL_AGENT_ALLOW_CPU_SEMANTIC_RETRIEVAL", "true")
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    def failed_reranker(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("reranker load failed")

    monkeypatch.setattr(literature, "BGEReranker", failed_reranker)
    components, status = literature._semantic_components(cfg)
    assert components == (None, None, None)
    assert status["degraded"] is True
    assert status["degradation_reasons"] == ["reranker_load_failed"]
    assert status["retrieval_mode"] == "bm25_only"
    literature._SEMANTIC_CACHE.clear()


def test_fault_empty_dense_search_falls_back_to_bm25(tmp_path: Path) -> None:
    index_dir = tmp_path / "empty_dense"
    index_dir.mkdir()
    np.save(index_dir / "embeddings.npy", np.zeros((0, 4), dtype=np.float32))
    (index_dir / "metadata.json").write_text(
        json.dumps({
            "count": 0,
            "dimension": 4,
            "chunk_ids": [],
            "metric": "cosine",
        }),
        encoding="utf-8",
    )

    class FixedEmbedder:
        def embed(self, texts: Any, **_kwargs: Any) -> np.ndarray:
            return np.ones((len(list(texts)), 4), dtype=np.float32)

    chunks = [{"chunk_id": 7, "text": "BM25 evidence", "source": "fixture"}]
    results, meta = hybrid_search(
        "query",
        chunks,
        [{"chunk_id": 7, "score": 1.25}],
        DenseIndex(index_dir, validate_integrity=False),
        FixedEmbedder(),  # type: ignore[arg-type]
        None,
        top_k=1,
    )
    assert len(results) == 1
    assert results[0]["chunk_id"] == 7
    assert meta["dense_candidates"] == 0
    assert meta["dense_executed"] is True
    assert meta["retrieval_mode"] == "bm25_only"


def test_fault_model_inference_exception_is_not_a_verified_answer() -> None:
    def broken_model(**_kwargs: Any) -> Any:
        raise RuntimeError("model inference failed on CUDA tensor")

    executor = ToolExecutor(
        tools={"vision_infer": broken_model},
        policies={"vision_infer": _policy()},
        retry_sleep=lambda _attempt, _backoff: None,
    )
    envelope = executor.execute("vision_infer", {"image": "fixture"})
    quality = assess_tool_quality(envelope)
    assert envelope["status"] == "error"
    assert quality.status == "failed"
    assert quality.answer_allowed is False
    assert quality.presentation_mode == "error_only"


def test_fault_production_data_access_is_blocked() -> None:
    service = MaterialsDataService(
        project_root=ROOT,
        access_mode=PRODUCTION_ACCESS_MODE,
        use_index_cache=False,
    )
    response = service.get_material_properties(
        "mp-149",
        properties=["band_gap"],
        sources=["materials_project"],
        trace_id="wp8-fault-production-access",
    )
    assert response["status"] == "blocked_by_access_policy"
    assert response["ok"] is False
    assert response["records"] == []
    assert "access_blocked" in response["warnings"]


def test_fault_axis_calibration_failure_is_trend_only() -> None:
    readiness = assess_extraction_result({
        "status": "degraded",
        "coordinate_space": "pixel",
        "calibration": {
            "x_axis_calibrated": False,
            "y_axis_calibrated": False,
        },
        "curves": [{"label": "curve_1"}],
        "degradation_reasons": ["x_axis_calibration_failed"],
    })
    assert readiness["level"] == "trend_only"
    assert readiness["evidence"]["x_axis_calibrated"] is False
    assert any(
        item["code"] == "x_axis_not_calibrated"
        for item in readiness["issues"]
    )


def test_fault_unconfirmed_legend_requires_review() -> None:
    readiness = assess_extraction_result({
        "status": "degraded",
        "coordinate_space": "real",
        "calibration": {
            "x_axis_calibrated": True,
            "y_axis_calibrated": True,
        },
        "curves": [{"label": "curve_1"}],
        "semantic_context": {
            "series_labels": ["curve_1"],
            "series_bindings": [],
        },
        "degradation_reasons": ["legend_binding_unconfirmed"],
        "review_required": True,
    })
    assert readiness["level"] == "needs_review"
    assert any(
        item["code"] == "legend_binding_unconfirmed"
        for item in readiness["issues"]
    )


def test_fault_pending_review_cannot_be_treated_as_completed(tmp_path: Path) -> None:
    db_path = tmp_path / "reviews.sqlite3"
    review = register_review(
        user_id="wp8-fault-user",
        job_id="wp8-fault-job",
        operation="matcurvs.extract",
        item_key="curve_1",
        reasons=["legend_binding_unconfirmed"],
        result_file="data/extractions/unreviewed.json",
        db_path=db_path,
    )
    loaded = get_review_readonly(review["review_id"], db_path=db_path)
    quality = assess_tool_quality({
        "status": "needs_review",
        "review_required": True,
        "result": {"curves": [{"curve_id": "curve_1"}]},
    })
    assert loaded is not None
    assert loaded["status"] == "pending"
    assert quality.status == "needs_review"
    assert quality.review_required is True
    assert quality.answer_allowed is False


def test_fault_artifact_blob_outside_store_is_rejected(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    outside = tmp_path / "outside.txt"
    outside.write_text("private", encoding="utf-8")
    assert store.resolve_blob({"path": str(outside)}) is None
    assert store.resolve_blob({"path": "../outside.txt"}) is None
    assert store.resolve_blob({"path": str(store.root / "missing.bin")}) is None


def test_fault_worker_interruption_recovers_through_durable_lease(tmp_path: Path) -> None:
    audit = run_stage18_job_recovery_audit(tmp_path / "job-audit")
    assert audit["ok"] is True
    assert audit["failed_checks"] == []
    names = {item["name"] for item in audit["checks"]}
    assert "cooperative_running_cancellation" in names
    assert "stale_lease_requeue_and_max_attempt_exhaustion" in names
    assert audit["flags"]["production_job_db_modified"] is False
