from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from matcurvs_patch.runtime.model_arbitration import (
    ArbitrationPolicy,
    EvidenceArbitrator,
)
from matcurvs_patch.runtime.model_contracts import (
    ModelInferenceRequest,
    ModelInferenceResult,
    ModelIntegrityError,
    ModelOutputError,
    ModelSpec,
)
from matcurvs_patch.runtime.model_registry import ModelRegistry
from matcurvs_patch.runtime.model_runtime import (
    ModelAdapter,
    ModelLoadRequest,
    ModelMetadata,
    ModelRuntime,
)
from matcurvs_patch.runtime.model_serving import (
    ModelServingRuntime,
    normalize_model_output,
)


class FakeAdapter(ModelAdapter[dict[str, Any]]):
    def __init__(
        self,
        *,
        model_id: str,
        predictor: Callable[[Any], Any],
        adapter_name: str = "fake_adapter",
    ) -> None:
        self.model_id = model_id
        self.predictor = predictor
        self.adapter_name = adapter_name
        self.load_calls = 0
        self.predict_calls = 0
        self._loaded: dict[str, Any] | None = None
        self._metadata = ModelMetadata(
            model_id=model_id,
            source="fake-source",
            device="cpu",
            adapter=adapter_name,
        )

    def load(self, config: Mapping[str, Any]) -> dict[str, Any]:
        self.load_calls += 1
        self._loaded = {"config": dict(config)}
        return self._loaded

    def predict(self, inputs: Any) -> Any:
        self.predict_calls += 1
        return self.predictor(inputs)

    def get_metadata(self) -> ModelMetadata:
        return self._metadata


def _model_fixture(
    tmp_path: Path,
    *,
    model_id: str,
    payload: bytes = b"checkpoint-bytes",
) -> tuple[Path, str, ModelSpec]:
    path = tmp_path / "models" / f"{model_id}.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    spec = ModelSpec(
        model_id=model_id,
        task="test_task",
        model_type="test",
        paths=(f"models/{path.name}",),
        sha256=digest,
        expected_bytes=len(payload),
        version="v1",
        device="cpu",
        adapter="fake_adapter",
        source_group=model_id,
    )
    return path, digest, spec


def _result(
    *,
    model_id: str,
    prediction: dict[str, Any],
    confidence: float | None,
    agreement_key: str | None = None,
    weight_sha256: str | None = None,
    source_group: str | None = None,
    status: str = "ok",
    fallback_used: bool = False,
) -> ModelInferenceResult:
    return ModelInferenceResult(
        status=status,  # type: ignore[arg-type]
        trace_id=f"trace-{model_id}",
        model_id=model_id,
        prediction=prediction,
        confidence=confidence,
        raw_confidence=confidence,
        agreement_key=agreement_key or str(prediction.get("label") or ""),
        weight_sha256=weight_sha256,
        source_group=source_group,
        output_sha256=hashlib.sha256(str(prediction).encode()).hexdigest(),
        fallback_used=fallback_used,
        attempts=[{"source_group": model_id}],
    )


def test_registry_and_runtime_verify_sha256_before_loading(tmp_path: Path) -> None:
    path, digest, spec = _model_fixture(tmp_path, model_id="good")
    registry = ModelRegistry([spec], root=tmp_path)
    resolved = registry.require_resolved("good", verify_hash=True)

    assert resolved.ok is True
    assert resolved.verified is True
    assert resolved.actual_sha256 == digest
    assert Path(str(resolved.path)) == path

    bad_spec = ModelSpec(
        model_id="bad",
        task="test_task",
        paths=spec.paths,
        sha256="0" * 64,
        expected_bytes=spec.expected_bytes,
        device="cpu",
        adapter="fake_adapter",
    )
    bad_registry = ModelRegistry([bad_spec], root=tmp_path)
    health = bad_registry.verify_all(verify_hash=True)
    assert health["ok"] is False
    assert health["summary"] == {"hash_mismatch": 1}

    runtime = ModelRuntime(history_limit=4)
    loader_calls: list[bool] = []
    with pytest.raises(ModelIntegrityError) as exc_info:
        runtime.load(
            ModelLoadRequest(
                model_id="bad",
                source=path,
                cache_key="bad",
                expected_sha256="0" * 64,
                loader=lambda: loader_calls.append(True),
            )
        )
    assert exc_info.value.code == "model_hash_mismatch"
    assert loader_calls == []
    assert runtime.stats()["cache"]["cold_load_failures"] == 1


def test_serving_runtime_records_cold_and_warm_latency_and_trace(
    tmp_path: Path,
) -> None:
    _, digest, spec = _model_fixture(tmp_path, model_id="cached")
    registry = ModelRegistry([spec], root=tmp_path)
    adapter = FakeAdapter(
        model_id="cached",
        predictor=lambda inputs: {
            "curve_count": 3,
            "confidence": 0.91,
            "echo": inputs["value"],
        },
    )
    runtime = ModelRuntime(history_limit=16)
    serving = ModelServingRuntime(registry, model_runtime=runtime)
    serving.register_adapter("cached", adapter, spec=spec)

    first = serving.infer(
        ModelInferenceRequest(
            model_id="cached",
            inputs={"value": 7},
            request_id="req-cold",
            task_id="task-1",
        )
    )
    second = serving.infer(
        ModelInferenceRequest(
            model_id="cached",
            inputs={"value": 7},
            request_id="req-warm",
            task_id="task-1",
        )
    )

    assert first.status == "ok"
    assert first.cache_hit is False
    assert first.weight_sha256 == digest
    assert first.weight_verified is True
    assert first.prediction["curve_count"] == 3
    assert second.status == "ok"
    assert second.cache_hit is True
    assert adapter.load_calls == 1
    assert adapter.predict_calls == 2
    assert runtime.stats()["cache"]["cold_loads"] == 1
    assert runtime.stats()["cache"]["warm_hits"] == 1

    serving_stats = serving.stats()
    assert serving_stats["cache_misses"] == 1
    assert serving_stats["cache_hits"] == 1
    assert serving_stats["latency_ms"]["cold"]["count"] == 1
    assert serving_stats["latency_ms"]["warm"]["count"] == 1
    assert serving_stats["load_latency_ms"]["warm"]["avg_ms"] == 0.0

    trace = serving.get_trace(first.trace_id)
    assert trace is not None
    assert trace["request_id"] == "req-cold"
    assert trace["task_id"] == "task-1"
    assert trace["model_id"] == "cached"
    assert trace["weight_sha256"] == digest
    assert trace["cache_hit"] is False
    assert trace["error"] is None
    assert trace["review_required"] is False
    assert len(trace["input_sha256"]) == 64
    assert len(trace["output_sha256"]) == 64


def test_output_normalizer_handles_arrays_and_rejects_invalid_values() -> None:
    normalized = normalize_model_output(
        {
            "values": np.asarray([[1, 2], [3, 4]], dtype=np.int32),
            "confidence": 1.2,
        }
    )

    assert normalized.prediction["values"] == [[1, 2], [3, 4]]
    assert normalized.confidence == 1.0
    assert "confidence_clipped_to_unit_interval" in normalized.warnings

    with pytest.raises(ModelOutputError):
        normalize_model_output(None)
    with pytest.raises(ModelOutputError):
        normalize_model_output({"bad": object()})
    with pytest.raises(ModelOutputError):
        normalize_model_output({"bad": float("nan")})


def test_model_failures_are_explicit_errors_not_successes(tmp_path: Path) -> None:
    _, _, spec = _model_fixture(tmp_path, model_id="failing")
    registry = ModelRegistry([spec], root=tmp_path)
    adapter = FakeAdapter(
        model_id="failing",
        predictor=lambda _inputs: (_ for _ in ()).throw(
            RuntimeError("insufficient_vram")
        ),
    )
    serving = ModelServingRuntime(registry, model_runtime=ModelRuntime())
    serving.register_adapter("failing", adapter, spec=spec)

    result = serving.infer(
        ModelInferenceRequest(model_id="failing", inputs={"image": "demo.png"})
    )

    assert result.status == "error"
    assert result.prediction == {}
    assert result.confidence is None
    assert result.error is not None
    assert result.error["code"] == "gpu_insufficient_memory"
    assert result.error["error_class"] == "gpu"


def test_gpu_health_is_checked_before_adapter_load(tmp_path: Path) -> None:
    _, _, spec = _model_fixture(tmp_path, model_id="cuda-model")
    cuda_spec = ModelSpec(
        model_id=spec.model_id,
        task=spec.task,
        paths=spec.paths,
        sha256=spec.sha256,
        expected_bytes=spec.expected_bytes,
        device="cuda:0",
        adapter=spec.adapter,
    )
    registry = ModelRegistry([cuda_spec], root=tmp_path)
    adapter = FakeAdapter(model_id="cuda-model", predictor=lambda _inputs: {})
    serving = ModelServingRuntime(
        registry,
        model_runtime=ModelRuntime(),
        cuda_available=lambda: False,
        cuda_poisoned=lambda: False,
    )
    serving.register_adapter("cuda-model", adapter, spec=cuda_spec)

    unavailable = serving.infer(
        ModelInferenceRequest(model_id="cuda-model", inputs={})
    )
    assert unavailable.status == "error"
    assert unavailable.error is not None
    assert unavailable.error["code"] == "gpu_unavailable"
    assert adapter.load_calls == 0

    poisoned_serving = ModelServingRuntime(
        registry,
        model_runtime=ModelRuntime(),
        cuda_available=lambda: True,
        cuda_poisoned=lambda: True,
    )
    poisoned_serving.register_adapter("cuda-model", adapter, spec=cuda_spec)
    poisoned = poisoned_serving.infer(
        ModelInferenceRequest(model_id="cuda-model", inputs={})
    )
    assert poisoned.status == "error"
    assert poisoned.error is not None
    assert poisoned.error["code"] == "gpu_context_poisoned"
    assert poisoned.review_required is True
    assert adapter.load_calls == 0


def test_fallback_records_primary_failure_and_lowers_confidence(
    tmp_path: Path,
) -> None:
    _, _, primary_spec = _model_fixture(tmp_path, model_id="primary")
    _, _, fallback_spec = _model_fixture(tmp_path, model_id="fallback")
    registry = ModelRegistry([primary_spec, fallback_spec], root=tmp_path)
    primary_adapter = FakeAdapter(
        model_id="primary",
        predictor=lambda _inputs: (_ for _ in ()).throw(RuntimeError("broken")),
    )
    fallback_adapter = FakeAdapter(
        model_id="fallback",
        predictor=lambda _inputs: {"label": "curve", "confidence": 0.9},
    )
    serving = ModelServingRuntime(registry, model_runtime=ModelRuntime())
    serving.register_adapter("primary", primary_adapter, spec=primary_spec)
    serving.register_adapter("fallback", fallback_adapter, spec=fallback_spec)

    result = serving.infer_with_fallback(
        ModelInferenceRequest(model_id="primary", inputs={"x": 1}, request_id="req-fb"),
        [ModelInferenceRequest(model_id="fallback", inputs={"x": 1})],
    )

    assert result.status == "degraded"
    assert result.model_id == "fallback"
    assert result.fallback_used is True
    assert result.fallback_from == "primary"
    assert result.fallback_reason == "model_inference_failed"
    assert result.raw_confidence == 0.9
    assert result.confidence == pytest.approx(0.81)
    assert result.confidence_adjustment == pytest.approx(-0.09)
    assert len(result.attempts) == 2
    assert result.attempts[0]["status"] == "error"
    assert result.attempts[0]["error"]["code"] == "model_inference_failed"
    assert serving.stats()["fallback_decisions"] == 1
    assert serving.get_trace(result.trace_id) is not None


def test_arbitrator_collapses_correlated_models_instead_of_double_voting() -> None:
    arbitrator = EvidenceArbitrator()
    correlated_a = _result(
        model_id="vl-a",
        prediction={"label": "three_curves"},
        confidence=0.95,
        agreement_key="three_curves",
        weight_sha256="a" * 64,
        source_group="shared-vlm-family",
    )
    correlated_b = _result(
        model_id="vl-b",
        prediction={"label": "three_curves"},
        confidence=0.94,
        agreement_key="three_curves",
        weight_sha256="c" * 64,
        source_group="shared-vlm-family",
    )
    independent = _result(
        model_id="rules",
        prediction={"label": "two_curves"},
        confidence=0.88,
        agreement_key="two_curves",
        weight_sha256="b" * 64,
    )

    decision = arbitrator.arbitrate([correlated_a, correlated_b, independent])

    assert decision.status == "needs_review"
    assert decision.needs_review is True
    assert decision.reason == "independent_evidence_conflict"
    assert any(
        item.startswith("correlated_evidence_collapsed:")
        for item in decision.conflicts
    )
    assert decision.consensus_share < 0.55


def test_arbitrator_uses_confidence_weighted_consensus_not_raw_majority() -> None:
    arbitrator = EvidenceArbitrator()
    low_a = _result(
        model_id="low-a",
        prediction={"label": "a"},
        confidence=0.4,
        agreement_key="a",
        weight_sha256="1" * 64,
    )
    low_b = _result(
        model_id="low-b",
        prediction={"label": "a"},
        confidence=0.4,
        agreement_key="a",
        weight_sha256="2" * 64,
    )
    strong = _result(
        model_id="strong",
        prediction={"label": "b"},
        confidence=0.95,
        agreement_key="b",
        weight_sha256="3" * 64,
    )

    decision = arbitrator.arbitrate(
        [low_a, low_b, strong],
        policy=ArbitrationPolicy(),
    )

    assert decision.status == "needs_review"
    assert decision.needs_review is True
    assert decision.selected_result == {"label": "b"}
    assert decision.conflicts.count("independent_evidence_conflict") == 1

    high_a = _result(
        model_id="high-a",
        prediction={"label": "a"},
        confidence=0.86,
        agreement_key="a",
        weight_sha256="4" * 64,
    )
    high_b = _result(
        model_id="high-b",
        prediction={"label": "a"},
        confidence=0.84,
        agreement_key="a",
        weight_sha256="5" * 64,
    )
    consensus = arbitrator.arbitrate([high_a, high_b])
    assert consensus.status == "ok"
    assert consensus.needs_review is False
    assert consensus.selected_result == {"label": "a"}
    assert consensus.confidence == pytest.approx(0.85)
    assert consensus.reason == "independent_models_agree"


def test_serving_layer_has_no_training_operations(tmp_path: Path) -> None:
    serving = ModelServingRuntime(ModelRegistry(root=tmp_path))
    public_names = {
        name for name in dir(serving)
        if not name.startswith("_")
    }
    assert not {
        "train",
        "fit",
        "finetune",
        "optimizer_step",
        "save_checkpoint",
    } & public_names
    assert "learning_rate" not in ModelInferenceRequest.__dataclass_fields__
