from __future__ import annotations

import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from mcp_servers import matcurvs_tool
from matcurvs_patch.vision_compat import install_qwen_vl_placeholder_compat
from matcurvs_patch import curve_count_cv


GIB = 1024 ** 3


def test_qwen_vl_placeholder_compat_avoids_embedding_boolean_index() -> None:
    """The upstream size check must count mask positions, not index embeddings."""

    class FakeInner:
        config = SimpleNamespace(image_token_id=99, video_token_id=98)

        def get_placeholder_mask(self, *args, **kwargs):
            raise AssertionError("upstream boolean-index implementation was used")

    class FakeGenerationModel:
        model = FakeInner()

    installed = install_qwen_vl_placeholder_compat(FakeGenerationModel())
    assert installed is True

    input_ids = torch.tensor([[1, 99, 99, 2]], dtype=torch.long)
    inputs_embeds = torch.zeros((1, 4, 8), dtype=torch.float32)
    image_features = torch.zeros((2, 8), dtype=torch.float32)

    image_mask, video_mask = FakeGenerationModel.model.get_placeholder_mask(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        image_features=image_features,
    )

    assert image_mask.shape == inputs_embeds.shape
    assert int(image_mask.sum().item()) == 2 * inputs_embeds.shape[-1]
    assert int(video_mask.sum().item()) == 0
    assert int(image_mask[:, :, 0].sum().item()) == 2


def test_qwen_vl_placeholder_compat_preserves_feature_mismatch_error() -> None:
    class FakeInner:
        config = SimpleNamespace(image_token_id=99, video_token_id=98)

        def get_placeholder_mask(self, *args, **kwargs):
            raise AssertionError("upstream boolean-index implementation was used")

    class FakeGenerationModel:
        model = FakeInner()

    assert install_qwen_vl_placeholder_compat(FakeGenerationModel()) is True
    input_ids = torch.tensor([[1, 99, 99, 2]], dtype=torch.long)
    inputs_embeds = torch.zeros((1, 4, 8), dtype=torch.float32)
    wrong_features = torch.zeros((3, 8), dtype=torch.float32)

    with pytest.raises(ValueError, match="tokens: 2, features 3"):
        FakeGenerationModel.model.get_placeholder_mask(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            image_features=wrong_features,
        )


def test_vision_loader_rejects_oversized_model_without_evicting_cache(
    monkeypatch,
) -> None:
    """Even after eviction, a model that cannot fit must fail before loading."""
    cached_key = str(
        matcurvs_tool.ROOT
        / "data"
        / "test-cached-vision-model"
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_VISION_CACHE",
        {cached_key: (object(), object(), "qwen3-vl-4b")},
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_VISION_RUNTIME_STATE",
        {"cuda_poisoned": False, "last_error": None},
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (3 * GIB, 24 * GIB),
            memory_allocated=lambda: 0,
        ),
        bfloat16="bfloat16",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoProcessor=object,
            Qwen2_5_VLForConditionalGeneration=object,
            Qwen3VLForConditionalGeneration=object,
        ),
    )

    with pytest.raises(RuntimeError, match="insufficient_vram"):
        matcurvs_tool._load_cached_vision_model(
            "qwen2.5-vl-7b",
            matcurvs_tool.ROOT / "missing-large-model",
            {
                "vision_vram_requirement_gib": {
                    "qwen2.5-vl-7b": 16.5,
                },
            },
        )

    assert cached_key in matcurvs_tool._VISION_CACHE


def test_poisoned_cuda_context_does_not_retry_a_cached_vision_model(
    monkeypatch,
) -> None:
    cached_key = str(
        matcurvs_tool.ROOT
        / "data"
        / "test-poisoned-vision-model"
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_VISION_CACHE",
        {cached_key: (object(), object(), "qwen3-vl-4b")},
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_VISION_RUNTIME_STATE",
        {"cuda_poisoned": True, "last_error": "device-side assert"},
    )

    with pytest.raises(RuntimeError, match="cuda_context_poisoned"):
        matcurvs_tool._load_cached_vision_model(
            "qwen3-vl-4b",
            matcurvs_tool.Path(cached_key),
            {"vision_vram_requirement_gib": {"qwen3-vl-4b": 9.0}},
        )


def test_vision_loader_reclaims_sibling_caches_before_loading(
    monkeypatch,
) -> None:
    sibling_key = str(
        matcurvs_tool.ROOT
        / "data"
        / "test-smaller-vision-model"
    )
    target_path = matcurvs_tool.ROOT / "data" / "test-target-vision-model"
    monkeypatch.setattr(
        matcurvs_tool,
        "_VISION_CACHE",
        {sibling_key: (object(), object(), "qwen3-vl-4b")},
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_VISION_RUNTIME_STATE",
        {"cuda_poisoned": False, "last_error": None},
    )
    memory_reads = iter([(8 * GIB, 24 * GIB), (11 * GIB, 24 * GIB)])

    class FakeModel:
        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

    fake_processor = object()
    fake_processor_cls = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: fake_processor
    )
    fake_model_cls = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: FakeModel()
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: next(memory_reads),
            memory_allocated=lambda: 1 * GIB,
            memory_reserved=lambda: 4 * GIB,
            empty_cache=lambda: None,
            synchronize=lambda: None,
        ),
        bfloat16="bfloat16",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoProcessor=fake_processor_cls,
            Qwen2_5_VLForConditionalGeneration=fake_model_cls,
            Qwen3VLForConditionalGeneration=fake_model_cls,
        ),
    )
    evicted: list[set[str]] = []
    monkeypatch.setattr(
        matcurvs_tool,
        "evict_cuda_caches",
        lambda *, keep=(): evicted.append(set(keep)) or ["precision_embedding"],
    )

    processor, model, name = matcurvs_tool._load_cached_vision_model(
        "qwen3-vl-4b",
        target_path,
        {"vision_vram_requirement_gib": {"qwen3-vl-4b": 9.0}},
    )

    assert processor is fake_processor
    assert isinstance(model, FakeModel)
    assert name == "qwen3-vl-4b"
    assert sibling_key not in matcurvs_tool._VISION_CACHE
    assert evicted == [{"matcurvs_vision_vl"}]


def test_vision_classifier_degrades_to_heuristic(monkeypatch, tmp_path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    image = tmp_path / "chart.png"
    image.write_bytes(b"not-used-by-fallback")
    monkeypatch.setattr(
        matcurvs_tool,
        "_load_cfg",
        lambda: {"vision_models": {"qwen3-vl-4b": str(model_dir)}},
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_load_cached_vision_model",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("insufficient_vram")
        ),
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_heuristic_chart_classification",
        lambda path: {
            "chart_type": "line chart",
            "first_level": "Unknown",
            "second_level": "Unknown",
            "confidence": 0.7,
            "reasoning": "fallback",
            "classifier": "opencv_axis_heuristic",
        },
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_VISION_RUNTIME_STATE",
        {"cuda_poisoned": False, "last_error": None},
    )

    result = matcurvs_tool.classify_chart_panel(str(image))

    assert result["status"] == "degraded"
    assert result["source"] == "opencv_axis_heuristic"
    assert result["result"]["chart_type"] == "line chart"
    assert "vision_model_unavailable" in result["result"]["degradation_reasons"]


def test_curve_count_degrades_to_cv_when_vision_is_unavailable(
    monkeypatch,
    tmp_path,
) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    image = tmp_path / "chart.png"
    image.write_bytes(b"not-used-by-cv")
    monkeypatch.setattr(
        matcurvs_tool,
        "_load_cfg",
        lambda: {"vision_models": {"qwen3-vl-4b": str(model_dir)}},
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_load_cached_vision_model",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("insufficient_vram")
        ),
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "count_chart_curves_cv",
        lambda path: {
            "tool": "count_chart_curves_cv",
            "result": {"curve_count": 4, "confidence": 0.72},
            "source": "cv_legend_long_span_hue",
            "status": "ok",
        },
    )
    monkeypatch.setattr(
        matcurvs_tool,
        "_VISION_RUNTIME_STATE",
        {"cuda_poisoned": False, "last_error": None},
    )

    result = matcurvs_tool.count_chart_curves(str(image))

    assert result["status"] == "degraded"
    assert result["result"]["curve_count"] == 4
    assert result["source"] == "cv_legend_long_span_hue"
    assert "curve_count_cv_fallback" in result["result"]["degradation_reasons"]


def test_deterministic_curve_count_yolo_detectors_stay_on_cpu(
    monkeypatch,
    tmp_path,
) -> None:
    """小型检测模型不得在共享 GPU 上留下常驻显存碎片。"""
    pytest.importorskip("matdeplot")
    image_path = tmp_path / "chart.png"
    cv2.imwrite(str(image_path), np.zeros((64, 96, 3), dtype=np.uint8))
    axis_calls: list[dict] = []
    legend_calls: list[dict] = []

    def fake_detect_axes(*args, **kwargs):
        axis_calls.append(kwargs)
        return SimpleNamespace(plot_box=None)

    def fake_detect_legends(*args, **kwargs):
        legend_calls.append(kwargs)
        return []

    monkeypatch.setattr("matdeplot.detectors.detect_axes", fake_detect_axes)
    monkeypatch.setattr("matdeplot.detectors.detect_legends", fake_detect_legends)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    curve_count_cv._axis_box(
        image,
        image_path,
        tmp_path / "axis.pt",
    )
    curve_count_cv.legend_key_count(image_path, tmp_path / "legend.pt")

    assert axis_calls
    assert axis_calls[0]["device"] == "cpu"
    assert legend_calls
    assert legend_calls[0]["device"] == "cpu"
