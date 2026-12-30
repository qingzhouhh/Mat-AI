from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from mcp_servers import matcurvs_tool
from matcurvs_patch.pipeline.extraction_pipeline import (
    ExtractionRequest,
)
from matcurvs_patch.runtime.gpu_manager import GpuManager
from matcurvs_patch.runtime.model_runtime import (
    JsonModelAdapter,
    ModelLoadRequest,
    ModelRuntime,
)


def test_model_runtime_records_cold_load_and_warm_cache_hit(tmp_path: Path) -> None:
    model_path = tmp_path / "model.json"
    model_path.write_text('{"weights": [1, 2]}', encoding="utf-8")
    adapter = JsonModelAdapter(model_path)
    runtime = ModelRuntime(history_limit=8)

    miss = runtime.load(
        ModelLoadRequest(
            model_id="test-json-model",
            source=model_path,
            device="cpu",
            adapter="json_model",
            version="v1",
            cache_key="test-json-model",
            loader=lambda: adapter.load({}),
            metadata={"format": "json"},
        )
    )
    hit = runtime.record_cache_hit(
        model_id="test-json-model",
        source=model_path,
        device="cpu",
        adapter="json_model",
        version="v1",
        cache_key="test-json-model",
        metadata={"format": "json"},
    )

    assert miss.value == {"weights": [1, 2]}
    assert miss.metadata.extra["cache_status"] == "miss"
    assert hit.version == "v1"
    assert hit.load_seconds == 0.0
    assert hit.extra["cache_status"] == "hit"
    assert runtime.get_metadata("test-json-model")["extra"]["cache_status"] == "hit"


def test_gpu_manager_accepts_injected_torch_runtime() -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (2 * 1024 ** 3, 24 * 1024 ** 3),
        )
    )
    manager = GpuManager(fake_torch)

    assert manager.available() is True
    assert manager.free_gib() == 2.0


def test_extract_curves_is_a_thin_pipeline_wrapper(monkeypatch) -> None:
    captured: dict = {}
    sentinel = {"sentinel": True}

    def fake_pipeline(request, bindings):
        captured["request"] = request
        captured["bindings"] = bindings
        return sentinel

    monkeypatch.setattr(matcurvs_tool, "run_extraction_pipeline", fake_pipeline)
    result = matcurvs_tool.extract_curves(
        "chart.png",
        curve_count_source="vision",
        pixel_only=True,
        output_id="demo",
        curve_count=3,
        marker_hints=[[1.0, 2.0]],
        progress_file="progress.json",
    )

    assert result is sentinel
    assert captured["request"] == ExtractionRequest(
        image_path="chart.png",
        curve_count_source="vision",
        pixel_only=True,
        output_id="demo",
        curve_count=3,
        marker_hints=[[1.0, 2.0]],
        progress_file="progress.json",
    )
    assert captured["bindings"].load_cfg is matcurvs_tool._load_cfg
    assert captured["bindings"].build_chain is matcurvs_tool._build_chain
