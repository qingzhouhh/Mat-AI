from __future__ import annotations

import asyncio
import json
import pickle
import numpy as np
import cv2
import os
import pytest
from pathlib import Path
from unittest import mock

import mcp_servers.eln as eln
from mcp_servers.property import predict_property
from mcp_servers.document_tool import (
    _matcurvs_callable,
    _caption_label,
    _caption_panel_count,
    _classify_panel,
    _collect_degradation_reasons,
    _cut_positions,
    _non_chart_caption_reason,
    _partition_figures_for_requested_family,
    _rank_figure_candidates,
    _save_curve_overlay,
    _split_box_grid,
    process_pdf_chart_workflow,
    search_pdf_document,
)
from agent.contracts import TaskContext
from agent.core import MaterialsAgent
from agent.errors import classify_exception, root_exception
from agent.tool_contracts import (
    ToolCallPolicy,
    ToolResultEnvelope,
    callable_accepts_trace_id,
    normalize_tool_result,
    policy_for_tool,
)
from agent.tool_registry import (
    LazyTool,
    load_callable_tools,
    load_registry,
    planner_tool_text,
)
from agent.trace_store import ToolTraceStore
from scripts.run_mcp_http import MCPTimeoutMiddleware


class _ConstantModel:
    def predict(self, features):
        return [1.25 for _ in range(len(features))]


def test_registry_tools_are_lazy_until_first_call() -> None:
    tools = load_callable_tools()
    tool = tools["parse_composition"]
    assert isinstance(tool, LazyTool)
    assert tool.loaded is False
    result = tool(formula="LiCoO2")
    assert tool.loaded is True
    assert result.status == "ok"
    assert result.result["molar_mass_g_mol"] > 0


def test_callable_accepts_trace_id_reads_callable_schema_resolver() -> None:
    def fixture(value: str = "ok") -> dict[str, str]:
        return {"value": value}

    fixture.input_schema = lambda: {  # type: ignore[attr-defined]
        "type": "object",
        "properties": {"trace_id": {"type": "string"}},
    }

    assert callable_accepts_trace_id(fixture) is True


def test_planner_catalog_omits_execution_policy_metadata() -> None:
    text = planner_tool_text()
    assert "extract_curves" in text
    assert '参数示例={"image_path":"plot.jpg"' in text
    assert "observed_peaks" in text
    assert "timeout=" not in text
    assert "max_attempts=" not in text
    assert "read_only=" not in text


def test_every_registered_tool_has_chinese_name_guide_and_example() -> None:
    registry = load_registry()
    tools = [
        tool
        for server in registry["servers"]
        for tool in server.get("tools", [])
    ]
    assert len(tools) >= 40

    def has_chinese(value: str) -> bool:
        return any("\u4e00" <= char <= "\u9fff" for char in value)

    for tool in tools:
        display_name = str(tool.get("display_name") or "").strip()
        description_zh = str(tool.get("description_zh") or "").strip()
        example_args = tool.get("example_args")
        assert display_name, f"{tool['name']}:missing_display_name"
        assert has_chinese(display_name), f"{tool['name']}:display_name_not_chinese"
        assert len(description_zh) >= 20, f"{tool['name']}:missing_description_zh"
        assert has_chinese(description_zh), f"{tool['name']}:description_not_chinese"
        assert isinstance(example_args, dict), f"{tool['name']}:missing_example_args"


def test_studio_tool_lab_exposes_chinese_names_guides_and_examples() -> None:
    root = Path(__file__).resolve().parents[2]
    studio = (root / "web" / "studio.html").read_text(encoding="utf-8")
    for marker in (
        "toolExampleWrap",
        "toolFillExample",
        "TOOL_CATEGORY_ZH",
        "TOOL_SERVER_ZH",
        "tool.display_name",
        "tool.description_zh",
        "tool.example_args",
        "fillToolExample",
        "toolConfirmWrap",
        "toolNeedsConfirmation",
        "requires_confirmation",
    ):
        assert marker in studio


def test_tool_transport_can_be_switched_by_environment() -> None:
    tool = load_callable_tools()["parse_composition"]
    with mock.patch.dict(
        os.environ,
        {"MATERIAL_AGENT_TOOL_TRANSPORT": "mcp_http"},
    ):
        assert tool.transport == "mcp_http"
    with mock.patch.dict(
        os.environ,
        {"MATERIAL_AGENT_TOOL_TRANSPORT": "unknown"},
    ):
        assert tool.transport == "inprocess"


def test_document_mcp_resolves_matcurvs_tools_through_shared_registry(
    monkeypatch,
) -> None:
    """PDF MCP 不得直接 import 另一个 MCP 领域模块并复制其 GPU 缓存。"""
    class FakeResult:
        def model_dump(self, *, mode):
            return {"status": "ok", "mode": mode}

    calls = []

    def fake_tool(**kwargs):
        calls.append(kwargs)
        return FakeResult()

    sentinel = fake_tool
    monkeypatch.setattr(
        "mcp_servers.document_tool._MATCURVS_CALLABLE_CACHE",
        {},
    )
    monkeypatch.setattr(
        "agent.tool_registry.load_callable_tools",
        lambda: {"classify_chart_panel": sentinel},
    )

    resolved = _matcurvs_callable("classify_chart_panel")
    assert resolved(image_path="/tmp/a.png") == {"status": "ok", "mode": "json"}
    assert calls == [{"image_path": "/tmp/a.png"}]


def test_mcp_http_transport_calls_structured_result() -> None:
    tool = load_callable_tools()["parse_composition"]
    payload = {
        "status": "ok",
        "outcome_class": "success",
        "result": {"formula": "LiCoO2", "molar_mass_g_mol": 97.873},
    }
    with mock.patch.dict(
        os.environ,
        {"MATERIAL_AGENT_TOOL_TRANSPORT": "mcp_http"},
    ), mock.patch(
        "agent.tool_registry.asyncio.run",
        side_effect=lambda coroutine: (coroutine.close() or payload),
    ):
        result = tool(formula="LiCoO2")
    assert result.status == "ok"
    assert result.result["molar_mass_g_mol"] == 97.873


def test_normalizing_a_tool_envelope_preserves_nested_error_identity() -> None:
    first = normalize_tool_result(
        "predict_property",
        {
            "status": "not_trained",
            "formula": "SiO2",
            "target": "formation_energy",
            "message": "formation_energy model is not trained",
        },
    )
    second = normalize_tool_result(
        "predict_property",
        first.model_dump(mode="json"),
    )

    assert first.status == "error"
    assert first.error is not None
    assert first.error.code == "model_not_trained"
    assert second.error is not None
    assert second.error.code == "model_not_trained"
    assert second.error.error_class == first.error.error_class
    assert second.error.retryable == first.error.retryable


def test_mcp_http_keeps_completed_result_when_session_close_raises_group(
    monkeypatch,
) -> None:
    """会话关闭异常不能覆盖已完成 tools/call 的结果。"""
    payload = {
        "status": "degraded",
        "result": {
            "n_curves": 3,
            "curves": [{"curve_index": 0}],
            "coordinate_space": "pixel",
        },
    }

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    class CloseFailingTransport:
        async def __aenter__(self):
            return object(), object()

        async def __aexit__(self, exc_type, exc, traceback):
            raise ExceptionGroup(
                "unhandled errors in a TaskGroup",
                [ConnectionError("session close failed")],
            )

    class FakeSession:
        def __init__(self, read, write):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def initialize(self):
            return None

        async def call_tool(self, name, arguments):
            assert name == "extract_curves_precision"
            assert arguments["curve_count"] == 3
            text = type("TextContent", (), {"text": json.dumps(payload)})()
            return type(
                "CallToolResult",
                (),
                {"structured_content": None, "content": [text]},
            )()

    monkeypatch.setattr("httpx2.AsyncClient", FakeAsyncClient)
    monkeypatch.setattr(
        "mcp.client.streamable_http.streamable_http_client",
        lambda *args, **kwargs: CloseFailingTransport(),
    )
    monkeypatch.setattr("mcp.ClientSession", FakeSession)

    tool = LazyTool(
        name="extract_curves_precision",
        module="mcp_servers.matcurvs_tool",
        callable_name="extract_curves_precision",
        server="matcurvs",
        port=8105,
        http_path="/mcp",
        read_only=False,
    )
    result = tool._call_http(curve_count=3)
    assert result.status == "degraded"
    assert result.result["n_curves"] == 3


def test_exception_groups_are_unwrapped_to_actionable_error() -> None:
    grouped = ExceptionGroup(
        "outer task group",
        [ExceptionGroup("inner task group", [ConnectionError("Connection refused")])],
    )

    root = root_exception(grouped)
    classified = classify_exception(grouped)

    assert isinstance(root, ConnectionError)
    assert classified.code == "service_unavailable"
    assert classified.retryable is True
    assert "ExceptionGroup" not in classified.detail
    assert "Connection refused" in classified.detail


def test_shared_model_servers_do_not_silently_fallback_in_auto_mode() -> None:
    shared = LazyTool(
        name="extract_curves",
        module="mcp_servers.matcurvs_tool",
        callable_name="extract_curves",
        server="matcurvs",
        port=8105,
        http_path="/mcp",
        read_only=True,
    )
    environment = {
        "MATERIAL_AGENT_TOOL_TRANSPORT": "auto",
        "MATERIAL_AGENT_SHARED_ONLY_SERVERS": "materials-literature,matcurvs",
    }
    with mock.patch.dict(os.environ, environment), mock.patch.object(
        shared,
        "_call_http",
        side_effect=RuntimeError("shared server unavailable"),
    ):
        with pytest.raises(RuntimeError, match="shared server unavailable"):
            shared(image_path="sample.jpg")
    assert shared.loaded is False


def test_lightweight_server_can_still_fallback_in_auto_mode() -> None:
    lightweight = LazyTool(
        name="parse_composition",
        module="mcp_servers.structure_tool",
        callable_name="parse_composition",
        server="materials-structure",
        port=8109,
        http_path="/mcp",
        read_only=True,
    )
    environment = {
        "MATERIAL_AGENT_TOOL_TRANSPORT": "auto",
        "MATERIAL_AGENT_SHARED_ONLY_SERVERS": "materials-literature,matcurvs",
    }
    with mock.patch.dict(os.environ, environment), mock.patch.object(
        lightweight,
        "_call_http",
        side_effect=RuntimeError("http unavailable"),
    ), mock.patch.object(
        lightweight,
        "load",
        return_value=lambda **kwargs: {"local": True, **kwargs},
    ):
        result = lightweight(formula="NaCl")
    assert result == {"local": True, "formula": "NaCl"}


def test_all_registered_mcp_tools_publish_strict_output_schema() -> None:
    registry = load_registry()

    async def inspect() -> tuple[int, list[str]]:
        import importlib

        failures = []
        count = 0
        for server in registry["servers"]:
            module = importlib.import_module(server["module"])
            tools = await module.mcp.list_tools()
            count += len(tools)
            for tool in tools:
                schema = tool.output_schema or {}
                if schema.get("title") != "ToolResultEnvelope":
                    failures.append(f"{tool.name}:missing_envelope")
                if schema.get("additionalProperties") is not False:
                    failures.append(f"{tool.name}:not_strict")
        return count, failures

    count, failures = asyncio.run(inspect())
    expected_count = sum(len(server["tools"]) for server in registry["servers"])
    assert count == expected_count
    assert failures == []


def test_matcurvs_source_resolution_ignores_unreadable_candidates(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from matcurvs_patch import runtime_paths

    inaccessible = tmp_path / "inaccessible" / "matcurvs"
    source = inaccessible / "src"
    original_is_dir = Path.is_dir

    def guarded_is_dir(path: Path) -> bool:
        if str(path).startswith(str(inaccessible)):
            raise PermissionError(13, "Permission denied", str(path))
        return original_is_dir(path)

    for name in (
        "MATCURVS_SRC",
        "MATDEPLOT_SRC",
        "MATCURVS_REPO_DIR",
        "MATCURVS_ROOT",
        "MATCURVS_REPO",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(runtime_paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runtime_paths, "LEGACY_MATCURVS_ROOT", inaccessible)
    monkeypatch.setattr(Path, "is_dir", guarded_is_dir)

    assert not runtime_paths._is_readable_directory(source)
    assert runtime_paths.resolve_matcurvs_source() is None
    assert runtime_paths.ensure_matcurvs_import_path(inaccessible) is None


def test_result_envelope_distinguishes_failure_and_low_confidence() -> None:
    missing = normalize_tool_result(
        "extract_curves",
        {
            "status": "error",
            "result": {"error": "image_not_found"},
        },
    )
    assert missing.outcome_class == "recognition_failure"
    assert missing.error is not None
    assert missing.error.retryable is False

    low = normalize_tool_result(
        "count_chart_curves",
        {
            "status": "needs_review",
            "result": {"curve_count": 4, "confidence": 0.42},
        },
    )
    assert low.outcome_class == "low_confidence"
    assert low.review_required is True
    assert low.confidence == 0.42
    assert low.error is None

    review_with_detail = normalize_tool_result(
        "analyze_curve_file",
        {
            "status": "needs_review",
            "result": {
                "status": "insufficient_input",
                "error": "missing current_a",
            },
        },
    )
    assert review_with_detail.status == "needs_review"
    assert review_with_detail.review_required is True
    assert review_with_detail.error is None
    assert review_with_detail.result["error"] == "missing current_a"


def test_result_envelope_reads_nested_calibration_confidence() -> None:
    degraded = normalize_tool_result(
        "extract_curves",
        {
            "status": "degraded",
            "result": {
                "calibration": {
                    "calibration_confidence": 0.561,
                    "fully_calibrated": True,
                }
            },
        },
    )
    assert degraded.confidence == 0.561
    assert degraded.review_required is True


def test_side_effect_tool_does_not_retry_without_idempotency_key(
    tmp_path: Path,
) -> None:
    agent = MaterialsAgent()
    agent.trace_store = ToolTraceStore(tmp_path / "trace.db")
    agent.current_trace_id = "trace_contract"
    agent.current_context = TaskContext(
        "contract",
        "session",
        "task",
    )
    calls = []
    policy = ToolCallPolicy(
        timeout_seconds=10,
        max_attempts=3,
        retry_backoff_seconds=0,
        retryable_outcomes=frozenset({"model_failure"}),
        read_only=False,
        idempotent=True,
    )

    def transient_write(**kwargs):
        calls.append(kwargs)
        return {
            "status": "error",
            "error": "temporarily_unavailable",
            "error_class": "model_unavailable",
            "retryable": True,
        }

    agent.register("write_tool", transient_write, policy=policy)
    result = agent._call_tool("write_tool", value=1)
    assert len(calls) == 1
    assert result["attempts"] == 1
    trace = agent.trace_store.get_trace("trace_contract")
    assert len(trace) == 1
    assert trace[0]["tool_name"] == "write_tool"
    assert trace[0]["duration_ms"] >= 0


def test_idempotent_side_effect_can_retry_when_key_is_present() -> None:
    agent = MaterialsAgent()
    calls = []
    policy = ToolCallPolicy(
        timeout_seconds=10,
        max_attempts=2,
        retry_backoff_seconds=0,
        retryable_outcomes=frozenset({"model_failure"}),
        read_only=False,
        idempotent=True,
    )

    def eventually_succeeds(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {
                "status": "error",
                "error": "temporarily_unavailable",
                "error_class": "model_unavailable",
                "retryable": True,
            }
        return {"status": "ok", "result": {"written": True}}

    agent.register(
        "write_tool",
        eventually_succeeds,
        policy=policy,
    )
    result = agent._call_tool(
        "write_tool",
        idempotency_key="write-001",
    )
    assert len(calls) == 2
    assert result["attempts"] == 2
    assert result["status"] == "ok"
    assert isinstance(result["tool"], str)
    assert result["schema_version"] == "1.0"


def test_eln_idempotency_replay_and_conflict(tmp_path: Path) -> None:
    database = tmp_path / "eln.db"
    with mock.patch.object(eln, "DB_PATH", database):
        record = {
            "idempotency_key": "experiment-001",
            "project_id": "project",
            "sample_id": "sample",
            "title": "Sintering",
            "formula": "LiCoO2",
        }
        first = eln.record_experiment(record)
        second = eln.record_experiment(record)
        conflict = eln.record_experiment({**record, "title": "Different"})
        assert first["status"] == "ok"
        assert second["result"]["idempotent_replay"] is True
        assert (
            second["result"]["experiment_id"]
            == first["result"]["experiment_id"]
        )
        assert conflict["error"] == "idempotency_conflict"

        approval = {
            "experiment_id": first["result"]["experiment_id"],
            "action": "submit",
            "decision": "approved",
            "idempotency_key": "approval-001",
        }
        approved = eln.record_approval(**approval)
        replay = eln.record_approval(**approval)
        assert approved["status"] == "ok"
        assert replay["result"]["idempotent_replay"] is True
        assert replay["result"]["approval_id"] == approved["result"]["approval_id"]


def test_policy_defaults_are_explicit_for_every_tool() -> None:
    registry = load_registry()
    seen = set()
    for server in registry["servers"]:
        for tool in server["tools"]:
            policy = policy_for_tool(tool)
            assert policy.timeout_seconds > 0
            assert policy.max_attempts >= 1
            if not tool.get("read_only", True) and not tool.get("idempotent"):
                assert policy.max_attempts == 1
            seen.add(tool["name"])
    expected_count = sum(len(server["tools"]) for server in registry["servers"])
    assert len(seen) == expected_count


def test_mcp_middleware_uses_per_tool_timeout() -> None:
    async def slow_app(scope, receive, send):
        await asyncio.sleep(0.2)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    body = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "slow_tool", "arguments": {}},
    }).encode()

    async def run() -> list[dict]:
        messages = [{
            "type": "http.request",
            "body": body,
            "more_body": False,
        }]
        sent = []

        async def receive():
            return messages.pop(0)

        async def send(message):
            sent.append(message)

        middleware = MCPTimeoutMiddleware(
            slow_app,
            timeout_seconds=5.0,
            tool_timeouts={"slow_tool": 0.05},
        )
        await middleware(
            {"type": "http", "method": "POST"},
            receive,
            send,
        )
        return sent

    sent = asyncio.run(run())
    assert sent[0]["status"] == 504


def test_image_path_detection_supports_hyphenated_upload_dir(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "web-chat-user"
    upload_dir.mkdir()
    image = upload_dir / "upload_curve.jpg"
    image.write_bytes(b"image")
    question = f"分析一下这个图\n附件路径：{image}"
    assert MaterialsAgent._detect_image_request(question) == str(image)


def test_structure_figure_caption_is_rejected_before_panel_extraction() -> None:
    caption = (
        "Figure 2. The top and side views of final structure of 2D "
        "a) Zn-BHT, b) Sc-BHT after structural relaxation."
    )
    assert _non_chart_caption_reason(caption) == "structure_views"
    assert _non_chart_caption_reason(
        "Figure 5. Discharge voltage versus cycle number."
    ) is None
    assert _non_chart_caption_reason(
        "Figure 2. Li+ transport trajectory in various antisite structures "
        "in LiMn0.5Fe0.375Mg0.125BO3 based on NEB calculations."
    ) == "structure_model"
    assert _non_chart_caption_reason(
        "Figure 4. (a) Diffusivities as a function of voltage. "
        "(b) Schematic of the measurement cell."
    ) is None


def test_body_text_figure_reference_is_not_a_caption() -> None:
    assert _caption_label(
        "Figure 1a–b presents the stable structures of S8/Li2Sn."
    ) is None
    assert _caption_label(
        "Figure 3. Voltage profiles for Li7Ti5O12 of different sizes."
    ) == "3"


def test_caption_panel_count_handles_compact_and_range_labels() -> None:
    assert _caption_panel_count(
        "Figure 5. (a) Rate capability; (b) voltage profiles; "
        "(c) cycling; (d) EIS; (e–h) band structures."
    ) == 8
    assert _caption_panel_count(
        "Figure 5. Voltage plateaus of a) Co-BHT, b) Ni-BHT and c) Cu-BHT."
    ) == 3


def test_requested_family_filters_explicitly_different_figures() -> None:
    figures = [
        {
            "label": "3",
            "page": 4,
            "chart_family": "GCD",
            "chart_families": ["GCD"],
        },
        {
            "label": "4",
            "page": 5,
            "chart_family": "DOS",
            "chart_families": ["DOS"],
        },
        {
            "label": "5",
            "page": 6,
            "chart_family": "Generic",
            "chart_families": ["Generic"],
        },
    ]
    selected, skipped = _partition_figures_for_requested_family(
        figures,
        "XRD",
    )
    assert [figure["label"] for figure in selected] == ["5"]
    assert [figure["label"] for figure in skipped] == ["3", "4"]


def test_pdf_single_workflow_rejects_explicit_figure_family_mismatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 fixture")
    destination = tmp_path / "out"
    figures = [{
        "figure_id": "p6_f5",
        "label": "5",
        "page": 6,
        "caption": "Figure 5. Calculated voltage plateaus of a) Co-BHT.",
        "path": str(tmp_path / "figure.png"),
        "source_kind": "raster_page_render",
        "chart_family": "GCD",
        "chart_families": ["GCD"],
        "chart_family_confidence": 0.9,
        "line_panels": [{"panel_id": "p6_f5_1"}],
        "panels": [{"panel_id": "p6_f5_1"}],
    }]
    monkeypatch.setattr(
        "mcp_servers.document_tool.extract_pdf_document",
        lambda *args, **kwargs: {
            "status": "ok",
            "backend": "pymupdf_fallback",
            "pages": 6,
            "manifest_file": str(destination / "document.json"),
        },
    )
    monkeypatch.setattr(
        "mcp_servers.document_tool.search_pdf_document",
        lambda *args, **kwargs: {"results": []},
    )
    monkeypatch.setattr(
        "mcp_servers.document_tool.find_pdf_figures",
        lambda *args, **kwargs: {"status": "ok", "figures": figures},
    )

    result = process_pdf_chart_workflow(
        str(pdf),
        query="提取 XRD 曲线",
        figure_label="5",
        output_dir=str(destination),
        requested_family="XRD",
    )

    assert result["status"] == "needs_selection"
    assert result["selection_status"] == "no_matching_figure"
    assert result["requested_family"] == "XRD"
    assert result["rejected_figure"]["label"] == "5"
    assert result["figures_requested"] == 0


def test_colored_background_plot_is_routed_as_line_chart(tmp_path: Path) -> None:
    image = np.full((220, 360, 3), (220, 245, 235), dtype=np.uint8)
    cv2.rectangle(image, (55, 25), (335, 190), (20, 20, 20), 2)
    cv2.line(image, (55, 190), (335, 190), (20, 20, 20), 2)
    cv2.line(image, (55, 25), (55, 190), (20, 20, 20), 2)
    cv2.line(image, (60, 170), (330, 45), (20, 60, 180), 3)
    path = tmp_path / "colored_plot.png"
    cv2.imwrite(str(path), image)

    classification = _classify_panel(str(path))

    assert classification["chart_type"] == "line_chart"
    assert classification["longest_horizontal_ratio"] >= 0.55
    assert classification["longest_vertical_ratio"] >= 0.55


def test_pdf_argument_parser_ignores_old_figure_from_history() -> None:
    prompt = (
        "会话历史：\nassistant: 已定位 Figure 2 结构示意图\n\n"
        "当前问题：pdf提取曲线"
    )
    current = MaterialsAgent._current_request_text(prompt)
    assert current == "pdf提取曲线"
    assert MaterialsAgent._pdf_selection_args(current) == {}


def test_panel_cut_positions_are_unique_when_windows_overlap() -> None:
    ink = np.zeros((24, 14), dtype=np.uint8)
    ink[:, 5] = 200
    box = (0, 0, 14, 24)

    cuts = _cut_positions(ink, box, axis="x", parts=4)

    assert len(cuts) == 3
    assert len(set(cuts)) == 3
    assert cuts == sorted(cuts)
    assert all(0 < value < box[2] for value in cuts)


def test_panel_grid_falls_back_to_intact_box_instead_of_index_error() -> None:
    ink = np.zeros((20, 20), dtype=np.uint8)
    narrow = (0, 0, 18, 18)
    assert _split_box_grid(ink, narrow, 4) == [narrow]

    # A square box still returns a list even when cut windows collide; it must
    # never raise IndexError on a captioned compound figure.
    crops = _split_box_grid(ink, (0, 0, 90, 90), 6)
    assert crops
    assert all(isinstance(item, tuple) and len(item) == 4 for item in crops)


def test_image_answer_formatter_groups_scientific_sections_without_rewriting() -> None:
    raw = "\n".join([
        "结论：这是一张 XRD 谱图。",
        "MatCurvs 检测到 3 条曲线。",
        "提取来源：matcurvs_lite；坐标空间：x_real_y_pixel。",
        "材料/谱图信息：XRD；图例/标注：Co-BHT。",
        "Co-BHT：检测到 3 个候选峰，25.674°、33.660°、48.071°。",
        "x 轴可读刻度范围：10~80；x 轴已恢复真实物理坐标。",
        "规则质量分（非概率）：0.820。",
        "已生成 extraction.json、逐曲线 CSV 和 XLSX。",
        "限制：y 轴仍是像素坐标。",
        "[来源: extract_curves]",
    ])

    structured = MaterialsAgent._structure_image_answer(raw)

    headings = [
        "## 图谱结论",
        "## 材料与图例",
        "## 曲线与峰位",
        "## 方法与证据",
        "## 坐标与标定",
        "## 可靠性与限制",
        "## 数据与下载",
    ]
    positions = [structured.index(heading) for heading in headings]
    assert positions == sorted(positions)
    for original in raw.splitlines()[:-1]:
        assert original in structured
    assert structured.splitlines()[-1] == "[来源: extract_curves]"


def test_pdf_search_query_removes_paths_and_generic_instructions() -> None:
    prompt = (
        "简要总结一下这个pdf，并提取pdf中的曲线，验证合理性\n"
        "附件路径：/workspace/Mat-AI/"
        "data/uploads/web-chat-user/upload_fixture.pdf"
    )
    query = MaterialsAgent._pdf_search_query(prompt)
    assert "附件路径" not in query
    assert ".pdf" not in query.lower()
    assert "验证合理性" not in query
    assert "曲线" in query


def test_pdf_batch_answer_uses_figure_label_field() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._pdf_evidence_answer([{
        "tool": "process_pdf_document_figures",
        "result": {
            "status": "degraded",
            "result": {
                "status": "degraded",
                "document_summary": {
                    "title": "Fixture paper",
                    "pages": 13,
                },
                "figures": [{
                    "figure_label": "3",
                    "page": 4,
                    "status": "degraded",
                    "panels": [{"n_curves": 3}],
                }],
            },
        },
    }])
    assert "Figure 3" in answer
    assert "Figure None" not in answer


def test_pdf_requested_family_is_explicit_not_forced_by_generic_curve_request() -> None:
    assert MaterialsAgent._requested_pdf_family("提取上传 PDF 中的 XRD 曲线") == "XRD"
    assert MaterialsAgent._requested_pdf_family("提取上传 PDF 中的曲线") is None
    history_prompt = (
        "会话历史：\nuser: 提取 XRD\n\n"
        "当前问题：提取这个 PDF 中的曲线"
    )
    assert MaterialsAgent._requested_pdf_family(history_prompt) is None


def test_pdf_batch_answer_explains_requested_family_was_not_mislabeled() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._pdf_evidence_answer([{
        "tool": "process_pdf_document_figures",
        "result": {
            "status": "needs_selection",
            "result": {
                "status": "needs_selection",
                "selection_status": "no_matching_figure",
                "requested_family": "XRD",
                "document_summary": {
                    "title": "Fixture paper",
                    "pages": 6,
                },
                "figures": [],
                "available_figures": [{
                    "figure_label": "5",
                    "page": 6,
                    "chart_families": ["GCD"],
                }],
            },
        },
    }])
    assert "未在文档中发现明确的 XRD" in answer
    assert "没有把其他类型曲线误当作 XRD" in answer
    assert "Figure 5" in answer
    assert "GCD" in answer


def test_pdf_single_figure_answer_does_not_relist_rejected_figure_as_other() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._pdf_evidence_answer([{
        "tool": "process_pdf_chart_workflow",
        "result": {
            "status": "needs_selection",
            "result": {
                "status": "needs_selection",
                "selection_status": "no_matching_figure",
                "requested_family": "XRD",
                "document_summary": {
                    "title": "Fixture paper",
                    "pages": 6,
                },
                "rejected_figure": {
                    "label": "5",
                    "page": 6,
                    "chart_families": ["GCD"],
                    "line_panels": 3,
                },
                "available_figures": [
                    {
                        "label": "3",
                        "page": 4,
                        "chart_families": ["AdsorptionEnergy"],
                        "line_panels": 2,
                    },
                    {
                        "label": "5",
                        "page": 6,
                        "chart_families": ["GCD"],
                        "line_panels": 3,
                    },
                ],
            },
        },
    }])
    assert "Figure 5（第6页）的图型为 GCD，不是 XRD" in answer
    assert "PDF 中已定位的其他曲线图（均非 XRD）：Figure 3" in answer
    assert "Figure 5" not in answer.split("均非 XRD）：", 1)[1]


def test_pdf_batch_answer_reports_no_matching_panel_with_available_figures() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._pdf_evidence_answer([{
        "tool": "process_pdf_document_figures",
        "result": {
            "status": "needs_selection",
            "result": {
                "status": "needs_selection",
                "selection_status": "no_matching_panel_after_extraction",
                "requested_family": "XRD",
                "document_summary": {
                    "title": "Fixture paper",
                    "pages": 13,
                },
                "figures": [{
                    "figure_label": "4",
                    "page": 5,
                    "panels": [{"n_curves": 1}],
                }],
                "available_figures": [
                    {
                        "figure_label": "3",
                        "page": 4,
                        "chart_families": ["GCD"],
                    },
                    {
                        "figure_label": "4",
                        "page": 5,
                        "chart_families": ["Generic"],
                    },
                ],
            },
        },
    }])
    assert "未在文档中发现明确的 XRD" in answer
    assert "PDF 中已定位的曲线图（均非 XRD）" in answer
    assert "Figure 3（第4页，GCD）" in answer


def test_pdf_figure_ranking_prefers_simple_chart_intent() -> None:
    figures = [
        {
            "label": "2",
            "page": 3,
            "caption": "Li transport trajectory in antisite structures",
            "line_panels": [],
        },
        {
            "label": "3",
            "page": 4,
            "caption": "Voltage profiles and capacity curves",
            "line_panels": [{"panel_id": "p3"}],
        },
        {
            "label": "5",
            "page": 7,
            "caption": "Electrochemical characterization with voltage and cycling",
            "line_panels": [{"panel_id": str(index)} for index in range(4)],
        },
    ]
    ranked = _rank_figure_candidates(
        figures,
        "提取上传 PDF 中的曲线",
        [],
    )
    assert ranked[0]["figure"]["label"] == "3"


def test_pdf_panel_overlay_is_saved(tmp_path: Path) -> None:
    image_path = tmp_path / "panel.png"
    cv2.imwrite(
        str(image_path),
        np.full((80, 120, 3), 255, dtype=np.uint8),
    )
    result_path = tmp_path / "panel.json"
    result_path.write_text(json.dumps({
        "extraction": {
            "result": {
                "curves": [{
                    "label": "1",
                    "pixel_points": [[10, 20], [30, 40], [50, 30]],
                }]
            }
        }
    }), encoding="utf-8")
    output = _save_curve_overlay(
        str(image_path),
        str(result_path),
        tmp_path / "overlay.png",
    )
    assert output is not None
    assert Path(output).is_file()


def test_pdf_page_search_returns_result_payload(tmp_path: Path) -> None:
    manifest = tmp_path / "document.json"
    manifest.write_text(json.dumps({
        "source": "paper.pdf",
        "backend": "pymupdf",
        "page_text": [
            {"page": 1, "text": "Voltage profiles and capacity curves."},
            {"page": 2, "text": "Crystal structure discussion."},
        ],
    }), encoding="utf-8")
    result = search_pdf_document(
        str(manifest),
        "voltage capacity",
        top_k=2,
    )
    assert result is not None
    assert result["status"] == "ok"
    assert result["results"]


def test_pdf_degradation_reasons_keep_machine_codes_only() -> None:
    reasons = _collect_degradation_reasons(
        {"degradation_reasons": ["official_checkpoint_missing", "图例绑定失败"]},
        {"result": {"degradation_reasons": ["x_axis_calibration_failed"]}},
        ["中文 warning 不应进入机器码列表"],
        "curve_count_unconfirmed",
    )
    assert reasons == [
        "official_checkpoint_missing",
        "x_axis_calibration_failed",
        "curve_count_unconfirmed",
    ]


def test_large_tool_trace_is_truncated_as_valid_json(tmp_path: Path) -> None:
    store = ToolTraceStore(tmp_path / "trace.db")
    trace_id = "trace_large"
    store.record(
        trace_id=trace_id,
        user_id="contract",
        session_id="session",
        task_id="task",
        step_id=1,
        tool_name="large_tool",
        tool_version="1.0",
        attempt=1,
        max_attempts=1,
        started_at="2026-12-13T00:00:00+00:00",
        duration_ms=1.0,
        status="ok",
        outcome_class="success",
        error_code=None,
        error_class=None,
        retryable=False,
        retry_reason=None,
        fallback_tool=None,
        fallback_reason=None,
        confidence=None,
        review_required=False,
        input_hash="input",
        output_hash="output",
        result={"curves": ["x" * 70000]},
    )
    rows = store.get_trace(trace_id)
    assert rows[0]["result_json"]["truncated"] is True
    assert rows[0]["result_json"]["original_chars"] > 50000


def test_property_model_path_is_used_and_target_is_validated(tmp_path: Path) -> None:
    (tmp_path / "demo_meta.json").write_text(json.dumps({
        "unit": "eV",
        "model": "demo",
        "source": "test",
        "test_r2": 1.0,
        "test_mae": 0.0,
    }), encoding="utf-8")
    with (tmp_path / "demo_rf.pkl").open("wb") as handle:
        pickle.dump(_ConstantModel(), handle)

    result = predict_property("LiCoO2", target="demo", model_path=str(tmp_path))
    assert result["status"] == "ok"
    assert result["value"] == 1.25
    assert result["source"] == "local_model:demo_rf.pkl"

    invalid = predict_property("LiCoO2", target="../escape")
    assert invalid["status"] == "invalid_target"
