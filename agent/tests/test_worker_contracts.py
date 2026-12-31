from __future__ import annotations

import io
import json
import uuid
import zipfile
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from agent.api import _worker_command_matches, app
from agent.agent_service import PersistentAgentService
from agent.artifacts import LocalArtifactStore
from agent.contracts import TaskContext, sha256_file
from agent.core import MaterialsAgent
from agent.job_store import (
    OPERATION_RESOURCES,
    claim_next_job,
    create_job,
    get_job,
    update_job,
)
from agent.tool_contracts import ToolRegistryContract
from agent.worker import (
    HANDLERS,
    PERSISTENT_AGENT_OPERATIONS,
    _agent_prompt,
    _compact_agent_result,
    _compact_tool_result,
    _evidence_outcome,
    _input_path,
    _job_progress_callback,
    _register_job_outputs,
    _tool_run,
    _watch_progress_file,
    execute_job,
)

ROOT = Path(__file__).resolve().parents[2]


def _job(user_id: str) -> dict[str, str]:
    return {
        "job_id": "job_test",
        "request_id": "req_test",
        "user_id": user_id,
        "session_id": "session_test",
        "workflow_id": "task_test",
    }


def test_deployment_operations_have_handlers_and_resource_classes() -> None:
    required = {
        "agent.batch",
        "agent.chat",
        "document.extract",
        "matcurvs.extract",
        "pdf.chart.workflow",
        "pdf.document.figures",
        "model.instance.review_queue.build",
        "model.instance.auxiliary.train",
        "model.candidate.router.train",
        "tool.run",
    }
    assert required <= HANDLERS.keys()
    assert required <= OPERATION_RESOURCES.keys()


def test_tool_run_reuses_persistent_agent_service() -> None:
    assert "tool.run" in PERSISTENT_AGENT_OPERATIONS


def test_tool_run_resolves_document_json_upload(tmp_path: Path, monkeypatch) -> None:
    user_root = tmp_path / "uploads" / "tool-user"
    user_root.mkdir(parents=True)
    uploaded = user_root / "upload_document.json"
    uploaded.write_text('{"page_text": []}', encoding="utf-8")

    captured = {}

    def fake_search_pdf_document(document_json: str, query: str, top_k: int = 5):
        captured.update(
            document_json=document_json,
            query=query,
            top_k=top_k,
        )
        return {"status": "ok", "results": []}

    monkeypatch.setattr("agent.worker.ROOT", tmp_path)
    monkeypatch.setattr(
        "agent.worker.CONFIG",
        {"paths": {"uploads_dir": "uploads", "outputs_dir": "outputs"}},
    )
    monkeypatch.setattr(
        "agent.tool_registry.load_callable_tools",
        lambda: {"search_pdf_document": fake_search_pdf_document},
    )

    result = _tool_run(
        {
            "tool_name": "search_pdf_document",
            "arguments": {
                "document_json": uploaded.name,
                "query": "Rietveld",
                "top_k": 3,
            },
        },
        _job("tool-user"),
    )

    assert captured["document_json"] == str(uploaded.resolve())
    assert captured["query"] == "Rietveld"
    assert captured["top_k"] == 3
    assert result["status"] == "ok"


def test_tool_run_requires_confirmation_before_invoking_write_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_record_experiment(**kwargs):
        calls.append(dict(kwargs))
        return {"status": "ok", "experiment_id": "exp_confirmed"}

    contract = ToolRegistryContract(
        tool_name="record_experiment",
        category="eln",
        server="materials-eln",
        read_only=False,
        idempotent=True,
        risk_level="medium",
        requires_confirmation=True,
        permissions=["write", "confirm"],
    )
    monkeypatch.setattr(
        "agent.tool_registry.load_callable_tools",
        lambda: {"record_experiment": fake_record_experiment},
    )
    monkeypatch.setattr(
        "agent.tool_registry.load_tool_contracts",
        lambda: {"record_experiment": contract},
    )

    blocked = _tool_run(
        {
            "tool_name": "record_experiment",
            "arguments": {"record": {"title": "LiFePO4"}},
            "confirmed": False,
        },
        _job("tool-user"),
    )

    assert calls == []
    assert blocked["status"] == "error"
    assert blocked["error"]["code"] == "confirmation_required"
    assert blocked["result"]["status"] == "needs_review"

    allowed = _tool_run(
        {
            "tool_name": "record_experiment",
            "arguments": {"record": {"title": "LiFePO4"}},
            "confirmed": True,
        },
        _job("tool-user"),
    )

    assert len(calls) == 1
    assert allowed["status"] == "ok"


def test_tools_run_api_rejects_unconfirmed_write_before_queueing() -> None:
    response = TestClient(app).post(
        "/v1/tools/run",
        json={
            "tool_name": "record_approval",
            "arguments": {
                "experiment_id": "exp-1",
                "action": "record_experiment",
                "decision": "approved",
            },
            "confirmed": False,
        },
    )

    assert response.status_code == 409
    assert response.json()["error_code"] == "confirmation_required"


def test_tool_run_preserves_business_error_envelope_in_succeeded_job(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database = tmp_path / "jobs.db"
    context = TaskContext("tool-user", "session", "task", "request")
    create_job(
        context,
        "tool.run",
        {
            "tool_name": "predict_property",
            "arguments": {"formula": "Ac2O3", "target": "band_gap"},
        },
        db_path=database,
    )
    claimed = claim_next_job(db_path=database)
    envelope = {
        "schema_version": "1.0",
        "tool": "predict_property",
        "status": "error",
        "outcome_class": "internal_failure",
        "result": {
            "status": "unsupported_input",
            "reason_codes": ["unsupported_elements_present"],
        },
        "error": {
            "code": "error",
            "error_class": "recognition",
            "retryable": False,
            "detail": "unsupported_input",
        },
        "review_required": False,
    }

    monkeypatch.setattr("agent.worker.DB_PATH", database)
    monkeypatch.setattr("agent.worker.ROOT", tmp_path)
    monkeypatch.setattr(
        "agent.worker.CONFIG",
        {"paths": {"uploads_dir": "uploads", "outputs_dir": "outputs"}},
    )
    monkeypatch.setattr(
        "agent.worker._execute_handler_child",
        lambda job, timeout_seconds: {"ok": True, "result": envelope},
    )

    completed = execute_job(claimed)
    stored = get_job(completed["job_id"], db_path=database)

    assert completed["status"] == "succeeded"
    assert stored["result_json"]["status"] == "error"
    assert stored["result_json"]["result"]["status"] == "unsupported_input"
    assert stored["result_json"]["error"]["detail"] == "unsupported_input"


def test_artifact_store_reuses_worker_digest(
    tmp_path,
    monkeypatch,
) -> None:
    source = tmp_path / "curve.csv"
    source.write_text("x,y\n1,2\n", encoding="utf-8")
    digest = sha256_file(source)

    def _unexpected_hash(*args, **kwargs):
        raise AssertionError("artifact digest should be reused")

    monkeypatch.setattr("agent.artifacts.sha256_file", _unexpected_hash)
    monkeypatch.setattr("agent.contracts.sha256_file", _unexpected_hash)
    artifact = LocalArtifactStore(
        root=tmp_path / "artifacts",
    ).register(
        source,
        artifact_type="job_output.csv",
        producer="test",
        context=TaskContext("user", "session", "task"),
        user_root=tmp_path,
        expected_sha256=digest,
    )
    assert artifact["sha256"] == digest


def test_artifact_store_counts_without_limit_truncation(tmp_path: Path) -> None:
    store = LocalArtifactStore(root=tmp_path / "artifacts")
    for index, user_id in enumerate(("alice", "alice", "bob")):
        source = tmp_path / f"curve_{index}.csv"
        source.write_text(f"x,y\n{index},2\n", encoding="utf-8")
        store.register(
            source,
            artifact_type="job_output.csv",
            producer="test",
            context=TaskContext(user_id, "session", f"task-{index}"),
            user_root=tmp_path,
        )
    assert store.count() == 3
    assert store.count(user_id="alice") == 2
    assert store.count(user_id="bob") == 1


def test_chat_endpoint_requires_message_or_attachment() -> None:
    response = TestClient(app).post(
        "/v1/chat",
        headers={"X-User-Id": "chat-contract"},
        json={
            "message": "",
            "session_id": "chat-contract",
        },
    )
    assert response.status_code == 400


def test_progress_callback_persists_user_facing_stage(monkeypatch) -> None:
    captured = {}

    def _set_progress(job_id, *, progress, checkpoint, db_path):
        captured.update({
            "job_id": job_id,
            "progress": progress,
            "checkpoint": checkpoint,
            "db_path": db_path,
        })

    monkeypatch.setattr(
        "agent.worker.set_job_progress",
        _set_progress,
    )
    callback = _job_progress_callback({"job_id": "job_progress"})
    callback({
        "stage": "curve_extracted",
        "label": "已提取 3 条曲线，正在分析峰位和可靠性",
        "progress": 0.82,
        "tool": "extract_curves",
        "curve_count": 3,
    })
    assert captured["job_id"] == "job_progress"
    assert captured["progress"] == 0.82
    assert captured["checkpoint"] == {
        "stage": "curve_extracted",
        "detail": "已提取 3 条曲线，正在分析峰位和可靠性",
        "tool": "extract_curves",
        "curve_count": 3,
    }


def test_worker_progress_bridge_forwards_panel_counts_monotonically(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: list[dict[str, object]] = []

    def fake_set_progress(
        job_id,
        *,
        progress,
        checkpoint,
        db_path,
        emit_event=False,
    ):
        captured.append({
            "job_id": job_id,
            "progress": progress,
            "checkpoint": checkpoint,
            "emit_event": emit_event,
        })

    monkeypatch.setattr("agent.worker.set_job_progress", fake_set_progress)
    progress_file = tmp_path / "progress.json"
    stopped, worker, consume = _watch_progress_file(
        {"job_id": "job_panel_progress"},
        progress_file,
        start=0.2,
        end=0.8,
    )
    stopped.set()
    worker.join(timeout=1.0)
    progress_file.write_text(
        json.dumps({
            "stage": "curve_extraction",
            "detail": "Figure 5 · Panel 4/8 完成",
            "progress": 0.6,
            "figures_completed": 4,
            "figures_total": 7,
            "panels_completed": 9,
            "panels_total": 18,
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    consume()
    progress_file.write_text(
        json.dumps({
            "stage": "curve_extraction",
            "detail": "旧阶段不应让进度回退",
            "progress": 0.1,
            "figures_completed": 4,
            "figures_total": 7,
            "panels_completed": 9,
            "panels_total": 18,
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    consume()

    assert captured[0]["progress"] == pytest.approx(0.56, abs=0.001)
    assert captured[0]["checkpoint"]["panels_completed"] == 9
    assert captured[0]["checkpoint"]["panels_total"] == 18
    assert captured[0]["checkpoint"]["figures_total"] == 7
    assert captured[-1]["progress"] == captured[0]["progress"]
    assert captured[-1]["emit_event"] is True


def test_agent_progress_is_monotonic_and_callback_safe() -> None:
    agent = MaterialsAgent(client=object())
    events = []
    agent._progress_callback = events.append
    agent._progress_value = 0.0
    agent._emit_progress("first", "第一步", 0.4)
    agent._emit_progress("stale", "旧进度", 0.2)
    assert [event["progress"] for event in events] == [0.4, 0.4]
    assert "旧进度" not in str(agent.trace)


def test_agent_bridges_extract_curve_file_progress() -> None:
    agent = MaterialsAgent(client=object())
    agent.current_trace_id = f"trace_progress_{uuid.uuid4().hex[:8]}"
    events = []
    agent._progress_callback = events.append

    def _extract_curves(*, progress_file):
        Path(progress_file).write_text(
            json.dumps({
                "stage": "axis_calibrated",
                "label": "坐标轴处理完成，正在识别图例和样品名",
                "progress": 0.72,
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "status": "ok",
            "result": {"n_curves": 3},
            "source": "test",
        }

    agent.register("extract_curves", _extract_curves)
    result = agent._call_tool_with_file_progress(
        "extract_curves",
        {},
        progress_start=0.18,
        progress_end=0.81,
    )
    assert result["status"] == "ok"
    assert events[-1]["stage"] == "axis_calibrated"
    assert events[-1]["progress"] == pytest.approx(
        0.18 + (0.81 - 0.18) * 0.72,
        abs=0.001,
    )


def test_chat_endpoint_rejects_unknown_answer_mode() -> None:
    response = TestClient(app).post(
        "/v1/chat",
        headers={"X-User-Id": "chat-mode-contract"},
        json={
            "message": "分析图",
            "session_id": "chat-mode-contract",
            "answer_mode": "freeform",
        },
    )
    assert response.status_code == 422


def test_batch_chat_requires_at_least_one_item() -> None:
    response = TestClient(app).post(
        "/v1/chat/batch",
        headers={"X-User-Id": "batch-contract"},
        json={
            "message": "批量分析",
            "items": [],
            "session_id": "batch-contract",
        },
    )
    assert response.status_code == 422


def test_archive_upload_safely_expands_supported_files() -> None:
    user_id = f"archive-{uuid.uuid4().hex[:12]}"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("../paper.pdf", b"%PDF-1.4 test")
        archive.writestr("figure.jpg", b"jpeg")
        archive.writestr("notes.txt", b"ignored")
    response = TestClient(app).post(
        "/v1/uploads/archive",
        headers={"X-User-Id": user_id},
        files={
            "file": (
                "batch.zip",
                buffer.getvalue(),
                "application/zip",
            )
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert {
        item["original_filename"] for item in payload["items"]
    } == {"paper.pdf", "figure.jpg"}
    user_root = ROOT / "data" / "uploads" / user_id
    for item in payload["items"]:
        (user_root / item["path"]).unlink(missing_ok=True)
    batch_dir = user_root / payload["batch_id"]
    if batch_dir.is_dir():
        batch_dir.rmdir()
    user_root.rmdir()


def test_studio_workspace_page_is_available() -> None:
    response = TestClient(app).get("/studio")
    assert response.status_code == 200
    assert "Mat-AI" in response.text


def test_curve_json_upload_is_supported_for_experiment_jobs() -> None:
    user_id = f"curve-upload-{uuid.uuid4().hex[:12]}"
    response = TestClient(app).post(
        "/v1/uploads",
        headers={"X-User-Id": user_id},
        files={
            "file": (
                "curve.json",
                b'{"curves":[]}',
                "application/json",
            )
        },
    )
    assert response.status_code == 200
    user_root = ROOT / "data" / "uploads" / user_id
    (user_root / response.json()["path"]).unlink(missing_ok=True)
    user_root.rmdir()


def test_compact_agent_result_removes_curve_points() -> None:
    result = {
        "evidence": [{
            "tool": "extract_curves",
            "result": {
                "status": "degraded",
                "result": {
                    "curves": [{
                        "label": "1",
                        "panel": "p3_f2_1",
                        "series": "SnO2",
                        "coordinate_space": "x_real_y_pixel",
                        "stats": {"n": 100},
                        "pixel_points": [[1, 2]],
                        "x_real_y_pixel_points": [[100.0, 2]],
                    }],
                    "extraction_file": "/tmp/extraction.json",
                },
            },
        }],
    }
    compact = _compact_agent_result(result)
    curve = compact["evidence"][0]["result"]["result"]["curves"][0]
    assert curve["stats"]["n"] == 100
    assert curve["panel"] == "p3_f2_1"
    assert curve["series"] == "SnO2"
    assert "pixel_points" not in curve
    assert "x_real_y_pixel_points" not in curve
    assert (
        compact["evidence"][0]["result"]["result"]["extraction_file"]
        == "/tmp/extraction.json"
    )


def test_compact_tool_result_removes_duplicate_curve_points() -> None:
    result = {
        "tool": "extract_curves",
        "status": "degraded",
        "result": {
            "curves": [{
                "label": "1",
                "stats": {"n": 266},
                "pixel_points": [[1, 2]] * 266,
                "csv_file": "/tmp/curve.csv",
            }],
        },
    }
    compact = _compact_tool_result(result)
    curve = compact["result"]["curves"][0]
    assert curve["stats"]["n"] == 266
    assert curve["csv_file"] == "/tmp/curve.csv"
    assert "pixel_points" not in curve
    assert compact["result"]["detail_available"] is True


def test_compact_tool_result_handles_pdf_panels_and_figures() -> None:
    result = {
        "result": {
            "extraction": {
                "panels": [{
                    "panel_id": "p1",
                    "curves": [{
                        "label": "nanosheet",
                        "panel": "p1",
                        "real_points": [[1, 2]],
                        "pixel_points": [[3, 4]],
                    }],
                }],
            },
            "figures": [{
                "label": "3",
                "panels": [{
                    "panel_id": "p2",
                    "curves": [{
                        "label": "bulk",
                        "x_real_y_pixel_points": [[5, 6]],
                    }],
                }],
            }],
        },
    }
    compact = _compact_tool_result(result)["result"]
    nested = compact["extraction"]["panels"][0]["curves"][0]
    figure_curve = compact["figures"][0]["panels"][0]["curves"][0]
    assert nested["label"] == "nanosheet"
    assert nested["panel"] == "p1"
    assert "real_points" not in nested
    assert "pixel_points" not in nested
    assert figure_curve["label"] == "bulk"
    assert "x_real_y_pixel_points" not in figure_curve


def test_register_job_outputs_returns_compact_artifact_refs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr("agent.worker.ROOT", tmp_path)
    monkeypatch.setattr(
        "agent.worker.CONFIG",
        {"paths": {"outputs_dir": "outputs"}},
    )
    monkeypatch.setattr(
        "agent.worker.LocalArtifactStore",
        lambda: LocalArtifactStore(tmp_path / "artifacts"),
    )
    job = _job("artifact-ref-user")
    job["operation"] = "agent.chat"
    output = tmp_path / "outputs" / job["user_id"] / job["workflow_id"] / job["job_id"]
    output.mkdir(parents=True)
    curve_file = output / "curve_1.csv"
    curve_file.write_text("x,y\n1,2\n", encoding="utf-8")
    result = _register_job_outputs({
        "status": "ok",
        "result": {"curves": [{"csv_file": str(curve_file)}]},
    }, job)
    artifact = result["artifacts"][0]
    artifact_id = artifact["artifact_id"]
    assert artifact["artifact_type"] == "job_output.csv"
    assert artifact["metadata"]["filename"] == "curve_1.csv"
    assert "path" not in artifact
    assert "source" not in artifact
    assert "task" not in artifact
    stored = LocalArtifactStore(tmp_path / "artifacts").get(artifact_id)
    assert stored["path"]
    assert stored["source"] == str(curve_file.resolve())
    assert stored["task"]["user_id"] == job["user_id"]


def test_update_job_can_return_without_decoding_large_result(
    tmp_path: Path,
) -> None:
    database = tmp_path / "jobs.db"
    context = TaskContext("user", "session", "task", "request")
    created = create_job(
        context,
        "debug.echo",
        {"value": 1},
        db_path=database,
    )
    job_id = created["job"]["job_id"]
    update_job(job_id, status="running", db_path=database)
    updated = update_job(
        job_id,
        status="succeeded",
        result={"large": {"points": [[1, 2]] * 1000}},
        include_result=False,
        db_path=database,
    )
    assert updated["status"] == "succeeded"
    assert "result_json" not in updated
    assert updated["result_available"] is True
    full = get_job(job_id, db_path=database)
    assert full["result_json"]["large"]["points"][0] == [1, 2]


def test_evidence_outcome_does_not_hide_tool_failure() -> None:
    outcome = _evidence_outcome({
        "evidence": [{
            "tool": "process_pdf_chart_workflow",
            "result": {
                "status": "error",
                "outcome_class": "internal_failure",
                "error": {
                    "code": "internal",
                    "detail": "NameError: asyncio",
                },
            },
        }],
    })
    assert outcome["status"] == "error"
    assert outcome["outcome_class"] == "internal_failure"
    assert outcome["evidence_summary"]["error"] == 1


def test_evidence_outcome_aggregates_nested_degradation_reasons() -> None:
    outcome = _evidence_outcome({
        "evidence": [
            {
                "tool": "search_literature",
                "result": {
                    "status": "degraded",
                    "result": {
                        "degradation_reasons": ["reranker_cuda_out_of_memory"],
                        "meta": {
                            "degradation_reasons": ["insufficient_cuda_memory"],
                        },
                    },
                },
            },
            {
                "tool": "process_pdf_document_figures",
                "result": {
                    "status": "degraded",
                    "result": {
                        "panels": [{
                            "degradation_reasons": ["x_axis_calibration_failed"],
                        }],
                    },
                },
            },
            {
                "tool": "extract_curves",
                "result": {
                    "status": "degraded",
                    "result": {
                        "degradation_reasons": ["official_checkpoint_missing"],
                    },
                },
            },
        ],
    })
    assert outcome["status"] == "degraded"
    assert outcome["review_required"] is True
    assert outcome["degradation_reasons"] == [
        "reranker_cuda_out_of_memory",
        "insufficient_cuda_memory",
        "x_axis_calibration_failed",
        "official_checkpoint_missing",
    ]


def test_evidence_outcome_honors_v2_verification_review_contract() -> None:
    outcome = _evidence_outcome({
        "evidence": [{
            "tool": "search_literature",
            "result": {"status": "ok", "result": {"evidence_sufficiency": "out_of_corpus"}},
        }],
        "verification": {
            "status": "needs_review",
            "review_required": True,
            "answer_allowed": False,
            "quality_contract": {
                "status": "needs_review",
                "review_required": True,
                "answer_allowed": False,
            },
        },
    })
    assert outcome["status"] == "degraded"
    assert outcome["review_required"] is True
    assert "verification_review_required" in outcome["degradation_reasons"]


def test_dedicated_worker_readiness_does_not_alias_gpu_to_model() -> None:
    model_worker = "python -m agent.worker --resource-class model"
    assert _worker_command_matches("agent-worker-model", model_worker)
    assert not _worker_command_matches("agent-worker-gpu", model_worker)

    combined_worker = (
        "python -m agent.worker --resource-class gpu "
        "--resource-class vision --resource-class model"
    )
    assert _worker_command_matches("agent-worker-gpu", combined_worker)


def test_chat_and_batch_submission_use_distinct_priorities() -> None:
    captured: list[dict[str, object]] = []

    def fake_create_job(context, operation, payload, **kwargs):
        row = {"operation": operation, "priority": kwargs["priority"]}
        captured.append(row)
        return {"job_id": f"job_{len(captured)}", **row}

    client = TestClient(app)
    with (
        mock.patch("agent.api.active_job_count", return_value=0),
        mock.patch("agent.api.create_job", side_effect=fake_create_job),
    ):
        chat = client.post(
            "/v1/chat",
            headers={"X-User-Id": "priority-contract"},
            json={"message": "解释XRD原理", "session_id": "priority-contract"},
        )
        batch = client.post(
            "/v1/chat/batch",
            headers={"X-User-Id": "priority-contract"},
            json={
                "message": "批量分析曲线",
                "session_id": "priority-contract",
                "items": [{
                    "attachment_path": "a.jpg",
                    "display_name": "a.jpg",
                }],
            },
        )
    assert chat.status_code == 200
    assert batch.status_code == 200
    assert captured == [
        {"operation": "agent.chat", "priority": 200},
        {"operation": "agent.batch", "priority": 60},
    ]


def test_agent_prompt_surfaces_degraded_and_review_state() -> None:
    observed_modes = []

    class FakeAgent:
        def run(self, prompt, context=None, answer_mode="auto"):
            observed_modes.append(answer_mode)
            return {
                "answer": "提取完成，但坐标需要复核。",
                "evidence": [{
                    "tool": "extract_curves",
                    "result": {
                        "status": "degraded",
                        "review_required": True,
                        "fallback": {"used": True, "tool": "plottracer"},
                        "result": {"mean_confidence": 0.56},
                    },
                }],
            }

    result = _agent_prompt(
        FakeAgent(),
        {"message": "分析曲线", "answer_mode": "deterministic"},
        _job("status-contract"),
    )
    assert result["status"] == "degraded"
    assert result["outcome_class"] == "degraded"
    assert result["review_required"] is True
    assert result["fallback_used"] is True
    assert observed_modes == ["deterministic"]


def test_user_input_path_rejects_traversal() -> None:
    user_id = f"test-{uuid.uuid4().hex[:12]}"
    user_root = ROOT / "data" / "uploads" / user_id
    user_root.mkdir(parents=True, exist_ok=False)
    source = user_root / "input.txt"
    source.write_text("ok", encoding="utf-8")
    try:
        resolved = _input_path({"source": "input.txt"}, _job(user_id), "source")
        assert resolved == source.resolve()
        try:
            _input_path({"source": "../../etc/passwd"}, _job(user_id), "source")
        except ValueError:
            pass
        else:
            raise AssertionError("path traversal was not rejected")
    finally:
        source.unlink(missing_ok=True)
        user_root.rmdir()


def test_metrics_endpoint_is_available() -> None:
    response = TestClient(app).get("/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert "jobs" in payload
    assert "artifacts" in payload


def test_operations_expose_deadline_and_retry_constraints() -> None:
    response = TestClient(app).get(
        "/v1/operations",
        headers={"X-User-Id": "contract-test"},
    )
    assert response.status_code == 200
    operations = {
        item["operation"]: item
        for item in response.json()["operations"]
    }
    matcurvs = operations["matcurvs.extract"]
    assert matcurvs["max_attempts"] == 2
    assert matcurvs["total_deadline_seconds"] >= matcurvs["timeout_seconds"]
    assert matcurvs["stale_after_seconds"] > 0
    assert matcurvs["retry_backoff_seconds"] > 0
    assert "timeout" in matcurvs["retryable_classes"]


def test_persistent_agent_service_returns_structured_errors(
    tmp_path: Path,
) -> None:
    service = PersistentAgentService(
        socket_path=tmp_path / "agent.sock",
        log_path=tmp_path / "agent.log",
        max_requests=2,
    )
    try:
        response = service.request(
            {
                "operation": "unsupported.operation",
                "input": {},
                "job": {"job_id": "job_test"},
            },
            timeout_seconds=10,
            cancelled=lambda: False,
            heartbeat=lambda: None,
        )
        assert response["ok"] is False
        assert response["error"]["error_code"] == "invalid_input"
        assert response["error"]["retryable"] is False
    finally:
        service.close()
