from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

import agent.api as api_module
from agent.api import app
from agent.request_router import route_batch, route_request


def test_router_assigns_deterministic_image_and_pdf_to_vision() -> None:
    image = route_request(
        "分析上传的图谱，提取曲线、峰值和可靠性",
        "upload_example.jpg",
        "deterministic",
    )
    assert image["resource_class"] == "vision"
    assert image["requires_model"] is False

    pdf = route_request(
        "提取这篇 PDF 里的曲线",
        "paper.pdf",
        "auto",
    )
    assert pdf["resource_class"] == "vision"
    assert pdf["requires_model"] is False


def test_router_keeps_illustrative_templates_off_vision_and_model_queues() -> None:
    template = route_request(
        "输出典型的xps,xrd，els图",
        "test_xrd_pattern.png",
        "deterministic",
    )
    assert template["route"] == "illustrative_spectrum_template"
    assert template["resource_class"] == "cpu"
    assert template["requires_model"] is False
    assert template["requires_vision"] is False
    assert template["families"] == ["xps", "xrd", "eels"]

    negative_analysis = route_request(
        "输出典型XPS图，不要分析附件",
        "test_xrd_pattern.png",
        "deterministic",
    )
    assert negative_analysis["route"] == "illustrative_spectrum_template"

    measured = route_request(
        "分析上传的XRD图，提取曲线和峰位",
        "test_xrd_pattern.png",
        "deterministic",
    )
    assert measured["route"] == "deterministic_image"
    assert measured["resource_class"] == "vision"


def test_router_keeps_model_needed_routes_off_cpu_queue() -> None:
    explanation = route_request(
        "解释上传图谱的机理",
        "upload_example.jpg",
        "knowledge",
    )
    assert explanation["resource_class"] == "model"
    assert explanation["requires_model"] is True

    open_question = route_request(
        "催化剂体系通常怎么分类？",
        None,
        "auto",
    )
    assert open_question["resource_class"] == "model"


def test_router_assigns_structured_material_requests_to_cpu() -> None:
    mol = route_request("LiCoO2的摩尔质量是多少？")
    assert mol["resource_class"] == "cpu"
    assert mol["requires_model"] is False

    xrd = route_request("预测 SiO2 的XRD衍射峰位")
    assert xrd["resource_class"] == "cpu"

    acronym = route_request("YSZ的摩尔质量是多少？")
    assert acronym["resource_class"] == "model"
    assert acronym["requires_model"] is True


def test_router_requires_attachment_for_explicit_image_analysis() -> None:
    for message in (
        "分析上传的图谱，提取曲线、峰值和可靠性。",
        "分析这个图",
        "解析附件里的谱图",
        "我上传的是 SEM 纤维图，分析这个图",
    ):
        route = route_request(message, None, "auto")
        assert route["route"] == "attachment_required", message
        assert route["requires_model"] is False
        assert route["requires_vision"] is False

    knowledge = route_request("如何提取图谱曲线", None, "auto")
    assert knowledge["route"] != "attachment_required"


def test_batch_router_requires_all_attachments_for_vision() -> None:
    vision = route_batch(
        [
            {"attachment_path": "a.jpg"},
            {"attachment_path": "b.pdf"},
        ],
        "deterministic",
    )
    assert vision["resource_class"] == "vision"

    mixed = route_batch(
        [{"attachment_path": "a.jpg"}, {"attachment_path": "notes.txt"}],
        "deterministic",
    )
    assert mixed["resource_class"] == "model"

    templates = route_batch(
        [{"attachment_path": "a.jpg"}],
        "deterministic",
        "输出典型XPS示意图",
    )
    assert templates["route"] == "illustrative_spectrum_template_batch"
    assert templates["resource_class"] == "cpu"


def test_chat_submission_persists_vision_resource_hint(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(api_module, "JOBS_DB", tmp_path / "jobs.db")
    response = TestClient(app).post(
        "/v1/chat",
        headers={"X-User-Id": f"route-test-{uuid.uuid4().hex[:8]}"},
        json={
            "message": "提取曲线坐标",
            "attachment_path": "upload_example.jpg",
            "answer_mode": "deterministic",
            "session_id": "route-test",
        },
    )
    assert response.status_code == 200
    job = response.json()["job"]
    assert job["resource_class"] == "vision"
    assert job["input_json"]["route_hint"]["route"] == "deterministic_image"


def test_chat_rejects_missing_attachment_before_job_creation(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(api_module, "JOBS_DB", tmp_path / "jobs.db")
    response = TestClient(app).post(
        "/v1/chat",
        headers={"X-User-Id": f"attachment-test-{uuid.uuid4().hex[:8]}"},
        json={
            "message": "分析上传的图谱，提取曲线、峰值和可靠性。",
            "attachment_path": None,
            "answer_mode": "auto",
            "session_id": "attachment-test",
        },
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "attachment_required"
