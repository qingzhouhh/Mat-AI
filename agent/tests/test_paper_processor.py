from __future__ import annotations

import hashlib
import json
import uuid
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.api import app
from agent.core import MaterialsAgent
from agent.job_store import KNOWN_OPERATIONS, OPERATION_RESOURCES
from agent.paper_brief import build_paper_brief
from agent.paper_processor import (
    _bridge_workflow_progress,
    _write_progress,
    process_paper,
)
from agent.worker import HANDLERS, _paper_batch


def _fake_pdf(tmp_path: Path) -> Path:
    pdf = tmp_path / "fixture.pdf"
    pdf.write_bytes(b"%PDF-1.4 fixture")
    return pdf


def _manifest(tmp_path: Path, *, figures: list[dict] | None = None) -> tuple[Path, dict]:
    payload = {
        "status": "ok",
        "backend": "pymupdf_fallback",
        "pages": 3,
        "page_text": [
            {
                "page": 1,
                "text": (
                    "A Fixture Paper\nAbstract\n"
                    "This fixture paper reports a battery material with improved "
                    "capacity and stable cycling performance after structural design. "
                    "The result demonstrates a repeatable synthesis route.\n"
                    "Introduction\nBackground text."
                ),
            },
            {"page": 2, "text": "Figure 1. XRD patterns of the synthesized material."},
            {"page": 3, "text": "Conclusion\nThe designed material improves stability."},
        ],
        "images": [],
        "figures": figures or [],
    }
    path = tmp_path / "document.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path, payload


def test_paper_processor_rejects_missing_pdf(tmp_path: Path) -> None:
    result = process_paper(str(tmp_path / "missing.pdf"))
    assert result["status"] == "error"
    assert result["error"] == "pdf_not_found"


def test_paper_progress_file_keeps_stage_history(tmp_path: Path) -> None:
    progress = tmp_path / "progress.json"

    _write_progress(
        str(progress),
        stage="paper_parse",
        progress=0.05,
        detail="parse",
    )
    _write_progress(
        str(progress),
        stage="document_catalog",
        progress=0.25,
        detail="catalog",
    )
    _write_progress(
        str(progress),
        stage="assemble_outputs",
        progress=0.94,
        detail="assemble",
    )

    payload = json.loads(progress.read_text(encoding="utf-8"))
    assert [item["stage"] for item in payload["stage_history"]] == [
        "paper_parse",
        "document_catalog",
        "assemble_outputs",
    ]


def test_paper_progress_bridge_exposes_inner_panel_counts(
    tmp_path: Path,
) -> None:
    inner = tmp_path / "figure_workflow_progress.json"
    outer = tmp_path / "progress.json"
    stopped, worker, consume = _bridge_workflow_progress(
        inner,
        str(outer),
    )
    stopped.set()
    worker.join(timeout=1.0)
    inner.write_text(
        json.dumps({
            "stage": "curve_extraction",
            "progress": 0.5,
            "detail": "正在提取 Figure 5 · Panel 4/8",
            "figures_completed": 4,
            "figures_total": 7,
            "panels_completed": 9,
            "panels_total": 18,
        }, ensure_ascii=False),
        encoding="utf-8",
    )

    consume()

    payload = json.loads(outer.read_text(encoding="utf-8"))
    assert payload["stage"] == "curve_extraction"
    assert payload["detail"] == "正在提取 Figure 5 · Panel 4/8"
    assert payload["progress"] == pytest.approx(0.45, abs=0.001)
    assert payload["figures_completed"] == 4
    assert payload["figures_total"] == 7
    assert payload["panels_completed"] == 9
    assert payload["panels_total"] == 18
    assert payload["stage_history"][-1]["panels_total"] == 18


def test_paper_summary_builds_catalog_markdown_and_clean_bundle(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pdf = _fake_pdf(tmp_path)
    manifest, payload = _manifest(tmp_path)

    def fake_extract(path: str, output_dir: str | None = None):
        return {
            **payload,
            "manifest_file": str(manifest),
        }

    def fake_find(*args, **kwargs):
        return {
            "status": "ok",
            "figures": [
                {
                    "label": "1",
                    "page": 2,
                    "caption": "Figure 1. XRD patterns of the synthesized material.",
                    "chart_family": "XRD",
                    "chart_families": ["XRD"],
                    "path": str(tmp_path / "figures" / "fig1.png"),
                    "panels": [{"classification": {"chart_type": "line_chart"}}],
                }
            ],
        }

    monkeypatch.setattr("mcp_servers.document_tool.extract_pdf_document", fake_extract)
    monkeypatch.setattr("mcp_servers.document_tool.find_pdf_figures", fake_find)
    output = tmp_path / "paper_output"

    result = process_paper(str(pdf), output_dir=str(output), mode="summary")

    assert result["status"] == "ok"
    paper = result["result"]
    assert paper["metadata"]["pages"] == 3
    assert paper["metadata"]["title"] == "A Fixture Paper"
    assert "improved capacity" in paper["summary"]["abstract"]
    assert paper["figures"] == []
    assert len(paper["figure_catalog"]) == 1
    assert (output / "paper.json").is_file()
    assert (output / "paper.md").is_file()
    markdown = (output / "paper.md").read_text(encoding="utf-8")
    assert "## 中文速览 / Bilingual Brief" in markdown
    assert "## 摘要（English / 原文）" in markdown
    assert "| 1 | 2 | XRD | — |" in markdown
    assert paper["paper_brief"]["title"]["en"] == "A Fixture Paper"
    assert Path(paper["artifacts"]["paper_bundle_file"]).is_file()
    with zipfile.ZipFile(output / "paper_bundle.zip") as archive:
        names = set(archive.namelist())
    assert {"paper.json", "paper.md", "figure_catalog.json", "review_queue.json"} <= names
    assert "progress.json" not in names


def test_paper_brief_extracts_clean_bilingual_facts_and_conditions() -> None:
    title = (
        "Knowledge-driven autonomous materials research via collaborative "
        "multi-agent and robotic system"
    )
    page_text = [
        {
            "page": 1,
            "text": (
                "Abstract. LiFePO4 and NaCl were studied together with PEG and "
                "NCs. The NLi fragment is not a formula. XRD and XPS were used "
                "to characterize the cathode material."
            ),
        },
        {
            "page": 2,
            "text": (
                "Experimental: the powder was heated at 800 °C for 12 h under "
                "high-purity Ar. Cycling was tested at 1.5 V and 20 mA cm-2."
            ),
        },
    ]
    brief = build_paper_brief(
        metadata={"title": title},
        summary={"abstract": page_text[0]["text"], "key_points": []},
        sections=[],
        page_text=page_text,
        figures=[],
    )

    assert brief["title"]["zh"] == "知识驱动的协作多智能体与机器人自主材料研究系统"
    formulas = brief["materials"]["formulas"]
    assert "LiFePO4" in formulas
    assert "NaCl" in formulas
    assert "NLi" not in formulas
    assert "PEG" not in formulas
    assert "NCs" not in formulas
    symbols = {item["symbol"] for item in brief["materials"]["elements"]}
    assert {"Li", "Fe", "P", "O", "Na", "Cl"} <= symbols
    conditions = brief["experimental_conditions"]
    assert any(
        item["category"] == "temperature"
        and item["value"] == "800"
        and item["page"] == 2
        and "800 °C" in item["evidence"]
        for item in conditions
    )
    assert any(item["category"] == "atmosphere" for item in conditions)


def test_pdf_answer_has_bilingual_hierarchy_and_respects_answer_mode(
    monkeypatch,
) -> None:
    paper = {
        "status": "ok",
        "metadata": {
            "title": "Knowledge-driven autonomous materials research",
            "pages": 3,
        },
        "summary": {
            "abstract": "LiFePO4 was synthesized at 800 C and characterized by XRD.",
            "key_points": ["The material improves cycling stability."],
        },
        "paper_brief": {
            "title": {
                "en": "Knowledge-driven autonomous materials research",
                "zh": "知识驱动的自主材料研究",
            },
            "abstract": {
                "en": "LiFePO4 was characterized by XRD.",
                "zh": "研究对象为 LiFePO4，采用 XRD 表征。",
            },
            "key_conclusions": [{
                "en": "The material improves cycling stability.",
                "zh": "",
            }],
            "materials": {
                "formulas": ["LiFePO4"],
                "elements": [{"symbol": "Fe", "name_zh": "铁"}],
                "types": [],
            },
            "experimental_conditions": [{
                "category": "temperature",
                "label_zh": "温度",
                "value": "800",
                "unit": "C",
                "page": 2,
                "evidence": "heated at 800 C",
            }],
            "techniques": [{"name": "XRD", "name_zh": "X 射线衍射"}],
        },
        "reliability": {
            "usable_for": ["paper_summary"],
            "not_usable_for": ["absolute_y_quantification"],
        },
        "figures": [],
        "figure_catalog": [],
    }
    evidence = [{
        "tool": "process_paper",
        "result": {"status": "ok", "result": paper},
    }]
    agent = MaterialsAgent.__new__(MaterialsAgent)

    calls: list[dict] = []

    def fake_translate(value: dict) -> dict:
        calls.append(value)
        return {
            "title_zh": "知识驱动的自主材料研究",
            "abstract_zh": "LiFePO4 经 XRD 表征。",
            "key_conclusions_zh": ["该材料提升了循环稳定性。"],
        }

    monkeypatch.setattr(agent, "_translate_paper_brief", fake_translate)
    deterministic = agent._pdf_evidence_answer(
        evidence,
        answer_mode="deterministic",
    )
    assert calls == []
    for heading in (
        "## 论文概览",
        "## 一句话结论",
        "## 关键结论（中英对照）",
        "## 材料与元素",
        "## 实验条件与量化信息",
        "## 方法与表征",
        "## 图表与曲线",
        "## 可靠性与限制",
    ):
        assert heading in deterministic
    assert "英文" not in deterministic  # Chinese structured digest is used.
    assert "English：" in deterministic

    auto = agent._pdf_evidence_answer(evidence, answer_mode="auto")
    assert len(calls) == 1
    assert "该材料提升了循环稳定性。" in auto
    assert "中文：LiFePO4 经 XRD 表征。" in auto


def test_pdf_answer_reports_internal_failure_stage_and_exception() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._pdf_evidence_answer([{
        "tool": "process_paper",
        "result": {
            "status": "error",
            "error": "paper_workflow_failed",
            "detail": "figure_locate 阶段失败：IndexError: list index out of range",
            "stage": "figure_locate",
            "result": {
                "status": "error",
                "error": "paper_workflow_failed",
                "detail": "figure_locate 阶段失败：IndexError: list index out of range",
                "stage": "figure_locate",
            },
        },
    }])

    assert "paper_workflow_failed" in answer
    assert "figure_locate" in answer
    assert "IndexError: list index out of range" in answer
    assert "未知错误" not in answer


def test_paper_figures_keeps_coordinate_space_and_reliability_boundary(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pdf = _fake_pdf(tmp_path)
    figure_catalog_entry = {
        "figure_id": "p3_f2",
        "label": "2",
        "page": 3,
        "caption": "Figure 2. XRD patterns.",
        "path": str(tmp_path / "figures" / "fig2.png"),
        "chart_family": "XRD",
        "chart_families": ["XRD"],
        "panels_extracted": 1,
        "panels": [],
    }
    manifest, payload = _manifest(tmp_path, figures=[figure_catalog_entry])

    def fake_batch(*args, **kwargs):
        return {
            "status": "degraded",
            "pdf_backend": "pymupdf",
            "manifest_file": str(manifest),
            "figures": [
                {
                    "figure_label": "2",
                    "page": 3,
                    "caption": "Figure 2. XRD patterns.",
                    "figure_image_file": str(tmp_path / "figures" / "fig2.png"),
                    "chart_family": "XRD",
                    "chart_families": ["XRD"],
                    "panels_extracted": 1,
                    "status": "degraded",
                    "degradation_reasons": ["partial_or_degraded_extraction"],
                    "review_required": True,
                    "panels": [{
                        "panel_id": "p3_f2_1",
                        "chart_family": "XRD",
                        "n_curves": 2,
                        "coordinate_spaces": ["x_real_y_pixel"],
                        "axis_calibrated": True,
                        "calibration_confidence": 0.72,
                        "status": "degraded",
                        "warnings": ["y_axis_pixel_only"],
                        "review_required": True,
                        "result_file": str(tmp_path / "curves" / "result.json"),
                    }],
                }
            ],
        }

    monkeypatch.setattr(
        "mcp_servers.document_tool.process_pdf_document_figures",
        fake_batch,
    )
    output = tmp_path / "paper_output"
    result = process_paper(str(pdf), output_dir=str(output), mode="figures")

    paper = result["result"]
    assert result["status"] == "partial"
    assert paper["figures"][0]["n_curves"] == 2
    assert paper["figures"][0]["coordinate_spaces"] == ["x_real_y_pixel"]
    assert paper["figure_catalog"][0]["analyzed"] is True
    assert paper["reliability"]["stages"]["curve_extraction"]["curves"] == 2
    assert "absolute_y_or_capacity_quantification" in paper["reliability"]["not_usable_for"]
    assert any(
        item["stage"] == "curve_extraction"
        for item in paper["review_items"]
    )


def test_paper_recipe_mode_writes_reviewable_draft(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pdf = _fake_pdf(tmp_path)
    manifest, payload = _manifest(tmp_path)

    monkeypatch.setattr(
        "mcp_servers.document_tool.extract_pdf_document",
        lambda path, output_dir=None: {**payload, "manifest_file": str(manifest)},
    )

    def fake_recipe(path: str, output_dir: str | None = None, **kwargs):
        destination = Path(output_dir)
        draft = {
            "status": "draft",
            "sample": {"formula": "LiCoO2", "formula_candidates": ["LiCoO2"]},
            "recipe": {
                "precursors": [
                    {"name": "Li2CO3", "formula": "Li2CO3", "amount": 0.5, "unit": "mol"},
                    {"name": "Co3O4", "formula": "Co3O4", "amount": 0.17, "unit": "mol"},
                ],
                "solvents": ["ethanol"],
            },
            "process": {
                "steps": [{"step": 1, "operation": "calcination", "temperature_c": 800, "time_h": 12}]
            },
            "confidence": {"overall": 0.62},
            "warnings": ["verify stoichiometry"],
        }
        (destination / "recipe_draft.json").write_text(
            json.dumps(draft, ensure_ascii=False),
            encoding="utf-8",
        )
        return {
            "status": "degraded",
            "result": draft,
            "source": "local_engine:pymupdf+rules+pymatgen",
            "review_required": True,
        }

    monkeypatch.setattr("mcp_servers.document_tool.extract_pdf_recipe", fake_recipe)
    output = tmp_path / "paper_output"
    result = process_paper(str(pdf), output_dir=str(output), mode="recipe")

    recipe = result["result"]["recipe"]
    assert recipe["target_formula"] == "LiCoO2"
    assert len(recipe["precursors"]) == 2
    assert recipe["steps"][0]["temperature_c"] == 800
    assert recipe["review_required"] is True
    assert recipe["draft"] == "recipe_draft.json"


def test_paper_workflow_intent_router_is_deterministic() -> None:
    full = MaterialsAgent._paper_workflow_args(
        "概述这篇 PDF，并提取有价值的图表与曲线。"
    )
    assert full["mode"] == "full"
    assert full["extract_recipe"] is True

    xrd = MaterialsAgent._paper_workflow_args(
        "提取上传 PDF 中的 XRD 曲线、峰位、坐标空间和可靠性"
    )
    assert xrd["mode"] == "figures"
    assert xrd["requested_family"] == "XRD"
    assert xrd["extract_recipe"] is False

    single = MaterialsAgent._paper_workflow_args("提取 Figure 3 的峰值曲线")
    assert single["mode"] == "figure"
    assert single["figure_label"] == "3"
    assert single["material_task"] == "peaks"

    recipe = MaterialsAgent._paper_workflow_args("提取这篇 PDF 的配方和工艺参数")
    assert recipe["mode"] == "recipe"
    assert recipe["extract_recipe"] is True

    page_question = MaterialsAgent._paper_workflow_args("第 4 页的作者是谁？")
    assert page_question == {}


def test_pdf_evidence_answer_uses_paper_level_summary() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._pdf_evidence_answer([{
        "tool": "process_paper",
        "result": {
            "status": "partial",
            "caveat": "规则摘要与坐标边界",
            "result": {
                "paper_id": "paper123",
                "status": "partial",
                "metadata": {"title": "Fixture paper", "pages": 8},
                "summary": {
                    "abstract": "This paper studies a battery material.",
                    "key_points": ["The material improves cycling stability."],
                },
                "figures": [{
                    "label": "3",
                    "page": 4,
                    "chart_family": "XRD",
                    "n_curves": 2,
                    "coordinate_spaces": ["x_real_y_pixel"],
                    "status": "partial",
                }],
                "figure_catalog": [{"label": "3", "page": 4}],
                "recipe": None,
                "reliability": {
                    "usable_for": ["curve_shape", "physical_x_peak_positions"],
                    "not_usable_for": ["absolute_y_or_capacity_quantification"],
                },
            },
        },
    }])
    assert "Fixture paper" in answer
    assert "Figure 3（第4页，XRD）" in answer
    assert "x_real_y_pixel" in answer
    assert "absolute_y_or_capacity_quantification" in answer
    assert "[来源: process_paper]" in answer


def test_paper_tools_are_registered_for_api_and_worker() -> None:
    assert "paper.process" in KNOWN_OPERATIONS
    assert "paper.batch" in KNOWN_OPERATIONS
    assert "paper.process" in OPERATION_RESOURCES
    assert "paper.batch" in OPERATION_RESOURCES
    assert "paper.process" in HANDLERS
    assert "paper.batch" in HANDLERS


def test_paper_api_creates_durable_jobs() -> None:
    client = TestClient(app)
    user = f"paper-api-{uuid.uuid4().hex[:10]}"
    response = client.post(
        "/v1/papers/process",
        headers={"X-User-Id": user},
        json={
            "pdf_path": "fixture.pdf",
            "mode": "summary",
            "material_task": "peaks",
            "session_id": "paper-api",
        },
    )
    assert response.status_code == 200
    job = response.json()["job"]
    assert job["operation"] == "paper.process"
    assert job["input_json"]["mode"] == "summary"
    assert job["input_json"]["material_task"] == "peaks"

    batch = client.post(
        "/v1/papers/batch",
        headers={"X-User-Id": user},
        json={
            "message": "批量处理论文",
            "items": [{"attachment_path": "a.pdf", "display_name": "a.pdf"}],
            "mode": "full",
            "material_task": "peaks",
            "session_id": "paper-api",
        },
    )
    assert batch.status_code == 200
    batch_job = batch.json()["job"]
    assert batch_job["operation"] == "paper.batch"
    assert batch_job["input_json"]["items"][0]["display_name"] == "a.pdf"
    assert batch_job["input_json"]["material_task"] == "peaks"


def test_paper_batch_writes_manifest_and_compact_bundle(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import agent.worker as worker

    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(
        worker,
        "CONFIG",
        {"paths": {"uploads_dir": "uploads", "outputs_dir": "outputs"}},
    )
    monkeypatch.setattr(worker, "set_job_progress", lambda *args, **kwargs: None)

    upload = tmp_path / "uploads" / "user" / "paper.pdf"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"%PDF-1.4 fixture")

    def fake_process_paper(pdf_path: str, output_dir: str | None = None, **kwargs):
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        paper_id = hashlib.sha256(Path(pdf_path).read_bytes()).hexdigest()[:16]
        paper = {
            "schema_version": "materials-agent/paper/v1",
            "paper_id": paper_id,
            "status": "ok",
            "metadata": {"title": "Fixture paper", "pages": 7},
            "summary": {"abstract": "Fixture abstract."},
            "figures": [{
                "label": "3",
                "page": 4,
                "chart_family": "XRD",
                "n_curves": 2,
                "coordinate_spaces": ["x_real_y_pixel"],
                "status": "partial",
            }],
            "figure_catalog": [{"label": "3", "page": 4}],
            "reliability": {"status": "ok", "usable_for": ["figure_catalog"]},
        }
        (destination / "paper.json").write_text(
            json.dumps(paper, ensure_ascii=False),
            encoding="utf-8",
        )
        (destination / "paper.md").write_text("# Fixture paper\n", encoding="utf-8")
        (destination / "paper_bundle.zip").write_bytes(b"nested bundle")
        (destination / "progress.json").write_text("{}", encoding="utf-8")
        return {
            "status": "ok",
            "result": paper,
            "source": "test",
            "caveat": "test fixture",
            "paper_json_file": str(destination / "paper.json"),
            "bundle_file": str(destination / "paper_bundle.zip"),
        }

    monkeypatch.setattr("agent.paper_processor.process_paper", fake_process_paper)
    job = {
        "job_id": "job_paper_batch",
        "request_id": "req_paper_batch",
        "user_id": "user",
        "session_id": "session",
        "workflow_id": "workflow",
    }
    result = _paper_batch(
        {
            "items": [
                {"attachment_path": "paper.pdf", "display_name": "paper.pdf"}
            ],
            "mode": "figures",
        },
        job,
    )

    assert result["status"] == "ok"
    assert result["succeeded"] == 1
    assert result["items"][0]["figures"] == 1
    assert result["items"][0]["curves"] == 2
    assert result["items"][0]["result"]["delivery"]["pages"] == 7
    assert result["items"][0]["result"]["delivery"]["chart_family"] == "XRD"
    assert result["items"][0]["result"]["delivery"]["analyzed_figures"] == 1
    assert result["items"][0]["result"]["delivery"]["figures_summary"] == [{
        "label": "3",
        "page": 4,
        "chart_family": "XRD",
        "n_curves": 2,
        "coordinate_spaces": ["x_real_y_pixel"],
        "status": "partial",
    }]
    assert Path(result["summary_file"]).is_file()
    assert Path(result["training_manifest_file"]).is_file()
    assert len(Path(result["training_manifest_file"]).read_text(
        encoding="utf-8"
    ).splitlines()) == 1
    assert Path(result["bundle_file"]).is_file()
    with zipfile.ZipFile(result["bundle_file"]) as archive:
        names = set(archive.namelist())
    expected_paper_id = hashlib.sha256(upload.read_bytes()).hexdigest()[:16]
    assert "batch_summary.json" in names
    assert "training_manifest.jsonl" in names
    assert f"papers/{expected_paper_id}/paper.json" in names
    assert not any(name.endswith(".zip") for name in names)
    assert not any(name.endswith("progress.json") for name in names)


def test_paper_process_worker_forwards_material_task(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import agent.worker as worker

    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(
        worker,
        "CONFIG",
        {"paths": {"uploads_dir": "uploads", "outputs_dir": "outputs"}},
    )
    monkeypatch.setattr(worker, "set_job_progress", lambda *args, **kwargs: None)
    upload = tmp_path / "uploads" / "user" / "paper.pdf"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes(b"%PDF-1.4 fixture")
    captured: dict = {}

    def fake_process_paper(pdf_path: str, output_dir: str | None = None, **kwargs):
        captured.update(kwargs)
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        return {"status": "ok", "result": {"paper_id": "fixture"}}

    monkeypatch.setattr("agent.paper_processor.process_paper", fake_process_paper)
    job = {
        "job_id": "job_paper_process",
        "request_id": "req_paper_process",
        "user_id": "user",
        "session_id": "session",
        "workflow_id": "workflow",
    }

    result = worker._paper_process(
        {
            "pdf_path": "paper.pdf",
            "mode": "figure",
            "figure_label": "3",
            "material_task": "peaks",
        },
        job,
    )

    assert result["status"] == "ok"
    assert captured["figure_label"] == "3"
    assert captured["material_task"] == "peaks"
