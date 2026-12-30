from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.runtime import stage8_acceptance as stage8


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_real_pdf_requires_authorized_input_and_never_fabricates_success(tmp_path: Path) -> None:
    missing = stage8.evaluate_real_pdf(tmp_path, None)
    assert missing["status"] == "requires_live_dataset"
    assert missing["ok"] is False

    no_file = stage8.evaluate_real_pdf(tmp_path, tmp_path / "missing.pdf")
    assert no_file["status"] == "unavailable"
    assert no_file["ok"] is False


def test_real_pdf_evaluation_reads_artifacts_and_verifies_page_citations(tmp_path: Path) -> None:
    source = tmp_path / "authorized.pdf"
    source.write_bytes(b"%PDF-1.7\nfixture\n")

    def processor(path: str, *, output_dir: str, **_: Any) -> dict[str, Any]:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "document.md").write_text(
            "<!-- page 1 -->\nCathode stability.\n<!-- page 2 -->\nCycle retention is 91 percent.\n",
            encoding="utf-8",
        )
        _write(destination / "document.json", {
            "pages": 2,
            "page_text": [
                {"page": 1, "text": "Cathode stability."},
                {"page": 2, "text": "Cycle retention is 91 percent."},
            ],
        })
        (destination / "paper.md").write_text("# Result\nCycle retention is 91 percent.\n", encoding="utf-8")
        (destination / "figures").mkdir()
        (destination / "figures" / "fig1.png").write_bytes(b"fixture-image")
        _write(destination / "figure_catalog.json", {
            "figures": [{
                "figure_id": "p2_f1",
                "label": "1",
                "page": 2,
                "caption": "Figure 1. Cycle retention.",
                "image": "figures/fig1.png",
                "is_chart": True,
            }]
        })
        return {
            "status": "ok",
            "result": {
                "paper_id": "fixture-paper",
                "status": "partial",
                "metadata": {"title": "Cathode stability", "year": 2026, "doi": "10.0/fixture", "pages": 2},
                "summary": {"abstract": "Cathode stability and cycle retention."},
                "figure_catalog": [{
                    "figure_id": "p2_f1",
                    "label": "1",
                    "page": 2,
                    "caption": "Figure 1. Cycle retention.",
                    "image": "figures/fig1.png",
                    "is_chart": True,
                }],
                "tables": [],
            },
        }

    report = stage8.evaluate_real_pdf(
        tmp_path,
        source,
        output_dir=tmp_path / "artifact",
        processor=processor,
    )
    assert report["status"] == "verified", report
    assert report["ok"] is True
    assert report["document"]["page_count"] == 2
    assert report["document"]["nonempty_page_count"] == 2
    assert report["figures"]["captioned_and_page_bound"] == 1
    assert report["retrieval_and_citation"]["ok"] is True
    assert report["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert report["limitations"]


def test_http_acceptance_checks_health_ready_version_and_trace_404(monkeypatch) -> None:
    responses = {
        "/health": {"ok": True, "status_code": 200, "json": {"status": "ok"}},
        "/ready": {
            "ok": True,
            "status_code": 200,
            "json": {"ready": True, "core_ready": True},
        },
        "/version": {
            "ok": True,
            "status_code": 200,
            "json": {"agent_api": "v1", "runtime_contract": {}},
        },
    }

    def fake_http(url: str, *, timeout: float = 10.0) -> dict[str, Any]:
        if "/v1/traces/" in url:
            return {
                "ok": False,
                "status_code": 404,
                "json": {"error": {"code": "trace_not_found"}},
            }
        for suffix, payload in responses.items():
            if url.endswith(suffix):
                return payload
        raise AssertionError(url)

    monkeypatch.setattr(stage8, "_http_json", fake_http)
    report = stage8.run_http_acceptance("http://127.0.0.1:8090")
    assert report["status"] == "verified"
    assert report["ok"] is True
    assert report["trace_query_error_contract"]["ok"] is True


def test_evidence_fusion_keeps_missing_holdout_explicit(tmp_path: Path) -> None:
    report = stage8.run_evidence_fusion_acceptance(
        tmp_path,
        dataset_dir=tmp_path / "missing-dataset",
        candidates_path=tmp_path / "missing-candidates.json",
    )
    assert report["status"] == "requires_live_dataset"
    assert report["ok"] is False
    assert report["sample_predictions"] == []

    dataset = tmp_path / "dataset"
    candidates = tmp_path / "candidates.json"
    dataset.mkdir()
    candidates.write_text("{}\n", encoding="utf-8")

    def ungrounded_evaluator(_dataset: Path, _candidates: Path) -> dict[str, Any]:
        return {"status": "verified", "ok": True, "sample_predictions": []}

    ungrounded = stage8.run_evidence_fusion_acceptance(
        tmp_path,
        dataset_dir=dataset,
        candidates_path=candidates,
        evaluator=ungrounded_evaluator,
    )
    assert ungrounded["status"] == "needs_review"
    assert ungrounded["ok"] is False


def test_live_model_acceptance_separates_contract_from_real_inference(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    checkpoint = model_dir / "axis.pt"
    checkpoint.write_bytes(b"stage8-model-fixture")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    _write(tmp_path / "deploy" / "model_assets.manifest.json", {
        "schema_version": "materials-agent/model-assets/v1",
        "profiles": {"full_demo": {}},
        "assets": [{
            "id": "matcurvs-axis-yolo",
            "role": "axis detector",
            "paths": ["models/axis.pt"],
            "bytes": checkpoint.stat().st_size,
            "sha256": digest,
            "profiles": ["full_demo"],
        }],
    })

    contract_only = stage8.run_live_model_acceptance(
        tmp_path,
        profile="full_demo",
        verify_hash=True,
        deep_model_probes=False,
        probe_fn=lambda *_: {
            "status": "contract_verified",
            "loaded": False,
            "inference_ok": False,
        },
    )
    assert contract_only["status"] == "contract_verified"
    assert contract_only["all_loaded"] is False

    verified = stage8.run_live_model_acceptance(
        tmp_path,
        profile="full_demo",
        verify_hash=True,
        deep_model_probes=True,
        probe_fn=lambda *_: {
            "status": "verified",
            "loaded": True,
            "inference_ok": True,
        },
    )
    assert verified["status"] == "verified"
    assert verified["all_loaded"] is True
    assert verified["all_inference_ok"] is True


def test_trace_and_fault_acceptance_is_deterministic_and_preserves_fixture_boundary() -> None:
    scene_ids = [
        "model_inference_failure",
        "gpu_insufficient_memory",
        "model_arbitration_conflict",
        "low_confidence_refusal",
    ]

    def stage7_runner(*_, **__) -> dict[str, Any]:
        return {
            "core_flow": {"ok": True},
            "trace_link": {"ok": True, "tool_invocation_count": 1, "model_trace_persisted": True, "trace_id": "trace"},
            "scene_matrix": [
                {"id": scene_id, "evidence": {"status": "verified"}}
                for scene_id in scene_ids
            ],
            "summary": {"scene_total": len(scene_ids)},
        }

    report = stage8.run_trace_and_fault_acceptance(
        Path(__file__).resolve().parents[2],
        stage7_runner=stage7_runner,
    )
    assert report["status"] == "verified", report
    assert report["ok"] is True
    assert report["unavailable_checks"] == []
    assert report["note"].startswith("All injected failures are fixtures")
