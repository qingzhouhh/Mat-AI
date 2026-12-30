#!/usr/bin/env python3
"""Live, isolated probes for the repository's existing demo sample assets."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = Path(__file__).resolve().parent
BASE_URL = "http://127.0.0.1:8090"

PROBES = [
    {
        "probe_id": "SP-01",
        "file": "data/demo_samples/05_p06_wang_li_ion.pdf",
        "prompt": "请总结这份论文 PDF 的研究内容、主要结论、图表与实验配方；保留来源页码和需要人工复核的内容。",
    },
    {
        "probe_id": "SP-02",
        "file": "data/demo_samples/06_li_s_bht_curves.pdf",
        "prompt": "请解析这份论文中的图表、坐标空间和曲线信息，提取可下载的结构化结果并说明可靠性边界。",
    },
    {
        "probe_id": "SP-03",
        "file": "data/demo_samples/10_sno2_xrd.jpg",
        "prompt": "分析这张 XRD 图谱，提取曲线与候选峰位，并说明坐标标定和可靠性。",
    },
    {
        "probe_id": "SP-04",
        "file": "data/demo_samples/11_rietveld_template.jpg",
        "prompt": "解析这张 Rietveld 图模板，识别 Sim、Exp、Difference、Bragg 反射标记、坐标空间与可靠性；不要臆造 Rwp 数值。",
    },
    {
        "probe_id": "SP-05",
        "file": "data/demo_samples/03_al2p_xps.jpg",
        "prompt": "识别这张 XPS 图谱，提取曲线、候选峰位和坐标空间，说明是否具备定量条件。",
    },
    {
        "probe_id": "SP-06",
        "file": "data/demo_samples/04_si2p_xps.jpg",
        "prompt": "识别这张 XPS 图谱，提取曲线、候选峰位和坐标空间，说明是否具备定量条件。",
    },
    {
        "probe_id": "SP-07",
        "file": "data/demo_samples/07_vs4_raman.jpg",
        "prompt": "分析这张 Raman 对比谱，识别曲线数量和图例绑定，并提取每条曲线的候选峰位。",
    },
]


def wait_job(job_id: str, headers: dict[str, str], timeout: float = 480.0) -> tuple[dict, dict, int, float]:
    started = time.monotonic()
    job: dict = {}
    while time.monotonic() - started < timeout:
        response = requests.get(
            f"{BASE_URL}/v1/jobs/{job_id}", headers=headers, timeout=30
        )
        response.raise_for_status()
        job = response.json().get("job", response.json())
        if job.get("status") in {"succeeded", "failed", "cancelled"}:
            break
        time.sleep(1.0)
    result_response = requests.get(
        f"{BASE_URL}/v1/jobs/{job_id}/result", headers=headers, timeout=30
    )
    try:
        result = result_response.json()
    except Exception:
        result = {"raw": result_response.text[:4000]}
    return job, result, result_response.status_code, round((time.monotonic() - started) * 1000, 1)


def run_probe(probe: dict) -> dict:
    path = ROOT / probe["file"]
    user_id = f"studio-sample-{probe['probe_id'].lower()}-{uuid.uuid4().hex[:8]}"
    headers = {"X-User-Id": user_id}
    started = time.monotonic()
    with path.open("rb") as handle:
        upload_response = requests.post(
            f"{BASE_URL}/v1/uploads",
            headers=headers,
            files={"file": (path.name, handle)},
            timeout=60,
        )
    upload = upload_response.json() if upload_response.status_code == 200 else {"detail": upload_response.text[:1000]}
    record = {
        "probe_id": probe["probe_id"],
        "file": probe["file"],
        "file_bytes": path.stat().st_size,
        "prompt": probe["prompt"],
        "user_id": user_id,
        "upload_http_status": upload_response.status_code,
        "upload": upload,
    }
    if upload_response.status_code != 200:
        record["technical_pass"] = False
        record["duration_ms"] = round((time.monotonic() - started) * 1000, 1)
        return record
    chat_response = requests.post(
        f"{BASE_URL}/v1/chat",
        headers=headers,
        json={
            "message": probe["prompt"],
            "attachment_path": upload["path"],
            "session_id": f"sample-{uuid.uuid4().hex[:10]}",
            "answer_mode": "auto",
        },
        timeout=60,
    )
    record["chat_http_status"] = chat_response.status_code
    if chat_response.status_code == 200:
        job_id = chat_response.json()["job"]["job_id"]
        job, result, result_http, wait_ms = wait_job(job_id, headers)
        record.update(
            {
                "job_id": job_id,
                "job_status": job.get("status"),
                "job_error": {
                    "code": job.get("error_code"),
                    "detail": job.get("error_detail"),
                },
                "result_http_status": result_http,
                "wait_ms": wait_ms,
            }
        )
        if result_http == 200:
            envelope = result.get("result") or {}
            record.update(
                {
                    "envelope_status": envelope.get("status"),
                    "outcome_class": envelope.get("outcome_class"),
                    "review_required": envelope.get("review_required"),
                    "verification_status": (envelope.get("verification") or {}).get("status"),
                    "answer": envelope.get("answer"),
                    "answer_chars": len(envelope.get("answer") or ""),
                    "tool_names": [
                        item.get("tool")
                        for item in envelope.get("evidence") or []
                        if isinstance(item, dict)
                    ],
                    "artifact_ids": envelope.get("artifact_ids") or [],
                    "trace_id": envelope.get("trace_id"),
                }
            )
        record["technical_pass"] = (
            chat_response.status_code == 200
            and job.get("status") == "succeeded"
            and result_http == 200
        )
    else:
        try:
            record["error"] = chat_response.json()
        except Exception:
            record["error"] = chat_response.text[:2000]
        record["technical_pass"] = False
    record["duration_ms"] = round((time.monotonic() - started) * 1000, 1)
    return record


def main() -> None:
    results = []
    for probe in PROBES:
        result = run_probe(probe)
        results.append(result)
        print(
            result["probe_id"],
            result["file"],
            result.get("job_status"),
            result.get("envelope_status"),
            result.get("review_required"),
            result.get("duration_ms"),
            flush=True,
        )
    payload = {
        "schema_version": "materials-agent/studio-demo-sample-pack-live/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_url": BASE_URL,
        "results": results,
    }
    (AUDIT_DIR / "raw" / "studio_demo_sample_pack_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
