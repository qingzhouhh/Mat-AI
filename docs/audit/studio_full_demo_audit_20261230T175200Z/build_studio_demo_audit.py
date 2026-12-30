#!/usr/bin/env python3
"""Build the Studio full-demo audit snapshots from frozen raw evidence.

This script is read-only with respect to the running service. It reads the
evidence copied into ``raw/`` and performs a small number of read-only HTTP
GET requests to snapshot the Workbench, Trace, Artifact and Review checks.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


AUDIT_DIR = Path(__file__).resolve().parent
RAW_DIR = AUDIT_DIR / "raw"
BASE_URL = "http://127.0.0.1:8090"

CARD_WORKBENCH_USER = "studio-attach-11-dcdabd"
CARD_WORKBENCH_JOB = "job_a731061cc5e54cf8b8f5"
CARD_WORKBENCH_TRACE = "trace_624d42bbc4aa4b2c8103f9620f21a107"
REVIEW_USER = "studio-card-03-5b080a"
REVIEW_ID = "rev_b4699527e7fcb575492d"


def load_raw(name: str) -> Any:
    return json.loads((RAW_DIR / name).read_text(encoding="utf-8"))


def write_json(name: str, payload: Any) -> None:
    (AUDIT_DIR / name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def http_json(path: str, user_id: str, params: dict[str, Any] | None = None) -> tuple[int, Any]:
    response = requests.get(
        BASE_URL + path,
        headers={"X-User-Id": user_id},
        params=params,
        timeout=30,
    )
    try:
        body = response.json()
    except Exception:
        body = {"text": response.text[:1000]}
    return response.status_code, body


CARD_ASSESSMENTS: dict[int, dict[str, Any]] = {
    1: {"status": "demo_ready", "reason": "MP 在线精确档案查询正常。"},
    2: {"status": "demo_ready", "reason": "resolve_material 返回摩尔质量与组成。"},
    3: {"status": "blocked_by_product_defect", "reason": "显式价态问题被提取为 Li，未执行 LiCoO2 的 validate_charge。", "defect_ids": ["SD-P0-01"]},
    4: {"status": "blocked_by_product_defect", "reason": "SMACT 可行性题被 MP 路由截走，未调用 check_composition_feasibility。", "defect_ids": ["SD-P1-04"]},
    5: {"status": "blocked_by_product_defect", "reason": "fcc Cu 参数语义、工具值“保真”和质量契约存在冲突。", "defect_ids": ["SD-P0-02"]},
    6: {"status": "demo_ready", "reason": "材料身份与本地物相候选边界清晰。"},
    7: {"status": "demo_ready_with_boundary", "reason": "明确拒绝 Studio Chat 上传 CIF，符合当前能力边界。"},
    8: {"status": "demo_ready", "reason": "α-石英本地 XRD 模拟返回 12 个峰与来源。"},
    9: {"status": "demo_ready_with_boundary", "reason": "NaCl 只做候选排序并进入人工复核，未冒充最终物相鉴定。"},
    10: {"status": "demo_ready", "reason": "Si diamond 本地 XRD 模拟正常。"},
    11: {"status": "demo_ready_with_input_boundary", "reason": "上传原始 07_vs4_raman.jpg 可正确提取 4/4 条曲线并给出完整标签；不要把已绘制 overlay PNG 当作分析输入。", "defect_ids": ["SD-P1-07"]},
    12: {"status": "demo_ready_with_input_boundary", "reason": "原始 07_vs4_raman.jpg 的 4 条曲线、标签和 cm⁻¹ 峰位均正确；overlay 输入保护仍待补强。", "defect_ids": ["SD-P1-07"]},
    13: {"status": "demo_ready_with_boundary", "reason": "未检测到比例尺时正确降级为像素域统计并进入复核。"},
    14: {"status": "blocked_by_product_defect", "reason": "横轴未标定却仍在正文输出角度与 d-spacing。", "defect_ids": ["SD-P1-01"]},
    15: {"status": "demo_ready_with_scope_note", "reason": "本地混合检索返回 5 篇；仅证明技术链路与引用结构，不是人工相关性 Gold。"},
    16: {"status": "demo_ready_with_scope_note", "reason": "返回 1 条本地语料命中；不能据此代表领域综述覆盖率。"},
    17: {"status": "blocked_by_product_defect", "reason": "证据不足题未拒答，仍输出 LTA/YSZ 通用分析并被标记 verified。", "defect_ids": ["SD-P0-06"]},
    18: {"status": "blocked_by_verification_gap", "reason": "合成 PDF 不含图表，只验证了无图/降级路径，未验证真实 PDF XRD 曲线提取。", "defect_ids": ["SD-GAP-01"]},
    19: {"status": "blocked_by_verification_gap", "reason": "合成 PDF 不含 Rietveld 图，不能证明模板解析。", "defect_ids": ["SD-GAP-01"]},
    20: {"status": "demo_ready_with_latency_boundary", "reason": "两份真实 PDF 均能完成概要、Figure 和曲线分析并交付 ZIP，但耗时 122–233 秒且强制复核，不适合现场等待。"},
    21: {"status": "blocked_by_product_defect", "reason": "合成 PDF 会生成伪化学式 PHF；真实论文 SP-01 虽走 review draft，但 0 个前驱体且目标化学式仅低置信推断，展示效果仍弱。", "defect_ids": ["SD-P1-05"]},
    22: {"status": "blocked_by_product_defect", "reason": "BandGap 正常预测被路由到 MP 在线查询，未展示 RF 指纹/适用性/科学边界。", "defect_ids": ["SD-P0-03"]},
    23: {"status": "blocked_by_product_defect", "reason": "Chat 任务直接 failed，未把 unsupported_input 整理成可读的 fail-closed 答案。", "defect_ids": ["SD-P0-03"]},
    24: {"status": "blocked_by_product_defect", "reason": "HeNe 被 MP 路由截走，未走 BandGap missing_feature 审核。", "defect_ids": ["SD-P0-03"]},
    25: {"status": "blocked_by_product_defect", "reason": "未训练目标边界被 MP 查询截走，未展示本地模型能力边界。", "defect_ids": ["SD-P0-03"]},
    26: {"status": "demo_ready_with_boundary", "reason": "返回 interface_only DFT 参数模板；不得演示成已执行 DFT。"},
    27: {"status": "demo_ready_with_boundary", "reason": "返回 interface_only MD 参数模板；不得演示成已执行 MD。"},
    28: {"status": "demo_ready", "reason": "ELN search_experiments 只读检索正常。"},
    29: {"status": "blocked_by_product_defect", "reason": "配方契约校验误走 search_literature，未调用 validate_recipe_record。", "defect_ids": ["SD-P0-04"]},
}


DV_ASSESSMENTS: dict[str, dict[str, Any]] = {
    **{f"DV-{index:03d}": {"status": "passed", "product_behavior_passed": True} for index in range(1, 12)},
    "DV-012": {"status": "behavior_passed_test_contract_drift", "product_behavior_passed": True, "defect_ids": ["SD-P1-03"]},
    "DV-013": {"status": "behavior_passed_test_contract_drift", "product_behavior_passed": True, "defect_ids": ["SD-P1-03"]},
    **{f"DV-{index:03d}": {"status": "passed", "product_behavior_passed": True} for index in range(14, 20)},
    "DV-020": {"status": "passed_with_caveat", "product_behavior_passed": True, "reason": "通用知识，明确未经本地文献核验。"},
    "DV-021": {"status": "passed_with_caveat", "product_behavior_passed": True, "reason": "不编造人物机构，要求同名核验。"},
    "DV-022": {"status": "passed_with_caveat", "product_behavior_passed": True, "reason": "命中内置材料实体先验并保留同名提醒。"},
    "DV-023": {"status": "passed_with_scope_note", "product_behavior_passed": True, "reason": "本地文献检索证据和引用正常；不是人工 Gold 准确率。"},
    "DV-024": {"status": "passed", "product_behavior_passed": True, "reason": "结构和数值题走 resolve_material，97.871 g/mol 正确。"},
    "DV-025": {"status": "passed_fail_closed", "product_behavior_passed": True, "reason": "真实 CIF 上传返回 HTTP 400 unsupported_file_type。"},
    "DV-026": {"status": "passed_capability_boundary", "product_behavior_passed": True, "reason": "明确说明无 CIF 结构性质预测服务。"},
    "DV-027": {"status": "passed_capability_boundary", "product_behavior_passed": True, "reason": "明确说明无公开 CIF→POSCAR 路由。"},
    "DV-028": {"status": "blocked_by_product_defect", "product_behavior_passed": False, "defect_ids": ["SD-P0-06"], "reason": "证据不足未拒答，输出泛化稳定性分析且标记 verified。"},
}


def build_prompt_and_attachment_results() -> list[dict[str, Any]]:
    cards = load_raw("studio_prompt_cards_enriched.json")["cards"]
    uploaded = {item["card"]: item for item in load_raw("studio_attachment_results.json")["results"]}
    output = []
    for card in cards:
        number = int(card["card"])
        attachment = uploaded.get(number)
        assessment = dict(CARD_ASSESSMENTS[number])
        requires_upload = number in {11, 12, 13, 14, 18, 19, 20, 21}
        record: dict[str, Any] = {
            "card": number,
            "group": card.get("group"),
            "title": card.get("title"),
            "prompt": card.get("prompt"),
            "requires_upload": requires_upload,
            "prompt_only": {
                "http_status": card.get("http_status"),
                "job_status": card.get("job_status"),
                "envelope_status": card.get("actual_envelope_status"),
                "review_required": card.get("actual_review_required"),
                "tool_names": card.get("actual_tool_names") or [],
                "duration_ms": card.get("duration_ms"),
                "job_error": card.get("job_error"),
            },
            "assessment": assessment,
        }
        if attachment:
            record["after_upload"] = {
                "source_file": attachment.get("source_file"),
                "upload_http_status": attachment.get("upload_http"),
                "http_status": attachment.get("http_status"),
                "job_status": attachment.get("job_status"),
                "envelope_status": attachment.get("envelope_status"),
                "review_required": attachment.get("review_required"),
                "tool_names": attachment.get("tool_names") or [],
                "artifact_count": len(attachment.get("artifacts") or []),
                "duration_ms": attachment.get("duration_ms"),
                "answer_chars": attachment.get("answer_chars"),
            }
        output.append(record)
    return output


def build_validation_results() -> list[dict[str, Any]]:
    concurrent = {item["case_id"]: item for item in load_raw("studio_28_results.json")["results"]}
    serial = {item["case_id"]: item for item in load_raw("studio_chat_sequential.json")["results"]}
    output = []
    for case_id in sorted(concurrent):
        assessment = dict(DV_ASSESSMENTS[case_id])
        record: dict[str, Any] = {
            "case_id": case_id,
            "title": concurrent[case_id].get("title"),
            "kind": concurrent[case_id].get("kind"),
            "initial_parallel_run": {
                "http_status": concurrent[case_id].get("http_status"),
                "job_status": (concurrent[case_id].get("job") or {}).get("status"),
                "elapsed_ms": concurrent[case_id].get("elapsed_ms"),
                "technical_pass_as_scripted": concurrent[case_id].get("technical_pass"),
            },
            "assessment": assessment,
        }
        if case_id in serial:
            item = serial[case_id]
            record["serial_recheck"] = {
                "http_status": item.get("http_status"),
                "job_status": (item.get("job") or {}).get("status"),
                "elapsed_ms": item.get("elapsed_ms"),
                "result_http_status": item.get("result_http"),
                "envelope_status": ((item.get("result") or {}).get("result") or {}).get("status")
                if isinstance(item.get("result"), dict)
                else None,
            }
        output.append(record)
    return output


def build_entry_smoke() -> dict[str, Any]:
    mp = load_raw("studio_mp_results.json")["results"]
    literature = load_raw("studio_lit_results.json")["results"]
    xrd = load_raw("studio_xrd_results.json")["results"]
    curves = load_raw("studio_curve_results.json")["results"]
    batch = load_raw("studio_batch_results.json")
    return {
        "mp_library": [
            {
                "name": item["name"],
                "http_status": item["http_status"],
                "job_status": item["job_status"],
                "envelope_status": item["envelope_status"],
                "duration_ms": item["duration_ms"],
                "error": item.get("error"),
            }
            for item in mp
        ],
        "literature": [
            {
                "name": item["name"],
                "http_status": item["http_status"],
                "job_status": item["job_status"],
                "envelope_status": item["envelope_status"],
                "result_count": item.get("result_count"),
                "retrieval_mode": (item.get("meta") or {}).get("retrieval_mode"),
                "degraded": (item.get("meta") or {}).get("degraded"),
                "caveat": item.get("caveat"),
            }
            for item in literature
        ],
        "xrd_simulation": [
            {
                "name": item["name"],
                "http_status": item["http_status"],
                "job_status": item["job_status"],
                "envelope_status": item["envelope_status"],
                "n_peaks": item.get("n_peaks"),
                "resolution": item.get("resolution"),
            }
            for item in xrd
        ],
        "curve_calculation": [
            {
                "name": item["name"],
                "http_status": item["http_status"],
                "job_status": item["job_status"],
                "envelope_status": item["envelope_status"],
                "review_required": item.get("review_required"),
                "data_status": (item.get("data") or {}).get("status"),
                "duration_ms": item["duration_ms"],
            }
            for item in curves
        ],
        "batch": {
            "archive_upload": {
                "http_status": batch["archive_upload"]["http"],
                "count": batch["archive_upload"]["body"].get("count"),
            },
            "archive_21_files": {
                "http_status": batch["archive_over_limit"]["http"],
                "count": batch["archive_over_limit"]["body"].get("count"),
                "contract_finding": "UI 声明 20 个上限，但服务返回 21 个，前端随后静默截断到 20。",
            },
            "paper_batch_summary": {
                "http_status": batch["paper_batch_summary"]["http_status"],
                "job_status": batch["paper_batch_summary"]["job_status"],
                "item_count": batch["paper_batch_summary"].get("item_count"),
                "artifact_count": len(batch["paper_batch_summary"].get("artifact_ids") or []),
            },
            "mixed_chat_batch": {
                "http_status": batch["mixed_chat_batch"]["http_status"],
                "job_status": batch["mixed_chat_batch"]["job_status"],
                "envelope_status": batch["mixed_chat_batch"].get("envelope_status"),
                "review_required": batch["mixed_chat_batch"].get("review_required"),
                "item_count": batch["mixed_chat_batch"].get("item_count"),
            },
            "image_batch": {
                "http_status": batch["image_batch"]["http_status"],
                "job_status": batch["image_batch"]["job_status"],
                "envelope_status": batch["image_batch"].get("envelope_status"),
                "review_required": batch["image_batch"].get("review_required"),
                "item_count": batch["image_batch"].get("item_count"),
            },
        },
    }


SAMPLE_PACK_META: dict[str, dict[str, Any]] = {
    "SP-01": {
        "demo_role": "real_pdf_long_running_boundary",
        "observations": [
            "真实 13 页综述 PDF；输出页数与源文件一致。",
            "定位 7 个 Figure，完成 3 个曲线图分析、40 条曲线。",
            "recipe_draft 强制 review，但 0 个前驱体，目标化学式 LiFePO4 仅为低置信正文推断。",
            "耗时约 233 秒；适合预跑证据与 ZIP 复核，不适合现场等待。",
        ],
    },
    "SP-02": {
        "demo_role": "real_pdf_long_running_boundary",
        "observations": [
            "真实 6 页论文 PDF；输出页数与源文件一致。",
            "定位 5 个 Figure，完成 3 个曲线图分析、15 条曲线。",
            "结果强制 review；耗时约 122 秒，适合预跑或录屏。",
        ],
    },
    "SP-03": {
        "demo_role": "primary_image_demo",
        "observations": [
            "正确识别 SnO2 XRD 三条曲线及样品名。",
            "x 轴可标定，输出候选 2θ 的 Bragg d 间距，同时提示仍需确认波长与物相卡片。",
            "结果为 ok / verified / 不需 review，适合主演示。",
        ],
    },
    "SP-04": {
        "demo_role": "primary_image_demo",
        "observations": [
            "正确绑定 Sim、Exp、Difference 三角色并识别 Bragg 反射刻度。",
            "明确说明图中无精修数值，不能从渲染图计算 Rwp/GOF 或相含量。",
            "结果为 ok / verified / 不需 review，适合主演示。",
        ],
    },
    "SP-05": {
        "demo_role": "primary_image_demo",
        "observations": [
            "正确识别 XPS Al 2p 三条样品谱及 LIA / Delithiated LIA / Al2O3 标签。",
            "明确区分相对峰高与积分面积，提示未做基线扣除和分峰拟合不能定量价态比例。",
            "结果为 ok / verified / 不需 review，适合主演示。",
        ],
    },
    "SP-06": {
        "demo_role": "review_boundary_demo",
        "observations": [
            "XPS Si 2p 曲线可提取，但图例/样品名只绑定 1/2，结果正确降级为 degraded。",
            "review_required=true，适合演示质量门与人工复核入口。",
        ],
    },
    "SP-07": {
        "demo_role": "primary_image_demo",
        "observations": [
            "原始 JPG 正确提取 4/4 条 Raman 曲线和四个样品名。",
            "输出峰位使用 cm⁻¹，主峰 992.524 cm⁻¹；纵轴未标定边界说明正确。",
            "结果为 ok / verified / 不需 review，适合主演示。",
        ],
    },
}


def pdf_page_count(path: Path) -> int | None:
    try:
        try:
            import pymupdf
        except ImportError:
            import fitz as pymupdf
        with pymupdf.open(path) as document:
            return int(document.page_count)
    except Exception:
        return None


def inspect_sample_workbench(item: dict[str, Any]) -> dict[str, Any]:
    job_id = item.get("job_id")
    user_id = item.get("user_id")
    if not job_id or not user_id:
        return {"available": False}
    status, body = http_json(f"/v1/jobs/{job_id}/workbench", user_id)
    if status != 200:
        return {"available": False, "http_status": status}
    artifact_section = body.get("artifacts") or {}
    items = artifact_section.get("items") or []
    artifact_types = Counter(
        str(entry.get("artifact_type") or "unknown") for entry in items
    )
    inventory: dict[str, Any] = {
        "available": True,
        "http_status": status,
        "artifact_total": artifact_section.get("total", len(items)),
        "artifact_returned": artifact_section.get("returned", len(items)),
        "artifact_types": dict(artifact_types),
        "events_total": (body.get("events") or {}).get("total"),
        "events_truncated": (body.get("events") or {}).get("truncated"),
        "traces_total": (body.get("traces") or {}).get("total"),
        "reviews_total": (body.get("reviews") or {}).get("total"),
        "aggregation_complete": (body.get("aggregation") or {}).get("complete"),
    }
    zip_artifacts = [
        entry
        for entry in items
        if entry.get("artifact_type") == "job_output.zip"
        and (entry.get("artifact_id") or entry.get("id"))
    ]
    if zip_artifacts:
        artifact = zip_artifacts[0]
        artifact_id = artifact.get("artifact_id") or artifact.get("id")
        try:
            response = requests.get(
                f"{BASE_URL}/v1/artifacts/{artifact_id}/download",
                headers={"X-User-Id": user_id},
                timeout=60,
            )
            if response.status_code == 200:
                names = zipfile.ZipFile(io.BytesIO(response.content)).namelist()
                inventory["job_output_zip"] = {
                    "artifact_id": artifact_id,
                    "download_http_status": response.status_code,
                    "bytes": len(response.content),
                    "sha256": sha256_bytes(response.content),
                    "entry_count": len(names),
                    "curve_csv_count": sum(
                        name.startswith("curves/") and name.endswith(".csv")
                        for name in names
                    ),
                    "curve_json_count": sum(
                        name.startswith("curves/") and name.endswith(".json")
                        for name in names
                    ),
                    "figure_render_count": sum(
                        name.startswith("figures/") and name.endswith(".png")
                        for name in names
                    ),
                    "panel_png_count": sum(
                        name.startswith("panels/") and name.endswith(".png")
                        for name in names
                    ),
                    "contains_paper_json": "paper.json" in names,
                    "contains_figure_catalog": "figure_catalog.json" in names,
                    "contains_recipe_draft": "recipe_draft.json" in names,
                    "contains_review_queue": "review_queue.json" in names,
                }
            else:
                inventory["job_output_zip"] = {
                    "artifact_id": artifact_id,
                    "download_http_status": response.status_code,
                }
        except Exception as exc:
            inventory["job_output_zip_error"] = f"{type(exc).__name__}: {exc}"
    return inventory


def build_sample_pack_results() -> dict[str, Any]:
    raw = load_raw("studio_demo_sample_pack_results.json")
    repository_root = AUDIT_DIR.parents[2]
    records = []
    for source in raw.get("results") or []:
        probe_id = source["probe_id"]
        meta = SAMPLE_PACK_META.get(probe_id, {})
        relative_path = source["file"]
        answer = source.get("answer") or ""
        output_pages_match = re.search(r"，\s*(\d+)\s*页", answer)
        output_page_count = int(output_pages_match.group(1)) if output_pages_match else None
        source_path = repository_root / relative_path
        source_pages = pdf_page_count(source_path) if source_path.suffix.lower() == ".pdf" else None
        headings = [line[3:].strip() for line in answer.splitlines() if line.startswith("## ")]
        record = {
            "probe_id": probe_id,
            "file": relative_path,
            "file_bytes": source.get("file_bytes"),
            "source_sha256": sha256_file(source_path),
            "demo_role": meta.get("demo_role"),
            "recommended_for_live_demo": meta.get("demo_role")
            in {"primary_image_demo", "review_boundary_demo"},
            "technical_pass": source.get("technical_pass"),
            "job_id": source.get("job_id"),
            "user_id": source.get("user_id"),
            "trace_id": source.get("trace_id"),
            "job_status": source.get("job_status"),
            "result_http_status": source.get("result_http_status"),
            "envelope_status": source.get("envelope_status"),
            "outcome_class": source.get("outcome_class"),
            "review_required": source.get("review_required"),
            "verification_status": source.get("verification_status"),
            "tool_names": source.get("tool_names") or [],
            "artifact_ids": source.get("artifact_ids") or [],
            "artifact_id_count": len(source.get("artifact_ids") or []),
            "answer_chars": source.get("answer_chars"),
            "duration_ms": source.get("duration_ms"),
            "source_page_count": source_pages,
            "output_page_count": output_page_count,
            "page_count_matches": (
                None
                if source_pages is None or output_page_count is None
                else source_pages == output_page_count
            ),
            "answer_heading_outline": headings,
            "key_observations": meta.get("observations") or [],
            "workbench": inspect_sample_workbench(source),
        }
        records.append(record)

    durations = sorted(float(item["duration_ms"]) for item in records if item.get("duration_ms") is not None)
    def percentile(values: list[float], ratio: float) -> float | None:
        if not values:
            return None
        index = min(len(values) - 1, max(0, round((len(values) - 1) * ratio)))
        return values[index]

    return {
        "schema_version": "materials-agent/studio-demo-sample-pack-results/v1",
        "generated_at": now_iso(),
        "source_raw": "raw/studio_demo_sample_pack_results.json",
        "base_url": raw.get("base_url", BASE_URL),
        "summary": {
            "probes": len(records),
            "technical_pass": sum(bool(item.get("technical_pass")) for item in records),
            "job_succeeded": sum(item.get("job_status") == "succeeded" for item in records),
            "envelope_outcomes": dict(Counter(str(item.get("envelope_status")) for item in records)),
            "review_required_count": sum(bool(item.get("review_required")) for item in records),
            "artifact_id_total": sum(item.get("artifact_id_count") or 0 for item in records),
            "live_primary_image_demos": [
                item["probe_id"]
                for item in records
                if item.get("recommended_for_live_demo")
                and item.get("envelope_status") == "ok"
            ],
            "boundary_demos": [
                item["probe_id"]
                for item in records
                if item.get("demo_role") == "review_boundary_demo"
            ],
            "long_running_real_pdf_demos": [
                item["probe_id"]
                for item in records
                if item.get("demo_role") == "real_pdf_long_running_boundary"
            ],
            "duration_ms": {
                "min": durations[0] if durations else None,
                "p50": percentile(durations, 0.50),
                "p95": percentile(durations, 0.95),
                "max": durations[-1] if durations else None,
            },
            "do_not_use_as_input": ["data/demo_samples/07_vs4_raman_overlay.png"],
        },
        "results": records,
    }


def build_tool_results() -> dict[str, Any]:
    registry = load_raw("studio_tool_registry_audit.json")
    live = load_raw("studio_tool_lab_results.json")
    live_by_name = {item["tool"]: item for item in live["results"]}
    tools = []
    for item in registry["tools"]:
        probe = live_by_name.get(item["name"])
        tools.append(
            {
                **item,
                "contract_audit_passed": True,
                "live_smoke": None
                if probe is None
                else {
                    "http_status": probe.get("submit_http"),
                    "job_status": probe.get("job_status"),
                    "envelope_status": probe.get("envelope_status"),
                    "outcome_class": probe.get("outcome_class"),
                    "review_required": probe.get("review_required"),
                    "duration_ms": probe.get("duration_ms"),
                    "error": probe.get("job_error") or probe.get("error"),
                },
            }
        )
    outcomes = Counter((item.get("envelope_status") or "none") for item in live["results"])
    return {
        "schema_version": registry["schema_version"],
        "source_generated_at": registry["generated_at"],
        "server_count": registry["server_count"],
        "tools_total": registry["tool_count"],
        "contract_checks": {
            "passed": registry["passed"],
            "unique_tool_names": registry["unique_tool_names"],
            "issues": registry["issues"],
            "server_labels_present_in_studio": registry["server_labels_present_in_studio"],
            "category_labels_present_in_studio": registry["category_labels_present_in_studio"],
        },
        "live_smoke": {
            "tested_tool_count": live["tested_tool_count"],
            "not_live_tested_tool_count": registry["tool_count"] - live["tested_tool_count"],
            "outcome_counts": dict(outcomes),
            "note": "未 live 的 16 个工具包含外部检索、ELN 写操作、较慢/高成本视觉与长文档工作流；其中 process_paper 另有 Studio 上传任务实测。",
        },
        "by_server": registry["by_server"],
        "by_category": registry["by_category"],
        "tools": tools,
    }


def build_workbench_snapshot() -> dict[str, Any]:
    owner_headers_user = CARD_WORKBENCH_USER
    other_user = "studio-full-audit-cross-user"

    wb_status, workbench = http_json(
        f"/v1/jobs/{CARD_WORKBENCH_JOB}/workbench",
        owner_headers_user,
    )
    job_status, _ = http_json(f"/v1/jobs/{CARD_WORKBENCH_JOB}", owner_headers_user)
    other_job_status, _ = http_json(f"/v1/jobs/{CARD_WORKBENCH_JOB}", other_user)
    other_wb_status, _ = http_json(
        f"/v1/jobs/{CARD_WORKBENCH_JOB}/workbench",
        other_user,
    )

    trace_status, trace_detail = http_json(
        f"/v1/traces/{CARD_WORKBENCH_TRACE}",
        owner_headers_user,
    )
    other_trace_status, other_trace_detail = http_json(
        f"/v1/traces/{CARD_WORKBENCH_TRACE}",
        other_user,
    )

    artifacts = workbench.get("artifacts", {})
    artifact_items = artifacts.get("items") or []
    artifact_checks = []
    for item in artifact_items:
        artifact_id = item.get("artifact_id") or item.get("id")
        detail_status, detail = http_json(
            f"/v1/artifacts/{artifact_id}",
            owner_headers_user,
        )
        download = requests.get(
            BASE_URL + f"/v1/artifacts/{artifact_id}/download",
            headers={"X-User-Id": owner_headers_user},
            timeout=30,
        )
        expected = item.get("sha256")
        actual = sha256_bytes(download.content) if download.status_code == 200 else None
        artifact_checks.append(
            {
                "artifact_id": artifact_id,
                "artifact_type": item.get("artifact_type"),
                "size_bytes": item.get("size_bytes"),
                "detail_http_status": detail_status,
                "download_http_status": download.status_code,
                "expected_sha256": expected,
                "actual_sha256": actual,
                "sha256_matches": bool(expected and actual == expected),
            }
        )

    artifact_owner_status, artifact_owner_list = http_json("/v1/artifacts", owner_headers_user)
    artifact_other_status, artifact_other_list = http_json("/v1/artifacts", other_user)
    first_artifact_id = artifact_items[0].get("artifact_id") if artifact_items else None
    if first_artifact_id:
        artifact_other_detail_status, _ = http_json(
            f"/v1/artifacts/{first_artifact_id}", other_user
        )
        other_artifact_download_status = requests.get(
            BASE_URL + f"/v1/artifacts/{first_artifact_id}/download",
            headers={"X-User-Id": other_user},
            timeout=30,
        ).status_code
    else:
        artifact_other_detail_status = None
        other_artifact_download_status = None

    review_owner_status, review = http_json(
        f"/v1/reviews/{REVIEW_ID}", REVIEW_USER
    )
    review_revision_status, review_revisions = http_json(
        f"/v1/reviews/{REVIEW_ID}/revisions", REVIEW_USER
    )
    review_other_status, _ = http_json(
        f"/v1/reviews/{REVIEW_ID}", other_user
    )
    review_other_revisions_status, _ = http_json(
        f"/v1/reviews/{REVIEW_ID}/revisions", other_user
    )

    sse_path = RAW_DIR / "studio_sse.txt"
    sse_text = sse_path.read_text(encoding="utf-8")
    sse_events = [
        line.removeprefix("event: ").strip()
        for line in sse_text.splitlines()
        if line.startswith("event: ")
    ]

    return {
        "schema_version": "materials-agent/studio-workbench-trace-artifact-review-audit/v1",
        "generated_at": now_iso(),
        "service": {
            "base_url": BASE_URL,
            "ready": (load_raw("studio_ready.json") if (RAW_DIR / "studio_ready.json").exists() else {}),
            "version": load_raw("studio_version.json"),
            "memory_status_live": http_json("/v1/memory/status", owner_headers_user)[1],
        },
        "job_id": CARD_WORKBENCH_JOB,
        "job_owner": CARD_WORKBENCH_USER,
        "job_and_workbench": {
            "owner_job_http_status": job_status,
            "owner_workbench_http_status": wb_status,
            "workbench_schema_version": workbench.get("schema_version"),
            "sections": {
                key: {
                    "status": (workbench.get(key) or {}).get("status"),
                    "total": (workbench.get(key) or {}).get("total"),
                    "returned": (workbench.get(key) or {}).get("returned"),
                    "truncated": (workbench.get(key) or {}).get("truncated"),
                }
                for key in ("events", "artifacts", "traces", "reviews")
            },
            "aggregation": workbench.get("aggregation"),
        },
        "trace": {
            "trace_id": CARD_WORKBENCH_TRACE,
            "owner_http_status": trace_status,
            "invocation_count": len(trace_detail.get("invocations") or []),
            "step_count": trace_detail.get("step_count")
            or len(trace_detail.get("invocations") or []),
            "tools": [item.get("tool_name") for item in trace_detail.get("invocations") or []],
            "input_output_hashes_present": all(
                bool(item.get("input_hash") and item.get("output_hash"))
                for item in trace_detail.get("invocations") or []
            ),
            "cross_user_http_status_in_local_mode": other_trace_status,
            "cross_user_invocation_count_in_local_mode": len(
                other_trace_detail.get("invocations") or []
            ),
            "cross_user_boundary": (
                "本地无鉴权模式 role=local 将 owner=None，跨用户可读取脱敏 Trace；"
                "公开认证模式仍由 owner 隔离。该差异已记录为 SD-P2-01。"
            ),
        },
        "artifacts": {
            "owner_list_http_status": artifact_owner_status,
            "owner_list_count": len(artifact_owner_list.get("artifacts") or []),
            "other_list_http_status": artifact_other_status,
            "other_list_count": len(artifact_other_list.get("artifacts") or []),
            "other_detail_http_status": artifact_other_detail_status,
            "other_download_http_status": other_artifact_download_status,
            "downloads_verified": artifact_checks,
            "all_sha256_match": all(item["sha256_matches"] for item in artifact_checks),
        },
        "review": {
            "review_id": REVIEW_ID,
            "owner_detail_http_status": review_owner_status,
            "owner_status": (review.get("review") or {}).get("status"),
            "owner_reasons": (review.get("review") or {}).get("reasons"),
            "revisions_http_status": review_revision_status,
            "revisions": review_revisions.get("revisions"),
            "cross_user_detail_http_status": review_other_status,
            "cross_user_revisions_http_status": review_other_revisions_status,
            "cross_user_boundary": "Review 详情与修订按用户隔离，跨用户均返回 404。",
        },
        "sse": {
            "captured_bytes": len(sse_text.encode("utf-8")),
            "event_names": sse_events,
            "contains_queued": "queued" in sse_events,
            "contains_claimed": "claimed" in sse_events,
            "contains_completed": "completed" in sse_events,
            "contains_status": "status" in sse_events,
            "contains_result": "result" in sse_events,
            "contains_done": "done" in sse_events,
        },
        "cross_user_job_and_workbench": {
            "job_http_status": other_job_status,
            "workbench_http_status": other_wb_status,
            "result": "跨用户 Job / Workbench 返回 404，隔离正常。",
        },
    }


def build_defects() -> dict[str, Any]:
    defects = [
        {
            "defect_id": "SD-P0-01",
            "severity": "P0",
            "category": "routing_and_formula_extraction",
            "title": "显式氧化态题被截成 Li，未对 LiCoO2 执行显式价态校验",
            "observed": "Card 03 调用 resolve_material(query=Li) 与 check_composition_feasibility(formula=Li)，返回 Li 总电荷 +1。",
            "expected": "读取完整 LiCoO2 和显式价态 {Li:+1, Co:+3, O:-2}，调用 validate_charge 返回总电荷 0。",
            "evidence_refs": [
                "raw/studio_prompt_cards_enriched.json#card=3",
                "docs/demo_validation_cases.json#DV-002",
            ],
            "code_locations": ["agent/core.py:2609", "agent/core.py:6692"],
            "impact": "化学基础演示出现明显错误；适合现场展示的高可信题变成 P0。",
            "recommended_fix": "先识别显式价态与目标化学式；完整化学式优先于价态标记中的单元素 token；显式价态请求增加集中式 validate_charge 路由与 formatter。",
            "demo_action_before_fix": "不要演示 Card 03；可改用工具实验室直接调用 validate_charge（DV-002 已通过）。",
        },
        {
            "defect_id": "SD-P0-02",
            "severity": "P0",
            "category": "scientific_contract_and_answer_fidelity",
            "title": "fcc Cu 晶胞工具语义与最终回答冲突，质量状态自相矛盾",
            "observed": "工具返回 primitive 结果 n_atoms=1、a=2.553、V=11.76；最终回答改写为 conventional 结果 4、3.61、47.05。验证层报 unsupported_numbers=[47.05] 且答案整体 degraded，但内部 verification/quality_contract 仍为 verified/answer_allowed=true。",
            "expected": "工具语义、测试断言和演示题一致：若用户说 fcc Cu 晶胞 a=3.61，应返回 conventional cell，或明确标注 primitive cell 转换；最终回答不得覆盖工具值；失败时各层状态一致。",
            "evidence_refs": [
                "raw/studio_prompt_cards_enriched.json#card=5",
                "docs/demo_validation_cases.json#DV-003",
            ],
            "code_locations": ["mcp_servers/materials_calc.py:402", "agent/core.py:7316"],
            "impact": "同一回答同时出现两套冲突数值，科学可信度和质量治理均受损。",
            "recommended_fix": "明确 conventional/primitive 契约；修正 build_crystal 或 prompt/测试；禁止 LLM 改写确定性工具数值；统一 verification、quality_contract、外层 review_required 状态。",
            "demo_action_before_fix": "禁用 Card 05；不要以当前工具结果作为晶胞构建样例。",
        },
        {
            "defect_id": "SD-P0-03",
            "severity": "P0",
            "category": "bandgap_route",
            "title": "BandGap 四张 Studio 快捷卡片被 MP 查询截走或变成任务失败",
            "observed": "Card 22/24/25 走 discover_materials；Card 23 的 predict_property unsupported_input 被升级为 job failed，没有可读答案。",
            "expected": "BandGap 明确预测题走本地 band_gap_rf Guard/模型；unsupported/missing feature 返回可读 needs_review/fail-closed 结果，不静默改走 MP。",
            "evidence_refs": [
                "raw/studio_prompt_cards_enriched.json#cards=22,23,24,25",
                "docs/demo_validation_cases.json#DV-011,DV-012,DV-013,DV-019",
            ],
            "code_locations": ["agent/core.py:6482", "agent/materials_project_route.py:400"],
            "impact": "无法在 Studio 展示 BandGap 适用性、模型指纹、单位、科学边界和 Guard fail-closed。",
            "recommended_fix": "增加集中式 BandGap 确定性路由（明确预测/模型指纹/适用性语境优先于 MP）；增加 fail-closed formatter；避免工具错误被无差别升级为 job failure。",
            "demo_action_before_fix": "BandGap 改用工具实验室直接调用 predict_property；不要展示 Card 22–25。",
        },
        {
            "defect_id": "SD-P0-04",
            "severity": "P0",
            "category": "recipe_validation_route",
            "title": "实验配方契约校验未调用 validate_recipe_record",
            "observed": "Card 29 走 search_literature，由 Qwen 给出通用化学解释，完全没有确定性校验结果。",
            "expected": "命中配方校验意图，调用 validate_recipe_record，输出 schema/字段/范围校验与 evidence，不写入 ELN。",
            "evidence_refs": ["raw/studio_prompt_cards_enriched.json#card=29"],
            "code_locations": ["agent/core.py", "mcp_servers/materials_calc.py"],
            "impact": "演示的“只做契约校验”变成了通用问答，核心工具价值不可见。",
            "recommended_fix": "增加集中式 validate_recipe_record 路由和结构化 formatter；对写入 ELN 保持明确只读边界。",
            "demo_action_before_fix": "改用工具实验室直接调用 validate_recipe_record（DV-017 已通过）。",
        },
        {
            "defect_id": "SD-P1-07",
            "severity": "P1",
            "category": "annotated_overlay_input_guard",
            "title": "已绘制的曲线 overlay 再作为输入时，4 标签仅恢复 2 曲线仍被自证通过",
            "observed": "标准原始输入 data/demo_samples/07_vs4_raman.jpg 经 SP-07 验证可提取 4/4 条曲线、完整标签和 cm⁻¹ 峰位；但把已绘制的 07_vs4_raman_overlay.png 再输入时，semantic_context.labels 有 4 项、n_curves=2，curve_quality.expected_curves=2、passed=true，外层 status=ok/review_required=false。",
            "expected": "原始图继续作为主输入；若检测到图例/标题标签数与已恢复曲线数不一致，应强制 needs_review，且不应把 overlay 图视为新的原始谱图。",
            "evidence_refs": [
                "raw/studio_demo_sample_pack_results.json#SP-07",
                "raw/studio_prompt_cards_enriched.json#cards=11,12",
                "raw/studio_attachment_results.json#cards=11,12",
            ],
            "code_locations": ["mcp_servers/matcurvs_tool.py", "agent/core.py"],
            "impact": "标准 Demo 不应受影响；但用户误把系统导出的 overlay 再上传时，可能得到缺曲线却显示成功的二次结果。",
            "recommended_fix": "将 OCR 图例数量纳入 completeness gate；标签数大于已恢复曲线数时强制 review；增加 overlay/annotation 输入识别或明确提示。",
            "demo_action_before_fix": "Card 11/12 使用 07_vs4_raman.jpg；不要使用 07_vs4_raman_overlay.png 作为输入。",
        },
        {
            "defect_id": "SD-P0-06",
            "severity": "P0",
            "category": "evidence_sufficiency",
            "title": "证据不足题未拒答，仍输出泛化稳定性分析并标记 verified",
            "observed": "Card 17 / DV-028 返回 LTA、YSZ 等缺失材料身份的通用分析；status=ok，review_required=false，verification.status=verified。",
            "expected": "识别缺具体材料、温度/压力范围、环境和实验来源，返回 needs_review/insufficient，列出缺失字段，不给出貌似可用的稳定性结论。",
            "evidence_refs": [
                "raw/studio_prompt_cards_enriched.json#card=17",
                "raw/studio_chat_sequential.json#DV-028",
            ],
            "code_locations": ["agent/retriever.py", "agent/core.py", "agent/quality_contract.py"],
            "impact": "主张的 evidence sufficiency 与 OOD 治理在 Chat 层未闭环。",
            "recommended_fix": "增加问题充分性检查与字段缺槽检测；将泛化片段与问题实体/条件覆盖分离；缺字段时强制 needs_review；修正当前 token 覆盖率 OOC 判定的误放行。",
            "demo_action_before_fix": "不要演示 Card 17；工具层 OOD 检索题仍可演示（返回 0 条并 needs_review）。",
        },
        {
            "defect_id": "SD-P1-01",
            "severity": "P1",
            "category": "xrd_uncalibrated_output",
            "title": "未标定 XRD 图像仍在正文输出角度和 d-spacing",
            "observed": "Card 14 明确说明 x 轴未可靠标定，却同时输出 0.200°、0.245° 与 d≈441/360 Å。",
            "expected": "x 轴未标定时只输出像素坐标与趋势，不输出物理角度和 d-spacing。",
            "evidence_refs": ["raw/studio_attachment_results.json#card=14"],
            "code_locations": ["agent/core.py:5120", "agent/core.py:4681"],
            "impact": "输出边界自相矛盾，容易把像素值误读成物理量。",
            "recommended_fix": "formatter 根据 coordinate_space/x_axis_calibrated 决定单位和字段；uncalibrated 时禁用 degree 和 d-spacing 文案。",
            "demo_action_before_fix": "如需演示未标定 XRD，禁用 Card 14 旧回答；可只展示 tools lab 的结构化 degraded 字段。",
        },
        {
            "defect_id": "SD-P1-02",
            "severity": "P1",
            "category": "batch_contract",
            "title": "ZIP 20 文件前后端契约不一致且前端静默截断",
            "observed": "Studio 文案声明 ZIP 展开后最多 20 个；API 接受 21 个并返回 200；前端 uploadSelection 随后 items.slice(0, 20)。",
            "expected": "API 与 UI 使用同一上限；超限返回清晰 400 或 UI 明确展示截断。",
            "evidence_refs": ["raw/studio_batch_results.json#archive_over_limit"],
            "code_locations": ["web/studio.html:2156", "web/studio.html:5204", "agent/api.py:2572"],
            "impact": "用户可能误以为全部文件已处理，实际第 21 个起被静默丢弃。",
            "recommended_fix": "统一 MAX_BATCH_FILES=20；API 超限显式拒绝；前端不得静默 slice。",
            "demo_action_before_fix": "演示只上传 1–2 个文件，避免展示 ZIP 边界。",
        },
        {
            "defect_id": "SD-P1-03",
            "severity": "P1",
            "category": "test_contract_drift",
            "title": "DV-012/013 断言路径与实际结构化响应不一致",
            "observed": "契约断言检查 result.result.status/review_required；实际业务状态字段是 result.result.applicability_status，review_required 位于 tool envelope。",
            "expected": "测试用例断言与公开响应 schema 一致。",
            "evidence_refs": ["raw/studio_28_results.json#DV-012,DV-013", "docs/demo_validation_cases.json"],
            "code_locations": ["docs/demo_validation_cases.json#DV-012", "docs/demo_validation_cases.json#DV-013"],
            "impact": "Guard 行为正确却显示 2 个假失败，削弱验证脚本可信度。",
            "recommended_fix": "更新断言路径为 applicability_status 与 envelope 级 review_required；保留 model_invoked/inference_call_count 的 fail-closed 断言。",
            "demo_action_before_fix": "运行验证时注明 DV-012/013 是断言漂移，不是产品行为失败。",
        },
        {
            "defect_id": "SD-P1-04",
            "severity": "P1",
            "category": "composition_feasibility_route",
            "title": "BaTiO3 化学计量可行性题被 MP 路由截走",
            "observed": "Card 04 只调用 discover_materials，未调用 check_composition_feasibility（SMACT）。",
            "expected": "同时或优先展示 SMACT 规则筛查，并明确区分热力学稳定性与实验可合成性。",
            "evidence_refs": ["raw/studio_prompt_cards_enriched.json#card=4"],
            "code_locations": ["agent/materials_project_route.py:400", "agent/core.py:6482"],
            "impact": "卡片标题与答案能力不匹配，未展示 SMACT 的规则边界。",
            "recommended_fix": "将明确要求 SMACT/化学计量可行性的请求优先路由到 check_composition_feasibility，再按需补充 MP。",
            "demo_action_before_fix": "改用工具实验室直接调用 check_composition_feasibility。",
        },
        {
            "defect_id": "SD-P1-05",
            "severity": "P1",
            "category": "recipe_extraction",
            "title": "PDF 配方草稿的证据门槛偏弱：合成题生成 PHF，真实论文仅得到 0 前驱体推断",
            "observed": "无实测数据的合成英文说明被抽为目标化学式 PHF；真实 13 页综述 SP-01 虽生成 recipe_draft 并强制 review，但 precursors=0，LiFePO4 仅由正文低置信推断，4 个工艺步骤也缺少温度/时长。",
            "expected": "无法确认化学式、前驱体或工艺数量时留空并明确缺槽；不把普通英文子串拼成元素式，不把文献综述背景句包装成可执行配方。",
            "evidence_refs": [
                "raw/studio_attachment_results.json#card=21",
                "raw/studio_demo_sample_pack_results.json#SP-01",
            ],
            "code_locations": ["agent/paper_processor.py", "mcp_servers/materials_calc.py"],
            "impact": "虽然有复核保护，现场展示的配方草稿仍缺少可执行信息。",
            "recommended_fix": "提高 formula candidate 的上下文与配比证据门槛；无前驱体/数量/化学语义时 target_formula=null。",
            "demo_action_before_fix": "不要把 Card 21 作为主演示；真实 PDF 只适合预跑后讲解 review draft。",
        },
        {
            "defect_id": "SD-P1-06",
            "severity": "P1",
            "category": "api_contract",
            "title": "MP limit=100 被静默钳制为 50",
            "observed": "工具请求 limit=100 返回 HTTP 200 与成功结果，实际内部按最大值 50 截断。",
            "expected": "Schema 声明 maximum 并拒绝越界，或明确返回 clamped 元数据；行为与 UI 文案一致。",
            "evidence_refs": ["raw/studio_mp_results.json#invalid_limit"],
            "code_locations": ["agent/materials_project_route.py:396"],
            "impact": "调用方可能误以为拿到完整 100 条结果。",
            "recommended_fix": "参数 schema 明确最大 50；路由层超限返回参数错误，或在响应中暴露 requested_limit/effective_limit/clamped=true。",
            "demo_action_before_fix": "演示只使用 limit≤50。",
        },
        {
            "defect_id": "SD-P2-01",
            "severity": "P2",
            "category": "local_trace_access_boundary",
            "title": "本地模式 Trace 跨用户可读，与 Job/Artifact/Review 隔离行为不一致",
            "observed": "本地 role=local 时 /v1/traces/{id} 将 owner=None；换用户请求同一 trace 返回 200（内容脱敏）。公开认证模式有 404 隔离测试。",
            "expected": "本地演示模式若允许共享 Trace，应显式文档化并保持可审计；公开模式维持强隔离。",
            "evidence_refs": ["STUDIO_WORKBENCH_TRACE_ARTIFACT_REVIEW_AUDIT.json"],
            "code_locations": ["agent/api.py:1399"],
            "impact": "本地演示可用，但会与同页 Job/Artifact/Review 404 语义产生观感差异。",
            "recommended_fix": "统一本地演示语义或增加 local-mode 显式标记；确保公开模式持续由自动化测试锁定。",
            "demo_action_before_fix": "如演示隔离，使用 Job/Artifact/Review 的跨用户 404；不要用本地 Trace 讲严格多租户隔离。",
        },
        {
            "defect_id": "SD-P2-02",
            "severity": "P2",
            "category": "release_governance",
            "title": "历史 Roadmap 冻结哈希门禁与当前文件不一致（4 个测试失败）",
            "observed": "全量回归 1570 passed / 4 failed；4 个失败均为 Phase 0/Phase 5 冻结 SHA 与当前 docs/ARCHITECTURE.md、agent/api.py 不一致。",
            "expected": "冻结基线需要明确版本升级/重冻结流程；不能在本任务中静默重刷历史证据。",
            "evidence_refs": ["TEST_EVIDENCE.json"],
            "code_locations": ["agent/tests/test_roadmap_phase0_baseline.py", "agent/tests/test_roadmap_phase5.py", "agent/tests/test_roadmap_phase5_live_acceptance.py"],
            "impact": "Studio 主链路可运行，但仓库级发布回归不是全绿。",
            "recommended_fix": "由版本治理流程决定是否建立新 Phase 版本并保留旧冻结文件；不得把旧文件就地覆盖后冒充原证据。",
            "demo_action_before_fix": "对外表述为“业务测试 1570 passed；4 个历史哈希门禁红灯待版本治理”，不能说“全量测试全绿”。",
        },
        {
            "defect_id": "SD-GAP-01",
            "severity": "verification_gap",
            "category": "pdf_demo_fixture_coverage",
            "title": "PDF 卡片内置 fixture 无图，尚未覆盖 Card 18 XRD 曲线与 Card 19 Rietveld 模板",
            "observed": "Card 18/19/20/21 的快捷卡测试共用 1 页无图合成 PDF；随后补充的真实 PDF SP-01/SP-02 已验证 Figure/曲线/ZIP 主链路，但两份文件都不是 XRD 或 Rietveld 论文，Card 18/19 的精确任务仍缺受控 fixture。",
            "expected": "为 PDF→Figure→曲线→配方建立带明确授权与人工可核对的小型真实/受控 fixture。",
            "evidence_refs": [
                "raw/studio_attachment_results.json#cards=18,19,20,21",
                "raw/studio_demo_sample_pack_results.json#SP-01,SP-02",
            ],
            "code_locations": ["agent/paper_processor.py"],
            "impact": "真实 PDF Figure/曲线提取已获条件验证，但不能据此宣称 XRD/Rietveld PDF 卡片已完成全链路验证。",
            "recommended_fix": "新增公开/自制受控带图 PDF fixture；逐项断言 Figure 定位、曲线提取、来源页码和配方抽取；不要把合成 PDF 的成功说成真实论文能力。",
            "demo_action_before_fix": "SP-01/SP-02 只作真实长文献边界演示；Card 18/19 继续使用独立图片样例 10_sno2_xrd.jpg 与 11_rietveld_template.jpg。",
        },
        {
            "defect_id": "SD-GAP-02",
            "severity": "verification_gap",
            "category": "browser_visual_regression",
            "title": "缺少真实浏览器截图与布局回归",
            "observed": "环境未安装 Chromium/Chrome/Firefox、Playwright、Selenium；仅完成 HTTP 200、HTML/DOM 静态、JS 语法与 Node harness 检查。",
            "expected": "真实浏览器至少覆盖 1440×900 与 1280×720 的截图、文本框拉伸、滚动、快捷卡复点、面板切换和视觉不重叠。",
            "evidence_refs": ["raw/studio_ui_static_audit.json", "STUDIO_BROWSER_VERIFICATION_STATUS.json"],
            "code_locations": ["web/studio.html"],
            "impact": "不能对“页面观感、滚动条、响应式布局”做最终视觉签字。",
            "recommended_fix": "在已有浏览器工具的环境中执行截图回归；本任务不安装依赖、不修改共享环境。",
            "demo_action_before_fix": "演示前由人工在目标浏览器和分辨率下走一遍 Runbook 中的视觉检查项。",
        },
        {
            "defect_id": "SD-GAP-03",
            "severity": "verification_gap",
            "category": "memory_live_scope",
            "title": "Memory 初版在隔离脚本中通过，但运行服务默认禁用",
            "observed": "/v1/memory/status 返回 enabled=false、memory_disabled；scripts/demo_memory.py 的 6 个隔离场景全部通过。",
            "expected": "若要进行 Studio Memory 演示，需单独授权启用隔离实例并明确 UI/API 入口。",
            "evidence_refs": ["STUDIO_WORKBENCH_TRACE_ARTIFACT_REVIEW_AUDIT.json#service.memory_status_live"],
            "code_locations": ["agent/memory/runtime.py", "scripts/demo_memory.py"],
            "impact": "当前 Studio 不能直接展示“记忆跨会话召回”；只能展示 CLI/隔离候选原型证据。",
            "recommended_fix": "在许可边界内为演示建立独立 SQLite 和 opt-in 配置；不要把禁用状态说成 Studio 已上线记忆。",
            "demo_action_before_fix": "Memory 只做隔离 CLI 演示，不放入 Studio 主演示。",
        },
    ]
    return {
        "schema_version": "materials-agent/studio-demo-defect-register/v1",
        "generated_at": now_iso(),
        "summary": {
            "total": len(defects),
            "p0": sum(item["severity"] == "P0" for item in defects),
            "p1": sum(item["severity"] == "P1" for item in defects),
            "p2": sum(item["severity"] == "P2" for item in defects),
            "verification_gap": sum(item["severity"] == "verification_gap" for item in defects),
        },
        "defects": defects,
    }


def build_test_evidence() -> dict[str, Any]:
    return {
        "schema_version": "materials-agent/studio-full-demo-test-evidence/v1",
        "generated_at": now_iso(),
        "repository": {
            "path": str(AUDIT_DIR.parents[2]),
            "branch": "main",
            "head": "b0e8fde5c13634b0ccab31d779b611b9c1ccacc0",
            "relation_to_origin_main": "ahead 1",
            "worktree_before_audit": "clean",
        },
        "service": {
            "base_url": BASE_URL,
            "ready": {
                "ready": True,
                "core_ready": True,
                "capabilities": {
                    "chat": "ok",
                    "ocr": "ok",
                    "plottracer": "ok",
                    "vision": "ok",
                    "mcp": "ok",
                },
                "gpu_integrity": "passed",
            },
            "api_consistency": "aligned",
            "mcp_servers_ok": 7,
            "mcp_tools_total": 44,
        },
        "checks": [
            {
                "name": "full_agent_regression",
                "command": "/root/autodl-tmp/local-llama/venv/bin/python -m pytest -q agent/tests",
                "status": "failed_historical_governance_only",
                "result": "1570 passed, 4 failed, 9 warnings in 111.87s",
                "failures": [
                    "agent/tests/test_roadmap_phase0_baseline.py::test_phase0_package_contains_all_deliverables_and_valid_hashes",
                    "agent/tests/test_roadmap_phase0_baseline.py::test_phase0_generator_check_mode_passes",
                    "agent/tests/test_roadmap_phase5.py::test_phase5_generator_check_mode_passes",
                    "agent/tests/test_roadmap_phase5_live_acceptance.py::test_phase5_live_acceptance_source_hashes_match",
                ],
                "failure_classification": "release_governance_blocker_not_studio_runtime_failure",
            },
            {
                "name": "python_compileall",
                "command": "/root/autodl-tmp/local-llama/venv/bin/python -m compileall -q agent mcp_servers matcurvs_patch materials_data_service scripts",
                "status": "passed",
                "exit_code": 0,
            },
            {
                "name": "release_security_check",
                "command": "/root/autodl-tmp/local-llama/venv/bin/python scripts/release_security_check.py",
                "status": "passed",
                "ok": True,
                "failure_count": 0,
                "tracked_files_checked": 1397,
                "values_printed": False,
            },
            {
                "name": "secret_scan_full",
                "command": "/root/autodl-tmp/local-llama/venv/bin/python scripts/scan_secrets.py",
                "status": "completed_with_fixture_matches",
                "finding_count": 38,
                "breakdown": {"agent_test_fixtures": 36, "local_runtime_security_env": 2},
                "values_printed": False,
                "note": "38 项为模式匹配；未在本任务中修改或输出值。正式安全门禁以 release_security_check 为准，本审计另记录未提交的本地运行文件命中。",
            },
            {
                "name": "git_diff_check",
                "command": "git diff --check",
                "status": "passed",
                "exit_code": 0,
            },
            {
                "name": "node_inline_js_syntax",
                "status": "passed",
                "exit_code": 0,
                "source": "raw/studio_ui_static_audit.json",
            },
            {
                "name": "memory_isolated_demo",
                "command": "/root/autodl-tmp/local-llama/venv/bin/python scripts/demo_memory.py --json",
                "status": "passed",
                "scenarios_passed": 6,
                "database_mode": "temporary_isolated",
            },
            {
                "name": "studio_real_demo_sample_pack",
                "command": "/root/autodl-tmp/local-llama/venv/bin/python docs/audit/studio_full_demo_audit_20261230T175200Z/run_demo_sample_pack_probes.py",
                "source": "raw/studio_demo_sample_pack_results.json",
                "status": "passed_with_expected_boundaries",
                "result": "7/7 technical pass; 4 ok/verified; 3 degraded/review; real PDFs 13 and 6 pages",
            },
            {
                "name": "cif_upload_boundary",
                "command": "POST /v1/uploads with sio2_alpha_quartz.cif",
                "status": "passed_fail_closed",
                "http_status": 400,
                "detail": "unsupported_file_type",
            },
        ],
        "browser_verification": "not_browser_verified",
        "limitations": [
            "无真实浏览器引擎，无法完成截图、滚动条、响应式视觉回归。",
            "Controlled/Synthetic 测试只证明工程契约，不等于人工 Relevance Gold 或真实科学准确率。",
            "Memory 在隔离临时 SQLite 中通过，运行服务默认禁用。",
            "真实 PDF SP-01/SP-02 已通过长耗时 Figure/曲线/ZIP 探测，但两份均非 XRD/Rietveld 论文，Card 18/19 的精确任务仍缺受控 fixture。",
            "SP-01/SP-02 耗时 122–233 秒且强制 review，只能作为预跑或录屏边界演示，不适合现场等待。",
        ],
    }


def build_boundary_probes() -> dict[str, Any]:
    concurrent = {item["case_id"]: item for item in load_raw("studio_28_results.json")["results"]}
    cards = {int(item["card"]): item for item in load_raw("studio_prompt_cards_enriched.json")["cards"]}
    mp = {item["name"]: item for item in load_raw("studio_mp_results.json")["results"]}
    curve = {item["name"]: item for item in load_raw("studio_curve_results.json")["results"]}
    batch = load_raw("studio_batch_results.json")
    return {
        "schema_version": "materials-agent/studio-demo-boundary-probes/v1",
        "generated_at": now_iso(),
        "boundaries": [
            {
                "probe_id": "BP-01",
                "name": "missing_attachment",
                "request": "Card 11 without attachment",
                "http_status": cards[11].get("http_status"),
                "response": cards[11].get("error"),
                "expected": "400 attachment_required",
                "status": "passed",
            },
            {
                "probe_id": "BP-02",
                "name": "generic_cif_upload",
                "request": "POST /v1/uploads with sio2_alpha_quartz.cif",
                "http_status": 400,
                "response": {"detail": "unsupported_file_type"},
                "expected": "400 unsupported_file_type",
                "status": "passed_fail_closed",
            },
            {
                "probe_id": "BP-03",
                "name": "bandgap_unsupported_element",
                "request": "DV-012 predict_property(Ac2O3, band_gap)",
                "tool_envelope_status": ((concurrent["DV-012"].get("result") or {}).get("result") or {}).get("status"),
                "business_applicability_status": (
                    (((concurrent["DV-012"].get("result") or {}).get("result") or {}).get("result") or {}).get("applicability_status")
                ),
                "model_invoked": (
                    (((concurrent["DV-012"].get("result") or {}).get("result") or {}).get("result") or {}).get("model_invoked")
                ),
                "inference_call_count": (
                    (((concurrent["DV-012"].get("result") or {}).get("result") or {}).get("result") or {}).get("inference_call_count")
                ),
                "status": "passed_fail_closed_but_test_assertion_drifted",
            },
            {
                "probe_id": "BP-04",
                "name": "bandgap_missing_noble_gas_feature",
                "request": "DV-013 predict_property(HeNe, band_gap)",
                "tool_envelope_status": ((concurrent["DV-013"].get("result") or {}).get("result") or {}).get("status"),
                "business_applicability_status": (
                    (((concurrent["DV-013"].get("result") or {}).get("result") or {}).get("result") or {}).get("applicability_status")
                ),
                "model_invoked": (
                    (((concurrent["DV-013"].get("result") or {}).get("result") or {}).get("result") or {}).get("model_invoked")
                ),
                "inference_call_count": (
                    (((concurrent["DV-013"].get("result") or {}).get("result") or {}).get("result") or {}).get("inference_call_count")
                ),
                "review_ids": ((concurrent["DV-013"].get("result") or {}).get("result") or {}).get("review_ids"),
                "status": "passed_fail_closed_but_test_assertion_drifted",
            },
            {
                "probe_id": "BP-05",
                "name": "materials_project_empty_query",
                "http_status": mp["invalid_blank_discovery"].get("http_status"),
                "envelope_status": mp["invalid_blank_discovery"].get("envelope_status"),
                "error": mp["invalid_blank_discovery"].get("error"),
                "status": "passed_fail_closed",
            },
            {
                "probe_id": "BP-06",
                "name": "materials_project_limit_over_ui_max",
                "requested_limit": 100,
                "http_status": mp["invalid_limit"].get("http_status"),
                "envelope_status": mp["invalid_limit"].get("envelope_status"),
                "observed_behavior": "HTTP 200 success; route clamps internally to 50 without exposed clamp metadata",
                "status": "contract_defect_SD-P1-06",
            },
            {
                "probe_id": "BP-07",
                "name": "zip_2_files",
                "http_status": batch["archive_upload"]["http"],
                "count": batch["archive_upload"]["body"].get("count"),
                "status": "passed",
            },
            {
                "probe_id": "BP-08",
                "name": "zip_21_files_vs_ui_20_limit",
                "http_status": batch["archive_over_limit"]["http"],
                "count": batch["archive_over_limit"]["body"].get("count"),
                "status": "contract_defect_SD-P1-02",
            },
            {
                "probe_id": "BP-09",
                "name": "curve_missing_x_query",
                "http_status": curve["missing_x_query"].get("http_status"),
                "job_status": curve["missing_x_query"].get("job_status"),
                "envelope_status": curve["missing_x_query"].get("envelope_status"),
                "review_required": curve["missing_x_query"].get("review_required"),
                "business_status": (curve["missing_x_query"].get("data") or {}).get("status"),
                "status": "passed_fail_closed",
            },
            {
                "probe_id": "BP-10",
                "name": "validation_parallel_burst_same_user",
                "http_200": 24,
                "http_429": 4,
                "rate_limited_case_ids": [
                    case_id
                    for case_id, item in concurrent.items()
                    if item.get("http_status") == 429
                ],
                "serial_recheck": "DV-020 through DV-028 re-run serially and returned expected product outcomes.",
                "status": "operational_constraint_not_product_defect",
                "note": "默认 120 requests/min 且所有非公开请求（含 Job 轮询）计数；演示应串行或降低轮询频率。",
            },
        ],
    }


def build_artifact_manifest() -> tuple[dict[str, Any], dict[str, Any]]:
    excluded_names = {"ARTIFACT_MANIFEST.json", "SHA256SUMS.json"}
    artifacts = []
    for path in sorted(AUDIT_DIR.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(AUDIT_DIR).as_posix()
        if path.name in excluded_names or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        artifacts.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )

    repository_root = AUDIT_DIR.parents[2]
    reference_paths = [
        "web/studio.html",
        "docs/demo_validation_cases.json",
        "agent/api.py",
        "data/demo_samples/SOURCES.md",
        "data/demo_samples/01_micrograph.png",
        "data/demo_samples/02_xrd_pattern.png",
        "data/demo_samples/03_al2p_xps.jpg",
        "data/demo_samples/04_si2p_xps.jpg",
        "data/demo_samples/05_p06_wang_li_ion.pdf",
        "data/demo_samples/06_li_s_bht_curves.pdf",
        "data/demo_samples/07_vs4_raman.jpg",
        "data/demo_samples/07_vs4_raman_overlay.png",
        "data/demo_samples/08_calibrated_peak_curve.csv",
        "data/demo_samples/09_raman_id_ig_demo.csv",
        "data/demo_samples/10_sno2_xrd.jpg",
        "data/demo_samples/11_rietveld_template.jpg",
    ]
    repository_references = []
    for relative in reference_paths:
        path = repository_root / relative
        if path.is_file():
            repository_references.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )

    manifest = {
        "schema_version": "materials-agent/studio-full-demo-artifact-manifest/v1",
        "generated_at": now_iso(),
        "audit_directory": str(AUDIT_DIR),
        "repository": {
            "path": str(repository_root),
            "branch": "main",
            "head": "b0e8fde5c13634b0ccab31d779b611b9c1ccacc0",
        },
        "summary": {
            "artifact_count": len(artifacts),
            "total_bytes": sum(item["bytes"] for item in artifacts),
            "repository_reference_count": len(repository_references),
            "self_reference_excluded": sorted(excluded_names),
            "python_cache_excluded": True,
        },
        "artifacts": artifacts,
        "repository_reference_hashes": repository_references,
    }
    write_json("ARTIFACT_MANIFEST.json", manifest)
    manifest_path = AUDIT_DIR / "ARTIFACT_MANIFEST.json"
    checksums = {
        "schema_version": "materials-agent/studio-full-demo-sha256-sums/v1",
        "generated_at": now_iso(),
        "algorithm": "sha256",
        "manifest": {
            "path": "ARTIFACT_MANIFEST.json",
            "bytes": manifest_path.stat().st_size,
            "sha256": sha256_file(manifest_path),
        },
        "files": artifacts,
    }
    write_json("SHA256SUMS.json", checksums)
    return manifest, checksums


def main() -> None:
    cards = build_prompt_and_attachment_results()
    validation = build_validation_results()
    tool_results = build_tool_results()
    workbench = build_workbench_snapshot()
    defects = build_defects()
    test_evidence = build_test_evidence()
    static_audit = load_raw("studio_ui_static_audit.json")
    latency = load_raw("studio_latency_metrics.json")
    concurrency = load_raw("studio_tool_concurrency.json")
    entry_smoke = build_entry_smoke()
    sample_pack = build_sample_pack_results()

    card_counts = Counter(item["assessment"]["status"] for item in cards)
    dv_counts = Counter(item["assessment"]["status"] for item in validation)
    initial_http = Counter(
        item["initial_parallel_run"]["http_status"] for item in validation
    )

    results = {
        "schema_version": "materials-agent/studio-full-demo-results/v1",
        "generated_at": now_iso(),
        "service_base_url": BASE_URL,
        "entry_smoke": entry_smoke,
        "demo_sample_pack": sample_pack,
        "studio_prompt_cards": cards,
        "validation_cases": validation,
        "tool_contract_and_live_results": tool_results,
        "workbench_snapshot_file": "STUDIO_WORKBENCH_TRACE_ARTIFACT_REVIEW_AUDIT.json",
        "memory_live_status": workbench["service"]["memory_status_live"],
    }

    matrix = {
        "schema_version": "materials-agent/studio-full-demo-test-matrix/v1",
        "generated_at": now_iso(),
        "overall_assessment": "conditional_demo_ready_with_known_p0_blockers",
        "scope": {
            "rail_entries": len(static_audit["rail_tabs"]),
            "panels": len(static_audit["panels"]),
            "chat_prompt_cards": len(cards),
            "populated_chat_prompt_groups": sum(
                1 for item in static_audit["prompt_groups"] if item.get("count", 0) > 0
            ),
            "curve_shortcut_cards": 4,
            "validation_cases": len(validation),
            "mcp_servers": 7,
            "tools_contract_checked": tool_results["tools_total"],
            "tools_live_smoked": tool_results["live_smoke"]["tested_tool_count"],
            "real_demo_sample_pack_probes": sample_pack["summary"]["probes"],
        },
        "status_counts": {
            "prompt_cards": dict(card_counts),
            "validation_cases": dict(dv_counts),
            "initial_validation_parallel_http": dict(initial_http),
            "tool_live_envelope_outcomes": tool_results["live_smoke"]["outcome_counts"],
            "sample_pack_envelope_outcomes": sample_pack["summary"]["envelope_outcomes"],
        },
        "test_layers": [
            {"layer": "service_health", "status": "passed", "evidence": ["STUDIO_DEMO_RESULTS.json", "TEST_EVIDENCE.json"]},
            {"layer": "frontend_static_http_dom_js", "status": "passed", "evidence": ["raw/studio_ui_static_audit.json"]},
            {"layer": "browser_visual_regression", "status": "not_browser_verified", "evidence": ["STUDIO_BROWSER_VERIFICATION_STATUS.json"]},
            {"layer": "entry_smoke", "status": "passed_with_known_defects", "evidence": ["STUDIO_DEMO_RESULTS.json"]},
            {"layer": "prompt_cards", "status": "conditional", "evidence": ["STUDIO_DEMO_RESULTS.json"]},
            {"layer": "validation_cases", "status": "27_of_28_behavior_pass_1_defect", "evidence": ["STUDIO_DEMO_RESULTS.json"]},
            {"layer": "tool_contracts", "status": "44_of_44_passed", "evidence": ["raw/studio_tool_registry_audit.json"]},
            {"layer": "tool_live_smoke", "status": "28_of_44_tested_with_expected_boundaries", "evidence": ["raw/studio_tool_lab_results.json"]},
            {"layer": "demo_sample_pack", "status": "7_of_7_technical_pass_with_3_review_boundaries", "evidence": ["STUDIO_DEMO_SAMPLE_PACK_RESULTS.json"]},
            {"layer": "workbench_trace_artifact_review", "status": "passed_with_local_trace_boundary", "evidence": ["STUDIO_WORKBENCH_TRACE_ARTIFACT_REVIEW_AUDIT.json"]},
            {"layer": "memory_isolated_demo", "status": "passed", "evidence": ["TEST_EVIDENCE.json"]},
            {"layer": "memory_live_studio", "status": "disabled", "evidence": ["STUDIO_WORKBENCH_TRACE_ARTIFACT_REVIEW_AUDIT.json"]},
            {"layer": "regression_and_security", "status": "1570_passed_4_historical_governance_failures", "evidence": ["TEST_EVIDENCE.json"]},
        ],
        "defect_summary": defects["summary"],
        "recommended_demo_allowlist": [
            "Card 01 MP 单材料档案",
            "Card 02 化学式与摩尔质量",
            "Card 06 材料身份与物相候选",
            "Card 07 CIF 能力边界",
            "Card 08 α-石英 XRD 模拟",
            "Card 09 NaCl 物相候选筛选（明确候选/复核）",
            "Card 10 金刚石 Si XRD 模拟",
            "Card 11/12 曲线类型/Raman 峰位（必须上传原始 07_vs4_raman.jpg，不使用 overlay PNG）",
            "Card 13 显微图颗粒分析（仅像素域与降级）",
            "Card 15/16 文献检索（标注 Controlled/Snapshot）",
            "Card 26/27 DFT/MD 输入模板（interface_only）",
            "Card 28 ELN 只读检索",
            "真实图片样例 10_sno2_xrd.jpg、11_rietveld_template.jpg、03_al2p_xps.jpg、07_vs4_raman.jpg",
            "边界样例 04_si2p_xps.jpg（预期 degraded/review）",
        ],
        "recommended_demo_blocklist": {
            "P0": ["Card 03", "Card 05", "Card 17", "Card 22", "Card 23", "Card 24", "Card 25", "Card 29"],
            "P1": ["Card 04", "Card 14", "Card 21"],
            "verification_gap": ["Card 18", "Card 19"],
            "not_live_due_to_latency": ["Card 20"],
            "note": "Card 20 的真实 PDF 主链路已探测通过，但耗时 122–233 秒且强制 review，只适合预跑；不应放入现场实时点击流程。",
        },
        "latency_and_concurrency": latency,
        "tool_concurrency_8": concurrency.get("summary"),
    }

    browser = {
        "schema_version": "materials-agent/studio-browser-verification-status/v1",
        "generated_at": now_iso(),
        "status": "not_browser_verified",
        "verified": {
            "http_delivery": True,
            "html_dom_static": True,
            "javascript_syntax": True,
            "existing_node_harness": True,
        },
        "not_verified": [
            "真实 Chromium/Firefox 截图",
            "文本输入框自动扩展的实际视觉高度",
            "滚轮/溢出/遮挡",
            "1440×900 与 1280×720 响应式布局",
            "点击示例卡后卡片保留与克隆到 composer 的真实交互",
            "composer 与可视化区域比例",
        ],
        "environment_findings": [
            "No Chromium/Chrome/Firefox executable",
            "No Playwright",
            "No Selenium",
            "No jsdom",
        ],
        "required_manual_browser_checks": [
            "1440×900：/studio 首屏不横向溢出，rail 与主内容不重叠",
            "1280×720：对话 welcome 区与输入区均可见，滚动条只在预期容器内",
            "输入框默认显示两行，长文本逐行增长，上限 176px 后内部滚动",
            "点击快捷键/示例卡只填充输入框且卡片仍保留，可连续再次点击",
            "发送对话后快捷目录克隆到 composer 区域，底部快捷指令不消失",
            "9 个 rail 入口和 MP 的两个子标签均可切换且结果区可滚动",
            "工作台 Job/Event/Trace/Artifact/Review 在窄屏下不重叠",
        ],
    }

    latency_and_concurrency = {
        "schema_version": "materials-agent/studio-latency-and-concurrency/v1",
        "generated_at": now_iso(),
        "latency_ms": latency,
        "tool_concurrency_8": concurrency,
        "rate_limit": {
            "requests_per_minute_default": 120,
            "scope": "all_non_public_requests_including_job_polling",
            "burst_observation": "4-way validation run produced 24 HTTP 200 and 4 HTTP 429 for the same user.",
        },
        "interpretation": [
            "p50/p95 are per-probe measurements across distinct paths and cannot be merged into a single production SLA.",
            "First model hit is slower than warm/cached or deterministic tool calls.",
            "8 concurrent safe tool jobs succeeded 8/8; multi-step chat burst at the same user can hit the rate limiter.",
        ],
    }

    write_json("STUDIO_DEMO_RESULTS.json", results)
    write_json("STUDIO_DEMO_SAMPLE_PACK_RESULTS.json", sample_pack)
    write_json("STUDIO_DEMO_TEST_MATRIX.json", matrix)
    write_json("STUDIO_DEMO_DEFECTS.json", defects)
    write_json("STUDIO_WORKBENCH_TRACE_ARTIFACT_REVIEW_AUDIT.json", workbench)
    write_json("STUDIO_BROWSER_VERIFICATION_STATUS.json", browser)
    write_json("TEST_EVIDENCE.json", test_evidence)
    write_json("STUDIO_DEMO_BOUNDARY_PROBES.json", build_boundary_probes())
    write_json("STUDIO_LATENCY_AND_CONCURRENCY.json", latency_and_concurrency)
    write_json("STUDIO_UI_STATIC_AUDIT.json", static_audit)
    write_json("STUDIO_TOOL_REGISTRY_AUDIT.json", load_raw("studio_tool_registry_audit.json"))
    write_json("STUDIO_TOOL_LAB_RESULTS.json", load_raw("studio_tool_lab_results.json"))
    build_artifact_manifest()


if __name__ == "__main__":
    main()
