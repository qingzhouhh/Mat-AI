#!/usr/bin/env python3
# ##20261215 qing.zhou [TEST]
# 对 Studio 的 7 个真实入口做 HTTP 功能冒烟与分阶段并发压测。
# 该脚本只调用公开 REST/SSE 接口，不直接改数据库，也不绕过 worker/MCP。

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8090"
TERMINAL = {"succeeded", "failed", "cancelled"}


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = math.floor(index)
    high = math.ceil(index)
    if low == high:
        return round(ordered[low], 3)
    weight = index - low
    return round(ordered[low] * (1 - weight) + ordered[high] * weight, 3)


def _synthetic_curve_bytes() -> bytes:
    points = []
    for step in range(321):
        x = 10.0 + step * 0.2
        y = (
            0.02
            + 1.0 * math.exp(-0.5 * ((x - 26.6) / 0.35) ** 2)
            + 0.55 * math.exp(-0.5 * ((x - 39.5) / 0.45) ** 2)
            + 0.30 * math.exp(-0.5 * ((x - 52.2) / 0.50) ** 2)
        )
        points.append([round(x, 4), round(y, 6)])
    payload = {
        "curves": [
            {
                "label": "curve_1",
                "coordinate_space": "real",
                "points": points,
            }
        ]
    }
    return json.dumps(payload).encode("utf-8")


def _unique_image_bytes(path: Path, nonce: int) -> bytes:
    """Change one corner pixel to create a unique SHA without changing the plot."""

    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    x = nonce % max(1, min(width, 12))
    y = (nonce // max(1, min(width, 12))) % max(1, min(height, 12))
    pixel = image.getpixel((x, y))
    adjusted = tuple((channel + 1) % 256 for channel in pixel)
    image.putpixel((x, y), adjusted)
    buffer = BytesIO()
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.save(buffer, format="JPEG", quality=95)
        return buffer.getvalue()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _headers(user_id: str, session_id: str, *, json_body: bool = False) -> dict[str, str]:
    headers = {
        "X-User-Id": user_id,
        "X-Session-Id": session_id,
    }
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def _upload(
    user_id: str,
    session_id: str,
    *,
    path: Path | None = None,
    content: bytes | None = None,
    filename: str | None = None,
    content_type: str = "application/octet-stream",
    timeout: float = 60.0,
) -> dict[str, Any]:
    if path is not None:
        content = path.read_bytes()
        filename = filename or path.name
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            content_type = "image/jpeg"
        elif path.suffix.lower() == ".png":
            content_type = "image/png"
        elif path.suffix.lower() == ".pdf":
            content_type = "application/pdf"
        elif path.suffix.lower() == ".json":
            content_type = "application/json"
    response = requests.post(
        f"{BASE_URL}/v1/uploads",
        headers=_headers(user_id, session_id),
        files={"file": (filename or "upload.bin", content or b"", content_type)},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()


def _wait_sse(user_id: str, job_id: str, timeout: float) -> dict[str, Any]:
    started = time.perf_counter()
    first_running: float | None = None
    final: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    event_count = 0
    status_trace: list[str] = []

    with requests.get(
        f"{BASE_URL}/v1/jobs/{job_id}/events",
        headers=_headers(user_id, job_id),
        stream=True,
        timeout=(5, timeout),
    ) as response:
        response.raise_for_status()
        event_name = ""
        for raw in response.iter_lines(decode_unicode=True):
            if not raw:
                continue
            if raw.startswith("event: "):
                event_name = raw[7:]
                continue
            if not raw.startswith("data: "):
                continue
            data = json.loads(raw[6:])
            event_count += 1
            if event_name == "status":
                status = str(data.get("status") or "")
                if not status_trace or status_trace[-1] != status:
                    status_trace.append(status)
                if status in {"running", "succeeded"} and first_running is None:
                    first_running = time.perf_counter()
            elif event_name == "result":
                result = data
            elif event_name == "done":
                final = data
                break

    finished = time.perf_counter()
    queue_s = (first_running - started) if first_running is not None else 0.0
    run_s = max(0.0, finished - (first_running or finished))
    return {
        "final_status": (final or {}).get("status", "missing_done_event"),
        "result": result or {},
        "event_count": event_count,
        "status_trace": status_trace,
        "queue_s": round(max(0.0, queue_s), 3),
        "run_s": round(run_s, 3),
        "job_s": round(finished - started, 3),
    }


def _submission_result(
    user_id: str,
    session_id: str,
    endpoint: str,
    payload: dict[str, Any],
    *,
    upload_s: float = 0.0,
    timeout: float = 240.0,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    submit_started = time.perf_counter()
    response = requests.post(
        f"{BASE_URL}{endpoint}",
        headers=_headers(user_id, session_id, json_body=True),
        json=payload,
        timeout=30,
    )
    submit_s = time.perf_counter() - submit_started
    if not response.ok:
        return {
            "ok": False,
            "http_status": response.status_code,
            "error": response.text[:500],
            "upload_s": round(upload_s, 3),
            "submit_s": round(submit_s, 3),
            "job_s": 0.0,
            "queue_s": 0.0,
            "run_s": 0.0,
            "total_s": round(time.perf_counter() - total_started + upload_s, 3),
        }
    created = response.json()
    job_id = created["job"]["job_id"]
    waited = _wait_sse(user_id, job_id, timeout)
    queue_s = waited["queue_s"]
    run_s = waited["run_s"]
    try:
        detail_response = requests.get(
            f"{BASE_URL}/v1/jobs/{job_id}?include_result=false",
            headers=_headers(user_id, session_id),
            timeout=15,
        )
        detail_response.raise_for_status()
        job_row = detail_response.json().get("job") or {}
        created_at = datetime.fromisoformat(str(job_row.get("created_at")))
        started_at = datetime.fromisoformat(str(job_row.get("started_at")))
        finished_at = datetime.fromisoformat(str(job_row.get("finished_at")))
        queue_s = max(0.0, (started_at - created_at).total_seconds())
        run_s = max(0.0, (finished_at - started_at).total_seconds())
    except Exception:
        # Keep SSE-derived timings if the final job metadata is unavailable.
        pass
    envelope = waited.get("result") or {}
    tool_status = envelope.get("status") if isinstance(envelope, dict) else None
    if envelope.get("result") and isinstance(envelope["result"], dict):
        nested = envelope["result"]
        if nested.get("status"):
            tool_status = nested.get("status")
    return {
        "ok": waited["final_status"] == "succeeded",
        "job_id": job_id,
        "http_status": response.status_code,
        "final_status": waited["final_status"],
        "tool_status": tool_status,
        "event_count": waited["event_count"],
        "status_trace": waited["status_trace"],
        "upload_s": round(upload_s, 3),
        "submit_s": round(submit_s, 3),
        "queue_s": round(queue_s, 3),
        "run_s": round(run_s, 3),
        "job_s": waited["job_s"],
        "total_s": round(upload_s + submit_s + waited["job_s"], 3),
        "result": envelope,
    }


def _validate_result(entry: str, result: dict[str, Any]) -> tuple[bool, str]:
    envelope = result.get("result") or {}
    if entry == "chat":
        answer = str(envelope.get("answer") or "")
        return bool(answer.strip()), f"answer_chars={len(answer)}"
    if entry in {"batch", "image"}:
        items = envelope.get("items") or []
        return bool(items), f"items={len(items)}"
    if entry == "xrd":
        payload = envelope.get("result") or {}
        peaks = payload.get("peaks") or []
        return bool(peaks), f"peaks={len(peaks)}"
    if entry == "literature":
        payload = envelope.get("result") or {}
        hits = payload.get("results") or payload.get("hits") or []
        meta = payload.get("meta") or {}
        mode = meta.get("algorithm") or meta.get("retrieval_mode") or "unknown"
        return bool(hits), f"hits={len(hits)},mode={mode}"
    if entry == "curve":
        payload = envelope.get("result") or {}
        peaks = payload.get("peaks") or []
        return bool(peaks), f"peaks={len(peaks)}"
    if entry == "tools":
        payload = envelope.get("result") or {}
        molar = payload.get("molar_mass_g_mol") or payload.get("molar_mass")
        return molar is not None, f"molar_mass={molar}"
    return False, "unknown_entry"


def _collect_cache_flags(value: Any, path: str = "result") -> list[str]:
    flags: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            child_path = f"{path}.{key}"
            if "cache" in str(key).lower() and isinstance(item, bool):
                flags.append(f"{child_path}={item}")
            else:
                flags.extend(_collect_cache_flags(item, child_path))
    elif isinstance(value, list):
        for index, item in enumerate(value[:8]):
            flags.extend(_collect_cache_flags(item, f"{path}[{index}]"))
    return list(dict.fromkeys(flags))


def _collect_key_values(value: Any, key: str) -> list[Any]:
    """Collect all values for a named key from a bounded job-result tree."""
    found: list[Any] = []
    if isinstance(value, dict):
        for child_key, item in value.items():
            if child_key == key:
                found.append(item)
            elif isinstance(item, (dict, list)):
                found.extend(_collect_key_values(item, key))
    elif isinstance(value, list):
        for item in value[:24]:
            if isinstance(item, (dict, list)):
                found.extend(_collect_key_values(item, key))
    return found


def _summarize_grounding(value: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in _collect_key_values(value, "entity_grounding"):
        if not isinstance(item, dict):
            continue
        row = {
            "action": item.get("action"),
            "matched_entities": item.get("matched_entities") or [],
            "missing_entities": item.get("missing_entities") or [],
        }
        signature = json.dumps(row, ensure_ascii=False, sort_keys=True)
        if signature not in seen:
            seen.add(signature)
            rows.append(row)
    return rows


def _build_request(
    entry: str,
    user_id: str,
    session_id: str,
    *,
    cache_bust: bool = False,
    nonce: int = 0,
) -> tuple[str, dict[str, Any], float]:
    upload_s = 0.0
    if entry == "chat":
        return (
            "/v1/chat",
            {
                "message": "请用两句话解释 XRD 谱图中 2θ 与 d 间距的关系，并给出公式。",
                "answer_mode": "auto",
                "session_id": session_id,
                "conversation": [],
            },
            upload_s,
        )
    if entry == "batch":
        items = []
        for index, name in enumerate(("03_al2p_xps.jpg", "04_si2p_xps.jpg")):
            started = time.perf_counter()
            source_path = ROOT / "data/demo_samples" / name
            if cache_bust:
                uploaded = _upload(
                    user_id,
                    session_id,
                    content=_unique_image_bytes(source_path, nonce * 13 + index),
                    filename=name,
                    content_type="image/jpeg",
                )
            else:
                uploaded = _upload(user_id, session_id, path=source_path)
            upload_s += time.perf_counter() - started
            items.append({
                "attachment_path": uploaded["path"],
                "display_name": uploaded["original_filename"],
            })
        return (
            "/v1/chat/batch",
            {
                "message": "请逐个总结文件的研究内容，提取图表、曲线、坐标空间和可靠性。",
                "items": items,
                "answer_mode": "deterministic",
                "session_id": session_id,
            },
            upload_s,
        )
    if entry == "image":
        started = time.perf_counter()
        source_path = ROOT / "data/demo_samples/02_xrd_pattern.png"
        if cache_bust:
            uploaded = _upload(
                user_id,
                session_id,
                content=_unique_image_bytes(source_path, nonce),
                filename=source_path.name,
                content_type="image/png",
            )
        else:
            uploaded = _upload(user_id, session_id, path=source_path)
        upload_s += time.perf_counter() - started
        return (
            "/v1/chat/batch",
            {
                "message": "分析上传的 XRD 谱图，提取曲线、衍射峰、d 间距、坐标和可靠性。",
                "items": [{
                    "attachment_path": uploaded["path"],
                    "display_name": uploaded["original_filename"],
                }],
                "answer_mode": "deterministic",
                "session_id": session_id,
            },
            upload_s,
        )
    if entry == "xrd":
        return (
            "/v1/tools/run",
            {
                "tool_name": "predict_xrd_peaks",
                "arguments": {
                    "formula": "SiO2",
                    "phase": "alpha-quartz",
                    "max_two_theta": 60,
                },
                "session_id": session_id,
            },
            upload_s,
        )
    if entry == "literature":
        query = "XRD Rietveld Rwp difference curve Bragg reflection"
        if cache_bust:
            query = f"{query} load variant {nonce}"
        return (
            "/v1/tools/run",
            {
                "tool_name": "search_literature",
                "arguments": {
                    "query": query,
                    "top_k": 3,
                },
                "session_id": session_id,
            },
            upload_s,
        )
    if entry == "curve":
        started = time.perf_counter()
        uploaded = _upload(
            user_id,
            session_id,
            content=_synthetic_curve_bytes(),
            filename="synthetic_curve.json",
            content_type="application/json",
        )
        upload_s += time.perf_counter() - started
        return (
            "/v1/tools/run",
            {
                "tool_name": "analyze_curve_file",
                "arguments": {
                    "curve_file": uploaded["path"],
                    "task": "peaks",
                    "series_index": 0,
                    "prominence_fraction": 0.05,
                    "max_peaks": 5,
                },
                "session_id": session_id,
            },
            upload_s,
        )
    if entry == "tools":
        return (
            "/v1/tools/run",
            {
                "tool_name": "parse_composition",
                "arguments": {"formula": "LiCoO2"},
                "session_id": session_id,
            },
            upload_s,
        )
    raise ValueError(f"unknown entry: {entry}")


def _run_one(
    entry: str,
    run_id: int,
    timeout: float,
    *,
    cache_bust: bool = False,
) -> dict[str, Any]:
    user_id = f"studio-load-{entry}-{run_id}-{uuid.uuid4().hex[:6]}"
    session_id = f"studio-{entry}-{run_id}"
    started = time.perf_counter()
    try:
        endpoint, payload, upload_s = _build_request(
            entry,
            user_id,
            session_id,
            cache_bust=cache_bust,
            nonce=run_id + int(time.time() * 1000) % 100000,
        )
        result = _submission_result(
            user_id,
            session_id,
            endpoint,
            payload,
            upload_s=upload_s,
            timeout=timeout,
        )
        validated, detail = _validate_result(entry, result)
        result["validated"] = validated
        result["detail"] = detail
        result["cache_flags"] = _collect_cache_flags(result.get("result") or {})
        result["degradation_reasons"] = sorted({
            str(reason)
            for values in _collect_key_values(
                result.get("result") or {},
                "degradation_reasons",
            )
            for reason in (values if isinstance(values, list) else [values])
            if reason
        })
        tool_envelope = result.get("result") or {}
        entity_grounding = _summarize_grounding(tool_envelope)
        if not entity_grounding:
            entity_grounding = _summarize_grounding(
                tool_envelope.get("result") if isinstance(tool_envelope, dict) else {}
            )
        if entity_grounding:
            result["entity_grounding"] = entity_grounding
        result["wall_s"] = round(time.perf_counter() - started, 3)
        return result
    except Exception as exc:  # pragma: no cover - diagnostic path
        return {
            "ok": False,
            "validated": False,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_s": round(time.perf_counter() - started, 3),
            "job_s": 0.0,
            "queue_s": 0.0,
            "run_s": 0.0,
            "total_s": round(time.perf_counter() - started, 3),
        }


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [unit for unit in results if unit.get("ok")]
    validated = [unit for unit in results if unit.get("validated")]
    job_times = [float(unit.get("job_s") or 0.0) for unit in successful]
    total_times = [float(unit.get("total_s") or 0.0) for unit in successful]
    queue_times = [float(unit.get("queue_s") or 0.0) for unit in successful]
    run_times = [float(unit.get("run_s") or 0.0) for unit in successful]
    details = [str(unit.get("detail") or "") for unit in results]
    cache_flags = sorted({
        flag
        for unit in results
        for flag in (unit.get("cache_flags") or [])
    })
    return {
        "requests": len(results),
        "job_succeeded": len(successful),
        "validated": len(validated),
        "success_rate": round(len(successful) / len(results), 3) if results else 0.0,
        "validation_rate": round(len(validated) / len(results), 3) if results else 0.0,
        "job_s": {
            "mean": round(statistics.mean(job_times), 3) if job_times else 0.0,
            "p50": _percentile(job_times, 0.50),
            "p95": _percentile(job_times, 0.95),
            "max": round(max(job_times), 3) if job_times else 0.0,
        },
        "queue_s": {
            "mean": round(statistics.mean(queue_times), 3) if queue_times else 0.0,
            "max": round(max(queue_times), 3) if queue_times else 0.0,
        },
        "run_s": {
            "mean": round(statistics.mean(run_times), 3) if run_times else 0.0,
            "max": round(max(run_times), 3) if run_times else 0.0,
        },
        "total_s": {
            "mean": round(statistics.mean(total_times), 3) if total_times else 0.0,
            "p95": _percentile(total_times, 0.95),
            "max": round(max(total_times), 3) if total_times else 0.0,
        },
        "details": details,
        "cache_flags": cache_flags,
        "degradation_reasons": sorted({
            str(reason)
            for unit in results
            for reason in (unit.get("degradation_reasons") or [])
            if reason
        }),
        "entity_grounding": [
            row
            for unit in results
            for row in (unit.get("entity_grounding") or [])
        ],
        "errors": [unit.get("error") for unit in results if unit.get("error")],
        "tool_statuses": [unit.get("tool_status") for unit in results if unit.get("tool_status")],
    }


def _run_level(
    entry: str,
    concurrency: int,
    timeout: float,
    *,
    cache_bust: bool = False,
) -> dict[str, Any]:
    stamp = f"{entry}-{int(time.time())}-{uuid.uuid4().hex[:5]}"
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="studio-load") as pool:
        futures = [
            pool.submit(_run_one, entry, index, timeout, cache_bust=cache_bust)
            for index in range(concurrency)
        ]
        for future in as_completed(futures):
            results.append(future.result())
    return {
        "entry": entry,
        "wave": stamp,
        "concurrency": concurrency,
        "summary": _summarize(results),
    }


def _registry_check() -> dict[str, Any]:
    response = requests.get(f"{BASE_URL}/v1/mcp/registry", timeout=15)
    response.raise_for_status()
    registry = response.json()
    servers = registry.get("servers") or []
    tools = [tool for server in servers for tool in (server.get("tools") or [])]
    registry_spec = json.loads(
        (ROOT / "deploy/mcp_registry.json").read_text(encoding="utf-8")
    )
    expected_servers = len(registry_spec.get("servers") or [])
    expected_tools = sum(
        len(server.get("tools") or [])
        for server in (registry_spec.get("servers") or [])
    )
    return {
        "servers": len(servers),
        "tools": len(tools),
        "expected_servers": expected_servers,
        "expected_tools": expected_tools,
        "ok": len(servers) == expected_servers and len(tools) == expected_tools,
    }


def _write_report(output: dict[str, Any]) -> Path:
    report_dir = ROOT / "data" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    existing = output.get("report_file")
    if existing:
        path = Path(str(existing))
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = report_dir / f"studio_entry_loadtest_{stamp}.json"
    output["generated_at"] = datetime.now(timezone.utc).isoformat()
    output["report_file"] = str(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        choices=["chat", "batch", "image", "xrd", "literature", "curve", "tools", "all"],
        default="all",
    )
    parser.add_argument(
        "--levels",
        default="1,2,4",
        help="Comma-separated concurrency levels, e.g. 1,2,4",
    )
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument(
        "--cache-bust",
        action="store_true",
        help="Perturb image bytes per request so trajectory cache cannot hide cold extraction time",
    )
    args = parser.parse_args()
    entries = (
        ["chat", "batch", "image", "xrd", "literature", "curve", "tools"]
        if args.entry == "all" else [args.entry]
    )
    levels = [int(value) for value in args.levels.split(",") if value.strip()]

    readiness = requests.get(f"{BASE_URL}/ready", timeout=15)
    readiness.raise_for_status()
    output: dict[str, Any] = {
        "base_url": BASE_URL,
        "ready": readiness.json().get("ready"),
        "registry": _registry_check(),
        "entries": {},
    }
    for entry in entries:
        entry_results = []
        for level in levels:
            level_result = _run_level(
                entry,
                level,
                args.timeout,
                cache_bust=args.cache_bust,
            )
            entry_results.append(level_result)
            output["entries"][entry] = entry_results
            _write_report(output)
            print(
                json.dumps(
                    {
                        "entry": entry,
                        "concurrency": level,
                        **level_result["summary"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        output["entries"][entry] = entry_results
    report_path = _write_report(output)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if all(
        wave["summary"]["job_succeeded"] == wave["concurrency"]
        for entry_waves in output["entries"].values()
        for wave in entry_waves
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())

