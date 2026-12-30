"""Stage 8 real-environment acceptance and report assembly.

This module keeps executed evidence separate from prerequisite checks.  A
model file that only resolves and hashes is not reported as a live model
inference pass, and missing governed Holdout data never receives synthetic
metrics.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request
import uuid


ROOT = Path(__file__).resolve().parents[2]
STAGE8_ACCEPTANCE_SCHEMA = "materials-agent/stage8-environment-acceptance/v1"
STAGE8_REPORT_SCHEMA = "materials-agent/stage8-report/v1"
RELEASE_AUDIT_SCHEMA = "materials-agent/stage8-release-audit/v1"
PDF_REPORT_SCHEMA = "materials-agent/stage8-real-pdf/v1"
LIVE_MODEL_SCHEMA = "materials-agent/stage8-live-models/v1"
HTTP_REPORT_SCHEMA = "materials-agent/stage8-http/v1"
TRACE_FAULT_SCHEMA = "materials-agent/stage8-trace-fault/v1"
EVIDENCE_FUSION_SCHEMA = "materials-agent/stage8-evidence-fusion/v1"
ROLLBACK_SCHEMA = "materials-agent/stage8-rollback/v1"

VALID_STAGE8_STATUSES = frozenset({
    "implemented",
    "contract_verified",
    "verified",
    "requires_live_dataset",
    "requires_live_model",
    "needs_review",
    "unavailable",
})

REPORT_FILENAMES = {
    "current_release_audit": "current_release_audit.json",
    "pdf_real_document_report": "pdf_real_document_report.json",
    "evidence_fusion_live_holdout": "evidence_fusion_live_holdout.json",
    "live_model_acceptance": "live_model_acceptance.json",
    "http_acceptance": "http_acceptance.json",
    "trace_and_fault_injection": "trace_and_fault_injection.json",
    "rollback_validation": "rollback_validation.json",
}

_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(r"(?:^|\n)\s*(?:table|表)\s*[0-9IVX]+", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def _write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(target)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(root: Path, *args: str, timeout: float = 10.0) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"
    return int(result.returncode), result.stdout.strip(), result.stderr.strip()


def _find_release_manifests(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for pattern in (
        "releases/*.json",
        "data/releases/*.json",
        "deploy/releases/*.json",
    ):
        candidates.extend(root.glob(pattern))
    manifests: list[Path] = []
    for path in sorted(set(candidates), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            payload = _read_json(path)
        except (OSError, ValueError):
            continue
        if payload.get("schema_version") == "materials-agent/release-manifest/v1":
            manifests.append(path)
    return manifests


def _find_stage7_reports(root: Path) -> list[Path]:
    candidates = list((root / "data" / "reports").glob("*stage7*.json"))
    candidates.extend((root / "reports").glob("*stage7*.json"))
    return sorted(set(candidates), key=lambda item: item.stat().st_mtime, reverse=True)


def _status_from_model_resolution(status: str) -> str:
    if status == "ok":
        return "verified"
    if status == "missing":
        return "requires_live_model"
    return "unavailable"


def audit_current_release(
    project_root: str | Path,
    *,
    release_manifest: str | Path | None = None,
    stage7_report: str | Path | None = None,
    models_health: Mapping[str, Any] | None = None,
    verify_model_hashes: bool = False,
) -> dict[str, Any]:
    """Audit the current checkout and publish prerequisites without changing them."""
    root = Path(project_root).resolve()
    commit_code, commit, commit_error = _run_git(root, "rev-parse", "HEAD")
    branch_code, branch, _ = _run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status_code, porcelain, status_error = _run_git(root, "status", "--porcelain")
    changed_files = [
        line[3:].strip()
        for line in porcelain.splitlines()
        if len(line) >= 4 and line[3:].strip()
    ] if status_code == 0 else []
    working_tree_clean = status_code == 0 and not porcelain

    manifest_path = root / "deploy" / "model_assets.manifest.json"
    model_manifest_summary: dict[str, Any] = {
        "path": str(manifest_path),
        "exists": manifest_path.is_file(),
    }
    if manifest_path.is_file():
        try:
            manifest = _read_json(manifest_path)
            assets = manifest.get("assets") or []
            model_manifest_summary.update({
                "schema_version": manifest.get("schema_version"),
                "asset_count": len(assets) if isinstance(assets, list) else 0,
                "profiles": sorted((manifest.get("profiles") or {}).keys()),
                "sha256": _sha256_file(manifest_path),
            })
        except (OSError, ValueError) as exc:
            model_manifest_summary["error"] = f"{type(exc).__name__}: {exc}"

    health = dict(models_health or {})
    if not health and manifest_path.is_file():
        try:
            from matcurvs_patch.runtime.model_registry import ModelRegistry

            registry = ModelRegistry.from_manifest(manifest_path, root=root)
            health = registry.verify_all(
                profile="full_demo",
                verify_hash=verify_model_hashes,
            )
        except Exception as exc:
            health = {
                "ok": False,
                "status": "unavailable",
                "reason": f"{type(exc).__name__}: {exc}",
                "models": [],
            }
    model_health_summary = {
        "ok": bool(health.get("ok")),
        "profile": health.get("profile"),
        "model_count": health.get("model_count"),
        "summary": health.get("summary"),
        "reason": health.get("reason"),
    }

    manifests = (
        [Path(release_manifest).expanduser().resolve()]
        if release_manifest
        else _find_release_manifests(root)
    )
    release_validation: dict[str, Any] | None = None
    selected_manifest: Path | None = None
    if manifests and manifests[0].is_file():
        selected_manifest = manifests[0]
        try:
            from matcurvs_patch.runtime.release_manifest import validate_release_manifest

            release_validation = validate_release_manifest(
                _read_json(selected_manifest),
                root=root,
                verify_files=True,
                require_rollback=True,
                check_git=True,
            )
        except Exception as exc:
            release_validation = {
                "ok": False,
                "errors": [f"{type(exc).__name__}: {exc}"],
                "warnings": [],
            }

    stage7_paths = (
        [Path(stage7_report).expanduser().resolve()]
        if stage7_report
        else _find_stage7_reports(root)
    )
    stage7_summary: dict[str, Any] = {
        "path": None,
        "present": False,
        "ok": False,
        "release_ready": False,
    }
    if stage7_paths and stage7_paths[0].is_file():
        try:
            payload = _read_json(stage7_paths[0])
            stage7_summary = {
                "path": str(stage7_paths[0]),
                "present": True,
                "ok": bool(payload.get("ok")),
                "release_ready": bool(payload.get("release_ready")),
                "generated_at": payload.get("generated_at"),
                "pending_live_requirements": (payload.get("summary") or {}).get(
                    "pending_live_requirements"
                ),
            }
        except (OSError, ValueError) as exc:
            stage7_summary["error"] = f"{type(exc).__name__}: {exc}"

    blockers: list[str] = []
    if manifest_path.is_file() and not health.get("ok"):
        blockers.append("full_demo_model_assets_not_verified")
    if not selected_manifest:
        blockers.append("official_release_manifest_missing")
    elif not release_validation or not release_validation.get("ok"):
        blockers.append("official_release_manifest_invalid")
    if not stage7_summary.get("present"):
        blockers.append("stage7_acceptance_report_missing")
    elif not stage7_summary.get("ok"):
        blockers.append("stage7_acceptance_report_failed")
    if not working_tree_clean:
        blockers.append("working_tree_dirty")

    if manifest_path.is_file() and not health.get("ok"):
        status = "unavailable"
    elif blockers:
        status = "needs_review"
    else:
        status = "verified"
    return {
        "schema_version": RELEASE_AUDIT_SCHEMA,
        "generated_at": utc_now(),
        "status": status,
        "ok": status == "verified",
        "project_root": str(root),
        "git": {
            "commit": commit if commit_code == 0 else None,
            "branch": branch if branch_code == 0 else None,
            "working_tree_clean": working_tree_clean,
            "changed_file_count": len(changed_files),
            "changed_files": changed_files[:200],
            "error": commit_error or status_error or None,
        },
        "model_manifest": model_manifest_summary,
        "models": model_health_summary,
        "release_manifest": {
            "path": str(selected_manifest) if selected_manifest else None,
            "present": bool(selected_manifest),
            "validation": release_validation,
        },
        "stage7_report": stage7_summary,
        "blocking_findings": blockers,
        "read_only": True,
    }


def _normalized_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()


def _extract_page_texts(document: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_pages = document.get("page_text")
    pages: list[dict[str, Any]] = []
    if isinstance(raw_pages, Sequence) and not isinstance(raw_pages, (str, bytes)):
        for index, item in enumerate(raw_pages, 1):
            if isinstance(item, Mapping):
                page_number = int(item.get("page") or index)
                text = str(item.get("text") or "")
            else:
                page_number = index
                text = str(item or "")
            pages.append({"page": page_number, "text": text})
    return pages


def _verify_retrieval_citations(
    page_rows: Sequence[Mapping[str, Any]],
    *,
    title: str,
    abstract: str,
) -> dict[str, Any]:
    from agent.retriever import build_index, search

    chunks = [
        {
            "chunk_id": f"page-{row['page']}",
            "source": f"pdf#page={row['page']}",
            "page": int(row["page"]),
            "text": str(row.get("text") or ""),
        }
        for row in page_rows
        if str(row.get("text") or "").strip()
    ]
    if not chunks:
        return {
            "status": "unavailable",
            "ok": False,
            "reason": "no_page_text_chunks",
            "hits": [],
        }
    index = build_index(chunks)
    query = " ".join(part for part in (title, abstract[:800]) if part).strip()
    if not query:
        query = str(chunks[0]["text"][:500])
    hits = search(query, index, top_k=3)
    by_page = {int(row["page"]): str(row.get("text") or "") for row in page_rows}
    verified_hits: list[dict[str, Any]] = []
    for hit in hits:
        page = hit.get("page")
        excerpt = _normalized_text(str(hit.get("text") or ""))[:180]
        if not isinstance(page, int):
            continue
        page_text = _normalized_text(by_page.get(page, ""))
        verified = bool(excerpt and excerpt in page_text)
        verified_hits.append({
            "page": page,
            "source": hit.get("source"),
            "score": hit.get("score"),
            "citation_excerpt_verified": verified,
        })
    ok = bool(verified_hits) and any(
        item["citation_excerpt_verified"] for item in verified_hits
    )
    return {
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "algorithm": "tfidf_bm25_v1",
        "query_chars": len(query),
        "hit_count": len(hits),
        "hits": verified_hits,
        "no_fabricated_citation": ok,
    }


def evaluate_real_pdf(
    project_root: str | Path,
    pdf_path: str | Path | None,
    *,
    output_dir: str | Path | None = None,
    processor: Callable[..., dict[str, Any]] | None = None,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    """Run and verify one real multi-page PDF through the production paper flow."""
    root = Path(project_root).resolve()
    if not pdf_path:
        return {
            "schema_version": PDF_REPORT_SCHEMA,
            "generated_at": utc_now(),
            "status": "requires_live_dataset",
            "ok": False,
            "reason": "pass --pdf with an authorized multi-page PDF",
        }
    source = Path(pdf_path).expanduser().resolve()
    if not source.is_file():
        return {
            "schema_version": PDF_REPORT_SCHEMA,
            "generated_at": utc_now(),
            "status": "unavailable",
            "ok": False,
            "reason": f"pdf_not_found:{source}",
        }
    if source.suffix.lower() != ".pdf":
        return {
            "schema_version": PDF_REPORT_SCHEMA,
            "generated_at": utc_now(),
            "status": "unavailable",
            "ok": False,
            "reason": f"not_a_pdf:{source.name}",
        }
    source_sha256 = _sha256_file(source)
    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else root / "data" / "reports" / "stage8" / "artifacts" / f"pdf_{source_sha256[:16]}"
    )
    destination.mkdir(parents=True, exist_ok=True)
    paper_file = destination / "paper.json"
    started = time.monotonic()
    reused = False
    payload: dict[str, Any]
    if reuse_existing and paper_file.is_file():
        try:
            existing = _read_json(paper_file)
            existing_source = existing.get("source") or {}
            if str(existing_source.get("sha256") or "") == source_sha256:
                payload = {
                    "status": existing.get("status") or "ok",
                    "result": existing,
                    "reused": True,
                }
                reused = True
            else:
                payload = {}
        except (OSError, ValueError):
            payload = {}
    else:
        payload = {}

    if not payload:
        try:
            if processor is None:
                from agent.paper_processor import process_paper

                processor = process_paper
            payload = processor(
                str(source),
                output_dir=str(destination),
                mode="full",
                max_figures=12,
                max_workers=1,
                panel_workers=1,
            )
        except Exception as exc:
            return {
                "schema_version": PDF_REPORT_SCHEMA,
                "generated_at": utc_now(),
                "status": "unavailable",
                "ok": False,
                "source": str(source),
                "source_sha256": source_sha256,
                "reason": f"paper_processor_exception:{type(exc).__name__}:{exc}",
                "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
            }

    elapsed_ms = round((time.monotonic() - started) * 1000.0, 3)
    if not isinstance(payload, Mapping):
        return {
            "schema_version": PDF_REPORT_SCHEMA,
            "generated_at": utc_now(),
            "status": "unavailable",
            "ok": False,
            "source": str(source),
            "source_sha256": source_sha256,
            "reason": "paper_processor_returned_non_mapping",
            "duration_ms": elapsed_ms,
        }
    paper = payload.get("result") if isinstance(payload.get("result"), Mapping) else payload
    if not isinstance(paper, Mapping):
        paper = {}
    if not paper_file.is_file():
        _write_json_atomic(paper_file, dict(paper))

    document_file = destination / "document.json"
    document: dict[str, Any]
    if document_file.is_file():
        document = _read_json(document_file)
    elif isinstance(paper.get("document"), Mapping):
        document = dict(paper["document"])
    else:
        document = {}
    pages = _extract_page_texts(document)
    metadata = paper.get("metadata") if isinstance(paper.get("metadata"), Mapping) else {}
    page_count = int(document.get("pages") or metadata.get("pages") or len(pages) or 0)
    nonempty_pages = [row for row in pages if str(row.get("text") or "").strip()]
    document_md = destination / "document.md"
    markdown_text = document_md.read_text(encoding="utf-8", errors="replace") if document_md.is_file() else ""
    marked_pages = sorted({int(match.group(1)) for match in _PAGE_MARKER_RE.finditer(markdown_text)})

    catalog = paper.get("figure_catalog")
    if not isinstance(catalog, list):
        figure_file = destination / "figure_catalog.json"
        if figure_file.is_file():
            catalog = _read_json(figure_file).get("figures") or []
        else:
            catalog = []
    figure_rows: list[dict[str, Any]] = []
    for item in catalog:
        if not isinstance(item, Mapping):
            continue
        image_path = item.get("image") or item.get("path")
        resolved_image: Path | None = None
        if image_path:
            candidate = Path(str(image_path))
            resolved_image = candidate if candidate.is_absolute() else destination / candidate
            if not resolved_image.is_file():
                alternate = root / str(image_path)
                if alternate.is_file():
                    resolved_image = alternate
        figure_rows.append({
            "figure_id": item.get("figure_id"),
            "label": item.get("label"),
            "page": item.get("page"),
            "has_caption": bool(str(item.get("caption") or "").strip()),
            "image_exists": bool(resolved_image and resolved_image.is_file()),
            "is_chart": bool(item.get("is_chart")),
        })
    captioned_figures = [
        item for item in figure_rows
        if isinstance(item.get("page"), int) and item["has_caption"]
    ]
    figure_images_exist = all(item["image_exists"] for item in figure_rows) if figure_rows else True

    table_caption_count = len(_TABLE_CAPTION_RE.findall(markdown_text))
    structured_tables = paper.get("tables")
    if isinstance(structured_tables, list):
        tables_status = "verified" if structured_tables or table_caption_count == 0 else "needs_review"
        structured_table_count = len(structured_tables)
    else:
        structured_table_count = 0
        tables_status = "verified" if table_caption_count == 0 else "needs_review"

    title = str(metadata.get("title") or "")
    abstract = str((paper.get("summary") or {}).get("abstract") or "")
    retrieval = _verify_retrieval_citations(
        pages,
        title=title,
        abstract=abstract,
    )
    summary_file = destination / "paper.md"
    summary_generated = bool(
        summary_file.is_file()
        and summary_file.stat().st_size > 0
        and isinstance(paper.get("summary"), Mapping)
    )
    errors: list[str] = []
    if page_count < 2:
        errors.append("fewer_than_two_pages")
    if not pages:
        errors.append("page_text_missing")
    elif len(nonempty_pages) < max(2, math.ceil(page_count * 0.5)):
        errors.append("page_text_coverage_too_low")
    if marked_pages and len(marked_pages) < min(2, page_count):
        errors.append("page_markers_incomplete")
    if figure_rows and not figure_images_exist:
        errors.append("figure_image_missing")
    if figure_rows and not captioned_figures:
        errors.append("figure_caption_or_page_binding_missing")
    if not retrieval.get("ok"):
        errors.append("page_citation_retrieval_failed")
    if not summary_generated:
        errors.append("summary_artifact_missing")
    if str(payload.get("status") or "").lower() in {"error", "failed"}:
        errors.append("paper_processor_reported_error")
    if tables_status == "needs_review":
        errors.append("table_captions_detected_without_structured_tables")

    ok = not errors
    return {
        "schema_version": PDF_REPORT_SCHEMA,
        "generated_at": utc_now(),
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "scope": "real_multi_page_pdf_pipeline",
        "source": str(source),
        "source_sha256": source_sha256,
        "output_dir": str(destination),
        "reused_existing_artifact": reused,
        "duration_ms": elapsed_ms,
        "paper_id": paper.get("paper_id"),
        "paper_status": paper.get("status"),
        "metadata": {
            "title": title or None,
            "year": metadata.get("year"),
            "doi": metadata.get("doi"),
            "pages": page_count,
        },
        "document": {
            "page_count": page_count,
            "extracted_page_rows": len(pages),
            "nonempty_page_count": len(nonempty_pages),
            "markdown_page_markers": len(marked_pages),
            "markdown_bytes": len(markdown_text.encode("utf-8")),
        },
        "figures": {
            "catalog_count": len(figure_rows),
            "captioned_and_page_bound": len(captioned_figures),
            "images_present": figure_images_exist,
            "rows": figure_rows[:200],
        },
        "tables": {
            "status": tables_status,
            "table_caption_mentions": table_caption_count,
            "structured_table_count": structured_table_count,
        },
        "retrieval_and_citation": retrieval,
        "summary_generation": {
            "status": "verified" if summary_generated else "unavailable",
            "method": "extractive_rules_and_paper_markdown",
            "artifact": str(summary_file),
        },
        "errors": errors,
        "limitations": [
            "A successful parse is not evidence that scientific conclusions are correct.",
            "Pixel-space chart coordinates are not physical quantities without calibration.",
        ],
    }


def _http_json(url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    started = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            raw = response.read(1024 * 1024).decode("utf-8", errors="replace")
            status_code = int(response.status)
    except urllib.error.HTTPError as exc:
        raw = exc.read(1024 * 1024).decode("utf-8", errors="replace")
        status_code = int(exc.code)
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return {
            "ok": False,
            "status_code": None,
            "error": f"{type(exc).__name__}: {exc}",
            "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
        }
    parsed: dict[str, Any] | None = None
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            parsed = value
    except json.JSONDecodeError:
        parsed = None
    return {
        "ok": 200 <= status_code < 300,
        "status_code": status_code,
        "json": parsed,
        "body_preview": raw[:2000],
        "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
    }


def run_http_acceptance(base_url: str | None, *, timeout: float = 10.0) -> dict[str, Any]:
    """Probe a deployed API and validate error/trace response contracts."""
    if not base_url:
        return {
            "schema_version": HTTP_REPORT_SCHEMA,
            "generated_at": utc_now(),
            "status": "requires_live_dataset",
            "ok": False,
            "reason": "pass --http-base-url to probe a running deployment",
        }
    base = str(base_url).rstrip("/")
    if not base.startswith(("http://", "https://")):
        return {
            "schema_version": HTTP_REPORT_SCHEMA,
            "generated_at": utc_now(),
            "status": "unavailable",
            "ok": False,
            "reason": "http_base_url_must_use_http_or_https",
        }
    endpoints = {
        name: _http_json(base + suffix, timeout=timeout)
        for name, suffix in (
            ("health", "/health"),
            ("ready", "/ready"),
            ("version", "/version"),
        )
    }
    health_ok = bool(
        endpoints["health"].get("ok")
        and (endpoints["health"].get("json") or {}).get("status") == "ok"
    )
    ready_body = endpoints["ready"].get("json") or {}
    ready_ok = bool(
        endpoints["ready"].get("ok")
        and ready_body.get("ready") is True
        and ready_body.get("core_ready") is True
    )
    version_body = endpoints["version"].get("json") or {}
    version_ok = bool(
        endpoints["version"].get("ok")
        and version_body.get("agent_api")
        and isinstance(version_body.get("runtime_contract"), Mapping)
    )
    trace_probe_id = f"__stage8_missing_{uuid.uuid4().hex[:12]}"
    trace_probe = _http_json(
        f"{base}/v1/traces/{trace_probe_id}",
        timeout=timeout,
    )
    trace_error_contract = bool(
        trace_probe.get("status_code") == 404
        and isinstance(trace_probe.get("json"), Mapping)
    )
    errors: list[str] = []
    if not health_ok:
        errors.append("health_not_ok")
    if not ready_ok:
        errors.append("ready_not_ok")
    if not version_ok:
        errors.append("version_contract_invalid")
    if not trace_error_contract:
        errors.append("trace_error_contract_invalid")
    ok = not errors
    return {
        "schema_version": HTTP_REPORT_SCHEMA,
        "generated_at": utc_now(),
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "base_url": base,
        "health": {
            "ok": health_ok,
            "status_code": endpoints["health"].get("status_code"),
            "duration_ms": endpoints["health"].get("duration_ms"),
            "body": endpoints["health"].get("json"),
        },
        "ready": {
            "ok": ready_ok,
            "status_code": endpoints["ready"].get("status_code"),
            "duration_ms": endpoints["ready"].get("duration_ms"),
            "body": ready_body,
        },
        "version": {
            "ok": version_ok,
            "status_code": endpoints["version"].get("status_code"),
            "duration_ms": endpoints["version"].get("duration_ms"),
            "agent_api": version_body.get("agent_api"),
            "planner_model": version_body.get("planner_model"),
            "runtime_contract": version_body.get("runtime_contract"),
        },
        "trace_query_error_contract": {
            "ok": trace_error_contract,
            "expected_status_code": 404,
            "actual_status_code": trace_probe.get("status_code"),
            "body": trace_probe.get("json"),
        },
        "errors": errors,
    }


def _http_chat_probe(base_url: str, *, timeout: float = 60.0) -> dict[str, Any]:
    base = str(base_url or "").rstrip("/")
    if not base.startswith(("http://", "https://")):
        return {
            "ok": False,
            "error": "llama_base_url_must_use_http_or_https",
        }
    health = _http_json(base + "/health", timeout=min(timeout, 10.0))
    body = json.dumps({
        "model": "Qwen3-14B-Q4_K_M.gguf",
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "temperature": 0,
        "max_tokens": 16,
        "stream": False,
    }).encode("utf-8")
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(1024 * 1024).decode("utf-8", errors="replace")
            status_code = int(response.status)
        payload = json.loads(raw)
        choices = payload.get("choices") if isinstance(payload, dict) else None
        content = ""
        reasoning_content = ""
        if isinstance(choices, list) and choices:
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(message, dict):
                content = str(message.get("content") or "")
                # Qwen3 may spend a short probe budget in reasoning_content
                # before emitting final content.  Both are real generated output
                # fields from llama-server; neither is synthesized by this probe.
                reasoning_content = str(message.get("reasoning_content") or "")
        return {
            "ok": bool(
                health.get("ok")
                and 200 <= status_code < 300
                and isinstance(choices, list)
                and choices
                and (content or reasoning_content)
            ),
            "health": health.get("json"),
            "status_code": status_code,
            "response_has_content": bool(content or reasoning_content),
            "output_field": "content" if content else "reasoning_content" if reasoning_content else None,
            "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
        }
    except Exception as exc:
        return {
            "ok": False,
            "health": health.get("json"),
            "error": f"{type(exc).__name__}: {exc}",
            "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
        }


def _load_llama_base_url(root: Path) -> str:
    try:
        config = _read_json(root / "config.json")
        ollama = config.get("ollama") if isinstance(config.get("ollama"), Mapping) else {}
        return str(ollama.get("base_url") or "http://127.0.0.1:8080")
    except (OSError, ValueError):
        return "http://127.0.0.1:8080"


def _probe_json_model(asset_id: str, path: Path) -> dict[str, Any]:
    if asset_id == "evidence-fusion-ranker-v3":
        from matcurvs_patch.evidence_ranker import (
            EVIDENCE_FEATURE_NAMES,
            load_evidence_ranker,
            score_evidence_candidate,
        )

        model = load_evidence_ranker(path)
        if model is None:
            raise RuntimeError("evidence_ranker_rejected")
        score = score_evidence_candidate(
            model,
            {name: 0.0 for name in EVIDENCE_FEATURE_NAMES},
        )
        return {
            "operation": "linear_feature_score",
            "score": round(float(score), 6),
            "inference_ok": math.isfinite(float(score)),
        }
    if asset_id == "curve-connection-scorer-v1":
        from mcp_servers.curve_tracking_utils import (
            CONNECTION_FEATURE_NAMES,
            score_connection,
        )
        from matcurvs_patch.model_optimization.tracking import (
            load_governed_connection_model,
        )

        model, digest, _payload = load_governed_connection_model(path)
        score = score_connection(
            {name: 0.0 for name in CONNECTION_FEATURE_NAMES},
            model,
        )
        return {
            "operation": "connection_transition_score",
            "score": round(float(score), 6),
            "model_sha256": digest,
            "inference_ok": math.isfinite(float(score)),
        }
    from matcurvs_patch.runtime.model_runtime import load_json_model

    loaded, _metadata = load_json_model(path, model_id=asset_id)
    return {
        "operation": "json_load",
        "keys": sorted(loaded.keys()) if isinstance(loaded, Mapping) else [],
        "inference_ok": isinstance(loaded, (Mapping, list)),
    }


def _probe_band_gap_model(path: Path) -> dict[str, Any]:
    from mcp_servers.property import predict_property

    result = predict_property(
        "LiFePO4",
        target="band_gap",
        model_path=str(path.parent),
    )
    value = result.get("value")
    ok = result.get("status") == "ok" and isinstance(value, (int, float)) and math.isfinite(value)
    return {
        "operation": "composition_rf_prediction",
        "formula": "LiFePO4",
        "value": value,
        "inference_ok": ok,
    }


def _probe_yolo_model(asset_id: str, path: Path, spec: Any) -> dict[str, Any]:
    import numpy as np
    from matcurvs_patch.runtime.model_runtime import load_yolo_model

    model, metadata = load_yolo_model(
        path,
        model_id=asset_id,
        device="cpu",
        expected_sha256=spec.sha256,
        expected_bytes=spec.expected_bytes,
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    predictions = model.predict(source=image, device="cpu", verbose=False, imgsz=64)
    return {
        "operation": "ultralytics_cpu_inference",
        "result_count": len(predictions) if predictions is not None else 0,
        "device": metadata.device,
        "inference_ok": predictions is not None and len(predictions) >= 1,
    }


def _probe_foreground_model(path: Path) -> dict[str, Any]:
    import numpy as np
    import torch
    from matcurvs_patch.model_optimization.foreground import (
        _prediction_probability,
        load_foreground_model,
    )

    model, config, digest = load_foreground_model(path, device="cpu")
    crop = np.zeros((64, 64, 3), dtype=np.uint8)
    probability = _prediction_probability(
        model,
        crop,
        image_size=64,
        device=torch.device("cpu"),
        inference_head="fused",
    )
    return {
        "operation": "foreground_probability_map",
        "config": config,
        "output_shape": list(probability.shape),
        "finite": bool(np.isfinite(probability).all()),
        "model_sha256": digest,
        "inference_ok": bool(np.isfinite(probability).all() and probability.size == 64 * 64),
    }


def _probe_instance_router_model(path: Path, spec: Any) -> dict[str, Any]:
    import torch
    from matcurvs_patch.embedding_model import IndependentEmbeddingCenterlineModel
    from matcurvs_patch.runtime.model_runtime import load_torch_checkpoint

    payload, metadata = load_torch_checkpoint(
        path,
        model_id="project-instance-router",
        map_location="cpu",
        expected_sha256=spec.sha256,
        expected_bytes=spec.expected_bytes,
    )
    state = payload.get("model") if isinstance(payload, Mapping) else None
    if not isinstance(state, Mapping):
        raise RuntimeError("router_checkpoint_missing_state_dict")
    config = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
    model = IndependentEmbeddingCenterlineModel(
        embedding_dim=int(config.get("embedding_dim") or 16),
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    tensor = torch.zeros((1, 3, 64, 64), dtype=torch.float32)
    with torch.inference_mode():
        output = model(tensor)
    mask_logits = output.get("mask_logits")
    embeddings = output.get("embeddings")
    ok = bool(
        isinstance(mask_logits, torch.Tensor)
        and isinstance(embeddings, torch.Tensor)
        and mask_logits.numel() > 0
        and embeddings.numel() > 0
        and torch.isfinite(mask_logits).all()
        and torch.isfinite(embeddings).all()
    )
    return {
        "operation": "independent_embedding_centerline_forward",
        "mask_logits_shape": list(mask_logits.shape) if isinstance(mask_logits, torch.Tensor) else None,
        "embedding_shape": list(embeddings.shape) if isinstance(embeddings, torch.Tensor) else None,
        "model_sha256": metadata.fingerprint,
        "inference_ok": ok,
    }


def _probe_vision_model(
    asset_id: str,
    path: Path,
    *,
    deep: bool,
    timeout_seconds: float,
) -> dict[str, Any]:
    required = ("config.json",)
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        return {
            "status": "unavailable",
            "loaded": False,
            "inference_ok": False,
            "reason": f"vision_model_files_missing:{','.join(missing)}",
        }
    if not deep:
        return {
            "status": "contract_verified",
            "loaded": False,
            "inference_ok": False,
            "reason": "deep_vision_inference_disabled",
        }
    command = [
        sys.executable,
        str(ROOT / "scripts" / "probe_vision_model_runtime.py"),
        "--model-path",
        str(path),
        "--model-id",
        asset_id,
        "--device",
        "cpu",
        "--json",
    ]
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=max(30.0, timeout_seconds),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "status": "unavailable",
            "loaded": False,
            "inference_ok": False,
            "reason": f"vision_probe_timeout:{timeout_seconds:g}s",
        }
    duration_ms = round((time.monotonic() - started) * 1000.0, 3)
    if completed.returncode != 0:
        return {
            "status": "unavailable",
            "loaded": False,
            "inference_ok": False,
            "reason": f"vision_probe_failed:{(completed.stderr or completed.stdout)[-1200:]}",
            "duration_ms": duration_ms,
        }
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return {
            "status": "unavailable",
            "loaded": False,
            "inference_ok": False,
            "reason": f"vision_probe_invalid_json:{exc}",
            "duration_ms": duration_ms,
        }
    ok = bool(payload.get("loaded") and payload.get("inference_ok"))
    return {
        **payload,
        "status": "verified" if ok else "unavailable",
        "duration_ms": duration_ms,
    }


def _probe_model_asset(
    asset_id: str,
    path: Path,
    spec: Any,
    *,
    deep_model_probes: bool,
    vision_timeout_seconds: float,
    llama_base_url: str,
) -> dict[str, Any]:
    started = time.monotonic()
    if asset_id == "chat-qwen3-14b-q4-k-m":
        outcome = {
            "operation": "llama_server_chat_completion",
            **_http_chat_probe(llama_base_url),
        }
    elif asset_id in {
        "evidence-fusion-ranker-v3",
        "curve-connection-scorer-v1",
        "band-gap-rf-metadata",
    }:
        outcome = {
            "operation": "json_model_load",
            **_probe_json_model(asset_id, path),
        }
    elif asset_id == "band-gap-rf-model":
        outcome = _probe_band_gap_model(path)
    elif asset_id in {"matcurvs-axis-yolo", "matcurvs-legend-yolo"}:
        outcome = _probe_yolo_model(asset_id, path, spec)
    elif asset_id == "project-foreground-hybrid":
        outcome = _probe_foreground_model(path)
    elif asset_id == "project-instance-router":
        outcome = _probe_instance_router_model(path, spec)
    elif asset_id in {"vision-qwen3-vl-4b", "vision-qwen2-5-vl-7b"}:
        outcome = _probe_vision_model(
            asset_id,
            path,
            deep=deep_model_probes,
            timeout_seconds=vision_timeout_seconds,
        )
    else:
        return {
            "asset_id": asset_id,
            "status": "contract_verified",
            "loaded": False,
            "inference_ok": False,
            "reason": "no_live_probe_registered_for_asset",
            "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
        }
    if outcome.get("status") in VALID_STAGE8_STATUSES:
        status = str(outcome["status"])
        loaded = bool(outcome.get("loaded"))
        inference_ok = bool(outcome.get("inference_ok"))
    else:
        loaded = bool(
            outcome.get("loaded", outcome.get("ok", True))
        ) if outcome.get("operation") else False
        inference_ok = bool(
            outcome.get("inference_ok", outcome.get("ok", False))
        ) and not outcome.get("error")
        status = "verified" if loaded and inference_ok else "unavailable"
    return {
        "asset_id": asset_id,
        "status": status,
        "loaded": loaded,
        "inference_ok": inference_ok,
        "duration_ms": round((time.monotonic() - started) * 1000.0, 3),
        **{key: value for key, value in outcome.items() if key not in {"status", "loaded", "inference_ok"}},
    }


def run_live_model_acceptance(
    project_root: str | Path,
    *,
    profile: str = "full_demo",
    verify_hash: bool = True,
    deep_model_probes: bool = True,
    vision_timeout_seconds: float = 480.0,
    llama_base_url: str | None = None,
    probe_fn: Callable[[str, Any, Path], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify asset integrity, then run real load/inference probes where declared."""
    root = Path(project_root).resolve()
    manifest_path = root / "deploy" / "model_assets.manifest.json"
    if not manifest_path.is_file():
        return {
            "schema_version": LIVE_MODEL_SCHEMA,
            "generated_at": utc_now(),
            "status": "unavailable",
            "ok": False,
            "reason": f"model_manifest_missing:{manifest_path}",
            "models": [],
        }
    try:
        from matcurvs_patch.runtime.model_registry import ModelRegistry

        registry = ModelRegistry.from_manifest(manifest_path, root=root)
        health = registry.verify_all(profile=profile, verify_hash=verify_hash)
        specs = {spec.model_id: spec for spec in registry.specs(profile=profile)}
    except Exception as exc:
        return {
            "schema_version": LIVE_MODEL_SCHEMA,
            "generated_at": utc_now(),
            "status": "unavailable",
            "ok": False,
            "reason": f"model_registry_failed:{type(exc).__name__}:{exc}",
            "models": [],
        }
    llama_url = llama_base_url or _load_llama_base_url(root)
    rows: list[dict[str, Any]] = []
    for resolved in health.get("models") or []:
        # ModelRegistry verification rows use ``model_id``.  Keep ``id`` as a
        # compatibility fallback for older report fixtures, but never allow an
        # unresolved identifier to inherit a healthy file-resolution status.
        asset_id = str(resolved.get("model_id") or resolved.get("id") or "")
        spec = specs.get(asset_id)
        row = {
            "asset_id": asset_id,
            "role": resolved.get("role"),
            "resolution_status": resolved.get("status"),
            "path": resolved.get("path"),
            "relative_path": resolved.get("relative_path"),
            "sha256_verified": bool(resolved.get("sha256_verified")),
            "expected_sha256": resolved.get("expected_sha256"),
        }
        if resolved.get("status") != "ok":
            row.update({
                "status": _status_from_model_resolution(str(resolved.get("status") or "missing")),
                "loaded": False,
                "inference_ok": False,
                "reason": resolved.get("detail") or resolved.get("status"),
            })
            rows.append(row)
            continue
        if spec is None:
            row.update({
                "status": "unavailable",
                "loaded": False,
                "inference_ok": False,
                "reason": f"model_spec_missing:{asset_id or '<empty>'}",
            })
            rows.append(row)
            continue
        raw_path = resolved.get("path")
        path = Path(str(raw_path)) if raw_path else None
        if path is None or not path.exists():
            row.update({
                "status": "requires_live_model",
                "loaded": False,
                "inference_ok": False,
                "reason": "resolved_model_path_missing",
            })
            rows.append(row)
            continue
        if probe_fn is not None:
            try:
                outcome = dict(probe_fn(asset_id, spec, path))
            except Exception as exc:
                outcome = {
                    "status": "unavailable",
                    "loaded": False,
                    "inference_ok": False,
                    "reason": f"injected_probe_failed:{type(exc).__name__}:{exc}",
                }
        else:
            outcome = _probe_model_asset(
                asset_id,
                path,
                spec,
                deep_model_probes=deep_model_probes,
                vision_timeout_seconds=vision_timeout_seconds,
                llama_base_url=llama_url,
            )
        row.update(outcome)
        row["asset_id"] = asset_id
        row.setdefault("loaded", bool(row.get("inference_ok")))
        rows.append(row)

    statuses = [str(row.get("status") or "unavailable") for row in rows]
    if not rows or any(status == "unavailable" for status in statuses):
        status = "unavailable"
    elif any(status == "requires_live_model" for status in statuses):
        status = "requires_live_model"
    elif all(status == "verified" for status in statuses):
        status = "verified"
    else:
        status = "contract_verified"
    counts: dict[str, int] = {}
    for item in statuses:
        counts[item] = counts.get(item, 0) + 1
    return {
        "schema_version": LIVE_MODEL_SCHEMA,
        "generated_at": utc_now(),
        "status": status,
        "ok": status in {"verified", "contract_verified"},
        "profile": profile,
        "verify_hash": verify_hash,
        "deep_model_probes": deep_model_probes,
        "llama_base_url": llama_url,
        "model_count": len(rows),
        "status_counts": counts,
        "all_loaded": bool(rows) and all(bool(row.get("loaded")) for row in rows),
        "all_inference_ok": bool(rows) and all(bool(row.get("inference_ok")) for row in rows),
        "models": rows,
        "asset_health": health,
    }


def _evidence_fusion_default(dataset_dir: Path, candidates_path: Path) -> dict[str, Any]:
    from matcurvs_patch.model_optimization.evidence_fusion import (
        audit_governed_evidence_candidates,
    )

    audit, _payload, snapshot = audit_governed_evidence_candidates(
        dataset_dir,
        candidates_path,
    )
    eligible = bool(audit.get("eligible_for_holdout_evaluation"))
    return {
        "schema_version": EVIDENCE_FUSION_SCHEMA,
        "generated_at": utc_now(),
        "status": "needs_review" if eligible else "requires_live_dataset",
        "ok": False,
        "scope": "governed_real_holdout_only",
        "dataset_dir": str(dataset_dir),
        "candidates_path": str(candidates_path),
        "eligible_for_training": bool(audit.get("eligible_for_training")),
        "eligible_for_holdout_evaluation": eligible,
        "decision": str(audit.get("decision") or "retain_baseline"),
        "coverage_by_split": audit.get("coverage_by_split"),
        "blocking_findings": audit.get("blocking_findings") or [],
        "audit": audit,
        "dataset_snapshot": snapshot,
        "sample_predictions": [],
        "reason": (
            "Governed candidate data passed binding checks, but no independent "
            "ranker evaluator result was supplied; sample-level metrics are not invented."
            if eligible
            else "No governance-bound independent Holdout is available for the Evidence "
            "Fusion candidate; production keeps the baseline."
        ),
    }


def run_evidence_fusion_acceptance(
    project_root: str | Path,
    *,
    dataset_dir: str | Path | None = None,
    candidates_path: str | Path | None = None,
    evaluator: Callable[[Path, Path], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    dataset = Path(dataset_dir).expanduser().resolve() if dataset_dir else (
        root / "data" / "governance" / "matcurvs_l1_stage4_v1"
    )
    candidates = Path(candidates_path).expanduser().resolve() if candidates_path else (
        root / "data" / "model_datasets" / "evidence_fusion_v3" / "train_candidates.json"
    )
    if not dataset.exists() or not candidates.is_file():
        return {
            "schema_version": EVIDENCE_FUSION_SCHEMA,
            "generated_at": utc_now(),
            "status": "requires_live_dataset",
            "ok": False,
            "dataset_dir": str(dataset),
            "candidates_path": str(candidates),
            "reason": "governed_dataset_or_candidate_file_missing",
            "sample_predictions": [],
        }
    try:
        report = dict((evaluator or _evidence_fusion_default)(dataset, candidates))
    except Exception as exc:
        return {
            "schema_version": EVIDENCE_FUSION_SCHEMA,
            "generated_at": utc_now(),
            "status": "unavailable",
            "ok": False,
            "dataset_dir": str(dataset),
            "candidates_path": str(candidates),
            "reason": f"evidence_fusion_audit_failed:{type(exc).__name__}:{exc}",
            "sample_predictions": [],
        }
    report.setdefault("schema_version", EVIDENCE_FUSION_SCHEMA)
    report.setdefault("generated_at", utc_now())
    if evaluator is not None and report.get("status") == "verified":
        predictions = report.get("sample_predictions")
        if not isinstance(predictions, list) or not predictions:
            report["status"] = "needs_review"
            report["reason"] = "verified_holdout_requires_sample_level_predictions"
    report["status"] = str(report.get("status") or "needs_review")
    report["ok"] = report["status"] == "verified"
    return report


class _FaultAdapter:
    def __init__(
        self,
        *,
        model_id: str,
        loader: Callable[[], Any] | None = None,
        predictor: Callable[[Any], Any] | None = None,
    ) -> None:
        from matcurvs_patch.runtime.model_runtime import ModelMetadata

        self.model_id = model_id
        self.loader = loader or (lambda: {"loaded": True})
        self.predictor = predictor or (lambda _inputs: {"label": "ok", "confidence": 0.9})
        self._metadata = ModelMetadata(
            model_id=model_id,
            source="stage8-fault-fixture",
            device="cpu",
            adapter="stage8_fault_adapter",
        )

    def load(self, config: Mapping[str, Any]) -> Any:
        return self.loader()

    def predict(self, inputs: Any) -> Any:
        return self.predictor(inputs)

    def get_metadata(self) -> Any:
        return self._metadata


def _fault_serving_fixture(
    root: Path,
    trace_store: Any,
    *,
    model_id: str,
    missing_file: bool = False,
    wrong_hash: bool = False,
    loader: Callable[[], Any] | None = None,
    predictor: Callable[[Any], Any] | None = None,
) -> Any:
    from matcurvs_patch.runtime.model_contracts import ModelSpec
    from matcurvs_patch.runtime.model_registry import ModelRegistry
    from matcurvs_patch.runtime.model_runtime import ModelRuntime
    from matcurvs_patch.runtime.model_serving import ModelServingRuntime

    path = root / "models" / f"{model_id}.bin"
    if missing_file:
        spec = ModelSpec(
            model_id=model_id,
            task="stage8_fault",
            paths=(f"models/{path.name}",),
            sha256="0" * 64,
            expected_bytes=1,
            version="fault-v1",
            device="cpu",
        )
    else:
        data = f"stage8-fault:{model_id}".encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = "f" * 64 if wrong_hash else hashlib.sha256(data).hexdigest()
        spec = ModelSpec(
            model_id=model_id,
            task="stage8_fault",
            paths=(f"models/{path.name}",),
            sha256=digest,
            expected_bytes=len(data) + (1 if wrong_hash else 0),
            version="fault-v1",
            device="cpu",
        )
    registry = ModelRegistry([spec], root=root)
    serving = ModelServingRuntime(
        registry,
        model_runtime=ModelRuntime(history_limit=16),
        trace_sink=getattr(trace_store, "record_model_trace", None),
    )
    serving.register_adapter(
        model_id,
        _FaultAdapter(model_id=model_id, loader=loader, predictor=predictor),
        spec=spec,
    )
    return serving


def run_trace_and_fault_acceptance(
    project_root: str | Path,
    *,
    stage7_runner: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify trace linkage, retries/fallback, failure isolation and review paths."""
    root = Path(project_root).resolve()
    if stage7_runner is None:
        from matcurvs_patch.runtime.stage7_acceptance import run_stage7_acceptance

        stage7_runner = run_stage7_acceptance
    stage7 = dict(stage7_runner(root, include_hardware_probes=False))
    scenarios = {
        str(item.get("id")): dict(item.get("evidence") or {})
        for item in stage7.get("scene_matrix") or []
        if isinstance(item, Mapping) and item.get("id")
    }
    checks: dict[str, dict[str, Any]] = {}

    core = stage7.get("core_flow") or {}
    trace_link = stage7.get("trace_link") or {}
    checks["agent_tool_model_trace"] = {
        "status": "verified" if core.get("ok") and trace_link.get("ok") else "unavailable",
        "tool_flow_ok": bool(core.get("ok")),
        "tool_invocation_count": trace_link.get("tool_invocation_count"),
        "model_trace_persisted": bool(trace_link.get("model_trace_persisted")),
        "trace_id": trace_link.get("trace_id"),
    }
    for name in (
        "model_inference_failure",
        "gpu_insufficient_memory",
        "model_arbitration_conflict",
        "low_confidence_refusal",
    ):
        item = scenarios.get(name) or {}
        checks[name] = {
            "status": str(item.get("status") or "unavailable"),
            "detail": item,
            "kind": "deterministic_fault_fixture",
        }

    from agent.execution import ToolExecutor
    from agent.tool_contracts import ToolCallPolicy
    from agent.trace_store import ToolTraceStore
    from matcurvs_patch.runtime.model_contracts import ModelInferenceRequest

    with tempfile.TemporaryDirectory(prefix="stage8_faults_") as temporary:
        workspace = Path(temporary)
        trace_store = ToolTraceStore(workspace / "stage8_faults.db")

        missing_id = "stage8-missing-model"
        missing_service = _fault_serving_fixture(
            workspace,
            trace_store,
            model_id=missing_id,
            missing_file=True,
        )
        missing_result = missing_service.infer(
            ModelInferenceRequest(
                model_id=missing_id,
                inputs={"fixture": "missing"},
                trace_id=f"stage8_missing_{uuid.uuid4().hex}",
            )
        )
        checks["model_file_missing"] = {
            "status": "verified" if missing_result.status == "error" and missing_result.error else "unavailable",
            "result_status": missing_result.status,
            "error_code": (missing_result.error or {}).get("code"),
            "trace_persisted": trace_store.get_model_trace(missing_result.trace_id) is not None,
            "kind": "fault_fixture",
        }

        mismatch_id = "stage8-hash-mismatch"
        mismatch_service = _fault_serving_fixture(
            workspace,
            trace_store,
            model_id=mismatch_id,
            wrong_hash=True,
        )
        mismatch_result = mismatch_service.infer(
            ModelInferenceRequest(
                model_id=mismatch_id,
                inputs={"fixture": "hash"},
                trace_id=f"stage8_hash_{uuid.uuid4().hex}",
            )
        )
        checks["model_hash_mismatch"] = {
            "status": "verified" if mismatch_result.status == "error" and mismatch_result.error else "unavailable",
            "result_status": mismatch_result.status,
            "error_code": (mismatch_result.error or {}).get("code"),
            "trace_persisted": trace_store.get_model_trace(mismatch_result.trace_id) is not None,
            "kind": "fault_fixture",
        }

        load_fail_id = "stage8-load-failure"
        load_fail_service = _fault_serving_fixture(
            workspace,
            trace_store,
            model_id=load_fail_id,
            loader=lambda: (_ for _ in ()).throw(RuntimeError("synthetic model load failure")),
        )
        load_fail_result = load_fail_service.infer(
            ModelInferenceRequest(
                model_id=load_fail_id,
                inputs={"fixture": "load"},
                trace_id=f"stage8_load_{uuid.uuid4().hex}",
            )
        )
        checks["model_load_failure"] = {
            "status": "verified" if load_fail_result.status == "error" and load_fail_result.error else "unavailable",
            "result_status": load_fail_result.status,
            "error_code": (load_fail_result.error or {}).get("code"),
            "trace_persisted": trace_store.get_model_trace(load_fail_result.trace_id) is not None,
            "kind": "fault_fixture",
        }

        invalid_id = "stage8-invalid-output"
        invalid_service = _fault_serving_fixture(
            workspace,
            trace_store,
            model_id=invalid_id,
            predictor=lambda _inputs: {"score": float("nan")},
        )
        invalid_result = invalid_service.infer(
            ModelInferenceRequest(
                model_id=invalid_id,
                inputs={"fixture": "invalid-output"},
                trace_id=f"stage8_invalid_{uuid.uuid4().hex}",
            )
        )
        invalid_code = (invalid_result.error or {}).get("code")
        checks["model_invalid_output"] = {
            "status": "verified" if invalid_result.status == "error" and invalid_code else "unavailable",
            "result_status": invalid_result.status,
            "error_code": invalid_code,
            "prediction_exposed": bool(invalid_result.prediction),
            "trace_persisted": trace_store.get_model_trace(invalid_result.trace_id) is not None,
            "kind": "fault_fixture",
        }

        executor = ToolExecutor(
            tools={"slow_fixture": lambda **_kwargs: time.sleep(1.2) or {"ok": True}},
            policies={
                "slow_fixture": ToolCallPolicy(
                    timeout_seconds=1,
                    max_attempts=1,
                    retry_backoff_seconds=0.0,
                    retryable_outcomes=frozenset({"timeout"}),
                    read_only=True,
                    idempotent=True,
                )
            },
            default_timeout_seconds=1,
        )
        timeout_result = executor.execute("slow_fixture", {"fixture": True})

        checks["tool_timeout"] = {
            "status": "verified" if (timeout_result.get("error") or {}).get("code") == "tool_timeout" else "unavailable",
            "result_status": timeout_result.get("status"),
            "error_code": (timeout_result.get("error") or {}).get("code"),
            "attempt_count": int(timeout_result.get("attempts") or 0),
            "kind": "fault_fixture",
        }

        from agent.paper_processor import process_paper

        pdf_failure = process_paper(str(workspace / "missing_paper.pdf"), mode="full")
        checks["pdf_parse_failure"] = {
            "status": "verified" if pdf_failure.get("status") == "error" else "unavailable",
            "result_status": pdf_failure.get("status"),
            "error_code": (pdf_failure.get("error") or {}).get("code")
            if isinstance(pdf_failure.get("error"), Mapping)
            else pdf_failure.get("error"),
            "review_required": bool(pdf_failure.get("review_required")),
            "kind": "fault_fixture",
        }

        corrupt_db = workspace / "corrupt_trace.db"
        corrupt_db.write_bytes(b"not a sqlite database")
        query_error: str | None = None
        try:
            ToolTraceStore(corrupt_db).get_trace("stage8-non-existent")
        except Exception as exc:
            query_error = f"{type(exc).__name__}: {exc}"
        checks["trace_query_failure"] = {
            "status": "verified" if query_error else "unavailable",
            "error": query_error,
            "kind": "fault_fixture",
        }

    unavailable = [name for name, item in checks.items() if item.get("status") != "verified"]
    return {
        "schema_version": TRACE_FAULT_SCHEMA,
        "generated_at": utc_now(),
        "status": "verified" if not unavailable else "unavailable",
        "ok": not unavailable,
        "scope": "deterministic_contract_and_fault_injection",
        "checks": checks,
        "unavailable_checks": unavailable,
        "stage7_summary": stage7.get("summary"),
        "note": (
            "All injected failures are fixtures; successful handling is not reported "
            "as live-model accuracy."
        ),
    }


def run_rollback_validation(
    project_root: str | Path,
    *,
    release_manifest: str | Path | None = None,
    deployment_mode: str = "dual",
) -> dict[str, Any]:
    """Validate a release manifest and produce a read-only rollback plan."""
    root = Path(project_root).resolve()
    manifests = (
        [Path(release_manifest).expanduser().resolve()]
        if release_manifest
        else _find_release_manifests(root)
    )
    if not manifests or not manifests[0].is_file():
        return {
            "schema_version": ROLLBACK_SCHEMA,
            "generated_at": utc_now(),
            "status": "needs_review",
            "ok": False,
            "reason": "official_release_manifest_missing",
            "mode": "plan_only",
            "manifest": str(manifests[0]) if manifests else None,
        }
    from matcurvs_patch.runtime.release_manifest import build_rollback_plan

    plan = build_rollback_plan(
        manifests[0],
        root=root,
        deployment_mode=deployment_mode,
        verify_files=True,
    )
    ok = bool(plan.get("ok"))
    return {
        "schema_version": ROLLBACK_SCHEMA,
        "generated_at": utc_now(),
        "status": "verified" if ok else "unavailable",
        "ok": ok,
        "manifest": str(manifests[0]),
        "validation": plan,
        "automatic_rollback_executed": False,
    }


def _overall_status(requirements: Sequence[Mapping[str, Any]]) -> str:
    statuses = [str(item.get("status") or "unavailable") for item in requirements]
    if any(status == "unavailable" for status in statuses):
        return "unavailable"
    if all(status == "verified" for status in statuses):
        return "verified"
    if any(status in {"needs_review", "requires_live_dataset", "requires_live_model"} for status in statuses):
        return "needs_review"
    return "contract_verified"


def run_stage8_acceptance(
    project_root: str | Path,
    *,
    pdf_path: str | Path | None = None,
    pdf_processor: Callable[..., dict[str, Any]] | None = None,
    pdf_output_dir: str | Path | None = None,
    reuse_pdf_artifact: bool = False,
    http_base_url: str | None = None,
    llama_base_url: str | None = None,
    verify_model_hashes: bool = True,
    deep_model_probes: bool = True,
    vision_timeout_seconds: float = 480.0,
    model_probe_fn: Callable[[str, Any, Path], Mapping[str, Any]] | None = None,
    evidence_dataset_dir: str | Path | None = None,
    evidence_candidates_path: str | Path | None = None,
    evidence_evaluator: Callable[[Path, Path], Mapping[str, Any]] | None = None,
    stage7_runner: Callable[..., Mapping[str, Any]] | None = None,
    release_manifest: str | Path | None = None,
    stage7_report: str | Path | None = None,
) -> dict[str, Any]:
    """Execute all Stage 8 checks and return one report with component reports."""
    root = Path(project_root).resolve()
    live_models = run_live_model_acceptance(
        root,
        verify_hash=verify_model_hashes,
        deep_model_probes=deep_model_probes,
        vision_timeout_seconds=vision_timeout_seconds,
        llama_base_url=llama_base_url,
        probe_fn=model_probe_fn,
    )
    release_audit = audit_current_release(
        root,
        release_manifest=release_manifest,
        stage7_report=stage7_report,
        models_health=live_models.get("asset_health"),
        verify_model_hashes=verify_model_hashes,
    )
    pdf_report = evaluate_real_pdf(
        root,
        pdf_path,
        output_dir=pdf_output_dir,
        processor=pdf_processor,
        reuse_existing=reuse_pdf_artifact,
    )
    evidence_report = run_evidence_fusion_acceptance(
        root,
        dataset_dir=evidence_dataset_dir,
        candidates_path=evidence_candidates_path,
        evaluator=evidence_evaluator,
    )
    http_report = run_http_acceptance(http_base_url)
    trace_report = run_trace_and_fault_acceptance(
        root,
        stage7_runner=stage7_runner,
    )
    rollback_report = run_rollback_validation(
        root,
        release_manifest=release_manifest,
    )
    reports = {
        "current_release_audit": release_audit,
        "pdf_real_document_report": pdf_report,
        "evidence_fusion_live_holdout": evidence_report,
        "live_model_acceptance": live_models,
        "http_acceptance": http_report,
        "trace_and_fault_injection": trace_report,
        "rollback_validation": rollback_report,
    }
    requirements = [
        {
            "id": "current_release_audit",
            "status": release_audit.get("status"),
            "detail": ", ".join(release_audit.get("blocking_findings") or []) or "clean release evidence",
        },
        {
            "id": "real_multi_page_pdf",
            "status": pdf_report.get("status"),
            "detail": pdf_report.get("reason") or pdf_report.get("source"),
        },
        {
            "id": "evidence_fusion_live_holdout",
            "status": evidence_report.get("status"),
            "detail": evidence_report.get("reason") or evidence_report.get("decision"),
        },
        {
            "id": "live_model_assets_and_inference",
            "status": live_models.get("status"),
            "detail": live_models.get("reason") or live_models.get("status_counts"),
        },
        {
            "id": "deployed_http_acceptance",
            "status": http_report.get("status"),
            "detail": http_report.get("reason") or http_report.get("base_url"),
        },
        {
            "id": "trace_and_fault_injection",
            "status": trace_report.get("status"),
            "detail": ", ".join(trace_report.get("unavailable_checks") or []) or "all injected failures handled",
        },
        {
            "id": "rollback_validation",
            "status": rollback_report.get("status"),
            "detail": rollback_report.get("reason") or rollback_report.get("manifest"),
        },
    ]
    overall = _overall_status(requirements)
    unavailable = [
        item["id"] for item in requirements
        if item.get("status") == "unavailable"
    ]
    pending = [
        item["id"] for item in requirements
        if item.get("status") != "verified" and item.get("status") != "unavailable"
    ]
    return {
        "schema_version": STAGE8_ACCEPTANCE_SCHEMA,
        "generated_at": utc_now(),
        "project_root": str(root),
        "status": overall,
        "ok": not unavailable,
        "release_ready": overall == "verified",
        "scope": "stage8_real_environment_acceptance",
        "summary": {
            "requirement_count": len(requirements),
            "verified_count": sum(item.get("status") == "verified" for item in requirements),
            "pending_count": len(pending),
            "unavailable_count": len(unavailable),
            "pending_requirements": pending,
            "unavailable_requirements": unavailable,
            "report_files": dict(REPORT_FILENAMES),
        },
        "requirements": requirements,
        "reports": reports,
    }


def write_stage8_reports(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, str]:
    """Write the combined report and every component report atomically."""
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    combined = destination / "stage8_acceptance.json"
    _write_json_atomic(combined, report)
    written["stage8_acceptance"] = str(combined)
    reports = report.get("reports") if isinstance(report.get("reports"), Mapping) else {}
    for name, filename in REPORT_FILENAMES.items():
        component = reports.get(name)
        if not isinstance(component, Mapping):
            continue
        path = destination / filename
        _write_json_atomic(path, component)
        written[name] = str(path)
    return written


__all__ = [
    "REPORT_FILENAMES",
    "STAGE8_ACCEPTANCE_SCHEMA",
    "audit_current_release",
    "evaluate_real_pdf",
    "run_evidence_fusion_acceptance",
    "run_http_acceptance",
    "run_live_model_acceptance",
    "run_rollback_validation",
    "run_stage8_acceptance",
    "run_trace_and_fault_acceptance",
    "write_stage8_reports",
]
