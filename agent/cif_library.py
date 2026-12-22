"""Audited local CIF phase library.

Uploaded CIF files are immutable, content-addressed, deduplicated by SHA-256,
and kept outside the XRD phase catalog until a human approves them. Only
approved files are merged into the default local XRD phase resolver.
"""
# ##20261215 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
# Official MatCurvs has no CIF governance workflow. This module adds local
# provenance, human review and approved-only XRD phase use.
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from agent.review_store import decide_review, register_review


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIBRARY_ROOT = ROOT / "data" / "cif_library"
_LOCK = threading.RLock()
_MAX_CIF_BYTES = 5 * 1024 * 1024
VALID_STATUSES = {"pending_review", "approved", "rejected"}


class CIFLibraryError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _library_root(value: str | Path | None = None) -> Path:
    configured = value or os.environ.get("MATERIAL_AGENT_CIF_LIBRARY_ROOT")
    return Path(configured).resolve() if configured else DEFAULT_LIBRARY_ROOT


def active_library_root() -> Path:
    """Resolve the current CIF library root (environment override aware)."""
    return _library_root()


def _paths(root: Path) -> tuple[Path, Path, Path]:
    return root / "library.json", root / "uploads", root / "approved"


def _empty_registry() -> dict[str, Any]:
    return {
        "schema_version": "materials-agent/cif-library/v1",
        "updated_at": _now(),
        "phases": [],
    }


def _load_registry(root: Path) -> dict[str, Any]:
    library_file, _, _ = _paths(root)
    if not library_file.is_file():
        return _empty_registry()
    try:
        payload = json.loads(library_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CIFLibraryError("cif_registry_corrupt", "CIF 物相库索引损坏") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("phases"), list):
        raise CIFLibraryError("cif_registry_corrupt", "CIF 物相库索引格式错误")
    return payload


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_bytes(data)
    os.replace(temporary, path)


def _save_registry(root: Path, payload: dict[str, Any]) -> None:
    library_file, _, _ = _paths(root)
    payload["updated_at"] = _now()
    _atomic_write(
        library_file,
        json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_structure(content: bytes) -> dict[str, Any]:
    if len(content) > int(
        os.environ.get("MATERIAL_AGENT_MAX_CIF_BYTES", str(_MAX_CIF_BYTES))
    ):
        raise CIFLibraryError("cif_too_large", "CIF 文件超过允许大小")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CIFLibraryError("cif_encoding_invalid", "CIF 必须是 UTF-8 文本") from exc
    if "data_" not in text.lower() and "_cell_length_a" not in text.lower():
        raise CIFLibraryError("cif_content_invalid", "文件内容不像 CIF")
    try:
        structure = Structure.from_str(text, fmt="cif")
    except Exception as exc:
        raise CIFLibraryError(
            "cif_parse_failed",
            f"pymatgen 无法解析 CIF：{type(exc).__name__}",
        ) from exc
    formula_reduced = structure.composition.reduced_formula
    formula_full = structure.composition.formula
    space_group = None
    space_group_number = None
    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
        space_group = analyzer.get_space_group_symbol()
        space_group_number = int(analyzer.get_space_group_number())
    except Exception:
        pass
    lattice = structure.lattice
    return {
        "formula": formula_reduced,
        "formula_full": formula_full,
        "reduced_formula": formula_reduced,
        "space_group": (
            f"{space_group} ({space_group_number})"
            if space_group and space_group_number
            else space_group
        ),
        "space_group_symbol": space_group,
        "space_group_number": space_group_number,
        "lattice": {
            "a_A": round(float(lattice.a), 6),
            "b_A": round(float(lattice.b), 6),
            "c_A": round(float(lattice.c), 6),
            "alpha_deg": round(float(lattice.alpha), 6),
            "beta_deg": round(float(lattice.beta), 6),
            "gamma_deg": round(float(lattice.gamma), 6),
            "volume_A3": round(float(lattice.volume), 6),
        },
        "density_g_cm3": round(float(structure.density), 6),
        "nsites": int(len(structure)),
        "elements": sorted(str(element) for element in structure.composition.elements),
    }


def _public_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        key: entry.get(key)
        for key in (
            "phase_id",
            "formula",
            "phase",
            "aliases",
            "status",
            "available",
            "source",
            "source_id",
            "source_url",
            "license",
            "original_filename",
            "sha256",
            "uploaded_by",
            "uploaded_at",
            "review_id",
            "reviewed_at",
            "reviewed_by",
            "review_notes",
            "space_group",
            "lattice",
            "density_g_cm3",
            "nsites",
            "elements",
            "notes",
        )
        if key in entry
    }


def _find_entry(payload: dict[str, Any], phase_id: str) -> dict[str, Any] | None:
    return next(
        (
            entry for entry in payload.get("phases", [])
            if str(entry.get("phase_id")) == str(phase_id)
        ),
        None,
    )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest_cif_bytes(
    content: bytes,
    *,
    original_filename: str,
    user_id: str,
    source: str | None = None,
    source_id: str | None = None,
    source_url: str | None = None,
    license: str | None = None,
    phase_name: str | None = None,
    notes: str | None = None,
    register_review_record: bool = True,
    library_root: str | Path | None = None,
) -> dict[str, Any]:
    """Store one immutable CIF and queue it for human approval."""
    suffix = Path(original_filename or "").suffix.lower()
    if suffix != ".cif":
        raise CIFLibraryError("cif_extension_required", "只接受 .cif 文件")
    if not content:
        raise CIFLibraryError("cif_empty", "CIF 文件为空")
    root = _library_root(library_root)
    digest = _sha256(content)
    metadata = _parse_structure(content)
    with _LOCK:
        payload = _load_registry(root)
        existing = next(
            (
                entry for entry in payload.get("phases", [])
                if str(entry.get("sha256")) == digest
            ),
            None,
        )
        if existing is not None:
            return {
                "status": "ok",
                "deduplicated": True,
                "cif": _public_entry(existing),
                "review_required": existing.get("status") != "approved",
            }
        safe_formula = re.sub(r"[^A-Za-z0-9]+", "", metadata["formula"])[:24] or "phase"
        phase_id = f"cif-{safe_formula.lower()}-{digest[:12]}"
        _, uploads_dir, _ = _paths(root)
        upload_path = uploads_dir / f"{digest}.cif"
        _atomic_write(upload_path, content)
        now = _now()
        entry = {
            "phase_id": phase_id,
            "formula": metadata["formula"],
            "formula_full": metadata["formula_full"],
            "phase": str(phase_name or f"{metadata['formula']}-uploaded-{digest[:8]}").strip(),
            "aliases": [phase_id],
            "status": "pending_review",
            "available": False,
            "cif_root": "cif_library",
            "cif_file": f"uploads/{digest}.cif",
            "sha256": digest,
            "source": str(source or "user-upload"),
            "source_id": source_id,
            "source_url": source_url,
            "license": str(license or "unspecified"),
            "original_filename": str(original_filename)[:255],
            "uploaded_by": str(user_id),
            "uploaded_at": now,
            "review_id": None,
            "reviewed_at": None,
            "reviewed_by": None,
            "review_notes": None,
            **{key: metadata[key] for key in (
                "space_group",
                "lattice",
                "density_g_cm3",
                "nsites",
                "elements",
            )},
            "notes": str(notes or "")[:2000] or None,
        }
        if register_review_record:
            review = register_review(
                user_id=str(user_id),
                job_id="cif-library",
                operation="cif.upload",
                item_key=phase_id,
                scope="cif_phase",
                display_name=f"{metadata['formula']} · {original_filename}",
                source="cif_library",
                reasons=["human_approval_required_before_xrd_use"],
                caveat="上传 CIF 默认不可用于 XRD 预测；审核通过后才进入本地物相库",
                payload={
                    "phase_id": phase_id,
                    "formula": metadata["formula"],
                    "sha256": digest,
                    "source": entry["source"],
                    "license": entry["license"],
                },
            )
            entry["review_id"] = review.get("review_id")
        payload.setdefault("phases", []).append(entry)
        _save_registry(root, payload)
        return {
            "status": "ok",
            "deduplicated": False,
            "cif": _public_entry(entry),
            "review_required": True,
        }


def get_cif_phase(
    phase_id: str,
    *,
    library_root: str | Path | None = None,
) -> dict[str, Any] | None:
    root = _library_root(library_root)
    with _LOCK:
        entry = _find_entry(_load_registry(root), phase_id)
        return _public_entry(entry) if entry is not None else None


def list_cif_phases(
    *,
    status: str | None = None,
    library_root: str | Path | None = None,
) -> dict[str, Any]:
    normalized = str(status or "").strip().lower() or None
    if normalized is not None and normalized not in VALID_STATUSES:
        raise CIFLibraryError(
            "invalid_cif_status",
            "status 只能是 pending_review、approved 或 rejected",
        )
    root = _library_root(library_root)
    with _LOCK:
        payload = _load_registry(root)
        entries = [
            _public_entry(entry)
            for entry in payload.get("phases", [])
            if normalized is None or entry.get("status") == normalized
        ]
    return {
        "schema_version": "materials-agent/cif-library/v1",
        "count": len(entries),
        "items": entries,
        "sources": public_source_status(),
    }


def review_cif_phase(
    phase_id: str,
    *,
    decision: str,
    reviewer: str,
    notes: str = "",
    corrections: dict[str, Any] | None = None,
    user_id: str | None = None,
    is_admin: bool = False,
    sync_review_record: bool = True,
    library_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Approve/reject/request changes without mutating the original upload."""
    normalized = str(decision or "").strip().lower()
    if normalized not in {"accept", "reject", "request_changes"}:
        raise CIFLibraryError(
            "invalid_review_decision",
            "decision 必须是 accept、reject 或 request_changes",
        )
    root = _library_root(library_root)
    with _LOCK:
        payload = _load_registry(root)
        entry = _find_entry(payload, phase_id)
        if entry is None:
            return None
        if user_id and not is_admin and str(entry.get("uploaded_by")) != str(user_id):
            return None
        _, uploads_dir, approved_dir = _paths(root)
        now = _now()
        if normalized == "accept":
            upload_path = uploads_dir / f"{entry['sha256']}.cif"
            if not upload_path.is_file():
                raise CIFLibraryError("cif_upload_missing", "待审核的原始 CIF 不存在")
            if _file_sha256(upload_path) != str(entry.get("sha256")):
                raise CIFLibraryError("cif_checksum_mismatch", "原始 CIF 校验失败")
            approved_path = approved_dir / f"{phase_id}.cif"
            _atomic_write(approved_path, upload_path.read_bytes())
            entry.update({
                "status": "approved",
                "available": True,
                "cif_file": f"approved/{phase_id}.cif",
                "reviewed_at": now,
                "reviewed_by": str(reviewer or user_id or "local-user"),
                "review_notes": str(notes or "")[:2000] or None,
                "corrections": corrections or {},
            })
        elif normalized == "reject":
            entry.update({
                "status": "rejected",
                "available": False,
                "reviewed_at": now,
                "reviewed_by": str(reviewer or user_id or "local-user"),
                "review_notes": str(notes or "")[:2000] or None,
                "corrections": corrections or {},
            })
        else:
            entry.update({
                "status": "pending_review",
                "available": False,
                "review_notes": str(notes or "")[:2000] or None,
                "corrections": corrections or {},
            })
        _save_registry(root, payload)
        if sync_review_record and entry.get("review_id"):
            decide_review(
                str(entry["review_id"]),
                decision=normalized,
                reviewer=str(reviewer or user_id or "local-user"),
                notes=str(notes or ""),
                corrections=corrections or {},
                user_id=user_id,
                is_admin=is_admin,
            )
        return _public_entry(entry)


def sync_cif_decision_from_review(
    review: dict[str, Any],
    *,
    decision: str,
    reviewer: str,
    notes: str = "",
    corrections: dict[str, Any] | None = None,
    user_id: str | None = None,
    is_admin: bool = False,
    library_root: str | Path | None = None,
) -> dict[str, Any] | None:
    """Propagate the generic review endpoint decision to the CIF registry."""
    if review.get("scope") != "cif_phase":
        return None
    phase_id = (review.get("payload") or {}).get("phase_id")
    if not phase_id:
        return None
    return review_cif_phase(
        str(phase_id),
        decision=decision,
        reviewer=reviewer,
        notes=notes,
        corrections=corrections,
        user_id=user_id,
        is_admin=is_admin,
        sync_review_record=False,
        library_root=library_root,
    )


def approved_library_entries(
    *,
    library_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return only approved CIF entries that are safe to merge into XRD."""
    root = _library_root(library_root)
    _, _, approved_dir = _paths(root)
    with _LOCK:
        entries = _load_registry(root).get("phases", [])
        approved = []
        for entry in entries:
            if entry.get("status") != "approved" or not entry.get("available"):
                continue
            path = approved_dir / f"{entry['phase_id']}.cif"
            if not path.is_file():
                continue
            approved.append({
                "id": entry["phase_id"],
                "phase_id": entry["phase_id"],
                "formula": entry["formula"],
                "phase": entry["phase"],
                "aliases": list(dict.fromkeys([
                    *(entry.get("aliases") or []),
                    entry.get("phase") or "",
                    entry["phase_id"],
                ])),
                "available": True,
                "cif_root": "cif_library",
                "cif_file": f"approved/{entry['phase_id']}.cif",
                "sha256": entry.get("sha256"),
                "source": entry.get("source") or "local-cif-upload",
                "source_id": entry.get("source_id") or entry["phase_id"],
                "structure_type": "uploaded_reviewed_cif",
                "conditions": None,
                "space_group": entry.get("space_group"),
                "license": entry.get("license"),
                "source_url": entry.get("source_url"),
                "review_status": "approved",
            })
        return approved


def public_source_status() -> dict[str, Any]:
    """Describe free/offline and paid/optional phase sources honestly."""
    return {
        "default": "local_cif_library",
        "network_used_by_default": False,
        "sources": [
            {
                "id": "cod",
                "mode": "offline_download",
                "api_key_required": False,
                "note": "Crystallography Open Database；逐条核对记录许可证并离线导入",
            },
            {
                "id": "aflow",
                "mode": "public_api_or_offline",
                "api_key_required": False,
                "note": "AFLOW 公开 REST / 数据集；需保留 source_id 与引用",
            },
            {
                "id": "oqmd",
                "mode": "offline_dataset",
                "api_key_required": False,
                "note": "OQMD 公开数据下载；计算结构不等于实验 CIF",
            },
            {
                "id": "jarvis_dft",
                "mode": "offline_dataset",
                "api_key_required": False,
                "note": "JARVIS-DFT 公开数据集；需标注 DFT 来源",
            },
            {
                "id": "materials_project",
                "mode": "optional_api",
                "api_key_required": True,
                "note": "需 API key 和 mp-api；仅用户显式选择时联网，不作为免费默认源",
            },
            {
                "id": "icsd",
                "mode": "subscription_not_included",
                "api_key_required": True,
                "note": "订阅商业数据库，本项目不内置、不绕过授权",
            },
        ],
    }
