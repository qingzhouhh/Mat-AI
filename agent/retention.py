"""Safe, deterministic retention planning for reproducible cache outputs.

##20261220 qing.zhou [PROJECT-ONLY] [STORAGE]
The default action is always plan/dry-run.  Registered artifacts, jobs,
reviews, uploads, documents, ELN data and training checkpoints are outside the
default scope.  Callers must explicitly select cache families and age limits.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
MIN_AGE_DAYS = 7
PROTECTED_ROOTS = {
    (ROOT / "data" / "artifacts").resolve(),
    (ROOT / "data" / "jobs").resolve(),
    (ROOT / "data" / "reviews").resolve(),
    (ROOT / "data" / "uploads").resolve(),
    (ROOT / "data" / "documents").resolve(),
    (ROOT / "data" / "papers").resolve(),
    (ROOT / "data" / "eln").resolve(),
    (ROOT / "training_runs").resolve(),
}

_CACHE_ROOTS = {
    "matcurvs_outputs": ROOT / "data" / "matcurvs_outputs",
    "pseudo_labels": ROOT / "data" / "pseudo_labels",
    "artifacts": ROOT / "data" / "artifacts",
}


@dataclass(frozen=True)
class RetentionPolicy:
    matcurvs_output_days: int | None = None
    pseudo_label_days: int | None = None
    artifact_days: int | None = None
    max_delete_bytes: int = 8 * 1024 ** 3
    allow_artifact_delete: bool = False


def policy_from_environment() -> dict[str, Any]:
    def read(name: str, default: int = 0) -> int:
        try:
            return max(0, int(os.environ.get(name, default)))
        except (TypeError, ValueError):
            return default
    return {
        "schema_version": "materials-agent/retention-policy/v1",
        "dry_run_default": True,
        "minimum_age_days": MIN_AGE_DAYS,
        "matcurvs_outputs_days": read("MATERIAL_AGENT_MATCURVS_OUTPUT_RETENTION_DAYS", 0),
        "pseudo_labels_days": read("MATERIAL_AGENT_PSEUDO_LABEL_RETENTION_DAYS", 0),
        "artifacts_days": read("MATERIAL_AGENT_ARTIFACT_RETENTION_DAYS", 0),
        "artifact_delete_requires_explicit_flag": True,
        "protected": ["jobs", "reviews", "uploads", "documents", "papers", "eln", "training_runs"],
        "default_roots": {
            name: str(path) for name, path in _CACHE_ROOTS.items()
        },
    }


def _validate_root(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"retention root escapes project: {resolved}") from exc
    if resolved in PROTECTED_ROOTS:
        raise ValueError(f"protected root cannot be cleaned by cache retention: {resolved}")
    return resolved


def _file_age_days(path: Path, now: datetime) -> float:
    return (now - datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)).total_seconds() / 86400.0


def plan_file_cleanup(
    root: str | Path,
    *,
    older_than_days: int,
    now: datetime | None = None,
    max_delete_bytes: int | None = None,
) -> dict[str, Any]:
    """List old regular files under one whitelisted cache root.

    Symlinks are never followed or deleted.  Files are selected oldest first so
    a byte cap is deterministic.  Empty directories are reported separately and
    are only removed by the caller after all files are deleted.
    """
    resolved = _validate_root(Path(root))
    if older_than_days < MIN_AGE_DAYS:
        raise ValueError(f"older_than_days must be >= {MIN_AGE_DAYS}")
    current = now or datetime.now(timezone.utc)
    cutoff = current - timedelta(days=int(older_than_days))
    root_prefix = str(resolved) + os.sep
    candidates: list[tuple[float, int, Path]] = []
    total_bytes = 0
    if resolved.is_dir():
        for path in resolved.rglob("*"):
            if path.is_symlink():
                continue
            if not str(path).startswith(root_prefix):
                continue
            if not path.is_file():
                continue
            stat = path.stat()
            modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
            if modified >= cutoff:
                continue
            candidates.append((stat.st_mtime, stat.st_size, path))
    candidates.sort(key=lambda item: (item[0], str(item[2])))
    selected: list[dict[str, Any]] = []
    skipped_by_cap = 0
    for modified_epoch, size, path in candidates:
        if max_delete_bytes is not None and total_bytes + size > max(0, max_delete_bytes):
            skipped_by_cap += 1
            continue
        total_bytes += size
        selected.append({
            "path": str(path),
            "bytes": size,
            "age_days": round(_file_age_days(path, current), 3),
            "mtime": datetime.fromtimestamp(modified_epoch, tz=timezone.utc).isoformat(),
        })
    return {
        "root": str(resolved),
        "older_than_days": int(older_than_days),
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "selected_bytes": total_bytes,
        "skipped_by_cap": skipped_by_cap,
        "files": selected,
    }


def remove_selected_files(plan: dict[str, Any], *, root: str | Path) -> dict[str, Any]:
    """Remove only files from a previously produced plan, then empty dirs."""
    resolved = _validate_root(Path(root))
    expected_prefix = str(resolved) + os.sep
    removed = 0
    freed = 0
    errors: list[dict[str, str]] = []
    touched_dirs: set[Path] = set()
    for item in plan.get("files") or []:
        candidate = Path(str(item.get("path") or ""))
        try:
            if not str(candidate).startswith(expected_prefix) or candidate.is_symlink():
                raise ValueError("path_not_in_plan_root")
            if candidate.is_file():
                size = candidate.stat().st_size
                candidate.unlink()
                removed += 1
                freed += size
                touched_dirs.update(parent for parent in candidate.parents if str(parent).startswith(str(resolved)))
        except Exception as exc:
            errors.append({"path": str(candidate), "error": type(exc).__name__})
    removed_dirs = 0
    for directory in sorted(touched_dirs, key=lambda path: len(path.parts), reverse=True):
        try:
            if directory == resolved or not directory.is_dir():
                continue
            directory.rmdir()
            removed_dirs += 1
        except OSError:
            continue
    return {
        "removed_files": removed,
        "freed_bytes": freed,
        "removed_empty_dirs": removed_dirs,
        "errors": errors,
    }
