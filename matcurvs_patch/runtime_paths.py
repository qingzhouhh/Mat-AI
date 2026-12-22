"""Resolve optional external MatCurvs/MatDeplot checkouts safely.

The Agent repository can run with either a bundled/external MatCurvs checkout
or its built-in lightweight engines.  Import-time path probes must never make
an otherwise valid checkout fail just because a local absolute path is
unreadable (for example on a clean CI runner).
"""
from __future__ import annotations

import os
import sys
from collections.abc import Iterable
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_MATCURVS_ROOT = Path(
    os.environ.get("MATCURVS_LEGACY_ROOT", str(PROJECT_ROOT.parent / "matcurvs"))
)


def _as_path(value: str | os.PathLike[str] | None) -> Path | None:
    if value is None:
        return None
    text = os.fspath(value).strip()
    if not text:
        return None
    try:
        return Path(text).expanduser()
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def _is_readable_directory(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.is_dir() and os.access(path, os.R_OK | os.X_OK)
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def _dedupe(paths: Iterable[Path | None]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        if path is None:
            continue
        key = os.fspath(path)
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def _source_candidates(repo_dir: str | os.PathLike[str] | None = None) -> list[Path]:
    candidates: list[Path | None] = []
    explicit = _as_path(repo_dir)
    if explicit is not None:
        candidates.extend((explicit / "src", explicit))

    for env_name in ("MATCURVS_SRC", "MATDEPLOT_SRC"):
        direct = _as_path(os.environ.get(env_name))
        if direct is not None:
            candidates.append(direct)

    for env_name in ("MATCURVS_REPO_DIR", "MATCURVS_ROOT", "MATCURVS_REPO"):
        root = _as_path(os.environ.get(env_name))
        if root is not None:
            candidates.extend((root / "src", root))

    for root in (
        PROJECT_ROOT / "matcurvs_repo",
        PROJECT_ROOT.parent / "matcurvs",
        LEGACY_MATCURVS_ROOT,
    ):
        candidates.extend((root / "src", root))

    return _dedupe(candidates)


def resolve_matcurvs_source(
    repo_dir: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Return the first readable MatCurvs/MatDeplot source directory."""
    for candidate in _source_candidates(repo_dir):
        if _is_readable_directory(candidate):
            return candidate
    return None


def ensure_matcurvs_import_path(
    repo_dir: str | os.PathLike[str] | None = None,
    *,
    include_root: bool = False,
) -> Path | None:
    """Add an available MatCurvs source directory to ``sys.path`` safely.

    Returns ``None`` when no external checkout is available.  This is an
    expected state for lightweight deployments and must not raise merely
    because a candidate path exists under an inaccessible parent directory.
    """
    source = resolve_matcurvs_source(repo_dir)
    if source is None:
        return None
    paths = [source]
    if include_root:
        paths.append(source.parent)
    for path in reversed(paths):
        text = os.fspath(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    return source
