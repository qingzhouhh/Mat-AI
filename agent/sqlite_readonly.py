"""Strict read-only SQLite access without creating sidecar files at the source."""
from __future__ import annotations

import os
import shutil
import sqlite3
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[1]
_FICLONE = 0x40049409


class ReadOnlyDatabaseUnavailable(RuntimeError):
    """The database cannot be opened without creating or repairing source files."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _file_signature(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


def _copy_private_file(source: Path, target: Path) -> None:
    """Create a private inode without sharing source locks or sidecars."""
    if fcntl is not None and sys.platform == "linux":
        try:
            with source.open("rb") as source_handle, target.open("wb") as target_handle:
                fcntl.ioctl(
                    target_handle.fileno(),
                    _FICLONE,
                    source_handle.fileno(),
                )
            return
        except OSError:
            pass
    shutil.copyfile(source, target)


@contextmanager
def readonly_sqlite_connection(
    path: str | Path,
    *,
    timeout_seconds: float = 5.0,
) -> Iterator[sqlite3.Connection]:
    """Open an existing SQLite database with no writes beside the source file.

    SQLite may create ``-wal``/``-shm`` files when opening a WAL-mode database
    through ``mode=ro``.  It may also update source shared-memory state when
    the database inode is shared through a hardlink.  Build a private inode
    view with a copy-on-write clone when available (or a regular copy otherwise)
    and open only that private view.
    """

    database = Path(path).expanduser()
    if not database.is_file():
        raise ReadOnlyDatabaseUnavailable("database_not_found")
    resolved = database.resolve()

    rollback_journal = Path(str(resolved) + "-journal")
    if rollback_journal.is_file() and rollback_journal.stat().st_size > 0:
        # Recovering a hot rollback journal requires a write.  Fail closed rather
        # than reading a potentially inconsistent snapshot.
        raise ReadOnlyDatabaseUnavailable("database_recovery_required")

    wal = Path(str(resolved) + "-wal")
    candidates: list[Path] = []
    configured = os.environ.get("MATERIAL_AGENT_SQLITE_READONLY_TEMP", "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    runtime_temp = ROOT / "data" / "runtime"
    try:
        same_device_runtime = (
            runtime_temp.is_dir()
            and runtime_temp.stat().st_dev == resolved.stat().st_dev
        )
    except OSError:
        same_device_runtime = False
    if same_device_runtime:
        candidates.append(runtime_temp)
    candidates.append(Path(tempfile.gettempdir()))
    candidates = list(dict.fromkeys(candidates))

    temporary: tempfile.TemporaryDirectory[str] | None = None
    view: Path | None = None
    failure_reason = "readonly_view_unavailable"
    for _attempt_number in range(3):
        for candidate in candidates:
            if not candidate.is_dir():
                continue
            attempt: tempfile.TemporaryDirectory[str] | None = None
            try:
                attempt = tempfile.TemporaryDirectory(
                    prefix="mat-ai-sqlite-readonly-",
                    dir=candidate,
                )
                attempted_view = Path(attempt.name) / "database.sqlite"
                database_before = _file_signature(resolved)
                wal_before = _file_signature(wal)
                _copy_private_file(resolved, attempted_view)
                if wal_before is not None and wal_before[2] > 0:
                    _copy_private_file(wal, Path(str(attempted_view) + "-wal"))
                database_after = _file_signature(resolved)
                wal_after = _file_signature(wal)
                if database_before != database_after or wal_before != wal_after:
                    failure_reason = "database_changed_during_read"
                    continue
                journal_after = _file_signature(rollback_journal)
                if journal_after is not None and journal_after[2] > 0:
                    raise ReadOnlyDatabaseUnavailable(
                        "database_recovery_required"
                    )
                temporary = attempt
                view = attempted_view
                attempt = None
                break
            except OSError:
                failure_reason = "readonly_view_unavailable"
                continue
            finally:
                if attempt is not None:
                    try:
                        attempt.cleanup()
                    except OSError:
                        pass
        if temporary is not None or view is not None:
            break

    if temporary is None or view is None:
        journal_after = _file_signature(rollback_journal)
        if journal_after is not None and journal_after[2] > 0:
            raise ReadOnlyDatabaseUnavailable("database_recovery_required")
        raise ReadOnlyDatabaseUnavailable(failure_reason)

    try:
        connection = sqlite3.connect(
            f"{view.as_uri()}?mode=ro",
            uri=True,
            timeout=max(0.0, float(timeout_seconds)),
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute(
                f"PRAGMA busy_timeout={int(max(0.0, float(timeout_seconds)) * 1000)}"
            )
            connection.execute("PRAGMA query_only=ON")
            yield connection
        finally:
            connection.close()
    finally:
        temporary.cleanup()
