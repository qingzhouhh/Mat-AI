from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from unittest import mock

import pytest

from mcp_servers import eln


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_eln_read_tools_do_not_create_missing_database(tmp_path: Path) -> None:
    database = tmp_path / "missing-parent" / "not-created.db"
    with mock.patch.object(eln, "DB_PATH", database):
        loaded = eln.get_experiment("exp-missing")
        searched = eln.search_experiments(query="", limit=1)

    assert loaded["status"] == "not_found"
    assert loaded["error"] == "database_not_found"
    assert searched["status"] == "not_found"
    assert searched["error"] == "database_not_found"
    assert searched["result"] == {"query": "", "count": 0, "records": []}
    assert not database.exists()
    assert not database.parent.exists()


def test_eln_read_tools_do_not_modify_existing_database(tmp_path: Path) -> None:
    database = tmp_path / "eln.db"
    record = {
        "project_id": "project-readonly",
        "sample_id": "sample-readonly",
        "title": "Read-only ELN probe",
        "formula": "LiFePO4",
        "status": "completed",
        "result": {"capacity_mah_g": 155},
    }
    with mock.patch.object(eln, "DB_PATH", database):
        created = eln.record_experiment(record)
        experiment_id = created["result"]["experiment_id"]
        before_files = sorted(path.name for path in tmp_path.iterdir())
        before_hash = _digest(database)

        loaded = eln.get_experiment(experiment_id)
        searched = eln.search_experiments(query="Read-only", limit=5)

        assert sorted(path.name for path in tmp_path.iterdir()) == before_files
        assert _digest(database) == before_hash

    assert loaded["status"] == "ok"
    assert loaded["result"]["experiment_id"] == experiment_id
    assert loaded["result"]["recipe_json"] == {}
    assert loaded["result"]["result_json"] == {"capacity_mah_g": 155}
    assert searched["status"] == "ok"
    assert searched["result"]["count"] == 1
    assert searched["result"]["records"][0]["experiment_id"] == experiment_id


def test_eln_readonly_connection_rejects_writes(tmp_path: Path) -> None:
    database = tmp_path / "eln.db"
    with mock.patch.object(eln, "DB_PATH", database):
        created = eln.record_experiment({
            "project_id": "project-readonly",
            "sample_id": "sample-readonly",
            "title": "Read-only ELN probe",
        })
        assert created["status"] == "ok"
        with eln._connect_readonly() as connection:
            assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
            with pytest.raises(sqlite3.OperationalError):
                connection.execute(
                    "UPDATE experiments SET title='mutated' WHERE experiment_id=?",
                    (created["result"]["experiment_id"],),
                )
