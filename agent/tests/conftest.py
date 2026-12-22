from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_shared_service_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep tests from writing synthetic state into runtime stores."""
    # ##20261220 qing.zhou [PROJECT-ONLY] [TEST-ISOLATION]
    monkeypatch.setenv(
        "MATERIAL_AGENT_SERVICE_QUEUE_ROOT",
        str(tmp_path / "service_queues"),
    )
    monkeypatch.setenv(
        "MATERIAL_AGENT_SERVICE_QUEUE_DB",
        str(tmp_path / "service_queue.db"),
    )
    job_db = tmp_path / "agent_jobs.db"
    monkeypatch.setenv("MATERIAL_AGENT_JOB_DB", str(job_db))
    import agent.api as api_module
    import agent.worker as worker_module

    monkeypatch.setattr(api_module, "JOBS_DB", job_db)
    monkeypatch.setattr(worker_module, "DB_PATH", job_db)
