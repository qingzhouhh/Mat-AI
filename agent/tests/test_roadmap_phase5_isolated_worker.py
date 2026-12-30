from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/roadmap/phase5/MAT_AI_WORKER_ISOLATED_EXECUTION.json"
REPORT = ROOT / "docs/roadmap/phase5/MAT_AI_WORKER_ISOLATED_EXECUTION_REPORT.md"


def test_isolated_worker_evidence_preserves_live_boundary() -> None:
    payload = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    assert payload["status"] == "isolated_worker_execution_verified"
    assert payload["isolated_worker_execution_verified"] is True
    assert payload["handler_subprocess_executed"] is True
    assert payload["job_state_transition_verified"] is True
    assert payload["result_payload_verified"] is True
    assert payload["event_trail_verified"] is True
    assert payload["storage_isolation"][
        "all_worker_storage_under_temporary_root"
    ] is True
    assert payload["worker_execution_live_verified"] is False
    assert payload["resident_worker_invoked"] is False
    assert payload["production_job_database_targeted"] is False
    assert payload["release_ready"] is False
    assert payload["production_job_database_snapshot"][
        "changed_during_probe"
    ] is False
    assert "isolated_worker_execution_verified=true" in REPORT.read_text(
        encoding="utf-8"
    )
    assert "worker_execution_live_verified=false" in REPORT.read_text(
        encoding="utf-8"
    )


def test_isolated_worker_probe_reproduces_without_touching_live_workers() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_roadmap_phase5_isolated_worker.py",
            "--check-only",
            "--timeout",
            "60",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=75,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["isolated_worker_execution_verified"] is True
    assert payload["worker_execution_live_verified"] is False
    assert payload["evidence"]["event_types"] == [
        "queued",
        "claimed",
        "completed",
    ]
    assert payload["evidence"]["job_status"] == "succeeded"
    assert payload["evidence"]["result_payload_matches"] is True
