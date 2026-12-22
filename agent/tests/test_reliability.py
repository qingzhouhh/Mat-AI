from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import agent.worker as worker
from agent.contracts import ArtifactEnvelope
from agent.contracts import TaskContext
from agent.core import MaterialsAgent
from agent.errors import AgentError
from agent.job_store import (
    JobPolicy,
    connect,
    claim_next_job,
    create_job,
    get_job,
    get_job_policy,
    get_stale_after_seconds,
    get_total_deadline_seconds,
    requeue_stale_jobs,
    request_cancel,
)
from agent.security import RateLimitExceeded, RateLimiter


class ReliabilityTests(unittest.TestCase):
    def test_model_connect_error_is_normalized_without_raw_transport_detail(
        self,
    ) -> None:
        class ConnectError(OSError):
            pass

        class BrokenClient:
            def __init__(self) -> None:
                self.calls = 0

            def chat(self, messages, **kwargs):
                self.calls += 1
                raise ConnectError("[Errno 111] Connection refused")

        agent = object.__new__(MaterialsAgent)
        agent.client = BrokenClient()
        agent.max_tries = 2
        agent.retry_backoff_sec = 0
        agent._retry_sleep = lambda *args, **kwargs: None

        with self.assertRaises(AgentError) as raised:
            agent._chat_with_retry([])

        error = raised.exception
        self.assertEqual(agent.client.calls, 2)
        self.assertEqual(error.code, "model_unavailable")
        self.assertEqual(error.error_class, "model_unavailable")
        self.assertTrue(error.retryable)
        self.assertIn("模型服务连接失败或暂不可用", error.detail)
        self.assertNotIn("ConnectError", error.detail)
        self.assertNotIn("Connection refused", error.detail)
        self.assertNotIn("Errno 111", error.detail)

    def test_numeric_verifier_tolerates_confidence_formatting(self) -> None:
        agent = object.__new__(MaterialsAgent)
        result = agent._verify(
            "可靠性分数：0.80，x 轴标定 0.93",
            [{"result": {"confidence": 0.8, "x_confidence": 0.9255}}],
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["unsupported_numbers"], [])

    def test_numeric_verifier_accepts_counts_derived_from_evidence_lists(self) -> None:
        agent = object.__new__(MaterialsAgent)
        result = agent._verify(
            "curve_1 检测到 3 个吸收带",
            [{"result": {"peaks": [{"x": 1}, {"x": 2}, {"x": 3}]}}],
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["unsupported_numbers"], [])

    def test_numeric_verifier_accepts_ratio_rendered_as_percentage(self) -> None:
        agent = object.__new__(MaterialsAgent)
        result = agent._verify(
            "可见x覆盖≈31.7%",
            [{"result": {"x_coverage_ratio": 0.3168}}],
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["unsupported_numbers"], [])

    def test_measurement_formatter_preserves_nearby_large_coordinates(self) -> None:
        self.assertEqual(
            MaterialsAgent._format_measurement_number(20038.2),
            "20038.2",
        )
        self.assertEqual(
            MaterialsAgent._format_measurement_number(20038.24),
            "20038.2",
        )
        self.assertNotEqual(
            MaterialsAgent._format_measurement_number(20038.2),
            MaterialsAgent._format_measurement_number(20038.8),
        )

    def test_attempt_and_running_cancel_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "jobs.db"
            context = TaskContext(
                user_id="audit",
                session_id="session",
                task_id="task",
                request_id="request",
            )
            created = create_job(
                context,
                "debug.echo",
                {"value": 1},
                db_path=database,
            )
            claimed = claim_next_job(db_path=database)
            self.assertEqual(claimed["attempt_count"], 1)
            self.assertTrue(claimed["heartbeat_at"])
            requested = request_cancel(
                created["job"]["job_id"],
                db_path=database,
            )
            self.assertEqual(requested["status"], "running")
            self.assertTrue(requested["cancel_requested"])
            self.assertTrue(
                get_job(created["job"]["job_id"], db_path=database)[
                    "cancel_requested"
                ]
            )

    def test_deterministic_tool_error_is_not_retried(self) -> None:
        agent = object.__new__(MaterialsAgent)
        agent.max_tries = 3
        agent.retry_backoff_sec = 0
        calls = []

        def deterministic_error(**kwargs):
            calls.append(kwargs)
            return {
                "status": "error",
                "result": {"error": "image_not_found"},
            }

        agent.tools = {"bad": deterministic_error}
        result = agent._call_tool("bad")
        self.assertEqual(result["outcome_class"], "recognition_failure")
        self.assertFalse(result["error"]["retryable"])
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(len(calls), 1)

    def test_total_deadline_and_per_operation_stale_policy(self) -> None:
        explicit = JobPolicy(
            180,
            total_deadline_seconds=400,
            stale_after_seconds=120,
        )
        self.assertEqual(get_total_deadline_seconds(explicit), 400)
        derived = JobPolicy(15, 2, 3)
        self.assertEqual(get_total_deadline_seconds(derived), 33)
        self.assertEqual(
            get_stale_after_seconds("pdf.document.figures"),
            300,
        )
        self.assertEqual(
            get_stale_after_seconds("document.extract"),
            120,
        )
        self.assertEqual(
            get_stale_after_seconds("document.extract", override=7),
            7,
        )

    def test_retry_is_scheduled_without_blocking_or_exceeding_max(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "jobs.db"
            context = TaskContext("audit", "session", "task", "retry")
            created = create_job(
                context,
                "debug.transient",
                {"fail_attempts": 99},
                db_path=database,
            )
            claimed = claim_next_job(db_path=database)
            with mock.patch.object(worker, "DB_PATH", database):
                queued = worker._fail_or_retry(
                    claimed,
                    get_job_policy("debug.transient"),
                    {
                        "error_code": "model_unavailable",
                        "error_class": "model_unavailable",
                        "retryable": True,
                        "error_detail": "temporary",
                    },
                )
            self.assertEqual(queued["status"], "queued")
            self.assertTrue(queued["retry_at"])
            self.assertIsNone(claim_next_job(db_path=database))

            with connect(database) as connection:
                connection.execute(
                    "UPDATE jobs SET retry_at=NULL WHERE job_id=?",
                    (created["job"]["job_id"],),
                )
                connection.commit()
            second = claim_next_job(db_path=database)
            self.assertEqual(second["attempt_count"], 2)
            with connect(database) as connection:
                connection.execute(
                    """
                    UPDATE jobs SET attempt_count=3, max_attempts=3
                    WHERE job_id=?
                    """,
                    (created["job"]["job_id"],),
                )
                connection.commit()
            second = get_job(
                created["job"]["job_id"],
                db_path=database,
            )
            with mock.patch.object(worker, "DB_PATH", database):
                failed = worker._fail_or_retry(
                    second,
                    get_job_policy("debug.transient"),
                    {
                        "error_code": "model_unavailable",
                        "error_class": "model_unavailable",
                        "retryable": True,
                        "error_detail": "still unavailable",
                    },
                )
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["attempt_count"], 3)
            self.assertEqual(failed["max_attempts"], 3)

    def test_stale_final_attempt_fails_instead_of_requeue(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "jobs.db"
            context = TaskContext("audit", "session", "task", "stale")
            created = create_job(
                context,
                "debug.echo",
                {"value": 1},
                db_path=database,
            )
            claim_next_job(db_path=database)
            old = (
                datetime.now(timezone.utc) - timedelta(minutes=5)
            ).isoformat()
            with connect(database) as connection:
                connection.execute(
                    "UPDATE jobs SET updated_at=? WHERE job_id=?",
                    (old, created["job"]["job_id"]),
                )
                connection.commit()
            self.assertEqual(
                requeue_stale_jobs(
                    stale_after_seconds=1,
                    db_path=database,
                ),
                0,
            )
            failed = get_job(
                created["job"]["job_id"],
                db_path=database,
            )
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(
                failed["error_code"],
                "stale_attempts_exhausted",
            )

    def test_expired_total_deadline_skips_handler(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "jobs.db"
            context = TaskContext("audit", "session", "task", "deadline")
            created = create_job(
                context,
                "debug.echo",
                {"value": 1},
                db_path=database,
            )
            claimed = claim_next_job(db_path=database)
            old = (
                datetime.now(timezone.utc) - timedelta(hours=1)
            ).isoformat()
            with connect(database) as connection:
                connection.execute(
                    "UPDATE jobs SET started_at=? WHERE job_id=?",
                    (old, created["job"]["job_id"]),
                )
                connection.commit()
            claimed["started_at"] = old
            with mock.patch.object(worker, "DB_PATH", database):
                result = worker.execute_job(claimed)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(
                result["error_code"],
                "total_deadline_exceeded",
            )

    def test_rate_limiter(self) -> None:
        limiter = RateLimiter()
        limiter.check("user", 1, now=1.0)
        with self.assertRaises(RateLimitExceeded):
            limiter.check("user", 1, now=2.0)

    def test_artifact_identity_is_task_scoped(self) -> None:
        path = Path(__file__).resolve()
        first = ArtifactEnvelope.from_file(
            path,
            artifact_type="test",
            producer="test",
            context=TaskContext("alice", "s1", "t1"),
        ).to_dict()
        second = ArtifactEnvelope.from_file(
            path,
            artifact_type="test",
            producer="test",
            context=TaskContext("bob", "s2", "t2"),
        ).to_dict()
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertNotEqual(first["artifact_id"], second["artifact_id"])


if __name__ == "__main__":
    unittest.main()
