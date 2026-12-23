from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import agent.api as api_module
from agent.api import app
from agent.contracts import TaskContext
from agent.job_store import connect, create_job


class ApiErrorHandlingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.database = Path(self.temporary.name) / "jobs.db"
        created = create_job(
            TaskContext(
                user_id="api-reliability",
                session_id="session",
                task_id="task",
                request_id="request",
            ),
            "debug.echo",
            {"value": 1},
            db_path=self.database,
        )
        self.job_id = created["job"]["job_id"]
        self.database_patch = mock.patch.object(
            api_module,
            "JOBS_DB",
            self.database,
        )
        self.database_patch.start()
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self) -> None:
        self.database_patch.stop()
        self.temporary.cleanup()

    def _get_job(self, *, include_result: bool = False):
        return self.client.get(
            f"/v1/jobs/{self.job_id}?include_result={str(include_result).lower()}",
            headers={"X-User-Id": "api-reliability"},
        )

    def test_polling_does_not_decode_malformed_result(self) -> None:
        with connect(self.database) as connection:
            connection.execute(
                "UPDATE jobs SET result_json=? WHERE job_id=?",
                ("{not-json", self.job_id),
            )
            connection.commit()

        response = self._get_job(include_result=False)

        self.assertEqual(response.status_code, 200)
        job = response.json()["job"]
        self.assertTrue(job["result_available"])
        self.assertNotIn("result_json", job)

    def test_corrupt_event_is_marked_without_failing_polling(self) -> None:
        with connect(self.database) as connection:
            connection.execute(
                "UPDATE job_events SET payload_json=? WHERE job_id=?",
                ("{broken", self.job_id),
            )
            connection.commit()

        response = self._get_job()

        self.assertEqual(response.status_code, 200)
        events = response.json()["events"]
        self.assertTrue(events)
        self.assertTrue(events[0]["payload_json"]["data_corrupt"])
        self.assertEqual(events[0]["payload_error"], "invalid_json")

    def test_database_operational_error_returns_retryable_503(self) -> None:
        with mock.patch.object(
            api_module,
            "get_job",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            response = self._get_job()

        self.assertEqual(response.status_code, 503)
        payload = response.json()
        self.assertEqual(payload["detail"], "database_temporarily_unavailable")
        self.assertEqual(payload["error_code"], "database_unavailable")
        self.assertTrue(payload["retryable"])
        self.assertEqual(response.headers["retry-after"], "1")
        self.assertTrue(payload["request_id"])

    def test_unknown_error_does_not_leak_internal_details(self) -> None:
        with mock.patch.object(
            api_module,
            "get_job",
            side_effect=RuntimeError("secret path /private/sensitive"),
        ):
            response = self._get_job()

        self.assertEqual(response.status_code, 500)
        payload = response.json()
        self.assertEqual(payload["detail"], "internal_server_error")
        self.assertEqual(payload["error_code"], "unhandled_exception")
        self.assertFalse(payload["retryable"])
        self.assertNotIn("/private/sensitive", response.text)
        self.assertEqual(
            response.headers["x-request-id"],
            payload["request_id"],
        )

    def test_validation_errors_return_readable_detail_and_structured_errors(self) -> None:
        response = self.client.post(
            "/v1/chat",
            headers={"X-User-Id": "api-reliability"},
            json={"message": {}, "answer_mode": "auto"},
        )

        self.assertEqual(response.status_code, 422)
        payload = response.json()
        self.assertEqual(payload["error_code"], "request_validation_failed")
        self.assertFalse(payload["retryable"])
        self.assertIsInstance(payload["detail"], str)
        self.assertIn("问题内容", payload["detail"])
        self.assertNotIn("[object Object]", payload["detail"])
        self.assertEqual(payload["errors"][0]["loc"], "问题内容")

    def test_chat_accepts_long_pdf_summary_history_for_follow_up(self) -> None:
        response = self.client.post(
            "/v1/chat",
            headers={"X-User-Id": "api-reliability"},
            json={
                "message": "概述电池领域的主要体系、组成部件和常见研究方向。",
                "answer_mode": "auto",
                "conversation": [{
                    "role": "assistant",
                    "content": "长摘要" * 1500,
                }],
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["job"]["operation"], "agent.chat")


if __name__ == "__main__":
    unittest.main()
