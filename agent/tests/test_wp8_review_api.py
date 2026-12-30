from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

import agent.api as api_module
from agent.api import app
from agent.review_revision import materialize_review_corrections
from agent.review_store import register_review


def _public_auth(monkeypatch) -> None:
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "public")
    monkeypatch.setenv(
        "MATERIAL_AGENT_API_KEYS_JSON",
        json.dumps({
            "alice-token": {"user_id": "alice", "role": "user"},
            "bob-token": {"user_id": "bob", "role": "user"},
            "admin-token": {"user_id": "root-admin", "role": "admin"},
        }),
    )


def _snapshot_tree(root: Path) -> dict[str, str]:
    output: dict[str, str] = {}
    if not root.is_dir():
        return output
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        output[str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return output


def _setup_project(tmp_path: Path, monkeypatch) -> dict:
    project = tmp_path / "project"
    uploads = project / "data" / "uploads"
    uploads.mkdir(parents=True)
    artifacts = project / "data" / "artifacts"
    review_db = project / "data" / "reviews" / "reviews.db"
    parent = uploads / "result.json"
    parent.write_text(json.dumps({
        "status": "degraded",
        "curves": [{"pixel_points": [[0, 1], [2, 3]]}],
        "calibration": {"coordinate_space": "pixel"},
        "semantic_context": {"technique": "XRD"},
        "peak_analysis": [],
    }), encoding="utf-8")

    review = register_review(
        user_id="alice",
        job_id="job-alice",
        operation="curve.extract",
        item_key="curve-main",
        display_name="Curve review",
        result_file=str(parent),
        reasons=["axis_needs_review"],
        caveat="Uncertain axis from /root/private/cache.bin",
        payload={
            "api_key": "review-secret-value-123456",
            "attachment_path": "/root/private/upload.png",
            "retained": "visible",
        },
        db_path=review_db,
    )
    bob_review = register_review(
        user_id="bob",
        job_id="job-bob",
        operation="curve.extract",
        item_key="curve-bob",
        display_name="Bob review",
        db_path=review_db,
    )
    revision = materialize_review_corrections(
        review,
        {"family": "XRD"},
        reviewer="alice",
        root=project,
    )

    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_DB", review_db)
    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_ROOT", project)
    monkeypatch.setattr(api_module, "WORKBENCH_ARTIFACT_ROOT", artifacts)
    return {
        "project": project,
        "artifacts": artifacts,
        "review_db": review_db,
        "review": review,
        "bob_review": bob_review,
        "revision": revision,
        "parent": parent,
    }


def test_review_gets_are_readonly_and_return_immutable_revisions(
    tmp_path: Path,
    monkeypatch,
) -> None:
    values = _setup_project(tmp_path, monkeypatch)
    _public_auth(monkeypatch)
    client = TestClient(app, raise_server_exceptions=False)
    before = _snapshot_tree(values["project"])

    listed = client.get(
        "/v1/reviews",
        headers={"Authorization": "Bearer alice-token"},
    )
    assert listed.status_code == 200, listed.text
    payload = listed.json()
    assert payload["count"] == 1
    item = payload["items"][0]
    assert item["review_id"] == values["review"]["review_id"]
    assert item["result_file"] == "<path:result.json>"
    assert "api_key" in item["payload"]
    assert item["payload"]["api_key"] == "[REDACTED]"
    assert item["payload"]["attachment_path"] == "<path:upload.png>"
    assert "review-secret-value-123456" not in listed.text
    assert "/root/private" not in listed.text

    detail = client.get(
        f"/v1/reviews/{values['review']['review_id']}",
        headers={"Authorization": "Bearer alice-token"},
    )
    assert detail.status_code == 200, detail.text
    detail_payload = detail.json()
    assert detail_payload["review"]["review_id"] == values["review"]["review_id"]
    assert detail_payload["revision_scan"] == {"status": "ok", "corrupt": 0}
    assert len(detail_payload["revisions"]) == 1
    revision = detail_payload["revisions"][0]
    assert revision["revision_id"] == values["revision"]["revision_id"]
    assert revision["availability"] == "available"
    assert revision["corrected_by"] == "alice"
    assert revision["download_url"].endswith("/download")
    assert revision["source"] == "human_review"
    assert "/root/" not in detail.text

    revisions = client.get(
        f"/v1/reviews/{values['review']['review_id']}/revisions",
        headers={"Authorization": "Bearer alice-token"},
    )
    assert revisions.status_code == 200
    assert revisions.json()["revisions"][0]["revision_id"] == values["revision"]["revision_id"]

    after = _snapshot_tree(values["project"])
    assert before == after


def test_review_queries_enforce_owner_and_admin_scope(
    tmp_path: Path,
    monkeypatch,
) -> None:
    values = _setup_project(tmp_path, monkeypatch)
    _public_auth(monkeypatch)
    client = TestClient(app, raise_server_exceptions=False)
    review_id = values["review"]["review_id"]

    bob_list = client.get(
        "/v1/reviews",
        headers={"Authorization": "Bearer bob-token"},
    )
    assert bob_list.status_code == 200
    assert {item["review_id"] for item in bob_list.json()["items"]} == {
        values["bob_review"]["review_id"]
    }

    bob_detail = client.get(
        f"/v1/reviews/{review_id}",
        headers={"Authorization": "Bearer bob-token"},
    )
    assert bob_detail.status_code == 404

    bob_revisions = client.get(
        f"/v1/reviews/{review_id}/revisions",
        headers={"Authorization": "Bearer bob-token"},
    )
    assert bob_revisions.status_code == 404

    admin_list = client.get(
        "/v1/reviews",
        headers={"Authorization": "Bearer admin-token"},
    )
    assert admin_list.status_code == 200
    assert admin_list.json()["count"] == 2

    filtered = client.get(
        "/v1/reviews?job_id=job-alice&status=pending",
        headers={"Authorization": "Bearer admin-token"},
    )
    assert filtered.status_code == 200
    assert filtered.json()["count"] == 1


def test_review_decision_preserves_parent_and_returns_sanitized_revision(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = tmp_path / "project"
    uploads = project / "data" / "uploads"
    uploads.mkdir(parents=True)
    review_db = project / "data" / "reviews" / "reviews.db"
    artifacts = project / "data" / "artifacts"
    parent = uploads / "result.json"
    parent.write_text(json.dumps({
        "status": "degraded",
        "curves": [{"pixel_points": [[0, 1], [2, 3]]}],
        "calibration": {"coordinate_space": "pixel"},
        "semantic_context": {"technique": "XRD"},
        "peak_analysis": [],
    }), encoding="utf-8")
    review = register_review(
        user_id="alice",
        job_id="job-decision",
        operation="curve.extract",
        item_key="item",
        result_file=str(parent),
        db_path=review_db,
    )
    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_DB", review_db)
    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_ROOT", project)
    monkeypatch.setattr(api_module, "WORKBENCH_ARTIFACT_ROOT", artifacts)
    _public_auth(monkeypatch)
    parent_before = parent.read_bytes()

    response = TestClient(app, raise_server_exceptions=False).post(
        f"/v1/reviews/{review['review_id']}/decision",
        headers={"Authorization": "Bearer alice-token"},
        json={
            "decision": "accept",
            "reviewer": "alice",
            "notes": "checked",
            "corrections": {"family": "XRD"},
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["review"]["status"] == "accepted"
    assert payload["review"]["decision"] == "accept"
    revision = payload["correction_revision"]
    assert revision["revision_id"]
    assert revision["source"] == "human_review"
    assert revision["availability"] == "available"
    assert "corrected_file" not in revision
    assert "/root/" not in response.text
    assert parent.read_bytes() == parent_before
    corrected = list((project / "data" / "reviews" / "corrected" / review["review_id"]).glob("*/extraction.corrected.json"))
    assert len(corrected) == 1
    corrected_payload = json.loads(corrected[0].read_text(encoding="utf-8"))
    assert corrected_payload["review_revision"]["parent_unchanged"] is True


def test_missing_review_database_is_not_created(tmp_path: Path, monkeypatch) -> None:
    missing = tmp_path / "missing-reviews.db"
    monkeypatch.setattr(api_module, "WORKBENCH_REVIEW_DB", missing)
    _public_auth(monkeypatch)
    response = TestClient(app, raise_server_exceptions=False).get(
        "/v1/reviews",
        headers={"Authorization": "Bearer alice-token"},
    )
    assert response.status_code == 503
    assert response.json()["error_code"] == "review_store_unavailable"
    assert not missing.exists()
