from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import agent.api as api_module
import agent.worker as worker_module
from agent.api import app
from agent.artifacts import LocalArtifactStore
from agent.contracts import TaskContext


def _register(
    store: LocalArtifactStore,
    root: Path,
    *,
    name: str,
    user_id: str,
    task_id: str,
    artifact_type: str = "job_output.json",
    metadata: dict | None = None,
) -> dict:
    source = root / f"source_{name}"
    source.write_text(json.dumps({"name": name}), encoding="utf-8")
    return store.register(
        source,
        artifact_type=artifact_type,
        producer="test",
        context=TaskContext(
            user_id=user_id,
            session_id=f"session-{name}",
            task_id=task_id,
        ),
        user_root=root,
        metadata=metadata or {},
    )


def _fixture(tmp_path: Path, monkeypatch) -> dict:
    artifact_root = tmp_path / "artifacts"
    store = LocalArtifactStore(artifact_root)
    alice_job = "job-alice"
    bob_job = "job-bob"

    alice_match = _register(
        store,
        tmp_path,
        name="alice_match",
        user_id="alice",
        task_id="task-one",
        metadata={"job_id": alice_job, "review_id": "review-1"},
    )
    alice_other_type = _register(
        store,
        tmp_path,
        name="alice_other_type",
        user_id="alice",
        task_id="task-two",
        artifact_type="chart.png",
        metadata={"job_id": alice_job},
    )
    # The task_id equals a Job-like value, but relationship inference is forbidden.
    alice_lookalike = _register(
        store,
        tmp_path,
        name="alice_lookalike",
        user_id="alice",
        task_id=alice_job,
    )
    bob_match = _register(
        store,
        tmp_path,
        name="bob_match",
        user_id="bob",
        task_id="task-bob",
        metadata={"job_id": alice_job},
    )

    # A corrupt metadata file must not break valid records.
    corrupt = artifact_root / "zz" / "zz-corrupt.json"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_text("{broken", encoding="utf-8")

    def store_factory(*args, **kwargs):
        if args:
            return LocalArtifactStore(*args, **kwargs)
        return LocalArtifactStore(artifact_root, **kwargs)

    monkeypatch.setattr(api_module, "LocalArtifactStore", store_factory)
    monkeypatch.setattr(api_module, "JOBS_DB", tmp_path / "jobs.db")
    return {
        "root": artifact_root,
        "store": store,
        "job_id": alice_job,
        "bob_job": bob_job,
        "alice_match": alice_match,
        "alice_other_type": alice_other_type,
        "alice_lookalike": alice_lookalike,
        "bob_match": bob_match,
    }


def test_artifact_store_filters_only_explicit_metadata(tmp_path: Path, monkeypatch) -> None:
    values = _fixture(tmp_path, monkeypatch)
    store = values["store"]

    matching = store.list(user_id="alice", job_id=values["job_id"])
    assert {item["artifact_id"] for item in matching} == {
        values["alice_match"]["artifact_id"],
        values["alice_other_type"]["artifact_id"],
    }
    assert values["alice_lookalike"]["artifact_id"] not in {
        item["artifact_id"] for item in matching
    }
    assert store.list(
        user_id="alice",
        job_id=values["job_id"],
        artifact_type="chart.png",
    ) == [values["alice_other_type"]]
    assert store.list(
        user_id="alice",
        job_id=values["job_id"],
        review_id="review-1",
    ) == [values["alice_match"]]
    assert store.list(user_id="alice", limit=1) != []
    assert store.list(user_id="alice", job_id="missing") == []


def test_artifact_store_deduplicates_artifact_ids(tmp_path: Path, monkeypatch) -> None:
    values = _fixture(tmp_path, monkeypatch)
    root = values["root"]
    artifact = values["alice_match"]
    duplicate = root / "aa" / "duplicate.json"
    duplicate.parent.mkdir(parents=True, exist_ok=True)
    duplicate.write_text(json.dumps(artifact), encoding="utf-8")

    records = values["store"].list(user_id="alice", job_id=values["job_id"])
    assert sum(item["artifact_id"] == artifact["artifact_id"] for item in records) == 1


def test_artifact_list_api_is_user_scoped_and_supports_job_filter(
    tmp_path: Path,
    monkeypatch,
) -> None:
    values = _fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "local")
    client = TestClient(app, raise_server_exceptions=False)

    alice = client.get(
        f"/v1/artifacts?job_id={values['job_id']}",
        headers={"X-User-Id": "alice"},
    )
    assert alice.status_code == 200, alice.text
    assert {item["artifact_id"] for item in alice.json()["artifacts"]} == {
        values["alice_match"]["artifact_id"],
        values["alice_other_type"]["artifact_id"],
    }

    bob = client.get(
        f"/v1/artifacts?job_id={values['job_id']}",
        headers={"X-User-Id": "bob"},
    )
    assert bob.status_code == 200
    assert [item["artifact_id"] for item in bob.json()["artifacts"]] == [
        values["bob_match"]["artifact_id"]
    ]

    legacy = client.get("/v1/artifacts", headers={"X-User-Id": "alice"})
    assert legacy.status_code == 200
    assert {
        item["artifact_id"] for item in legacy.json()["artifacts"]
    } >= {values["alice_match"]["artifact_id"]}


def test_artifact_list_does_not_create_storage_and_admin_list_stays_self_scoped(
    tmp_path: Path,
    monkeypatch,
) -> None:
    missing_root = tmp_path / "missing-artifacts"
    values = _fixture(tmp_path, monkeypatch)

    def missing_store_factory(**kwargs):
        return LocalArtifactStore(missing_root, **kwargs)

    monkeypatch.setattr(api_module, "LocalArtifactStore", missing_store_factory)
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "local")
    response = TestClient(app).get(
        f"/v1/artifacts?job_id={values['job_id']}",
        headers={"X-User-Id": "alice"},
    )
    assert response.status_code == 200
    assert response.json() == {"artifacts": []}
    assert not missing_root.exists()

    # Public admin tokens keep the original self-scoped list behavior.
    monkeypatch.setattr(
        api_module,
        "LocalArtifactStore",
        lambda **kwargs: LocalArtifactStore(values["root"], **kwargs),
    )
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "public")
    monkeypatch.setenv(
        "MATERIAL_AGENT_API_KEYS_JSON",
        json.dumps({
            "admin-token": {"user_id": "root-admin", "role": "admin"},
            "alice-token": {"user_id": "alice", "role": "user"},
        }),
    )
    admin = TestClient(app).get(
        f"/v1/artifacts?job_id={values['job_id']}",
        headers={"Authorization": "Bearer admin-token"},
    )
    assert admin.status_code == 200
    assert admin.json() == {"artifacts": []}


def test_artifact_owner_admin_and_path_containment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    values = _fixture(tmp_path, monkeypatch)
    artifact_id = values["alice_match"]["artifact_id"]
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "local")
    client = TestClient(app, raise_server_exceptions=False)

    own = client.get(
        f"/v1/artifacts/{artifact_id}",
        headers={"X-User-Id": "alice"},
    )
    assert own.status_code == 200
    assert own.json()["artifact_id"] == artifact_id
    download = client.get(
        f"/v1/artifacts/{artifact_id}/download",
        headers={"X-User-Id": "alice"},
    )
    assert download.status_code == 200
    assert download.content == json.dumps({"name": "alice_match"}).encode()

    cross_user = client.get(
        f"/v1/artifacts/{artifact_id}",
        headers={"X-User-Id": "bob"},
    )
    assert cross_user.status_code == 404
    assert cross_user.json()["detail"] == "artifact_not_found"

    # Existing admin read semantics remain intact, but metadata cannot point the
    # downloader outside the content-addressed store.
    metadata_path = values["root"] / artifact_id[:2] / f"{artifact_id}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["path"] = "/etc/passwd"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "public")
    monkeypatch.setenv(
        "MATERIAL_AGENT_API_KEYS_JSON",
        json.dumps({"admin-token": {"user_id": "root-admin", "role": "admin"}}),
    )
    unsafe = TestClient(app).get(
        f"/v1/artifacts/{artifact_id}/download",
        headers={"Authorization": "Bearer admin-token"},
    )
    assert unsafe.status_code == 404
    assert unsafe.json()["detail"] == "artifact_file_not_found"


def test_artifact_register_binds_current_job_id_and_rejects_metadata_spoofing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    root = tmp_path / "user-root"
    root.mkdir()
    source = root / "evidence.json"
    source.write_text('{"ok": true}', encoding="utf-8")
    store = LocalArtifactStore(tmp_path / "artifacts")
    job = {
        "job_id": "job_current",
        "user_id": "alice",
        "session_id": "session-1",
        "workflow_id": "task-1",
        "request_id": "request-1",
    }
    monkeypatch.setattr(worker_module, "_user_root", lambda _job: root)
    monkeypatch.setattr(worker_module, "LocalArtifactStore", lambda: store)

    artifact = worker_module._artifact_register(
        {
            "source_path": source.name,
            "artifact_type": "validation_evidence",
            "metadata": {"job_id": "job_spoofed", "keep": "value"},
        },
        job,
    )

    assert artifact["metadata"]["job_id"] == "job_current"
    assert artifact["metadata"]["keep"] == "value"
    assert [
        item["artifact_id"]
        for item in store.list(user_id="alice", job_id="job_current")
    ] == [artifact["artifact_id"]]
    assert store.list(user_id="alice", job_id="job_spoofed") == []

    monkeypatch.setattr(
        api_module,
        "LocalArtifactStore",
        lambda **kwargs: store,
    )
    monkeypatch.setattr(api_module, "JOBS_DB", tmp_path / "jobs.db")
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "local")
    response = TestClient(app).get(
        "/v1/artifacts?job_id=job_current",
        headers={"X-User-Id": "alice"},
    )
    assert response.status_code == 200
    assert [
        item["artifact_id"] for item in response.json()["artifacts"]
    ] == [artifact["artifact_id"]]
