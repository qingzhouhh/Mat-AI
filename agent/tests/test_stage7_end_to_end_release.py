from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from fastapi.testclient import TestClient

import agent.api as api
from agent.trace_store import ToolTraceStore
from matcurvs_patch.runtime.model_contracts import ModelInferenceRequest, ModelSpec
from matcurvs_patch.runtime.model_registry import ModelRegistry
from matcurvs_patch.runtime.model_runtime import (
    ModelAdapter,
    ModelMetadata,
    ModelRuntime,
)
from matcurvs_patch.runtime.model_serving import ModelServingRuntime
from matcurvs_patch.runtime.release_manifest import build_release_manifest


ROOT = Path(__file__).resolve().parents[2]
STAGE7_SCRIPT = ROOT / "scripts" / "run_stage7_acceptance.py"
ROLLBACK_SCRIPT = ROOT / "scripts" / "plan_rollback_release.py"


class _Adapter(ModelAdapter[dict[str, Any]]):
    def __init__(self, model_id: str, predictor: Callable[[Any], Any]) -> None:
        self.model_id = model_id
        self.predictor = predictor
        self._metadata = ModelMetadata(
            model_id=model_id,
            source="stage7-test",
            device="cpu",
            adapter="stage7-test",
        )

    def load(self, config: Mapping[str, Any]) -> dict[str, Any]:
        return {"loaded": True}

    def predict(self, inputs: Any) -> Any:
        return self.predictor(inputs)

    def get_metadata(self) -> ModelMetadata:
        return self._metadata


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return result.stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def test_stage7_cli_runs_full_deterministic_acceptance(tmp_path: Path) -> None:
    output = tmp_path / "stage7_acceptance.json"
    result = subprocess.run(
        [
            sys.executable,
            str(STAGE7_SCRIPT),
            "--root",
            str(ROOT),
            "--no-hardware-probes",
            "--output",
            str(output),
            "--json",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report == json.loads(result.stdout)
    assert report["schema_version"] == "materials-agent/stage7-acceptance/v1"
    assert report["ok"] is True
    assert report["release_ready"] is False
    assert report["summary"]["tool_count"] == 44
    assert report["summary"]["tool_verified_count"] == 44
    assert report["summary"]["scene_total"] == 15
    assert report["summary"]["scene_statuses"] == {
        "verified": 4,
        "contract_verified": 11,
        "requires_live_dataset": 0,
        "unavailable": 0,
    }
    assert report["summary"]["pending_live_requirements"] == [
        "full_pdf_evidence_flow",
        "key_model_independent_regressions",
        "live_model_assets",
        "running_http_deployment",
    ]

    requirements = {item["id"]: item for item in report["requirements"]}
    assert requirements["core_deterministic_flow"]["status"] == "verified"
    assert requirements["tool_input_output_contracts"]["status"] == "verified"
    assert requirements["tool_model_trace_link"]["status"] == "verified"
    assert requirements["release_manifest_and_rollback"]["status"] == "verified"
    assert requirements["full_pdf_evidence_flow"]["status"] == "requires_live_dataset"
    assert requirements["live_model_assets"]["status"] == "requires_live_dataset"

    trace_link = report["trace_link"]
    assert trace_link["ok"] is True
    assert trace_link["trace_id"] == report["core_flow"]["trace_id"]
    assert trace_link["tool_invocation_count"] == 4
    assert trace_link["model_trace_persisted"] is True
    assert trace_link["model_trace"]["trace_id"] == trace_link["trace_id"]

    release_controls = report["release_controls"]
    assert release_controls["manifest_valid"] is True
    assert release_controls["rollback_plan_valid"] is True
    assert release_controls["manifest_tamper_detected"] is True
    assert release_controls["model_tamper_detected"] is True
    assert release_controls["commands"]

    performance = report["performance"]
    assert performance["scope"] == "stage7_deterministic_acceptance"
    assert performance["sample_counts"]["tool_invocations"] == 4
    assert performance["sample_counts"]["model_invocations"] > 0
    assert performance["gpu_memory"]["status"] == "not_measured"
    assert performance["cpu_memory"]["status"] == "not_measured"
    assert performance["gpu_memory"]["allocated_mib"] is None
    assert performance["cpu_memory"]["rss_mib"] is None


def test_trace_sink_failure_does_not_change_model_result(tmp_path: Path) -> None:
    model_bytes = b"stage7-trace-sink-fixture"
    model_path = tmp_path / "models" / "fixture.bin"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(model_bytes)
    spec = ModelSpec(
        model_id="trace-sink-model",
        task="stage7_control",
        paths=("models/fixture.bin",),
        sha256=hashlib.sha256(model_bytes).hexdigest(),
        expected_bytes=len(model_bytes),
        version="v1",
        device="cpu",
    )
    registry = ModelRegistry([spec], root=tmp_path)

    def broken_sink(_trace: Mapping[str, Any]) -> None:
        raise RuntimeError("trace storage unavailable")

    serving = ModelServingRuntime(
        registry,
        model_runtime=ModelRuntime(history_limit=4),
        trace_sink=broken_sink,
    )
    serving.register_adapter(
        spec.model_id,
        _Adapter(
            spec.model_id,
            lambda _inputs: {"label": "curve", "confidence": 0.91},
        ),
        spec=spec,
    )

    result = serving.infer(
        ModelInferenceRequest(
            model_id=spec.model_id,
            inputs={"fixture": "trace-sink"},
            trace_id="stage7_trace_sink_failure",
        )
    )

    assert result.status == "ok"
    assert result.prediction["label"] == "curve"
    assert result.trace_id == "stage7_trace_sink_failure"
    assert serving.stats()["trace_sink_errors"] == 1
    assert serving.get_trace(result.trace_id) is not None


def test_trace_api_and_metrics_include_tool_and_model_trace(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store = ToolTraceStore(tmp_path / "trace.db")
    trace_id = "stage7_joint_trace"
    store.record(
        trace_id=trace_id,
        user_id="local-user",
        session_id="stage7",
        task_id="stage7",
        step_id=1,
        tool_name="parse_composition",
        tool_version="1.0",
        attempt=1,
        max_attempts=1,
        started_at="2026-12-25T00:00:00+00:00",
        duration_ms=4.0,
        status="ok",
        outcome_class="success",
        error_code=None,
        error_class=None,
        retryable=False,
        retry_reason=None,
        fallback_tool=None,
        fallback_reason=None,
        confidence=1.0,
        review_required=False,
        input_hash="a" * 64,
        output_hash="b" * 64,
        result={"status": "ok"},
    )
    store.record_model_trace({
        "schema_version": "materials-agent/model-inference/v1",
        "trace_id": trace_id,
        "model_id": "stage7-model",
        "task": "stage7",
        "status": "ok",
        "latency_ms": 12.5,
        "load_latency_ms": 3.0,
        "cache_hit": False,
        "fallback": {"used": False},
        "review_required": False,
    })

    class _Artifacts:
        def count(self) -> int:
            return 0

    monkeypatch.setattr(api, "TRACE_STORE", store)
    monkeypatch.setattr(api, "JOBS_DB", tmp_path / "jobs.db")
    monkeypatch.setattr(api, "LocalArtifactStore", _Artifacts)
    monkeypatch.setattr(api, "list_reviews", lambda **_kwargs: {"count": 0})
    monkeypatch.setenv("MATERIAL_AGENT_RUNTIME_PROFILE", "local")
    monkeypatch.delenv("MATERIAL_AGENT_API_KEY", raising=False)
    monkeypatch.delenv("MATERIAL_AGENT_API_KEYS_JSON", raising=False)

    client = TestClient(api.app)
    trace_response = client.get(f"/v1/traces/{trace_id}")
    assert trace_response.status_code == 200
    trace_payload = trace_response.json()
    assert trace_payload["chain"]["step_count"] == 1
    assert trace_payload["model_trace"]["trace_id"] == trace_id
    assert trace_payload["model_trace"]["latency_ms"] == 12.5

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    assert metrics_response.json()["model_invocations_24h"]["inference_calls"] == 1

    prometheus = client.get("/metrics/prometheus")
    assert prometheus.status_code == 200
    assert "mat_ai_model_inference_duration_ms" in prometheus.text


def test_rollback_cli_validates_release_and_prints_plan(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Stage 7 Test")
    _git(repo, "config", "user.email", "stage7@example.invalid")
    (repo / "models").mkdir()
    (repo / "deploy").mkdir()
    (repo / "data").mkdir()
    (repo / "evaluation").mkdir()
    (repo / "releases").mkdir()
    model_bytes = b"stage7-release-fixture"
    (repo / "models" / "fixture.bin").write_bytes(model_bytes)
    (repo / "config.json").write_text('{"release":"v1"}\n', encoding="utf-8")
    (repo / "deploy" / "requirements-core.txt").write_text("fixture==1\n", encoding="utf-8")
    (repo / "deploy" / "model_assets.manifest.json").write_text(
        json.dumps({
            "assets": [{
                "id": "fixture-model",
                "paths": ["models/fixture.bin"],
                "sha256": hashlib.sha256(model_bytes).hexdigest(),
                "bytes": len(model_bytes),
                "source": {"revision": "fixture-v1"},
            }]
        }) + "\n",
        encoding="utf-8",
    )
    (repo / "data" / "manifest.json").write_text('{"fixture":true}\n', encoding="utf-8")
    (repo / "evaluation" / "report.json").write_text('{"fixture":true}\n', encoding="utf-8")
    first_commit = _commit(repo, "fixture inputs v1")
    v1 = build_release_manifest(
        repo,
        release_id="fixture-v1",
        config_path="config.json",
        model_manifest_path="deploy/model_assets.manifest.json",
        data_manifest_paths=["data/manifest.json"],
        evaluation_report_paths=["evaluation/report.json"],
        dependency_paths=["deploy/requirements-core.txt"],
        git_commit=first_commit,
        config_version="fixture-v1",
    )
    (repo / "releases" / "v1.json").write_text(
        json.dumps(v1, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _commit(repo, "publish fixture v1")

    (repo / "config.json").write_text('{"release":"v2"}\n', encoding="utf-8")
    second_commit = _commit(repo, "fixture inputs v2")
    v2 = build_release_manifest(
        repo,
        release_id="fixture-v2",
        config_path="config.json",
        model_manifest_path="deploy/model_assets.manifest.json",
        data_manifest_paths=["data/manifest.json"],
        evaluation_report_paths=["evaluation/report.json"],
        dependency_paths=["deploy/requirements-core.txt"],
        previous_manifest_path="releases/v1.json",
        git_commit=second_commit,
        config_version="fixture-v2",
    )
    (repo / "releases" / "v2.json").write_text(
        json.dumps(v2, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _commit(repo, "publish fixture v2")

    result = subprocess.run(
        [
            sys.executable,
            str(ROLLBACK_SCRIPT),
            "--manifest",
            "releases/v2.json",
            "--root",
            str(repo),
            "--mode",
            "dual",
            "--json",
        ],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout)
    assert plan["schema_version"] == "materials-agent/rollback-plan/v1"
    assert plan["ok"] is True
    assert plan["mode"] == "plan_only"
    assert plan["current_release"] == "fixture-v2"
    assert plan["target_release"] == "fixture-v1"
    assert plan["target_git_commit"] == first_commit
    assert plan["commands"][0] == "./scripts/local_stack.sh stop"
    assert any("verify_release_manifest.py" in command for command in plan["commands"])
