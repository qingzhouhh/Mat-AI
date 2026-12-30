from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import matcurvs_patch.runtime.stage20_wp6_6_3_inference as inference


ROOT = Path(__file__).resolve().parents[2]


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_embedded_probe_programs_compile() -> None:
    compile(inference.GPU_PROBE_PROGRAM, "<wp663-gpu-probe>", "exec")
    compile(inference.MODEL_PROBE_PROGRAM, "<wp663-model-probe>", "exec")


def test_fingerprint_path_file_and_directory(tmp_path: Path) -> None:
    file_path = tmp_path / "model.bin"
    file_path.write_bytes(b"model-bytes")
    file_result = inference._fingerprint_path(file_path)
    assert file_result["exists"] is True
    assert file_result["kind"] == "file"
    assert file_result["sha256"] == hashlib.sha256(b"model-bytes").hexdigest()

    directory = tmp_path / "vision"
    (directory / ".cache").mkdir(parents=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / ".cache" / "metadata.bin").write_bytes(b"metadata")
    (directory / "weights.bin").write_bytes(b"weights")
    directory_result = inference._fingerprint_path(directory)
    assert directory_result["kind"] == "directory"
    assert directory_result["file_count"] == 3

    expected = hashlib.sha256()
    for item in sorted(
        directory.rglob("*"),
        key=lambda value: value.relative_to(directory).as_posix(),
    ):
        if not item.is_file():
            continue
        relative = item.relative_to(directory).as_posix()
        payload = item.read_bytes()
        expected.update(b"file\0")
        expected.update(relative.encode("utf-8"))
        expected.update(b"\0")
        expected.update(str(len(payload)).encode("ascii"))
        expected.update(b"\0")
        expected.update(hashlib.sha256(payload).hexdigest().encode("ascii"))
        expected.update(b"\n")
    assert directory_result["tree_sha256"] == expected.hexdigest()


def test_plottracer_probe_requests_one_curve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(inference, "_make_plottracer_png", lambda: b"png")

    def fake_socket_request(socket_path: Path, request: dict[str, object], *, timeout: int):
        captured["socket_path"] = socket_path
        captured["request"] = request
        captured["timeout"] = timeout
        return {
            "duration_seconds": 0.01,
            "response": {
                "ok": True,
                "returncode": 0,
                "csv_text": "x,y\n1,2\n",
                "metadata_text": "{}",
            },
        }

    monkeypatch.setattr(inference, "_socket_request", fake_socket_request)
    probe = inference._plottracer_probe(
        tmp_path / "plottracer.sock",
        trace_id="wp663:component:plottracer",
    )
    assert probe["ok"] is True
    assert probe["output_ok"] is True
    request = captured["request"]
    assert isinstance(request, dict)
    args = request["args"]
    assert isinstance(args, list)
    curve_count_index = args.index("-n")
    assert args[curve_count_index + 1] == "1"


def test_registered_models_preserve_missing_rag_and_digest_mismatch(tmp_path: Path) -> None:
    model_file = tmp_path / "models" / "present.bin"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"actual")
    manifest = {
        "assets": [
            {
                "id": "chat-qwen3-14b-q4-k-m",
                "role": "Chat",
                "paths": ["models/present.bin"],
                "source": {"revision": "rev-1"},
                "bytes": 6,
                "sha256": "0" * 64,
                "license": {"spdx": "UNVERIFIED"},
                "profiles": ["chat"],
                "runtime": "local",
            },
            {
                "id": "rag-qwen3-embedding-0-6b",
                "role": "Embedding",
                "paths": ["models/missing-embedding"],
                "source": {"revision": "rev-2"},
                "bytes": None,
                "sha256": None,
                "license": {"spdx": "Apache-2.0"},
                "profiles": ["rag"],
                "runtime": "transformers",
            },
        ]
    }
    inventory = {
        "assets": [
            {
                "asset_id": "model:chat-qwen3-14b-q4-k-m",
                "sha256": "f" * 64,
            }
        ]
    }
    license_payload = {
        "subjects": [
            {
                "asset_id": "model:chat-qwen3-14b-q4-k-m",
                "license_status": "pending_review",
                "decision": "requires_authorization",
                "license_verified": False,
                "release_eligible": False,
            }
        ]
    }
    models = inference._registered_models(
        tmp_path,
        manifest,
        inventory,
        license_payload,
    )
    by_id = {item["asset_id"]: item for item in models}
    present = by_id["chat-qwen3-14b-q4-k-m"]
    assert present["fingerprint"]["exists"] is True
    assert present["fingerprint_matches_registered_evidence"] is False
    assert present["release_eligible"] is False
    assert by_id["rag-qwen3-embedding-0-6b"]["category"] == "optional_missing"
    assert by_id["rag-qwen3-embedding-0-6b"]["fingerprint"]["exists"] is False


def test_registered_models_use_first_existing_fallback_path(tmp_path: Path) -> None:
    fallback = tmp_path / "training_runs" / "checkpoint.pt"
    fallback.parent.mkdir(parents=True)
    fallback.write_bytes(b"checkpoint")
    manifest = {
        "assets": [
            {
                "id": "project-foreground-hybrid",
                "role": "Foreground",
                "paths": ["models/missing.pt", "training_runs/checkpoint.pt"],
                "source": {"revision": "rev"},
                "bytes": 10,
                "sha256": _sha(fallback),
                "license": {"spdx": "UNVERIFIED"},
                "profiles": ["full_demo"],
                "runtime": "local",
            }
        ]
    }
    models = inference._registered_models(tmp_path, manifest, {"assets": []}, {"subjects": []})
    model = models[0]
    assert model["configured_path"] == "training_runs/checkpoint.pt"
    assert model["fingerprint"]["exists"] is True
    assert model["fingerprint_matches_registered_evidence"] is True


def test_acceptance_separates_load_inference_contract_and_science() -> None:
    model = {
        "asset_id": "matcurvs-axis-yolo",
        "category": "core",
        "configured_path": "models/axisLine.pt",
        "fingerprint": {"exists": True, "sha256": "a" * 64},
        "fingerprint_matches_registered_evidence": True,
    }
    probes = {
        "matcurvs-axis-yolo": {
            "operation": "yolo",
            "loaded": True,
            "inference_executed": True,
            "output_ok": True,
            "trace_id": "trace-axis",
        }
    }
    result = inference._acceptance_for_models(
        [model],
        probes,
        lock_sha256={"agent_cu124": "b" * 64},
        generated_at="2026-12-29T00:00:00+00:00",
    )
    record = result["models"]["matcurvs-axis-yolo"]
    assert record["model_loaded"] is True
    assert record["inference_executed"] is True
    assert record["output_contract_verified"] is True
    assert record["scientific_accuracy_independently_verified"] is False
    assert record["status"] == "verified_inference"
    assert result["blocker_status"] == "verified_resolved"


def test_acceptance_does_not_treat_load_only_as_inference() -> None:
    model = {
        "asset_id": "project-instance-router",
        "category": "core",
        "configured_path": "training_runs/router.pt",
        "fingerprint": {"exists": True, "sha256": "a" * 64},
        "fingerprint_matches_registered_evidence": True,
    }
    probes = {
        "project-instance-router": {
            "loaded": True,
            "inference_executed": False,
            "output_ok": False,
            "trace_id": "trace-router",
        }
    }
    result = inference._acceptance_for_models(
        [model],
        probes,
        lock_sha256={},
        generated_at="2026-12-29T00:00:00+00:00",
    )
    record = result["models"]["project-instance-router"]
    assert record["status"] == "loaded_not_verified"
    assert record["ok"] is False
    assert result["summary"]["core_models_verified"] is False
    assert result["blocker_status"] == "open"


def test_gpu_acceptance_requires_all_mandatory_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "python_version": "3.12.4",
        "torch_version": "2.5.1+cu124",
        "torch_cuda_version": "12.4",
        "cuda_available": True,
        "device_count": 1,
        "devices": [{"name": "RTX", "total_bytes": 1, "free_bytes": 1}],
        "tensor": {
            "finite": True,
            "roundtrip_max_abs_error": 0.0,
            "cpu_gpu_max_abs_error": 0.0,
            "repeat_iterations": 5,
            "repeat_max_abs_error": 0.0,
            "repeat_unique_output_digests": 1,
            "small_allocation_ok": True,
        },
        "errors": [],
        "ok": True,
    }
    monkeypatch.setattr(
        inference,
        "_run_command",
        lambda *args, **kwargs: {
            "returncode": 0,
            "stdout": inference.PROBE_MARKER + json.dumps(payload),
            "stderr": "",
            "duration_seconds": 1.0,
            "timeout": False,
        },
    )
    before = {
        "available": True,
        "devices": [{"driver_version": "595.0", "memory_free_mib": 15000}],
    }
    after = {
        "available": True,
        "devices": [{"driver_version": "595.0", "memory_free_mib": 14990}],
    }
    probes = {
        "matcurvs-axis-yolo": {
            "loaded": True,
            "inference_executed": True,
            "output_ok": True,
            "inference_runs": 4,
            "durations_seconds": [0.1, 0.1, 0.1, 0.1],
            "memory_allocated_bytes": [1, 100, 101, 100],
        }
    }
    acceptance, snapshot = inference._gpu_acceptance(
        Path("/usr/bin/python"),
        Path("/project"),
        probes,
        before=before,
        after=after,
    )
    assert acceptance["gpu_integrity_verified"] is True
    assert acceptance["failed_checks"] == []
    assert acceptance["release_ready"] is False
    assert snapshot["memory"]["axis_yolo_post_warmup_growth_mib"] == 0.0


def test_gpu_acceptance_fails_on_memory_growth(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "torch_cuda_version": "12.4",
        "cuda_available": True,
        "device_count": 1,
        "devices": [],
        "tensor": {
            "finite": True,
            "cpu_gpu_max_abs_error": 0.0,
            "repeat_iterations": 5,
            "repeat_max_abs_error": 0.0,
            "repeat_unique_output_digests": 1,
            "small_allocation_ok": True,
        },
    }
    monkeypatch.setattr(
        inference,
        "_run_command",
        lambda *args, **kwargs: {
            "returncode": 0,
            "stdout": inference.PROBE_MARKER + json.dumps(payload),
            "stderr": "",
            "duration_seconds": 1.0,
            "timeout": False,
        },
    )
    before = {"available": True, "devices": [{"driver_version": "595", "memory_free_mib": 15000}]}
    after = {"available": True, "devices": [{"driver_version": "595", "memory_free_mib": 14990}]}
    probes = {
        "matcurvs-axis-yolo": {
            "loaded": True,
            "inference_executed": True,
            "output_ok": True,
            "inference_runs": 4,
            "durations_seconds": [0.1, 0.1, 0.1, 0.1],
            "memory_allocated_bytes": [0, 10 * 1024**2, 64 * 1024**2, 64 * 1024**2],
        }
    }
    acceptance, _ = inference._gpu_acceptance(
        Path("/usr/bin/python"),
        Path("/project"),
        probes,
        before=before,
        after=after,
    )
    assert acceptance["checks"]["memory_stability_verified"] is False
    assert "memory_stability_verified" in acceptance["failed_checks"]
    assert acceptance["gpu_integrity_verified"] is False


def test_capability_matrix_keeps_optional_missing_explicit() -> None:
    models = [
        {
            "asset_id": "rag-qwen3-embedding-0-6b",
            "fingerprint": {"exists": False},
        }
    ]
    matrix = inference._capability_matrix(models, {}, gpu_verified=False)
    by_id = {item["capability_id"]: item for item in matrix["capabilities"]}
    assert by_id["dense_embedding"]["status"] == "optional_missing"
    assert by_id["dense_embedding"]["available"] is False
    assert by_id["mlip"]["status"] == "requires_live_model"
    assert matrix["release_ready"] is False


def test_json_safe_removes_absolute_paths(tmp_path: Path) -> None:
    root = tmp_path / "project"
    path = root / "models" / "x.pt"
    value = {"local": str(path), "external": "/root/private/model.pt"}
    safe = inference._json_safe(value, root)
    assert safe["local"] == "models/x.pt"
    assert safe["external"] == "<external_path>"


def test_report_renderer_and_schema_constants_are_in_memory() -> None:
    assert inference.ACCEPTANCE_SCHEMA.endswith("/v1")
    assert inference.GPU_SCHEMA.endswith("/v1")
    assert inference.BLOCKER_ID == "WP6_5-BLK-013"
    assert inference.MANDATORY_ID == "gpu_integrity_not_verified"


def test_run_wp663_writes_outputs_without_claiming_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    _write_json(
        project / inference.MODEL_MANIFEST_REL,
        {
            "assets": [
                {
                    "id": "matcurvs-axis-yolo",
                    "role": "Axis",
                    "paths": ["models/axis.pt"],
                    "source": {"revision": "rev"},
                    "bytes": 1,
                    "sha256": "a" * 64,
                    "license": {"spdx": "UNVERIFIED"},
                    "profiles": ["full_demo"],
                    "runtime": "local",
                }
            ],
            "not_bundled": [],
        },
    )
    model_path = project / "models/axis.pt"
    model_path.parent.mkdir(parents=True)
    model_path.write_bytes(b"x")
    _write_json(
        project / inference.WP6_5_INVENTORY_REL,
        {"assets": [{"asset_id": "model:matcurvs-axis-yolo", "sha256": "a" * 64}]},
    )
    _write_json(project / inference.WP6_5_LICENSE_REL, {"subjects": []})
    _write_json(
        project / inference.WP6_6_2_ACCEPTANCE_REL,
        {
            "locks": {
                "agent_cu124": {
                    "path": "deploy/requirements-agent-cu124.lock.txt",
                    "sha256": "b" * 64,
                }
            }
        },
    )
    lock = project / "deploy/requirements-agent-cu124.lock.txt"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("torch==2.5.1+cu124\n", encoding="utf-8")
    _write_json(project / inference.WP6_4_COMPONENT_REL, {"components": {}})
    config = project / "config.json"
    config.write_text("{}", encoding="utf-8")
    python = project / "python"
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    python.chmod(0o755)

    monkeypatch.setattr(inference, "_capture_nvidia_state", lambda: {"available": True, "devices": []})
    monkeypatch.setattr(
        inference,
        "_gpu_acceptance",
        lambda *args, **kwargs: (
            {
                "schema_version": inference.GPU_SCHEMA,
                "status": "verified",
                "ok": True,
                "gpu_integrity_verified": True,
                "checks": {name: True for name in (
                    "gpu_detected", "driver_verified", "cuda_runtime_verified",
                    "pytorch_cuda_verified", "tensor_compute_verified",
                    "numerical_consistency_verified", "model_load_verified",
                    "model_inference_verified", "repeated_inference_verified",
                    "memory_stability_verified",
                )},
                "failed_checks": [],
                "blocker_id": inference.BLOCKER_ID,
                "mandatory_id": inference.MANDATORY_ID,
                "blocker_status": "verified_resolved",
                "release_ready": False,
            },
            {"devices": []},
        ),
    )

    result = inference.run_wp6_6_3_inference(
        project,
        python=python,
        probe_runner=lambda **kwargs: {
            "matcurvs-axis-yolo": {
                "loaded": True,
                "inference_executed": True,
                "output_ok": True,
                "trace_id": "trace",
            }
        },
    )
    assert result["gpu_integrity_verified"] is True
    assert result["release_ready"] is False
    assert result["next_stage_started"] is False
    assert (project / inference.DEFAULT_OUTPUT_DIR_REL / inference.GPU_ACCEPTANCE_NAME).is_file()
    assert (project / inference.DEFAULT_MARKDOWN_REL).is_file()
    assert (project / inference.DEFAULT_OUTPUT_DIR_REL / "wp6_6_3_acceptance.json").is_file()


def test_existing_outputs_require_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "wp6_6_3_gpu_acceptance.json"
    output.write_text("{}", encoding="utf-8")
    with pytest.raises(inference.Stage20WP6_6_3InferenceError):
        inference._write_json_outputs({output: {}}, overwrite=False)


def test_runtime_reference_constant_exists_in_repository() -> None:
    assert (ROOT / "scripts/probe_vision_model_runtime.py").is_file()
    assert (ROOT / "matcurvs_patch/runtime/model_runtime.py").is_file()
