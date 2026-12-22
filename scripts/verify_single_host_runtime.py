#!/usr/bin/env python3
"""Verify single-host REST, worker, retry, registry, upload and degradation paths."""
from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import httpx


ROOT = Path(__file__).resolve().parents[1]


def _headers(api_key: str, user: str) -> dict[str, str]:
    headers = {"X-User-Id": user}
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


def _wait(
    client: httpx.Client,
    base_url: str,
    job_id: str,
    headers: dict[str, str],
    timeout: float = 60.0,
) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(
            f"{base_url}/v1/jobs/{job_id}",
            headers=headers,
        )
        response.raise_for_status()
        payload = response.json()
        status = payload["job"]["status"]
        if status in {"succeeded", "failed", "cancelled"}:
            return payload
        time.sleep(0.5)
    raise TimeoutError(job_id)


def _submit(
    client: httpx.Client,
    base_url: str,
    headers: dict[str, str],
    operation: str,
    input_payload: dict,
    request_id: str | None = None,
) -> dict:
    request_headers = {
        **headers,
        "Content-Type": "application/json",
    }
    if request_id:
        request_headers["X-Request-Id"] = request_id
    response = client.post(
        f"{base_url}/v1/jobs",
        headers=request_headers,
        json={
            "operation": operation,
            "workflow_id": "single-host-verification",
            "input": input_payload,
        },
    )
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8090")
    parser.add_argument(
        "--api-key",
        default="",
        help="API key value; prefer --api-key-env to keep it out of argv",
    )
    parser.add_argument(
        "--api-key-env",
        default="MATERIAL_AGENT_API_KEY",
        help="environment variable containing the API key (default: MATERIAL_AGENT_API_KEY)",
    )
    parser.add_argument("--user", default="runtime-verifier")
    parser.add_argument(
        "--image",
        type=Path,
        default=ROOT / "data/test_micrograph.png",
    )
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()
    resolved_header = args.api_key or os.environ.get(args.api_key_env, "")
    headers = _headers(resolved_header, args.user)
    checks = {}
    with httpx.Client(timeout=args.timeout) as client:
        health = client.get(f"{args.base_url}/health")
        health.raise_for_status()
        checks["health"] = health.json()

        ready = client.get(f"{args.base_url}/ready")
        ready.raise_for_status()
        ready_payload = ready.json()
        assert ready_payload["ready"] is True
        assert ready_payload["core_ready"] is True
        capabilities = ready_payload["capabilities"]
        for capability in ("chat", "ocr", "plottracer", "vision", "mcp"):
            assert capabilities[capability] == "ok", capability
        assert ready_payload.get("gpu_integrity") in {
            "passed",
            "not_checked",
            "stale",
            "unknown",
        }
        assert "mcp_servers" not in ready_payload
        checks["ready"] = ready_payload

        diagnostics = client.get(
            f"{args.base_url}/v1/diagnostics/readiness",
            headers=headers,
        )
        diagnostics.raise_for_status()
        diagnostics_payload = diagnostics.json()
        assert diagnostics_payload["ready"] is True
        assert diagnostics_payload["checks"]["mcp_servers"] is True
        assert all(
            item["ready"]
            for item in diagnostics_payload["mcp_servers"].values()
        )
        assert diagnostics_payload["chat_model"]["ready"] is True
        assert diagnostics_payload["ocr_service"]["ready"] is True
        assert diagnostics_payload["plottracer_service"]["ready"] is True
        assert diagnostics_payload["gpu_integrity"]["status"] != "failed"
        checks["readiness_diagnostics"] = diagnostics_payload

        registry = client.get(
            f"{args.base_url}/v1/mcp/registry",
            headers=headers,
        )
        registry.raise_for_status()
        registry_payload = registry.json()
        server_count = len(registry_payload.get("servers", []))
        tool_count = sum(
            len(server.get("tools", []))
            for server in registry_payload.get("servers", [])
        )
        tools = [
            tool
            for server in registry_payload.get("servers", [])
            for tool in server.get("tools", [])
        ]
        registry_spec = json.loads(
            (ROOT / "deploy/mcp_registry.json").read_text(encoding="utf-8")
        )
        expected_servers = len(registry_spec.get("servers", []))
        expected_tools = sum(
            len(server.get("tools", []))
            for server in registry_spec.get("servers", [])
        )
        assert server_count == expected_servers
        assert tool_count == expected_tools
        assert all(
            (tool.get("policy") or {}).get("timeout_seconds", 0) > 0
            for tool in tools
        )
        assert all(
            (tool.get("policy") or {}).get("max_attempts", 0) >= 1
            for tool in tools
        )
        assert all(
            (tool.get("output_schema") or {}).get("title")
            == "ToolResultEnvelope"
            for tool in tools
        )
        checks["registry"] = {
            "servers": server_count,
            "tools": tool_count,
            "typed_output_contracts": tool_count,
        }

        operations = client.get(
            f"{args.base_url}/v1/operations",
            headers=headers,
        )
        operations.raise_for_status()
        operation_map = {
            item["operation"]: item
            for item in operations.json()["operations"]
        }
        matcurvs_policy = operation_map["matcurvs.extract"]
        assert "agent.chat" in operation_map
        assert operation_map["agent.chat"]["resource_class"] == "model"
        assert matcurvs_policy["max_attempts"] == 2
        assert (
            matcurvs_policy["total_deadline_seconds"]
            >= matcurvs_policy["timeout_seconds"]
        )
        assert matcurvs_policy["stale_after_seconds"] > 0
        checks["operation_constraints"] = matcurvs_policy

        chat_page = client.get(f"{args.base_url}/chat")
        chat_page.raise_for_status()
        assert "Mat-AI Chat" in chat_page.text
        checks["chat_console"] = {
            "status": chat_page.status_code,
            "bytes": len(chat_page.content),
        }

        echo_request = f"verify-echo-{uuid.uuid4().hex}"
        echo = _submit(
            client,
            args.base_url,
            headers,
            "debug.echo",
            {"source": "single-host"},
            echo_request,
        )
        duplicate = _submit(
            client,
            args.base_url,
            headers,
            "debug.echo",
            {"source": "single-host"},
            echo_request,
        )
        assert duplicate["created"] is False
        assert duplicate["job"]["job_id"] == echo["job"]["job_id"]
        echo_result = _wait(
            client,
            args.base_url,
            echo["job"]["job_id"],
            headers,
            args.timeout,
        )
        assert echo_result["job"]["status"] == "succeeded"
        checks["idempotent_echo"] = {
            "job_id": echo["job"]["job_id"],
            "duplicate_created": duplicate["created"],
        }

        transient = _submit(
            client,
            args.base_url,
            headers,
            "debug.transient",
            {"fail_attempts": 1},
        )
        transient_result = _wait(
            client,
            args.base_url,
            transient["job"]["job_id"],
            headers,
            args.timeout,
        )
        assert transient_result["job"]["status"] == "succeeded"
        assert int(transient_result["job"]["attempt_count"]) == 2
        event_types = {
            event["event_type"]
            for event in transient_result.get("events", [])
        }
        assert "retry_scheduled" in event_types
        checks["retry"] = {
            "job_id": transient["job"]["job_id"],
            "attempt_count": transient_result["job"]["attempt_count"],
            "events": sorted(event_types),
        }

        exhausted = _submit(
            client,
            args.base_url,
            headers,
            "debug.transient",
            {"fail_attempts": 99},
        )
        exhausted_result = _wait(
            client,
            args.base_url,
            exhausted["job"]["job_id"],
            headers,
            args.timeout,
        )
        assert exhausted_result["job"]["status"] == "failed"
        assert int(exhausted_result["job"]["attempt_count"]) == 3
        exhausted_events = [
            event
            for event in exhausted_result.get("events", [])
            if event["event_type"] == "retry_scheduled"
        ]
        assert len(exhausted_events) == 2
        checks["max_attempts"] = {
            "job_id": exhausted["job"]["job_id"],
            "attempt_count": exhausted_result["job"]["attempt_count"],
            "status": exhausted_result["job"]["status"],
            "retry_events": len(exhausted_events),
        }

        sleepy = _submit(
            client,
            args.base_url,
            headers,
            "debug.sleep",
            {"seconds": 10},
        )
        time.sleep(0.5)
        cancel = client.post(
            f"{args.base_url}/v1/jobs/{sleepy['job']['job_id']}/cancel",
            headers=headers,
        )
        cancel.raise_for_status()
        cancelled_result = _wait(
            client,
            args.base_url,
            sleepy["job"]["job_id"],
            headers,
            10.0,
        )
        assert cancelled_result["job"]["status"] == "cancelled"
        checks["cancellation"] = {
            "job_id": sleepy["job"]["job_id"],
            "status": cancelled_result["job"]["status"],
        }

        unsupported_file = client.post(
            f"{args.base_url}/v1/uploads",
            headers=headers,
            files={"file": ("bad.txt", b"not allowed", "text/plain")},
        )
        assert unsupported_file.status_code == 400
        checks["upload_constraint"] = {
            "status": unsupported_file.status_code,
        }

        assert args.image.is_file()
        with args.image.open("rb") as handle:
            upload = client.post(
                f"{args.base_url}/v1/uploads",
                headers=headers,
                files={"file": (args.image.name, handle, "image/png")},
            )
        upload.raise_for_status()
        uploaded = upload.json()
        image_job = _submit(
            client,
            args.base_url,
            headers,
            "vision.image.analyze",
            {
                "image_path": uploaded["path"],
                "mode": "micrograph",
                "micrograph_mode": "grain",
            },
        )
        image_result = _wait(
            client,
            args.base_url,
            image_job["job"]["job_id"],
            headers,
            args.timeout,
        )
        assert image_result["job"]["status"] == "succeeded"
        analysis = image_result["job"]["result_json"]
        assert analysis["mode"] == "micrograph"
        checks["image_degradation_path"] = {
            "job_id": image_job["job"]["job_id"],
            "detected_type": analysis["detected"]["result"]["type"],
            "edge_contours": analysis["analysis"]["result"]["edge_contours"],
            "source": analysis["analysis"]["source"],
        }

        bad_operation = client.post(
            f"{args.base_url}/v1/jobs",
            headers={**headers, "Content-Type": "application/json"},
            json={"operation": "not.real", "input": {}},
        )
        assert bad_operation.status_code == 400
        checks["operation_constraint"] = {
            "status": bad_operation.status_code,
        }

    print(json.dumps({
        "status": "ok",
        "checks": checks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
