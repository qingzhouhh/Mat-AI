#!/usr/bin/env python3
"""Verify that local and public HTTP processes serve one runtime contract."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.runtime_contract import (  # noqa: E402
    build_runtime_fingerprints,
    load_env_file,
)


SCHEMA_VERSION = "materials-agent/api-consistency/v1"
STATIC_PATHS = (
    "/studio",
    "/chat",
    "/demo",
    "/demo/tools",
    "/assets/mat-ai-theme.css",
    "/assets/mat-ai-rich-text.js",
    "/assets/mat-ai-research-readiness.js",
    "/assets/mat-ai-job-stream.js",
    "/assets/mat-ai-access-bootstrap.js",
)
INVARIANT_RUNTIME_KEYS = (
    "schema_version",
    "profile_schema_version",
    "service_version",
    "source_fingerprint",
    "configuration_fingerprint",
    "openapi_fingerprint",
)


def _public_token(env_file: Path, env_name: str) -> str:
    if Path(env_file).is_file():
        loaded = load_env_file(env_file)
        raw_mapping = loaded.get("MATERIAL_AGENT_API_KEYS_JSON", "").strip()
        if raw_mapping:
            mapping = json.loads(raw_mapping)
            if isinstance(mapping, dict):
                for token in mapping:
                    if isinstance(token, str) and token.strip():
                        return token
        static = loaded.get("MATERIAL_AGENT_API_KEY", "").strip()
        if static:
            return static
    raw_mapping = os.environ.get("MATERIAL_AGENT_API_KEYS_JSON", "").strip()
    if raw_mapping:
        mapping = json.loads(raw_mapping)
        if isinstance(mapping, dict):
            for token in mapping:
                if isinstance(token, str) and token.strip():
                    return token
    static = os.environ.get(env_name, "").strip()
    if static:
        return static
    raise ValueError("public API key is not available")


def _json_fingerprint(value: Any) -> str:
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _fetch_pair(
    client: httpx.Client,
    local_url: str,
    public_url: str,
    public_headers: dict[str, str],
    path: str,
) -> tuple[httpx.Response, httpx.Response]:
    local = client.get(f"{local_url}{path}")
    public = client.get(f"{public_url}{path}", headers=public_headers)
    return local, public


def check_consistency(
    *,
    local_url: str,
    public_url: str,
    env_file: Path,
    timeout: float,
    expected_fingerprints: dict[str, str] | None = None,
) -> dict[str, Any]:
    local_url = local_url.rstrip("/")
    public_url = public_url.rstrip("/")
    token = _public_token(env_file, "MATERIAL_AGENT_API_KEY")
    public_headers = {"X-API-Key": token}
    mismatches: list[str] = []
    checked: list[str] = []
    local_identity: dict[str, Any] | None = None
    public_identity: dict[str, Any] | None = None
    expected = (
        dict(expected_fingerprints)
        if expected_fingerprints is not None
        else build_runtime_fingerprints(ROOT)
    )

    with httpx.Client(timeout=timeout) as client:
        for path in ("/health", "/ready"):
            local, public = _fetch_pair(
                client,
                local_url,
                public_url,
                public_headers,
                path,
            )
            checked.append(path)
            if local.status_code != 200 or public.status_code != 200:
                mismatches.append(
                    f"{path}: status local={local.status_code} "
                    f"public={public.status_code}"
                )
                continue
            if _json_fingerprint(local.json()) != _json_fingerprint(public.json()):
                mismatches.append(f"{path}: response differs")

        local, public = _fetch_pair(
            client,
            local_url,
            public_url,
            public_headers,
            "/version",
        )
        checked.append("/version")
        if local.status_code != 200 or public.status_code != 200:
            mismatches.append(
                "/version: status "
                f"local={local.status_code} public={public.status_code}"
            )
        else:
            local_version = local.json()
            public_version = public.json()
            local_identity = local_version.get("runtime_contract")
            public_identity = public_version.get("runtime_contract")
            if not isinstance(local_identity, dict) or not isinstance(
                public_identity, dict
            ):
                mismatches.append("/version: runtime_contract missing")
            else:
                for key in INVARIANT_RUNTIME_KEYS:
                    if local_identity.get(key) != public_identity.get(key):
                        mismatches.append(f"/version.runtime_contract.{key} differs")
                for key in (
                    "source_fingerprint",
                    "configuration_fingerprint",
                ):
                    if local_identity.get(key) != expected.get(key):
                        mismatches.append(
                            f"/version.runtime_contract.{key} is stale "
                            "relative to the current checkout"
                        )
                if local_identity.get("profile") != "local":
                    mismatches.append("/version: local endpoint is not local profile")
                if public_identity.get("profile") != "public":
                    mismatches.append("/version: public endpoint is not public profile")
            local_copy = dict(local_version)
            public_copy = dict(public_version)
            local_copy.pop("runtime_contract", None)
            public_copy.pop("runtime_contract", None)
            if _json_fingerprint(local_copy) != _json_fingerprint(public_copy):
                mismatches.append("/version: business metadata differs")

        local, public = _fetch_pair(
            client,
            local_url,
            public_url,
            public_headers,
            "/openapi.json",
        )
        checked.append("/openapi.json")
        if local.status_code != 200 or public.status_code != 200:
            mismatches.append(
                "/openapi.json: status "
                f"local={local.status_code} public={public.status_code}"
            )
        elif _json_fingerprint(local.json()) != _json_fingerprint(public.json()):
            mismatches.append("/openapi.json: route contract differs")

        for path in STATIC_PATHS:
            local, public = _fetch_pair(
                client,
                local_url,
                public_url,
                public_headers,
                path,
            )
            checked.append(path)
            if local.status_code != 200 or public.status_code != 200:
                mismatches.append(
                    f"{path}: status local={local.status_code} "
                    f"public={public.status_code}"
                )
            elif hashlib.sha256(local.content).digest() != hashlib.sha256(
                public.content
            ).digest():
                mismatches.append(f"{path}: static asset differs")

        local = client.get(f"{local_url}/v1/xrd/phases")
        public = client.get(
            f"{public_url}/v1/xrd/phases",
            headers=public_headers,
        )
        checked.append("/v1/xrd/phases")
        if local.status_code != 200 or public.status_code != 200:
            mismatches.append(
                "/v1/xrd/phases: status "
                f"local={local.status_code} public={public.status_code}"
            )
        elif _json_fingerprint(local.json()) != _json_fingerprint(public.json()):
            mismatches.append("/v1/xrd/phases: deterministic response differs")

        invalid_payload = {
            "message": {},
            "answer_mode": "auto",
        }
        local = client.post(
            f"{local_url}/v1/chat",
            json=invalid_payload,
        )
        public = client.post(
            f"{public_url}/v1/chat",
            json=invalid_payload,
            headers=public_headers,
        )
        checked.append("POST /v1/chat validation")
        if local.status_code != public.status_code:
            mismatches.append(
                "POST /v1/chat validation status differs: "
                f"local={local.status_code} public={public.status_code}"
            )
        else:
            try:
                local_error = local.json()
                public_error = public.json()
            except ValueError:
                mismatches.append("POST /v1/chat validation is not JSON")
            else:
                local_error.pop("request_id", None)
                public_error.pop("request_id", None)
                if _json_fingerprint(local_error) != _json_fingerprint(
                    public_error
                ):
                    mismatches.append(
                        "POST /v1/chat validation error envelope differs"
                    )

    return {
        "schema_version": SCHEMA_VERSION,
        "ok": not mismatches,
        "local_url": local_url,
        "public_url": public_url,
        "checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "local_runtime": {
            key: local_identity.get(key) if local_identity else None
            for key in INVARIANT_RUNTIME_KEYS
        },
        "public_runtime": {
            key: public_identity.get(key) if public_identity else None
            for key in INVARIANT_RUNTIME_KEYS
        },
        "expected_runtime": expected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-url",
        default="http://127.0.0.1:8090",
    )
    parser.add_argument(
        "--public-url",
        default="http://127.0.0.1:8091",
    )
    parser.add_argument(
        "--env-file",
        default=str(ROOT / "data/runtime/security.env"),
    )
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print only aligned or mismatch.",
    )
    args = parser.parse_args(argv)
    try:
        report = check_consistency(
            local_url=args.local_url,
            public_url=args.public_url,
            env_file=Path(args.env_file),
            timeout=args.timeout,
        )
    except (OSError, ValueError, httpx.HTTPError, json.JSONDecodeError) as exc:
        report = {
            "schema_version": SCHEMA_VERSION,
            "ok": False,
            "mismatch_count": 1,
            "mismatches": [f"{type(exc).__name__}: {str(exc)[:300]}"],
        }
    if args.summary:
        print("aligned" if report["ok"] else "mismatch")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
