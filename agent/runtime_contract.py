"""Runtime profiles and cross-instance consistency contracts.

Local and publicly exposed HTTP servers serve the same FastAPI application,
configuration and durable state.  Their only intentional differences are the
listener, transport-facing authentication and per-process rate-limit state.
This module keeps those boundaries explicit and exposes deterministic
fingerprints so stale or misconfigured instances can be detected automatically.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_PROFILE_ENV = "MATERIAL_AGENT_RUNTIME_PROFILE"
RUNTIME_PROFILE_SCHEMA = "materials-agent/runtime-profile/v1"
RUNTIME_CONTRACT_SCHEMA = "materials-agent/runtime-contract/v1"
VALID_RUNTIME_PROFILES = frozenset({"local", "public"})

AGENT_AUTH_ENV_KEYS = frozenset({
    "MATERIAL_AGENT_REQUIRE_AUTH",
    "MATERIAL_AGENT_API_KEY",
    "MATERIAL_AGENT_API_KEY_USER",
    "MATERIAL_AGENT_API_KEY_ROLE",
    "MATERIAL_AGENT_API_KEYS_JSON",
})

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BOOT_FINGERPRINTS: dict[str, str] | None = None


def _decode_env_value(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1]
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value[1:-1]
        return str(decoded)
    return value


def load_env_file(path: str | Path) -> dict[str, str]:
    """Read a shell-compatible KEY=VALUE file without executing it."""
    env_path = Path(path)
    output: dict[str, str] = {}
    for lineno, original in enumerate(
        env_path.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        line = original.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"{env_path}:{lineno}: expected KEY=VALUE")
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.fullmatch(key):
            raise ValueError(f"{env_path}:{lineno}: invalid environment key")
        output[key] = _decode_env_value(raw_value)
    return output


def public_env_is_valid(env: Mapping[str, str]) -> bool:
    """Return whether a public runtime has at least one usable API key."""
    raw_keys = str(env.get("MATERIAL_AGENT_API_KEYS_JSON", "")).strip()
    if raw_keys:
        try:
            payload = json.loads(raw_keys)
        except json.JSONDecodeError:
            return False
        return isinstance(payload, dict) and any(
            isinstance(token, str) and bool(token.strip())
            for token in payload
        )
    return bool(str(env.get("MATERIAL_AGENT_API_KEY", "")).strip())


def runtime_profile(
    env: Mapping[str, str] | None = None,
    *,
    default: str = "local",
) -> str:
    """Resolve the explicit profile, retaining compatibility with old envs."""
    values = os.environ if env is None else env
    explicit = str(values.get(RUNTIME_PROFILE_ENV, "")).strip().lower()
    if explicit in VALID_RUNTIME_PROFILES:
        return explicit
    deployment_mode = str(
        values.get("MATERIAL_AGENT_DEPLOYMENT_MODE", "")
    ).strip().lower()
    if deployment_mode == "api":
        return "public"
    require_auth = str(
        values.get("MATERIAL_AGENT_REQUIRE_AUTH", "")
    ).strip().lower()
    has_legacy_key = bool(
        str(values.get("MATERIAL_AGENT_API_KEY", "")).strip()
        or str(values.get("MATERIAL_AGENT_API_KEYS_JSON", "")).strip()
    )
    if require_auth in {"1", "true", "yes", "on"} or has_legacy_key:
        return "public"
    return default


def prepare_runtime_environment(
    profile: str,
    *,
    base: Mapping[str, str] | None = None,
    loaded: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Create a child-process environment for one runtime profile.

    External service credentials remain available in both profiles.  Agent API
    credentials are retained only by the public profile; local mode removes
    them even when they were inherited from a developer shell.
    """
    normalized = str(profile).strip().lower()
    if normalized not in VALID_RUNTIME_PROFILES:
        raise ValueError(f"unsupported runtime profile: {profile}")
    output = dict(os.environ if base is None else base)
    if loaded:
        output.update({str(key): str(value) for key, value in loaded.items()})
    if normalized == "public":
        if not public_env_is_valid(output):
            raise ValueError(
                "public profile requires MATERIAL_AGENT_API_KEY or "
                "MATERIAL_AGENT_API_KEYS_JSON"
            )
        output["MATERIAL_AGENT_REQUIRE_AUTH"] = "true"
        output["MATERIAL_AGENT_DEPLOYMENT_MODE"] = "api"
    else:
        for key in AGENT_AUTH_ENV_KEYS:
            output.pop(key, None)
        output["MATERIAL_AGENT_DEPLOYMENT_MODE"] = "local"
    output[RUNTIME_PROFILE_ENV] = normalized
    return output


def _digest_files(root: Path, relative_paths: list[str]) -> str:
    digest = hashlib.sha256()
    for relative in sorted(set(relative_paths)):
        path = root / relative
        if not path.is_file():
            continue
        data = path.read_bytes()
        digest.update(relative.replace(os.sep, "/").encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def _runtime_source_paths(root: Path) -> list[str]:
    paths: list[str] = []
    for directory, suffixes in (
        ("agent", {".py"}),
        ("mcp_servers", {".py"}),
        ("matcurvs_patch", {".py"}),
        ("web", {".html", ".js", ".css"}),
    ):
        base = root / directory
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix not in suffixes:
                continue
            relative = path.relative_to(root)
            if any(
                part in {
                    "__pycache__",
                    "tests",
                    ".pytest_cache",
                    ".ipynb_checkpoints",
                }
                for part in relative.parts
            ):
                continue
            paths.append(str(relative))
    paths.extend([
        "deploy/mcp_registry.json",
        "scripts/run_api.py",
        "scripts/run_mcp_http.py",
        "scripts/ocr_calibration_service.py",
        "scripts/plottracer_service.py",
    ])
    return paths


def build_runtime_fingerprints(root: Path = ROOT) -> dict[str, str]:
    """Hash the code, web assets, and effective runtime configuration."""
    resolved_root = Path(root).resolve()
    source_paths = _runtime_source_paths(resolved_root)
    config_paths = ["config.json", "deploy/mcp_registry.json"]
    return {
        "source_fingerprint": _digest_files(resolved_root, source_paths),
        "configuration_fingerprint": _digest_files(
            resolved_root,
            config_paths,
        ),
    }


def boot_runtime_fingerprints() -> dict[str, str]:
    """Return the fingerprint snapshot captured by this process at startup."""
    global _BOOT_FINGERPRINTS
    if _BOOT_FINGERPRINTS is None:
        _BOOT_FINGERPRINTS = build_runtime_fingerprints(ROOT)
    return dict(_BOOT_FINGERPRINTS)


def runtime_identity(
    *,
    service_version: str,
    contract_fingerprint: str,
) -> dict[str, Any]:
    """Return non-secret process identity used by deployment consistency gates."""
    fingerprints = boot_runtime_fingerprints()
    profile = runtime_profile()
    return {
        "schema_version": RUNTIME_CONTRACT_SCHEMA,
        "profile_schema_version": RUNTIME_PROFILE_SCHEMA,
        "profile": profile,
        "service_version": str(service_version),
        "source_fingerprint": fingerprints["source_fingerprint"],
        "configuration_fingerprint": fingerprints[
            "configuration_fingerprint"
        ],
        "openapi_fingerprint": str(contract_fingerprint),
        "auth_required": profile == "public",
    }


def reset_runtime_fingerprint_cache() -> None:
    """Reset the cached snapshot for tests that construct temporary roots."""
    global _BOOT_FINGERPRINTS
    _BOOT_FINGERPRINTS = None
