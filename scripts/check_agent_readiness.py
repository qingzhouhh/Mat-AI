#!/usr/bin/env python3
"""Check configuration, paths, contracts, MCP imports and model services."""
from __future__ import annotations

import importlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.contracts import (  # noqa: E402
    ArtifactEnvelope,
    TaskContext,
    resolve_within_root,
)


def _health(url: str) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            body = response.read(500).decode("utf-8", errors="replace")
            return {
                "ok": 200 <= response.status < 300,
                "status": response.status,
                "body": body,
            }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _resolve_runtime_path(value: object) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    checks = []
    eln_path = ROOT / config.get("paths", {}).get(
        "eln_db", "data/eln/materials_agent.db"
    )
    eln_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from mcp_servers.eln import _connect as initialize_eln

        initialize_eln().close()
        eln_init = {"ok": True}
    except Exception as exc:
        eln_init = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    jobs_path = Path(
        os.environ.get(
            "MATERIAL_AGENT_JOB_DB",
            str(
                ROOT
                / config.get("paths", {}).get(
                    "jobs_db", "data/jobs/agent_jobs.db"
                )
            ),
        )
    )
    jobs_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from agent.job_store import connect as initialize_jobs

        initialize_jobs(jobs_path).close()
        jobs_init = {"ok": True}
    except Exception as exc:
        jobs_init = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    for name, relative in config.get("paths", {}).items():
        path = ROOT / relative
        checks.append({
            "name": f"path:{name}",
            "ok": path.exists(),
            "path": str(path),
        })
    checks.append({"name": "eln-initialize", **eln_init})
    checks.append({"name": "jobs-initialize", **jobs_init})

    for module in (
        "agent.core",
        "agent.contracts",
        "agent.job_store",
        "agent.artifacts",
        "agent.semantic_retrieval",
        "agent.api",
        "mcp_servers.matcurvs_tool",
        "mcp_servers.document_tool",
        "mcp_servers.materials_calc",
        "mcp_servers.eln",
    ):
        try:
            importlib.import_module(module)
            checks.append({"name": f"import:{module}", "ok": True})
        except Exception as exc:
            checks.append({
                "name": f"import:{module}",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            })

    semantic_dir = ROOT / config.get("retrieval", {}).get(
        "semantic_index_dir", "data/semantic_index_qwen3_0.6b"
    )
    checks.append({
        "name": "semantic-index",
        "ok": (semantic_dir / "metadata.json").is_file()
        and (semantic_dir / "embeddings.npy").is_file(),
        "path": str(semantic_dir),
    })

    matcurvs = config.get("matcurvs", {})
    for name, key in (
        ("production-checkpoint", "foreground_checkpoint"),
        ("axis-checkpoint", "axis_checkpoint"),
        ("legend-checkpoint", "legend_checkpoint"),
    ):
        path = _resolve_runtime_path(matcurvs.get(key, ""))
        checks.append({
            "name": name,
            "ok": bool(path and path.is_file()),
            "path": str(path) if path else "",
        })
    vision_models = matcurvs.get("vision_models") or {}
    if not isinstance(vision_models, dict):
        vision_models = {}
    for name, value in (
        (
            "qwen3-vl",
            vision_models.get("qwen3-vl-4b")
            or "models/Qwen3-VL-4B-Instruct",
        ),
        (
            "qwen2.5-vl",
            vision_models.get("qwen2.5-vl-7b")
            or "models/Qwen2.5-VL-7B-Instruct",
        ),
        (
            "embedding",
            config.get("retrieval", {}).get("embedding_model", ""),
        ),
        (
            "reranker",
            config.get("retrieval", {}).get("reranker_model", ""),
        ),
    ):
        path = _resolve_runtime_path(value)
        index = path / "model.safetensors.index.json" if path else None
        config_file = path / "config.json" if path else None
        checks.append({
            "name": f"model:{name}",
            "ok": bool(
                path
                and path.is_dir()
                and (
                    (index and index.is_file())
                    or (config_file and config_file.is_file())
                )
            ),
            "path": str(path) if path else "",
        })

    context = TaskContext(
        user_id="readiness",
        session_id="readiness-session",
        task_id="readiness-task",
    )
    sample = ArtifactEnvelope.from_file(
        ROOT / "config.json",
        artifact_type="config",
        producer="readiness-check",
        context=context,
    ).to_dict()
    checks.append({
        "name": "artifact-contract",
        "ok": sample["schema_version"] == "1.0" and bool(sample["sha256"]),
        "artifact_id": sample["artifact_id"],
    })

    try:
        resolved = resolve_within_root(
            ROOT / "data" / "uploads",
            "readiness/example.pdf",
        )
        escaped = False
        try:
            resolve_within_root(ROOT / "data" / "uploads", "../escape")
        except ValueError:
            escaped = True
        checks.append({
            "name": "path-boundary",
            "ok": escaped,
            "resolved_example": str(resolved),
        })
    except Exception as exc:
        checks.append({
            "name": "path-boundary",
            "ok": False,
            "error": str(exc),
        })

    base_url = config.get("ollama", {}).get("base_url", "")
    checks.append({
        "name": "llm-health",
        **_health(f"{base_url.rstrip('/')}/health"),
    })

    payload = {
        "ready": all(item.get("ok") for item in checks),
        "root": str(ROOT),
        "checks": checks,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["ready"] else 1)


if __name__ == "__main__":
    main()
