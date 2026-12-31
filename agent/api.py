"""Local FastAPI surface for the durable Agent job state machine."""
# ##20261211 qing.zhou [PROJECT-ONLY]
# 官方 MatCurvs 没有 REST/job/auth/artifact 面。该层不执行像素算法，只管理
# 身份、异步任务、结果下载和 readiness。
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import time
import uuid
import zipfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agent.artifacts import LocalArtifactStore
from agent.contracts import TaskContext
from agent.errors import root_exception
from agent.health_probes import (
    probe_chat_model,
    probe_unix_socket_service,
    read_gpu_integrity_state,
    resolve_runtime_path,
)
from agent.job_store import (
    KNOWN_OPERATIONS,
    OPERATION_RESOURCES,
    JobDataCorrupt,
    active_job_count,
    create_job,
    error_counts,
    get_job,
    get_job_readonly,
    get_job_policy,
    get_stale_after_seconds,
    get_total_deadline_seconds,
    job_counts,
    job_events,
    list_jobs,
    request_cancel,
    stale_running_count,
)
from agent.memory.contracts import (
    MemoryNotFoundError,
    MemoryServiceError,
    MemoryValidationError,
)
from agent.memory.runtime import (
    MemoryRuntimeConfigError,
    decide_runtime_memory_candidate,
    list_runtime_memory_review_queue,
    memory_runtime_status,
    recall_runtime_memory_preview,
    submit_runtime_memory_candidate,
)
from agent.security import (
    Identity,
    RateLimitExceeded,
    RateLimiter,
    authenticate,
)
from agent.request_router import route_batch, route_request
from agent.review_store import (
    REVIEW_DB_PATH,
    decide_review,
    get_review,
    get_review_readonly,
    list_reviews,
    list_reviews_readonly,
)
from agent.review_revision import (
    ReviewRevisionError,
    list_review_revisions_readonly,
    materialize_review_corrections,
)
from agent.runtime_contract import (
    boot_runtime_fingerprints,
    runtime_identity,
)
from agent.secret_safety import redact_text, sanitize_value
from agent.service_queue import queue_summary
from agent.tool_registry import build_runtime_registry
from agent.trace_store import ToolTraceStore, build_trace_chain, sanitize_trace_payload
from agent.workbench import (
    JobWorkbenchReader,
    sanitize_review_record,
    sanitize_review_revision,
)
from agent.sqlite_readonly import ReadOnlyDatabaseUnavailable

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
JOBS_DB = Path(
    os.environ.get(
        "MATERIAL_AGENT_JOB_DB",
        str(ROOT / CONFIG["paths"]["jobs_db"]),
    )
)
WORKBENCH_ARTIFACT_ROOT = ROOT / CONFIG["paths"]["artifacts_dir"]
WORKBENCH_REVIEW_DB = REVIEW_DB_PATH
WORKBENCH_REVIEW_ROOT = ROOT
MCP_REGISTRY = ROOT / "deploy" / "mcp_registry.json"
TRACE_STORE = ToolTraceStore()

app = FastAPI(
    title="Materials Agent API",
    version="0.1.0",
    description="Local durable job API. Authentication is required before remote exposure.",
)
# ##20261220 qing.zhou [PROJECT-ONLY]
# 远程/移动端演示时压缩 Studio HTML 与静态资源；SSE 仍保持未压缩流式输出。
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)
PUBLIC_PATHS = {
    "/health",
    "/ready",
    "/version",
    "/demo",
    "/demo/tools",
    "/chat",
    # Studio 只公开静态 HTML 外壳；页面内的 /v1/* 业务接口仍需 API Key。
    "/studio",
    "/assets/mat-ai-theme.css",
    "/assets/mat-ai-rich-text.js",
    "/assets/mat-ai-research-readiness.js",
    "/assets/mat-ai-access-bootstrap.js",
    "/assets/mat-ai-job-stream.js",
    "/assets/mat-ai-workbench.js",
    "/assets/mat-ai-workbench.css",
}
STATIC_HTML_HEADERS = {
    "Cache-Control": "no-cache, max-age=0, must-revalidate",
}
STATIC_ASSET_HEADERS = {
    "Cache-Control": "public, max-age=300, stale-while-revalidate=60",
}
RATE_LIMITER = RateLimiter()
LOGGER = logging.getLogger("agent.api")

# Capture a process-local source/config snapshot when the server imports the
# application.  A process that survives a code update keeps the older value,
# allowing the deployment consistency gate to detect stale local/public peers.
BOOT_RUNTIME_FINGERPRINTS = boot_runtime_fingerprints()


def _request_id(request: Request) -> str:
    value = request.headers.get("x-request-id")
    if value:
        return value[:128]
    return f"req_{uuid.uuid4().hex}"


def _root_exception(exc: BaseException) -> BaseException:
    return root_exception(exc)


def _error_response(
    request: Request,
    *,
    status_code: int,
    detail: str,
    error_code: str,
    retryable: bool,
    retry_after: int | None = None,
    errors: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None) or _request_id(request)
    headers = {"X-Request-ID": request_id}
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    content: dict[str, Any] = {
        "detail": redact_text(detail),
        "error_code": error_code,
        "request_id": request_id,
        "retryable": retryable,
    }
    if errors:
        content["errors"] = errors
    return JSONResponse(
        status_code=status_code,
        headers=headers,
        content=content,
    )


_VALIDATION_FIELD_LABELS = {
    "message": "问题内容",
    "attachment_path": "附件路径",
    "conversation": "会话历史",
    "role": "消息角色",
    "content": "消息内容",
    "answer_mode": "回答模式",
    "session_id": "会话编号",
    "tool_name": "工具名称",
    "arguments": "工具参数",
    "confirmed": "确认标记",
}


def _validation_error_text(item: dict[str, Any]) -> tuple[str, str]:
    raw_loc = [part for part in item.get("loc", ()) if part != "body"]
    location = ".".join(
        _VALIDATION_FIELD_LABELS.get(str(part), str(part))
        for part in raw_loc
    )
    kind = str(item.get("type") or "validation_error")
    context = item.get("ctx") if isinstance(item.get("ctx"), dict) else {}
    if kind == "string_too_long":
        message = f"长度超过 {context.get('max_length', '上限')} 个字符"
    elif kind == "string_too_short":
        message = f"长度少于 {context.get('min_length', '下限')} 个字符"
    elif kind == "string_type":
        message = "必须是字符串"
    elif kind == "missing":
        message = "为必填项"
    elif kind == "literal_error":
        message = "取值不在允许范围内"
    elif kind == "list_too_long":
        message = f"条目数超过 {context.get('max_length', '上限')}"
    elif kind == "list_type":
        message = "必须是列表"
    else:
        message = str(item.get("msg") or kind)
    return location or "请求参数", message


@app.exception_handler(RequestValidationError)
async def request_validation_exception(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    errors: list[dict[str, Any]] = []
    for raw_item in exc.errors():
        item = raw_item if isinstance(raw_item, dict) else {}
        location, message = _validation_error_text(item)
        errors.append({
            "loc": location,
            "type": str(item.get("type") or "validation_error"),
            "message": message,
        })
    summary = "请求参数校验失败"
    if errors:
        summary += "：" + "；".join(
            f"{item['loc']}{item['message']}" for item in errors[:3]
        )
    return _error_response(
        request,
        status_code=422,
        detail=summary,
        error_code="request_validation_failed",
        retryable=False,
        errors=errors,
    )


@app.middleware("http")
async def require_api_key(request, call_next):
    # ##20261211 qing.zhou [HARD-PATH]
    # 此 middleware 同时是结构化异常边界。数据库暂时错误应返回可重试 503；
    # 未知异常只返回 request_id/error_code，完整 traceback 仅进服务端日志。
    request.state.request_id = _request_id(request)
    try:
        if request.url.path in PUBLIC_PATHS:
            response = await call_next(request)
        else:
            try:
                identity = authenticate(
                    request.headers,
                    requested_user=request.headers.get(
                        "x-user-id", "local-user"
                    ),
                )
                RATE_LIMITER.check(
                    identity.user_id,
                    identity.requests_per_minute,
                )
            except PermissionError as exc:
                response = _error_response(
                    request,
                    status_code=401,
                    detail=str(exc),
                    error_code="authentication_failed",
                    retryable=False,
                )
            except ValueError as exc:
                response = _error_response(
                    request,
                    status_code=400,
                    detail=str(exc),
                    error_code="invalid_request",
                    retryable=False,
                )
            except RateLimitExceeded:
                response = _error_response(
                    request,
                    status_code=429,
                    detail="rate_limit_exceeded",
                    error_code="rate_limit_exceeded",
                    retryable=True,
                    retry_after=1,
                )
            else:
                request.state.identity = identity
                response = await call_next(request)
    except Exception as exc:
        root = _root_exception(exc)
        if isinstance(root, sqlite3.OperationalError):
            LOGGER.exception(
                "database temporarily unavailable request_id=%s",
                request.state.request_id,
            )
            response = _error_response(
                request,
                status_code=503,
                detail="database_temporarily_unavailable",
                error_code="database_unavailable",
                retryable=True,
                retry_after=1,
            )
        elif isinstance(root, JobDataCorrupt):
            LOGGER.error(
                "job data corrupt request_id=%s field=%s",
                request.state.request_id,
                root.field,
                exc_info=(type(root), root, root.__traceback__),
            )
            response = _error_response(
                request,
                status_code=500,
                detail="job_data_corrupt",
                error_code="job_data_corrupt",
                retryable=False,
            )
        else:
            LOGGER.exception(
                "unhandled request failure request_id=%s",
                request.state.request_id,
            )
            response = _error_response(
                request,
                status_code=500,
                detail="internal_server_error",
                error_code="unhandled_exception",
                retryable=False,
            )
    response.headers["X-Request-ID"] = request.state.request_id
    return response


class JobCreate(BaseModel):
    operation: str = Field(min_length=1, max_length=128)
    input: dict[str, Any] = Field(default_factory=dict)
    workflow_id: str | None = None
    resource_class: str | None = None
    priority: int = 100


class ArtifactRegister(BaseModel):
    source_path: str
    artifact_type: str = Field(min_length=1, max_length=128)
    producer: str = "api"
    coordinate_space: str | None = None
    units: dict[str, str] = Field(default_factory=dict)
    confidence: float | None = None
    caveats: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    # Worker 只保留历史前 1200 字符用于指代解析；接口放宽上限可避免长 PDF
    # 或文献摘要作为历史再次提交时触发 422。前端仍会先做历史压缩。
    content: str = Field(min_length=1, max_length=12000)


class ChatCreate(BaseModel):
    message: str = Field(default="", max_length=8000)
    attachment_path: str | None = Field(default=None, max_length=512)
    conversation: list[ChatTurn] = Field(default_factory=list, max_length=12)
    session_id: str = Field(default="chat-session", min_length=1, max_length=128)
    answer_mode: Literal["auto", "deterministic", "knowledge"] = "auto"
    project_id: str | None = Field(
        default=None,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]{1,128}$",
    )


class ChatBatchItem(BaseModel):
    attachment_path: str = Field(min_length=1, max_length=512)
    display_name: str = Field(default="attachment", min_length=1, max_length=255)


class ChatBatchCreate(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    items: list[ChatBatchItem] = Field(min_length=1, max_length=20)
    session_id: str = Field(default="chat-session", min_length=1, max_length=128)
    project_id: str | None = Field(
        default=None,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]{1,128}$",
    )
    answer_mode: Literal[
        "auto", "deterministic", "knowledge"
    ] = "deterministic"
    resume_from_job_id: str | None = Field(default=None, max_length=128)


PaperMode = Literal["auto", "summary", "figures", "full", "figure", "recipe"]


class PaperProcessCreate(BaseModel):
    pdf_path: str = Field(min_length=1, max_length=512)
    mode: PaperMode = "auto"
    figure_label: str | None = Field(default=None, max_length=64)
    page: int | None = Field(default=None, ge=1, le=10000)
    requested_family: str | None = Field(default=None, max_length=64)
    material_task: str | None = Field(default=None, max_length=64)
    max_figures: int = Field(default=12, ge=1, le=50)
    extract_recipe: bool | None = None
    pdf_backend: Literal["pymupdf", "docling_native"] = "pymupdf"
    session_id: str = Field(default="paper-session", min_length=1, max_length=128)


class PaperBatchCreate(BaseModel):
    message: str = Field(default="", max_length=4000)
    items: list[ChatBatchItem] = Field(min_length=1, max_length=20)
    mode: PaperMode = "full"
    figure_label: str | None = Field(default=None, max_length=64)
    requested_family: str | None = Field(default=None, max_length=64)
    material_task: str | None = Field(default=None, max_length=64)
    max_figures: int = Field(default=12, ge=1, le=50)
    extract_recipe: bool | None = None
    pdf_backend: Literal["pymupdf", "docling_native"] = "pymupdf"
    session_id: str = Field(default="paper-batch-session", min_length=1, max_length=128)


class ReviewDecisionRequest(BaseModel):
    decision: Literal["accept", "reject", "request_changes"]
    reviewer: str = Field(default="", max_length=200)
    notes: str = Field(default="", max_length=4000)
    corrections: dict[str, Any] = Field(default_factory=dict)


_MEMORY_IDENTIFIER_PATTERN = r"^[A-Za-z0-9._:@-]{1,128}$"
_MEMORY_STATE_CONFLICT_CODES = frozenset({
    "conflict_resolution_required",
    "invalid_status_transition",
    "source_required",
})


class MemorySourceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: Literal[
        "user_confirmed",
        "job",
        "trace",
        "artifact",
        "eln",
        "literature",
        "materials_database",
        "tool_result",
        "manual",
    ]
    source_id: str = Field(min_length=1, max_length=256)
    locator: str | None = Field(default=None, max_length=512)
    sha256: str | None = Field(default=None, max_length=64)


class MemoryCandidateCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_type: Literal["episodic", "semantic", "procedural"]
    content: str = Field(min_length=1, max_length=12000)
    scope: Literal["user", "project", "session"] = "project"
    project_id: str | None = Field(
        default=None,
        max_length=128,
        pattern=_MEMORY_IDENTIFIER_PATTERN,
    )
    session_id: str | None = Field(
        default=None,
        max_length=128,
        pattern=_MEMORY_IDENTIFIER_PATTERN,
    )
    subject: str = Field(default="", max_length=512)
    predicate: str = Field(default="", max_length=256)
    object: Any = ""
    sources: list[MemorySourceCreate] = Field(
        default_factory=list,
        max_length=64,
    )
    admission_basis: str | None = Field(default=None, max_length=128)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    valid_from: str | None = Field(default=None, max_length=64)
    valid_to: str | None = Field(default=None, max_length=64)
    sensitivity: Literal[
        "public", "user_private", "project_private", "restricted"
    ] = "project_private"


class MemoryDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["accepted", "rejected", "contested"]
    reason: str = Field(min_length=1, max_length=1000)
    admission_basis: str | None = Field(default=None, max_length=128)


class ToolRunCreate(BaseModel):
    tool_name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    confirmed: bool = False
    session_id: str = Field(
        default="tool-session",
        min_length=1,
        max_length=128,
    )


def _identity(request: Request) -> Identity:
    identity = getattr(request.state, "identity", None)
    if identity is None:
        raise HTTPException(401, "authentication_required")
    return identity


def _memory_error_response(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Map Memory failures to a path-free, stable HTTP error contract."""

    if isinstance(exc, MemoryRuntimeConfigError):
        status_code = 409 if exc.code == "memory_disabled" else 503
        return _error_response(
            request,
            status_code=status_code,
            detail=exc.code,
            error_code=exc.code,
            retryable=False,
        )
    if isinstance(exc, MemoryNotFoundError):
        return _error_response(
            request,
            status_code=404,
            detail="memory_not_found",
            error_code="memory_not_found",
            retryable=False,
        )
    if isinstance(exc, MemoryValidationError):
        status_code = 409 if exc.code in _MEMORY_STATE_CONFLICT_CODES else 400
        return _error_response(
            request,
            status_code=status_code,
            detail=exc.detail,
            error_code=exc.code,
            retryable=False,
        )
    if isinstance(exc, MemoryServiceError):
        code = str(exc.code or "memory_error")
        if not code.startswith("memory_"):
            code = f"memory_{code}"
        return _error_response(
            request,
            status_code=503,
            detail=code,
            error_code=code,
            retryable=False,
        )
    if isinstance(exc, (OSError, sqlite3.Error)):
        return _error_response(
            request,
            status_code=503,
            detail="memory_unavailable",
            error_code="memory_unavailable",
            retryable=True,
            retry_after=1,
        )
    raise exc


def _owned_job(
    request: Request,
    job_id: str,
    *,
    include_result: bool = True,
) -> dict[str, Any]:
    identity = _identity(request)
    job = get_job(
        job_id,
        db_path=JOBS_DB,
        include_result=include_result,
    )
    if job is None:
        raise HTTPException(404, "job_not_found")
    if identity.role != "admin" and job["user_id"] != identity.user_id:
        raise HTTPException(404, "job_not_found")
    return job


def _parse_timestamp(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _heartbeat_info(job: dict[str, Any]) -> dict[str, Any]:
    policy = get_job_policy(str(job["operation"]))
    stale_after = get_stale_after_seconds(str(job["operation"]))
    total_deadline = get_total_deadline_seconds(policy)
    now = datetime.now(timezone.utc)
    started_at = _parse_timestamp(job.get("started_at") or job.get("created_at"))
    deadline_at = (
        started_at.timestamp() + total_deadline
        if started_at is not None
        else None
    )
    value = job.get("heartbeat_at")
    if not value:
        return {
            "heartbeat_age_seconds": None,
            "heartbeat_stale_after_seconds": stale_after,
            "stale": job["status"] == "running",
            "total_deadline_seconds": total_deadline,
            "deadline_at": (
                datetime.fromtimestamp(deadline_at, timezone.utc).isoformat()
                if deadline_at is not None
                else None
            ),
            "deadline_remaining_seconds": (
                round(deadline_at - now.timestamp(), 3)
                if deadline_at is not None
                else None
            ),
        }
    heartbeat = _parse_timestamp(value)
    age = (now - heartbeat).total_seconds() if heartbeat is not None else None
    return {
        "heartbeat_age_seconds": (
            round(max(0.0, age), 3) if age is not None else None
        ),
        "heartbeat_stale_after_seconds": stale_after,
        "stale": (
            job["status"] == "running"
            and (age is None or age > stale_after)
        ),
        "total_deadline_seconds": total_deadline,
        "deadline_at": (
            datetime.fromtimestamp(deadline_at, timezone.utc).isoformat()
            if deadline_at is not None
            else None
        ),
        "deadline_remaining_seconds": (
            round(deadline_at - now.timestamp(), 3)
            if deadline_at is not None
            else None
        ),
    }


def _context(
    user_id: str,
    session_id: str,
    request_id: str | None,
    task_id: str | None,
    workflow_id: str | None,
) -> TaskContext:
    resolved_request = request_id or f"req_{uuid.uuid4().hex[:20]}"
    return TaskContext(
        user_id=user_id,
        session_id=session_id,
        task_id=task_id or f"task_{uuid.uuid4().hex[:20]}",
        request_id=resolved_request,
        workflow_id=workflow_id,
    )


_MANAGED_WORKER_CLASSES = {
    "agent-worker-cpu": "cpu",
    "agent-worker-model": "model",
    "agent-worker-vision": "vision",
    "agent-worker-gpu": "gpu",
}


def _worker_command_matches(name: str, command: str) -> bool:
    """Match a worker command to its exact dedicated resource class."""
    expected = _MANAGED_WORKER_CLASSES.get(name)
    if expected is None or "agent.worker" not in command:
        return False
    tokens = command.split()
    classes = {
        tokens[index + 1]
        for index, token in enumerate(tokens[:-1])
        if token == "--resource-class"
    }
    if classes == {expected}:
        return True
    # Compatibility with the old combined worker only.  A dedicated model or
    # vision worker must not make the GPU readiness check pass.
    return expected == "gpu" and classes == {"gpu", "vision", "model"}


def _managed_process_alive(name: str) -> bool:
    pid_dir = Path(
        os.environ.get(
            "MATERIAL_AGENT_PID_DIR",
            str(ROOT / "data" / "runtime" / "pids"),
        )
    ).expanduser()
    pid_file = pid_dir / f"{name}.pid"
    try:
        pid = int(pid_file.read_text().strip())
        os.kill(pid, 0)
        return True
    except (FileNotFoundError, ProcessLookupError, ValueError, PermissionError):
        pass
    # Manual restarts do not always refresh pid files. Fall back to /proc so
    # readiness still reflects the actually running worker.
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            command = (process / "cmdline").read_bytes().replace(
                b"\x00", b" "
            ).decode("utf-8", errors="ignore")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        try:
            process_root = (process / "cwd").resolve()
        except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
            continue
        if process_root != ROOT and ROOT not in process_root.parents:
            continue
        if _worker_command_matches(name, command):
            return True
    return False


def _runtime_service_port(server: dict[str, Any]) -> int:
    """Apply an isolated port binding without rewriting the release file."""
    raw = os.environ.get("MATERIAL_AGENT_MCP_PORTS_JSON", "").strip()
    if raw:
        try:
            mapping = json.loads(raw)
        except json.JSONDecodeError:
            mapping = {}
        name = str(server.get("name") or "")
        configured = mapping.get(name) if isinstance(mapping, dict) else None
        if type(configured) is int and configured > 0:
            return configured
    return int(server["port"])


async def _probe_mcp_http(server: dict[str, Any]) -> dict[str, Any]:
    port = _runtime_service_port(server)
    path = str(server.get("http_path") or "/mcp")
    url = f"http://127.0.0.1:{port}{path}"
    headers = {}
    token = os.environ.get("MATERIAL_AGENT_API_KEY", "").strip()
    if not token:
        raw_keys = os.environ.get("MATERIAL_AGENT_API_KEYS_JSON", "").strip()
        if raw_keys:
            try:
                token = str(next(iter(json.loads(raw_keys))))
            except (StopIteration, TypeError, json.JSONDecodeError):
                token = ""
    if token:
        headers["X-API-Key"] = token
    try:
        async with asyncio.timeout(3.0):
            async with httpx2.AsyncClient(
                headers=headers,
                timeout=3.0,
            ) as http_client:
                async with streamable_http_client(
                    url,
                    http_client=http_client,
                ) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools = await session.list_tools()
        return {"ready": True, "tools": len(tools.tools), "url": url}
    except Exception as exc:
        return {
            "ready": False,
            "tools": 0,
            "url": url,
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
        }


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok"}


async def _build_readiness_report() -> dict[str, Any]:
    matcurvs = CONFIG.get("matcurvs", {})
    registry = json.loads(MCP_REGISTRY.read_text(encoding="utf-8"))
    probes = await asyncio.gather(*[
        _probe_mcp_http(server)
        for server in registry.get("servers", [])
    ])
    mcp_servers = {
        str(server["name"]): probe
        for server, probe in zip(
            registry.get("servers", []),
            probes,
            strict=True,
        )
    }
    all_mcp_ready = bool(mcp_servers) and all(
        bool(item["ready"]) for item in mcp_servers.values()
    )
    ocr_socket = resolve_runtime_path(
        ROOT,
        os.environ.get("MATERIAL_AGENT_OCR_SOCKET")
        or matcurvs.get("paddle_ocr_service_socket")
        or "data/runtime/ocr-paddle.sock",
    )
    plottracer_socket = resolve_runtime_path(
        ROOT,
        os.environ.get("MATERIAL_AGENT_PLOTTRACER_SOCKET")
        or matcurvs.get("plottracer_service_socket")
        or "data/runtime/plottracer.sock",
    )
    gpu_report_path = resolve_runtime_path(
        ROOT,
        os.environ.get(
            "MATERIAL_AGENT_GPU_INTEGRITY_FILE",
            "data/runtime/gpu_integrity.json",
        ),
    )
    chat_probe, ocr_probe, plottracer_probe = await asyncio.gather(
        asyncio.to_thread(probe_chat_model, CONFIG),
        asyncio.to_thread(
            probe_unix_socket_service,
            ocr_socket,
            "ocr-paddle",
        ),
        asyncio.to_thread(
            probe_unix_socket_service,
            plottracer_socket,
            "plottracer",
        ),
    )
    gpu_integrity = read_gpu_integrity_state(gpu_report_path)

    def _runtime_file_exists(value: Any) -> bool:
        path = resolve_runtime_path(ROOT, value)
        return bool(path and path.is_file())

    vision_models = matcurvs.get("vision_models") or {}
    if not isinstance(vision_models, dict):
        vision_models = {}
    vision_model_path = resolve_runtime_path(
        ROOT,
        vision_models.get("qwen3-vl-4b") or "models/Qwen3-VL-4B-Instruct",
    )
    vision_model_present = bool(
        vision_model_path
        and vision_model_path.is_dir()
        and (
            (vision_model_path / "model.safetensors.index.json").is_file()
            or (vision_model_path / "config.json").is_file()
        )
    )
    checks = {
        "index_file": (ROOT / CONFIG["paths"]["index_file"]).is_file(),
        "jobs_dir": JOBS_DB.parent.is_dir(),
        "eln_dir": (ROOT / CONFIG["paths"]["eln_db"]).parent.is_dir(),
        "uploads_dir": (ROOT / CONFIG["paths"]["uploads_dir"]).is_dir(),
        "outputs_dir": (ROOT / CONFIG["paths"]["outputs_dir"]).is_dir(),
        "artifacts_dir": (ROOT / CONFIG["paths"]["artifacts_dir"]).is_dir(),
        "production_checkpoint": _runtime_file_exists(
            matcurvs.get("foreground_checkpoint", "")
        ),
        "axis_checkpoint": _runtime_file_exists(
            matcurvs.get("axis_checkpoint", "")
        ),
        "legend_checkpoint": _runtime_file_exists(
            matcurvs.get("legend_checkpoint", "")
        ),
        "vision_model": vision_model_present,
        "worker_cpu": _managed_process_alive("agent-worker-cpu"),
        "worker_model": _managed_process_alive("agent-worker-model"),
        "worker_vision": _managed_process_alive("agent-worker-vision"),
        "worker_gpu": _managed_process_alive("agent-worker-gpu"),
        "mcp_servers": all_mcp_ready,
        "chat_model": bool(chat_probe.get("ready")),
        "ocr_service": bool(ocr_probe.get("ready")),
        "plottracer_service": bool(plottracer_probe.get("ready")),
    }
    gpu_status = str(gpu_integrity.get("status") or "unknown")
    gpu_failed = gpu_status in {"failed", "error", "allocation_failed"}
    vision_available = (
        checks["vision_model"]
        and checks["worker_vision"]
        and not gpu_failed
    )
    capabilities = {
        "chat": "ok" if checks["chat_model"] else "unavailable",
        "ocr": "ok" if checks["ocr_service"] else "unavailable",
        "plottracer": "ok" if checks["plottracer_service"] else "unavailable",
        "vision": (
            "ok"
            if vision_available
            else "degraded"
            if gpu_failed
            else "unavailable"
        ),
        "mcp": "ok" if all_mcp_ready else "unavailable",
    }
    core_check_names = (
        "index_file",
        "jobs_dir",
        "eln_dir",
        "uploads_dir",
        "outputs_dir",
        "artifacts_dir",
        "production_checkpoint",
        "axis_checkpoint",
        "legend_checkpoint",
        "worker_cpu",
        "worker_model",
        "worker_vision",
        "worker_gpu",
        "mcp_servers",
        "ocr_service",
        "plottracer_service",
    )
    core_ready = all(bool(checks[name]) for name in core_check_names)
    ready = (
        core_ready
        and capabilities["chat"] == "ok"
        and capabilities["vision"] == "ok"
    )
    return {
        "ready": ready,
        "core_ready": core_ready,
        "capabilities": capabilities,
        "checks": checks,
        "mcp_servers": mcp_servers,
        "chat_model": chat_probe,
        "ocr_service": ocr_probe,
        "plottracer_service": plottracer_probe,
        "gpu_integrity": gpu_integrity,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/ready")
async def ready() -> dict[str, Any]:
    """Public minimal readiness contract without internal topology details."""
    report = await _build_readiness_report()
    return {
        "ready": report["ready"],
        "core_ready": report["core_ready"],
        "capabilities": report["capabilities"],
        "gpu_integrity": report["gpu_integrity"]["status"],
    }


@app.get("/v1/diagnostics/readiness")
async def readiness_diagnostics(request: Request) -> dict[str, Any]:
    """Detailed readiness report for authenticated operators."""
    _identity(request)
    return await _build_readiness_report()


@lru_cache(maxsize=1)
def _openapi_contract_fingerprint() -> str:
    schema = app.openapi()
    canonical = json.dumps(
        schema,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@app.get("/version")
def version() -> dict[str, Any]:
    retrieval = CONFIG.get("retrieval", {})
    agent_cfg = CONFIG.get("agent", {})
    configured = ["BM25"]
    if retrieval.get("use_dense"):
        configured.append("dense/RRF")
    if retrieval.get("use_reranker"):
        configured.append("BGE rerank")
    return {
        "agent_api": app.version,
        "planner_model": CONFIG["ollama"]["model"],
        "temperature_fallback": agent_cfg.get("temperature", 0.2),
        "temperature_profiles": agent_cfg.get("temperature_profiles", {}),
        # ##20261215 qing.zhou [PROJECT-ONLY]
        # /version 只报告“配置的检索路径”，不能在没有加载 GPU 组件时宣称
        # dense/rerank 正在运行。每次 search_literature 会在 meta 中返回实际
        # retrieval_mode/dense_available/reranker 和降级原因。
        "retrieval_algorithm": " + ".join(configured),
        "retrieval_runtime_note": "actual path is reported per search_literature result",
        "runtime_contract": runtime_identity(
            service_version=app.version,
            contract_fingerprint=_openapi_contract_fingerprint(),
        ),
    }


@app.get("/v1/xrd/phases")
def xrd_phases(request: Request) -> dict[str, Any]:
    """List local CIF phases and optional Materials Project availability."""
    _identity(request)
    from agent.xrd_phase_db import public_phase_catalog

    return public_phase_catalog()


# ##20261215 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
@app.get("/v1/cif/library")
def cif_library(
    request: Request,
    status: str | None = None,
) -> dict[str, Any]:
    """List uploaded/approved CIFs with provenance and review status."""
    identity = _identity(request)
    from agent.cif_library import CIFLibraryError, list_cif_phases

    try:
        result = list_cif_phases(status=status)
    except CIFLibraryError as exc:
        raise HTTPException(400, f"{exc.code}: {exc.message}") from exc
    if identity.role not in {"admin", "local"}:
        result["items"] = [
            item for item in result.get("items", [])
            if item.get("status") == "approved"
            or item.get("uploaded_by") == identity.user_id
        ]
        result["count"] = len(result["items"])
    return result


@app.post("/v1/cif/upload")
async def upload_cif(
    request: Request,
    file: UploadFile = File(...),
    source: str | None = Form(default=None),
    source_id: str | None = Form(default=None),
    source_url: str | None = Form(default=None),
    license: str | None = Form(default=None),
    phase_name: str | None = Form(default=None),
    notes: str | None = Form(default=None),
) -> dict[str, Any]:
    """Upload an immutable CIF into pending_review; it is not used by XRD yet."""
    identity = _identity(request)
    from agent.cif_library import CIFLibraryError, ingest_cif_bytes

    filename = str(file.filename or "")
    if Path(filename).suffix.lower() != ".cif":
        raise HTTPException(400, "cif_extension_required")
    max_bytes = int(
        os.environ.get("MATERIAL_AGENT_MAX_CIF_BYTES", str(5 * 1024 * 1024))
    )
    buffer = bytearray()
    try:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            buffer.extend(chunk)
            if len(buffer) > max_bytes:
                raise HTTPException(413, "cif_too_large")
    finally:
        await file.close()
    try:
        result = ingest_cif_bytes(
            bytes(buffer),
            original_filename=filename,
            user_id=identity.user_id,
            source=source,
            source_id=source_id,
            source_url=source_url,
            license=license,
            phase_name=phase_name,
            notes=notes,
        )
    except CIFLibraryError as exc:
        raise HTTPException(400, f"{exc.code}: {exc.message}") from exc
    return result


@app.post("/v1/cif/{phase_id}/review")
def review_cif(
    request: Request,
    phase_id: str,
    payload: ReviewDecisionRequest,
) -> dict[str, Any]:
    """Approve or reject an uploaded CIF; only approved CIF enters XRD."""
    identity = _identity(request)
    if identity.role not in {"admin", "local"}:
        raise HTTPException(403, "cif_review_forbidden")
    from agent.cif_library import CIFLibraryError, review_cif_phase

    try:
        updated = review_cif_phase(
            phase_id,
            decision=payload.decision,
            reviewer=payload.reviewer or identity.user_id,
            notes=payload.notes,
            corrections=payload.corrections,
            user_id=identity.user_id,
            is_admin=True,
        )
    except CIFLibraryError as exc:
        raise HTTPException(400, f"{exc.code}: {exc.message}") from exc
    if updated is None:
        raise HTTPException(404, "cif_phase_not_found")
    return {"status": "ok", "cif": updated}


@app.get("/demo/tools", include_in_schema=False)
def tool_demo() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "tool_registry.html",
        headers=STATIC_HTML_HEADERS,
    )


@app.get("/demo", include_in_schema=False)
def operations_demo() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "demo.html",
        headers=STATIC_HTML_HEADERS,
    )


@app.get("/chat", include_in_schema=False)
def chat_demo() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "chat.html",
        headers=STATIC_HTML_HEADERS,
    )


@app.get("/studio", include_in_schema=False)
def studio_demo() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "studio.html",
        headers=STATIC_HTML_HEADERS,
    )


@app.get("/assets/mat-ai-theme.css", include_in_schema=False)
def mat_ai_theme() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "assets" / "mat-ai-theme.css",
        media_type="text/css",
        headers=STATIC_ASSET_HEADERS,
    )


@app.get("/assets/mat-ai-rich-text.js", include_in_schema=False)
def mat_ai_rich_text() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "assets" / "mat-ai-rich-text.js",
        media_type="application/javascript",
        headers=STATIC_ASSET_HEADERS,
    )


@app.get("/assets/mat-ai-research-readiness.js", include_in_schema=False)
def mat_ai_research_readiness() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "assets" / "mat-ai-research-readiness.js",
        media_type="application/javascript",
        headers=STATIC_ASSET_HEADERS,
    )


@app.get("/assets/mat-ai-access-bootstrap.js", include_in_schema=False)
def mat_ai_access_bootstrap() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "assets" / "mat-ai-access-bootstrap.js",
        media_type="application/javascript",
        headers=STATIC_ASSET_HEADERS,
    )


@app.get("/assets/mat-ai-job-stream.js", include_in_schema=False)
def mat_ai_job_stream() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "assets" / "mat-ai-job-stream.js",
        media_type="application/javascript",
        headers=STATIC_ASSET_HEADERS,
    )


@app.get("/assets/mat-ai-workbench.js", include_in_schema=False)
def mat_ai_workbench_js() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "assets" / "mat-ai-workbench.js",
        media_type="application/javascript",
        headers=STATIC_ASSET_HEADERS,
    )


@app.get("/assets/mat-ai-workbench.css", include_in_schema=False)
def mat_ai_workbench_css() -> FileResponse:
    return FileResponse(
        ROOT / "web" / "assets" / "mat-ai-workbench.css",
        media_type="text/css",
        headers=STATIC_ASSET_HEADERS,
    )


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    from agent.retention import policy_from_environment

    store = LocalArtifactStore()
    reviews = list_reviews(limit=1)
    model_summary = getattr(TRACE_STORE, "model_summary", None)
    return {
        "jobs": job_counts(db_path=JOBS_DB),
        "error_classes": error_counts(db_path=JOBS_DB),
        "stale_running": stale_running_count(db_path=JOBS_DB),
        "artifacts": store.count(),
        "reviews": {
            "total": reviews.get("count"),
            "by_status": {
                status: list_reviews(status=status, limit=1).get("count", 0)
                for status in ("pending", "accepted", "rejected", "changes_requested")
            },
        },
        "tool_invocations_24h": TRACE_STORE.summary(since_hours=24.0),
        "model_invocations_24h": (
            model_summary(since_hours=24.0)
            if callable(model_summary)
            else None
        ),
        "service_queues_24h": queue_summary(since_hours=24.0),
        "retention": policy_from_environment(),
    }


@app.get("/metrics/prometheus", include_in_schema=False)
def metrics_prometheus(request: Request) -> Response:
    """Prometheus text exposition for trace, queue and job health."""
    identity = _identity(request)
    user_id = None if identity.role in {"admin", "local"} else identity.user_id
    trace_summary = TRACE_STORE.summary(since_hours=24.0, user_id=user_id)
    model_summary_fn = getattr(TRACE_STORE, "model_summary", None)
    model_summary = (
        model_summary_fn(since_hours=24.0)
        if user_id is None and callable(model_summary_fn)
        else {}
    )
    queues = queue_summary(since_hours=24.0)
    store = LocalArtifactStore()
    reviews = list_reviews(user_id=user_id, limit=1)
    lines = [
        "# HELP mat_ai_jobs_total Jobs by status.",
        "# TYPE mat_ai_jobs_total gauge",
    ]
    for status, count in job_counts(db_path=JOBS_DB).items():
        lines.append(f'mat_ai_jobs_total{{status="{status}"}} {int(count)}')
    lines.extend([
        "# HELP mat_ai_artifacts_total Registered artifacts.",
        "# TYPE mat_ai_artifacts_total gauge",
        f"mat_ai_artifacts_total {store.count()}",
        "# HELP mat_ai_reviews_total Review queue items.",
        "# TYPE mat_ai_reviews_total gauge",
        f"mat_ai_reviews_total {int(reviews.get('count') or 0)}",
        "# HELP mat_ai_tool_duration_ms Tool invocation latency in milliseconds.",
        "# TYPE mat_ai_tool_duration_ms gauge",
    ])
    for tool, item in (trace_summary.get("by_tool") or {}).items():
        safe_tool = str(tool).replace("\\", "\\\\").replace('"', '\\"')
        for quantile, key in (("0.5", "duration_ms_p50"), ("0.95", "duration_ms_p95")):
            value = item.get(key)
            if value is not None:
                lines.append(
                    f'mat_ai_tool_duration_ms{{tool="{safe_tool}",quantile="{quantile}"}} {value}'
                )
        lines.append(
            f'mat_ai_tool_degraded_rate{{tool="{safe_tool}"}} {item.get("degraded_rate", 0.0)}'
        )
        lines.append(
            f'mat_ai_tool_failure_rate{{tool="{safe_tool}"}} {item.get("failure_rate", 0.0)}'
        )
        lines.append(
            f'mat_ai_tool_review_rate{{tool="{safe_tool}"}} {item.get("review_rate", 0.0)}'
        )
        lines.append(
            f'mat_ai_tool_cache_hit_rate{{tool="{safe_tool}"}} {item.get("cache_hit_rate", 0.0)}'
        )
    lines.extend([
        "# HELP mat_ai_service_queue_wait_ms Shared service admission wait in milliseconds.",
        "# TYPE mat_ai_service_queue_wait_ms gauge",
    ])
    for service, item in (queues.get("services") or {}).items():
        safe_service = str(service).replace("\\", "\\\\").replace('"', '\\"')
        for quantile, key in (("0.5", "wait_ms_p50"), ("0.95", "wait_ms_p95")):
            value = item.get(key)
            if value is not None:
                lines.append(
                    f'mat_ai_service_queue_wait_ms{{service="{safe_service}",quantile="{quantile}"}} {value}'
                )
        lines.append(
            f'mat_ai_service_queue_timeout_rate{{service="{safe_service}"}} {item.get("queue_timeout_rate", 0.0)}'
        )
    if model_summary.get("inference_calls"):
        for quantile, key in (("0.5", "latency_ms_p50"), ("0.95", "latency_ms_p95")):
            value = model_summary.get(key)
            if value is not None:
                lines.append(
                    f'mat_ai_model_inference_duration_ms{{quantile="{quantile}"}} {value}'
                )
        for metric, key in (
            ("cache_hit_rate", "cache_hit_rate"),
            ("fallback_rate", "fallback_rate"),
            ("error_rate", "error_rate"),
            ("review_rate", "review_rate"),
        ):
            value = model_summary.get(key)
            if value is not None:
                lines.append(f"mat_ai_model_{metric} {value}")
    return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


@app.get("/v1/operations")
def operations(request: Request) -> dict[str, Any]:
    identity = _identity(request)
    output = []
    for operation in sorted(KNOWN_OPERATIONS):
        if operation.startswith("debug.") and identity.role == "user":
            continue
        if (
            operation in {
                "model.finetune",
                "model.instance.dataset.build",
                "model.instance.review_queue.build",
                "model.instance.auxiliary.train",
                "model.instance.embedding.train",
                "model.instance.evaluate",
                "model.union.dataset.build",
                "model.candidate.router.train",
            }
            and identity.role == "user"
        ):
            continue
        policy = get_job_policy(operation)
        output.append({
            "operation": operation,
            "resource_class": OPERATION_RESOURCES.get(operation, "cpu"),
            "timeout_seconds": policy.timeout_seconds,
            "max_attempts": policy.max_attempts,
            "retry_backoff_seconds": policy.retry_backoff_seconds,
            "total_deadline_seconds": get_total_deadline_seconds(policy),
            "stale_after_seconds": get_stale_after_seconds(operation),
            "retryable_classes": sorted(
                policy.retryable_classes
            ),
        })
    return {"operations": output}


@app.get("/v1/mcp/registry")
async def mcp_registry(request: Request) -> dict[str, Any]:
    _identity(request)
    if not MCP_REGISTRY.is_file():
        raise HTTPException(404, "mcp_registry_not_found")
    return await build_runtime_registry(MCP_REGISTRY)


@app.get("/v1/traces/{trace_id}", response_model=None)
def tool_trace(request: Request, trace_id: str) -> dict[str, Any] | JSONResponse:
    identity = _identity(request)
    owner = (
        None
        if identity.role in {"admin", "local"}
        else identity.user_id
    )
    try:
        table_getter = getattr(TRACE_STORE, "readonly_tables", None)
        tables = table_getter() if callable(table_getter) else None

        invocations: list[dict[str, Any]] = []
        if tables is None or "tool_invocations" in tables:
            read_getter = getattr(TRACE_STORE, "get_trace_readonly", None)
            if callable(read_getter):
                invocations = read_getter(trace_id, user_id=owner)
            else:
                invocations = TRACE_STORE.get_trace(trace_id, user_id=owner)

        model_trace = None
        if tables is None or "model_invocations" in tables:
            read_model_getter = getattr(
                TRACE_STORE,
                "get_model_trace_readonly",
                None,
            )
            if callable(read_model_getter):
                model_trace = read_model_getter(trace_id, user_id=owner)
            elif identity.role in {"admin", "local"}:
                model_getter = getattr(TRACE_STORE, "get_model_trace", None)
                if callable(model_getter):
                    model_trace = model_getter(trace_id)
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error):
        return _error_response(
            request,
            status_code=503,
            detail="trace_store_unavailable",
            error_code="trace_store_unavailable",
            retryable=True,
            retry_after=1,
        )

    if not invocations and model_trace is None:
        raise HTTPException(404, "trace_not_found")

    truncated = len(invocations) > 500
    safe_invocations = sanitize_trace_payload(
        invocations[:500],
        max_items=500,
        text_limit=500,
    )
    if not isinstance(safe_invocations, list):
        safe_invocations = []
    payload = {
        "trace_id": trace_id,
        "invocations": safe_invocations,
        "chain": build_trace_chain(safe_invocations),
        "invocations_truncated": truncated,
    }
    if model_trace is not None:
        payload["model_trace"] = sanitize_trace_payload(
            model_trace,
            max_depth=6,
            max_items=80,
            text_limit=500,
        )
    return payload


@app.post("/v1/jobs")
def submit_job(
    request: Request,
    payload: JobCreate,
    x_user_id: str = Header(default="local-user"),
    x_session_id: str = Header(default="local-session"),
    x_request_id: str | None = Header(default=None),
    x_task_id: str | None = Header(default=None),
) -> dict[str, Any]:
    return _submit_job_internal(
        request,
        payload,
        x_user_id=x_user_id,
        x_session_id=x_session_id,
        x_request_id=x_request_id,
        x_task_id=x_task_id,
    )


def _submit_job_internal(
    request: Request,
    payload: JobCreate,
    *,
    x_user_id: str,
    x_session_id: str,
    x_request_id: str | None,
    x_task_id: str | None,
    internal_resource_class: str | None = None,
    internal_priority: int | None = None,
) -> dict[str, Any]:
    identity = _identity(request)
    if payload.operation not in KNOWN_OPERATIONS:
        raise HTTPException(400, "unsupported_operation")
    if payload.operation.startswith("debug.") and identity.role == "user":
        raise HTTPException(403, "debug_operation_forbidden")
    if payload.operation == "model.finetune" and identity.role == "user":
        raise HTTPException(403, "model_training_forbidden")
    if (
        payload.operation == "model.instance.dataset.build"
        and identity.role == "user"
    ):
        raise HTTPException(403, "model_training_forbidden")
    if (
        payload.operation == "model.instance.review_queue.build"
        and identity.role == "user"
    ):
        raise HTTPException(403, "model_training_forbidden")
    if (
        payload.operation == "model.instance.auxiliary.train"
        and identity.role == "user"
    ):
        raise HTTPException(403, "model_training_forbidden")
    if (
        payload.operation == "model.instance.embedding.train"
        and identity.role == "user"
    ):
        raise HTTPException(403, "model_training_forbidden")
    if payload.operation == "model.instance.evaluate" and identity.role == "user":
        raise HTTPException(403, "model_evaluation_forbidden")
    if payload.operation == "model.union.dataset.build" and identity.role == "user":
        raise HTTPException(403, "model_training_forbidden")
    if (
        payload.operation == "model.candidate.router.train"
        and identity.role == "user"
    ):
        raise HTTPException(403, "model_evaluation_forbidden")
    resolved_priority = (
        int(internal_priority)
        if internal_priority is not None
        else int(payload.priority)
    )
    if not -1000 <= resolved_priority <= 1000:
        raise HTTPException(400, "priority_out_of_range")
    if payload.resource_class and identity.role not in {"admin", "local"}:
        raise HTTPException(403, "resource_class_override_forbidden")
    if (
        internal_priority is None
        and payload.priority != 100
        and identity.role not in {"admin", "local"}
    ):
        raise HTTPException(403, "priority_override_forbidden")
    input_bytes = len(
        json.dumps(payload.input, ensure_ascii=False).encode("utf-8")
    )
    if input_bytes > int(
        os.environ.get("MATERIAL_AGENT_MAX_INPUT_BYTES", "65536")
    ):
        raise HTTPException(413, "input_payload_too_large")
    max_active = int(
        os.environ.get("MATERIAL_AGENT_MAX_ACTIVE_JOBS", "4")
    )
    if active_job_count(
        user_id=identity.user_id,
        db_path=JOBS_DB,
    ) >= max_active:
        raise HTTPException(429, "active_job_quota_exceeded")
    context = _context(
        identity.user_id,
        x_session_id,
        x_request_id,
        x_task_id,
        payload.workflow_id,
    )
    try:
        return create_job(
            context,
            payload.operation,
            payload.input,
            resource_class=(
                internal_resource_class or payload.resource_class
            ),
            priority=resolved_priority,
            db_path=JOBS_DB,
        )
    except Exception as exc:
        status_code = 409 if str(exc) == "request_id_conflict" else 400
        raise HTTPException(status_code, str(exc)) from exc


@app.post("/v1/chat")
def submit_chat(
    request: Request,
    payload: ChatCreate,
    x_user_id: str = Header(default="local-user"),
    x_session_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> dict[str, Any]:
    if not payload.message.strip() and not payload.attachment_path:
        raise HTTPException(400, "message_or_attachment_required")
    session_id = x_session_id or payload.session_id
    route = route_request(
        payload.message,
        payload.attachment_path,
        payload.answer_mode,
    )
    if route.get("route") == "attachment_required":
        raise HTTPException(400, "attachment_required")
    chat_input = {
        "message": payload.message,
        "attachment_path": payload.attachment_path,
        "answer_mode": payload.answer_mode,
        "route_hint": route,
        "conversation": [
            turn.model_dump() for turn in payload.conversation
        ],
    }
    if payload.project_id:
        chat_input["project_id"] = payload.project_id
    job_payload = JobCreate(
        operation="agent.chat",
        workflow_id=f"chat_{uuid.uuid4().hex[:12]}",
        input=chat_input,
    )
    return _submit_job_internal(
        request,
        job_payload,
        x_user_id=x_user_id,
        x_session_id=session_id,
        x_request_id=x_request_id,
        x_task_id=None,
        internal_resource_class=route["resource_class"],
        internal_priority=200,
    )


@app.post("/v1/chat/batch")
def submit_chat_batch(
    request: Request,
    payload: ChatBatchCreate,
    x_user_id: str = Header(default="local-user"),
    x_session_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> dict[str, Any]:
    session_id = x_session_id or payload.session_id
    items = [item.model_dump() for item in payload.items]
    route = route_batch(items, payload.answer_mode, payload.message)
    batch_input = {
        "message": payload.message,
        "items": items,
        "answer_mode": payload.answer_mode,
        "resume_from_job_id": payload.resume_from_job_id,
        "route_hint": route,
    }
    if payload.project_id:
        batch_input["project_id"] = payload.project_id
    job_payload = JobCreate(
        operation="agent.batch",
        workflow_id=f"batch_{uuid.uuid4().hex[:12]}",
        input=batch_input,
    )
    return _submit_job_internal(
        request,
        job_payload,
        x_user_id=x_user_id,
        x_session_id=session_id,
        x_request_id=x_request_id,
        x_task_id=None,
        internal_resource_class=route["resource_class"],
        internal_priority=60,
    )


@app.post("/v1/papers/process")
def submit_paper_process(
    request: Request,
    payload: PaperProcessCreate,
    x_user_id: str = Header(default="local-user"),
    x_session_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> dict[str, Any]:
    session_id = x_session_id or payload.session_id
    job_payload = JobCreate(
        operation="paper.process",
        workflow_id=f"paper_{uuid.uuid4().hex[:12]}",
        input={
            "pdf_path": payload.pdf_path,
            "mode": payload.mode,
            "figure_label": payload.figure_label,
            "page": payload.page,
            "requested_family": payload.requested_family,
            "material_task": payload.material_task,
            "max_figures": payload.max_figures,
            "extract_recipe": payload.extract_recipe,
            "pdf_backend": payload.pdf_backend,
        },
    )
    return _submit_job_internal(
        request,
        job_payload,
        x_user_id=x_user_id,
        x_session_id=session_id,
        x_request_id=x_request_id,
        x_task_id=None,
        internal_resource_class="vision",
        internal_priority=80,
    )


@app.post("/v1/papers/batch")
def submit_paper_batch(
    request: Request,
    payload: PaperBatchCreate,
    x_user_id: str = Header(default="local-user"),
    x_session_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> dict[str, Any]:
    session_id = x_session_id or payload.session_id
    items = [item.model_dump() for item in payload.items]
    job_payload = JobCreate(
        operation="paper.batch",
        workflow_id=f"paper_batch_{uuid.uuid4().hex[:12]}",
        input={
            "message": payload.message,
            "items": items,
            "mode": payload.mode,
            "figure_label": payload.figure_label,
            "requested_family": payload.requested_family,
            "material_task": payload.material_task,
            "max_figures": payload.max_figures,
            "extract_recipe": payload.extract_recipe,
            "pdf_backend": payload.pdf_backend,
        },
    )
    return _submit_job_internal(
        request,
        job_payload,
        x_user_id=x_user_id,
        x_session_id=session_id,
        x_request_id=x_request_id,
        x_task_id=None,
        internal_resource_class="vision",
        internal_priority=60,
    )


@app.post("/v1/tools/run", response_model=None)
def submit_tool_run(
    request: Request,
    payload: ToolRunCreate,
    x_user_id: str = Header(default="local-user"),
    x_session_id: str | None = Header(default=None),
    x_request_id: str | None = Header(default=None),
) -> dict[str, Any] | JSONResponse:
    from agent.tool_contracts import requires_explicit_confirmation
    from agent.tool_registry import load_tool_contracts

    contract = load_tool_contracts().get(payload.tool_name)
    if contract is None:
        return _error_response(
            request,
            status_code=404,
            detail="unknown_tool",
            error_code="unknown_tool",
            retryable=False,
        )
    if requires_explicit_confirmation(contract) and not payload.confirmed:
        return _error_response(
            request,
            status_code=409,
            detail=(
                "该工具会修改受治理数据，必须先显式确认目标与参数后再执行。"
            ),
            error_code="confirmation_required",
            retryable=False,
            errors=[{
                "loc": "confirmed",
                "type": "confirmation_required",
                "message": "requires explicit confirmation",
            }],
        )
    session_id = x_session_id or payload.session_id
    job_payload = JobCreate(
        operation="tool.run",
        workflow_id=f"tool_{uuid.uuid4().hex[:12]}",
        input={
            "tool_name": payload.tool_name,
            "arguments": payload.arguments,
            "confirmed": bool(payload.confirmed),
        },
    )
    return submit_job(
        request,
        job_payload,
        x_user_id=x_user_id,
        x_session_id=session_id,
        x_request_id=x_request_id,
        x_task_id=None,
    )


@app.get("/v1/jobs")
def jobs(
    request: Request,
    x_user_id: str = Header(default="local-user"),
    status: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    identity = _identity(request)
    return {
        "jobs": list_jobs(
            user_id=identity.user_id,
            status=status,
            limit=limit,
            db_path=JOBS_DB,
        )
    }


@app.get("/v1/jobs/{job_id}")
def job_detail(
    request: Request,
    job_id: str,
    include_result: bool = True,
) -> dict[str, Any]:
    job = _owned_job(
        request,
        job_id,
        include_result=include_result,
    )
    return {
        "job": job,
        **_heartbeat_info(job),
        "events": job_events(
            job_id,
            db_path=JOBS_DB,
        ),
    }


@app.get("/v1/jobs/{job_id}/workbench", response_model=None)
def job_workbench(
    request: Request,
    job_id: str,
    event_limit: int = Query(default=50, ge=1, le=200),
    artifact_limit: int = Query(default=50, ge=1, le=100),
    trace_limit: int = Query(default=20, ge=1, le=50),
    review_limit: int = Query(default=50, ge=1, le=100),
) -> dict[str, Any] | JSONResponse:
    """Read-only aggregation of persisted evidence for one visible Job."""
    identity = _identity(request)
    try:
        job = get_job_readonly(job_id, db_path=JOBS_DB)
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error):
        return _error_response(
            request,
            status_code=503,
            detail="job_store_unavailable",
            error_code="job_store_unavailable",
            retryable=True,
            retry_after=1,
        )
    if job is None or (
        identity.role != "admin"
        and str(job.get("user_id")) != identity.user_id
    ):
        return _error_response(
            request,
            status_code=404,
            detail="job_not_found",
            error_code="job_not_found",
            retryable=False,
        )
    return JobWorkbenchReader(
        job_db_path=JOBS_DB,
        artifact_root=WORKBENCH_ARTIFACT_ROOT,
        trace_db_path=TRACE_STORE.db_path,
        review_db_path=WORKBENCH_REVIEW_DB,
        review_root=WORKBENCH_REVIEW_ROOT,
    ).build(
        job,
        event_limit=event_limit,
        artifact_limit=artifact_limit,
        trace_limit=trace_limit,
        review_limit=review_limit,
    )


@app.get("/v1/jobs/{job_id}/result")
def job_result(request: Request, job_id: str) -> dict[str, Any]:
    job = _owned_job(request, job_id)
    return {
        "job_id": job_id,
        "status": job["status"],
        "result": job["result_json"],
        "error_code": job["error_code"],
        "error_class": job["error_class"],
        "error_detail": job["error_detail"],
        "cancel_requested": job["cancel_requested"],
        "attempt_count": job["attempt_count"],
        "max_attempts": job["max_attempts"],
        **_heartbeat_info(job),
    }


@app.get("/v1/jobs/{job_id}/events")
async def job_event_stream(
    request: Request,
    job_id: str,
    after_event_id: int = 0,
    x_user_id: str = Header(default="local-user"),
) -> StreamingResponse:
    """Stream durable job events and state changes as Server-Sent Events."""
    _owned_job(request, job_id, include_result=False)
    last_event_id = max(0, int(after_event_id))

    async def event_generator():
        nonlocal last_event_id
        last_status_signature = ""
        heartbeat_at = time.monotonic()
        while True:
            if await request.is_disconnected():
                break
            rows = await run_in_threadpool(
                job_events,
                job_id,
                after_event_id=last_event_id,
                db_path=JOBS_DB,
            )
            for row in rows:
                event_id = int(row["event_id"])
                if event_id <= last_event_id:
                    continue
                if row["event_type"] == "progress":
                    state_payload = row.get("payload_json") or {}
                    if isinstance(state_payload, dict):
                        state_payload.setdefault("job_id", job_id)
                        last_status_signature = json.dumps(
                            state_payload,
                            sort_keys=True,
                            ensure_ascii=False,
                        )
                    yield (
                        f"id: {event_id}\n"
                        "event: status\n"
                        f"data: {json.dumps(state_payload, ensure_ascii=False)}\n\n"
                    )
                    last_event_id = event_id
                    continue
                if row["event_type"] == "answer_delta":
                    delta_payload = row.get("payload_json") or {}
                    if not isinstance(delta_payload, dict):
                        delta_payload = {}
                    delta_payload = {
                        "job_id": job_id,
                        **delta_payload,
                    }
                    yield (
                        f"id: {event_id}\n"
                        "event: answer_delta\n"
                        f"data: {json.dumps(delta_payload, ensure_ascii=False)}\n\n"
                    )
                    last_event_id = event_id
                    continue
                payload = {
                    "job_id": job_id,
                    "event": row["event_type"],
                    "payload": row.get("payload_json") or {},
                    "created_at": row.get("created_at"),
                }
                yield (
                    f"id: {event_id}\n"
                    f"event: job_event\n"
                    f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                )
                last_event_id = event_id

            job = await run_in_threadpool(
                get_job,
                job_id,
                db_path=JOBS_DB,
                include_result=False,
            )
            if job is None:
                break
            state = {
                "job_id": job_id,
                "status": job["status"],
                "progress": job.get("progress", 0.0),
                "attempt_count": job.get("attempt_count", 0),
                "max_attempts": job.get("max_attempts", 1),
                "checkpoint": job.get("checkpoint_json") or {},
                "error_code": job.get("error_code"),
                "error_detail": job.get("error_detail"),
            }
            signature = json.dumps(state, sort_keys=True, ensure_ascii=False)
            if signature != last_status_signature:
                yield (
                    "event: status\n"
                    f"data: {json.dumps(state, ensure_ascii=False)}\n\n"
                )
                last_status_signature = signature

            if job["status"] in {"succeeded", "failed", "cancelled"}:
                complete = await run_in_threadpool(
                    get_job,
                    job_id,
                    db_path=JOBS_DB,
                    include_result=True,
                )
                result = (complete or {}).get("result_json") or {}
                yield (
                    "event: result\n"
                    f"data: {json.dumps(result, ensure_ascii=False)}\n\n"
                )
                yield (
                    "event: done\n"
                    f"data: {json.dumps({'status': job['status'], 'job_id': job_id}, ensure_ascii=False)}\n\n"
                )
                break
            if time.monotonic() - heartbeat_at >= 15:
                yield ": keep-alive\n\n"
                heartbeat_at = time.monotonic()
            # Low-latency single-host SSE. Each active stream performs one small
            # indexed SQLite read; 100 ms avoids adding half a second of visual
            # delay after the worker has already completed the job.
            await asyncio.sleep(0.1)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str) -> dict[str, Any]:
    _owned_job(request, job_id)
    try:
        return request_cancel(
            job_id,
            db_path=JOBS_DB,
        )
    except KeyError as exc:
        raise HTTPException(404, "job_not_found") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/v1/reviews", response_model=None)
def get_review_queue(
    request: Request,
    status: str | None = None,
    job_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any] | JSONResponse:
    identity = _identity(request)
    owner = None if identity.role == "admin" else identity.user_id
    try:
        listed = list_reviews_readonly(
            user_id=owner,
            job_id=job_id,
            status=status,
            limit=limit,
            offset=offset,
            db_path=WORKBENCH_REVIEW_DB,
        )
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error):
        return _error_response(
            request,
            status_code=503,
            detail="review_store_unavailable",
            error_code="review_store_unavailable",
            retryable=True,
            retry_after=1,
        )
    listed["items"] = [
        sanitize_review_record(item)
        for item in listed.get("items", [])
        if isinstance(item, dict)
    ]
    return listed


def _read_visible_review(
    request: Request,
    review_id: str,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    identity = _identity(request)
    try:
        review = get_review_readonly(
            review_id,
            db_path=WORKBENCH_REVIEW_DB,
        )
    except (ReadOnlyDatabaseUnavailable, sqlite3.Error):
        return None, _error_response(
            request,
            status_code=503,
            detail="review_store_unavailable",
            error_code="review_store_unavailable",
            retryable=True,
            retry_after=1,
        )
    if review is None or (
        identity.role != "admin"
        and str(review.get("user_id")) != identity.user_id
    ):
        raise HTTPException(404, "review_not_found")
    return review, None


def _review_revisions(
    review_id: str,
) -> tuple[list[dict[str, Any]], int]:
    revision_page = list_review_revisions_readonly(
        review_id,
        root=WORKBENCH_REVIEW_ROOT,
    )
    artifact_store = LocalArtifactStore(
        WORKBENCH_ARTIFACT_ROOT,
        create_root=False,
    )
    revisions = [
        sanitize_review_revision(item, artifact_store=artifact_store)
        for item in revision_page.get("items", [])
        if isinstance(item, dict)
    ]
    return revisions, int(revision_page.get("corrupt") or 0)


@app.get("/v1/reviews/{review_id}", response_model=None)
def read_review(
    request: Request,
    review_id: str,
) -> dict[str, Any] | JSONResponse:
    review, error = _read_visible_review(request, review_id)
    if error is not None:
        return error
    try:
        revisions, corrupt = _review_revisions(review_id)
    except ReviewRevisionError as exc:
        raise HTTPException(400, f"{exc.code}: {exc.message}") from exc
    return {
        "review": sanitize_review_record(review),
        "revisions": revisions,
        "revision_scan": {
            "status": "partial" if corrupt else "ok",
            "corrupt": corrupt,
        },
    }


@app.get("/v1/reviews/{review_id}/revisions", response_model=None)
def read_review_revisions(
    request: Request,
    review_id: str,
) -> dict[str, Any] | JSONResponse:
    _review, error = _read_visible_review(request, review_id)
    if error is not None:
        return error
    try:
        revisions, corrupt = _review_revisions(review_id)
    except ReviewRevisionError as exc:
        raise HTTPException(400, f"{exc.code}: {exc.message}") from exc
    return {
        "review_id": review_id,
        "revisions": revisions,
        "corrupt": corrupt,
        "status": "partial" if corrupt else "ok",
    }


@app.post("/v1/reviews/{review_id}/decision")
def submit_review_decision(
    request: Request,
    review_id: str,
    payload: ReviewDecisionRequest,
) -> dict[str, Any]:
    identity = _identity(request)
    existing = get_review(review_id, db_path=WORKBENCH_REVIEW_DB)
    if existing is None or (
        identity.role != "admin"
        and str(existing.get("user_id")) != identity.user_id
    ):
        raise HTTPException(404, "review_not_found")
    if existing.get("scope") == "cif_phase" and identity.role not in {
        "admin", "local"
    }:
        raise HTTPException(403, "cif_review_forbidden")
    revision = None
    # ##20261220 qing.zhou [PROJECT-ONLY] [HUMAN-IN-THE-LOOP]
    # Validate and materialize non-CIF corrections before recording the review
    # decision.  An invalid parent file or correction schema therefore cannot
    # leave a half-applied decision in the review queue.
    if (
        payload.decision != "reject"
        and payload.corrections
        and existing.get("scope") != "cif_phase"
    ):
        try:
            revision = materialize_review_corrections(
                existing,
                payload.corrections,
                reviewer=payload.reviewer or identity.user_id,
                root=WORKBENCH_REVIEW_ROOT,
            )
        except ReviewRevisionError as exc:
            raise HTTPException(400, f"{exc.code}: {exc.message}") from exc
    review = decide_review(
        review_id,
        decision=payload.decision,
        reviewer=payload.reviewer or identity.user_id,
        notes=payload.notes,
        corrections=payload.corrections,
        user_id=identity.user_id,
        is_admin=identity.role == "admin",
        db_path=WORKBENCH_REVIEW_DB,
    )
    if review is None:
        raise HTTPException(404, "review_not_found")
    if review.get("scope") == "cif_phase":
        from agent.cif_library import CIFLibraryError, sync_cif_decision_from_review

        try:
            sync_cif_decision_from_review(
                review,
                decision=payload.decision,
                reviewer=payload.reviewer or identity.user_id,
                notes=payload.notes,
                corrections=payload.corrections,
                user_id=identity.user_id,
                is_admin=identity.role in {"admin", "local"},
            )
        except CIFLibraryError as exc:
            raise HTTPException(400, f"{exc.code}: {exc.message}") from exc
    return {
        "status": "ok",
        "review": sanitize_review_record(review),
        "correction_revision": (
            sanitize_review_revision(
                revision,
                artifact_store=LocalArtifactStore(
                    WORKBENCH_ARTIFACT_ROOT,
                    create_root=False,
                ),
            )
            if isinstance(revision, dict)
            else None
        ),
    }


@app.get("/v1/memory/status", response_model=None)
def get_memory_status(request: Request) -> dict[str, Any]:
    """Return opt-in Memory state and policy without exposing its DB path."""

    _identity(request)
    return sanitize_value(memory_runtime_status(), max_depth=6, max_items=100)


@app.post("/v1/memory/candidates", response_model=None)
def submit_memory_candidate(
    request: Request,
    payload: MemoryCandidateCreate,
) -> dict[str, Any] | JSONResponse:
    """Submit an explicit Memory candidate; this never auto-admits it."""

    identity = _identity(request)
    try:
        result = submit_runtime_memory_candidate(
            user_id=identity.user_id,
            memory_type=payload.memory_type,
            content=payload.content,
            sources=[source.model_dump() for source in payload.sources],
            scope=payload.scope,
            project_id=payload.project_id,
            session_id=payload.session_id,
            subject=payload.subject,
            predicate=payload.predicate,
            object=payload.object,
            admission_basis=payload.admission_basis,
            confidence=payload.confidence,
            valid_from=payload.valid_from,
            valid_to=payload.valid_to,
            sensitivity=payload.sensitivity,
        )
    except (
        MemoryRuntimeConfigError,
        MemoryServiceError,
        OSError,
        sqlite3.Error,
    ) as exc:
        return _memory_error_response(request, exc)

    memory = result.get("memory") if isinstance(result, dict) else None
    memory_status = (
        str(memory.get("status") or "candidate")
        if isinstance(memory, dict)
        else "candidate"
    )
    review_status = (
        "pending_human_review"
        if memory_status == "candidate"
        else memory_status
    )
    return sanitize_value(
        {
            "schema_version": "mat-ai/memory-candidate-api/v1",
            "created": bool(result.get("created")),
            "merged_source_count": int(result.get("merged_source_count") or 0),
            "review_status": review_status,
            "review_store_linked": False,
            "memory_is_evidence": False,
            "requires_evidence_recheck": True,
            "memory": memory,
        },
        max_depth=12,
        max_items=500,
    )


@app.get("/v1/memory/review-queue", response_model=None)
def get_memory_review_queue(
    request: Request,
    project_id: str | None = Query(
        default=None,
        max_length=128,
        pattern=_MEMORY_IDENTIFIER_PATTERN,
    ),
    session_id: str | None = Query(
        default=None,
        max_length=128,
        pattern=_MEMORY_IDENTIFIER_PATTERN,
    ),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any] | JSONResponse:
    """Return the current caller's Memory-side pending-review view."""

    identity = _identity(request)
    try:
        queue = list_runtime_memory_review_queue(
            user_id=identity.user_id,
            project_id=project_id,
            session_id=session_id,
            limit=limit,
        )
    except (
        MemoryRuntimeConfigError,
        MemoryServiceError,
        OSError,
        sqlite3.Error,
    ) as exc:
        return _memory_error_response(request, exc)
    return sanitize_value(queue, max_depth=12, max_items=500)


@app.post("/v1/memory/candidates/{memory_id}/decision", response_model=None)
def submit_memory_decision(
    request: Request,
    memory_id: str,
    payload: MemoryDecisionRequest,
) -> dict[str, Any] | JSONResponse:
    """Apply an explicit Memory-side human review decision for the caller."""

    identity = _identity(request)
    if not payload.reason.strip():
        return _error_response(
            request,
            status_code=400,
            detail="reason_required",
            error_code="missing_reason",
            retryable=False,
        )
    try:
        memory = decide_runtime_memory_candidate(
            memory_id,
            user_id=identity.user_id,
            actor=identity.user_id,
            decision=payload.decision,
            reason=payload.reason,
            admission_basis=payload.admission_basis,
        )
    except (
        MemoryRuntimeConfigError,
        MemoryServiceError,
        OSError,
        sqlite3.Error,
    ) as exc:
        return _memory_error_response(request, exc)
    return sanitize_value(
        {
            "schema_version": "mat-ai/memory-decision-api/v1",
            "actor": identity.user_id,
            "review_store_linked": False,
            "memory_is_evidence": False,
            "requires_evidence_recheck": True,
            "memory": memory,
        },
        max_depth=12,
        max_items=500,
    )


@app.get("/v1/memory/recall", response_model=None)
def preview_memory_recall(
    request: Request,
    query: str = Query(min_length=1, max_length=2000),
    project_id: str | None = Query(
        default=None,
        max_length=128,
        pattern=_MEMORY_IDENTIFIER_PATTERN,
    ),
    session_id: str | None = Query(
        default=None,
        max_length=128,
        pattern=_MEMORY_IDENTIFIER_PATTERN,
    ),
    limit: int = Query(default=5, ge=1, le=50),
    max_total_chars: int = Query(default=5000, ge=256, le=50000),
) -> dict[str, Any] | JSONResponse:
    """Preview the read-only Memory Context Pack for the authenticated caller."""

    identity = _identity(request)
    if not query.strip():
        return _error_response(
            request,
            status_code=400,
            detail="query_required",
            error_code="invalid_query",
            retryable=False,
        )
    try:
        pack = recall_runtime_memory_preview(
            query,
            user_id=identity.user_id,
            project_id=project_id,
            session_id=session_id,
            limit=limit,
            max_total_chars=max_total_chars,
        )
    except (
        MemoryRuntimeConfigError,
        MemoryServiceError,
        OSError,
        sqlite3.Error,
    ) as exc:
        return _memory_error_response(request, exc)
    return sanitize_value(pack, max_depth=12, max_items=500)


@app.post("/v1/artifacts")
def register_artifact(
    request: Request,
    payload: ArtifactRegister,
    x_user_id: str = Header(default="local-user"),
    x_session_id: str = Header(default="local-session"),
    x_request_id: str | None = Header(default=None),
    x_task_id: str | None = Header(default=None),
) -> dict[str, Any]:
    identity = _identity(request)
    context = _context(
        identity.user_id,
        x_session_id,
        x_request_id,
        x_task_id,
        None,
    )
    store = LocalArtifactStore()
    user_root = ROOT / CONFIG["paths"]["uploads_dir"] / identity.user_id
    user_root.mkdir(parents=True, exist_ok=True)
    try:
        source = Path(payload.source_path).resolve()
        source.relative_to(user_root.resolve())
        if not source.is_file():
            raise FileNotFoundError(source)
        max_bytes = int(
            os.environ.get(
                "MATERIAL_AGENT_MAX_UPLOAD_BYTES",
                str(256 * 1024 * 1024),
            )
        )
        if source.stat().st_size > max_bytes:
            raise ValueError(f"upload exceeds {max_bytes} bytes")
        max_artifacts = int(
            os.environ.get("MATERIAL_AGENT_MAX_ARTIFACTS_PER_USER", "1000")
        )
        if store.count(user_id=identity.user_id) >= max_artifacts:
            raise RuntimeError("artifact_quota_exceeded")
        return store.register(
            source,
            artifact_type=payload.artifact_type,
            producer=payload.producer,
            context=context,
            user_root=user_root,
            coordinate_space=payload.coordinate_space,
            units=payload.units,
            confidence=payload.confidence,
            caveats=payload.caveats,
            metadata=payload.metadata,
        )
    except RuntimeError as exc:
        if str(exc) == "artifact_quota_exceeded":
            raise HTTPException(429, str(exc)) from exc
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, f"{type(exc).__name__}: {exc}") from exc
    except Exception as exc:
        raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc


@app.post("/v1/uploads")
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    x_user_id: str = Header(default="local-user"),
) -> dict[str, Any]:
    identity = _identity(request)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {
        ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff",
        ".json", ".csv",
    }:
        raise HTTPException(400, "unsupported_file_type")
    max_bytes = int(
        os.environ.get(
            "MATERIAL_AGENT_MAX_UPLOAD_BYTES",
            str(256 * 1024 * 1024),
        )
    )
    user_root = ROOT / CONFIG["paths"]["uploads_dir"] / identity.user_id
    user_root.mkdir(parents=True, exist_ok=True)
    filename = f"upload_{uuid.uuid4().hex}{suffix}"
    destination = user_root / filename
    written = 0
    try:
        with destination.open("wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(413, "upload_too_large")
                handle.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    return {
        "user_id": identity.user_id,
        "filename": filename,
        "original_filename": file.filename,
        "path": filename,
        "size": written,
    }


@app.post("/v1/uploads/archive")
async def upload_archive(
    request: Request,
    file: UploadFile = File(...),
    x_user_id: str = Header(default="local-user"),
) -> dict[str, Any]:
    """Safely expand a ZIP containing PDFs or chart images."""
    identity = _identity(request)
    if Path(file.filename or "").suffix.lower() != ".zip":
        raise HTTPException(400, "unsupported_archive_type")
    max_bytes = int(
        os.environ.get(
            "MATERIAL_AGENT_MAX_UPLOAD_BYTES",
            str(256 * 1024 * 1024),
        )
    )
    allowed = {
        ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff",
    }
    user_root = ROOT / CONFIG["paths"]["uploads_dir"] / identity.user_id
    user_root.mkdir(parents=True, exist_ok=True)
    batch_id = f"batch_{uuid.uuid4().hex[:12]}"
    batch_root = user_root / batch_id
    batch_root.mkdir(parents=True, exist_ok=False)
    archive_path = user_root / f"upload_{uuid.uuid4().hex}.zip"
    written = 0
    try:
        with archive_path.open("wb") as handle:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(413, "upload_too_large")
                handle.write(chunk)
        items = []
        total_extracted = 0
        try:
            with zipfile.ZipFile(archive_path) as archive:
                members = [
                    item for item in archive.infolist()
                    if not item.is_dir()
                    and "__MACOSX" not in item.filename
                    and not Path(item.filename).name.startswith(".")
                ]
                if not members:
                    raise HTTPException(400, "empty_archive")
                if len(members) > 50:
                    raise HTTPException(400, "archive_member_limit")
                for member in members:
                    original_name = Path(member.filename).name
                    suffix = Path(original_name).suffix.lower()
                    if suffix not in allowed:
                        continue
                    filename = f"upload_{uuid.uuid4().hex}{suffix}"
                    destination = batch_root / filename
                    member_size = 0
                    with archive.open(member) as source, destination.open(
                        "wb"
                    ) as target:
                        while True:
                            chunk = source.read(1024 * 1024)
                            if not chunk:
                                break
                            member_size += len(chunk)
                            total_extracted += len(chunk)
                            if total_extracted > max_bytes * 2:
                                raise HTTPException(413, "archive_too_large")
                            target.write(chunk)
                    items.append({
                        "path": str(destination.relative_to(user_root)),
                        "filename": filename,
                        "original_filename": original_name,
                        "size": member_size,
                    })
        except zipfile.BadZipFile as exc:
            raise HTTPException(400, "invalid_zip_archive") from exc
        if not items:
            raise HTTPException(400, "archive_has_no_supported_files")
        return {
            "batch_id": batch_id,
            "items": items,
            "count": len(items),
            "compressed_size": written,
            "extracted_size": total_extracted,
        }
    except Exception:
        if batch_root.is_dir():
            for child in batch_root.iterdir():
                if child.is_file():
                    child.unlink(missing_ok=True)
            batch_root.rmdir()
        raise
    finally:
        await file.close()
        archive_path.unlink(missing_ok=True)


@app.get("/v1/artifacts")
def artifacts(
    request: Request,
    x_user_id: str = Header(default="local-user"),
    artifact_type: str | None = None,
    job_id: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    identity = _identity(request)
    # The list remains scoped to the authenticated caller, including admin and
    # local identities.  Cross-user Job evidence is exposed through Workbench
    # only after its Job ownership check.
    return {
        "artifacts": LocalArtifactStore(create_root=False).list(
            user_id=identity.user_id,
            artifact_type=artifact_type,
            job_id=job_id,
            limit=limit,
        )
    }


@app.get("/v1/artifacts/{artifact_id}")
def artifact_detail(request: Request, artifact_id: str) -> dict[str, Any]:
    identity = _identity(request)
    store = LocalArtifactStore(create_root=False)
    try:
        artifact = store.get(artifact_id)
    except (OSError, ValueError, json.JSONDecodeError):
        artifact = None
    if artifact is None or (
        identity.role != "admin"
        and (artifact.get("task") or {}).get("user_id") != identity.user_id
    ):
        raise HTTPException(404, "artifact_not_found")
    return artifact


@app.get("/v1/artifacts/{artifact_id}/download")
def artifact_download(request: Request, artifact_id: str) -> FileResponse:
    identity = _identity(request)
    store = LocalArtifactStore(create_root=False)
    try:
        artifact = store.get(artifact_id)
    except (OSError, ValueError, json.JSONDecodeError):
        artifact = None
    if artifact is None or (
        identity.role != "admin"
        and (artifact.get("task") or {}).get("user_id") != identity.user_id
    ):
        raise HTTPException(404, "artifact_not_found")
    path = store.resolve_blob(artifact)
    if path is None:
        raise HTTPException(404, "artifact_file_not_found")
    return FileResponse(path, filename=path.name)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8090)
