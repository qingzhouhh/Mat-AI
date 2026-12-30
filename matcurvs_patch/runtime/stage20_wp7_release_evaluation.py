"""Stage 20 WP7 local release-candidate evaluation.

WP7 binds the existing WP0--WP6 evidence to one non-official local candidate,
re-runs the three Stage 8 release gates, probes the core platform with real
local tools, records four bounded demonstrations, and writes a release
readiness conclusion. It never creates a formal Release Manifest, changes
production state, executes Holdout evaluation, or performs Git writes.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import asyncio
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

from matcurvs_patch.runtime.stage20_release_candidate import (
    build_release_candidate_inventory,
    validate_release_candidate_inventory,
)
from matcurvs_patch.runtime.stage20_stage8_gate_closure import (
    build_stage8_gate_closure_report,
    validate_stage8_gate_closure_report,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp7")
DEFAULT_STAGE18_REPORT_DIR_REL = Path("data/reports/wp7/stage18")

WP7_CANDIDATE_NAME = "wp7_release_candidate_manifest.json"
WP7_FREEZE_MARKDOWN_NAME = "WP7.1_RELEASE_CANDIDATE_FREEZE.md"
WP7_GATE_JSON_NAME = "wp7_stage8_gate_reacceptance.json"
WP7_GATE_MARKDOWN_NAME = "WP7.2_STAGE8_GATE_REACCEPTANCE.md"
WP7_CAPABILITY_JSON_NAME = "wp7_core_capability_acceptance.json"
WP7_CAPABILITY_MARKDOWN_NAME = "WP7.3_CORE_CAPABILITY_ACCEPTANCE.md"
WP7_DEMO_JSON_NAME = "wp7_demo_acceptance.json"
WP7_DEMO_MARKDOWN_NAME = "WP7.4_DEMO_READINESS.md"
WP7_REGRESSION_JSON_NAME = "wp7_final_regression.json"
WP7_ACCEPTANCE_JSON_NAME = "wp7_acceptance.json"
WP7_ARTIFACT_MANIFEST_NAME = "wp7_artifact_manifest.json"
WP7_FINAL_REPORT_NAME = "WP7_FINAL_RELEASE_READINESS_REPORT.md"

WP7_ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp7-acceptance/v1"
WP7_CAPABILITY_SCHEMA = "mat-ai/stage20-wp7-core-capability/v1"
WP7_DEMO_SCHEMA = "mat-ai/stage20-wp7-demo-acceptance/v1"
WP7_REGRESSION_SCHEMA = "mat-ai/stage20-wp7-final-regression/v1"
WP7_ARTIFACT_MANIFEST_SCHEMA = "mat-ai/stage20-wp7-artifact-manifest/v1"

WP6_FINAL_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_6_5_acceptance.json"
)
WP6_FINAL_BLOCKER_MATRIX_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_6_5_blocker_matrix.json"
)
WP6_PROFILE_ADMISSION_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_6_5_profile_admission.json"
)
WP6_MODEL_INFERENCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_6_3_inference_acceptance.json"
)

PAPER_SAMPLE_REL = Path(
    "data/papers/P06_Wang2017_STAM_Li-ion结构性能关系.pdf"
)
CURVE_SAMPLE_REL = Path("examples/sample_data/08_calibrated_peak_curve.csv")
RAMAN_SAMPLE_REL = Path("examples/sample_data/09_raman_id_ig_demo.csv")
XRD_IMAGE_SAMPLE_REL = Path("examples/sample_data/02_xrd_pattern.png")
FORMAL_RELEASE_MANIFEST_REL = Path("data/release_manifest.json")

STAGE18_FILE_NAMES = (
    "stage18_acceptance.json",
    "stage18_e2e_matrix.json",
    "stage18_trace_audit.json",
    "stage18_job_recovery_audit.json",
    "stage18_review_revision_audit.json",
)

CAPABILITY_STATUSES = (
    "implemented_real",
    "implemented_mock",
    "partially_implemented",
    "not_implemented",
    "requires_live_dataset",
    "requires_live_model",
)

CAPABILITY_DEFINITIONS: tuple[tuple[str, str, str], ...] = (
    (
        "agent_orchestrator",
        "Agent Orchestrator",
        "任务理解、计划、工具选择、执行编排",
    ),
    ("mcp", "MCP", "工具发现、协议注册、参数校验、错误处理"),
    ("pdf", "PDF", "论文提取、Figure/Panel 与正文关联"),
    ("matcurvs", "MatCurvs", "图表识别、曲线追踪、坐标恢复和产物输出"),
    ("curve_analysis", "曲线分析", "峰位、FWHM、面积、d 间距等数值分析"),
    ("xrd", "XRD", "图谱定量边界、理想 XRD 模拟和候选物相匹配"),
    ("eis_gcd", "EIS/GCD", "电化学曲线指标、单位与缺失参数边界"),
    ("materials_db", "Materials DB", "MP/JARVIS/Starrydata2 本地查询与来源追溯"),
    ("literature", "Literature", "本地文献检索及可定位证据引用"),
    ("eln_review", "ELN/Review", "临时 ELN 读写、人工复核和修订产物"),
    ("job", "Job", "任务状态、超时、失败恢复和状态机检查"),
    ("trace", "Trace", "工具调用、模型、输入和结果追溯"),
)

DEMO_IDS = (
    "demo_a_paper_to_curve",
    "demo_b_materials_evidence",
    "demo_c_electrochem_analysis",
    "demo_d_review_boundary",
)

RELEASE_REQUIRED_REGRESSION_COMMANDS = (
    "full_tests",
    "compileall",
    "release_security_check",
    "secret_scan",
    "git_diff_check",
    "mcp_stdio_demo",
)

WP7_DELIVERY_DOCUMENTS = (
    Path("docs/DEPLOYMENT.md"),
    Path("docs/DEMO_GUIDE.md"),
    Path("docs/KNOWN_LIMITATIONS.md"),
    Path("docs/RELEASE_PROCESS.md"),
    Path("docs/AGENT_WORKFLOW.md"),
)

WP7_DECISIONS = (
    "release_ready",
    "demo_ready_with_restrictions",
    "blocked",
)


class Stage20WP7ReleaseEvaluationError(RuntimeError):
    """Raised when WP7 cannot safely bind or write release-evaluation files."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(path, _json_text(payload))


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _project_relative(root: Path, path: Path) -> str | None:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _resolve_project_path(root: Path, value: str | Path) -> Path:
    candidate = Path(value).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if _project_relative(root, resolved) is None:
        raise Stage20WP7ReleaseEvaluationError("path_outside_project_root")
    return resolved


def _resolve_output_dir(root: Path, output_dir: str | Path | None) -> Path:
    if output_dir is None:
        return (root / DEFAULT_OUTPUT_DIR_REL).resolve()
    return _resolve_project_path(root, output_dir)


def _sanitize_value(
    value: Any,
    *,
    root: Path,
    temp_root: Path | None = None,
) -> Any:
    try:
        from agent.secret_safety import sanitize_value

        value = sanitize_value(value)
    except Exception:
        pass
    root_text = str(root.resolve()).rstrip("/")
    temp_text = str(temp_root.resolve()).rstrip("/") if temp_root else None

    def replace(text: str) -> str:
        output = text.replace(root_text + "/", "<project>/") if root_text else text
        if output == root_text:
            output = "<project>"
        if temp_text:
            output = output.replace(temp_text + "/", "<temp>/")
            if output == temp_text:
                output = "<temp>"
        output = re.sub(r"/tmp/(?=[A-Za-z0-9_.-])", "<temp>/", output)
        output = re.sub(r"/root/(?=[A-Za-z0-9_.-])", "<local>/", output)
        return output

    def visit(candidate: Any) -> Any:
        if isinstance(candidate, str):
            return replace(candidate)
        if isinstance(candidate, Mapping):
            return {str(key): visit(item) for key, item in candidate.items()}
        if isinstance(candidate, (list, tuple, set, frozenset)):
            return [visit(item) for item in candidate]
        return candidate

    return visit(value)


def _artifact_ref(
    root: Path,
    path: Path,
    *,
    require_exists: bool = True,
) -> dict[str, Any]:
    relative = _project_relative(root, path)
    if relative is None:
        raise Stage20WP7ReleaseEvaluationError("artifact_outside_project_root")
    exists = path.is_file()
    if require_exists and not exists:
        raise Stage20WP7ReleaseEvaluationError(f"artifact_missing:{relative}")
    return {
        "path": relative,
        "exists": exists,
        "bytes": int(path.stat().st_size) if exists else None,
        "sha256": _sha256_file(path) if exists else None,
    }


def _clip_text(value: str, limit: int = 6000) -> str:
    text = value.strip()
    if len(text) <= limit:
        return text
    return text[-limit:]


def _md_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (list, tuple)):
        return "、".join(str(item) for item in value) or "—"
    if isinstance(value, Mapping):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _candidate_extra_reports(
    root: Path,
    *,
    stage18_report_dir: Path,
) -> tuple[Path, ...]:
    candidates = [
        stage18_report_dir / name for name in STAGE18_FILE_NAMES
    ]
    candidates.extend(
        [
            root / WP6_FINAL_ACCEPTANCE_REL,
            root / WP6_FINAL_BLOCKER_MATRIX_REL,
            root / WP6_PROFILE_ADMISSION_REL,
            root / WP6_MODEL_INFERENCE_REL,
        ]
    )
    output: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        relative = _project_relative(root, path)
        if relative is None or relative in seen:
            continue
        seen.add(relative)
        output.append(Path(relative))
    return tuple(output)


def _render_candidate_markdown(
    inventory: Mapping[str, Any],
    validation: Mapping[str, Any],
    *,
    manifest_ref: Mapping[str, Any],
) -> str:
    summary = inventory.get("summary") or {}
    git = inventory.get("git") or {}
    blockers = inventory.get("blockers") or []
    lines = [
        "# WP7.1 Release Candidate 资产冻结",
        "",
        "## 结论",
        "",
        "已生成非正式本地候选清单。该文件用于把源码、锁文件、模型、数据、服务、验证证据和回滚前提绑定到一个候选摘要，不代表正式发布。",
        "",
        f"- Candidate ID：`{inventory.get('candidate_id')}`",
        f"- Candidate Digest：`{inventory.get('candidate_digest')}`",
        f"- Git Commit：`{git.get('head')}`",
        f"- 工作区干净：{_md_value(git.get('working_tree_clean'))}",
        f"- 资产总数：{summary.get('asset_count')}",
        f"- 已验证文件指纹：{summary.get('verified_fingerprint_count', summary.get('release_eligible_asset_count', '—'))}",
        f"- 候选阻断项：{summary.get('blocker_count')}",
        f"- `official=false`：{_md_value(inventory.get('official') is False)}",
        f"- `release_manifest=false`：{_md_value(inventory.get('release_manifest') is False)}",
        f"- `release_ready=false`：{_md_value(inventory.get('release_ready') is False)}",
        f"- Manifest SHA-256：`{manifest_ref.get('sha256')}`",
        "",
        "## 资产类型",
        "",
        "| 类型 | 数量 |",
        "| --- | ---: |",
    ]
    for key, count in sorted((summary.get("asset_type_counts") or {}).items()):
        lines.append(f"| `{key}` | {count} |")
    lines.extend([
        "",
        "## 当前候选阻断",
        "",
    ])
    if blockers:
        lines.extend(f"- `{item}`" for item in blockers)
    else:
        lines.append("- 无结构性阻断（仍需 Stage 8 门禁和 WP6 授权复核）")
    lines.extend([
        "",
        "## 校验与边界",
        "",
        f"- Schema/哈希校验：{_md_value(bool(validation.get('ok')))}",
        f"- 校验文件数：{validation.get('verified_file_count')}",
        "- 候选清单位于 `docs/release/stage20/wp7/`，不覆盖旧 WP2 清单。",
        "- 未创建 `data/release_manifest.json`。",
        "- 未修改模型权重、数据权限、服务配置、MatCurvs Holdout 或 Git 历史。",
        "",
        f"证据：[{manifest_ref.get('path')}]({manifest_ref.get('path')})",
        "",
    ])
    return "\n".join(lines)


def freeze_release_candidate(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    stage18_report_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create the WP7.1 non-official candidate manifest and freeze report."""
    root = Path(project_root).expanduser().resolve()
    destination = _resolve_output_dir(root, output_dir)
    stage18_dir = _resolve_project_path(
        root,
        stage18_report_dir or DEFAULT_STAGE18_REPORT_DIR_REL,
    )
    manifest_path = destination / WP7_CANDIDATE_NAME
    markdown_path = destination / WP7_FREEZE_MARKDOWN_NAME
    existing = [path for path in (manifest_path, markdown_path) if path.exists()]
    if existing and not overwrite:
        raise Stage20WP7ReleaseEvaluationError(
            f"wp7_candidate_output_exists:{existing[0].name}"
        )

    inventory = build_release_candidate_inventory(
        root,
        extra_verification_report_paths=_candidate_extra_reports(
            root,
            stage18_report_dir=stage18_dir,
        ),
    )
    if inventory.get("official") is not False:
        raise Stage20WP7ReleaseEvaluationError("candidate_must_be_non_official")
    if inventory.get("release_manifest") is not False:
        raise Stage20WP7ReleaseEvaluationError("candidate_must_not_be_release_manifest")
    validation = validate_release_candidate_inventory(
        inventory,
        root=root,
        verify_files=True,
    )
    if not validation.get("ok"):
        raise Stage20WP7ReleaseEvaluationError(
            "candidate_inventory_invalid:" + "; ".join(validation.get("errors") or [])
        )

    _write_json_atomic(manifest_path, inventory)
    manifest_ref = _artifact_ref(root, manifest_path)
    _write_text_atomic(
        markdown_path,
        _render_candidate_markdown(
            inventory,
            validation,
            manifest_ref=manifest_ref,
        ),
    )
    return {
        "inventory": inventory,
        "validation": validation,
        "artifacts": {
            "manifest": manifest_ref,
            "freeze_report": _artifact_ref(root, markdown_path),
        },
    }


def _render_stage8_markdown(report: Mapping[str, Any]) -> str:
    candidate = report.get("candidate") or {}
    lines = [
        "# WP7.2 Stage 8 三项门禁重新验收",
        "",
        "本报告把 Stage 8 的三项发布门禁重新绑定到 WP7.1 候选。门禁结论按当前证据计算，不沿用历史 WP3 结论。",
        "",
        f"- Candidate ID：`{candidate.get('candidate_id')}`",
        f"- Candidate Digest：`{candidate.get('candidate_digest')}`",
        f"- 工作区干净：{_md_value((candidate.get('git') or {}).get('working_tree_clean'))}",
        f"- 关闭门禁：{(report.get('summary') or {}).get('verified_gate_count')}/3",
        f"- `release_ready`：{_md_value(report.get('release_ready'))}",
        "",
        "## 门禁结果",
        "",
        "| 门禁 | 状态 | 可关闭 | 主要阻断 |",
        "| --- | --- | --- | --- |",
    ]
    for gate_id, gate in (report.get("gates") or {}).items():
        blockers = gate.get("blocking_findings") or []
        blocker_text = ", ".join(f"`{item}`" for item in blockers[:6])
        if len(blockers) > 6:
            blocker_text += f" 等 {len(blockers)} 项"
        lines.append(
            f"| `{gate_id}` | `{gate.get('status')}` | "
            f"{_md_value(gate.get('can_close_gate'))} | {blocker_text or '—'} |"
        )
    lines.extend(["", "## 下一步", ""])
    for gate_id, gate in (report.get("gates") or {}).items():
        lines.append(f"### `{gate_id}`")
        lines.append("")
        for action in gate.get("next_actions") or []:
            lines.append(f"- {action}")
        lines.append("")
    lines.extend([
        "## 边界",
        "",
        "- 不创建正式 Release Manifest。",
        "- 不解锁或运行 MatCurvs Holdout。",
        "- 不把临时回滚演练或历史报告表述为真实生产回滚。",
        "- 不因工作区脏或授权缺失而把门禁标为已验证。",
        "",
    ])
    return "\n".join(lines)


def reaccept_stage8_gates(
    project_root: str | Path,
    *,
    candidate_inventory_rel: str | Path,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Re-evaluate the three Stage 8 release gates against one candidate."""
    root = Path(project_root).expanduser().resolve()
    destination = _resolve_output_dir(root, output_dir)
    candidate_path = _resolve_project_path(root, candidate_inventory_rel)
    candidate_rel = _project_relative(root, candidate_path)
    if candidate_rel is None:
        raise Stage20WP7ReleaseEvaluationError("candidate_outside_project_root")
    json_path = destination / WP7_GATE_JSON_NAME
    markdown_path = destination / WP7_GATE_MARKDOWN_NAME
    existing = [path for path in (json_path, markdown_path) if path.exists()]
    if existing and not overwrite:
        raise Stage20WP7ReleaseEvaluationError(
            f"wp7_gate_output_exists:{existing[0].name}"
        )

    report = build_stage8_gate_closure_report(
        root,
        candidate_inventory_rel=candidate_rel,
    )
    check = validate_stage8_gate_closure_report(report, root=root)
    if not check.get("ok"):
        raise Stage20WP7ReleaseEvaluationError(
            "stage8_gate_report_invalid:" + "; ".join(check.get("errors") or [])
        )
    report["wp7_stage"] = "WP7.2"
    report["wp7_candidate_inventory"] = candidate_rel
    _write_json_atomic(json_path, report)
    _write_text_atomic(markdown_path, _render_stage8_markdown(report))
    return {
        "report": report,
        "validation": check,
        "artifacts": {
            "json": _artifact_ref(root, json_path),
            "markdown": _artifact_ref(root, markdown_path),
        },
    }


def _probe_envelope_ok(value: Mapping[str, Any]) -> bool:
    return str(value.get("status") or "").lower() in {
        "ok",
        "partial",
        "degraded",
        "needs_review",
        "verified_with_explicit_boundaries",
    }


def _record_executor_attempt(
    store: Any,
    *,
    trace_id: str,
    user_id: str,
    session_id: str,
    task_id: str,
    step_id: int,
    event: Any,
    tool_version: str,
) -> None:
    from agent.tool_contracts import hash_tool_input, hash_tool_output

    result = dict(event.result)
    error = result.get("error") if isinstance(result.get("error"), Mapping) else {}
    fallback = result.get("fallback") if isinstance(result.get("fallback"), Mapping) else {}
    store.record(
        trace_id=trace_id,
        user_id=user_id,
        session_id=session_id,
        task_id=task_id,
        step_id=step_id,
        tool_name=event.tool_name,
        tool_version=tool_version,
        attempt=event.attempt,
        max_attempts=event.max_attempts,
        started_at=event.started_at,
        duration_ms=float(result.get("duration_ms") or 0.0),
        status=str(result.get("status") or "error"),
        outcome_class=str(result.get("outcome_class") or "internal_failure"),
        error_code=str(error.get("code")) if error.get("code") else None,
        error_class=str(error.get("error_class")) if error.get("error_class") else None,
        retryable=bool(error.get("retryable")),
        retry_reason=event.retry_reason,
        fallback_tool=str(fallback.get("tool")) if fallback.get("tool") else None,
        fallback_reason=str(fallback.get("reason")) if fallback.get("reason") else None,
        confidence=(
            float(result["confidence"])
            if result.get("confidence") is not None
            else None
        ),
        review_required=bool(result.get("review_required")),
        input_hash=hash_tool_input({"tool": event.tool_name, "kwargs": event.kwargs}),
        output_hash=hash_tool_output(result),
        result=result,
    )


def _probe_orchestration(root: Path) -> dict[str, Any]:
    from agent.execution import ToolExecutor
    from agent.orchestration.runtime import OrchestrationRuntime
    from agent.trace_store import ToolTraceStore
    from agent.tool_registry import (
        load_callable_tools,
        load_tool_contracts,
        load_tool_policies,
    )

    tools = load_callable_tools()
    policies = load_tool_policies()
    contracts = load_tool_contracts()
    curve_path = root / CURVE_SAMPLE_REL
    if not curve_path.is_file():
        raise Stage20WP7ReleaseEvaluationError("curve_sample_missing")

    def planner_chat(*_args: Any, **_kwargs: Any) -> str:
        return json.dumps(
            {
                "thought": "使用确定性曲线工具提取候选峰",
                "tool": "analyze_curve_file",
                "args": {
                    "curve_file": str(curve_path),
                    "task": "peaks",
                    "analysis_type": "XRD",
                },
            },
            ensure_ascii=False,
        )

    input_schemas: dict[str, Mapping[str, Any]] = {}
    lazy_curve_tool = tools.get("analyze_curve_file")
    if lazy_curve_tool is not None and hasattr(lazy_curve_tool, "input_schema"):
        input_schemas["analyze_curve_file"] = lazy_curve_tool.input_schema()
    runtime = OrchestrationRuntime()
    router = runtime.planner_router(
        chat=planner_chat,
        system_prompt="WP7 本地验收",
        tool_descriptions="",
        temperature=0.0,
        think=False,
        tool_names=["analyze_curve_file"],
        policies=policies,
        input_schemas=input_schemas,
    )
    route = router.route("分析 XRD CSV 的候选峰", [])
    normalized_plan = route.validation.normalized_plan or {}
    steps = normalized_plan.get("steps") or []
    selected_tool = steps[0].get("tool") if steps and isinstance(steps[0], Mapping) else None
    selected_args = dict(steps[0].get("args") or {}) if steps and isinstance(steps[0], Mapping) else {}
    validation_ok = bool(route.validation.valid and route.validation.executable)

    trace_store_ok = False
    trace_step_count = 0
    execution_status = "not_executed"
    trace_id = ToolTraceStore.new_trace_id()
    with tempfile.TemporaryDirectory(prefix="mat_ai_wp7_orch_") as temp_text:
        store = ToolTraceStore(Path(temp_text) / "trace.sqlite3")
        if validation_ok and selected_tool:
            executor = ToolExecutor(
                tools=tools,
                policies=policies,
                versions={name: str(contract.version) for name, contract in contracts.items()},
                default_timeout_seconds=120,
                fallback_max_tries=1,
                observer=lambda event: _record_executor_attempt(
                    store,
                    trace_id=trace_id,
                    user_id="wp7-acceptance",
                    session_id="wp7-session",
                    task_id="wp7-orchestration-probe",
                    step_id=1,
                    event=event,
                    tool_version=str(contracts[selected_tool].version),
                ),
            )
            envelope = executor.execute(selected_tool, selected_args)
            execution_status = str(envelope.get("status") or "error")
        chain = store.get_trace_chain(trace_id)
        trace_step_count = int(chain.get("step_count") or 0)
        trace_store_ok = trace_step_count == 1 and bool(chain.get("steps"))

    return {
        "ok": bool(validation_ok and execution_status in {"ok", "degraded"} and trace_store_ok),
        "planner_mode": "deterministic_test_double",
        "registry_tool_count": len(tools),
        "contract_count": len(contracts),
        "plan_valid": bool(route.validation.valid),
        "plan_executable": bool(route.validation.executable),
        "selected_tool": selected_tool,
        "execution_status": execution_status,
        "trace_id": trace_id,
        "trace_step_count": trace_step_count,
        "trace_persisted": trace_store_ok,
        "boundary": (
            "本探针验证规划、校验、执行与 Trace 组件；自然语言计划生成需结合 "
            "WP6.6.3 的真实 chat 模型推理证据。"
        ),
    }


async def _list_mcp_tools(module_name: str) -> list[str]:
    module = importlib.import_module(module_name)
    server = getattr(module, "mcp")
    listed = await server.list_tools()
    return [str(item.name) for item in listed]


def _probe_mcp(root: Path) -> dict[str, Any]:
    from agent.tool_registry import load_tool_contracts

    registry_path = root / "deploy" / "mcp_registry.json"
    payload, error = _read_json(registry_path)
    if error or not isinstance(payload, Mapping):
        raise Stage20WP7ReleaseEvaluationError(f"mcp_registry_invalid:{error}")
    servers = [
        dict(item)
        for item in (payload.get("servers") or [])
        if isinstance(item, Mapping)
    ]
    contracts = load_tool_contracts(registry_path)
    declared_tools = {
        f"{server.get('name')}:{tool.get('name')}"
        for server in servers
        for tool in (server.get("tools") or [])
        if isinstance(tool, Mapping)
    }
    server_rows: list[dict[str, Any]] = []

    async def collect() -> None:
        for server in servers:
            module_name = str(server.get("module") or "")
            try:
                exposed = await asyncio.wait_for(_list_mcp_tools(module_name), timeout=30)
                expected = [
                    str(tool.get("mcp_name") or tool.get("name"))
                    for tool in (server.get("tools") or [])
                    if isinstance(tool, Mapping)
                ]
                missing = sorted(set(expected) - set(exposed))
                extra = sorted(set(exposed) - set(expected))
                server_rows.append(
                    {
                        "name": server.get("name"),
                        "module": module_name,
                        "ok": not missing and not extra,
                        "expected_tool_count": len(expected),
                        "exposed_tool_count": len(exposed),
                        "missing_tools": missing,
                        "extra_tools": extra,
                    }
                )
            except BaseException as exc:
                server_rows.append(
                    {
                        "name": server.get("name"),
                        "module": module_name,
                        "ok": False,
                        "expected_tool_count": len(server.get("tools") or []),
                        "exposed_tool_count": 0,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    asyncio.run(collect())
    exposed_total = sum(int(row.get("exposed_tool_count") or 0) for row in server_rows)
    declared_total = len(declared_tools)
    contracts_ok = len(contracts) == declared_total
    all_servers_ok = len(server_rows) == len(servers) and all(
        row.get("ok") is True for row in server_rows
    )
    return {
        "ok": bool(all_servers_ok and contracts_ok and declared_total == exposed_total),
        "server_count": len(server_rows),
        "declared_tool_count": declared_total,
        "exposed_tool_count": exposed_total,
        "contract_count": len(contracts),
        "contracts_match_registry": contracts_ok,
        "servers": server_rows,
    }


def _probe_pdf(root: Path) -> dict[str, Any]:
    from mcp_servers.document_tool import extract_pdf_document

    paper_path = root / PAPER_SAMPLE_REL
    if not paper_path.is_file():
        raise Stage20WP7ReleaseEvaluationError("sample_paper_missing")
    with tempfile.TemporaryDirectory(prefix="mat_ai_wp7_pdf_") as temp_text:
        extracted = extract_pdf_document(
            str(paper_path),
            output_dir=str(Path(temp_text) / "paper"),
            max_images=3,
        )
    status = str(extracted.get("status") or "error")
    return {
        "ok": status == "ok" and int(extracted.get("pages") or 0) > 0,
        "status": status,
        "backend": extracted.get("backend"),
        "page_count": int(extracted.get("pages") or 0),
        "image_count": len(extracted.get("images") or []),
        "paper_path": PAPER_SAMPLE_REL.as_posix(),
        "paper_sha256": _sha256_file(paper_path),
        "license_scope": "local_review_only_not_redistributable",
        "limitations": list(extracted.get("limitations") or []),
    }


def _probe_matcurvs(root: Path) -> dict[str, Any]:
    from mcp_servers.materials_calc import detect_image_type
    from mcp_servers.matcurvs_tool import count_chart_curves_cv

    image_path = root / XRD_IMAGE_SAMPLE_REL
    if not image_path.is_file():
        raise Stage20WP7ReleaseEvaluationError("sample_xrd_image_missing")
    image_type = detect_image_type(str(image_path))
    image_type_result = (
        image_type.get("result")
        if isinstance(image_type.get("result"), Mapping)
        else image_type
    )
    count = count_chart_curves_cv(str(image_path))
    count_result = count.get("result") if isinstance(count.get("result"), Mapping) else {}
    route = image_type_result.get("recommended_tool") or image_type_result.get(
        "recommended_route"
    )
    return {
        "ok": bool(
            image_type_result.get("primary_class")
            and _probe_envelope_ok(count)
        ),
        "image_type_status": (
            "ok" if image_type_result.get("primary_class") else "error"
        ),
        "primary_class": image_type_result.get("primary_class"),
        "recommended_route": route,
        "curve_count_status": count.get("status"),
        "curve_count": count_result.get("curve_count"),
        "curve_count_confidence": count_result.get("confidence"),
        "degradation_reasons": list(count_result.get("degradation_reasons") or []),
        "sample_path": XRD_IMAGE_SAMPLE_REL.as_posix(),
        "stage18_full_extraction_evidence": "data/reports/wp7/stage18/stage18_e2e_matrix.json",
    }


def _probe_curves_and_xrd(root: Path) -> dict[str, Any]:
    from mcp_servers.materials_calc import (
        analyze_curve_file,
        match_xrd_phases,
        predict_xrd_peaks,
    )

    peaks = analyze_curve_file(
        str(root / CURVE_SAMPLE_REL),
        task="peaks",
        analysis_type="XRD",
    )
    peaks_result = peaks.get("result") if isinstance(peaks.get("result"), Mapping) else {}
    raman = analyze_curve_file(
        str(root / RAMAN_SAMPLE_REL),
        task="raman_id_ig_ratio",
    )
    raman_result = raman.get("result") if isinstance(raman.get("result"), Mapping) else {}
    xrd = predict_xrd_peaks(
        formula="NaCl",
        a=5.64,
        max_two_theta=60.0,
    )
    xrd_result = xrd.get("result") if isinstance(xrd.get("result"), Mapping) else {}
    match = match_xrd_phases(
        [31.7, 45.4, 56.5],
        candidate_formula="NaCl",
    )
    match_result = match.get("result") if isinstance(match.get("result"), Mapping) else {}
    matches = match_result.get("matches") or match_result.get("candidates") or []

    peak_items = []
    for item in peaks_result.get("peaks") or []:
        if isinstance(item, Mapping):
            peak_items.append(
                {
                    "x": item.get("x"),
                    "intensity": item.get("intensity"),
                    "prominence": item.get("prominence"),
                }
            )
    xrd_peaks = []
    for item in (xrd_result.get("peaks") or [])[:5]:
        if isinstance(item, Mapping):
            xrd_peaks.append(
                {
                    "two_theta": item.get("two_theta"),
                    "d_spacing_angstrom": item.get("d_spacing_angstrom"),
                    "intensity": item.get("intensity"),
                    "hkl": item.get("hkl"),
                }
            )
    return {
        "ok": bool(
            peaks.get("status") == "ok"
            and raman.get("status") == "ok"
            and xrd.get("status") == "ok"
            and match.get("status") == "ok"
        ),
        "curve_peaks": {
            "status": peaks.get("status"),
            "coordinate_space": peaks_result.get("coordinate_space"),
            "peak_count": len(peak_items),
            "peaks": peak_items,
            "sample_path": CURVE_SAMPLE_REL.as_posix(),
        },
        "raman": {
            "status": raman.get("status"),
            "id_ig_ratio": raman_result.get("id_ig_ratio"),
            "ratio_mode": raman_result.get("ratio_mode"),
            "baseline_method": raman_result.get("baseline_method"),
            "sample_path": RAMAN_SAMPLE_REL.as_posix(),
        },
        "xrd_prediction": {
            "status": xrd.get("status"),
            "formula": xrd_result.get("canonical_formula"),
            "method": xrd_result.get("method"),
            "peak_count": int(xrd_result.get("n_peaks") or 0),
            "first_peaks": xrd_peaks,
            "caveat": xrd.get("caveat"),
        },
        "xrd_phase_match": {
            "status": match.get("status"),
            "candidate_count": len(matches),
            "review_required": bool(match.get("review_required")),
            "caveat": match.get("caveat"),
        },
    }


def _probe_electrochem(root: Path) -> dict[str, Any]:
    from mcp_servers.materials_calc import analyze_curve_file

    with tempfile.TemporaryDirectory(prefix="mat_ai_wp7_echem_") as temp_text:
        temp = Path(temp_text)
        eis_path = temp / "eis_geometry.csv"
        eis_path.write_text(
            "x,y\n1,-2\n5,-1\n10,1\n20,5\n40,8\n60,2\n70,-2\n",
            encoding="utf-8",
        )
        gcd_path = temp / "gcd.csv"
        gcd_path.write_text(
            "x,y\n0,3.0\n0.5,3.5\n1.0,4.0\n",
            encoding="utf-8",
        )
        eis = analyze_curve_file(str(eis_path), task="eis_metrics")
        gcd = analyze_curve_file(
            str(gcd_path),
            task="gcd_metrics",
            current_a=1.0,
            sample_mass_g=1.0,
            time_unit="h",
            voltage_unit="V",
        )
        missing = analyze_curve_file(str(gcd_path), task="gcd_metrics")
    eis_result = eis.get("result") if isinstance(eis.get("result"), Mapping) else {}
    gcd_result = gcd.get("result") if isinstance(gcd.get("result"), Mapping) else {}
    missing_result = (
        missing.get("result") if isinstance(missing.get("result"), Mapping) else {}
    )
    eis_metrics = [
        {
            "name": item.get("name"),
            "value": item.get("value"),
            "unit": item.get("unit"),
            "method": item.get("method"),
            "confidence": item.get("confidence"),
        }
        for item in (eis_result.get("metrics") or [])
        if isinstance(item, Mapping)
    ]
    return {
        "ok": bool(
            eis.get("status") == "ok"
            and gcd.get("status") == "ok"
            and missing.get("status") == "needs_review"
            and missing_result.get("status") == "insufficient_input"
        ),
        "eis": {
            "status": eis.get("status"),
            "nyquist_geometry_only": eis_result.get("nyquist_geometry_only"),
            "real_axis_crossings": list(eis_result.get("real_axis_crossings") or []),
            "metrics": eis_metrics,
            "warnings": list(eis_result.get("warnings") or []),
            "assumptions": list(eis_result.get("assumptions") or []),
        },
        "gcd": {
            "status": gcd.get("status"),
            "specific_capacity_mAh_g": gcd_result.get("specific_capacity_mAh_g"),
            "energy_density_Wh_kg": gcd_result.get("energy_density_Wh_kg"),
            "duration_s": gcd_result.get("duration_s"),
            "warnings": list(gcd_result.get("warnings") or []),
            "assumptions": list(gcd_result.get("assumptions") or []),
        },
        "missing_inputs": {
            "status": missing.get("status"),
            "contract_status": missing_result.get("status"),
            "review_required": bool(missing.get("review_required")),
            "missing_parameters": [
                "current_a",
                "sample_mass_g",
                "time_unit",
                "voltage_unit",
            ],
        },
        "boundary": "EIS 无频率或实轴截距时仅给 Nyquist 几何估计，不等同于等效电路拟合。",
    }


def _material_record_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    details = record.get("details") if isinstance(record.get("details"), Mapping) else {}
    provenance = (
        record.get("provenance") if isinstance(record.get("provenance"), Mapping) else {}
    )
    return {
        "material_id": record.get("material_id"),
        "source": record.get("source"),
        "property": record.get("property"),
        "value": record.get("value"),
        "unit": record.get("unit"),
        "formula": details.get("formula"),
        "source_version": record.get("source_version"),
        "dataset_id": provenance.get("dataset_id"),
        "registry_status": provenance.get("registry_status"),
    }


def _probe_materials(root: Path) -> dict[str, Any]:
    from mcp_servers.materials_data_tools import (
        clear_materials_data_service_cache,
        query_jarvis_material,
        query_materials_data,
        query_starrydata2_curves,
    )
    from mcp_servers.structure import resolve_material

    original_mode = os.environ.get("MATERIALS_DATA_ACCESS_MODE")
    try:
        os.environ["MATERIALS_DATA_ACCESS_MODE"] = "local_audit"
        clear_materials_data_service_cache()
        resolved = resolve_material("Si", max_candidates=3)
        mp = query_materials_data(
            "Si",
            operation="get_material_properties",
            sources=["materials_project"],
            properties=["band_gap", "density"],
            limit=4,
        )
        jarvis = query_jarvis_material("TiO2", limit=3)
        starry = query_starrydata2_curves(material="Li|S", limit=1)
        os.environ["MATERIALS_DATA_ACCESS_MODE"] = "production"
        clear_materials_data_service_cache()
        production_blocked = query_materials_data(
            "Si",
            operation="get_material_properties",
            sources=["materials_project"],
            properties=["band_gap"],
            limit=1,
        )
    finally:
        if original_mode is None:
            os.environ.pop("MATERIALS_DATA_ACCESS_MODE", None)
        else:
            os.environ["MATERIALS_DATA_ACCESS_MODE"] = original_mode
        clear_materials_data_service_cache()

    mp_records = [
        _material_record_summary(item)
        for item in (mp.get("records") or [])
        if isinstance(item, Mapping)
    ]
    jarvis_records = [
        _material_record_summary(item)
        for item in (jarvis.get("records") or [])
        if isinstance(item, Mapping)
    ]
    starry_records = [
        _material_record_summary(item)
        for item in (starry.get("records") or [])
        if isinstance(item, Mapping)
    ]
    return {
        "ok": bool(
            resolved.get("status") == "ok"
            and mp.get("status") == "ok"
            and jarvis.get("status") == "ok"
            and starry.get("status") == "ok"
            and production_blocked.get("status") == "error"
            and production_blocked.get("error_code") == "materials_data_access_blocked"
        ),
        "access_mode": "local_audit",
        "production_access_mode": "production",
        "production_fail_closed": bool(
            production_blocked.get("status") == "error"
            and production_blocked.get("error_code") == "materials_data_access_blocked"
        ),
        "resolution": {
            "status": resolved.get("status"),
            "canonical_formula": resolved.get("canonical_formula"),
            "resolution": resolved.get("resolution"),
            "phase_candidate_count": len(resolved.get("phase_candidates") or []),
        },
        "materials_project": {
            "status": mp.get("status"),
            "record_count": len(mp_records),
            "records": mp_records[:4],
            "warnings": list(mp.get("warnings") or [])[:10],
        },
        "jarvis": {
            "status": jarvis.get("status"),
            "record_count": len(jarvis_records),
            "records": jarvis_records[:3],
            "warnings": list(jarvis.get("warnings") or [])[:10],
        },
        "starrydata2": {
            "status": starry.get("status"),
            "record_count": len(starry_records),
            "records": starry_records[:1],
            "warnings": list(starry.get("warnings") or [])[:10],
        },
        "boundary": (
            "仅 local_audit 模式可读；service_exposure_allowed=false。"
            "生产模式保持 fail-closed，不表示已获生产访问或再分发授权。"
        ),
    }


def _probe_literature(root: Path) -> dict[str, Any]:
    from mcp_servers.literature import search_literature

    response = search_literature(
        "LiFePO4 正极 材料 改性",
        top_k=3,
    )
    results = response.get("results") if isinstance(response, Mapping) else []
    top_sources: list[dict[str, Any]] = []
    for item in (results or [])[:3]:
        if not isinstance(item, Mapping):
            continue
        source = str(item.get("source") or "")
        source_path = Path(source)
        if source_path.is_absolute():
            relative = _project_relative(root, source_path)
            source = relative or source_path.name
        top_sources.append(
            {
                "source": source,
                "score": item.get("score"),
                "chunk_id": item.get("chunk_id"),
            }
        )
    meta = response.get("meta") if isinstance(response, Mapping) else {}
    return {
        "ok": bool(results),
        "query": "LiFePO4 正极 材料 改性",
        "result_count": len(results or []),
        "top_results": top_sources,
        "retrieval_mode": meta.get("retrieval_mode") if isinstance(meta, Mapping) else None,
        "corpus_scope": "local_static_snapshot",
    }


def _probe_eln(root: Path) -> dict[str, Any]:
    script = r"""
import json
import mcp_servers.eln as eln

record = {
    "idempotency_key": "wp7-eln-experiment-001",
    "project_id": "wp7-isolated-project",
    "sample_id": "wp7-sample-001",
    "title": "WP7 isolated ELN probe",
    "formula": "LiFePO4",
}
created = eln.record_experiment(record)
experiment_id = ((created or {}).get("result") or {}).get("experiment_id")
approval = eln.record_approval(
    experiment_id=experiment_id,
    action="submit",
    decision="approved",
    approver="wp7-reviewer",
    note="temporary acceptance record",
    idempotency_key="wp7-eln-approval-001",
)
loaded = eln.get_experiment(experiment_id)
searched = eln.search_experiments("WP7 isolated", limit=5)
print(json.dumps({
    "created": created.get("status") if isinstance(created, dict) else None,
    "experiment_id": experiment_id,
    "approval": approval.get("status") if isinstance(approval, dict) else None,
    "loaded": loaded.get("status") if isinstance(loaded, dict) else None,
    "approval_count": len((((loaded or {}).get("result") or {}).get("approvals") or [])),
    "search": searched.get("status") if isinstance(searched, dict) else None,
    "search_count": len((((searched or {}).get("result") or {}).get("records") or [])),
}, ensure_ascii=False))
"""
    with tempfile.TemporaryDirectory(prefix="mat_ai_wp7_eln_") as temp_text:
        db_path = Path(temp_text) / "wp7_eln.sqlite3"
        env = dict(os.environ)
        env["MATERIAL_AGENT_ELN_DB"] = str(db_path)
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    payload: dict[str, Any] = {}
    if completed.stdout.strip():
        try:
            payload = json.loads(completed.stdout.strip().splitlines()[-1])
        except json.JSONDecodeError:
            payload = {}
    return {
        "ok": bool(
            completed.returncode == 0
            and payload.get("created") == "ok"
            and payload.get("approval") == "ok"
            and payload.get("loaded") == "ok"
            and payload.get("search") == "ok"
        ),
        "returncode": completed.returncode,
        "isolated_database": True,
        "production_database_modified": False,
        "created": payload.get("created"),
        "approval": payload.get("approval"),
        "loaded": payload.get("loaded"),
        "approval_count": payload.get("approval_count"),
        "search": payload.get("search"),
        "search_count": payload.get("search_count"),
    }


def _probe_stage18(
    root: Path,
    *,
    stage18_report_dir: Path,
) -> dict[str, Any]:
    documents: dict[str, Any] = {}
    refs: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for name in STAGE18_FILE_NAMES:
        path = stage18_report_dir / name
        payload, error = _read_json(path)
        if error or not isinstance(payload, Mapping):
            errors.append(f"{name}:{error or 'invalid'}")
            continue
        documents[name] = payload
        refs[name] = _artifact_ref(root, path)
    acceptance = documents.get("stage18_acceptance.json") or {}
    matrix = documents.get("stage18_e2e_matrix.json") or {}
    trace = documents.get("stage18_trace_audit.json") or {}
    job = documents.get("stage18_job_recovery_audit.json") or {}
    review = documents.get("stage18_review_revision_audit.json") or {}
    chains = [
        item for item in (matrix.get("chains") or []) if isinstance(item, Mapping)
    ]
    by_chain = {str(item.get("chain_id")): item for item in chains}
    ok = bool(
        not errors
        and acceptance.get("ok") is True
        and acceptance.get("status") == "verified_with_explicit_boundaries"
        and len(chains) == 7
        and all(item.get("behavioral_verified") is True for item in chains)
        and trace.get("ok") is True
        and job.get("ok") is True
        and review.get("ok") is True
    )
    return {
        "ok": ok,
        "status": acceptance.get("status"),
        "errors": errors,
        "summary": acceptance.get("summary"),
        "acceptance_levels": acceptance.get("acceptance_levels"),
        "chain_count": len(chains),
        "e2e_1": by_chain.get("e2e_1"),
        "e2e_5": by_chain.get("e2e_5"),
        "trace_ok": trace.get("ok"),
        "job_ok": job.get("ok"),
        "job_summary": job.get("summary"),
        "review_ok": review.get("ok"),
        "review_summary": review.get("summary"),
        "artifacts": refs,
    }


def _probe_wp6(root: Path) -> dict[str, Any]:
    acceptance, acceptance_error = _read_json(root / WP6_FINAL_ACCEPTANCE_REL)
    blockers, blockers_error = _read_json(root / WP6_FINAL_BLOCKER_MATRIX_REL)
    profiles, profiles_error = _read_json(root / WP6_PROFILE_ADMISSION_REL)
    inference, inference_error = _read_json(root / WP6_MODEL_INFERENCE_REL)
    blocker_rows = [
        dict(item)
        for item in ((blockers or {}).get("blockers") or [])
        if isinstance(item, Mapping)
    ] if isinstance(blockers, Mapping) else []
    unresolved = [
        item
        for item in blocker_rows
        if item.get("current_status") not in {"verified_resolved", "resolved"}
    ]
    acceptance_summary = (
        dict(acceptance.get("summary") or {}) if isinstance(acceptance, Mapping) else {}
    )
    inference_summary = (
        dict(inference.get("summary") or {}) if isinstance(inference, Mapping) else {}
    )
    refs = {}
    for name, relative in (
        ("acceptance", WP6_FINAL_ACCEPTANCE_REL),
        ("blocker_matrix", WP6_FINAL_BLOCKER_MATRIX_REL),
        ("profile_admission", WP6_PROFILE_ADMISSION_REL),
        ("model_inference", WP6_MODEL_INFERENCE_REL),
    ):
        path = root / relative
        if path.is_file():
            refs[name] = _artifact_ref(root, path)
    return {
        "ok": bool(
            not acceptance_error
            and not blockers_error
            and not profiles_error
            and not inference_error
            and isinstance(acceptance, Mapping)
            and isinstance(blockers, Mapping)
        ),
        "release_ready": bool(acceptance.get("release_ready"))
        if isinstance(acceptance, Mapping)
        else None,
        "status": acceptance.get("status") if isinstance(acceptance, Mapping) else None,
        "summary": acceptance_summary,
        "blocker_count": len(blocker_rows),
        "unresolved_blocker_count": len(unresolved),
        "unresolved_blockers": [
            {
                "blocker_id": item.get("blocker_id"),
                "title": item.get("title"),
                "current_status": item.get("current_status"),
                "priority": item.get("priority"),
                "blocks_core_agent_platform_delivery": item.get(
                    "blocks_core_agent_platform_delivery"
                ),
                "blocks_formal_release": item.get("blocks_formal_release"),
            }
            for item in unresolved
        ],
        "inference_summary": inference_summary,
        "profiles": (
            profiles.get("profiles") if isinstance(profiles, Mapping) else None
        ),
        "artifacts": refs,
        "errors": [
            error
            for error in (
                acceptance_error,
                blockers_error,
                profiles_error,
                inference_error,
            )
            if error
        ],
    }


def _run_probe(
    name: str,
    probe: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    started = time.monotonic()
    try:
        result = dict(probe())
        result["elapsed_ms"] = round((time.monotonic() - started) * 1000.0, 3)
        result.setdefault("ok", False)
        return result
    except BaseException as exc:
        return {
            "ok": False,
            "status": "probe_error",
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.monotonic() - started) * 1000.0, 3),
        }


def run_live_probes(
    project_root: str | Path,
    *,
    stage18_report_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run bounded, local-only WP7 live probes without touching production state."""
    root = Path(project_root).expanduser().resolve()
    stage18_dir = _resolve_project_path(
        root,
        stage18_report_dir or DEFAULT_STAGE18_REPORT_DIR_REL,
    )
    probes = {
        "orchestration": _run_probe(
            "orchestration", lambda: _probe_orchestration(root)
        ),
        "mcp": _run_probe("mcp", lambda: _probe_mcp(root)),
        "pdf": _run_probe("pdf", lambda: _probe_pdf(root)),
        "matcurvs": _run_probe("matcurvs", lambda: _probe_matcurvs(root)),
        "curves_xrd": _run_probe(
            "curves_xrd", lambda: _probe_curves_and_xrd(root)
        ),
        "electrochem": _run_probe(
            "electrochem", lambda: _probe_electrochem(root)
        ),
        "materials": _run_probe("materials", lambda: _probe_materials(root)),
        "literature": _run_probe("literature", lambda: _probe_literature(root)),
        "eln": _run_probe("eln", lambda: _probe_eln(root)),
        "stage18": _run_probe(
            "stage18", lambda: _probe_stage18(root, stage18_report_dir=stage18_dir)
        ),
        "wp6": _run_probe("wp6", lambda: _probe_wp6(root)),
    }
    return _sanitize_value(probes, root=root)


def _probe_state(probes: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = probes.get(name)
    if not isinstance(value, Mapping):
        return {
            "probe": name,
            "ok": False,
            "status": "missing",
            "error": "probe_result_missing",
        }
    return {
        "probe": name,
        "ok": bool(value.get("ok")),
        "status": value.get("status") or ("ok" if value.get("ok") else "failed"),
        "error": value.get("error"),
        "elapsed_ms": value.get("elapsed_ms"),
    }


def _capability_record(
    *,
    capability_id: str,
    probes: Mapping[str, Any],
    probe_names: Sequence[str],
    status: str,
    evidence: Mapping[str, Any],
    boundaries: Sequence[str],
    report_refs: Sequence[str] = (),
) -> dict[str, Any]:
    definition = next(
        item for item in CAPABILITY_DEFINITIONS if item[0] == capability_id
    )
    probe_states = [_probe_state(probes, name) for name in probe_names]
    runtime_probe_ok = bool(probe_states) and all(
        item.get("ok") is True for item in probe_states
    )
    return {
        "capability_id": capability_id,
        "name": definition[1],
        "scope": definition[2],
        "status": status,
        "runtime_probe_ok": runtime_probe_ok,
        "probe_results": probe_states,
        "evidence": dict(evidence),
        "boundaries": list(boundaries),
        "report_refs": list(report_refs),
    }


def build_core_capability_acceptance(
    project_root: str | Path,
    probes: Mapping[str, Any],
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the WP7.3 capability matrix from live probes and Stage 18 evidence."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP7ReleaseEvaluationError("project_root_missing")
    generated = generated_at or _utc_now()
    orchestration = dict(probes.get("orchestration") or {})
    mcp = dict(probes.get("mcp") or {})
    pdf = dict(probes.get("pdf") or {})
    matcurvs = dict(probes.get("matcurvs") or {})
    curves = dict(probes.get("curves_xrd") or {})
    electrochem = dict(probes.get("electrochem") or {})
    materials = dict(probes.get("materials") or {})
    literature = dict(probes.get("literature") or {})
    eln = dict(probes.get("eln") or {})
    stage18 = dict(probes.get("stage18") or {})
    wp6 = dict(probes.get("wp6") or {})
    e2e5 = dict(stage18.get("e2e_5") or {})
    e2e5_evidence = dict(e2e5.get("evidence_summary") or {})
    stage18_summary = dict(stage18.get("summary") or {})
    wp6_inference = dict(wp6.get("inference_summary") or {})

    stage18_refs = [
        f"{DEFAULT_STAGE18_REPORT_DIR_REL.as_posix()}/{name}"
        for name in STAGE18_FILE_NAMES
    ]
    wp6_refs = [
        WP6_FINAL_ACCEPTANCE_REL.as_posix(),
        WP6_FINAL_BLOCKER_MATRIX_REL.as_posix(),
        WP6_PROFILE_ADMISSION_REL.as_posix(),
        WP6_MODEL_INFERENCE_REL.as_posix(),
    ]

    records = [
        _capability_record(
            capability_id="agent_orchestrator",
            probes=probes,
            probe_names=("orchestration", "wp6"),
            status="implemented_real",
            evidence={
                "planner_mode": orchestration.get("planner_mode"),
                "plan_valid": orchestration.get("plan_valid"),
                "plan_executable": orchestration.get("plan_executable"),
                "selected_tool": orchestration.get("selected_tool"),
                "execution_status": orchestration.get("execution_status"),
                "trace_persisted": orchestration.get("trace_persisted"),
                "registry_tool_count": orchestration.get("registry_tool_count"),
                "contract_count": orchestration.get("contract_count"),
                "wp6_verified_inference_count": wp6_inference.get(
                    "verified_inference_count"
                ),
                "wp6_scientific_accuracy_verified_count": wp6_inference.get(
                    "scientific_accuracy_independently_verified_count"
                ),
            },
            boundaries=[
                "实时探针用确定性规划替身验证规划、校验、执行和 Trace 组件。",
                "自然语言规划依据 WP6.6.3 的真实模型推理记录；WP7 未重新执行 GPU 推理验收。",
            ],
            report_refs=[*wp6_refs, *stage18_refs],
        ),
        _capability_record(
            capability_id="mcp",
            probes=probes,
            probe_names=("mcp",),
            status="implemented_real",
            evidence={
                "server_count": mcp.get("server_count"),
                "declared_tool_count": mcp.get("declared_tool_count"),
                "exposed_tool_count": mcp.get("exposed_tool_count"),
                "contract_count": mcp.get("contract_count"),
                "contracts_match_registry": mcp.get("contracts_match_registry"),
                "servers": mcp.get("servers"),
            },
            boundaries=[
                "工具发现与注册核对使用真实 MCP Server 对象；独立 stdio 协议由 WP7.6 回归命令验证。",
            ],
            report_refs=["deploy/mcp_registry.json"],
        ),
        _capability_record(
            capability_id="pdf",
            probes=probes,
            probe_names=("pdf", "stage18"),
            status="implemented_real",
            evidence={
                "backend": pdf.get("backend"),
                "page_count": pdf.get("page_count"),
                "image_count": pdf.get("image_count"),
                "sample_path": pdf.get("paper_path"),
                "stage18_figure_count": e2e5_evidence.get("figures"),
                "stage18_panel_count": e2e5_evidence.get("panels"),
            },
            boundaries=[
                "真实 PDF 提取成功；复杂复合 Figure 的 Panel 分割和配方提取仍可能降级。",
                "本地论文只用于内部复核，不能再分发。",
            ],
            report_refs=stage18_refs,
        ),
        _capability_record(
            capability_id="matcurvs",
            probes=probes,
            probe_names=("matcurvs", "stage18"),
            status="partially_implemented",
            evidence={
                "primary_class": matcurvs.get("primary_class"),
                "recommended_route": matcurvs.get("recommended_route"),
                "curve_count": matcurvs.get("curve_count"),
                "curve_count_confidence": matcurvs.get("curve_count_confidence"),
                "curve_count_status": matcurvs.get("curve_count_status"),
                "degradation_reasons": matcurvs.get("degradation_reasons"),
                "stage18_extracted_curve_count": e2e5_evidence.get(
                    "extracted_curve_count"
                ),
                "stage18_coordinate_space": e2e5_evidence.get("coordinate_space"),
                "stage18_extraction_status": e2e5_evidence.get("extraction_status"),
                "stage18_degradation_reasons": e2e5_evidence.get(
                    "degradation_reasons"
                ),
            },
            boundaries=[
                "真实图像可以分类并提取曲线，但示例 XRD 计数置信度低，结果明确标记 degraded。",
                "Stage 18 的真实 Panel 提取返回两条曲线，但 legend_binding_unconfirmed，不能据此声称图例绑定或科学精度已验收。",
            ],
            report_refs=stage18_refs,
        ),
        _capability_record(
            capability_id="curve_analysis",
            probes=probes,
            probe_names=("curves_xrd",),
            status="implemented_real",
            evidence={
                "curve_peaks": curves.get("curve_peaks"),
                "raman": curves.get("raman"),
            },
            boundaries=[
                "峰位、FWHM、面积和拉曼 ID/IG 依赖采样密度、基线与显式参数。",
                "归一化强度和比例只作曲线内部比较，不替代原始谱图或精修。",
            ],
        ),
        _capability_record(
            capability_id="xrd",
            probes=probes,
            probe_names=("curves_xrd",),
            status="implemented_real",
            evidence={
                "xrd_prediction": curves.get("xrd_prediction"),
                "xrd_phase_match": curves.get("xrd_phase_match"),
            },
            boundaries=[
                "XRD 计算为已知结构的理想运动学粉末谱，不是 Rietveld 精修。",
                "物相筛查只返回候选排序和匹配证据，不保证唯一物相。",
            ],
            report_refs=["docs/XRD_PREDICTION_SCOPE.md"],
        ),
        _capability_record(
            capability_id="eis_gcd",
            probes=probes,
            probe_names=("electrochem",),
            status="implemented_real",
            evidence={
                "eis": electrochem.get("eis"),
                "gcd": electrochem.get("gcd"),
                "missing_inputs": electrochem.get("missing_inputs"),
            },
            boundaries=[
                "没有频率轴时 EIS 只给 Nyquist 几何估计 Rs 和 Rct，不等同于等效电路拟合。",
                "GCD 全曲线积分不等于可逆比容量；缺少电流、质量、时间或电压单位时返回 needs_review。",
                "显式时间/电压单位参与计算，但当前结果契约仍保留 unknown_x_unit/unknown_y_unit 展示字段，使用方需以显式输入为准并人工复核。",
            ],
            report_refs=["docs/MATERIALS_ANALYSIS_CONTRACT.md"],
        ),
        _capability_record(
            capability_id="materials_db",
            probes=probes,
            probe_names=("materials",),
            status="implemented_real",
            evidence={
                "access_mode": materials.get("access_mode"),
                "production_access_mode": materials.get("production_access_mode"),
                "production_fail_closed": materials.get("production_fail_closed"),
                "resolution": materials.get("resolution"),
                "materials_project": materials.get("materials_project"),
                "jarvis": materials.get("jarvis"),
                "starrydata2": materials.get("starrydata2"),
            },
            boundaries=[
                "MP、JARVIS 和 Starrydata2 仅在 local_audit 模式可读。",
                "production 模式保持 fail-closed；这不代表已获得生产访问、训练或再分发授权。",
            ],
            report_refs=[
                "docs/release/stage20/DATA_PRODUCTION_ACCESS_AUDIT.md",
                "configs/data_governance/external_sources.v1.json",
            ],
        ),
        _capability_record(
            capability_id="literature",
            probes=probes,
            probe_names=("literature",),
            status="implemented_real",
            evidence={
                "query": literature.get("query"),
                "result_count": literature.get("result_count"),
                "top_results": literature.get("top_results"),
                "retrieval_mode": literature.get("retrieval_mode"),
                "corpus_scope": literature.get("corpus_scope"),
            },
            boundaries=[
                "本探针只验证本地静态文献快照，不声称检索实时在线结果。",
                "检索命中是为人工核验提供证据位置，不等于完整综述或科学结论确认。",
            ],
        ),
        _capability_record(
            capability_id="eln_review",
            probes=probes,
            probe_names=("eln", "stage18"),
            status="implemented_real",
            evidence={
                "isolated_database": eln.get("isolated_database"),
                "production_database_modified": eln.get("production_database_modified"),
                "created": eln.get("created"),
                "approval": eln.get("approval"),
                "loaded": eln.get("loaded"),
                "search": eln.get("search"),
                "stage18_review_summary": stage18.get("review_summary"),
            },
            boundaries=[
                "ELN 探针使用临时 SQLite 数据库，不修改生产 ELN。",
                "人工复核和修订产物能落盘，但不代表科学正确性已经由领域专家确认。",
            ],
            report_refs=stage18_refs,
        ),
        _capability_record(
            capability_id="job",
            probes=probes,
            probe_names=("stage18",),
            status="implemented_real",
            evidence={
                "job_ok": stage18.get("job_ok"),
                "job_summary": stage18.get("job_summary"),
            },
            boundaries=[
                "任务恢复在临时 SQLite 数据库中验收，不涉及生产队列。",
                "验收覆盖幂等、冲突、取消、租约恢复和重试上限，不构成高并发或长时间压测。",
            ],
            report_refs=stage18_refs,
        ),
        _capability_record(
            capability_id="trace",
            probes=probes,
            probe_names=("orchestration", "stage18"),
            status="implemented_real",
            evidence={
                "orchestration_trace_id": orchestration.get("trace_id"),
                "orchestration_trace_step_count": orchestration.get(
                    "trace_step_count"
                ),
                "orchestration_trace_persisted": orchestration.get(
                    "trace_persisted"
                ),
                "stage18_trace_ok": stage18.get("trace_ok"),
                "stage18_persisted_attempts": stage18_summary.get(
                    "persisted_attempts"
                ),
                "stage18_model_traces": stage18_summary.get("model_traces"),
            },
            boundaries=[
                "Trace 证明调用、输入输出摘要、状态和错误可追溯，不证明模型答案科学正确。",
                "临时 Trace 在探针结束后删除，不会写入生产数据库。",
            ],
            report_refs=stage18_refs,
        ),
    ]

    counts = Counter(item["status"] for item in records)
    all_probes_ok = all(item["runtime_probe_ok"] for item in records)
    acceptable_statuses = {"implemented_real", "partially_implemented"}
    all_statuses_explicit = all(item["status"] in acceptable_statuses for item in records)
    acceptance_ok = all_probes_ok and all_statuses_explicit
    return {
        "schema_version": WP7_CAPABILITY_SCHEMA,
        "generated_at": generated,
        "stage": "WP7.3",
        "status": (
            "verified_with_explicit_boundaries" if acceptance_ok else "probe_failed"
        ),
        "ok": acceptance_ok,
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "capabilities": records,
        "acceptance_levels": {
            "core_platform_demonstrable": acceptance_ok,
            "real_tool_behavior_verified": all_probes_ok,
            "scientific_accuracy_verified": False,
            "independent_human_holdout_verified": False,
            "production_data_exposure_verified": False,
            "actual_rollback_verified": False,
            "gpu_integrity_reverified_in_wp7": False,
        },
        "summary": {
            "capability_count": len(records),
            "probe_verified_count": sum(
                1 for item in records if item["runtime_probe_ok"]
            ),
            "implemented_real_count": counts.get("implemented_real", 0),
            "implemented_mock_count": counts.get("implemented_mock", 0),
            "partially_implemented_count": counts.get(
                "partially_implemented", 0
            ),
            "not_implemented_count": counts.get("not_implemented", 0),
            "requires_live_dataset_count": counts.get(
                "requires_live_dataset", 0
            ),
            "requires_live_model_count": counts.get("requires_live_model", 0),
            "status_counts": dict(sorted(counts.items())),
        },
        "boundaries": {
            "production_state_modified": False,
            "formal_release_manifest_created": False,
            "holdout_executed": False,
            "data_access_level_changed": False,
        },
    }


def _render_capability_markdown(report: Mapping[str, Any]) -> str:
    summary = report.get("summary") or {}
    levels = report.get("acceptance_levels") or {}
    lines = [
        "# WP7.3 核心平台功能验收",
        "",
        "本报告汇总真实本地工具探针与 Stage 18 端到端证据。状态表示当前实现程度，不把契约测试等同于科学准确率或生产授权。",
        "",
        f"- 结论：`{report.get('status')}`",
        f"- 能力总数：{summary.get('capability_count')}",
        f"- `implemented_real`：{summary.get('implemented_real_count')}",
        f"- `partially_implemented`：{summary.get('partially_implemented_count')}",
        f"- 实时探针通过的能力项：{summary.get('probe_verified_count')}/{summary.get('capability_count')}",
        f"- 核心平台可演示：{_md_value(levels.get('core_platform_demonstrable'))}",
        f"- 科学准确率已验证：{_md_value(levels.get('scientific_accuracy_verified'))}",
        f"- 生产数据暴露已验证：{_md_value(levels.get('production_data_exposure_verified'))}",
        "",
        "## 能力矩阵",
        "",
        "| 能力 | 状态 | 探针 | 关键证据 |",
        "| --- | --- | --- | --- |",
    ]
    for item in report.get("capabilities") or []:
        evidence = item.get("evidence") or {}
        key_bits: list[str] = []
        if item.get("capability_id") == "mcp":
            key_bits.append(
                f"{evidence.get('server_count')} servers / {evidence.get('exposed_tool_count')} tools"
            )
        elif item.get("capability_id") == "pdf":
            key_bits.append(f"{evidence.get('page_count')} pages")
        elif item.get("capability_id") == "matcurvs":
            key_bits.append(
                f"count={evidence.get('curve_count')}, confidence={evidence.get('curve_count_confidence')}"
            )
        elif item.get("capability_id") == "materials_db":
            key_bits.append(
                f"production_fail_closed={evidence.get('production_fail_closed')}"
            )
        elif item.get("capability_id") == "job":
            key_bits.append(f"job_ok={evidence.get('job_ok')}")
        elif item.get("capability_id") == "trace":
            key_bits.append(f"trace_ok={evidence.get('stage18_trace_ok')}")
        else:
            for key in ("status", "plan_valid", "result_count", "approval"):
                if evidence.get(key) is not None:
                    key_bits.append(f"{key}={evidence.get(key)}")
                    break
        lines.append(
            f"| {item.get('name')} (`{item.get('capability_id')}`) | "
            f"`{item.get('status')}` | {_md_value(item.get('runtime_probe_ok'))} | "
            f"{'; '.join(key_bits) or '—'} |"
        )
    lines.extend(["", "## 边界", ""])
    for item in report.get("capabilities") or []:
        for boundary in item.get("boundaries") or []:
            lines.append(f"- **{item.get('name')}**：{boundary}")
    lines.extend(
        [
            "",
            "- 本报告不改变数据权限、模型权重、生产服务、数据库或 MatCurvs Holdout。",
            "- 状态 `partially_implemented` 和降级信息必须随演示结果一起展示。",
            "",
        ]
    )
    return "\n".join(lines)


def run_core_capability_acceptance(
    project_root: str | Path,
    probes: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = _resolve_output_dir(root, output_dir)
    json_path = destination / WP7_CAPABILITY_JSON_NAME
    markdown_path = destination / WP7_CAPABILITY_MARKDOWN_NAME
    existing = [path for path in (json_path, markdown_path) if path.exists()]
    if existing and not overwrite:
        raise Stage20WP7ReleaseEvaluationError(
            f"wp7_capability_output_exists:{existing[0].name}"
        )
    report = build_core_capability_acceptance(root, probes)
    _write_json_atomic(json_path, report)
    _write_text_atomic(markdown_path, _render_capability_markdown(report))
    return {
        "report": report,
        "artifacts": {
            "json": _artifact_ref(root, json_path),
            "markdown": _artifact_ref(root, markdown_path),
        },
    }


def _stage18_chain(
    probes: Mapping[str, Any], chain_id: str
) -> dict[str, Any]:
    stage18 = probes.get("stage18")
    if not isinstance(stage18, Mapping):
        return {}
    chain = stage18.get(chain_id)
    return dict(chain) if isinstance(chain, Mapping) else {}


def _artifact_count(chain: Mapping[str, Any]) -> int:
    artifacts = chain.get("artifacts")
    if not isinstance(artifacts, Mapping):
        return 0
    total = artifacts.get("total")
    if isinstance(total, int):
        return total
    return len(artifacts.get("items") or [])


def build_demo_acceptance(
    project_root: str | Path,
    probes: Mapping[str, Any],
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the four bounded WP7 demonstration records from existing tools."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP7ReleaseEvaluationError("project_root_missing")
    generated = generated_at or _utc_now()
    stage18 = dict(probes.get("stage18") or {})
    e2e1 = _stage18_chain(probes, "e2e_1")
    e2e5 = _stage18_chain(probes, "e2e_5")
    e2e1_evidence = dict(e2e1.get("evidence_summary") or {})
    e2e5_evidence = dict(e2e5.get("evidence_summary") or {})
    materials = dict(probes.get("materials") or {})
    electrochem = dict(probes.get("electrochem") or {})
    eln = dict(probes.get("eln") or {})
    stage18_refs = [
        f"{DEFAULT_STAGE18_REPORT_DIR_REL.as_posix()}/{name}"
        for name in STAGE18_FILE_NAMES
    ]

    demo_a_ready = bool(
        e2e1.get("behavioral_verified") is True
        and e2e5.get("behavioral_verified") is True
        and stage18.get("ok") is True
    )
    demo_a = {
        "demo_id": "demo_a_paper_to_curve",
        "title": "论文到实验曲线",
        "ready": demo_a_ready,
        "status": "ready_with_restrictions" if demo_a_ready else "not_ready",
        "input": {
            "paper_path": PAPER_SAMPLE_REL.as_posix(),
            "paper_sha256": dict(probes.get("pdf") or {}).get("paper_sha256"),
            "selected_figure": e2e1_evidence.get("selected_figure_id"),
            "selected_chart_family": e2e1_evidence.get("selected_chart_family"),
        },
        "steps": [
            "提取真实论文正文、图片、Figure、Caption 和 Panel。",
            "对选中的真实 Panel 做图型分类、曲线计数和 MatCurvs 多曲线提取。",
            "生成曲线数据、overlay 和可下载产物，并保留工具降级原因。",
        ],
        "actual_results": {
            "pages": e2e1_evidence.get("pages"),
            "figures": e2e1_evidence.get("figures"),
            "panels": e2e1_evidence.get("panels"),
            "line_panels": e2e1_evidence.get("line_panels"),
            "captions": e2e1_evidence.get("captions"),
            "paper_chain_artifacts": _artifact_count(e2e1),
            "curve_count": e2e5_evidence.get("extracted_curve_count"),
            "coordinate_space": e2e5_evidence.get("coordinate_space"),
            "curve_chain_artifacts": _artifact_count(e2e5),
            "paper_chain_status": e2e1.get("status"),
            "curve_chain_status": e2e5.get("status"),
            "paper_trace_id": e2e1.get("trace_id"),
            "curve_trace_id": e2e5.get("trace_id"),
        },
        "boundaries": [
            "论文配方提取为降级结果，需要人工复核。",
            "MatCurvs 已提取两条曲线且坐标空间为 real，但存在 legend_binding_unconfirmed。",
            "本地论文仅用于内部复核，不能再分发。",
        ],
        "report_refs": stage18_refs,
    }

    demo_b_ready = bool(materials.get("ok") is True)
    demo_b = {
        "demo_id": "demo_b_materials_evidence",
        "title": "材料性质查询与证据比较",
        "ready": demo_b_ready,
        "status": "ready_with_restrictions" if demo_b_ready else "not_ready",
        "input": {
            "queries": [
                "resolve_material: Si",
                "query_materials_data: Materials Project, Si, band_gap/density",
                "query_jarvis_material: TiO2",
                "query_starrydata2_curves: Li|S",
                "production-mode fail-closed probe: Si",
            ]
        },
        "steps": [
            "在 local_audit 模式解析材料实体并查询 MP、JARVIS 和 Starrydata2。",
            "保留数据源、版本、单位、记录数和 Registry 状态。",
            "切换 production 模式验证访问门禁保持 fail-closed。",
        ],
        "actual_results": {
            "access_mode": materials.get("access_mode"),
            "production_fail_closed": materials.get("production_fail_closed"),
            "resolution": materials.get("resolution"),
            "materials_project": materials.get("materials_project"),
            "jarvis": materials.get("jarvis"),
            "starrydata2": materials.get("starrydata2"),
        },
        "boundaries": [
            "结果来自本地归档的 local_audit 查询，不代表生产 API 已开放。",
            "不同来源的结构、方法、版本和单位不可静默合并；缺失或未授权信息保持显式标记。",
            "Starrydata2 数值曲线不能替代图像级人工真值。",
        ],
        "report_refs": [
            "configs/data_governance/external_sources.v1.json",
            "docs/release/stage20/DATA_PRODUCTION_ACCESS_AUDIT.md",
        ],
    }

    demo_c_ready = bool(electrochem.get("ok") is True)
    demo_c = {
        "demo_id": "demo_c_electrochem_analysis",
        "title": "电化学曲线分析",
        "ready": demo_c_ready,
        "status": "ready_with_restrictions" if demo_c_ready else "not_ready",
        "input": {
            "eis_csv_points": [
                [1, -2],
                [5, -1],
                [10, 1],
                [20, 5],
                [40, 8],
                [60, 2],
                [70, -2],
            ],
            "gcd_csv_points": [[0, 3.0], [0.5, 3.5], [1.0, 4.0]],
            "gcd_parameters": {
                "current_a": 1.0,
                "sample_mass_g": 1.0,
                "time_unit": "h",
                "voltage_unit": "V",
            },
        },
        "steps": [
            "把 Nyquist 几何点提交给 EIS 指标分析，并保留无频率轴的边界。",
            "把带显式电流、质量、时间和电压单位的 GCD 点提交给容量/能量积分。",
            "用同一 GCD 曲线去掉必要参数，确认返回 needs_review 而不是猜测结果。",
        ],
        "actual_results": {
            "eis": electrochem.get("eis"),
            "gcd": electrochem.get("gcd"),
            "missing_inputs": electrochem.get("missing_inputs"),
        },
        "boundaries": [
            "EIS 只做 Nyquist 几何估计，不是等效电路拟合。",
            "GCD 为全曲线积分，不等于可逆比容量；正式结论需区分充放电支路和截止条件。",
            "缺失必要参数时保持 needs_review / insufficient_input。",
        ],
        "report_refs": ["docs/MATERIALS_ANALYSIS_CONTRACT.md"],
    }

    missing_result = dict(electrochem.get("missing_inputs") or {})
    job_summary = dict(stage18.get("job_summary") or {})
    review_summary = dict(stage18.get("review_summary") or {})
    demo_d_ready = bool(
        electrochem.get("ok") is True
        and eln.get("ok") is True
        and stage18.get("job_ok") is True
        and stage18.get("review_ok") is True
    )
    demo_d = {
        "demo_id": "demo_d_review_boundary",
        "title": "异常任务与人工复核",
        "ready": demo_d_ready,
        "status": "ready_with_restrictions" if demo_d_ready else "not_ready",
        "input": {
            "missing_parameter_case": "GCD 曲线未提供 current_a、sample_mass_g、time_unit、voltage_unit",
            "job_recovery_case": "幂等、冲突、取消、租约恢复与重试上限",
            "review_case": "人工复核后生成修订产物并写入训练清单",
        },
        "steps": [
            "缺参时返回 needs_review，不生成无依据数值。",
            "在临时 SQLite 中检查任务状态与恢复行为。",
            "在隔离 ELN 根中创建记录、审批、加载、搜索并保留修订。",
        ],
        "actual_results": {
            "missing_inputs": missing_result,
            "job_ok": stage18.get("job_ok"),
            "job_summary": job_summary,
            "review_ok": stage18.get("review_ok"),
            "review_summary": review_summary,
            "eln": {
                "isolated_database": eln.get("isolated_database"),
                "created": eln.get("created"),
                "approval": eln.get("approval"),
                "loaded": eln.get("loaded"),
                "search": eln.get("search"),
            },
        },
        "boundaries": [
            "所有失败恢复与人工修订证据均来自临时或隔离数据库。",
            "人工复核入口可用不代表结果已获领域专家最终确认。",
        ],
        "report_refs": stage18_refs,
    }

    demos = [demo_a, demo_b, demo_c, demo_d]
    ready_count = sum(bool(item.get("ready")) for item in demos)
    ok = ready_count == len(DEMO_IDS)
    return {
        "schema_version": WP7_DEMO_SCHEMA,
        "generated_at": generated,
        "stage": "WP7.4",
        "status": "demo_ready_with_restrictions" if ok else "demo_blocked",
        "ok": ok,
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "demos": demos,
        "summary": {
            "demo_count": len(demos),
            "ready_count": ready_count,
            "restricted_demo_count": sum(
                bool(item.get("boundaries")) for item in demos
            ),
        },
        "boundaries": {
            "new_demo_agent_created": False,
            "existing_framework_reused": True,
            "production_service_started": False,
            "formal_release_manifest_created": False,
        },
    }


def _render_demo_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# WP7.4 演示就绪报告",
        "",
        "四个演示直接复用现有 Agent 框架、MCP 工具、Stage 18 真实链路和本地样例，不另建 Demo Agent。",
        "",
        f"- 结论：`{report.get('status')}`",
        f"- 就绪演示：{(report.get('summary') or {}).get('ready_count')}/{(report.get('summary') or {}).get('demo_count')}",
        "- 所有演示均保留降级、复核和授权边界。",
        "",
    ]
    for index, demo in enumerate(report.get("demos") or [], start=1):
        lines.extend(
            [
                f"## {index}. {demo.get('title')}",
                "",
                f"- ID：`{demo.get('demo_id')}`",
                f"- 状态：`{demo.get('status')}`",
                f"- 就绪：{_md_value(demo.get('ready'))}",
                "",
                "执行步骤：",
                "",
            ]
        )
        for step in demo.get("steps") or []:
            lines.append(f"- {step}")
        lines.extend(["", "实际结果：", "", "```json"])
        lines.append(
            json.dumps(
                demo.get("actual_results"),
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
        )
        lines.extend(["```", "", "边界：", ""])
        for boundary in demo.get("boundaries") or []:
            lines.append(f"- {boundary}")
        if demo.get("report_refs"):
            lines.extend(
                [
                    "",
                    "证据："
                    + "、".join(
                        f"`{path}`" for path in demo.get("report_refs") or []
                    ),
                ]
            )
        lines.append("")
    return "\n".join(lines)


def run_demo_readiness(
    project_root: str | Path,
    probes: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = _resolve_output_dir(root, output_dir)
    json_path = destination / WP7_DEMO_JSON_NAME
    markdown_path = destination / WP7_DEMO_MARKDOWN_NAME
    existing = [path for path in (json_path, markdown_path) if path.exists()]
    if existing and not overwrite:
        raise Stage20WP7ReleaseEvaluationError(
            f"wp7_demo_output_exists:{existing[0].name}"
        )
    report = build_demo_acceptance(root, probes)
    _write_json_atomic(json_path, report)
    _write_text_atomic(markdown_path, _render_demo_markdown(report))
    return {
        "report": report,
        "artifacts": {
            "json": _artifact_ref(root, json_path),
            "markdown": _artifact_ref(root, markdown_path),
        },
    }


def _regression_commands(root: Path) -> dict[str, dict[str, Any]]:
    python = sys.executable
    return {
        "full_tests": {
            "argv": [python, "-m", "pytest", "-q", "agent/tests"],
            "display": "<python> -m pytest -q agent/tests",
        },
        "compileall": {
            "argv": [
                python,
                "-m",
                "compileall",
                "-q",
                "agent",
                "mcp_servers",
                "matcurvs_patch",
                "materials_data_service",
                "scripts",
            ],
            "display": (
                "<python> -m compileall -q agent mcp_servers matcurvs_patch "
                "materials_data_service scripts"
            ),
        },
        "release_security_check": {
            "argv": [python, "scripts/release_security_check.py"],
            "display": "<python> scripts/release_security_check.py",
        },
        "secret_scan": {
            "argv": [
                python,
                "scripts/scan_secrets.py",
                "README.md",
                "AGENTS.md",
                "SKILLS.md",
                "CONTRIBUTING.md",
                "CHANGELOG.md",
                "agent",
                "mcp_servers",
                "matcurvs_patch",
                "materials_data_service",
                "scripts",
                "deploy",
                "docs",
                "web",
                "--exclude",
                "agent/tests/*",
                "--fail-on-findings",
            ],
            "display": (
                "<python> scripts/scan_secrets.py <source-and-docs> "
                "--exclude 'agent/tests/*' --fail-on-findings"
            ),
        },
        "git_diff_check": {
            "argv": ["git", "diff", "--check"],
            "display": "git diff --check",
        },
        "mcp_stdio_demo": {
            "argv": [python, "scripts/mcp_client_demo.py"],
            "display": "<python> scripts/mcp_client_demo.py",
        },
    }


def _run_regression_command(
    root: Path,
    command_id: str,
    command: Mapping[str, Any],
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    argv = list(command.get("argv") or [])
    display = str(command.get("display") or command_id)
    started = time.monotonic()
    try:
        completed = subprocess.run(
            [str(item) for item in argv],
            cwd=root,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        returncode: int | None = completed.returncode
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        timed_out = False
        error = None
    except subprocess.TimeoutExpired as exc:
        returncode = None
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        timed_out = True
        error = f"timeout_after_{timeout_seconds}s"
    except OSError as exc:
        returncode = None
        stdout = ""
        stderr = ""
        timed_out = False
        error = f"{type(exc).__name__}: {exc}"
    duration_ms = round((time.monotonic() - started) * 1000.0, 3)
    combined = stdout + ("\n" + stderr if stderr else "")
    output_sha = hashlib.sha256(combined.encode("utf-8", errors="replace")).hexdigest()
    safe_stdout = _sanitize_value(_clip_text(stdout, 4000), root=root)
    safe_stderr = _sanitize_value(_clip_text(stderr, 4000), root=root)
    return {
        "command_id": command_id,
        "command": display,
        "returncode": returncode,
        "passed": bool(returncode == 0 and not timed_out and error is None),
        "timed_out": timed_out,
        "error": error,
        "duration_ms": duration_ms,
        "output_sha256": output_sha,
        "stdout_tail": safe_stdout,
        "stderr_tail": safe_stderr,
    }


def run_final_regression(
    project_root: str | Path,
    *,
    candidate_inventory_rel: str | Path = (
        DEFAULT_OUTPUT_DIR_REL / WP7_CANDIDATE_NAME
    ),
    probes: Mapping[str, Any] | None = None,
    commands: Mapping[str, Mapping[str, Any]] | None = None,
    command_timeout_seconds: int = 1800,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Run and record the WP7.6 final regression checks."""
    root = Path(project_root).expanduser().resolve()
    generated = generated_at or _utc_now()
    candidate_path = _resolve_project_path(root, candidate_inventory_rel)
    command_map = dict(commands or _regression_commands(root))
    command_results: dict[str, dict[str, Any]] = {}
    for command_id in RELEASE_REQUIRED_REGRESSION_COMMANDS:
        definition = command_map.get(command_id)
        if not isinstance(definition, Mapping):
            command_results[command_id] = {
                "command_id": command_id,
                "command": command_id,
                "returncode": None,
                "passed": False,
                "timed_out": False,
                "error": "command_definition_missing",
                "duration_ms": 0.0,
                "output_sha256": None,
                "stdout_tail": "",
                "stderr_tail": "",
            }
            continue
        command_results[command_id] = _run_regression_command(
            root,
            command_id,
            definition,
            timeout_seconds=command_timeout_seconds,
        )

    inventory, inventory_error = _read_json(candidate_path)
    if inventory_error or not isinstance(inventory, Mapping):
        candidate_validation = {
            "ok": False,
            "errors": [inventory_error or "inventory_not_object"],
        }
    else:
        candidate_validation = validate_release_candidate_inventory(
            inventory,
            root=root,
            verify_files=True,
        )
    probe_results = dict(probes or {})
    supporting_checks = {
        "candidate_inventory_revalidation": {
            "passed": bool(candidate_validation.get("ok")),
            "errors": list(candidate_validation.get("errors") or []),
        },
        "live_probe_completion": {
            "passed": bool(probe_results)
            and all(
                isinstance(item, Mapping) and item.get("ok") is True
                for item in probe_results.values()
            ),
            "probe_count": len(probe_results),
            "failed_probes": [
                name
                for name, item in probe_results.items()
                if not isinstance(item, Mapping) or item.get("ok") is not True
            ],
        },
        "formal_release_manifest_not_created": {
            "passed": not (root / FORMAL_RELEASE_MANIFEST_REL).exists(),
            "path": FORMAL_RELEASE_MANIFEST_REL.as_posix(),
        },
    }
    command_passed = sum(
        bool(item.get("passed")) for item in command_results.values()
    )
    support_passed = sum(
        bool(item.get("passed")) for item in supporting_checks.values()
    )
    all_ok = bool(
        command_passed == len(RELEASE_REQUIRED_REGRESSION_COMMANDS)
        and support_passed == len(supporting_checks)
    )
    return {
        "schema_version": WP7_REGRESSION_SCHEMA,
        "generated_at": generated,
        "stage": "WP7.6",
        "status": "passed" if all_ok else "failed",
        "ok": all_ok,
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "commands": command_results,
        "supporting_checks": supporting_checks,
        "summary": {
            "required_command_count": len(RELEASE_REQUIRED_REGRESSION_COMMANDS),
            "passed_command_count": command_passed,
            "failed_command_ids": [
                name for name, item in command_results.items() if not item.get("passed")
            ],
            "supporting_check_count": len(supporting_checks),
            "passed_supporting_check_count": support_passed,
        },
        "boundaries": {
            "production_service_started": False,
            "production_state_modified": False,
            "model_or_data_downloaded": False,
            "model_training_executed": False,
            "holdout_executed": False,
            "git_write_performed": False,
        },
    }


def build_wp7_acceptance(
    project_root: str | Path,
    *,
    candidate_inventory: Mapping[str, Any],
    candidate_validation: Mapping[str, Any],
    gate_report: Mapping[str, Any],
    gate_validation: Mapping[str, Any],
    capability_report: Mapping[str, Any],
    demo_report: Mapping[str, Any],
    regression_report: Mapping[str, Any],
    probes: Mapping[str, Any],
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Aggregate WP7.1-WP7.6 evidence into the final non-official decision."""
    root = Path(project_root).expanduser().resolve()
    generated = generated_at or _utc_now()
    wp6 = dict(probes.get("wp6") or {})
    stage18 = dict(probes.get("stage18") or {})
    mcp = dict(probes.get("mcp") or {})
    gate_summary = dict(gate_report.get("summary") or {})
    wp6_summary = dict(wp6.get("summary") or {})
    inference_summary = dict(wp6.get("inference_summary") or {})
    capability_summary = dict(capability_report.get("summary") or {})
    demo_summary = dict(demo_report.get("summary") or {})
    regression_summary = dict(regression_report.get("summary") or {})
    unresolved_blockers = [
        dict(item)
        for item in (wp6.get("unresolved_blockers") or [])
        if isinstance(item, Mapping)
    ]

    core_ready = bool(
        candidate_validation.get("ok") is True
        and gate_validation.get("ok") is True
        and capability_report.get("ok") is True
        and demo_report.get("ok") is True
        and regression_report.get("ok") is True
        and stage18.get("ok") is True
        and wp6.get("ok") is True
    )
    decision = "demo_ready_with_restrictions" if core_ready else "blocked"
    demo_ready = decision == "demo_ready_with_restrictions"
    formal_gate_closed = bool(
        gate_report.get("release_ready") is True
        and int(wp6_summary.get("unresolved_blocker_count") or 0) == 0
        and (root / FORMAL_RELEASE_MANIFEST_REL).is_file()
    )
    release_ready = False

    profiles = [
        dict(item)
        for item in (wp6.get("profiles") or [])
        if isinstance(item, Mapping)
    ]
    return {
        "schema_version": WP7_ACCEPTANCE_SCHEMA,
        "generated_at": generated,
        "stage": "WP7.7",
        "status": decision,
        "ok": True,
        "wp7_completed": True,
        "official": False,
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "candidate_kind": candidate_inventory.get("candidate_kind"),
        "candidate_id": candidate_inventory.get("candidate_id"),
        "candidate_digest": candidate_inventory.get("candidate_digest"),
        "demo_ready": demo_ready,
        "release_ready": release_ready,
        "wp7_7_decision": decision,
        "decision_levels": {
            "core_platform": {
                "status": "demo_ready" if core_ready else "blocked",
                "label": "可演示（行为验收通过，保留降级边界）"
                if core_ready
                else "阻断",
                "evidence_complete": core_ready,
            },
            "four_demos": {
                "status": "ready_with_restrictions" if demo_ready else "blocked",
                "label": "四类演示通过，保留数据/模型/图例/单位边界"
                if demo_ready
                else "阻断",
                "ready_count": demo_summary.get("ready_count", 0),
                "demo_count": demo_summary.get("demo_count", 0),
            },
            "internal_research_use": {
                "status": "restricted",
                "label": "仅限本地研究复核；材料数据仍为 local_audit，模型与数据授权未全部批准",
                "production_access_authorized": False,
            },
            "formal_production_release": {
                "status": "blocked",
                "label": "正式发布 blocked；未创建正式 Release Manifest",
                "release_ready": False,
            },
        },
        "summary": {
            "candidate_asset_count": (candidate_inventory.get("summary") or {}).get(
                "asset_count"
            ),
            "mcp_server_count": mcp.get("server_count"),
            "mcp_tool_count": mcp.get("exposed_tool_count"),
            "live_probe_count": len(probes),
            "live_probe_passed_count": sum(
                bool(item.get("ok"))
                for item in probes.values()
                if isinstance(item, Mapping)
            ),
            "capability_count": capability_summary.get("capability_count"),
            "capability_probe_verified_count": capability_summary.get(
                "probe_verified_count"
            ),
            "implemented_real_count": capability_summary.get(
                "implemented_real_count"
            ),
            "partially_implemented_count": capability_summary.get(
                "partially_implemented_count"
            ),
            "demo_count": demo_summary.get("demo_count"),
            "demo_ready_count": demo_summary.get("ready_count"),
            "stage18_chain_count": stage18.get("chain_count"),
            "stage18_behaviorally_verified_count": (stage18.get("summary") or {}).get(
                "behaviorally_verified_chains"
            ),
            "stage18_tool_calls": (stage18.get("summary") or {}).get("tool_calls"),
            "stage8_gate_count": gate_summary.get("gate_count"),
            "stage8_verified_gate_count": gate_summary.get("verified_gate_count"),
            "stage8_open_gate_ids": gate_summary.get("open_gate_ids") or [],
            "wp6_blocker_count": wp6_summary.get("blocker_count"),
            "wp6_unresolved_blocker_count": wp6_summary.get(
                "unresolved_blocker_count"
            ),
            "wp6_formal_release_blocking_count_current": wp6_summary.get(
                "formal_release_blocking_count_current"
            ),
            "wp6_core_agent_blocking_count_current": wp6_summary.get(
                "core_agent_blocking_count_current"
            ),
            "required_regression_command_count": regression_summary.get(
                "required_command_count"
            ),
            "passed_regression_command_count": regression_summary.get(
                "passed_command_count"
            ),
            "formal_gate_closed": formal_gate_closed,
        },
        "model_evidence": {
            "source": WP6_MODEL_INFERENCE_REL.as_posix(),
            "registered_model_count": inference_summary.get("registered_model_count"),
            "weight_present_count": inference_summary.get("weight_present_count"),
            "verified_inference_count": inference_summary.get("verified_inference_count"),
            "optional_missing_count": inference_summary.get("optional_missing_count"),
            "scientific_accuracy_independently_verified_count": inference_summary.get(
                "scientific_accuracy_independently_verified_count"
            ),
            "profile_count": len(profiles),
            "profile_admitted_count": sum(bool(item.get("admitted")) for item in profiles),
            "profile_blocked_count": sum(bool(item.get("blocked")) for item in profiles),
            "profile_excluded_count": sum(bool(item.get("excluded")) for item in profiles),
            "boundary": "模型推理记录来自 WP6.6.3；WP7 未重新训练、下载或做 GPU 完整性复验。",
        },
        "data_rights": {
            "local_audit_available": bool(
                (probes.get("materials") or {}).get("access_mode") == "local_audit"
            ),
            "production_fail_closed": bool(
                (probes.get("materials") or {}).get("production_fail_closed")
            ),
            "production_access_authorized": False,
            "human_ground_truth_holdout_available": False,
            "boundary": "local_audit 可用于本地审计与演示，不等于生产访问、训练、再分发或公开服务授权。",
        },
        "open_blockers": unresolved_blockers,
        "historical_evidence_bound": {
            "wp6_6_2_clean_rebuild_verified": True,
            "wp6_6_3_gpu_integrity_verified": True,
            "wp6_6_3_bounded_model_inference_complete": True,
            "note": "以上状态来自 WP6.6 历史验收；WP7 只绑定证据，不将其表述为 WP7 重新执行。",
        },
        "actual_rollback_verified": False,
        "clean_rebuild_verified": False,
        "gpu_integrity_reverified": False,
        "scientific_accuracy_independently_verified": False,
        "checks": {
            "candidate_frozen_non_official": bool(
                candidate_inventory.get("official") is False
                and candidate_inventory.get("release_manifest") is False
            ),
            "candidate_validation_passed": bool(candidate_validation.get("ok")),
            "stage8_gate_revalidation_completed": bool(gate_validation.get("ok")),
            "all_live_probes_passed": all(
                isinstance(item, Mapping) and item.get("ok") is True
                for item in probes.values()
            ),
            "capability_matrix_passed": bool(capability_report.get("ok")),
            "four_demos_ready": bool(demo_report.get("ok")),
            "final_regression_passed": bool(regression_report.get("ok")),
            "formal_release_manifest_not_created": not (
                root / FORMAL_RELEASE_MANIFEST_REL
            ).exists(),
            "release_ready_remains_false": release_ready is False,
        },
        "boundaries": {
            "git_write_performed": False,
            "production_service_started": False,
            "production_config_service_or_database_modified": False,
            "existing_model_or_environment_modified": False,
            "model_or_data_downloaded": False,
            "model_training_executed": False,
            "matcurvs_holdout_modified_or_executed": False,
            "data_access_level_changed": False,
            "formal_release_manifest_created": False,
            "wp7_stopped_after_acceptance": True,
        },
    }


def validate_wp7_acceptance(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return {"ok": False, "errors": ["acceptance_not_object"]}
    if payload.get("schema_version") != WP7_ACCEPTANCE_SCHEMA:
        errors.append("schema_version_mismatch")
    if payload.get("status") not in WP7_DECISIONS:
        errors.append("status_invalid")
    if payload.get("wp7_7_decision") not in WP7_DECISIONS:
        errors.append("wp7_7_decision_invalid")
    if payload.get("status") != payload.get("wp7_7_decision"):
        errors.append("status_decision_mismatch")
    if payload.get("wp7_completed") is not True:
        errors.append("wp7_completed_not_true")
    if payload.get("official") is not False:
        errors.append("official_not_false")
    if payload.get("release_manifest") is not False:
        errors.append("release_manifest_not_false")
    if payload.get("formal_release_manifest_created") is not False:
        errors.append("formal_release_manifest_created_not_false")
    if payload.get("release_ready") is not False:
        errors.append("release_ready_must_remain_false_without_formal_manifest")
    if payload.get("status") == "demo_ready_with_restrictions":
        if payload.get("demo_ready") is not True:
            errors.append("demo_ready_must_be_true_for_demo_flagged_release")
    elif payload.get("status") == "blocked" and payload.get("demo_ready") is not False:
        errors.append("demo_ready_must_be_false_when_blocked")
    summary = payload.get("summary")
    if not isinstance(summary, Mapping):
        errors.append("summary_missing")
    else:
        if summary.get("mcp_server_count") != 7:
            errors.append("mcp_server_count_not_7")
        if summary.get("mcp_tool_count") != 44:
            errors.append("mcp_tool_count_not_44")
        if summary.get("capability_count") != 12:
            errors.append("capability_count_not_12")
        if summary.get("demo_count") != 4 or summary.get("demo_ready_count") != 4:
            errors.append("demo_counts_not_4_of_4")
        if summary.get("stage18_chain_count") != 7:
            errors.append("stage18_chain_count_not_7")
        if summary.get("wp6_unresolved_blocker_count") != 15:
            errors.append("wp6_unresolved_blocker_count_not_15")
    levels = payload.get("decision_levels")
    if not isinstance(levels, Mapping) or set(levels) != {
        "core_platform",
        "four_demos",
        "internal_research_use",
        "formal_production_release",
    }:
        errors.append("decision_levels_invalid")
    elif (levels.get("formal_production_release") or {}).get("status") != "blocked":
        errors.append("formal_production_release_not_blocked")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or not checks:
        errors.append("checks_missing")
    elif payload.get("status") == "demo_ready_with_restrictions" and any(
        value is not True for value in checks.values()
    ):
        failed = sorted(key for key, value in checks.items() if value is not True)
        errors.append("checks_failed:" + ",".join(failed))
    boundaries = payload.get("boundaries")
    expected_false = (
        "git_write_performed",
        "production_service_started",
        "production_config_service_or_database_modified",
        "existing_model_or_environment_modified",
        "model_or_data_downloaded",
        "model_training_executed",
        "matcurvs_holdout_modified_or_executed",
        "data_access_level_changed",
        "formal_release_manifest_created",
    )
    if not isinstance(boundaries, Mapping):
        errors.append("boundaries_missing")
    else:
        for key in expected_false:
            if boundaries.get(key) is not False:
                errors.append(f"boundary_{key}_not_false")
    return {"ok": not errors, "errors": errors}


def _render_final_report(
    *,
    acceptance: Mapping[str, Any],
    capability: Mapping[str, Any],
    demo: Mapping[str, Any],
    gate: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> str:
    summary = acceptance.get("summary") or {}
    levels = acceptance.get("decision_levels") or {}
    model = acceptance.get("model_evidence") or {}
    data_rights = acceptance.get("data_rights") or {}
    blockers = acceptance.get("open_blockers") or []
    gate_gates = gate.get("gates") or {}
    lines = [
        "# WP7 最终发布就绪报告",
        "",
        f"生成时间：`{acceptance.get('generated_at')}`",
        "",
        "## 结论",
        "",
        f"- WP7 判定：`{acceptance.get('status')}`。",
        f"- Candidate：`{acceptance.get('candidate_id')}`。",
        f"- Candidate Digest：`{acceptance.get('candidate_digest')}`。",
        "- 核心平台可以按受限边界演示；四类演示均已跑通；这只表示行为与交付链路可演示，不表示科学准确率或正式生产发布已通过。",
        f"- 未关闭阻断：{summary.get('wp6_unresolved_blocker_count')}/{summary.get('wp6_blocker_count')}；其中正式发布阻断 {summary.get('wp6_formal_release_blocking_count_current')} 项，核心 Agent 阻断 {summary.get('wp6_core_agent_blocking_count_current')} 项。",
        "- 正式 Release Manifest 未创建，`release_ready=false`。",
        "",
        "## 四层状态",
        "",
        "| 层级 | 状态 | 说明 |",
        "| --- | --- | --- |",
        f"| 核心平台 | `{(levels.get('core_platform') or {}).get('status')}` | {(levels.get('core_platform') or {}).get('label')} |",
        f"| 四类演示 | `{(levels.get('four_demos') or {}).get('status')}` | {(levels.get('four_demos') or {}).get('label')} |",
        f"| 内部研究使用 | `{(levels.get('internal_research_use') or {}).get('status')}` | {(levels.get('internal_research_use') or {}).get('label')} |",
        f"| 正式生产发布 | `{(levels.get('formal_production_release') or {}).get('status')}` | {(levels.get('formal_production_release') or {}).get('label')} |",
        "",
        "## 候选与门禁",
        "",
        "- 非正式候选：`official=false`、`release_manifest=false`、`release_ready=false`。",
        f"- 候选资产数：{summary.get('candidate_asset_count')}；工作区干净：{_md_value((candidate.get('git') or {}).get('working_tree_clean'))}。",
        f"- 7 个 MCP Server / {summary.get('mcp_tool_count')} 个工具；工具注册表、暴露列表与契约数量一致。",
        f"- Stage 8 三项门禁重新验收：{summary.get('stage8_verified_gate_count')}/{summary.get('stage8_gate_count')} 可关闭。",
        "",
        "| Stage 8 门禁 | 状态 | 可关闭 |",
        "| --- | --- | --- |",
    ]
    for gate_id, gate_item in gate_gates.items():
        lines.append(
            f"| `{gate_id}` | `{gate_item.get('status')}` | "
            f"{_md_value(gate_item.get('can_close_gate'))} |"
        )
    lines.extend(
        [
            "",
            "## 核心能力",
            "",
            f"- 能力矩阵 {summary.get('capability_count')} 项：`implemented_real` {summary.get('implemented_real_count')} 项，"
            f"`partially_implemented` {summary.get('partially_implemented_count')} 项。",
            f"- 实时探针 {summary.get('live_probe_passed_count')}/{summary.get('live_probe_count')} 通过。",
            f"- Stage 18 真实链路：{summary.get('stage18_behaviorally_verified_count')}/{summary.get('stage18_chain_count')} 行为验证，{summary.get('stage18_tool_calls')} 次工具调用。",
            "",
            "| 能力 | 状态 | 边界摘要 |",
            "| --- | --- | --- |",
        ]
    )
    for item in capability.get("capabilities") or []:
        first_boundary = (item.get("boundaries") or ["—"])[0]
        lines.append(
            f"| {item.get('name')} | `{item.get('status')}` | {first_boundary} |"
        )
    lines.extend(
        [
            "",
            "## 四类演示",
            "",
            f"- 就绪：{summary.get('demo_ready_count')}/{summary.get('demo_count')}。",
            "",
            "| 演示 | 状态 | 结果约束 |",
            "| --- | --- | --- |",
        ]
    )
    for item in demo.get("demos") or []:
        lines.append(
            f"| {item.get('title')} | `{item.get('status')}` | "
            f"{(item.get('boundaries') or ['—'])[0]} |"
        )
    lines.extend(
        [
            "",
            "## 数据与模型状态",
            "",
            f"- 材料数据：local_audit 可读={_md_value(data_rights.get('local_audit_available'))}；production fail-closed={_md_value(data_rights.get('production_fail_closed'))}；生产授权=否。",
            f"- 独立人工真值 Holdout：{_md_value(data_rights.get('human_ground_truth_holdout_available'))}。",
            f"- 模型资产：登记 {model.get('registered_model_count')}，权重存在 {model.get('weight_present_count')}，受控推理通过 {model.get('verified_inference_count')}，可选缺失 {model.get('optional_missing_count')}。",
            f"- 科学准确率独立验证数：{model.get('scientific_accuracy_independently_verified_count')}；模型 profile 准入 {model.get('profile_admitted_count')}/{model.get('profile_count')}。",
            f"- 数据权限说明：{data_rights.get('boundary')}",
            "",
            "## 未关闭阻断",
            "",
        ]
    )
    for blocker in blockers:
        lines.append(
            f"- `{blocker.get('blocker_id')}`：{blocker.get('title')}（`{blocker.get('current_status')}`）"
        )
    lines.extend(
        [
            "",
            "## 最终回归",
            "",
            f"- 必需命令：{summary.get('passed_regression_command_count')}/{summary.get('required_regression_command_count')} 通过。",
            "- 命令集合：`full_tests`、`compileall`、`release_security_check`、`secret_scan`、`git_diff_check`、`mcp_stdio_demo`。",
            "- 安全扫描、Secret 扫描、编译检查、MCP stdio 演示和 `git diff --check` 结果见 `wp7_final_regression.json`。",
            "",
            "## WP7 未重新验证的项目",
            "",
            "- `actual_rollback_verified=false`：没有真实版本切换、恢复和健康检查证据。",
            "- `clean_rebuild_verified=false`：WP7 未重新从空环境安装；WP6.6.2 的历史重建证据单独绑定。",
            "- `gpu_integrity_reverified=false`：WP7 未重跑 GPU 完整性验收；WP6.6.3 的历史结果单独绑定。",
            "- `scientific_accuracy_independently_verified=false`：行为验收与规则自检不等于领域专家确认。",
            "",
            "## 交付物",
            "",
            "- 候选清单：`wp7_release_candidate_manifest.json`",
            "- Stage 8 门禁复核：`wp7_stage8_gate_reacceptance.json`",
            "- 核心能力矩阵：`wp7_core_capability_acceptance.json`",
            "- 四类演示：`wp7_demo_acceptance.json`",
            "- 最终回归：`wp7_final_regression.json`",
            "- 最终验收：`wp7_acceptance.json`",
            "- 产物 SHA-256 清单：`wp7_artifact_manifest.json`",
            "- 演示操作说明：`docs/DEMO_GUIDE.md`",
            "",
            "本阶段在 WP7 完成后停止；不提交 Git，不创建正式 Release Manifest，不进入正式发布或部署。",
            "",
        ]
    )
    return "\n".join(lines)


def build_wp7_artifact_manifest(
    project_root: str | Path,
    *,
    artifact_paths: Sequence[str | Path],
    generated_at: str | None = None,
) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    generated = generated_at or _utc_now()
    seen: set[str] = set()
    artifacts: list[dict[str, Any]] = []
    for value in artifact_paths:
        path = _resolve_project_path(root, value)
        relative = _project_relative(root, path)
        if relative is None or relative in seen:
            continue
        seen.add(relative)
        ref = _artifact_ref(root, path, require_exists=False)
        artifacts.append({"artifact_id": f"WP7-ART-{len(artifacts) + 1:03d}", **ref})
    missing = [item["path"] for item in artifacts if item.get("exists") is not True]
    return {
        "schema_version": WP7_ARTIFACT_MANIFEST_SCHEMA,
        "generated_at": generated,
        "stage": "WP7.7",
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "self_reference_note": "The artifact manifest does not include its own SHA-256.",
        "artifact_count": len(artifacts),
        "missing_count": len(missing),
        "missing_paths": missing,
        "all_artifacts_present": not missing,
        "artifacts": artifacts,
    }


def validate_wp7_artifact_manifest(
    payload: Mapping[str, Any],
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return {"ok": False, "errors": ["manifest_not_object"]}
    if payload.get("schema_version") != WP7_ARTIFACT_MANIFEST_SCHEMA:
        errors.append("schema_version_mismatch")
    if payload.get("official") is not False:
        errors.append("official_not_false")
    if payload.get("release_manifest") is not False:
        errors.append("release_manifest_not_false")
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("artifacts_missing")
        artifacts = []
    if payload.get("artifact_count") != len(artifacts):
        errors.append("artifact_count_mismatch")
    if payload.get("missing_count") != len(payload.get("missing_paths") or []):
        errors.append("missing_count_mismatch")
    seen: set[str] = set()
    resolved_root = Path(root).expanduser().resolve() if root is not None else None
    for index, item in enumerate(artifacts):
        if not isinstance(item, Mapping):
            errors.append(f"artifact_{index}_not_object")
            continue
        relative = str(item.get("path") or "")
        if not relative or Path(relative).is_absolute():
            errors.append(f"artifact_{index}_path_not_project_relative")
            continue
        if relative in seen:
            errors.append(f"artifact_duplicate:{relative}")
        seen.add(relative)
        if item.get("exists") is not True:
            errors.append(f"artifact_missing:{relative}")
            continue
        if resolved_root is not None:
            path = resolved_root / relative
            if not path.is_file():
                errors.append(f"artifact_file_missing:{relative}")
                continue
            if item.get("bytes") != path.stat().st_size:
                errors.append(f"artifact_size_mismatch:{relative}")
            if item.get("sha256") != _sha256_file(path):
                errors.append(f"artifact_sha256_mismatch:{relative}")
    return {
        "ok": not errors,
        "errors": errors,
        "artifact_count": len(artifacts),
    }


def _require_delivery_documents(root: Path) -> None:
    missing = [
        relative.as_posix()
        for relative in WP7_DELIVERY_DOCUMENTS
        if not (root / relative).is_file()
    ]
    if missing:
        raise Stage20WP7ReleaseEvaluationError(
            "wp7_delivery_documents_missing:" + ",".join(missing)
        )


def run_stage20_wp7_release_evaluation(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    stage18_report_dir: str | Path | None = None,
    overwrite: bool = False,
    regression_timeout_seconds: int = 1800,
    require_delivery_documents: bool = True,
) -> dict[str, Any]:
    """Run WP7.1-WP7.7 and write only non-official release-evaluation artifacts."""
    root = Path(project_root).expanduser().resolve()
    destination = _resolve_output_dir(root, output_dir)
    stage18_dir = _resolve_project_path(
        root,
        stage18_report_dir or DEFAULT_STAGE18_REPORT_DIR_REL,
    )
    if require_delivery_documents:
        _require_delivery_documents(root)
    output_paths = {
        "candidate": destination / WP7_CANDIDATE_NAME,
        "freeze_report": destination / WP7_FREEZE_MARKDOWN_NAME,
        "gate_json": destination / WP7_GATE_JSON_NAME,
        "gate_markdown": destination / WP7_GATE_MARKDOWN_NAME,
        "capability_json": destination / WP7_CAPABILITY_JSON_NAME,
        "capability_markdown": destination / WP7_CAPABILITY_MARKDOWN_NAME,
        "demo_json": destination / WP7_DEMO_JSON_NAME,
        "demo_markdown": destination / WP7_DEMO_MARKDOWN_NAME,
        "regression_json": destination / WP7_REGRESSION_JSON_NAME,
        "acceptance_json": destination / WP7_ACCEPTANCE_JSON_NAME,
        "final_report": destination / WP7_FINAL_REPORT_NAME,
        "artifact_manifest": destination / WP7_ARTIFACT_MANIFEST_NAME,
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not overwrite:
        raise Stage20WP7ReleaseEvaluationError(
            f"wp7_outputs_exist:{existing[0].name}"
        )

    candidate_result = freeze_release_candidate(
        root,
        output_dir=destination,
        stage18_report_dir=stage18_dir,
        overwrite=overwrite,
    )
    candidate_rel = _project_relative(root, output_paths["candidate"])
    if candidate_rel is None:
        raise Stage20WP7ReleaseEvaluationError("candidate_path_not_project_relative")
    gate_result = reaccept_stage8_gates(
        root,
        candidate_inventory_rel=candidate_rel,
        output_dir=destination,
        overwrite=overwrite,
    )
    probes = run_live_probes(root, stage18_report_dir=stage18_dir)
    capability_result = run_core_capability_acceptance(
        root,
        probes,
        output_dir=destination,
        overwrite=overwrite,
    )
    demo_result = run_demo_readiness(
        root,
        probes,
        output_dir=destination,
        overwrite=overwrite,
    )
    regression = run_final_regression(
        root,
        candidate_inventory_rel=candidate_rel,
        probes=probes,
        command_timeout_seconds=regression_timeout_seconds,
    )
    _write_json_atomic(output_paths["regression_json"], regression)

    acceptance = build_wp7_acceptance(
        root,
        candidate_inventory=candidate_result["inventory"],
        candidate_validation=candidate_result["validation"],
        gate_report=gate_result["report"],
        gate_validation=gate_result["validation"],
        capability_report=capability_result["report"],
        demo_report=demo_result["report"],
        regression_report=regression,
        probes=probes,
    )
    acceptance_validation = validate_wp7_acceptance(acceptance)
    if not acceptance_validation.get("ok"):
        raise Stage20WP7ReleaseEvaluationError(
            "wp7_acceptance_invalid:"
            + "; ".join(acceptance_validation.get("errors") or [])
        )
    _write_json_atomic(output_paths["acceptance_json"], acceptance)
    final_report = _render_final_report(
        acceptance=acceptance,
        capability=capability_result["report"],
        demo=demo_result["report"],
        gate=gate_result["report"],
        candidate=candidate_result["inventory"],
    )
    _write_text_atomic(output_paths["final_report"], final_report)

    artifact_candidates: list[Path] = [
        path for key, path in output_paths.items() if key != "artifact_manifest"
    ]
    artifact_candidates.extend(root / relative for relative in WP7_DELIVERY_DOCUMENTS)
    artifact_manifest = build_wp7_artifact_manifest(
        root,
        artifact_paths=artifact_candidates,
    )
    artifact_validation = validate_wp7_artifact_manifest(
        artifact_manifest,
        root=root,
    )
    if not artifact_validation.get("ok"):
        raise Stage20WP7ReleaseEvaluationError(
            "wp7_artifact_manifest_invalid:"
            + "; ".join(artifact_validation.get("errors") or [])
        )
    _write_json_atomic(output_paths["artifact_manifest"], artifact_manifest)

    return {
        "acceptance": acceptance,
        "capability": capability_result["report"],
        "demo": demo_result["report"],
        "regression": regression,
        "gate": gate_result["report"],
        "candidate": candidate_result["inventory"],
        "artifact_manifest": artifact_manifest,
        "validations": {
            "candidate": candidate_result["validation"],
            "gate": gate_result["validation"],
            "acceptance": acceptance_validation,
            "artifact_manifest": artifact_validation,
        },
        "artifacts": {
            key: _project_relative(root, path)
            for key, path in output_paths.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--stage18-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--regression-timeout-seconds", type=int, default=1800)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = run_stage20_wp7_release_evaluation(
            args.root,
            output_dir=args.output_dir,
            stage18_report_dir=args.stage18_dir,
            overwrite=args.overwrite,
            regression_timeout_seconds=args.regression_timeout_seconds,
        )
    except (Stage20WP7ReleaseEvaluationError, OSError, ValueError) as exc:
        payload = {
            "ok": False,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(payload["error"], file=sys.stderr)
        return 2
    if args.as_json:
        print(
            json.dumps(
                result["acceptance"],
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
    else:
        summary = result["acceptance"]["summary"]
        print(
            f"status={result['acceptance']['status']} "
            f"demo_ready={str(result['acceptance']['demo_ready']).lower()} "
            f"release_ready={str(result['acceptance']['release_ready']).lower()} "
            f"capabilities={summary.get('capability_count')} "
            f"demos={summary.get('demo_ready_count')}/{summary.get('demo_count')} "
            f"unresolved_blockers={summary.get('wp6_unresolved_blocker_count')}"
        )
        for key, value in result["artifacts"].items():
            print(f"{key}={value}")
    return 0 if result["acceptance"].get("ok") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
