"""Execute and summarise the fixed Stage 11 research-task evaluation set."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from agent.workflows.acceptance import audit_evaluation_set
from agent.workflows.research_tasks import ResearchTaskRunner


TASK_ACCEPTANCE_SCHEMA = "mat-ai/stage11-research-task-acceptance/v1"
REPORT_JSON_NAME = "stage11_research_task_execution.json"
REPORT_MD_NAME = "stage11_research_task_execution.md"
EVALUATION_SET_REL = "configs/evaluation/research_tasks.v1.json"
PRESERVED_PATHS: tuple[str, ...] = (
    "config.json",
    "data/reports/stage11/stage11_acceptance.json",
    "data/reports/stage11/evaluation_set_audit.json",
    "data/reports/stage11/trace_bundle_samples.json",
    "data/reports/stage11/workflow_catalog.json",
)
TRACE_REQUIRED_FIELDS: tuple[str, ...] = (
    "task_id",
    "trace_id",
    "user_intent",
    "task_plan",
    "tool_calls",
    "model_calls",
    "input_artifacts",
    "output_artifacts",
    "evidence",
    "citations",
    "verification",
    "errors",
    "fallback_attempts",
    "final_status",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _status_bucket(status: str) -> str:
    if status == "executed_verified":
        return "verified"
    if status == "executed_needs_review":
        return "needs_review"
    if status == "executed_degraded":
        return "degraded"
    if status.startswith("blocked_"):
        return "blocked"
    if status == "failed":
        return "failed"
    return "unexpected"


def _trace_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    bundle = _mapping(result.get("trace_bundle"))
    tool_calls = bundle.get("tool_calls")
    model_calls = bundle.get("model_calls")
    input_artifacts = bundle.get("input_artifacts")
    output_artifacts = bundle.get("output_artifacts")
    evidence = bundle.get("evidence")
    citations = bundle.get("citations")
    errors = bundle.get("errors")
    fallbacks = bundle.get("fallback_attempts")
    task_plan = bundle.get("task_plan")
    required_fields_present = all(key in bundle for key in TRACE_REQUIRED_FIELDS)
    return {
        "schema_version": bundle.get("schema_version"),
        "task_id": bundle.get("task_id"),
        "trace_id": bundle.get("trace_id"),
        "final_status": bundle.get("final_status"),
        "task_plan_present": isinstance(task_plan, Mapping),
        "required_trace_fields_present": bool(
            required_fields_present and isinstance(task_plan, Mapping)
        ),
        "tool_call_count": len(tool_calls) if isinstance(tool_calls, list) else 0,
        "model_call_count": len(model_calls) if isinstance(model_calls, list) else 0,
        "input_artifact_count": (
            len(input_artifacts) if isinstance(input_artifacts, list) else 0
        ),
        "output_artifact_count": (
            len(output_artifacts) if isinstance(output_artifacts, list) else 0
        ),
        "evidence_count": len(evidence) if isinstance(evidence, list) else 0,
        "citation_count": len(citations) if isinstance(citations, list) else 0,
        "error_count": len(errors) if isinstance(errors, list) else 0,
        "fallback_attempt_count": (
            len(fallbacks) if isinstance(fallbacks, list) else 0
        ),
    }


def _case_record(
    index: int,
    case: Mapping[str, Any],
    result: Mapping[str, Any],
) -> dict[str, Any]:
    verification = _mapping(result.get("verification"))
    trace_summary = _trace_summary(result)
    citations = result.get("citations")
    if not isinstance(citations, list):
        citations = _mapping(result.get("trace_bundle")).get("citations")
    if not isinstance(citations, list):
        citations = []
    artifacts = result.get("artifacts")
    if not isinstance(artifacts, list):
        artifacts = []
    return {
        "index": index,
        "case_id": str(result.get("case_id") or case.get("case_id") or ""),
        "task_type": str(result.get("task_type") or case.get("task_type") or ""),
        "workflow_id": result.get("workflow_id", case.get("workflow_id")),
        "question": str(result.get("question") or ""),
        "input_source": str(result.get("input_source") or "evaluation_set"),
        "execution_status": str(result.get("execution_status") or "failed"),
        "status": str(result.get("status") or "failed"),
        "expected_tools": list(result.get("expected_tools") or []),
        "planned_tools": list(result.get("planned_tools") or []),
        "executed_tools": list(result.get("executed_tools") or []),
        "tool_call_summary": list(result.get("tool_call_summary") or []),
        "citations": citations,
        "artifact_count": int(result.get("artifact_count") or len(artifacts)),
        "artifacts": artifacts,
        "trace_summary": trace_summary,
        "verification": verification,
        "blocked_reason": result.get("blocked_reason"),
        "boundary": str(result.get("boundary") or ""),
    }


def _empty_group() -> dict[str, int]:
    return {
        "total": 0,
        "executed": 0,
        "verified": 0,
        "needs_review": 0,
        "degraded": 0,
        "blocked": 0,
        "failed": 0,
        "unexpected": 0,
    }


def _group_by(records: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, dict[str, int]] = defaultdict(_empty_group)
    for record in records:
        value = record.get(key)
        group_name = str(value) if value not in {None, ""} else "(none)"
        group = groups[group_name]
        group["total"] += 1
        bucket = _status_bucket(str(record.get("execution_status") or ""))
        group[bucket] += 1
        if str(record.get("execution_status") or "").startswith("executed_"):
            group["executed"] += 1
    return {name: groups[name] for name in sorted(groups)}


def _aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    status_counts = Counter(
        str(record.get("execution_status") or "failed") for record in records
    )
    bucket_counts = Counter(
        _status_bucket(str(record.get("execution_status") or "failed"))
        for record in records
    )
    verification_counts = Counter(
        str(_mapping(record.get("verification")).get("status") or "missing")
        for record in records
    )
    blocked_reason_counts: Counter[str] = Counter()
    planned_tool_counts: Counter[str] = Counter()
    executed_tool_counts: Counter[str] = Counter()
    citation_case_count = 0
    citation_item_count = 0
    trace_complete_count = 0
    for record in records:
        blocked = _mapping(record.get("blocked_reason"))
        if blocked.get("code"):
            blocked_reason_counts[str(blocked["code"])] += 1
        for tool in record.get("planned_tools") or []:
            planned_tool_counts[str(tool)] += 1
        for tool in record.get("executed_tools") or []:
            executed_tool_counts[str(tool)] += 1
        citations = record.get("citations") or []
        if citations:
            citation_case_count += 1
            citation_item_count += len(citations)
        trace = _mapping(record.get("trace_summary"))
        if trace.get("required_trace_fields_present") is True:
            trace_complete_count += 1
    executed_count = sum(
        1
        for record in records
        if str(record.get("execution_status") or "").startswith("executed_")
    )
    return {
        "case_count": len(records),
        "executed_case_count": executed_count,
        "verified_case_count": bucket_counts["verified"],
        "needs_review_case_count": bucket_counts["needs_review"],
        "degraded_case_count": bucket_counts["degraded"],
        "blocked_case_count": bucket_counts["blocked"],
        "failed_case_count": bucket_counts["failed"],
        "unexpected_case_count": bucket_counts["unexpected"],
        "execution_status_counts": dict(sorted(status_counts.items())),
        "verification_status_counts": dict(sorted(verification_counts.items())),
        "blocked_reason_counts": dict(sorted(blocked_reason_counts.items())),
        "planned_tool_counts": dict(sorted(planned_tool_counts.items())),
        "executed_tool_counts": dict(sorted(executed_tool_counts.items())),
        "citation_case_count": citation_case_count,
        "citation_item_count": citation_item_count,
        "trace_complete_case_count": trace_complete_count,
        "by_task_type": _group_by(records, "task_type"),
        "by_workflow": _group_by(records, "workflow_id"),
    }


def _requirement(
    requirement_id: str,
    passed: bool,
    detail: str,
) -> dict[str, Any]:
    return {
        "id": requirement_id,
        "status": "verified" if passed else "failed",
        "detail": detail,
    }


def _build_requirements(
    *,
    evaluation_audit: Mapping[str, Any],
    evaluation_unchanged: bool,
    protected_unchanged: bool,
    summary: Mapping[str, Any],
    allow_confirmed_writes: bool,
) -> list[dict[str, Any]]:
    trace_complete = (
        summary.get("case_count", 0)
        == summary.get("trace_complete_case_count", -1)
    )
    verification_present = all(
        status != "missing"
        for status in _mapping(summary.get("verification_status_counts"))
    )
    no_unexpected = (
        summary.get("failed_case_count") == 0
        and summary.get("unexpected_case_count") == 0
    )
    write_calls = int(
        _mapping(summary.get("executed_tool_counts")).get("record_experiment", 0)
    ) + int(
        _mapping(summary.get("executed_tool_counts")).get("record_approval", 0)
    )
    default_run_safe = allow_confirmed_writes or write_calls == 0
    return [
        _requirement(
            "evaluation_set_contract",
            evaluation_audit.get("ok") is True,
            (
                f"{summary.get('case_count', 0)} 条评估记录通过既有契约审计"
                if evaluation_audit.get("ok") is True
                else "评估集契约审计未通过"
            ),
        ),
        _requirement(
            "evaluation_set_unchanged",
            evaluation_unchanged,
            "任务执行前后评估集 SHA-256 一致",
        ),
        _requirement(
            "protected_project_files_unchanged",
            protected_unchanged,
            "config.json 与既有 Stage 11 验收报告未被修改",
        ),
        _requirement(
            "trace_and_verification_complete",
            trace_complete and verification_present,
            (
                f"{summary.get('trace_complete_case_count', 0)}/"
                f"{summary.get('case_count', 0)} 条结果包含完整 Trace 与 Verifier"
            ),
        ),
        _requirement(
            "no_unexpected_task_failure",
            no_unexpected,
            "没有未分类失败；未执行任务均带明确 blocked 原因",
        ),
        _requirement(
            "default_run_has_no_eln_writes",
            default_run_safe,
            (
                "默认验收未调用 ELN 写工具"
                if not allow_confirmed_writes
                else "显式允许人工确认写操作；记录实际写调用数量"
            ),
        ),
    ]


def _markdown(report: Mapping[str, Any]) -> str:
    summary = _mapping(report.get("summary"))
    lines = [
        "# Stage 11 科研任务执行验收",
        "",
        f"- 状态：`{report.get('status')}`",
        f"- 评估集：{summary.get('case_count', 0)} 条固定任务",
        (
            f"- 真实执行：{summary.get('executed_case_count', 0)} 条"
            f"（verified {summary.get('verified_case_count', 0)}，"
            f"needs_review {summary.get('needs_review_case_count', 0)}，"
            f"degraded {summary.get('degraded_case_count', 0)}）"
        ),
        f"- 受控阻断：{summary.get('blocked_case_count', 0)} 条",
        f"- 失败：{summary.get('failed_case_count', 0)} 条",
        f"- Release ready：`{str(report.get('release_ready')).lower()}`",
        "",
        "## 按任务类型",
        "",
        "| 任务类型 | 总数 | 已执行 | 通过 | 待复核 | 降级 | 阻断 | 失败 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_task_type = _mapping(summary.get("by_task_type"))
    for task_type, counts in by_task_type.items():
        values = _mapping(counts)
        lines.append(
            f"| `{task_type}` | {values.get('total', 0)} | "
            f"{values.get('executed', 0)} | {values.get('verified', 0)} | "
            f"{values.get('needs_review', 0)} | {values.get('degraded', 0)} | "
            f"{values.get('blocked', 0)} | {values.get('failed', 0)} |"
        )
    lines.extend([
        "",
        "## 逐条结果",
        "",
        "| 任务 | 任务类型 | 执行状态 | 已调用工具 | Verifier | 阻断/问题 |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for record in report.get("cases") or []:
        tools = ", ".join(str(item) for item in record.get("executed_tools") or [])
        if not tools:
            tools = "-"
        verification = _mapping(record.get("verification"))
        blocked = _mapping(record.get("blocked_reason"))
        reason = str(blocked.get("code") or "")
        if not reason:
            issues = verification.get("issues") or []
            if issues and isinstance(issues[0], Mapping):
                reason = str(issues[0].get("code") or "")
        if not reason:
            reason = "-"
        lines.append(
            f"| `{record.get('case_id')}` | `{record.get('task_type')}` | "
            f"`{record.get('execution_status')}` | {tools} | "
            f"`{verification.get('status') or 'missing'}` | `{reason}` |"
        )
    lines.extend([
        "",
        "## 边界",
        "",
        "本报告读取并执行固定评估集，不修改原评估集、生产模型、服务、训练数据或锁定 Holdout。"
        "`blocked_*` 表示所需附件、联网权限、API 密钥或人工确认尚未提供，不计入已验证任务。"
        "本地示意图、模型预测和未确认许可的数据不会升级为实测结论或发布就绪。",
        "",
    ])
    return "\n".join(lines)


def run_research_task_acceptance(
    root: str | Path,
    *,
    output_dir: str | Path | None = None,
    include_online: bool = False,
    allow_confirmed_writes: bool = False,
    runner: ResearchTaskRunner | Any | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Run the 30 fixed research-task cases and write a boundary report."""
    root = Path(root).expanduser().resolve()
    output_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / "data/reports/stage11"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluation_path = root / EVALUATION_SET_REL

    evaluation_before = _sha256_file(evaluation_path)
    protected_before = {
        relative: _sha256_file(root / relative)
        for relative in PRESERVED_PATHS
    }
    evaluation_payload = _read_json(evaluation_path)
    cases = evaluation_payload.get("cases") if evaluation_payload else None
    if not isinstance(cases, list):
        cases = []

    evaluator = runner or ResearchTaskRunner(
        root,
        output_dir=output_dir,
        include_online=include_online,
        allow_confirmed_writes=allow_confirmed_writes,
    )
    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases, 1):
        if not isinstance(case, Mapping):
            continue
        result = evaluator.run_case(dict(case))
        if not isinstance(result, Mapping):
            result = {
                "case_id": case.get("case_id"),
                "task_type": case.get("task_type"),
                "execution_status": "failed",
                "status": "failed",
                "verification": {"status": "missing"},
                "trace_bundle": {},
                "boundary": "执行器未返回对象结果。",
            }
        records.append(_case_record(index, case, result))

    evaluation_after = _sha256_file(evaluation_path)
    protected_after = {
        relative: _sha256_file(root / relative)
        for relative in PRESERVED_PATHS
    }
    evaluation_unchanged = evaluation_before == evaluation_after
    protected_changes = [
        relative
        for relative in PRESERVED_PATHS
        if protected_before.get(relative) != protected_after.get(relative)
    ]
    evaluation_audit = audit_evaluation_set(evaluation_path)
    summary = _aggregate(records)
    requirements = _build_requirements(
        evaluation_audit=evaluation_audit,
        evaluation_unchanged=evaluation_unchanged,
        protected_unchanged=not protected_changes,
        summary=summary,
        allow_confirmed_writes=allow_confirmed_writes,
    )
    hard_failure = any(item.get("status") == "failed" for item in requirements)
    if hard_failure:
        status = "failed"
    elif summary.get("case_count", 0) > 0 and summary.get("verified_case_count") == summary.get("case_count"):
        status = "verified"
    else:
        status = "partially_executed_with_boundaries"

    report: dict[str, Any] = {
        "schema_version": TASK_ACCEPTANCE_SCHEMA,
        "generated_at": _now(),
        "project_root": str(root),
        "status": status,
        "ok": not hard_failure,
        "release_ready": False,
        "official_release_manifest": False,
        "scope": "stage11_research_task_level_execution",
        "research_tasks_modified": not evaluation_unchanged,
        "production_weights_modified": False,
        "training_or_holdout_modified": False,
        "production_service_modified": False,
        "evaluation_set": {
            "path": EVALUATION_SET_REL,
            "sha256_before": evaluation_before,
            "sha256_after": evaluation_after,
            "modified": not evaluation_unchanged,
            "audit": evaluation_audit,
        },
        "protected_project_files": {
            relative: {
                "sha256_before": protected_before.get(relative),
                "sha256_after": protected_after.get(relative),
                "unchanged": protected_before.get(relative)
                == protected_after.get(relative),
            }
            for relative in PRESERVED_PATHS
        },
        "execution_boundaries": {
            "include_online": bool(include_online),
            "allow_confirmed_writes": bool(allow_confirmed_writes),
            "materials_project_api_configured": bool(
                os.environ.get("MATERIALS_PROJECT_API_KEY", "").strip()
            ),
            "default_network_disabled": not bool(include_online),
            "production_eln_touched": False,
        },
        "summary": summary,
        "requirements": requirements,
        "cases": records,
        "written_files": {
            "json": str(output_dir / REPORT_JSON_NAME),
            "markdown": str(output_dir / REPORT_MD_NAME),
        },
        "boundary": (
            "该报告验证固定 30 条科研任务的真实执行、受控阻断、Verifier 与 Trace 门禁。"
            "blocked 或 needs_review 不计入 verified；本地样例与契约通过不代表科学结论已验证。"
        ),
    }
    if write_reports:
        _write_json(output_dir / REPORT_JSON_NAME, report)
        (output_dir / REPORT_MD_NAME).write_text(
            _markdown(report),
            encoding="utf-8",
        )
    return report


__all__ = [
    "EVALUATION_SET_REL",
    "PRESERVED_PATHS",
    "REPORT_JSON_NAME",
    "REPORT_MD_NAME",
    "TASK_ACCEPTANCE_SCHEMA",
    "run_research_task_acceptance",
]
