"""Stage 20 WP0 read-only baseline audit.

The audit inventories Stage 14-19 implementation and evidence, checks the
current Git/worktree state, verifies the three open Stage 8 gates, and
re-checks the twelve Stage 19 release gates. It never creates a formal
release manifest or changes existing evidence.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from matcurvs_patch.runtime.release_manifest import RELEASE_SCHEMA


AUDIT_SCHEMA = "mat-ai/stage20-wp0-baseline-audit/v1"
FILE_SCHEMA = "mat-ai/stage20-wp0-file-inventory/v1"
GATE_SCHEMA = "mat-ai/stage20-wp0-gate-inventory/v1"
EXPECTED_HEAD = "f2dc0b77d924e49d132d635d701bba7d9723b3c2"
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20")

BASELINE_AUDIT_NAME = "stage20_baseline_audit.json"
BASELINE_MARKDOWN_NAME = "STAGE20_BASELINE_AUDIT.md"
FILE_INVENTORY_NAME = "stage20_file_inventory.json"
GATE_INVENTORY_NAME = "stage20_gate_inventory.json"

STAGE8_REPORTS = {
    "acceptance": Path("data/reports/stage8/stage8_acceptance.json"),
    "current_release_audit": Path("data/reports/stage8/current_release_audit.json"),
    "evidence_fusion_live_holdout": Path(
        "data/reports/stage8/evidence_fusion_live_holdout.json"
    ),
    "rollback_validation": Path("data/reports/stage8/rollback_validation.json"),
}

STAGE19_REPORTS = {
    "acceptance": Path("data/reports/stage19/stage19_acceptance.json"),
    "release_gate_audit": Path("data/reports/stage19/stage19_release_gate_audit.json"),
    "rollback_readiness": Path("data/reports/stage19/stage19_rollback_readiness.json"),
    "model_extension_audit": Path(
        "data/reports/stage19/stage19_model_extension_audit.json"
    ),
}

STAGE_SPECS: dict[int, dict[str, Any]] = {
    14: {
        "title": "材料数据服务与 MCP 接入",
        "code_paths": [
            "materials_data_service",
            "agent/materials_data_route.py",
            "mcp_servers/materials_data_tools.py",
            "deploy/mcp_registry.json",
            "agent/tool_registry.py",
            "agent/tool_contracts.py",
        ],
        "run_entry": "scripts/run_stage14_acceptance.py",
        "test_file": "agent/tests/test_stage14_materials_data_integration.py",
        "report_dir": "data/reports/stage14",
        "required_reports": [
            "stage14_acceptance.json",
            "stage14_acceptance.md",
            "stage14_adapter_inventory.json",
            "stage14_current_state_audit.json",
            "stage14_current_state_audit.md",
            "stage14_tool_registry_inventory.json",
        ],
        "dedicated_doc": None,
        "related_docs": ["docs/STAGE9_DATA_SERVICE.md"],
        "script_name": "run_stage14_acceptance.py",
    },
    15: {
        "title": "论文、Figure、Panel 与实验数据图",
        "code_paths": [
            "agent/paper_experiment_graph.py",
            "agent/paper_processor.py",
            "agent/paper_stage15_acceptance.py",
            "mcp_servers/document_tool.py",
        ],
        "run_entry": "scripts/run_stage15_acceptance.py",
        "test_file": "agent/tests/test_stage15_paper_experimental_graph.py",
        "report_dir": "data/reports/stage15",
        "required_reports": [
            "stage15_acceptance.json",
            "stage15_acceptance.md",
            "stage15_contract_metrics.json",
            "stage15_real_paper_audit.json",
            "stage15_real_paper_audit.md",
        ],
        "dedicated_doc": None,
        "related_docs": [],
        "script_name": "run_stage15_acceptance.py",
    },
    16: {
        "title": "跨库实体对齐与科学边界",
        "code_paths": [
            "materials_data_service/entity_alignment.py",
            "materials_data_service/unit_comparison.py",
            "materials_data_service/stage16_acceptance.py",
            "agent/materials_data_route.py",
        ],
        "run_entry": "scripts/run_stage16_acceptance.py",
        "test_file": "agent/tests/test_stage16_materials_alignment.py",
        "report_dir": "data/reports/stage16",
        "required_reports": [
            "stage16_acceptance.json",
            "stage16_acceptance.md",
            "stage16_entity_alignment_audit.json",
            "stage16_entity_alignment_audit.md",
        ],
        "dedicated_doc": None,
        "related_docs": ["docs/STAGE9_DATA_SERVICE.md"],
        "script_name": "run_stage16_acceptance.py",
    },
    17: {
        "title": "MatCurvs 数据治理与候选冻结",
        "code_paths": [
            "matcurvs_patch/model_optimization/stage17_acceptance.py",
            "matcurvs_patch/model_optimization/registry.py",
            "matcurvs_patch/data_governance",
            "configs/data_governance",
            "configs/model_optimization",
        ],
        "run_entry": "scripts/run_stage17_acceptance.py",
        "test_file": "agent/tests/test_stage17_evaluation_governance.py",
        "report_dir": "data/reports/stage17",
        "required_reports": [
            "stage17_acceptance.json",
            "stage17_acceptance.md",
            "stage17_ablation_audit.json",
            "stage17_badcase_report.json",
            "stage17_data_quality_report.json",
            "stage17_holdout_freeze_audit.json",
            "stage17_starrydata2_candidate_evaluation_set.json",
        ],
        "dedicated_doc": None,
        "related_docs": [
            "docs/DATA_GOVERNANCE_CN.md",
            "docs/MATCURVS_ROUND2_EXPERIMENT_CN.md",
            "docs/MATCURVS_OPTIMIZATION_PLAN.md",
        ],
        "script_name": "run_stage17_acceptance.py",
    },
    18: {
        "title": "Agent 端到端验收",
        "code_paths": [
            "agent/stage18_acceptance.py",
            "agent/execution",
            "agent/orchestration",
            "agent/planning",
            "agent/routing",
            "agent/verification",
            "agent/workflows",
            "agent/job_store.py",
            "agent/review_store.py",
            "agent/review_revision.py",
            "agent/trace_store.py",
            "agent/tool_contracts.py",
            "agent/tool_registry.py",
            "agent/api.py",
        ],
        "run_entry": "scripts/run_stage18_acceptance.py",
        "test_file": "agent/tests/test_stage18_agent_e2e.py",
        "report_dir": "data/reports/stage18",
        "required_reports": [
            "stage18_acceptance.json",
            "stage18_acceptance.md",
            "stage18_e2e_matrix.json",
            "stage18_job_recovery_audit.json",
            "stage18_review_revision_audit.json",
            "stage18_trace_audit.json",
        ],
        "dedicated_doc": "docs/STAGE18_AGENT_E2E_ACCEPTANCE.md",
        "related_docs": [],
        "script_name": "run_stage18_acceptance.py",
    },
    19: {
        "title": "发布门禁、回滚准备与模型扩展审计",
        "code_paths": [
            "matcurvs_patch/runtime/stage19_acceptance.py",
            "matcurvs_patch/runtime/release_manifest.py",
            "model_services",
            "scripts/build_release_manifest.py",
            "scripts/verify_release_manifest.py",
            "scripts/plan_rollback_release.py",
            "scripts/release_security_check.py",
        ],
        "run_entry": "scripts/run_stage19_acceptance.py",
        "test_file": "agent/tests/test_stage19_release_and_rollback.py",
        "report_dir": "data/reports/stage19",
        "required_reports": [
            "stage19_acceptance.json",
            "stage19_acceptance.md",
            "stage19_model_extension_audit.json",
            "stage19_release_gate_audit.json",
            "stage19_rollback_readiness.json",
        ],
        "dedicated_doc": "docs/STAGE19_RELEASE_GATE_AND_ROLLBACK.md",
        "related_docs": [],
        "script_name": "run_stage19_acceptance.py",
    },
}

GATE_EVIDENCE_PATHS: dict[str, tuple[str, ...]] = {
    "code_checks": ("data/reports/stage19/stage19_release_gate_audit.json",),
    "unit_tests": ("agent/tests",),
    "mcp_contract_tests": (
        "deploy/mcp_registry.json",
        "data/reports/stage7/stage7_acceptance.json",
    ),
    "agent_e2e_tests": ("data/reports/stage18/stage18_acceptance.json",),
    "model_loading": (
        "deploy/model_assets.manifest.json",
        "data/reports/stage8/live_model_acceptance.json",
    ),
    "real_model_inference": ("data/reports/stage8/live_model_acceptance.json",),
    "data_source_and_permissions": (
        "configs/data_governance/external_sources.v1.json",
        "data/reports/stage14/stage14_acceptance.json",
    ),
    "trace": (
        "data/reports/stage18/stage18_trace_audit.json",
        "data/reports/stage8/trace_and_fault_injection.json",
    ),
    "fault_injection": ("data/reports/stage8/trace_and_fault_injection.json",),
    "security_scan": (
        "scripts/release_security_check.py",
        "data/reports/stage19/stage19_acceptance.json",
    ),
    "release_manifest": (),
    "rollback_verification": (
        "data/reports/stage8/rollback_validation.json",
        "data/reports/stage19/stage19_rollback_readiness.json",
    ),
}

GATE_CLOSURE = {
    "code_checks": ("WP1/WP3", "完成变更归属并形成与候选版本绑定的代码检查结果"),
    "unit_tests": ("WP3", "在绑定候选摘要上执行并保存聚合测试结果"),
    "mcp_contract_tests": ("WP3", "在绑定候选摘要上重跑 7 个 MCP Server 的契约检查"),
    "agent_e2e_tests": ("WP3", "把 Stage 18 的本地行为证据绑定到发布候选"),
    "model_loading": ("WP6/WP3", "补齐可移植模型清单并执行候选绑定加载检查"),
    "real_model_inference": ("WP6/WP3", "把真实推理与模型摘要绑定到发布候选"),
    "data_source_and_permissions": ("WP5", "取得并经责任人确认生产访问授权"),
    "trace": ("WP3", "提供绑定候选的 Trace 持久化与回放结果"),
    "fault_injection": ("WP3", "提供绑定候选的故障注入结果"),
    "security_scan": ("WP3/WP7", "在发布候选上重跑安全扫描并保存结果"),
    "release_manifest": ("WP2/WP7", "先生成非正式候选清单，获批后再创建正式清单"),
    "rollback_verification": ("WP4", "在隔离环境验证真实版本切换和恢复"),
}

EXPECTED_STAGE19_GATE_IDS = tuple(GATE_EVIDENCE_PATHS)


class Stage20BaselineAuditError(RuntimeError):
    """Raised when WP0 cannot safely write its own report outputs."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _run_git(root: Path, *args: str) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"
    return (
        int(completed.returncode),
        completed.stdout,
        completed.stderr.strip(),
    )


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(payload, Mapping):
        return None, "json_root_must_be_object"
    return dict(payload), None


def _parse_porcelain(text: str) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for line in text.splitlines():
        if len(line) < 4:
            continue
        code = line[:2]
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        entries.append({"status": code, "path": path})
    return entries


def _git_snapshot(root: Path) -> dict[str, Any]:
    head_code, head_raw, head_error = _run_git(root, "rev-parse", "HEAD")
    branch_code, branch_raw, branch_error = _run_git(
        root, "branch", "--show-current"
    )
    log_code, log_raw, log_error = _run_git(root, "log", "-1", "--oneline")
    status_code, status_raw, status_error = _run_git(
        root, "status", "--porcelain=v1"
    )
    file_status_code, file_status_raw, file_status_error = _run_git(
        root, "status", "--porcelain=v1", "--untracked-files=all"
    )
    tracked_code, tracked_raw, _ = _run_git(root, "ls-files")
    untracked_code, untracked_raw, _ = _run_git(
        root, "ls-files", "--others", "--exclude-standard"
    )
    diff_check_code, diff_check_raw, diff_check_error = _run_git(
        root, "diff", "--check"
    )
    staged_diff_check_code, staged_diff_check_raw, staged_diff_check_error = (
        _run_git(root, "diff", "--cached", "--check")
    )

    entries = _parse_porcelain(status_raw) if status_code == 0 else []
    file_entries = (
        _parse_porcelain(file_status_raw) if file_status_code == 0 else []
    )
    status_counts = Counter(entry["status"] for entry in entries)
    tracked = tracked_raw.splitlines() if tracked_code == 0 else []
    untracked = untracked_raw.splitlines() if untracked_code == 0 else []
    staged_count = sum(
        1 for entry in entries
        if entry["status"][0] not in {" ", "?"}
    )
    unstaged_count = sum(
        1 for entry in entries
        if entry["status"][1] not in {" ", "?"}
    )
    untracked_entry_count = sum(
        1 for entry in entries if entry["status"] == "??"
    )
    conflict_entries = [
        entry for entry in entries
        if entry["status"] in {"DD", "AU", "UD", "UA", "DU", "AA", "UU"}
    ]
    deleted_entries = [
        entry for entry in file_entries
        if "D" in entry["status"] and entry["status"] != "??"
    ]

    head = head_raw.strip() if head_code == 0 else ""
    branch = branch_raw.strip() if branch_code == 0 else ""
    log_line = log_raw.strip() if log_code == 0 else ""
    return {
        "available": bool(status_code == 0 and head_code == 0),
        "head": head,
        "expected_head": EXPECTED_HEAD,
        "head_matches_expected": head == EXPECTED_HEAD,
        "branch": branch,
        "log_head": log_line,
        "working_tree_clean": bool(entries == []),
        "dirty_entry_count": len(entries),
        "changed_file_entry_count": len(file_entries),
        "staged_entry_count": staged_count,
        "unstaged_entry_count": unstaged_count,
        "untracked_entry_count": untracked_entry_count,
        "tracked_file_count": len(tracked),
        "untracked_file_count": len(untracked),
        "deleted_entry_count": len(deleted_entries),
        "conflict_entry_count": len(conflict_entries),
        "status_code_counts": dict(sorted(status_counts.items())),
        "diff_check_clean": bool(diff_check_code == 0),
        "diff_check_output": diff_check_raw.strip() or diff_check_error,
        "staged_diff_check_clean": bool(staged_diff_check_code == 0),
        "staged_diff_check_output": (
            staged_diff_check_raw.strip() or staged_diff_check_error
        ),
        "status_entries": file_entries,
        "errors": [
            error for error in (
                head_error,
                branch_error,
                log_error,
                status_error,
                file_status_error,
            )
            if error
        ],
    }


def _iter_files(root: Path, relative: str) -> list[Path]:
    base = root / relative
    if base.is_file():
        return [base]
    if not base.is_dir():
        return []
    ignored_parts = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    files: list[Path] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if any(part in ignored_parts for part in path.parts) or path.suffix == ".pyc":
            continue
        files.append(path)
    return files


def _git_file_state(
    root: Path,
    relative: str,
    *,
    status_by_path: Mapping[str, str],
    tracked: set[str],
    untracked: set[str],
) -> str:
    if relative in status_by_path:
        return status_by_path[relative]
    if relative in untracked:
        return "??"
    if relative in tracked:
        return "tracked"
    ignored_code, _, _ = _run_git(root, "check-ignore", "-q", "--", relative)
    return "ignored" if ignored_code == 0 else "unversioned"


def _file_record(
    root: Path,
    relative: str,
    *,
    role: str,
    status_by_path: Mapping[str, str],
    tracked: set[str],
    untracked: set[str],
) -> dict[str, Any]:
    path = root / relative
    record: dict[str, Any] = {
        "path": relative,
        "role": role,
        "exists": path.is_file(),
        "git_status": _git_file_state(
            root,
            relative,
            status_by_path=status_by_path,
            tracked=tracked,
            untracked=untracked,
        ),
    }
    if path.is_file():
        record.update({
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    else:
        record.update({"size_bytes": None, "sha256": None})
    return record


def _artifact_records(
    root: Path,
    relative_paths: Sequence[str],
    *,
    role: str,
    status_by_path: Mapping[str, str],
    tracked: set[str],
    untracked: set[str],
) -> list[dict[str, Any]]:
    files_by_relative: dict[str, Path] = {}
    for relative in relative_paths:
        children = _iter_files(root, relative)
        if children:
            for path in children:
                files_by_relative[path.relative_to(root).as_posix()] = path
        else:
            files_by_relative[relative] = root / relative
    records = []
    for relative in sorted(files_by_relative):
        records.append(_file_record(
            root,
            relative,
            role=role,
            status_by_path=status_by_path,
            tracked=tracked,
            untracked=untracked,
        ))
    return records


def _report_file_digest_checks(
    root: Path,
    stage: int,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    if stage == 15 and isinstance(payload.get("report_digests"), Mapping):
        names = {
            "contract_metrics": "stage15_contract_metrics.json",
            "real_paper_audit": "stage15_real_paper_audit.json",
        }
        for key, declared in payload["report_digests"].items():
            filename = names.get(str(key))
            if filename is None:
                continue
            path = root / "data" / "reports" / "stage15" / filename
            actual = _sha256_file(path) if path.is_file() else None
            payload, payload_error = _read_json(path)
            canonical = _canonical_sha256(payload) if payload is not None else None
            checks.append({
                "key": str(key),
                "path": path.relative_to(root).as_posix(),
                "declared_sha256": declared,
                "actual_file_sha256": actual,
                "actual_canonical_sha256": canonical,
                "payload_error": payload_error,
                "matches": bool(
                    declared in {actual, canonical}
                ),
            })
    if isinstance(payload.get("report_files"), Mapping):
        for key, filename in payload["report_files"].items():
            path = root / "data" / "reports" / f"stage{stage}" / str(filename)
            checks.append({
                "key": str(key),
                "path": path.relative_to(root).as_posix(),
                "exists": path.is_file(),
                "sha256": _sha256_file(path) if path.is_file() else None,
            })
    return {
        "check_count": len(checks),
        "all_resolved": all(
            (item["exists"] if "exists" in item else item["matches"])
            for item in checks
        ) if checks else True,
        "checks": checks,
    }


def _scan_mock_imports(records: Sequence[Mapping[str, Any]], root: Path) -> list[str]:
    pattern = re.compile(r"(^|\s)(from\s+unittest\s+import\s+mock|import\s+unittest\.mock|MagicMock)", re.MULTILINE)
    findings: list[str] = []
    for record in records:
        if not record.get("exists") or not str(record.get("role", "")).endswith(":code"):
            continue
        path = root / str(record["path"])
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        if pattern.search(text):
            findings.append(str(record["path"]))
    return sorted(set(findings))


def _stage_inventory(
    root: Path,
    git_snapshot: Mapping[str, Any],
    *,
    docs_readme_text: str,
    scripts_readme_text: str,
) -> dict[str, Any]:
    status_by_path = {
        str(entry["path"]): str(entry["status"])
        for entry in git_snapshot.get("status_entries", [])
        if isinstance(entry, Mapping)
    }
    tracked = set()
    untracked = set()
    tracked_code, tracked_raw, _ = _run_git(root, "ls-files")
    if tracked_code == 0:
        tracked = set(tracked_raw.splitlines())
    untracked_code, untracked_raw, _ = _run_git(
        root, "ls-files", "--others", "--exclude-standard"
    )
    if untracked_code == 0:
        untracked = set(untracked_raw.splitlines())

    stages: list[dict[str, Any]] = []
    all_code_records: list[dict[str, Any]] = []
    for stage, spec in STAGE_SPECS.items():
        report_dir = root / spec["report_dir"]
        report_paths = sorted(
            path.relative_to(root).as_posix()
            for path in report_dir.glob("*")
            if path.is_file()
        ) if report_dir.is_dir() else []
        acceptance_rel = f"data/reports/stage{stage}/stage{stage}_acceptance.json"
        acceptance, acceptance_error = _read_json(root / acceptance_rel)

        code_records = _artifact_records(
            root,
            spec["code_paths"],
            role=f"stage{stage}:code",
            status_by_path=status_by_path,
            tracked=tracked,
            untracked=untracked,
        )
        all_code_records.extend(code_records)
        run_record = _artifact_records(
            root,
            [spec["run_entry"]],
            role=f"stage{stage}:run_entry",
            status_by_path=status_by_path,
            tracked=tracked,
            untracked=untracked,
        )
        test_record = _artifact_records(
            root,
            [spec["test_file"]],
            role=f"stage{stage}:test",
            status_by_path=status_by_path,
            tracked=tracked,
            untracked=untracked,
        )
        report_records = _artifact_records(
            root,
            report_paths,
            role=f"stage{stage}:report_artifact",
            status_by_path=status_by_path,
            tracked=tracked,
            untracked=untracked,
        )
        docs_to_record = [
            path for path in [spec.get("dedicated_doc"), *spec.get("related_docs", [])]
            if path
        ]
        doc_records = _artifact_records(
            root,
            docs_to_record,
            role=f"stage{stage}:documentation",
            status_by_path=status_by_path,
            tracked=tracked,
            untracked=untracked,
        )

        required_reports = [str(item) for item in spec["required_reports"]]
        missing_reports = [
            name for name in required_reports
            if not (report_dir / name).is_file()
        ]
        unreadable_json_reports: list[dict[str, str]] = []
        for name in required_reports:
            if not name.endswith(".json") or name in missing_reports:
                continue
            payload, error = _read_json(report_dir / name)
            if payload is None:
                unreadable_json_reports.append({"path": name, "error": str(error)})

        dedicated_doc = spec.get("dedicated_doc")
        dedicated_doc_exists = bool(dedicated_doc and (root / dedicated_doc).is_file())
        docs_indexed = bool(
            dedicated_doc and Path(dedicated_doc).name in docs_readme_text
        )
        scripts_indexed = spec["script_name"] in scripts_readme_text
        checks = []
        blockers: list[Any] = []
        release_ready = False
        report_status = "missing"
        report_ok = False
        generated_at = None
        if acceptance is not None:
            checks = list(acceptance.get("checks") or [])
            blockers = list(acceptance.get("blockers") or [])
            report_status = str(acceptance.get("status") or "unknown")
            report_ok = bool(acceptance.get("ok"))
            generated_at = acceptance.get("generated_at")
            level_map = acceptance.get("flags") or acceptance.get("acceptance_levels") or {}
            if isinstance(level_map, Mapping):
                release_ready = bool(
                    acceptance.get("release_ready", level_map.get("release_ready", False))
                )
            else:
                release_ready = bool(acceptance.get("release_ready", False))

        digest_checks = (
            _report_file_digest_checks(root, stage, acceptance)
            if acceptance is not None
            else {"check_count": 0, "all_resolved": False, "checks": []}
        )
        passed_checks = sum(bool(item.get("passed")) for item in checks if isinstance(item, Mapping))
        stage_gaps: list[str] = []
        if not code_records or any(not item["exists"] for item in code_records):
            stage_gaps.append("stage_code_incomplete")
        if any(not item["exists"] for item in run_record):
            stage_gaps.append("run_entry_missing")
        if any(not item["exists"] for item in test_record):
            stage_gaps.append("test_file_missing")
        if missing_reports:
            stage_gaps.append("required_report_missing")
        if unreadable_json_reports:
            stage_gaps.append("report_json_unreadable")
        if acceptance is None:
            stage_gaps.append("acceptance_report_unreadable")
        elif not report_ok:
            stage_gaps.append("acceptance_not_ok")
        if release_ready:
            stage_gaps.append("unexpected_release_ready_true")
        if not digest_checks.get("all_resolved"):
            stage_gaps.append("report_reference_or_digest_mismatch")
        if dedicated_doc and not dedicated_doc_exists:
            stage_gaps.append("dedicated_doc_missing")
        if dedicated_doc and not docs_indexed:
            stage_gaps.append("docs_index_reference_missing")
        if not scripts_indexed:
            stage_gaps.append("scripts_index_reference_missing")

        stages.append({
            "stage": stage,
            "title": spec["title"],
            "status": report_status,
            "ok": report_ok,
            "release_ready": release_ready,
            "generated_at": generated_at,
            "check_count": len(checks),
            "passed_check_count": passed_checks,
            "blockers": blockers,
            "required_reports": required_reports,
            "missing_reports": missing_reports,
            "unreadable_json_reports": unreadable_json_reports,
            "report_reference_checks": digest_checks,
            "run_entry": run_record,
            "test_file": test_record,
            "code_files": code_records,
            "report_files": report_records,
            "documentation": doc_records,
            "documentation_coverage": {
                "dedicated_doc": dedicated_doc,
                "dedicated_doc_exists": dedicated_doc_exists,
                "docs_indexed": docs_indexed,
                "scripts_indexed": scripts_indexed,
                "related_docs": list(spec.get("related_docs", [])),
            },
            "gaps": stage_gaps,
        })

    return {
        "stages": stages,
        "code_records": all_code_records,
        "mock_imports": _scan_mock_imports(all_code_records, root),
    }


def _report_artifact(root: Path, relative: Path) -> dict[str, Any]:
    path = root / relative
    payload, error = _read_json(path)
    record: dict[str, Any] = {
        "path": relative.as_posix(),
        "exists": path.is_file(),
        "sha256": _sha256_file(path) if path.is_file() else None,
        "readable": payload is not None,
        "error": error,
    }
    if payload is not None:
        record.update({
            "schema_version": payload.get("schema_version"),
            "status": payload.get("status"),
            "ok": payload.get("ok"),
            "generated_at": payload.get("generated_at"),
        })
    return record


def _discover_formal_manifests(root: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for relative in ("releases", "data/releases", "release"):
        base = root / relative
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.json")):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            payload, _ = _read_json(path)
            if payload is None or payload.get("schema_version") != RELEASE_SCHEMA:
                continue
            if not payload.get("release_id") or not payload.get("manifest_digest"):
                continue
            results.append({
                "path": path.relative_to(root).as_posix(),
                "release_id": payload.get("release_id"),
                "git_commit": payload.get("git_commit"),
                "manifest_digest": payload.get("manifest_digest"),
                "sha256": _sha256_file(path),
            })
    return results


def _stage8_gate_audit(root: Path, git_snapshot: Mapping[str, Any]) -> dict[str, Any]:
    reports = {
        key: _report_artifact(root, relative)
        for key, relative in STAGE8_REPORTS.items()
    }
    acceptance, _ = _read_json(root / STAGE8_REPORTS["acceptance"])
    current_release, _ = _read_json(root / STAGE8_REPORTS["current_release_audit"])
    evidence_fusion, _ = _read_json(
        root / STAGE8_REPORTS["evidence_fusion_live_holdout"]
    )
    rollback, _ = _read_json(root / STAGE8_REPORTS["rollback_validation"])
    formal_manifests = _discover_formal_manifests(root)

    pending_from_acceptance: list[str] = []
    if acceptance is not None:
        for item in acceptance.get("requirements") or []:
            if not isinstance(item, Mapping):
                continue
            if str(item.get("status") or "unknown") != "verified":
                pending_from_acceptance.append(str(item.get("id") or "unknown"))

    release_git = (current_release or {}).get("git") or {}
    reported_dirty_count = release_git.get("changed_file_count")
    current_dirty_count = git_snapshot.get("dirty_entry_count")
    report_head = release_git.get("commit")
    current_release_current = bool(
        current_release is not None
        and report_head == git_snapshot.get("head")
        and reported_dirty_count == current_dirty_count
        and not git_snapshot.get("working_tree_clean")
        and formal_manifests
    )

    coverage = (evidence_fusion or {}).get("coverage_by_split") or {}
    holdout_coverage = coverage.get("holdout") if isinstance(coverage, Mapping) else None
    gate_a = {
        "id": "current_release_audit",
        "status": (current_release or {}).get("status", "missing"),
        "report_ok": (current_release or {}).get("ok"),
        "report_path": STAGE8_REPORTS["current_release_audit"].as_posix(),
        "report_generated_at": (current_release or {}).get("generated_at"),
        "blocking_findings": list((current_release or {}).get("blocking_findings") or []),
        "evidence_current": current_release_current,
        "evidence_assessment": {
            "reported_git_commit": report_head,
            "current_git_commit": git_snapshot.get("head"),
            "reported_dirty_file_count": reported_dirty_count,
            "current_dirty_entry_count": current_dirty_count,
            "working_tree_clean": git_snapshot.get("working_tree_clean"),
            "formal_release_manifest_count": len(formal_manifests),
        },
        "closure_status": "open" if not current_release_current else "verified",
        "closure_work_package": "WP3",
        "closure_condition": (
            "建立可审查的发布候选源码、模型、数据、配置和依赖绑定，并重跑与候选一致的验收"
        ),
    }

    gate_b = {
        "id": "evidence_fusion_live_holdout",
        "status": (evidence_fusion or {}).get("status", "missing"),
        "report_ok": (evidence_fusion or {}).get("ok"),
        "report_path": STAGE8_REPORTS["evidence_fusion_live_holdout"].as_posix(),
        "report_generated_at": (evidence_fusion or {}).get("generated_at"),
        "reason": (evidence_fusion or {}).get("reason"),
        "blocking_findings": list((evidence_fusion or {}).get("blocking_findings") or []),
        "eligible_for_training": bool((evidence_fusion or {}).get("eligible_for_training")),
        "eligible_for_holdout_evaluation": bool(
            (evidence_fusion or {}).get("eligible_for_holdout_evaluation")
        ),
        "holdout_coverage": holdout_coverage,
        "evidence_current": bool(
            evidence_fusion is not None
            and evidence_fusion.get("status") != "requires_live_dataset"
            and evidence_fusion.get("ok") is True
        ),
        "closure_status": "open",
        "closure_work_package": "WP3",
        "closure_condition": (
            "提供与训练隔离、带治理绑定和人工真值的独立 Evidence Fusion Holdout 证据"
        ),
        "cannot_use": [
            "MatCurvs 锁定 Holdout 自动替代",
            "训练数据或 L2 伪标签替代人工真值",
            "Starrydata2 数值 CSV 直接替代图像级真值",
        ],
    }

    gate_c = {
        "id": "rollback_validation",
        "status": (rollback or {}).get("status", "missing"),
        "report_ok": (rollback or {}).get("ok"),
        "report_path": STAGE8_REPORTS["rollback_validation"].as_posix(),
        "report_generated_at": (rollback or {}).get("generated_at"),
        "reason": (rollback or {}).get("reason"),
        "mode": (rollback or {}).get("mode"),
        "manifest": (rollback or {}).get("manifest"),
        "evidence_current": bool(
            rollback is not None
            and rollback.get("status") != "needs_review"
            and rollback.get("ok") is True
        ),
        "closure_status": "open",
        "closure_work_package": "WP4",
        "closure_condition": (
            "具备当前版本和上一稳定版本后，在隔离环境完成切换、恢复和健康检查；生产回滚另行审批"
        ),
        "requires_previous_stable_release": True,
    }

    gates = [gate_a, gate_b, gate_c]
    return {
        "schema_version": "mat-ai/stage20-wp0-stage8-gate-audit/v1",
        "generated_at": _utc_now(),
        "stage8_status": (acceptance or {}).get("status", "missing"),
        "stage8_ok": (acceptance or {}).get("ok"),
        "release_ready": bool((acceptance or {}).get("release_ready", False)),
        "pending_requirements": pending_from_acceptance,
        "closed_gate_count": sum(gate["closure_status"] == "verified" for gate in gates),
        "open_gate_count": sum(gate["closure_status"] != "verified" for gate in gates),
        "gates": gates,
        "reports": reports,
        "formal_release_manifest_count": len(formal_manifests),
    }


def _path_evidence_record(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    record: dict[str, Any] = {
        "path": relative,
        "exists": path.exists(),
        "kind": "directory" if path.is_dir() else ("file" if path.is_file() else "missing"),
    }
    if path.is_file():
        record.update({"size_bytes": path.stat().st_size, "sha256": _sha256_file(path)})
    return record


def _gate_inventory(
    root: Path,
    *,
    git_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    payload, error = _read_json(root / STAGE19_REPORTS["release_gate_audit"])
    acceptance, _ = _read_json(root / STAGE19_REPORTS["acceptance"])
    raw_gates = list((payload or {}).get("gates") or [])
    by_id: dict[str, dict[str, Any]] = {}
    for item in raw_gates:
        if isinstance(item, Mapping):
            by_id[str(item.get("id") or "")] = dict(item)

    gates: list[dict[str, Any]] = []
    for gate_id in EXPECTED_STAGE19_GATE_IDS:
        source = by_id.get(gate_id, {})
        status = str(source.get("status") or "missing")
        release_bound = bool(source.get("release_bound"))
        verified_for_release = bool(
            status == "verified_release_bound" and release_bound
        )
        evidence_existing = [
            _path_evidence_record(root, path)
            for path in GATE_EVIDENCE_PATHS.get(gate_id, ())
        ]
        work_package, closure_condition = GATE_CLOSURE.get(
            gate_id,
            ("WP7", "补足证据并重新审计"),
        )
        gates.append({
            "index": source.get("index"),
            "id": gate_id,
            "title": source.get("title"),
            "status": status,
            "release_blocking": bool(source.get("release_blocking", True)),
            "release_bound": release_bound,
            "verified_for_release": verified_for_release,
            "stage19_evidence": dict(source.get("evidence") or {}),
            "underlying_evidence_paths": evidence_existing,
            "closure_work_package": work_package,
            "closure_condition": closure_condition,
        })

    formal_manifests = _discover_formal_manifests(root)
    reported_count = 0
    if isinstance(acceptance, Mapping):
        discovery = acceptance.get("release_manifest_discovery")
        if isinstance(discovery, Mapping):
            reported_count = int(discovery.get("formal_manifest_count") or 0)
    status_counts = Counter(gate["status"] for gate in gates)
    return {
        "schema_version": GATE_SCHEMA,
        "generated_at": _utc_now(),
        "source_report": STAGE19_REPORTS["release_gate_audit"].as_posix(),
        "source_report_readable": payload is not None,
        "source_report_error": error,
        "source_report_status": (payload or {}).get("status"),
        "current_git_head": git_snapshot.get("head"),
        "current_working_tree_clean": git_snapshot.get("working_tree_clean"),
        "expected_gate_count": len(EXPECTED_STAGE19_GATE_IDS),
        "reported_gate_count": len(raw_gates),
        "gate_count": len(gates),
        "verified_release_bound_gate_count": sum(
            gate["verified_for_release"] for gate in gates
        ),
        "release_blocking_gate_count": sum(
            gate["release_blocking"] for gate in gates
        ),
        "status_counts": dict(sorted(status_counts.items())),
        "formal_release_manifest_count_reported_by_stage19": reported_count,
        "formal_release_manifest_count_current": len(formal_manifests),
        "formal_release_manifests": formal_manifests,
        "release_ready": bool(
            gates
            and all(gate["verified_for_release"] for gate in gates)
            and len(gates) == len(EXPECTED_STAGE19_GATE_IDS)
        ),
        "gates": gates,
    }


def _documentation_discrepancies(stage_inventory: Mapping[str, Any]) -> list[dict[str, Any]]:
    discrepancies: list[dict[str, Any]] = []
    for stage in stage_inventory.get("stages", []):
        coverage = stage.get("documentation_coverage") or {}
        if not coverage.get("dedicated_doc"):
            discrepancies.append({
                "stage": stage.get("stage"),
                "type": "dedicated_acceptance_doc_missing",
                "detail": "当前仅有验收 JSON/Markdown 工件，没有像 Stage 18/19 那样的独立说明文档",
            })
        if not coverage.get("docs_indexed"):
            discrepancies.append({
                "stage": stage.get("stage"),
                "type": "docs_index_reference_missing",
                "detail": "docs/README.md 未索引该阶段的独立验收文档",
            })
        if not coverage.get("scripts_indexed"):
            discrepancies.append({
                "stage": stage.get("stage"),
                "type": "scripts_index_reference_missing",
                "detail": "scripts/README.md 未列出该阶段验收脚本",
            })
    return discrepancies


def _historical_discrepancies(
    git_snapshot: Mapping[str, Any],
    stage8_audit: Mapping[str, Any],
    stage19_acceptance: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    discrepancies: list[dict[str, Any]] = []
    gate_a = next(
        (gate for gate in stage8_audit.get("gates", [])
         if gate.get("id") == "current_release_audit"),
        {},
    )
    assessment = gate_a.get("evidence_assessment") or {}
    if assessment.get("reported_dirty_file_count") != assessment.get(
        "current_dirty_entry_count"
    ):
        discrepancies.append({
            "id": "stage8_current_release_report_stale",
            "detail": (
                "Stage 8 current_release_audit 记录的变更数与当前工作树不一致："
                f"{assessment.get('reported_dirty_file_count')} != "
                f"{assessment.get('current_dirty_entry_count')}"
            ),
        })
    if not git_snapshot.get("head_matches_expected"):
        discrepancies.append({
            "id": "git_head_changed",
            "detail": (
                f"当前 HEAD {git_snapshot.get('head')} 与 Stage 20 方案基线 "
                f"{EXPECTED_HEAD} 不一致"
            ),
        })
    stage19_dirty_count = None
    if isinstance(stage19_acceptance, Mapping):
        stage19_git = stage19_acceptance.get("git")
        if isinstance(stage19_git, Mapping):
            stage19_dirty_count = stage19_git.get("dirty_entry_count")
    if (
        stage19_dirty_count is not None
        and stage19_dirty_count != git_snapshot.get("dirty_entry_count")
    ):
        discrepancies.append({
            "id": "stage19_worktree_snapshot_stale",
            "detail": (
                f"Stage 19 记录的 dirty_entry_count={stage19_dirty_count}，"
                f"当前为 {git_snapshot.get('dirty_entry_count')}；"
                "工作树在 Stage 19 后继续发生变化，已有证据未形成不可变候选摘要"
            ),
        })
    return discrepancies


def _plan_assessment() -> dict[str, Any]:
    return {
        "overall": "reasonable_with_explicit_blockers",
        "strengths": [
            "先做只读审计，再按 WP 分步修改，避免一次性修改全部发布状态",
            "区分本地行为通过、候选绑定和正式发布，禁止用状态字段伪造 release_ready",
            "Release Candidate 与正式 Release Manifest 分离，符合当前缺少正式授权和稳定的现实",
            "明确禁止重跑 MatCurvs Holdout、训练模型、开放生产数据和覆盖历史报告",
            "最终验收以全部强制门禁为准，不以通过数量折算",
        ],
        "required_adjustments": [
            {
                "id": "wp0_output_boundary",
                "detail": (
                    "WP0 不能修改既有业务文件；为可复现，只允许新增审计入口、测试和报告，"
                    "不得修改 Stage 8-19 历史证据、数据、模型、配置或服务"
                ),
            },
            {
                "id": "stage8_gate_b_likely_blocked",
                "detail": (
                    "独立 Evidence Fusion Holdout 目前不存在，Stage 20 不能关闭该门禁；"
                    "应保留 requires_live_dataset，除非另行提供合规真实评估集"
                ),
            },
            {
                "id": "wp4_requires_previous_release",
                "detail": (
                    "真实回滚需要两个可识别版本；当前没有上一稳定版本，WP4 只能记录阻断，"
                    "不得用临时 Git 夹具冒充真实回滚"
                ),
            },
            {
                "id": "formal_manifest_not_stage20_default",
                "detail": (
                    "WP2 只创建非正式候选资产清单；正式 Release Manifest 必须等全部阻断关闭"
                    "并获得明确发布授权"
                ),
            },
        ],
        "release_ready_expected_after_stage20": False,
    }


def _recommended_wp_order(stage8_audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "order": 1,
            "wp": "WP1",
            "name": "Git 变更归属与版本管理审计",
            "prerequisite": "WP0 审计已确认",
            "expected_output": "把全部未提交变更按 Stage 14-19、Shared、Other 分类并标记敏感资产",
        },
        {
            "order": 2,
            "wp": "WP2",
            "name": "Release Candidate 资产绑定",
            "prerequisite": "WP1 分类完成",
            "expected_output": "非正式候选清单、源码/模型/数据/依赖/服务指纹和证据引用；不生成正式 Manifest",
        },
        {
            "order": 3,
            "wp": "WP3",
            "name": "Stage 8 三项遗留门禁关闭评估",
            "prerequisite": "WP2 完成；真实独立 Holdout 另行提供",
            "expected_output": "Gate A 绑定评估；Gate B/C 在缺少证据时保持明确阻断",
        },
        {
            "order": 4,
            "wp": "WP4",
            "name": "隔离环境真实回滚验证",
            "prerequisite": "WP2 完成且存在上一稳定版本；隔离环境与回滚窗口获批",
            "expected_output": "可复核的切换、恢复和健康检查记录；当前因缺少上一稳定版本预期为阻断",
        },
        {
            "order": 5,
            "wp": "WP5",
            "name": "外部材料数据生产访问权限审计",
            "prerequisite": "复用现有许可与 Registry 证据",
            "expected_output": "外部数据访问矩阵；未确认项保持关闭",
        },
        {
            "order": 6,
            "wp": "WP6",
            "name": "模型资产与依赖完整性审计",
            "prerequisite": "WP2 提供候选清单",
            "expected_output": "真实模型、确定性算法、缺失模型与运行依赖分别登记",
        },
        {
            "order": 7,
            "wp": "WP7",
            "name": "最终发布就绪评估",
            "prerequisite": "WP1-WP6 证据已归档",
            "expected_output": "最终 readiness 报告、阻断登记和人工审批请求；预期 release_ready=false",
        },
    ]


def _missing_release_assets(
    *,
    git_snapshot: Mapping[str, Any],
    gate_inventory: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build the asset gap list without relying on mutable local state."""
    items = [
        {
            "asset": "release_candidate_asset_binding",
            "status": "missing",
            "reason": "尚无非正式 Release Candidate 资产清单",
            "owning_wp": "WP2",
        },
        {
            "asset": "formal_release_manifest",
            "status": "not_created_by_design",
            "reason": "正式 Release Manifest 数量为 0；须审批后才能创建",
            "owning_wp": "WP2/WP7",
        },
        {
            "asset": "previous_stable_release",
            "status": "missing",
            "reason": "没有可用于真实回滚验证的上一稳定版本",
            "owning_wp": "WP4",
        },
        {
            "asset": "isolated_real_rollback_evidence",
            "status": "missing",
            "reason": "Stage 19 只有临时 Git 夹具计划验证，actual_rollback_verified=false",
            "owning_wp": "WP4",
        },
        {
            "asset": "evidence_fusion_independent_holdout",
            "status": "requires_live_dataset",
            "reason": "没有治理绑定且与训练隔离的 Evidence Fusion Holdout",
            "owning_wp": "WP3",
        },
        {
            "asset": "external_data_production_authorization",
            "status": "requires_authorization",
            "reason": "MP、JARVIS、Starrydata2 目前仅允许本地审计用途",
            "owning_wp": "WP5",
        },
        {
            "asset": "portable_model_asset_manifest",
            "status": "needs_review",
            "reason": "Stage 19 记录了模型清单兼容性和项目根目录外符号链接问题",
            "owning_wp": "WP6",
        },
        {
            "asset": "production_rollback_authorization",
            "status": "requires_authorization",
            "reason": "生产回滚未获授权，生产状态不得修改",
            "owning_wp": "WP4/WP7",
        },
        {
            "asset": "scientific_accuracy_acceptance",
            "status": "needs_review",
            "reason": "本地行为验收不等同于领域科学准确率验证",
            "owning_wp": "WP7",
        },
    ]
    if not git_snapshot.get("working_tree_clean"):
        items.insert(6, {
            "asset": "release_bound_test_aggregate",
            "status": "missing",
            "reason": "现有测试结果属于未提交工作树，未绑定到候选摘要",
            "owning_wp": "WP3",
        })
    if gate_inventory.get("formal_release_manifest_count_current", 0):
        items = [
            item for item in items
            if item["asset"] != "formal_release_manifest"
        ]
    return items


def _markdown_report(
    *,
    generated_at: str,
    git_snapshot: Mapping[str, Any],
    stage_inventory: Mapping[str, Any],
    stage8_audit: Mapping[str, Any],
    gate_inventory: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> str:
    lines = [
        "# Stage 20 WP0：全项目只读基线审计",
        "",
        f"生成时间：`{generated_at}`",
        "",
        "本报告只记录 WP0 审计结果，不创建正式 Release Manifest，"
        "不修改既有验收报告、业务实现、模型、数据或服务。",
        "",
        "## 1. 结论",
        "",
        f"- 审计状态：`{baseline.get('status')}`",
        "- WP0 完成：`true`",
        "- 发布就绪：`false`",
        f"- 当前 HEAD：`{git_snapshot.get('head')}`（与方案基线一致："
        f"`{str(git_snapshot.get('head_matches_expected')).lower()}`）",
        f"- 工作树干净：`{str(git_snapshot.get('working_tree_clean')).lower()}`",
        f"- 工作树状态项：`{git_snapshot.get('dirty_entry_count')}`，"
        f"逐文件变更状态项：`{git_snapshot.get('changed_file_entry_count')}`，"
        f"未跟踪文件：`{git_snapshot.get('untracked_file_count')}`",
        f"- Stage 8 未关闭门禁：`{stage8_audit.get('open_gate_count')}/3`",
        f"- Stage 19 正式发布绑定通过门禁：`{gate_inventory.get('verified_release_bound_gate_count')}/12`",
        f"- 正式 Release Manifest：`{gate_inventory.get('formal_release_manifest_count_current')}`",
        "",
        "结论是审计已完成，但发布条件未满足。当前不能把 Stage 14-19 的本地行为验收"
        "或 Stage 19 的审计完成状态解释为正式发布通过。",
        "",
        "## 2. 当前 Git 基线",
        "",
        "| 项目 | 结果 |",
        "| --- | --- |",
        f"| 分支 | `{git_snapshot.get('branch')}` |",
        f"| HEAD | `{git_snapshot.get('head')}` |",
        f"| HEAD 与方案基线一致 | `{git_snapshot.get('head_matches_expected')}` |",
        f"| 暂存变更 | `{git_snapshot.get('staged_entry_count')}` |",
        f"| 未暂存变更 | `{git_snapshot.get('unstaged_entry_count')}` |",
        f"| 未跟踪状态项 | `{git_snapshot.get('untracked_entry_count')}` |",
        f"| 逐文件变更状态项 | `{git_snapshot.get('changed_file_entry_count')}` |",
        f"| 跟踪文件总数 | `{git_snapshot.get('tracked_file_count')}` |",
        f"| 未跟踪文件总数 | `{git_snapshot.get('untracked_file_count')}` |",
        f"| 删除项 | `{git_snapshot.get('deleted_entry_count')}` |",
        f"| 冲突项 | `{git_snapshot.get('conflict_entry_count')}` |",
        f"| `git diff --check` | `{git_snapshot.get('diff_check_clean')}` |",
        "",
        "完整状态项和文件摘要见 `stage20_file_inventory.json`。",
        "",
        "## 3. Stage 14-19 实现与证据清单",
        "",
        "| 阶段 | 状态 | 检查 | 验收报告 | 验收脚本 | 独立文档 | 文档索引 | 脚本索引 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stage in stage_inventory.get("stages", []):
        coverage = stage.get("documentation_coverage") or {}
        lines.append(
            f"| Stage {stage['stage']} | `{stage['status']}` | "
            f"{stage['passed_check_count']}/{stage['check_count']} | "
            f"{'有' if stage['missing_reports'] == [] else '缺'} | "
            f"{'有' if all(item.get('exists') for item in stage.get('run_entry', [])) else '缺'} | "
            f"{'有' if coverage.get('dedicated_doc_exists') else '无'} | "
            f"{'有' if coverage.get('docs_indexed') else '无'} | "
            f"{'有' if coverage.get('scripts_indexed') else '无'} |"
        )
    lines.extend([
        "",
        f"Stage 14-19 验收报告中 `ok=true` 的比例为 "
        f"`{sum(bool(stage['ok']) for stage in stage_inventory.get('stages', []))}/"
        f"{len(stage_inventory.get('stages', []))}`，且全部保持 `release_ready=false`。"
        "Stage 14-17 缺少与 Stage 18/19 同等级的独立说明文档，"
        "且未出现在 `docs/README.md` 与 `scripts/README.md` 的对应索引中；这是文档"
        "可发现性缺口，不应通过补写状态字段掩盖。",
        "",
        "## 4. Stage 8 三项遗留门禁",
        "",
        "| 门禁 | 当前状态 | 阻断原因 | 关闭条件 / 负责 WP |",
        "| --- | --- | --- | --- |",
    ])
    for gate in stage8_audit.get("gates", []):
        reason = gate.get("reason")
        if not reason:
            reason = ", ".join(gate.get("blocking_findings") or []) or "报告与当前工作树不一致"
        lines.append(
            f"| `{gate['id']}` | `{gate['status']}` | {reason} | "
            f"{gate['closure_condition']}（{gate['closure_work_package']}） |"
        )
    lines.extend([
        "",
        "Stage 8 的 `current_release_audit` 报告记录的变更数可能落后于当前工作树；"
        "`evidence_fusion_live_holdout` 没有治理绑定的独立真实 Holdout；"
        "`rollback_validation` 只有 `plan_only` 结果。三项门禁均不能由 Stage 18 或"
        "Stage 19 的本地行为结果替代。",
        "",
        "## 5. Stage 19 十二项发布门禁",
        "",
        "| # | 门禁 | 状态 | release_bound | 当前绑定通过 | 主要证据路径 |",
        "| ---: | --- | --- | --- | --- | --- |",
    ])
    for gate in gate_inventory.get("gates", []):
        paths = "<br>".join(
            f"`{item['path']}`" for item in gate.get("underlying_evidence_paths", [])
        ) or "—"
        lines.append(
            f"| {gate.get('index') or '—'} | `{gate['id']}` | `{gate['status']}` | "
            f"`{str(gate['release_bound']).lower()}` | "
            f"`{str(gate['verified_for_release']).lower()}` | {paths} |"
        )
    lines.extend([
        "",
        f"当前正式发布绑定通过数为 `{gate_inventory.get('verified_release_bound_gate_count')}`，"
        f"发布阻断门禁数为 `{gate_inventory.get('release_blocking_gate_count')}`。"
        f"{gate_inventory.get('gate_count')} 项门禁均有状态和证据来源，但证据完整性不等于发布通过。",
        "",
        "Stage 19 的 `ok=true` 只表示审计完成；WP0 重新按"
        "“状态必须是 `verified_release_bound` 且 `release_bound=true`”检查，"
        "没有将本地行为证据、测试夹具或未绑定当前候选的旧报告折算为发布通过。",
        "",
        "## 6. 缺失的发布资产与阻断",
        "",
        "| 资产 | 状态 | 原因 | 负责 WP |",
        "| --- | --- | --- | --- |",
    ])
    for item in baseline.get("missing_release_assets", []):
        lines.append(
            f"| `{item['asset']}` | `{item['status']}` | {item['reason']} | "
            f"`{item['owning_wp']}` |"
        )
    lines.extend([
        "",
        "## 7. 方案合理性与实施边界",
        "",
        "Stage 20 的分步思路合理：先做只读审计，再建立候选绑定，最后再判断发布就绪。"
        "需要保留三项现实约束：",
        "",
        "- WP0 不修改既有业务文件；审计入口、测试和报告是本次新增的审计产物。",
        "- 没有独立 Evidence Fusion Holdout 时，Gate B 只能维持阻断，不能把 MatCurvs "
        "锁定 Holdout 或伪标签当作真值。",
        "- 没有上一稳定版本时，WP4 不能把临时 Git 夹具当作真实回滚；先记录阻断，"
        "待隔离环境和建议版本就绪后再验证。",
        "",
        "因此，Stage 20 完成后仍应保持 `release_ready=false`，直到正式门禁全部满足"
        "并取得人工发布审批。",
        "",
        "## 8. 建议的 WP1-WP7 执行顺序",
        "",
        "| 顺序 | WP | 工作内容 | 前置条件 | 预期产物 |",
        "| ---: | --- | --- | --- | --- |",
    ])
    for item in baseline.get("recommended_wp_order", []):
        lines.append(
            f"| {item['order']} | {item['wp']} | {item['name']} | "
            f"{item['prerequisite']} | {item['expected_output']} |"
        )
    lines.extend([
        "",
        "## 9. 复现与边界",
        "",
        "复现命令：",
        "",
        "```bash",
        "PY=\"${MATERIAL_AGENT_PYTHON:-python}\"",
        "\"$PY\" scripts/run_stage20_wp0_audit.py --overwrite --json",
        "\"$PY\" -m pytest -q agent/tests/test_stage20_wp0_baseline_audit.py",
        "```",
        "",
        "审计输出仅写入 `docs/release/stage20/`。本次不执行 Git 写操作，不修改 Stage 8-19"
        "历史报告，不修改 MatCurvs Train/Validation/Holdout，不训练模型、不下载数据、"
        "不启动或停止生产服务，不创建正式 Release Manifest。",
        "",
        "本报告的结论是：WP0 审计完成，发布未就绪；下一步应先按 WP1 建立完整变更归属，"
        "再进行 WP2 候选资产绑定。",
        "",
    ])
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _serialize_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _output_label(root: Path, path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return f"<external>/{resolved.name}"


def run_stage20_wp0_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run WP0 and write its four audit artifacts.

    The audit reads local evidence only. Output files are created in a new
    directory and never overwrite existing evidence unless explicitly allowed.
    """
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20BaselineAuditError("project_root_missing")
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / DEFAULT_OUTPUT_DIR_REL
    )
    names = [
        BASELINE_AUDIT_NAME,
        BASELINE_MARKDOWN_NAME,
        FILE_INVENTORY_NAME,
        GATE_INVENTORY_NAME,
    ]
    existing = [output / name for name in names if (output / name).exists()]
    if existing and not overwrite:
        raise Stage20BaselineAuditError(
            "stage20_output_exists:" + ",".join(path.name for path in existing)
        )

    generated_at = _utc_now()
    git_snapshot = _git_snapshot(root)
    docs_readme = root / "docs" / "README.md"
    scripts_readme = root / "scripts" / "README.md"
    docs_text = docs_readme.read_text(encoding="utf-8") if docs_readme.is_file() else ""
    scripts_text = (
        scripts_readme.read_text(encoding="utf-8") if scripts_readme.is_file() else ""
    )
    stage_inventory = _stage_inventory(
        root,
        git_snapshot,
        docs_readme_text=docs_text,
        scripts_readme_text=scripts_text,
    )
    stage8_audit = _stage8_gate_audit(root, git_snapshot)
    gate_inventory = _gate_inventory(root, git_snapshot=git_snapshot)
    documentation_discrepancies = _documentation_discrepancies(stage_inventory)
    stage19_acceptance, _ = _read_json(root / STAGE19_REPORTS["acceptance"])
    historical_discrepancies = _historical_discrepancies(
        git_snapshot, stage8_audit, stage19_acceptance
    )
    missing_assets = _missing_release_assets(
        git_snapshot=git_snapshot,
        gate_inventory=gate_inventory,
    )
    output_labels = {
        "baseline_audit": _output_label(root, output / BASELINE_AUDIT_NAME),
        "baseline_markdown": _output_label(root, output / BASELINE_MARKDOWN_NAME),
        "file_inventory": _output_label(root, output / FILE_INVENTORY_NAME),
        "gate_inventory": _output_label(root, output / GATE_INVENTORY_NAME),
    }
    baseline = {
        "schema_version": AUDIT_SCHEMA,
        "generated_at": generated_at,
        "status": "wp0_audit_complete",
        "ok": True,
        "wp0_completed": True,
        "release_ready": False,
        "audit_scope": "stage20_wp0_read_only_baseline",
        "manual_approval_required_before_continue": True,
        "git": {
            key: value for key, value in git_snapshot.items()
            if key != "status_entries"
        },
        "stage14_19_summary": [
            {
                "stage": stage["stage"],
                "title": stage["title"],
                "status": stage["status"],
                "ok": stage["ok"],
                "release_ready": stage["release_ready"],
                "generated_at": stage["generated_at"],
                "check_count": stage["check_count"],
                "passed_check_count": stage["passed_check_count"],
                "blockers": stage["blockers"],
                "gaps": stage["gaps"],
                "documentation_coverage": stage["documentation_coverage"],
            }
            for stage in stage_inventory["stages"]
        ],
        "stage8_gate_summary": {
            "stage8_status": stage8_audit["stage8_status"],
            "pending_requirements": stage8_audit["pending_requirements"],
            "open_gate_count": stage8_audit["open_gate_count"],
            "closed_gate_count": stage8_audit["closed_gate_count"],
            "gates": [
                {
                    "id": gate["id"],
                    "status": gate["status"],
                    "closure_status": gate["closure_status"],
                    "closure_work_package": gate["closure_work_package"],
                    "closure_condition": gate["closure_condition"],
                    "reason": gate.get("reason") or gate.get("blocking_findings"),
                    "evidence_current": gate.get("evidence_current"),
                }
                for gate in stage8_audit["gates"]
            ],
        },
        "stage19_gate_summary": {
            "gate_count": gate_inventory["gate_count"],
            "verified_release_bound_gate_count": gate_inventory[
                "verified_release_bound_gate_count"
            ],
            "status_counts": gate_inventory["status_counts"],
            "formal_release_manifest_count": gate_inventory[
                "formal_release_manifest_count_current"
            ],
            "release_ready": gate_inventory["release_ready"],
        },
        "stage19_status_interpretation": {
            "stage19_ok_means": "audit_completed_not_release_approved",
            "release_gate_pass_requires": (
                "status=verified_release_bound and release_bound=true for all 12 gates"
            ),
            "current_release_bound_pass_count": gate_inventory[
                "verified_release_bound_gate_count"
            ],
            "local_behavior_promoted_to_release": False,
            "fixture_evidence_promoted_to_release": False,
            "stale_report_reused_as_current": False,
            "release_ready": False,
        },
        "documentation_discrepancies": documentation_discrepancies,
        "historical_discrepancies": historical_discrepancies,
        "mock_dependency_audit": {
            "production_mock_imports": stage_inventory["mock_imports"],
            "assessment": (
                "Stage 14-19 生产代码未发现 unittest.mock/MagicMock 导入；"
                "Stage 18/19 的临时夹具明确标记为 fixture_only，不应当作真实发布证据。"
                if not stage_inventory["mock_imports"]
                else "生产代码中发现了 mock 导入，需要人工核查。"
            ),
        },
        "missing_release_assets": missing_assets,
        "plan_assessment": _plan_assessment(),
        "recommended_wp_order": _recommended_wp_order(stage8_audit),
        "outputs": output_labels,
        "boundaries": {
            "existing_files_modified": False,
            "git_commit_or_push_performed": False,
            "formal_release_manifest_created": False,
            "holdout_executed": False,
            "training_started": False,
            "downloads_performed": False,
            "services_modified": False,
        },
    }

    file_inventory = {
        "schema_version": FILE_SCHEMA,
        "generated_at": generated_at,
        "scope": "stage14_19_code_tests_reports_docs_and_current_git_status",
        "git": git_snapshot,
        "stages": stage_inventory["stages"],
        "stage20_wp0_tooling": [
            {
                "path": path,
                "role": "stage20:wp0_tooling",
                "exists": (root / path).is_file(),
                "sha256": _sha256_file(root / path)
                if (root / path).is_file()
                else None,
            }
            for path in (
                "matcurvs_patch/runtime/stage20_baseline_audit.py",
                "scripts/run_stage20_wp0_audit.py",
                "agent/tests/test_stage20_wp0_baseline_audit.py",
            )
        ],
        "formal_release_manifests": _discover_formal_manifests(root),
    }
    gate_inventory["baseline_audit_generated_at"] = generated_at
    gate_inventory["formal_release_manifest_count"] = gate_inventory[
        "formal_release_manifest_count_current"
    ]
    gate_inventory["formal_release_manifest_present"] = bool(
        gate_inventory["formal_release_manifest_count"]
    )
    gate_inventory["output_path"] = output_labels["gate_inventory"]

    markdown = _markdown_report(
        generated_at=generated_at,
        git_snapshot=git_snapshot,
        stage_inventory=stage_inventory,
        stage8_audit=stage8_audit,
        gate_inventory=gate_inventory,
        baseline=baseline,
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_text(output / BASELINE_AUDIT_NAME, _serialize_json(baseline))
    _write_text(output / BASELINE_MARKDOWN_NAME, markdown)
    _write_text(output / FILE_INVENTORY_NAME, _serialize_json(file_inventory))
    _write_text(output / GATE_INVENTORY_NAME, _serialize_json(gate_inventory))

    return {
        "ok": True,
        "status": "wp0_audit_complete",
        "wp0_completed": True,
        "release_ready": False,
        "generated_at": generated_at,
        "git_head": git_snapshot["head"],
        "working_tree_clean": git_snapshot["working_tree_clean"],
        "dirty_entry_count": git_snapshot["dirty_entry_count"],
        "stage8_open_gate_count": stage8_audit["open_gate_count"],
        "stage19_release_bound_gate_count": gate_inventory[
            "verified_release_bound_gate_count"
        ],
        "formal_release_manifest_count": gate_inventory[
            "formal_release_manifest_count_current"
        ],
        "outputs": list(output_labels.values()),
        "output_sha256": {
            _output_label(root, output / name): _sha256_file(output / name)
            for name in names
        },
        "audit_digest": _canonical_sha256({
            "git_head": git_snapshot["head"],
            "dirty_entry_count": git_snapshot["dirty_entry_count"],
            "stage8_open_gate_count": stage8_audit["open_gate_count"],
            "stage19_release_bound_gate_count": gate_inventory[
                "verified_release_bound_gate_count"
            ],
        }),
    }
