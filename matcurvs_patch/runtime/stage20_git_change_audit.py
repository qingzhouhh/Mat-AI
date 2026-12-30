"""Stage 20 WP1 read-only Git change ownership audit.

This module inventories every current Git worktree entry, assigns each file to
one Stage 14-19 / Shared / Other ownership bucket, and checks version-control
risks without staging, committing, deleting, or modifying existing files.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from agent.secret_safety import iter_secret_findings, redact_text


AUDIT_SCHEMA = "mat-ai/stage20-wp1-git-change-audit/v1"
INVENTORY_SCHEMA = "mat-ai/stage20-wp1-git-change-inventory/v1"
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20")
AUDIT_MARKDOWN_NAME = "STAGE20_GIT_CHANGE_AUDIT.md"
INVENTORY_NAME = "stage20_git_change_inventory.json"

CATEGORIES = (
    "Stage 14",
    "Stage 15",
    "Stage 16",
    "Stage 17",
    "Stage 18",
    "Stage 19",
    "Shared",
    "Other",
)

PROPOSED_GROUPS = {
    "Stage 14": "stage14_materials_data_integration",
    "Stage 15": "stage15_paper_experiment_graph",
    "Stage 16": "stage16_cross_source_alignment",
    "Stage 17": "stage17_matcurvs_governance",
    "Stage 18": "stage18_agent_e2e",
    "Stage 19": "stage19_release_and_rollback",
    "Shared": "shared_platform_and_docs",
    "Other": "internal_review_only",
}

STAGE_META = {
    "Stage 14": {
        "origin": "Stage 9 + Stage 14",
        "summary": "材料数据服务、统一查询工具与 MCP 注册",
    },
    "Stage 15": {
        "origin": "Stage 15",
        "summary": "论文解析、Figure/Panel 与实验数据图",
    },
    "Stage 16": {
        "origin": "Stage 16",
        "summary": "跨库实体对齐、单位比较与科学边界",
    },
    "Stage 17": {
        "origin": "Stage 4-17",
        "summary": "MatCurvs 优化、数据治理、伪标签与候选冻结",
    },
    "Stage 18": {
        "origin": "Stage 5-18",
        "summary": "Agent 规划、执行、Task、Trace、人工修订与端到端验收",
    },
    "Stage 19": {
        "origin": "Stage 19",
        "summary": "发布门禁、发布清单、回滚和模型扩展审计",
    },
    "Shared": {
        "origin": "Stage 0-12 / 20",
        "summary": "公共基础设施、前置阶段组件、文档和审计工具",
    },
    "Other": {
        "origin": "internal / legacy",
        "summary": "内部计划、临时脚本、历史采集脚本或待人工判断的产物",
    },
}

STAGE_EVIDENCE: dict[str, dict[str, str]] = {
    "Stage 14": {
        "script": "scripts/run_stage14_acceptance.py",
        "test": "agent/tests/test_stage14_materials_data_integration.py",
        "report": "data/reports/stage14/stage14_acceptance.json",
        "doc": "",
    },
    "Stage 15": {
        "script": "scripts/run_stage15_acceptance.py",
        "test": "agent/tests/test_stage15_paper_experimental_graph.py",
        "report": "data/reports/stage15/stage15_acceptance.json",
        "doc": "",
    },
    "Stage 16": {
        "script": "scripts/run_stage16_acceptance.py",
        "test": "agent/tests/test_stage16_materials_alignment.py",
        "report": "data/reports/stage16/stage16_acceptance.json",
        "doc": "",
    },
    "Stage 17": {
        "script": "scripts/run_stage17_acceptance.py",
        "test": "agent/tests/test_stage17_evaluation_governance.py",
        "report": "data/reports/stage17/stage17_acceptance.json",
        "doc": "",
    },
    "Stage 18": {
        "script": "scripts/run_stage18_acceptance.py",
        "test": "agent/tests/test_stage18_agent_e2e.py",
        "report": "data/reports/stage18/stage18_acceptance.json",
        "doc": "docs/STAGE18_AGENT_E2E_ACCEPTANCE.md",
    },
    "Stage 19": {
        "script": "scripts/run_stage19_acceptance.py",
        "test": "agent/tests/test_stage19_release_and_rollback.py",
        "report": "data/reports/stage19/stage19_acceptance.json",
        "doc": "docs/STAGE19_RELEASE_GATE_AND_ROLLBACK.md",
    },
}

MODEL_EXTENSIONS = {
    ".gguf", ".safetensors", ".onnx", ".pt", ".pth", ".ckpt", ".pkl",
    ".pickle", ".bin", ".h5", ".hdf5",
}
DATA_BINARY_EXTENSIONS = {
    ".parquet", ".npy", ".npz", ".sqlite", ".sqlite3", ".db", ".arrow",
    ".feather",
}
ARCHIVE_EXTENSIONS = {
    ".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".rar",
}
IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp",
}
DOCUMENT_EXTENSIONS = {".pdf"}
RAW_TEXT_DATA_EXTENSIONS = {".jsonl", ".csv", ".tsv"}
TEXT_EXTENSIONS = {
    ".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".txt",
    ".csv", ".tsv", ".sh", ".js", ".ts", ".css", ".html", ".svg", ".cif",
    ".cfg", ".ini",
}

OTHER_EXACT = {
    "check.py",
    "check-1.py",
    "check-2.py",
    "check-3.py",
    "check-4.py",
    "mp_summary_quality_audit.json",
    "scripts/check_api.py",
    "scripts/audit_mp_electrodes_outliers.py",
    "scripts/audit_mp_electrons_sample.py",
    "scripts/download_jarvis_energy.py",
    "scripts/download_mp.py",
    "scripts/download_mp_energy.py",
    "scripts/download_mp_energy_battery.py",
}

STAGE19_EXACT = {
    "matcurvs_patch/runtime/release_manifest.py",
    "matcurvs_patch/runtime/stage19_acceptance.py",
    "scripts/build_release_manifest.py",
    "scripts/plan_rollback_release.py",
    "scripts/verify_release_manifest.py",
    "scripts/run_stage19_acceptance.py",
    "agent/tests/test_stage19_release_and_rollback.py",
    "agent/tests/test_release_security.py",
    "docs/STAGE19_RELEASE_GATE_AND_ROLLBACK.md",
}

STAGE14_EXACT = {
    "materials_data_service/stage14_acceptance.py",
    "mcp_servers/materials_data_tools.py",
    "mcp_servers/property.py",
    "agent/materials_data_route.py",
    "agent/materials_project_route.py",
    "deploy/mcp_registry.json",
    "scripts/run_stage14_acceptance.py",
    "agent/tests/test_stage14_materials_data_integration.py",
    "agent/tests/test_materials_project_integration.py",
}

STAGE15_EXACT = {
    "agent/paper_experiment_graph.py",
    "agent/paper_processor.py",
    "agent/paper_stage15_acceptance.py",
    "mcp_servers/document_tool.py",
    "scripts/run_stage15_acceptance.py",
    "agent/tests/test_stage15_paper_experimental_graph.py",
}

STAGE16_EXACT = {
    "materials_data_service/entity_alignment.py",
    "materials_data_service/unit_comparison.py",
    "materials_data_service/stage16_acceptance.py",
    "scripts/run_stage16_acceptance.py",
    "agent/tests/test_stage16_materials_alignment.py",
}

STAGE17_EXACT = {
    "matcurvs_patch/README.md",
    "matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md",
    "matcurvs_patch/evidence_ranker.py",
    "matcurvs_patch/foreground_engine.py",
    "matcurvs_patch/official_pipeline.py",
    "matcurvs_patch/plottracer_adapter.py",
    "matcurvs_patch/precision_engine.py",
    "mcp_servers/curve_tracking_utils.py",
    "mcp_servers/matcurvs_tool.py",
    "scripts/calibrate_axis_ocr.py",
    "scripts/train_bandgap.py",
    "scripts/train_l1_embedding.py",
    "scripts/train_l1_foreground.py",
    "scripts/analyze_matcurvs_error_propagation.py",
    "scripts/assess_model_promotion.py",
    "scripts/build_data_governance_dataset.py",
    "scripts/build_pseudo_label_version.py",
    "scripts/calibrate_pseudo_label_policy.py",
    "scripts/create_dataset_usage_snapshot.py",
    "scripts/data_generation/generate_charts.py",
    "scripts/evaluate_axis_calibration.py",
    "scripts/evaluate_curve_count.py",
    "scripts/evaluate_curve_tracking.py",
    "scripts/evaluate_embedding_centerline.py",
    "scripts/evaluate_evidence_fusion.py",
    "scripts/evaluate_foreground.py",
    "scripts/evaluate_matcurvs_round2_span_filter.py",
    "scripts/freeze_matcurvs_round2_candidate.py",
    "scripts/query_data_license.py",
    "scripts/register_model_experiment.py",
    "scripts/review_pseudo_labels.py",
    "scripts/rollback_pseudo_label_version.py",
    "scripts/run_matcurvs_round2_baseline.py",
    "scripts/run_matcurvs_round2_holdout_gate.py",
    "scripts/run_stage17_acceptance.py",
    "scripts/train_connection_scorer.py",
    "scripts/train_curve_count.py",
    "scripts/validate_data_governance_manifest.py",
    "scripts/validate_evaluation_report.py",
    "scripts/validate_pseudo_label_version.py",
    "agent/tests/test_axis_calibration_governance.py",
    "agent/tests/test_curve_count_governance.py",
    "agent/tests/test_curve_tracking_governance.py",
    "agent/tests/test_data_governance_contracts.py",
    "agent/tests/test_data_governance_pipeline.py",
    "agent/tests/test_embedding_governance.py",
    "agent/tests/test_evaluation_contract.py",
    "agent/tests/test_evidence_fusion_governance.py",
    "agent/tests/test_matcurvs_round2_holdout_gate.py",
    "agent/tests/test_matcurvs_round2_validation.py",
    "agent/tests/test_model_optimization_pipeline.py",
    "agent/tests/test_pseudolabel_workflow.py",
    "agent/tests/test_stage17_evaluation_governance.py",
    "agent/tests/test_synthetic_chart_generation.py",
    "agent/tests/test_curve_tracking_ablation_controls.py",
    "agent/tests/test_hold90_evaluation.py",
    "agent/tests/test_plottracer_adapter.py",
    "agent/tests/test_steep_segment_densification.py",
    "docs/DATA_GOVERNANCE_CN.md",
    "docs/MATCURVS_ERROR_PROPAGATION.md",
    "docs/MATCURVS_FULL_PIPELINE_AUDIT.md",
    "docs/MATCURVS_OPTIMIZATION_PLAN.md",
    "docs/MATCURVS_ROUND2_EXPERIMENT_CN.md",
    "docs/MODEL_OPTIMIZATION_STAGE4_CN.md",
    "docs/PSEUDO_LABEL_WORKFLOW_CN.md",
    "docs/evaluation/evaluation_protocol.md",
}

STAGE18_EXACT = {
    "agent/api.py",
    "agent/core.py",
    "agent/request_router.py",
    "agent/spectrum_templates.py",
    "agent/stage18_acceptance.py",
    "agent/tool_contracts.py",
    "agent/tool_registry.py",
    "agent/trace_store.py",
    "agent/tests/test_stage18_agent_e2e.py",
    "scripts/run_stage18_acceptance.py",
    "docs/STAGE18_AGENT_E2E_ACCEPTANCE.md",
}

STAGE18_PREFIXES = (
    "agent/execution/",
    "agent/orchestration/",
    "agent/planning/",
    "agent/routing/",
    "agent/verification/",
    "agent/workflows/",
)

STAGE17_PREFIXES = (
    "matcurvs_patch/arbitration/",
    "matcurvs_patch/data_governance/",
    "matcurvs_patch/model_optimization/",
    "matcurvs_patch/pseudolabels/",
    "configs/data_governance/",
    "configs/evaluation/",
    "configs/model_optimization/",
    "configs/pseudolabels/",
    "examples/pseudo_labels/",
)

SHARED_EXACT = {
    ".github/workflows/ci.yml",
    "AGENTS.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "README.md",
    "SKILLS.md",
    "agent/secret_safety.py",
    "agent/semantic_retrieval.py",
    "scripts/README.md",
    "scripts/analyze_extraction_failures.py",
    "scripts/audit_stage9_12_status.py",
    "scripts/download_matbench.py",
    "scripts/download_mp_expanded.py",
    "scripts/process_jarvis_3d.py",
    "scripts/probe_vision_model_runtime.py",
    "scripts/run_stage7_acceptance.py",
    "scripts/run_stage8_acceptance.py",
    "scripts/run_stage9_acceptance.py",
    "scripts/run_stage9_2_1_acceptance.py",
    "scripts/run_stage9_2_2_acceptance.py",
    "scripts/run_stage9_2_3_external_audit.py",
    "scripts/run_stage9_3_acceptance.py",
    "scripts/run_stage10_acceptance.py",
    "scripts/run_stage10_material_acceptance.py",
    "scripts/run_stage11_acceptance.py",
    "scripts/run_stage11_task_acceptance.py",
    "scripts/run_stage12_acceptance.py",
    "scripts/run_stage12_e2e_acceptance.py",
    "scripts/run_stage20_wp0_audit.py",
    "scripts/run_stage20_wp1_audit.py",
    "docs/AGENT_TOOL_REGISTRY.md",
    "docs/ARCHITECTURE.md",
    "docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md",
    "docs/PROJECT_STATUS_STAGE9_12.md",
    "docs/README.md",
    "docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md",
    "docs/STAGE5_AGENT_CORE_CN.md",
    "docs/STAGE6_MODEL_SERVING_CN.md",
    "docs/STAGE7_END_TO_END_RELEASE_CN.md",
    "docs/STAGE9_DATA_SERVICE.md",
    "docs/STAGE10_MODEL_SERVICE.md",
    "docs/STAGE11_AGENT_WORKFLOW.md",
    "docs/STAGE12_E2E_ACCEPTANCE.md",
    "docs/TOOL_CONTRACTS_AND_TRACING.md",
    "docs/assets/architecture.svg",
    "docs/architecture/current_architecture.md",
    "docs/evaluation/stage1_baseline_report.md",
    "docs/models/model_inventory.md",
    "matcurvs_patch/runtime/stage20_baseline_audit.py",
    "matcurvs_patch/runtime/stage20_git_change_audit.py",
    "agent/tests/test_stage20_wp0_baseline_audit.py",
    "agent/tests/test_stage20_wp1_git_change_audit.py",
}

SHARED_PREFIXES = (
    "materials_data_service/",
    "model_services/",
    "matcurvs_patch/runtime/",
    "matcurvs_patch/pipeline/",
    "docs/audit/",
    "docs/release/stage20/",
)

SHARED_AGENT_TESTS = {
    "agent/tests/test_stage0_stage1_matcurvs_audit.py",
    "agent/tests/test_stage1_runtime_architecture.py",
    "agent/tests/test_stage5_orchestration.py",
    "agent/tests/test_stage6_model_serving.py",
    "agent/tests/test_stage7_end_to_end_release.py",
    "agent/tests/test_stage8_real_environment_acceptance.py",
    "agent/tests/test_stage9_data_asset_registry.py",
    "agent/tests/test_stage9_2_1_external_source_reviews.py",
    "agent/tests/test_stage9_2_2_manual_external_staging.py",
    "agent/tests/test_stage9_2_3_external_data_audit.py",
    "agent/tests/test_stage9_3_data_service.py",
    "agent/tests/test_stage10_model_optimization_acceptance.py",
    "agent/tests/test_stage10_material_model_acceptance.py",
    "agent/tests/test_stage11_workflows.py",
    "agent/tests/test_stage11_research_task_execution.py",
    "agent/tests/test_stage12_model_services.py",
    "agent/tests/test_stage12_e2e_acceptance.py",
}

STATIC_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])"
    r"((?:agent|mcp_servers|matcurvs_patch|materials_data_service|"
    r"model_services|scripts|docs|configs|examples|data|deploy)/"
    r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\."
    r"(?:py|md|json|jsonl|csv|xlsx|yaml|yml|toml))"
)
LOCAL_PATH_RE = re.compile(r"/(?:root|home)/[A-Za-z0-9_./-]+")
INTERNAL_LABEL_RE = re.compile("internal" + "-fixture", re.IGNORECASE)


class Stage20GitChangeAuditError(RuntimeError):
    """Raised when WP1 cannot safely produce an audit."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(root: Path, *args: str) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"
    return int(completed.returncode), completed.stdout, completed.stderr.strip()


def _run_git_bytes(root: Path, *args: str) -> tuple[int, bytes, str]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, b"", f"{type(exc).__name__}: {exc}"
    return int(completed.returncode), completed.stdout, completed.stderr.decode(
        "utf-8", errors="replace"
    ).strip()


def _parse_porcelain_z(payload: bytes) -> list[dict[str, str]]:
    tokens = payload.split(b"\0")
    entries: list[dict[str, str]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if not token:
            continue
        text = token.decode("utf-8", errors="surrogateescape")
        if len(text) < 4:
            continue
        code = text[:2]
        path = text[3:]
        entries.append({"status": code, "path": path})
        if "R" in code or "C" in code:
            index += 1
    return entries


def _git_state(code: str) -> str:
    if code == "??":
        return "untracked"
    if code[0] not in {" ", "?"}:
        return "staged_or_conflicted"
    mapping = {"M": "modified_unstaged", "D": "deleted_unstaged", "T": "type_changed"}
    return mapping.get(code[1], "changed_unstaged")


def _git_snapshot(root: Path) -> tuple[dict[str, Any], set[str]]:
    head_code, head_raw, head_error = _run_git(root, "rev-parse", "HEAD")
    branch_code, branch_raw, branch_error = _run_git(
        root, "branch", "--show-current"
    )
    log_code, log_raw, log_error = _run_git(root, "log", "-1", "--oneline")
    status_code, status_raw, status_error = _run_git_bytes(
        root,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=all",
    )
    tracked_code, tracked_raw, tracked_error = _run_git_bytes(root, "ls-files", "-z")
    diff_check_code, diff_check_raw, diff_check_error = _run_git(
        root, "diff", "--check"
    )
    staged_check_code, staged_check_raw, staged_check_error = _run_git(
        root, "diff", "--cached", "--check"
    )

    entries = _parse_porcelain_z(status_raw) if status_code == 0 else []
    tracked_files = {
        item.decode("utf-8", errors="surrogateescape")
        for item in tracked_raw.split(b"\0")
        if item
    } if tracked_code == 0 else set()
    status_counts = Counter(entry["status"] for entry in entries)
    staged_count = sum(1 for entry in entries if entry["status"][0] not in {" ", "?"})
    unstaged_count = sum(1 for entry in entries if entry["status"][1] not in {" ", "?"})
    untracked_count = sum(1 for entry in entries if entry["status"] == "??")
    conflicts = {
        "DD", "AU", "UD", "UA", "DU", "AA", "UU",
    }
    conflict_count = sum(1 for entry in entries if entry["status"] in conflicts)
    deleted_count = sum(
        1 for entry in entries
        if entry["status"] != "??" and "D" in entry["status"]
    )
    snapshot = {
        "available": bool(head_code == 0 and status_code == 0),
        "head": head_raw.strip() if head_code == 0 else "",
        "branch": branch_raw.strip() if branch_code == 0 else "",
        "log_head": log_raw.strip() if log_code == 0 else "",
        "working_tree_clean": not entries,
        "status_entry_count": len(entries),
        "staged_entry_count": staged_count,
        "unstaged_entry_count": unstaged_count,
        "untracked_entry_count": untracked_count,
        "deleted_entry_count": deleted_count,
        "conflict_entry_count": conflict_count,
        "tracked_file_count": len(tracked_files),
        "status_code_counts": dict(sorted(status_counts.items())),
        "diff_check_clean": diff_check_code == 0,
        "diff_check_output": diff_check_raw.strip() or diff_check_error,
        "staged_diff_check_clean": staged_check_code == 0,
        "staged_diff_check_output": staged_check_raw.strip() or staged_check_error,
        "errors": [
            error for error in (
                head_error,
                branch_error,
                log_error,
                status_error,
                tracked_error,
            )
            if error
        ],
    }
    return snapshot, tracked_files


def _is_ignored(root: Path, relative: str) -> bool:
    code, _, _ = _run_git(root, "check-ignore", "-q", "--no-index", "--", relative)
    return code == 0


def _path_state(
    root: Path,
    relative: str,
    *,
    status_by_path: Mapping[str, str],
    tracked_files: set[str],
) -> tuple[str, str, bool]:
    if relative in status_by_path:
        code = status_by_path[relative]
        return code, _git_state(code), True
    if relative in tracked_files:
        return "  ", "tracked_clean", True
    if _is_ignored(root, relative):
        return "!!", "ignored", False
    if (root / relative).exists():
        return "  ", "unversioned", False
    return "  ", "missing", False


def _magic_kind(header: bytes, suffix: str) -> str:
    if header.startswith(b"GGUF"):
        return "gguf"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith(b"%PDF-"):
        return "pdf"
    if header.startswith(b"PK\x03\x04"):
        return "zip"
    if header.startswith(b"\x1f\x8b"):
        return "gzip"
    if header.startswith(b"\x7fELF"):
        return "elf"
    if header.startswith(b"SQLite format 3"):
        return "sqlite"
    if header.startswith(b"\x93NUMPY"):
        return "numpy"
    if header.startswith((b"\xff\xd8\xff",)):
        return "jpeg"
    if header.startswith(b"BZh") or header.startswith(b"\xfd7zXZ\x00"):
        return "compressed_archive"
    if suffix == ".pt":
        return "torch_or_pickle"
    if suffix == ".safetensors":
        return "safetensors"
    return "text_or_unknown"


def _asset_profile(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    suffix = path.suffix.lower()
    if not path.is_file():
        return {
            "exists_as_file": False,
            "is_binary": False,
            "is_model_asset": suffix in MODEL_EXTENSIONS,
            "is_data_asset": relative.startswith(("data/", "examples/"))
            or suffix in RAW_TEXT_DATA_EXTENSIONS | DATA_BINARY_EXTENSIONS,
            "asset_kind": "non_binary_or_missing",
            "format_hint": "missing",
        }
    try:
        header = path.read_bytes()[:512]
    except OSError:
        header = b""
    magic = _magic_kind(header, suffix)
    nul_binary = b"\x00" in header
    binary_ext = suffix in (
        MODEL_EXTENSIONS
        | DATA_BINARY_EXTENSIONS
        | ARCHIVE_EXTENSIONS
        | IMAGE_EXTENSIONS
        | DOCUMENT_EXTENSIONS
    )
    is_binary = bool(nul_binary or binary_ext or magic not in {"text_or_unknown"})
    is_model_asset = suffix in MODEL_EXTENSIONS or magic in {
        "gguf", "safetensors", "torch_or_pickle",
    }
    is_data_asset = bool(
        relative.startswith(("data/", "examples/"))
        or suffix in RAW_TEXT_DATA_EXTENSIONS | DATA_BINARY_EXTENSIONS
    )
    if is_model_asset:
        asset_kind = "model_asset"
    elif suffix in DATA_BINARY_EXTENSIONS or (is_data_asset and is_binary):
        asset_kind = "data_binary"
    elif suffix in ARCHIVE_EXTENSIONS:
        asset_kind = "archive_binary"
    elif suffix in IMAGE_EXTENSIONS | DOCUMENT_EXTENSIONS:
        asset_kind = "media_or_document_binary"
    elif is_binary:
        asset_kind = "unknown_binary"
    elif is_data_asset:
        asset_kind = "data_text"
    else:
        asset_kind = "text_source_or_config"
    return {
        "exists_as_file": True,
        "is_binary": is_binary,
        "is_model_asset": is_model_asset,
        "is_data_asset": is_data_asset,
        "asset_kind": asset_kind,
        "format_hint": magic,
    }


def _source_kind(relative: str, category: str) -> str:
    name = Path(relative).name
    suffix = Path(relative).suffix.lower()
    if category == "Other":
        if name == "mp_summary_quality_audit.json":
            return "generated_report"
        if relative.startswith("mat-ai-change"):
            return "internal_plan"
        return "temporary_or_legacy_script"
    if relative.startswith("docs/release/stage20/"):
        return "generated_report"
    if relative.startswith("agent/tests/") and name.startswith("test_"):
        return "test"
    if relative.startswith("examples/"):
        return "sample_data"
    if relative.startswith("configs/") or relative == "deploy/mcp_registry.json":
        return "config"
    if suffix in {".md", ".svg"}:
        return "documentation"
    if suffix in {".py", ".sh", ".js", ".ts"}:
        return "source"
    if suffix in RAW_TEXT_DATA_EXTENSIONS | DATA_BINARY_EXTENSIONS:
        return "data"
    return "other"


def _classify_path(relative: str) -> dict[str, Any]:
    path = relative.replace(os.sep, "/")
    if path in OTHER_EXACT or (
        path.startswith("mat-ai-change") and path.endswith(".md")
    ):
        return _classification(
            "Other",
            "internal_or_legacy",
            "内部计划、临时分析脚本或本地质量审计产物，不直接进入生产发布分组",
            "explicit_internal_artifact_rule",
            requires_manual_review=True,
        )
    if path in STAGE19_EXACT:
        return _classification(
            "Stage 19",
            "release_gate_and_rollback",
            "发布门禁、发布清单、回滚计划或发布安全验收",
            "stage19_owner_path",
        )
    if path in STAGE14_EXACT:
        return _classification(
            "Stage 14",
            "materials_data_service_integration",
            "材料数据统一查询、路由和 MCP 注册接入",
            "stage14_owner_path",
        )
    if path in STAGE15_EXACT:
        return _classification(
            "Stage 15",
            "paper_figure_experiment_graph",
            "论文解析、Figure/Panel、文档工具或实验数据图",
            "stage15_owner_path",
        )
    if path in STAGE16_EXACT:
        return _classification(
            "Stage 16",
            "cross_source_alignment",
            "跨库实体对齐、单位比较或科学边界验收",
            "stage16_owner_path",
        )
    if path in STAGE18_EXACT or path.startswith(STAGE18_PREFIXES):
        return _classification(
            "Stage 18",
            "agent_planning_execution_workflow",
            "Agent 规划、执行、验证、工作流、Trace 或端到端验收",
            "stage18_owner_path",
        )
    if path in STAGE17_EXACT or path.startswith(STAGE17_PREFIXES):
        return _classification(
            "Stage 17",
            "matcurvs_optimization_and_governance",
            "MatCurvs 优化、数据治理、伪标签、评估或候选冻结",
            "stage17_owner_path",
        )
    if path in SHARED_EXACT or path in SHARED_AGENT_TESTS:
        return _classification(
            "Shared",
            _shared_subcategory(path),
            _shared_purpose(path),
            "shared_infrastructure_or_documentation",
        )
    if path.startswith(SHARED_PREFIXES):
        if path.startswith("matcurvs_patch/runtime/") and "stage20" in path:
            purpose = "Stage 20 只读审计工具或候选快照证据"
        elif path.startswith("matcurvs_patch/runtime/"):
            purpose = "MatCurvs 公共模型运行时、服务或早期阶段验收基础设施"
        elif path.startswith("matcurvs_patch/pipeline/"):
            purpose = "MatCurvs 通用抽取流水线编排"
        elif path.startswith("materials_data_service/"):
            purpose = "Stage 9 材料数据服务公共 Adapter、访问层和契约"
        elif path.startswith("model_services/"):
            purpose = "材料模型推理服务与模型能力审计基础"
        elif path.startswith("docs/release/stage20/"):
            purpose = "Stage 20 只读审计报告"
        else:
            purpose = "历史审计、文档或公共基础设施"
        return _classification(
            "Shared",
            _shared_subcategory(path),
            purpose,
            "shared_prefix_rule",
        )
    return _classification(
        "Other",
        "unclassified",
        "未命中 Stage 14-19 或共享基础设施规则，需要人工确认归属",
        "fallback_requires_review",
        requires_manual_review=True,
    )


def _classification(
    category: str,
    subcategory: str,
    purpose: str,
    basis: str,
    *,
    requires_manual_review: bool = False,
) -> dict[str, Any]:
    return {
        "stage_category": category,
        "subcategory": subcategory,
        "change_purpose": purpose,
        "classification_basis": basis,
        "requires_manual_review": requires_manual_review,
        "proposed_group": PROPOSED_GROUPS[category],
    }


def _shared_subcategory(path: str) -> str:
    if path.startswith("materials_data_service/"):
        return "materials_data_service_foundation"
    if path.startswith("model_services/"):
        return "model_service_foundation"
    if path.startswith("matcurvs_patch/runtime/"):
        return "matcurvs_runtime_or_stage20_audit"
    if path.startswith("matcurvs_patch/pipeline/"):
        return "matcurvs_extraction_pipeline"
    if path.startswith("docs/"):
        return "project_documentation"
    if path.startswith("scripts/"):
        return "operator_script"
    if path.startswith("agent/tests/"):
        return "legacy_stage_test"
    return "repository_infrastructure"


def _shared_purpose(path: str) -> str:
    if path in {"README.md", "AGENTS.md", "CONTRIBUTING.md", "CHANGELOG.md", "SKILLS.md"}:
        return "仓库入口、协作规范或用户文档"
    if path.startswith(".github/"):
        return "持续集成配置"
    if path.startswith("docs/"):
        return "公共架构、运行、索引或验收文档"
    if path.startswith("scripts/"):
        return "公共运行、数据准备或早期阶段验收脚本"
    if path.startswith("agent/tests/"):
        return "早期阶段回归或审计测试"
    return "公共运行时或基础设施"


def _module_summary(root: Path, relative: str) -> str | None:
    path = root / relative
    if path.suffix.lower() != ".py" or not path.is_file():
        return None
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:8192]
    except OSError:
        return None
    match = re.search(r'(?:^|\n)\s*(?:[rubfRUBF]*)?(?:"""|\'\'\')\s*(.+)', head)
    if not match:
        return None
    summary = redact_text(match.group(1).strip())
    summary = LOCAL_PATH_RE.sub("<local-path>", summary)
    return summary[:220] or None


def _test_index(root: Path) -> dict[str, str]:
    index: dict[str, str] = {}
    tests_dir = root / "agent" / "tests"
    if not tests_dir.is_dir():
        return index
    for path in sorted(tests_dir.rglob("test_*.py")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        index[path.relative_to(root).as_posix()] = text
    return index


def _module_tokens(relative: str) -> list[str]:
    suffix = Path(relative).suffix.lower()
    tokens = [relative]
    if suffix in {".py", ".json", ".jsonl", ".md", ".csv", ".sh"}:
        tokens.append(relative)
    if suffix == ".py":
        without_suffix = relative[:-3]
        module = without_suffix.replace("/", ".")
        if module.endswith(".__init__"):
            module = module[: -len(".__init__")]
        if module:
            tokens.append(module)
        tokens.append(without_suffix)
    return list(dict.fromkeys(token for token in tokens if token))


def _test_evidence(
    relative: str,
    *,
    category: str,
    source_kind: str,
    test_index: Mapping[str, str],
) -> dict[str, Any]:
    if source_kind == "documentation":
        return {
            "has_test": False,
            "test_coverage_level": "not_applicable_documentation",
            "test_references": [],
        }
    if relative in test_index:
        return {
            "has_test": True,
            "test_coverage_level": "is_test_file",
            "test_references": [relative],
        }
    tokens = _module_tokens(relative)
    matches: list[str] = []
    for test_path, text in test_index.items():
        if any(token and token in text for token in tokens):
            matches.append(test_path)
            if len(matches) >= 5:
                break
    if matches:
        return {
            "has_test": True,
            "test_coverage_level": "direct_test_reference",
            "test_references": matches,
        }
    stage_test = STAGE_EVIDENCE.get(category, {}).get("test")
    if stage_test and stage_test in test_index:
        return {
            "has_test": True,
            "test_coverage_level": "stage_test_present",
            "test_references": [stage_test],
        }
    if source_kind in {"config", "sample_data", "generated_report", "internal_plan"}:
        return {
            "has_test": False,
            "test_coverage_level": "not_applicable",
            "test_references": [],
        }
    return {
        "has_test": False,
        "test_coverage_level": "not_found",
        "test_references": [],
    }


def _acceptance_evidence(
    relative: str,
    *,
    category: str,
    root: Path,
    report_text_by_path: Mapping[str, str],
    report_payload_by_path: Mapping[str, Mapping[str, Any]],
    tracked_files: set[str],
) -> dict[str, Any]:
    report_rel = STAGE_EVIDENCE.get(category, {}).get("report")
    if not report_rel:
        return {
            "has_acceptance_evidence": False,
            "acceptance_report": None,
            "direct_reference": False,
            "versioned_in_git": False,
        }
    report_path = root / report_rel
    payload = report_payload_by_path.get(report_rel, {})
    levels = payload.get("acceptance_levels") if isinstance(
        payload.get("acceptance_levels"), Mapping
    ) else {}
    release_ready = payload.get("release_ready")
    if release_ready is None:
        release_ready = levels.get("release_ready")
    tokens = _module_tokens(relative)
    report_text = report_text_by_path.get(report_rel, "")
    direct_reference = any(token and token in report_text for token in tokens)
    ignored = _is_ignored(root, report_rel) if report_path.exists() else False
    return {
        "has_acceptance_evidence": report_path.is_file(),
        "acceptance_report": report_rel,
        "report_status": payload.get("status") if payload else None,
        "report_ok": payload.get("ok") if payload else None,
        "report_release_ready": release_ready,
        "direct_reference": direct_reference,
        "versioned_in_git": report_rel in tracked_files,
        "ignored": ignored,
    }


def _collect_credential_findings(
    root: Path,
    paths: Sequence[str],
) -> tuple[list[dict[str, Any]], int]:
    existing = [root / path for path in paths if (root / path).is_file()]
    findings: list[dict[str, Any]] = []
    for finding in iter_secret_findings(existing):
        try:
            relative = Path(str(finding.get("path") or "")).resolve().relative_to(
                root.resolve()
            ).as_posix()
        except (OSError, ValueError):
            relative = "<external>"
        findings.append({
            "path": relative,
            "line": int(finding.get("line") or 0),
            "kind": str(finding.get("kind") or "unknown"),
            "length": int(finding.get("length") or 0),
        })
    findings.sort(key=lambda item: (item["path"], item["line"], item["kind"]))
    return findings, len(existing)


def _collect_privacy_findings(
    root: Path,
    paths: Sequence[str],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for relative in paths:
        path = root / relative
        if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS and path.name != ".gitignore":
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        matched_local: list[int] = []
        matched_internal: list[int] = []
        for number, line in enumerate(lines, 1):
            if LOCAL_PATH_RE.search(line) and len(matched_local) < 20:
                matched_local.append(number)
            if INTERNAL_LABEL_RE.search(line) and len(matched_internal) < 20:
                matched_internal.append(number)
        if matched_local:
            findings.append({
                "path": relative,
                "kind": "local_absolute_path",
                "lines": matched_local,
                "values_printed": False,
            })
        if matched_internal:
            findings.append({
                "path": relative,
                "kind": "internal_fixture_label",
                "lines": matched_internal,
                "values_printed": False,
            })
    findings.sort(key=lambda item: (item["path"], item["kind"]))
    return findings


def _stage_reports(root: Path) -> tuple[list[str], dict[str, str], dict[str, dict[str, Any]]]:
    report_paths: list[str] = []
    text_by_path: dict[str, str] = {}
    payload_by_path: dict[str, dict[str, Any]] = {}
    for stage in range(14, 20):
        directory = root / "data" / "reports" / f"stage{stage}"
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.json")):
            relative = path.relative_to(root).as_posix()
            report_paths.append(relative)
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                text_by_path[relative] = text
            except OSError:
                text = ""
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = {}
            if isinstance(payload, Mapping):
                payload_by_path[relative] = dict(payload)
    return report_paths, text_by_path, payload_by_path


_OUTPUT_OPTION_RE = re.compile(
    r"--(?:output|output-dir|report|json-output|save|export)(?:[ =]+)$"
)


def _source_reference_occurrences(text: str) -> dict[str, dict[str, Any]]:
    """Return the first occurrence of each static path in a document/report."""
    references: dict[str, dict[str, Any]] = {}
    for match in STATIC_PATH_RE.finditer(text):
        referenced = match.group(1)
        start = match.start(1)
        line = text.count("\n", 0, start) + 1
        line_start = text.rfind("\n", 0, start) + 1
        prefix = text[line_start:start]
        role = "output_target" if _OUTPUT_OPTION_RE.search(prefix) else "required"
        previous = references.get(referenced)
        if previous is None or (previous["reference_role"] == "output_target" and role == "required"):
            references[referenced] = {
                "line": line,
                "reference_role": role,
            }
    return references


def _suggest_existing_path(root: Path, referenced: str) -> str | None:
    candidates: list[str] = []
    if referenced.endswith(".json"):
        candidates.extend([referenced + "l", referenced + ".zip"])
    elif referenced.endswith(".csv"):
        candidates.append(referenced + ".gz")
    for candidate in candidates:
        if (root / candidate).exists():
            return candidate
    return None


def _reference_audit(
    root: Path,
    *,
    report_paths: Sequence[str],
    report_text_by_path: Mapping[str, str],
) -> dict[str, Any]:
    references: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    expected_absent_count = 0
    output_target_count = 0
    for report in report_paths:
        text = report_text_by_path.get(report, "")
        occurrences = _source_reference_occurrences(text)
        for referenced, occurrence in sorted(occurrences.items()):
            exists = (root / referenced).exists()
            row = {
                "source_report": report,
                "reference": referenced,
                "exists": exists,
                "line": occurrence["line"],
                "reference_role": occurrence["reference_role"],
            }
            references.append(row)
            if exists:
                continue
            if row["reference_role"] == "output_target":
                output_target_count += 1
                continue
            alternate = _suggest_existing_path(root, referenced)
            expected_absent = referenced == "data/release_manifest.json"
            expected_absent_count += int(expected_absent)
            if not exists:
                row["suggested_existing_path"] = alternate
                row["expected_absent"] = expected_absent
                row["classification"] = (
                    "expected_absent_release_artifact"
                    if expected_absent
                    else "missing_reference"
                )
                missing.append(row)

    doc_missing: list[dict[str, Any]] = []
    doc_reference_count = 0
    doc_output_target_count = 0
    doc_sources = [
        path.relative_to(root).as_posix()
        for path in sorted((root / "docs").rglob("*.md"))
        if not path.relative_to(root).as_posix().startswith("docs/release/stage20/")
    ] if (root / "docs").is_dir() else []
    for extra in ("README.md", "scripts/README.md"):
        if (root / extra).is_file() and extra not in doc_sources:
            doc_sources.append(extra)
    for source in doc_sources:
        try:
            text = (root / source).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        occurrences = _source_reference_occurrences(text)
        doc_reference_count += len(occurrences)
        for referenced, occurrence in sorted(occurrences.items()):
            if occurrence["reference_role"] == "output_target":
                doc_output_target_count += 1
                continue
            if not (root / referenced).exists():
                doc_missing.append({
                    "source_document": source,
                    "reference": referenced,
                    "exists": False,
                    "line": occurrence["line"],
                    "suggested_existing_path": _suggest_existing_path(
                        root, referenced
                    ),
                })
    return {
        "report_reference_count": len(references),
        "missing_report_reference_count": len(missing),
        "unexpected_missing_report_reference_count": (
            len(missing) - expected_absent_count
        ),
        "expected_absent_report_reference_count": expected_absent_count,
        "output_target_reference_count": output_target_count,
        "missing_report_references": missing,
        "documentation_reference_count": doc_reference_count,
        "documentation_output_target_count": doc_output_target_count,
        "missing_documentation_reference_count": len(doc_missing),
        "missing_documentation_references": doc_missing,
    }


def _stage_evidence_matrix(
    root: Path,
    *,
    tracked_files: set[str],
    status_by_path: Mapping[str, str],
) -> list[dict[str, Any]]:
    matrix: list[dict[str, Any]] = []
    for category, expected in STAGE_EVIDENCE.items():
        row: dict[str, Any] = {
            "stage": category,
            "title": STAGE_META[category]["summary"],
            "expected": {},
        }
        for kind, relative in expected.items():
            if not relative:
                row["expected"][kind] = None
                continue
            path = root / relative
            code, state, _ = _path_state(
                root,
                relative,
                status_by_path=status_by_path,
                tracked_files=tracked_files,
            )
            row["expected"][kind] = {
                "path": relative,
                "exists": path.is_file(),
                "git_state": state,
                "git_status_code": code,
                "versioned_in_git": relative in tracked_files,
            }
        matrix.append(row)
    return matrix


def _documentation_gaps(
    root: Path,
    *,
    stage_matrix: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    docs_readme = root / "docs" / "README.md"
    scripts_readme = root / "scripts" / "README.md"
    docs_text = docs_readme.read_text(encoding="utf-8", errors="replace") if docs_readme.is_file() else ""
    scripts_text = scripts_readme.read_text(encoding="utf-8", errors="replace") if scripts_readme.is_file() else ""
    stage_rows: list[dict[str, Any]] = []
    for row in stage_matrix:
        stage = str(row["stage"])
        number = stage.split()[-1]
        expected = row.get("expected") or {}
        doc = expected.get("doc")
        script = expected.get("script")
        doc_path = doc.get("path") if isinstance(doc, Mapping) else ""
        script_path = script.get("path") if isinstance(script, Mapping) else ""
        doc_indexed = bool(doc_path and doc_path.rsplit("/", 1)[-1] in docs_text)
        script_indexed = bool(script_path and script_path.rsplit("/", 1)[-1] in scripts_text)
        stage_rows.append({
            "stage": stage,
            "dedicated_doc_present": bool(doc_path and (root / doc_path).is_file()),
            "dedicated_doc_indexed": doc_indexed,
            "stage_script_indexed": script_indexed,
            "documentation_gap": not bool(doc_indexed and script_indexed),
            "stage_script": script_path or None,
        })
    stage20_docs_indexed = "STAGE20_BASELINE_AUDIT.md" in docs_text
    stage20_scripts_indexed = "run_stage20_wp0_audit.py" in scripts_text
    return {
        "stages": stage_rows,
        "stage20_wp0_doc_indexed": stage20_docs_indexed,
        "stage20_wp0_script_indexed": stage20_scripts_indexed,
        "gap_count": sum(1 for row in stage_rows if row["documentation_gap"])
        + int(not stage20_docs_indexed)
        + int(not stage20_scripts_indexed),
    }


def _summarize_ignored_assets(
    root: Path,
    *,
    tracked_files: set[str],
) -> dict[str, Any]:
    known_links: list[dict[str, Any]] = []
    for relative in ("models", "matcurvs_repo"):
        path = root / relative
        present = path.exists() or path.is_symlink()
        known_links.append({
            "path": relative,
            "present": present,
            "is_symlink": path.is_symlink(),
            "tracked": relative in tracked_files,
            "ignored": _is_ignored(root, relative) if present else False,
            "content_scanned": False,
            "release_eligible": False,
        })

    report_files: list[Path] = []
    for stage in range(14, 20):
        directory = root / "data" / "reports" / f"stage{stage}"
        if directory.is_dir():
            report_files.extend(path for path in directory.rglob("*") if path.is_file())
    report_dirs = {
        "path": "data/reports/stage14..stage19",
        "file_count": len(report_files),
        "total_bytes": sum(path.stat().st_size for path in report_files),
        "tracked_count": sum(
            1 for path in report_files
            if path.relative_to(root).as_posix() in tracked_files
        ),
        "ignored_by_git": _is_ignored(root, "data/reports/stage14"),
        "note": "验收报告位于被忽略的 data/ 目录，不会随 Git 提交自动传播。",
    }

    def _directory_summary(relative: str, *, recursive: bool = True) -> dict[str, Any]:
        path = root / relative
        if not path.exists():
            return {
                "path": relative,
                "present": False,
                "file_count": 0,
                "total_bytes": 0,
                "ignored": False,
                "content_scanned": False,
            }
        try:
            candidates = path.rglob("*") if recursive else path.iterdir()
            files = [item for item in candidates if item.is_file()]
            total_bytes = sum(item.stat().st_size for item in files)
        except OSError:
            files = []
            total_bytes = 0
        return {
            "path": relative,
            "present": True,
            "file_count": len(files),
            "total_bytes": total_bytes,
            "tracked_file_count": sum(
                1 for item in files
                if item.relative_to(root).as_posix() in tracked_files
            ),
            "ignored": _is_ignored(root, relative),
            "content_scanned": False,
        }

    security_env = root / "data" / "runtime" / "security.env"
    local_config = root / "config.json"
    tracked_model_assets = sorted(
        path for path in tracked_files
        if Path(path).suffix.lower() in MODEL_EXTENSIONS
        or path.startswith(("models/", "data/models/"))
    )
    tracked_raw_data = sorted(
        path for path in tracked_files
        if path.startswith((
            "data/", "outputs/", "training_runs/", "blobs/", "bundle/",
        ))
    )
    tracked_samples = sorted(
        path for path in tracked_files if path.startswith("examples/sample_data/")
    )
    return {
        "external_symlinks": known_links,
        "stage_reports": report_dirs,
        "project_model_data": _directory_summary("data/models"),
        "external_raw_data": _directory_summary("data/external/raw"),
        "ignored_secret_runtime_file": {
            "path": "data/runtime/security.env",
            "present": security_env.is_file(),
            "ignored": _is_ignored(root, "data/runtime/security.env"),
            "read_by_audit": False,
        },
        "ignored_local_config": {
            "path": "config.json",
            "present": local_config.is_file(),
            "ignored": _is_ignored(root, "config.json"),
            "read_by_audit": False,
        },
        "tracked_model_assets": tracked_model_assets,
        "tracked_model_asset_count": len(tracked_model_assets),
        "tracked_raw_data_paths": tracked_raw_data,
        "tracked_raw_data_path_count": len(tracked_raw_data),
        "tracked_sample_data_paths": tracked_samples,
        "tracked_sample_data_path_count": len(tracked_samples),
    }


def _record(
    root: Path,
    relative: str,
    *,
    status_code: str,
    git_status: str,
    tracked_files: set[str],
    credential_findings: Sequence[Mapping[str, Any]],
    privacy_findings: Sequence[Mapping[str, Any]],
    test_index: Mapping[str, str],
    report_text_by_path: Mapping[str, str],
    report_payload_by_path: Mapping[str, Mapping[str, Any]],
    is_generated_output: bool = False,
) -> dict[str, Any]:
    path = root / relative
    classification = _classify_path(relative)
    category = classification["stage_category"]
    profile = _asset_profile(root, relative)
    source_kind = _source_kind(relative, category)
    tracked = relative in tracked_files
    exists = path.is_file()
    if is_generated_output:
        size_bytes = None
        sha256 = None
        hash_note = "omitted_for_wp1_generated_output"
    elif exists:
        size_bytes = path.stat().st_size
        sha256 = _sha256_file(path)
        hash_note = "sha256_of_current_file"
    else:
        size_bytes = None
        sha256 = None
        hash_note = "file_missing"
    credential_rows = [
        {
            "line": row["line"],
            "kind": row["kind"],
            "length": row["length"],
        }
        for row in credential_findings
        if row.get("path") == relative
    ]
    privacy_rows = [
        {
            "kind": row["kind"],
            "lines": row["lines"],
            "values_printed": False,
        }
        for row in privacy_findings
        if row.get("path") == relative
    ]
    tests = _test_evidence(
        relative,
        category=category,
        source_kind=source_kind,
        test_index=test_index,
    )
    acceptance = _acceptance_evidence(
        relative,
        category=category,
        root=root,
        report_text_by_path=report_text_by_path,
        report_payload_by_path=report_payload_by_path,
        tracked_files=tracked_files,
    )
    module_summary = _module_summary(root, relative)
    existing_functional_edit = bool(
        tracked
        and status_code != "??"
        and source_kind in {"source", "config"}
    )
    if existing_functional_edit:
        impact_scope = "modifies_existing_runtime_or_config"
    elif source_kind in {"source", "test"}:
        impact_scope = "adds_new_code_pending_integration"
    elif source_kind == "config":
        impact_scope = "adds_new_configuration"
    elif source_kind == "documentation":
        impact_scope = "documentation_only"
    elif source_kind in {"sample_data", "data"}:
        impact_scope = "data_or_sample_asset"
    elif source_kind in {"generated_report", "internal_plan"}:
        impact_scope = "audit_or_internal_artifact"
    else:
        impact_scope = "other"

    credential_present = bool(credential_rows)
    local_path_present = any(
        row["kind"] == "local_absolute_path" for row in privacy_rows
    )
    binary_model_or_data = bool(
        profile["is_binary"] and (profile["is_model_asset"] or profile["is_data_asset"])
    )
    requires_review = bool(
        classification["requires_manual_review"]
        or credential_present
        or bool(privacy_rows)
        or binary_model_or_data
        or (
            source_kind in {"source", "test"}
            and not tests["has_test"]
            and category not in {"Other"}
        )
    )
    if credential_present:
        recommendation = "block_until_credential_review"
    elif category == "Other":
        recommendation = "hold_out_until_review"
    elif binary_model_or_data:
        recommendation = "exclude_binary_from_git"
    else:
        recommendation = "include_in_reviewed_candidate"

    return {
        "path": relative,
        "git_status_code": status_code,
        "git_status": git_status,
        "tracked_in_git": tracked,
        "exists": exists,
        "size_bytes": size_bytes,
        "sha256": sha256,
        "hash_note": hash_note,
        "stage_category": category,
        "subcategory": classification["subcategory"],
        "change_purpose": classification["change_purpose"],
        "classification_basis": classification["classification_basis"],
        "module_summary": module_summary,
        "proposed_group": classification["proposed_group"],
        "source_kind": source_kind,
        "impact_scope": impact_scope,
        "affects_existing_functionality": existing_functional_edit,
        "has_test": tests["has_test"],
        "test_coverage_level": tests["test_coverage_level"],
        "test_references": tests["test_references"],
        "acceptance_evidence": acceptance,
        "asset_profile": profile,
        "sensitive_scan": {
            "contains_sensitive_config": credential_present,
            "credential_findings": credential_rows,
            "contains_local_path_reference": local_path_present,
            "privacy_findings": privacy_rows,
            "values_printed": False,
        },
        "requires_manual_review": requires_review,
        "release_candidate_recommendation": recommendation,
        "self_referential_digest_omitted": is_generated_output,
    }


def _proposed_group_summary(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["proposed_group"])].append(record)
    category_order = {category: index for index, category in enumerate(CATEGORIES)}
    result: list[dict[str, Any]] = []
    for group, group_records in sorted(
        grouped.items(),
        key=lambda item: min(
            category_order.get(str(record["stage_category"]), 99)
            for record in item[1]
        ),
    ):
        categories = Counter(str(record["stage_category"]) for record in group_records)
        result.append({
            "group": group,
            "record_count": len(group_records),
            "stage_categories": dict(sorted(categories.items())),
            "tracked_modified_count": sum(
                1 for record in group_records
                if record["git_status"] == "modified_unstaged"
            ),
            "untracked_count": sum(
                1 for record in group_records
                if record["git_status"] == "untracked"
            ),
            "manual_review_required_count": sum(
                1 for record in group_records if record["requires_manual_review"]
            ),
            "recommended_action": (
                "hold_out_until_manual_review"
                if group == "internal_review_only"
                else "review_as_one_stage_boundary"
            ),
            "representative_paths": [
                str(record["path"])
                for record in sorted(group_records, key=lambda item: str(item["path"]))[:8]
            ],
        })
    return result


def _md_code(value: Any) -> str:
    return f"`{value}`" if value is not None else "-"


def _evidence_cell(value: Any) -> str:
    if not isinstance(value, Mapping) or not value.get("exists"):
        return "否"
    state = str(value.get("git_state") or "unknown")
    return f"是（`{state}`）"


def _render_markdown(inventory: Mapping[str, Any]) -> str:
    summary = inventory["summary"]
    git = inventory["git"]
    checks = inventory["special_checks"]
    ignored = inventory["ignored_local_assets"]
    refs = inventory["reference_audit"]
    docs = inventory["documentation_audit"]
    lines = [
        "# Stage 20 WP1：Git 变更归属与版本管理审计",
        "",
        f"生成时间：`{inventory['generated_at']}`。本报告只读审计当前工作树，不执行暂存、提交、推送、合并、删除或正式发布清单创建。",
        "",
        "## 结论",
        "",
        f"- 审计时工作树：{git['status_entry_count']} 项（修改 {git['unstaged_entry_count']}、未跟踪 {git['untracked_entry_count']}、已暂存 {git['staged_entry_count']}、冲突 {git['conflict_entry_count']}）。",
        f"- 纳入清单：{summary['inventory_record_count']} 项，其中 {summary['generated_output_record_count']} 项是本轮将要生成的 WP1 报告。",
        f"- 当前 HEAD：`{git['head']}`；工作树干净：`{str(git['working_tree_clean']).lower()}`；`diff --check` 通过：`{str(git['diff_check_clean']).lower()}`。",
        f"- 敏感扫描：{checks['credential_scan']['finding_count']} 个凭据型命中；本地绝对路径/内部标签命中见下文，均未输出具体值。",
        "- `release_ready` 保持 `false`。WP1 完成只表示变更边界可审查，不代表正式发布通过。",
        "",
        "## 变更分类",
        "",
        "| 分类 | 文件数 | 阶段范围 | 主要内容 |",
        "| --- | ---: | --- | --- |",
    ]
    category_counts = summary["stage_category_counts"]
    for category in CATEGORIES:
        meta = STAGE_META[category]
        lines.append(
            f"| {category} | {category_counts.get(category, 0)} | {meta['origin']} | {meta['summary']} |"
        )
    lines.extend([
        "",
        "逐文件归属、分类依据、测试、验收证据、SHA-256 和敏感标记见 `stage20_git_change_inventory.json`。",
        "",
        "## 关键检查",
        "",
        "### 未纳入版本控制的重要代码",
        "",
        f"清单中有 {checks['important_code_not_versioned']['count']} 个未跟踪的运行或测试代码文件。它们不能因为“文件存在”就视为已发布；需要随对应阶段边界一起审查后提交。",
        "",
    ])
    important_examples = checks["important_code_not_versioned"]["examples"]
    if important_examples:
        for path in important_examples:
            lines.append(f"- `{path}`")
        lines.append("")

    lines.extend([
        "### 验收报告引用完整性",
        "",
        f"扫描 Stage 14–19 报告中的 {refs['report_reference_count']} 个静态文件引用，物理缺失 {refs['missing_report_reference_count']} 个；其中非预期缺失 {refs['unexpected_missing_report_reference_count']} 个，按当前发布状态预期不存在 {refs['expected_absent_report_reference_count']} 个。",
        "",
    ])
    missing_refs = refs["missing_report_references"]
    if missing_refs:
        lines.extend([
            "| 来源报告 | 缺失引用 | 可能存在的实际文件 |",
            "| --- | --- | --- |",
        ])
        for row in missing_refs:
            alternate = row.get("suggested_existing_path") or "-"
            status_note = (
                "预期缺失（正式发布尚未创建）"
                if row.get("expected_absent")
                else "缺失"
            )
            lines.append(
                f"| `{row['source_report']}` | `{row['reference']}` | `{alternate}` | {status_note} |"
            )
        lines.append("")
    else:
        lines.extend(["未发现缺失引用。", ""])

    missing_doc_refs = refs["missing_documentation_references"]
    lines.extend([
        "### 文档引用完整性",
        "",
        f"扫描文档中的 {refs['documentation_reference_count']} 个静态文件引用（已排除 {refs['documentation_output_target_count']} 个命令输出目标），发现 {refs['missing_documentation_reference_count']} 个非输出引用不存在。",
        "",
    ])
    if missing_doc_refs:
        lines.extend([
            "| 来源文档 | 缺失引用 | 可能存在的实际文件 | 行号 |",
            "| --- | --- | --- | ---: |",
        ])
        for row in missing_doc_refs:
            alternate = row.get("suggested_existing_path") or "-"
            lines.append(
                f"| `{row['source_document']}` | `{row['reference']}` | `{alternate}` | {row['line']} |"
            )
        lines.append("")
    else:
        lines.extend(["未发现缺失引用。", ""])

    lines.extend([
        "### 报告与测试资产版本状态",
        "",
        f"Stage 14–19 验收目录现有 {ignored['stage_reports']['file_count']} 个文件，但在 Git 中跟踪的数量为 {ignored['stage_reports']['tracked_count']}。这些报告位于被 `.gitignore` 忽略的 `data/` 下，重新克隆后不会自动得到。",
        "",
        "| 阶段 | 运行入口 | 测试 | 验收报告 |",
        "| --- | --- | --- | --- |",
    ])
    for row in inventory["stage_evidence_matrix"]:
        expected = row["expected"]
        lines.append(
            "| {stage} | {script} | {test} | {report} |".format(
                stage=row["stage"],
                script=_evidence_cell(expected.get("script")),
                test=_evidence_cell(expected.get("test")),
                report=_evidence_cell(expected.get("report")),
            )
        )
    lines.extend([
        "",
        "### 模型、数据与敏感配置",
        "",
        f"- Git 已跟踪模型权重（扩展名或 `models/`）：{ignored['tracked_model_asset_count']} 个。",
        f"- Git 已跟踪 `data/`、`outputs/`、`training_runs/` 等运行数据路径：{ignored['tracked_raw_data_path_count']} 个。",
        f"- 工作树变更中的二进制模型/数据文件：{checks['binary_asset_scan']['count']} 个。",
        f"- 凭据扫描命中：{checks['credential_scan']['finding_count']} 个；具体值未输出。",
        f"- 本地绝对路径引用：{checks['privacy_reference_scan']['local_absolute_path_file_count']} 个文件；内部临时标签：{checks['privacy_reference_scan']['internal_fixture_label_file_count']} 个文件。",
        f"- 外部本地模型目录 `models` 为符号链接：`{str(next((item['is_symlink'] for item in ignored['external_symlinks'] if item['path'] == 'models'), False)).lower()}`；未递归读取外部模型内容。",
        "",
    ])
    privacy_findings = checks["privacy_reference_scan"]["findings"]
    if privacy_findings:
        lines.extend([
            "| 文件 | 类型 | 行号 |",
            "| --- | --- | --- |",
        ])
        for item in privacy_findings:
            for finding in item["findings"]:
                kind = (
                    "本地绝对路径"
                    if finding["kind"] == "local_absolute_path"
                    else "内部演示标签"
                )
                line_text = ", ".join(str(line) for line in finding["lines"])
                lines.append(f"| `{item['path']}` | {kind} | {line_text} |")
        lines.append("")

    lines.extend([
        "### 文档与实现索引",
        "",
        f"发现 {docs['gap_count']} 项文档/脚本索引缺口。",
        "",
        "| 阶段/对象 | 独立说明文档 | 文档索引 | 脚本索引 |",
        "| --- | --- | --- | --- |",
    ])
    for row in docs["stages"]:
        if row["dedicated_doc_present"] or not row["dedicated_doc_indexed"] or not row["stage_script_indexed"]:
            lines.append(
                f"| {row['stage']} | {'是' if row['dedicated_doc_present'] else '否'} | "
                f"{'是' if row['dedicated_doc_indexed'] else '否'} | "
                f"{'是' if row['stage_script_indexed'] else '否'} |"
            )
    lines.append(
        f"| Stage 20 WP0 | 是 | {'是' if docs['stage20_wp0_doc_indexed'] else '否'} | "
        f"{'是' if docs['stage20_wp0_script_indexed'] else '否'} |"
    )
    lines.extend([
        "",
        "## 建议的审查分组（未执行提交）",
        "",
        "| 分组 | 数量 | 人工复核项 | 建议动作 |",
        "| --- | ---: | ---: | --- |",
    ])
    for group in inventory["proposed_commit_groups"]:
        lines.append(
            f"| `{group['group']}` | {group['record_count']} | "
            f"{group['manual_review_required_count']} | `{group['recommended_action']}` |"
        )
    lines.extend([
        "",
        "`internal_review_only` 包含内部计划和临时检查脚本，不随阶段提交自动带入。其余分组也应先核对本报告列出的缺口，再逐组暂存和审查。",
        "",
        "## 边界",
        "",
        "- 未执行 `git add`、`commit`、`push`、`merge`、`reset`、`checkout` 或 `clean`。",
        "- 未删除任何未跟踪文件。",
        "- 未修改 Stage 8–19 历史报告、生产模型、数据库或 MatCurvs Train/Validation/Holdout。",
        "- 未创建正式 Release Manifest。",
        "- 本轮只生成 WP1 审计实现、专项测试和本目录下的两份报告；完成后应暂停等待人工确认。",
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


def run_stage20_wp1_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run WP1 and write the change audit and complete inventory."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20GitChangeAuditError("project_root_missing")
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / DEFAULT_OUTPUT_DIR_REL
    )
    output_names = [AUDIT_MARKDOWN_NAME, INVENTORY_NAME]
    existing_outputs = [output / name for name in output_names if (output / name).exists()]
    if existing_outputs and not overwrite:
        raise Stage20GitChangeAuditError(
            "stage20_wp1_output_exists:"
            + ",".join(path.name for path in existing_outputs)
        )

    generated_at = _utc_now()
    git_snapshot, tracked_files = _git_snapshot(root)
    if not git_snapshot["available"]:
        raise Stage20GitChangeAuditError("git_snapshot_unavailable")
    status_entries = _parse_porcelain_z(
        _run_git_bytes(
            root,
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
        )[1]
    )
    status_by_path = {entry["path"]: entry["status"] for entry in status_entries}
    status_paths = [entry["path"] for entry in status_entries]

    credential_findings, secret_input_count = _collect_credential_findings(
        root, status_paths
    )
    privacy_findings = _collect_privacy_findings(root, status_paths)
    test_index = _test_index(root)
    report_paths, report_text_by_path, report_payload_by_path = _stage_reports(root)

    output_rel_paths = [
        _output_label(root, output / AUDIT_MARKDOWN_NAME),
        _output_label(root, output / INVENTORY_NAME),
    ]
    inventory_paths = list(status_paths)
    for relative in output_rel_paths:
        if relative not in status_by_path and relative not in inventory_paths:
            inventory_paths.append(relative)
    inventory_paths = sorted(set(inventory_paths))

    records = [
        _record(
            root,
            relative,
            status_code=status_by_path.get(relative, "??"),
            git_status=(
                "generated_by_wp1"
                if relative in output_rel_paths
                else _git_state(status_by_path.get(relative, "??"))
            ),
            tracked_files=tracked_files,
            credential_findings=credential_findings,
            privacy_findings=privacy_findings,
            test_index=test_index,
            report_text_by_path=report_text_by_path,
            report_payload_by_path=report_payload_by_path,
            is_generated_output=relative in output_rel_paths,
        )
        for relative in inventory_paths
    ]

    stage_counts = Counter(str(record["stage_category"]) for record in records)
    source_counts = Counter(str(record["source_kind"]) for record in records)
    binary_records = [
        record["path"] for record in records
        if record["asset_profile"]["is_binary"]
        and (
            record["asset_profile"]["is_model_asset"]
            or record["asset_profile"]["is_data_asset"]
        )
    ]
    important_code = [
        record["path"] for record in records
        if record["source_kind"] in {"source", "test"}
        and not record["tracked_in_git"]
        and record["path"] not in output_rel_paths
    ]
    generated_records = [
        record["path"] for record in records
        if record["source_kind"] == "generated_report"
    ]
    test_missing = [
        record["path"] for record in records
        if record["source_kind"] in {"source", "test"}
        and record["stage_category"] != "Other"
        and not record["has_test"]
    ]
    stage_evidence_matrix = _stage_evidence_matrix(
        root, tracked_files=tracked_files, status_by_path=status_by_path
    )
    reference_audit = _reference_audit(
        root,
        report_paths=report_paths,
        report_text_by_path=report_text_by_path,
    )
    documentation_audit = _documentation_gaps(
        root, stage_matrix=stage_evidence_matrix
    )
    ignored_assets = _summarize_ignored_assets(root, tracked_files=tracked_files)
    proposed_groups = _proposed_group_summary(records)

    local_path_files = sorted({
        row["path"] for row in privacy_findings
        if row["kind"] == "local_absolute_path"
    })
    internal_label_files = sorted({
        row["path"] for row in privacy_findings
        if row["kind"] == "internal_fixture_label"
    })
    privacy_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in privacy_findings:
        privacy_by_file[str(row["path"])].append(row)

    summary = {
        "inventory_record_count": len(records),
        "status_entry_count_at_scan": len(status_entries),
        "generated_output_record_count": sum(
            1 for record in records if record["self_referential_digest_omitted"]
        ),
        "tracked_modified_count": sum(
            1 for record in records if record["git_status"] == "modified_unstaged"
        ),
        "untracked_count": sum(
            1 for record in records if record["git_status"] == "untracked"
        ),
        "generated_by_wp1_count": sum(
            1 for record in records if record["git_status"] == "generated_by_wp1"
        ),
        "stage_category_counts": {
            category: stage_counts.get(category, 0) for category in CATEGORIES
        },
        "source_kind_counts": dict(sorted(source_counts.items())),
        "manual_review_required_count": sum(
            1 for record in records if record["requires_manual_review"]
        ),
        "existing_files_modified_by_audit": 0,
        "generated_files": output_rel_paths,
    }
    special_checks = {
        "important_code_not_versioned": {
            "status": "findings",
            "count": len(important_code),
            "examples": important_code[:20],
            "note": "未跟踪代码需要与所属 Stage 一起审查，不代表应自动提交全部文件。",
        },
        "binary_asset_scan": {
            "status": "clean" if not binary_records else "findings",
            "count": len(binary_records),
            "paths": binary_records,
        },
        "credential_scan": {
            "status": "clean" if not credential_findings else "findings",
            "input_file_count": secret_input_count,
            "finding_count": len(credential_findings),
            "findings": credential_findings,
            "values_printed": False,
        },
        "privacy_reference_scan": {
            "status": "clean" if not privacy_findings else "findings",
            "local_absolute_path_file_count": len(local_path_files),
            "internal_fixture_label_file_count": len(internal_label_files),
            "local_absolute_path_files": local_path_files,
            "internal_fixture_label_files": internal_label_files,
            "findings": [
                {
                    "path": path,
                    "findings": rows,
                }
                for path, rows in sorted(privacy_by_file.items())
            ],
            "values_printed": False,
        },
        "generated_file_separation": {
            "status": "review_required" if generated_records else "clean",
            "count": len(generated_records),
            "paths": generated_records,
        },
        "test_coverage": {
            "runtime_or_test_without_recognized_test_count": len(test_missing),
            "paths": test_missing,
        },
        "tracked_asset_boundary": {
            "tracked_model_asset_count": ignored_assets["tracked_model_asset_count"],
            "tracked_raw_data_path_count": ignored_assets["tracked_raw_data_path_count"],
            "status": (
                "clean"
                if ignored_assets["tracked_model_asset_count"] == 0
                and ignored_assets["tracked_raw_data_path_count"] == 0
                else "findings"
            ),
        },
    }
    inventory = {
        "schema_version": INVENTORY_SCHEMA,
        "generated_at": generated_at,
        "status": "wp1_audit_complete",
        "ok": True,
        "wp1_completed": True,
        "release_ready": False,
        "audit_scope": "stage20_wp1_read_only_git_change_inventory",
        "manual_approval_required_before_continue": True,
        "git": git_snapshot,
        "summary": summary,
        "special_checks": special_checks,
        "stage_evidence_matrix": stage_evidence_matrix,
        "reference_audit": reference_audit,
        "documentation_audit": documentation_audit,
        "ignored_local_assets": ignored_assets,
        "proposed_commit_groups": proposed_groups,
        "boundaries": {
            "git_commit_or_push_performed": False,
            "git_stage_or_merge_performed": False,
            "untracked_files_deleted": False,
            "historical_reports_modified": False,
            "production_models_or_services_modified": False,
            "matcurvs_splits_modified": False,
            "formal_release_manifest_created": False,
            "existing_files_modified": False,
        },
        "files": records,
    }
    summary_payload = {
        "schema_version": AUDIT_SCHEMA,
        "generated_at": generated_at,
        "status": inventory["status"],
        "ok": True,
        "wp1_completed": True,
        "release_ready": False,
        "git": git_snapshot,
        "summary": summary,
        "special_checks": special_checks,
        "reference_audit": {
            "report_reference_count": reference_audit["report_reference_count"],
            "missing_report_reference_count": reference_audit[
                "missing_report_reference_count"
            ],
            "unexpected_missing_report_reference_count": reference_audit[
                "unexpected_missing_report_reference_count"
            ],
            "expected_absent_report_reference_count": reference_audit[
                "expected_absent_report_reference_count"
            ],
            "missing_documentation_reference_count": reference_audit[
                "missing_documentation_reference_count"
            ],
        },
        "documentation_gap_count": documentation_audit["gap_count"],
        "proposed_commit_groups": proposed_groups,
        "ignored_local_assets": ignored_assets,
        "boundaries": inventory["boundaries"],
        "outputs": {
            "audit_markdown": output_rel_paths[0],
            "change_inventory": output_rel_paths[1],
        },
    }

    _write_text(output / INVENTORY_NAME, _serialize_json(inventory))
    _write_text(output / AUDIT_MARKDOWN_NAME, _render_markdown(inventory))
    return summary_payload


__all__ = [
    "AUDIT_MARKDOWN_NAME",
    "AUDIT_SCHEMA",
    "CATEGORIES",
    "DEFAULT_OUTPUT_DIR_REL",
    "INVENTORY_NAME",
    "INVENTORY_SCHEMA",
    "Stage20GitChangeAuditError",
    "run_stage20_wp1_audit",
]
