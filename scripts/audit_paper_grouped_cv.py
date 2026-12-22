#!/usr/bin/env python3
"""Audit paper-grouped cross-validation and hold-set disjointness.

##20261219 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
这不是重新训练模型，而是对真实数据清单做可重复的泄漏审计：

* 从 manifest 读取 panel / paper / 实际 CV group 标识；
* 重新执行 GroupKFold，逐折检查 group 与 canonical paper 是否跨 train/test；
* 对照 locked hold90，报告 panel 与 paper 交集；
* 与逐行随机 KFold 对照，明确区分“论文分组”与“图片级/随机行级”切分；
* 对训练脚本做静态核验，确认它到底使用哪些字段建立 group。

真正决定是否通过的是数据清单上的 train/test 论文交集，而不是脚本里是否
出现了 ``GroupKFold`` 字样。前者为零、后者分组粒度也正确，才记为
``paper_grouped_cv_clean``。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, KFold


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HOLD_FILE = Path(
    "/root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1/leakage_clean_hold.txt"
)
DEFAULT_MANIFESTS = (
    ROOT / "data/model_datasets/evidence_fusion_v3/train_candidates.json",
    ROOT / "data/model_datasets/l1_instance_v3_overlap_ignore/train_manifest.json",
    ROOT / "data/model_datasets/l1_instance_v3_overlap_ignore/val_manifest.json",
)
DEFAULT_TRAINERS = (
    ROOT / "scripts/train_evidence_fusion_ranker.py",
    ROOT / "scripts/train_baseline_instance_router.py",
    ROOT / "scripts/train_deployable_instance_router.py",
    ROOT / "scripts/train_panel_router.py",
    ROOT / "scripts/train_candidate_router.py",
    ROOT / "scripts/train_l1_foreground.py",
    ROOT / "scripts/train_l1_instance.py",
    ROOT / "scripts/audit_l2_training_readiness.py",
)

_L1_PANEL_RE = re.compile(r"^([0-9a-fA-F]{64})_(\d+)$")
_PAPER_HASH_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """原子写入 JSON，避免中断时留下不可解析的半文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _display_path(path: Path) -> str:
    """工作区内路径用相对路径展示，外部数据保留绝对路径。"""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _infer_l1_paper_id(panel_id: str) -> str | None:
    """只从标准 L1 ``64位论文SHA_面板号`` 中推导论文标识。

    不把所有 ``foo_1`` 都当成论文分组：普通图片名也可能以数字结尾，
    那样会把图片级分组误报成论文分组。非 L1 数据必须显式提供
    ``paper_id`` 字段。
    """
    match = _L1_PANEL_RE.fullmatch(str(panel_id or "").strip())
    return match.group(1) if match else None


def _normalize_record(
    row: dict[str, Any],
    *,
    group_field: str,
) -> dict[str, Any]:
    """把一条 manifest 记录归一成 panel、paper、group 三层身份。"""
    panel_id = str(
        row.get("image_id")
        or row.get("panel_id")
        or row.get("id")
        or ""
    ).strip()
    if not panel_id:
        source_image = row.get("source_image") or row.get("image_path")
        if source_image:
            panel_id = Path(str(source_image)).stem
    explicit_paper = str(row.get("paper_id") or "").strip() or None
    inferred_paper = _infer_l1_paper_id(panel_id)

    if explicit_paper:
        canonical_paper = (
            inferred_paper
            if explicit_paper == panel_id
            else explicit_paper
        )
        paper_source = (
            "inferred_l1_paper_hash_from_image_level_paper_id"
            if explicit_paper == panel_id and inferred_paper
            else "explicit_paper_id"
        )
    else:
        canonical_paper = inferred_paper
        paper_source = (
            "inferred_l1_paper_hash" if inferred_paper else "missing"
        )

    if group_field == "paper_id":
        group_id = explicit_paper or canonical_paper or ""
        group_source = (
            "explicit_paper_id"
            if explicit_paper
            else ("inferred_l1_paper_hash" if canonical_paper else "missing")
        )
    else:
        group_id = str(row.get(group_field) or "").strip()
        group_source = "explicit_group_field" if group_id else "missing"

    return {
        "panel_id": panel_id or None,
        "paper_id": canonical_paper,
        "paper_id_source": paper_source,
        "group_id": group_id or None,
        "group_id_source": group_source,
        "declared_paper_is_panel_id": bool(
            explicit_paper and panel_id and explicit_paper == panel_id
        ),
    }


def _rows_from_payload(payload: Any) -> tuple[list[Any], str | None]:
    """兼容 manifest、评测结果列表和 JSONL 风格 payload。"""
    if isinstance(payload, list):
        return payload, None
    if isinstance(payload, dict):
        split = payload.get("split")
        for key in ("panels", "results", "records", "rows", "samples"):
            value = payload.get(key)
            if isinstance(value, list):
                return value, str(split) if split is not None else None
        if isinstance(payload.get("image_ids"), list):
            return payload["image_ids"], str(split) if split is not None else None
    raise ValueError("manifest 缺少 panels/results/records/rows 列表")


def _load_manifest_rows(path: Path) -> tuple[list[Any], str | None]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return _rows_from_payload(payload)


def _safe_fraction(numerator: int, denominator: int) -> float:
    return round(float(numerator) / max(1, int(denominator)), 6)


def _group_distribution(group_ids: list[str]) -> dict[str, int]:
    """按论文包含的 panel 数汇总，例如 {"1": 48, "2": 15}。"""
    sizes = Counter(group_ids)
    by_size = Counter(sizes.values())
    return {
        str(size): int(count)
        for size, count in sorted(by_size.items())
    }


def _fold_overlap_report(
    normalized: list[dict[str, Any]],
    *,
    folds: int,
) -> dict[str, Any]:
    """执行 GroupKFold，并同时检查 group 与 canonical paper 的交集。"""
    groups = np.asarray([row["group_id"] for row in normalized])
    paper_ids = np.asarray([row["paper_id"] for row in normalized])
    unique_groups = len(set(groups.tolist()))
    if len(normalized) < 2 or unique_groups < 2:
        return {
            "available": False,
            "reason": "need_at_least_two_panels_and_two_groups",
            "folds_requested": int(folds),
            "folds": 0,
            "max_group_train_test_overlap": None,
            "max_paper_train_test_overlap": None,
            "leaked_test_panels": None,
            "fold_reports": [],
        }

    effective_folds = min(max(2, int(folds)), unique_groups)
    splitter = GroupKFold(n_splits=effective_folds)
    fold_reports: list[dict[str, Any]] = []
    max_group_overlap = 0
    max_paper_overlap = 0
    max_leaked_panels = 0
    for fold_index, (train_indices, test_indices) in enumerate(
        splitter.split(np.zeros(len(normalized)), groups=groups),
        1,
    ):
        train_groups = set(groups[train_indices].tolist())
        test_groups = set(groups[test_indices].tolist())
        train_papers = set(paper_ids[train_indices].tolist())
        test_papers = set(paper_ids[test_indices].tolist())
        group_overlap = sorted(train_groups & test_groups)
        paper_overlap = sorted(train_papers & test_papers)
        leaked_test_panels = [
            normalized[int(index)]["panel_id"]
            for index in test_indices
            if normalized[int(index)]["paper_id"] in train_papers
        ]
        max_group_overlap = max(max_group_overlap, len(group_overlap))
        max_paper_overlap = max(max_paper_overlap, len(paper_overlap))
        max_leaked_panels = max(
            max_leaked_panels,
            len(leaked_test_panels),
        )
        fold_reports.append({
            "fold": fold_index,
            "train_panels": int(len(train_indices)),
            "test_panels": int(len(test_indices)),
            "train_papers": int(len(train_papers)),
            "test_papers": int(len(test_papers)),
            "group_overlap_count": len(group_overlap),
            "paper_overlap_count": len(paper_overlap),
            "paper_overlap_sample": paper_overlap[:10],
            "leaked_test_panel_count": len(leaked_test_panels),
        })

    return {
        "available": True,
        "method": "GroupKFold by declared CV group",
        "folds_requested": int(folds),
        "folds": effective_folds,
        "n_groups": unique_groups,
        "max_group_train_test_overlap": max_group_overlap,
        "max_paper_train_test_overlap": max_paper_overlap,
        "leaked_test_panels": max_leaked_panels,
        "fold_reports": fold_reports,
    }


def _random_row_cv_control(
    normalized: list[dict[str, Any]],
    *,
    folds: int,
) -> dict[str, Any]:
    """用随机行级 KFold 作反事实对照，量化错误切分会造成的论文泄漏。"""
    paper_ids = np.asarray([row["paper_id"] for row in normalized])
    if len(normalized) < 2:
        return {"available": False}
    effective_folds = min(max(2, int(folds)), len(normalized))
    splitter = KFold(
        n_splits=effective_folds,
        shuffle=True,
        random_state=42,
    )
    max_overlap = 0
    max_leaked = 0
    for train_indices, test_indices in splitter.split(np.zeros(len(normalized))):
        train_papers = set(paper_ids[train_indices].tolist())
        test_papers = set(paper_ids[test_indices].tolist())
        overlap = train_papers & test_papers
        max_overlap = max(max_overlap, len(overlap))
        max_leaked = max(
            max_leaked,
            sum(
                normalized[int(index)]["paper_id"] in train_papers
                for index in test_indices
            ),
        )
    return {
        "available": True,
        "method": "shuffled_row_KFold_control",
        "folds": effective_folds,
        "max_paper_train_test_overlap": max_overlap,
        "max_leaked_test_panels": max_leaked,
        "would_leak_same_paper": max_overlap > 0,
    }


def _load_hold_source(path: Path) -> dict[str, Any]:
    """读取纯文本 hold 列表或 JSON manifest，并抽出 panel/paper 标识。"""
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    raw_rows: list[Any]
    if stripped.startswith(("[", "{")):
        raw_rows, split = _rows_from_payload(json.loads(text))
    else:
        raw_rows = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]
        split = "hold"

    panel_ids: set[str] = set()
    paper_ids: set[str] = set()
    unresolved: set[str] = set()
    for raw in raw_rows:
        if isinstance(raw, str):
            value = raw.strip()
            if not value:
                continue
            if _PAPER_HASH_RE.fullmatch(value):
                paper_ids.add(value)
                unresolved.add(value)
                continue
            row = _normalize_record(
                {"image_id": value},
                group_field="paper_id",
            )
        elif isinstance(raw, dict):
            row = _normalize_record(raw, group_field="paper_id")
        else:
            unresolved.add(str(raw))
            continue
        if row["panel_id"]:
            panel_ids.add(str(row["panel_id"]))
        if row["paper_id"]:
            paper_ids.add(str(row["paper_id"]))
        else:
            unresolved.add(str(row["panel_id"] or raw))

    return {
        "path": _display_path(path),
        "split": split,
        "panel_ids": sorted(panel_ids),
        "paper_ids": sorted(paper_ids),
        "unresolved_ids": sorted(unresolved),
    }


def _audit_hold_overlap(
    normalized: list[dict[str, Any]],
    manifest_split: str | None,
    hold_sources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """对照 locked hold，training/validation 必须与 hold 论文完全不相交。"""
    manifest_panels = {
        str(row["panel_id"])
        for row in normalized
        if row.get("panel_id")
    }
    manifest_papers = {
        str(row["paper_id"])
        for row in normalized
        if row.get("paper_id")
    }
    split = str(manifest_split or "").strip().lower()
    intentional_hold_manifest = split in {"hold", "hold90", "locked_hold"}

    checks: list[dict[str, Any]] = []
    for source in hold_sources:
        panel_overlap = sorted(manifest_panels & set(source["panel_ids"]))
        paper_overlap = sorted(manifest_papers & set(source["paper_ids"]))
        unresolved = list(source.get("unresolved_ids") or [])
        if intentional_hold_manifest:
            passed = True
            note = "manifest 本身是 hold split；与 hold 重合属于预期"
        else:
            passed = not panel_overlap and not paper_overlap and not unresolved
            note = ""
        checks.append({
            "hold_source": source["path"],
            "intentional_hold_manifest": intentional_hold_manifest,
            "hold_panels": len(source["panel_ids"]),
            "hold_papers": len(source["paper_ids"]),
            "unresolved_hold_ids": unresolved[:20],
            "panel_overlap_count": len(panel_overlap),
            "panel_overlap_sample": panel_overlap[:10],
            "paper_overlap_count": len(paper_overlap),
            "paper_overlap_sample": paper_overlap[:10],
            "passed": passed,
            "note": note,
        })
    return checks


def audit_manifest(
    path: Path,
    *,
    folds: int = 5,
    group_field: str = "paper_id",
    hold_sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """审计一个真实 manifest，返回可机读的论文分组 CV 证据。"""
    raw_rows, manifest_split = _load_manifest_rows(path)
    normalized: list[dict[str, Any]] = []
    for raw in raw_rows:
        if isinstance(raw, dict):
            normalized.append(
                _normalize_record(raw, group_field=group_field)
            )
        elif isinstance(raw, str):
            normalized.append(
                _normalize_record(
                    {"image_id": raw},
                    group_field=group_field,
                )
            )

    panel_counts = Counter(
        str(row["panel_id"])
        for row in normalized
        if row.get("panel_id")
    )
    missing_panels = sum(not row.get("panel_id") for row in normalized)
    missing_papers = sum(not row.get("paper_id") for row in normalized)
    missing_groups = sum(not row.get("group_id") for row in normalized)
    duplicate_panels = sorted(
        panel for panel, count in panel_counts.items() if count > 1
    )

    valid_groups = [
        str(row["group_id"])
        for row in normalized
        if row.get("group_id")
    ]
    valid_papers = [
        str(row["paper_id"])
        for row in normalized
        if row.get("paper_id")
    ]
    group_sizes = _group_distribution(valid_groups)

    if (
        valid_groups
        and len(valid_groups) == len(normalized)
        and all(
            row.get("group_id") == row.get("panel_id")
            for row in normalized
        )
    ):
        group_granularity = "image"
    elif (
        valid_groups
        and len(valid_groups) == len(normalized)
        and all(
            row.get("group_id") == row.get("paper_id")
            for row in normalized
        )
        and len(set(valid_groups)) < len(valid_groups)
    ):
        group_granularity = "paper"
    elif (
        valid_groups
        and len(valid_groups) == len(normalized)
        and all(
            row.get("group_id") == row.get("paper_id")
            for row in normalized
        )
    ):
        # 一图一论文时 group 数量等于 panel 数量；字段语义仍明确是 paper_id。
        group_granularity = "paper"
    else:
        group_granularity = "mixed_or_unknown"

    identity_fields_valid = bool(
        normalized
        and not missing_panels
        and not missing_papers
        and not missing_groups
        and not duplicate_panels
    )
    metadata_ok = bool(
        identity_fields_valid
        and group_granularity == "paper"
    )

    # 即使 manifest 显式把 group 设成 image_id，也要继续重放 GroupKFold，
    # 这样才能量化“分组字段错了”造成的同一论文泄漏，而不是只看字段名。
    if identity_fields_valid:
        cv_report = _fold_overlap_report(normalized, folds=folds)
        random_control = _random_row_cv_control(normalized, folds=folds)
    else:
        cv_report = {
            "available": False,
            "reason": "invalid_panel_paper_or_group_metadata",
        }
        random_control = {"available": False}

    group_overlap = cv_report.get("max_group_train_test_overlap")
    paper_overlap = cv_report.get("max_paper_train_test_overlap")
    cv_clean = bool(
        metadata_ok
        and cv_report.get("available")
        and group_overlap == 0
        and paper_overlap == 0
    )

    hold_checks = _audit_hold_overlap(
        normalized,
        manifest_split,
        hold_sources or [],
    )
    hold_verified = bool(hold_checks)
    hold_clean = (
        all(check["passed"] for check in hold_checks)
        if hold_verified
        else None
    )
    passed = bool(metadata_ok and cv_clean and hold_clean is True)

    if not metadata_ok:
        if group_granularity == "image" and paper_overlap and paper_overlap > 0:
            classification = "image_level_grouping_with_paper_leakage"
        elif group_granularity == "image" or any(
            row.get("declared_paper_is_panel_id") for row in normalized
        ):
            classification = "image_level_grouping_not_paper_grouped"
        else:
            classification = "invalid_paper_group_metadata"
    elif paper_overlap and paper_overlap > 0:
        classification = "paper_leakage_detected"
    elif group_overlap and group_overlap > 0:
        classification = "group_leakage_detected"
    elif cv_clean:
        classification = "paper_grouped_cv_clean"
    else:
        classification = "cv_not_available"

    issues: list[str] = []
    if missing_panels:
        issues.append(f"missing_panel_ids={missing_panels}")
    if missing_papers:
        issues.append(f"missing_paper_ids={missing_papers}")
    if missing_groups:
        issues.append(f"missing_group_ids={missing_groups}")
    if duplicate_panels:
        issues.append(f"duplicate_panel_ids={len(duplicate_panels)}")
    if group_granularity != "paper":
        issues.append(f"group_granularity={group_granularity}")
    if cv_report.get("available") and paper_overlap:
        issues.append(f"train_test_paper_overlap={paper_overlap}")
    if cv_report.get("available") and group_overlap:
        issues.append(f"train_test_group_overlap={group_overlap}")
    for check in hold_checks:
        if not check["passed"]:
            issues.append(
                f"hold_overlap:{check['hold_source']}:"
                f"panels={check['panel_overlap_count']}:"
                f"papers={check['paper_overlap_count']}"
            )
    if not hold_verified:
        issues.append("locked_hold_not_checked")

    return {
        "path": _display_path(path),
        "split": manifest_split,
        "classification": classification,
        "passed": passed,
        "group_field": group_field,
        "panels": len(normalized),
        "papers": len(set(valid_papers)),
        "groups": len(set(valid_groups)),
        "unique_panel_ids": len(panel_counts),
        "group_granularity": group_granularity,
        "group_size_distribution": group_sizes,
        "missing_panel_ids": missing_panels,
        "missing_paper_ids": missing_papers,
        "missing_group_ids": missing_groups,
        "duplicate_panel_ids": duplicate_panels[:20],
        "cv": cv_report,
        "random_row_cv_control": random_control,
        "hold_checks": hold_checks,
        "hold_verified": hold_verified,
        "hold_clean": hold_clean,
        "issues": issues,
    }


def _call_name(node: ast.Call) -> str:
    function = node.func
    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        return function.attr
    return ""


def audit_trainer_definition(path: Path) -> dict[str, Any]:
    """静态核验训练脚本的切分策略，防止只凭注释声称“按论文分组”。"""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    group_kfold_calls: list[int] = []
    random_split_calls: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name == "GroupKFold":
            group_kfold_calls.append(int(node.lineno))
        elif name in {
            "KFold",
            "StratifiedKFold",
            "ShuffleSplit",
            "train_test_split",
        }:
            random_split_calls.append((name, int(node.lineno)))

    compact = " ".join(source.split())
    if group_kfold_calls:
        if re.search(r'\["paper_id"\]|\.get\("paper_id"', compact):
            strategy = "explicit_paper_id_group"
            classification = "paper_grouped_cv"
        elif re.search(r'\.rsplit\("_", 1\)\[0\]', compact):
            strategy = "l1_panel_prefix_group"
            classification = "paper_grouped_cv"
        else:
            strategy = "group_source_not_paper_specific"
            classification = "unverified_grouped_cv"
    elif "_split_records" in compact or "_paper_split" in compact:
        strategy = "deterministic_paper_level_train_val_hold"
        classification = "deterministic_paper_split"
    elif random_split_calls:
        strategy = "random_row_or_sample_split"
        classification = "unsupported_random_split"
    else:
        strategy = "not_detected"
        classification = "not_detected"

    accepted = classification in {
        "paper_grouped_cv",
        "deterministic_paper_split",
    }
    return {
        "path": _display_path(path),
        "classification": classification,
        "strategy": strategy,
        "passed": accepted,
        "group_kfold_calls": sorted(group_kfold_calls),
        "random_or_row_split_calls": [
            {"name": name, "line": line}
            for name, line in sorted(random_split_calls)
        ],
    }


def _manifest_pair_disjointness(
    manifests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """额外检查 train/val 清单之间是否共享论文。"""
    rows_by_path: dict[str, list[dict[str, Any]]] = {}
    for manifest in manifests:
        path = manifest["path"]
        raw_rows, _ = _load_manifest_rows(ROOT / path if not Path(path).is_absolute() else Path(path))
        rows_by_path[path] = [
            _normalize_record(row, group_field=manifest["group_field"])
            for row in raw_rows
            if isinstance(row, dict)
        ]

    checks: list[dict[str, Any]] = []
    for left_index, left in enumerate(manifests):
        for right in manifests[left_index + 1:]:
            left_split = str(left.get("split") or "").lower()
            right_split = str(right.get("split") or "").lower()
            if {left_split, right_split} != {"train", "val"}:
                continue
            left_papers = {
                row["paper_id"]
                for row in rows_by_path[left["path"]]
                if row.get("paper_id")
            }
            right_papers = {
                row["paper_id"]
                for row in rows_by_path[right["path"]]
                if row.get("paper_id")
            }
            overlap = sorted(left_papers & right_papers)
            checks.append({
                "left": left["path"],
                "right": right["path"],
                "paper_overlap_count": len(overlap),
                "paper_overlap_sample": overlap[:10],
                "passed": not overlap,
            })
    return checks


def build_report(
    manifests: list[Path],
    trainers: list[Path],
    hold_paths: list[Path],
    *,
    folds: int = 5,
    group_field: str = "paper_id",
) -> dict[str, Any]:
    """汇总全部 manifest、训练脚本与 hold 对照结果。"""
    hold_sources = [_load_hold_source(path) for path in hold_paths]
    manifest_reports = [
        audit_manifest(
            path,
            folds=folds,
            group_field=group_field,
            hold_sources=hold_sources,
        )
        for path in manifests
    ]
    trainer_reports = [
        audit_trainer_definition(path)
        for path in trainers
    ]
    pair_checks = _manifest_pair_disjointness(manifest_reports)
    pair_clean = all(item["passed"] for item in pair_checks)
    all_manifests_clean = all(item["passed"] for item in manifest_reports)
    all_trainers_supported = all(item["passed"] for item in trainer_reports)
    passed = bool(
        manifest_reports
        and all_manifests_clean
        and all_trainers_supported
        and pair_clean
    )
    return {
        "schema_version": "paper-grouped-cv-audit/v1",
        "group_field": group_field,
        "folds_requested": int(folds),
        "hold_sources": [
            {
                "path": source["path"],
                "panels": len(source["panel_ids"]),
                "papers": len(source["paper_ids"]),
                "unresolved_ids": len(source["unresolved_ids"]),
            }
            for source in hold_sources
        ],
        "manifests": manifest_reports,
        "manifest_pair_disjointness": pair_checks,
        "trainers": trainer_reports,
        "summary": {
            "passed": passed,
            "manifest_count": len(manifest_reports),
            "manifest_passed": sum(item["passed"] for item in manifest_reports),
            "hold_sources_checked": len(hold_sources),
            "manifests_with_hold_verified": sum(
                item["hold_verified"] for item in manifest_reports
            ),
            "trainer_count": len(trainer_reports),
            "trainer_paper_grouped_cv": sum(
                item["classification"] == "paper_grouped_cv"
                for item in trainer_reports
            ),
            "trainer_deterministic_paper_split": sum(
                item["classification"] == "deterministic_paper_split"
                for item in trainer_reports
            ),
            "trainer_passed": sum(item["passed"] for item in trainer_reports),
            "train_val_pair_checks": len(pair_checks),
            "train_val_pair_passed": sum(
                item["passed"] for item in pair_checks
            ),
        },
    }


def _compact_summary(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "summary": report["summary"],
        "manifests": [
            {
                "path": item["path"],
                "split": item["split"],
                "classification": item["classification"],
                "panels": item["panels"],
                "papers": item["papers"],
                "groups": item["groups"],
                "group_granularity": item["group_granularity"],
                "cv_paper_overlap": (
                    (item.get("cv") or {}).get(
                        "max_paper_train_test_overlap"
                    )
                ),
                "hold_verified": item["hold_verified"],
                "hold_clean": item["hold_clean"],
                "passed": item["passed"],
            }
            for item in report["manifests"]
        ],
        "trainers": [
            {
                "path": item["path"],
                "classification": item["classification"],
                "strategy": item["strategy"],
                "passed": item["passed"],
            }
            for item in report["trainers"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        help="待审计 manifest，可重复；不传则审计项目当前标准数据集。",
    )
    parser.add_argument(
        "--trainer",
        action="append",
        type=Path,
        help="待静态核验的训练脚本，可重复；不传则审计标准训练脚本。",
    )
    parser.add_argument(
        "--hold",
        action="append",
        type=Path,
        help="locked hold 列表（txt）或 manifest（json），可重复。",
    )
    parser.add_argument(
        "--group-field",
        default="paper_id",
        help="manifest 中实际用于 CV 分组的字段，默认 paper_id。",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    manifests = args.manifest or [
        path for path in DEFAULT_MANIFESTS if path.is_file()
    ]
    trainers = args.trainer or [
        path for path in DEFAULT_TRAINERS if path.is_file()
    ]
    hold_paths = args.hold or (
        [DEFAULT_HOLD_FILE] if DEFAULT_HOLD_FILE.is_file() else []
    )
    if not manifests:
        parser.error("没有找到可审计的 manifest")

    report = build_report(
        manifests,
        trainers,
        hold_paths,
        folds=args.folds,
        group_field=args.group_field,
    )
    if args.output:
        _atomic_json(args.output, report)
        print(json.dumps(_compact_summary(report), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
