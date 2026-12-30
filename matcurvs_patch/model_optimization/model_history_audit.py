"""Read-only WP10.0 audit for historical model, training, and data evidence.

This module only inspects files already present in the project.  It does not
train models, load model weights, run inference, start services, modify data,
or perform Git write operations.
"""
from __future__ import annotations

import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Iterable, Mapping, Sequence


AUDIT_SCHEMA = "mat-ai/wp10.0-model-history-audit/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/wp10.0-artifact-manifest/v1"
STAGE = "WP10.0"

REPORT_FILENAMES = (
    "WP10_0_MODEL_HISTORY_AUDIT.md",
    "WP10_0_TRAINING_CONFIG_AUDIT.md",
    "WP10_0_DATA_LINEAGE_AUDIT.md",
    "WP10_0_OPTIMIZATION_PRIORITY.md",
)

TRAINING_SCRIPTS = (
    "scripts/train_l1_foreground.py",
    "scripts/train_l1_embedding.py",
    "scripts/train_instance_aux.py",
    "scripts/train_curve_count.py",
    "scripts/train_connection_scorer.py",
    "scripts/train_bandgap.py",
)

EVIDENCE_PATHS = (
    "configs/model_optimization/foreground_candidate_v1.json",
    "configs/model_optimization/foreground_candidate_v2_official_iou.json",
    "configs/model_optimization/foreground_candidate_v3_synth2000.json",
    "configs/model_optimization/foreground_promotion_v1.json",
    "configs/model_optimization/embedding_candidate_v2.json",
    "configs/model_optimization/embedding_promotion_v1.json",
    "configs/model_optimization/tracking_candidate_v1.json",
    "configs/model_optimization/tracking_promotion_v1.json",
    "configs/model_optimization/curve_count_candidate_v1.json",
    "configs/model_optimization/curve_count_promotion_v1.json",
    "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json",
    "data/governance/matcurvs_l1_stage4_v1/split_manifest.json",
    "data/governance/matcurvs_l1_stage4_v1/holdout_lock.json",
    "data/governance/matcurvs_l1_stage4_v1/duplicate_report.json",
    "data/synthetic/governance_charts_12k/dataset_manifest.json",
    "data/reports/stage10/task_coverage.json",
    "data/reports/stage10/stage10_material_model_acceptance.json",
    "data/reports/stage12/bandgap_data_audit.json",
    "data/model_optimization_pilot/model_experiments.jsonl",
    "data/model_optimization_pilot/foreground_baseline_holdout_v1.json",
    "data/model_optimization_pilot/foreground_candidate_holdout_v1.json",
    "data/model_optimization_pilot/foreground_candidate_holdout_v2_official_iou.json",
    "data/model_optimization_pilot/foreground_candidate_holdout_v3_synth2000.json",
    "data/model_optimization_pilot/embedding_baseline_holdout_v1.json",
    "data/model_optimization_pilot/embedding_candidate_v2_holdout.json",
    "data/model_optimization_pilot/tracking_production_baseline_holdout_v1.json",
    "data/model_optimization_pilot/tracking_candidate_v1_holdout.json",
    "data/model_optimization_pilot/curve_count_deterministic_baseline_holdout_v1.json",
    "data/model_optimization_pilot/curve_count_candidate_v1_holdout.json",
    "data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json",
    "data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json",
    "deploy/model_assets.manifest.json",
    "docs/MODEL_OPTIMIZATION_STAGE4_CN.md",
    "docs/audit/wp8_batch_acceptance_20261229T094147Z/wp8_4_mlip_acceptance.json",
)

EVALUATION_SPECS = (
    {
        "key": "foreground_baseline",
        "path": "data/model_optimization_pilot/foreground_baseline_holdout_v1.json",
        "task": "foreground",
        "candidate": False,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "foreground_candidate_v1",
        "path": "data/model_optimization_pilot/foreground_candidate_holdout_v1.json",
        "task": "foreground",
        "candidate": True,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "foreground_candidate_v2",
        "path": "data/model_optimization_pilot/foreground_candidate_holdout_v2_official_iou.json",
        "task": "foreground",
        "candidate": True,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "foreground_candidate_v3",
        "path": "data/model_optimization_pilot/foreground_candidate_holdout_v3_synth2000.json",
        "task": "foreground",
        "candidate": True,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "embedding_baseline",
        "path": "data/model_optimization_pilot/embedding_baseline_holdout_v1.json",
        "task": "embedding_centerline",
        "candidate": False,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "embedding_candidate_v2",
        "path": "data/model_optimization_pilot/embedding_candidate_v2_holdout.json",
        "task": "embedding_centerline",
        "candidate": True,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "tracking_baseline",
        "path": "data/model_optimization_pilot/tracking_production_baseline_holdout_v1.json",
        "task": "curve_tracking",
        "candidate": False,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "tracking_candidate_v1",
        "path": "data/model_optimization_pilot/tracking_candidate_v1_holdout.json",
        "task": "curve_tracking",
        "candidate": True,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "curve_count_baseline",
        "path": "data/model_optimization_pilot/curve_count_deterministic_baseline_holdout_v1.json",
        "task": "curve_count",
        "candidate": False,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "curve_count_candidate_v1",
        "path": "data/model_optimization_pilot/curve_count_candidate_v1_holdout.json",
        "task": "curve_count",
        "candidate": True,
        "validity": "historical_stage4_locked_holdout",
    },
    {
        "key": "axis_baseline",
        "path": "data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json",
        "task": "axis_calibration",
        "candidate": False,
        "validity": "diagnostic_only_after_coordinate_debugging",
    },
    {
        "key": "evidence_fusion_availability",
        "path": "data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json",
        "task": "evidence_fusion",
        "candidate": False,
        "validity": "not_available_governance_binding_missing",
    },
)


class ModelHistoryAuditError(RuntimeError):
    """Raised when the read-only audit cannot produce trustworthy evidence."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _stable_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_json_or_none(path: Path) -> Any | None:
    if not path.is_file():
        return None
    try:
        return _read_json(path)
    except (OSError, json.JSONDecodeError):
        return None


def _relative(path: Path, root: Path) -> str:
    # Keep the configured path visible when a project entry is a symlink.
    # For example, models/axisLine.pt must not be rewritten to an external
    # target just because the symlink resolves outside the project.
    absolute = path.absolute()
    root_absolute = root.absolute()
    try:
        return absolute.relative_to(root_absolute).as_posix()
    except ValueError:
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return f"<external>/{path.name}"


def _sanitize_path_string(value: str, root: Path) -> str:
    root_absolute = root.absolute().as_posix()
    normalized = value
    if root_absolute in normalized:
        normalized = normalized.replace(root_absolute + "/", "")
        normalized = normalized.replace(root_absolute, "<project_root>")
    absolute_local_path = re.compile(
        r"(?<![A-Za-z0-9_./:-])/(?:root|home|tmp|mnt|media|opt|srv|var|data|workspace)"
        r"(?:/[A-Za-z0-9_.@{}+=,-]+)+"
    )
    normalized = absolute_local_path.sub(
        lambda match: f"<external>/{Path(match.group(0)).name}",
        normalized,
    )
    if (
        normalized.startswith("/")
        and not re.search(r"\s", normalized)
        and normalized != "/"
    ):
        return f"<external>/{Path(normalized).name}"
    return normalized


def _sanitize_absolute_paths(value: Any, root: Path) -> Any:
    if isinstance(value, str):
        return _sanitize_path_string(value, root)
    if isinstance(value, list):
        return [_sanitize_absolute_paths(item, root) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_absolute_paths(item, root) for item in value]
    if isinstance(value, dict):
        return {
            _sanitize_absolute_paths(key, root): _sanitize_absolute_paths(item, root)
            for key, item in value.items()
        }
    return value


def _file_ref(path: Path, root: Path, *, compute_hash: bool = True) -> dict[str, Any]:
    return {
        "path": _relative(path, root),
        "exists": path.is_file(),
        "bytes": path.stat().st_size if path.is_file() else None,
        "sha256": sha256_file(path) if compute_hash and path.is_file() else None,
    }


def _configured_path_status(path: Path, root: Path) -> dict[str, Any]:
    symlink_ancestors: list[str] = []
    try:
        relative_parts = path.absolute().relative_to(root.absolute()).parts
    except ValueError:
        relative_parts = ()
    current = root
    for part in relative_parts[:-1]:
        current = current / part
        if current.is_symlink():
            symlink_ancestors.append(_relative(current, root))
    symlink_target = None
    if path.is_symlink():
        try:
            symlink_target = _relative(path.resolve(strict=False), root)
        except OSError:
            symlink_target = "<unresolved>"
    return {
        "path": _relative(path, root),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "is_symlink": path.is_symlink(),
        "symlink_target": symlink_target,
        "symlink_ancestors": symlink_ancestors,
    }


def _run_git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return completed.stdout.strip()


def audit_git_state(root: Path) -> dict[str, Any]:
    porcelain = _run_git(root, "status", "--porcelain=v1", "--untracked-files=all")
    lines = [line for line in porcelain.splitlines() if line]
    untracked = [line for line in lines if line.startswith("??")]
    tracked = [line for line in lines if not line.startswith("??")]
    staged = [line for line in tracked if len(line) >= 2 and line[0] != " "]
    unstaged = [line for line in tracked if len(line) >= 2 and line[1] != " "]
    top_level = Counter(
        (line[3:].strip().strip('"').split("/", 1)[0] or "<root>")
        for line in lines
    )
    return {
        "head": _run_git(root, "rev-parse", "HEAD") or None,
        "branch": _run_git(root, "rev-parse", "--abbrev-ref", "HEAD") or None,
        "status_line_count": len(lines),
        "staged_count": len(staged),
        "unstaged_count": len(unstaged),
        "untracked_count": len(untracked),
        "modified_paths_by_top_level": dict(sorted(top_level.items())),
        "git_read_only": True,
        "git_write_operations_performed": False,
    }


def _argparse_defaults(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return {}
    defaults: dict[str, Any] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "add_argument":
            continue
        flag: str | None = None
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                flag = arg.value
                break
        if flag is None:
            continue
        default_node = next((kw.value for kw in node.keywords if kw.arg == "default"), None)
        if default_node is None:
            defaults[flag] = {"declared_default": None, "required": any(kw.arg == "required" and isinstance(kw.value, ast.Constant) and bool(kw.value.value) for kw in node.keywords)}
            continue
        try:
            value = ast.literal_eval(default_node)
        except (ValueError, TypeError):
            value = ast.unparse(default_node)
        defaults[flag] = {"declared_default": value}
    return defaults


def _line_refs(path: Path, needles: Iterable[str]) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    refs: list[dict[str, Any]] = []
    for needle in needles:
        for number, line in enumerate(lines, start=1):
            if needle in line:
                refs.append({"line": number, "needle": needle, "text": line.strip()})
                break
    return refs


def _copy_sanitized_command(root: Path, command: str) -> str:
    if not command:
        return ""
    try:
        tokens = shlex.split(command)
    except ValueError:
        return "<unparseable-command>"
    sanitized: list[str] = []
    for token in tokens:
        if token.startswith("/") and token.endswith(("python", "python3")):
            sanitized.append("<python>")
            continue
        candidate = Path(token)
        if candidate.is_absolute():
            try:
                token = candidate.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                token = f"<external>/{candidate.name}"
        sanitized.append(token)
    return shlex.join(sanitized)


def _command_flags(command: str) -> dict[str, Any]:
    if not command:
        return {}
    try:
        tokens = shlex.split(command)
    except ValueError:
        return {}
    result: dict[str, Any] = {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("-") and token.endswith((".py", ".pyw")):
            result.setdefault("__script__", token)
        if token.startswith("--"):
            key = token[2:]
            if "=" in key:
                key, value = key.split("=", 1)
                result[key] = value
            elif index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
                result[key] = tokens[index + 1]
                index += 1
            else:
                result[key] = True
        index += 1
    return result


def _numeric_text(value: str) -> int | float | str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return value
    return int(numeric) if numeric.is_integer() and abs(numeric) < 1e12 else numeric


def summarize_metrics_csv(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return None
    if not rows:
        return {"rows": 0, "columns": [], "best": {}, "minimum": {}}
    columns = list(rows[0].keys())
    numeric: dict[str, list[float]] = {name: [] for name in columns}
    for row in rows:
        for name in columns:
            try:
                numeric[name].append(float(row.get(name, "")))
            except (TypeError, ValueError):
                continue
    best: dict[str, float] = {}
    minimum: dict[str, float] = {}
    for name, values in numeric.items():
        if not values:
            continue
        lower = name.lower()
        if any(token in lower for token in ("iou", "f1", "lr05", "purity", "coverage")):
            best[name] = max(values)
        if "loss" in lower:
            minimum[name] = min(values)
    last = {key: _numeric_text(value) for key, value in rows[-1].items()}
    return {
        "rows": len(rows),
        "columns": columns,
        "best": best,
        "minimum": minimum,
        "last_row": last,
    }


def _is_weight_file(path: Path) -> bool:
    name = path.name.lower()
    if path.suffix.lower() not in {".pt", ".pth", ".ckpt", ".pkl", ".model"}:
        return False
    return any(token in name for token in ("best", "last", "model", "checkpoint"))


def _looks_like_model_metadata(path: Path) -> bool:
    return path.name in {
        "curve_count_model.json",
        "connection_scorer.json",
        "evidence_fusion_ranker_v3.json",
    }


def inventory_legacy_training_runs(root: Path) -> dict[str, Any]:
    directory = root / "training_runs"
    runs = sorted(path for path in directory.iterdir() if path.is_dir()) if directory.is_dir() else []
    records: list[dict[str, Any]] = []
    for run in runs:
        manifest = _read_json_or_none(run / "run_manifest.json")
        manifest = manifest if isinstance(manifest, dict) else None
        weights = sorted(
            path for path in run.iterdir()
            if path.is_file() and (_is_weight_file(path) or _looks_like_model_metadata(path))
        )
        records.append({
            "run": run.name,
            "path": _relative(run, root),
            "has_run_manifest": manifest is not None,
            "has_metrics": (run / "metrics.csv").is_file(),
            "has_progress": (run / "progress.json").is_file(),
            "has_split": (run / "split.json").is_file(),
            "weight_or_model_file_count": len(weights),
            "weight_or_model_files": [path.name for path in weights],
            "manifest_run": manifest.get("run") if manifest else None,
            "manifest_purpose": manifest.get("purpose") if manifest else None,
            "manifest_decision": manifest.get("decision") if manifest else None,
            "initial_checkpoint": manifest.get("initial_checkpoint") if manifest else None,
            "metrics_summary": summarize_metrics_csv(run / "metrics.csv"),
        })
    counts = {
        "run_directories": len(records),
        "with_run_manifest": sum(item["has_run_manifest"] for item in records),
        "with_metrics_csv": sum(item["has_metrics"] for item in records),
        "with_progress_json": sum(item["has_progress"] for item in records),
        "with_split_json": sum(item["has_split"] for item in records),
        "with_weight_or_model_file": sum(item["weight_or_model_file_count"] > 0 for item in records),
    }
    return {
        "root": "training_runs",
        "counts": counts,
        "run_manifest_presence_fraction": (
            counts["with_run_manifest"] / counts["run_directories"]
            if counts["run_directories"] else 0.0
        ),
        "full_reconstructability": "not_asserted_from_run_manifest_presence_alone",
        "runs": records,
        "finding": (
            "Most early runs have metrics or weights but no complete standalone "
            "training config; they cannot be fully reconstructed from the run "
            "directory alone."
        ),
    }


def _snapshot_summary(path: Path, root: Path) -> dict[str, Any] | None:
    payload = _read_json_or_none(path)
    if not isinstance(payload, dict):
        return None
    declared = str(payload.get("snapshot_digest") or "")
    core = dict(payload)
    core.pop("snapshot_digest", None)
    actual = _stable_sha256(core)
    return {
        "path": _relative(path, root),
        "snapshot_digest": declared or None,
        "snapshot_digest_recomputed": actual,
        "snapshot_digest_matches": bool(declared and declared == actual),
        "dataset_id": payload.get("dataset_id"),
        "dataset_version": payload.get("dataset_version"),
        "dataset_digest": payload.get("dataset_digest"),
        "sample_manifest_sha256": payload.get("sample_manifest_sha256"),
        "included_sample_counts_by_split": payload.get("included_sample_counts_by_split"),
        "included_curve_counts_by_split": payload.get("included_curve_counts_by_split"),
        "excluded_count": payload.get("excluded_count"),
        "exclusion_reason_counts": payload.get("exclusion_reason_counts"),
        "selected_samples": payload.get("selected_samples"),
        "selection_policy": payload.get("selection_policy"),
        "selection_seed": payload.get("selection_seed"),
    }


def inventory_pilot_candidate_runs(root: Path) -> dict[str, Any]:
    base = root / "data" / "model_optimization_pilot"
    candidates: list[dict[str, Any]] = []
    if base.is_dir():
        for run_dir in sorted(path for path in base.iterdir() if path.is_dir()):
            training_run_path = run_dir / "training_run.json"
            if not training_run_path.is_file():
                continue
            training_run = _read_json_or_none(training_run_path)
            training_run = training_run if isinstance(training_run, dict) else {}
            command = str(training_run.get("command") or training_run.get("training_command") or "")
            flags = _command_flags(command)
            dataset_snapshot_path = run_dir / "dataset_usage_snapshot.json"
            synthetic_snapshot_path = run_dir / "synthetic_usage_snapshot.json"
            primary_files = sorted(
                path for path in run_dir.iterdir()
                if path.is_file() and (_is_weight_file(path) or _looks_like_model_metadata(path))
            )
            model_files = [
                {
                    "path": _relative(path, root),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in primary_files
                if path.name in {
                    "mask2foremer_l1_q12_d3_h256_best.pt",
                    "embedding_best.pt",
                    "curve_count_model.json",
                    "connection_scorer.json",
                }
            ]
            candidates.append({
                "run": run_dir.name,
                "path": _relative(run_dir, root),
                "schema_version": training_run.get("schema_version"),
                "model_id": training_run.get("model_id"),
                "created_at": training_run.get("created_at"),
                "training_script": training_run.get("training_script") or (flags.get("__script__") if isinstance(flags, dict) else None),
                "command": _copy_sanitized_command(root, command) or None,
                "command_flags": flags,
                "config_file_embedded": isinstance(training_run.get("config"), dict),
                "config_path": training_run.get("config_path"),
                "training_config_embedded": isinstance(training_run.get("training_config"), dict),
                "dataset_usage_snapshot": _snapshot_summary(dataset_snapshot_path, root),
                "synthetic_usage_snapshot": _snapshot_summary(synthetic_snapshot_path, root),
                "metrics_summary": summarize_metrics_csv(run_dir / "metrics.csv"),
                "model_files": model_files,
                "has_validation_report": (run_dir / "validation_report.json").is_file(),
                "has_experiment_record": (run_dir / "experiment_record.json").is_file(),
            })
    return {
        "root": "data/model_optimization_pilot",
        "candidate_run_count": len(candidates),
        "runs": candidates,
    }


def inventory_optimization_configs(root: Path) -> dict[str, Any]:
    base = root / "configs" / "model_optimization"
    records: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.json")) if base.is_dir() else []:
        payload = _read_json_or_none(path)
        if not isinstance(payload, dict):
            records.append({"path": _relative(path, root), "valid_json": False})
            continue
        schema = str(payload.get("schema_version") or "")
        kind = "promotion" if "promotion-policy" in schema else "training"
        record: dict[str, Any] = {
            "path": _relative(path, root),
            "sha256": sha256_file(path),
            "valid_json": True,
            "kind": kind,
            "schema_version": schema,
            "task": payload.get("task"),
            "model_id": payload.get("model_id"),
        }
        if kind == "training":
            dataset = payload.get("dataset") if isinstance(payload.get("dataset"), dict) else {}
            training = payload.get("training") if isinstance(payload.get("training"), dict) else {}
            record.update({
                "architecture": payload.get("architecture"),
                "initialization": payload.get("initialization"),
                "dataset": dataset,
                "training": training,
                "loss": payload.get("loss"),
                "selection": payload.get("selection"),
                "evaluation": payload.get("evaluation"),
                "explicit_fields": sorted(payload.keys()),
            })
        else:
            record.update({
                "description": payload.get("description"),
                "required_conditions": payload.get("required_conditions"),
                "required_settings": payload.get("required_settings"),
                "primary_metrics": payload.get("primary_metrics"),
                "guard_metrics": payload.get("guard_metrics"),
                "subset_guards": payload.get("subset_guards"),
                "performance": payload.get("performance"),
            })
        records.append(record)
    return {
        "root": "configs/model_optimization",
        "config_count": len(records),
        "training_config_count": sum(item.get("kind") == "training" for item in records),
        "promotion_policy_count": sum(item.get("kind") == "promotion" for item in records),
        "configs": records,
    }


def _extract_source_facts(project_root: Path) -> dict[str, Any]:
    scripts: dict[str, Any] = {}
    for relative in TRAINING_SCRIPTS:
        path = project_root / relative
        scripts[relative] = {
            **_file_ref(path, project_root),
            "argparse_defaults": _argparse_defaults(path),
        }
    foreground_path = project_root / "scripts/train_l1_foreground.py"
    embedding_path = project_root / "scripts/train_l1_embedding.py"
    tracking_path = project_root / "scripts/train_connection_scorer.py"
    count_path = project_root / "scripts/train_curve_count.py"
    bandgap_path = project_root / "scripts/train_bandgap.py"
    bandgap_service = project_root / "model_services/bandgap.py"

    bandgap_config: Any = None
    if bandgap_service.is_file():
        try:
            tree = ast.parse(bandgap_service.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == "BANDGAP_TRAINING_CONFIG":
                            bandgap_config = ast.literal_eval(node.value)
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    if node.target.id == "BANDGAP_TRAINING_CONFIG" and node.value is not None:
                        bandgap_config = ast.literal_eval(node.value)
        except (OSError, SyntaxError, ValueError):
            bandgap_config = None

    return {
        "scripts": scripts,
        "foreground": {
            "architecture_lines": _line_refs(
                foreground_path,
                ("Mask2FormerStyleModel(", "encoder_name=", "hidden_dim=", "n_queries=", "dec_layers="),
            ),
            "optimizer_lines": _line_refs(
                foreground_path,
                ("torch.optim.AdamW(", "weight_decay=0.05", "LambdaLR", "clip_grad_norm_"),
            ),
            "loss_lines": _line_refs(
                foreground_path,
                ("def _loss(", "F.binary_cross_entropy", "dice_loss", "iou_loss", "official_iou"),
            ),
            "augmentation_lines": _line_refs(
                foreground_path,
                ("def _augment_color(", "def _augment_geometry(", "cv2.flip", "cv2.getRotationMatrix2D"),
            ),
            "inference_postprocess_lines": _line_refs(
                foreground_path,
                ("def _predict_probability(", "def evaluate(", "def _separate_foreground(", "KMeans("),
            ),
        },
        "embedding": {
            "optimizer_lines": _line_refs(
                embedding_path,
                ("torch.optim.AdamW(", "weight_decay=0.05", "clip_grad_norm_"),
            ),
            "loss_lines": _line_refs(
                embedding_path,
                ("def discriminative_embedding_loss(", "def train_loss(", "centerline_loss("),
            ),
            "augmentation_lines": _line_refs(
                embedding_path,
                ("def _augment_targets(", "cv2.flip", "cv2.getRotationMatrix2D"),
            ),
            "inference_postprocess_lines": _line_refs(
                embedding_path,
                ("def _selection_tuple(", "def evaluate_validation_lr05(", "KMeans("),
            ),
        },
        "tracking": {
            "script": _file_ref(tracking_path, project_root),
            "training_helper": _file_ref(
                project_root / "matcurvs_patch/model_optimization/tracking_training.py",
                project_root,
            ),
        },
        "curve_count": {
            "script": _file_ref(count_path, project_root),
            "training_helper": _file_ref(
                project_root / "matcurvs_patch/model_optimization/curve_count_training.py",
                project_root,
            ),
        },
        "bandgap": {
            "script": _file_ref(bandgap_path, project_root),
            "service": _file_ref(bandgap_service, project_root),
            "training_config": bandgap_config,
            "training_config_lines": _line_refs(
                bandgap_service,
                ("BANDGAP_TRAINING_CONFIG", "RandomForestRegressor(", "model.fit(", "def _bandgap_feature_matrix("),
            ),
            "feature_service": _file_ref(project_root / "agent/featurize.py", project_root),
        },
    }


def audit_training_config_findings(
    configs: dict[str, Any],
    source_facts: dict[str, Any],
    candidate_runs: dict[str, Any],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    config_items = {
        item.get("path"): item
        for item in configs.get("configs", [])
        if isinstance(item, dict)
    }
    for path, item in config_items.items():
        if item.get("kind") != "training":
            continue
        dataset = item.get("dataset") if isinstance(item.get("dataset"), dict) else {}
        training = item.get("training") if isinstance(item.get("training"), dict) else {}
        splits = dataset.get("training_splits")
        if isinstance(splits, list) and "val" in splits:
            findings.append({
                "finding_id": f"split_language_ambiguity:{Path(path).stem}",
                "severity": "medium",
                "path": path,
                "detail": (
                    "dataset.training_splits declares ['train', 'val'], while the "
                    "current training scripts fit on train and use val only for "
                    "checkpoint selection."
                ),
                "impact": "The field is ambiguous to readers even though current code does not train on Validation.",
                "resolution_in_wp10": "Describe this as a configuration/documentation defect; do not silently rewrite history.",
            })
        if (
            "foreground" in str(path)
            and "learning_rate" not in training
        ):
            default_lr = (
                source_facts["scripts"]["scripts/train_l1_foreground.py"]
                .get("argparse_defaults", {})
                .get("--lr", {})
                .get("declared_default")
            )
            findings.append({
                "finding_id": f"implicit_foreground_learning_rate:{Path(path).stem}",
                "severity": "medium",
                "path": path,
                "detail": (
                    "The training config does not declare learning_rate. The actual "
                    f"command has no --lr override, so the script default {default_lr} applies."
                ),
                "impact": "Reproduction depends on an implicit source-code default instead of the declared experiment file.",
                "resolution_in_wp10": "Record effective values in WP10.1 without altering the historical config.",
            })

    run_by_name = {item.get("run"): item for item in candidate_runs.get("runs", [])}
    detached = []
    for name, item in sorted(run_by_name.items()):
        if not name.startswith(("foreground_", "embedding_")):
            continue
        command = str(item.get("command") or "")
        if "--config" not in command:
            detached.append(name)
    if detached:
        findings.append({
            "finding_id": "descriptive_config_not_bound_to_foreground_embedding_cli",
            "severity": "high",
            "path": "configs/model_optimization",
            "candidate_runs": detached,
            "detail": (
                "Foreground and embedding candidate JSON files are not accepted by "
                "or referenced in the corresponding training commands. The CLI "
                "arguments, code defaults, and training_run.json are the operative record."
            ),
            "impact": "A reader can mistake a descriptive JSON file for a directly executable, complete training config.",
            "resolution_in_wp10": "Freeze both the source revision and sanitized effective command/config in WP10.1; add config-to-run validation before any new training.",
        })

    fg_real_weight_default = (
        source_facts["scripts"]["scripts/train_l1_foreground.py"]
        .get("argparse_defaults", {})
        .get("--real-weight", {})
        .get("declared_default")
    )
    mismatched_real_weight_configs: list[dict[str, Any]] = []
    for path, item in sorted(config_items.items()):
        if item.get("kind") != "training" or "foreground" not in str(path):
            continue
        loss = item.get("loss") if isinstance(item.get("loss"), dict) else {}
        weighting = loss.get("source_weighting") if isinstance(loss.get("source_weighting"), dict) else {}
        declared = weighting.get("real_weight")
        if declared is not None and fg_real_weight_default is not None and declared != fg_real_weight_default:
            mismatched_real_weight_configs.append({
                "path": path,
                "declared_real_weight": declared,
            })
    unoverridden_official_iou_runs = [
        name
        for name, item in sorted(run_by_name.items())
        if name.startswith("foreground_")
        and isinstance(item.get("command_flags"), dict)
        and item["command_flags"].get("loss-mode") == "official_iou"
        and "real-weight" not in item["command_flags"]
    ]
    if mismatched_real_weight_configs and unoverridden_official_iou_runs:
        findings.append({
            "finding_id": "declared_real_weight_mismatch",
            "severity": "high",
            "path": "configs/model_optimization",
            "configs": mismatched_real_weight_configs,
            "candidate_runs": unoverridden_official_iou_runs,
            "detail": (
                "The official_iou training JSON files declare source_weighting.real_weight=4.0, "
                f"but the candidate commands do not pass --real-weight, so the current script default "
                f"{fg_real_weight_default} applies."
            ),
            "impact": (
                "The descriptive config overstates the actual real/synthetic source ratio. "
                "For v3, this changes how synthetic examples participate in the loss."
            ),
            "resolution_in_wp10": (
                "Record the effective default in WP10.1 and keep this historical discrepancy explicit; "
                "do not rewrite the old config to make it look as if 4.0 was used."
            ),
        })
    findings.append({
        "finding_id": "legacy_runs_missing_config_manifest",
        "severity": "high",
        "path": "training_runs",
        "detail": "Only a minority of historical run directories contain run_manifest.json or an explicit config.",
        "impact": "Many early runs cannot be exactly reconstructed and must not be treated as reproducible baselines.",
        "resolution_in_wp10": "Treat only artifact-bound candidate runs with recorded commands and data snapshots as the narrowed historical baseline.",
    })
    return findings


def _runtime_config_evidence(source_facts: dict[str, Any]) -> dict[str, Any]:
    fg_defaults = source_facts["scripts"]["scripts/train_l1_foreground.py"].get("argparse_defaults", {})
    emb_defaults = source_facts["scripts"]["scripts/train_l1_embedding.py"].get("argparse_defaults", {})
    return {
        "foreground": {
            "model_family": "Mask2FormerStyleModel (MiT-B3 encoder, 256 hidden, 12 queries, 3 decoder layers)",
            "optimizer": "AdamW",
            "weight_decay": 0.05,
            "learning_rate_default": fg_defaults.get("--lr", {}).get("declared_default"),
            "warmup_epochs_default": fg_defaults.get("--warmup-epochs", {}).get("declared_default"),
            "gradient_clip_norm": 1.0,
            "loss_modes": {
                "bce_dice_iou": {
                    "bce": 0.5,
                    "dice": 0.3,
                    "iou": 0.2,
                },
                "official_iou": {
                    "form": "source-weighted soft IoU",
                    "real_weight_default": fg_defaults.get("--real-weight", {}).get("declared_default"),
                    "synthetic_weight": 1.0,
                },
            },
            "augmentation": (
                "color/contrast/gamma/HSV/noise/blur/JPEG; horizontal flip; "
                "rotation +/-2 degrees; scale 0.94-1.06"
            ),
            "selection": "validation IoU, F1, or legacy validation LR@0.5",
            "inference": "query, auxiliary, or fused head; probability threshold 0.5 in governed evaluations",
            "source_lines": source_facts["foreground"],
        },
        "embedding": {
            "optimizer": "AdamW",
            "weight_decay": 0.05,
            "learning_rate_default": emb_defaults.get("--lr", {}).get("declared_default"),
            "gradient_clip_norm": 1.0,
            "loss": (
                "foreground BCE/Dice/IoU union term plus weighted centerline, "
                "pull/push embedding and optional Tversky precision terms"
            ),
            "augmentation": "same color/geometry augmentation family as foreground",
            "selection": "validation embedding LR@0.5, centerline F1, or 0.7/0.3 composite",
            "inference": "foreground gate then KMeans(n_init=5, random_state=42) and Hungarian matching in evaluation",
            "source_lines": source_facts["embedding"],
        },
        "tracking": {
            "estimator": "LogisticRegression",
            "loss_objective": "balanced binary cross-entropy via sklearn",
            "optimizer": "lbfgs",
            "threshold_default": 0.5,
            "sampling": "same-curve positives; different-curve or non-adjacent negatives; three negatives per positive",
            "source": source_facts["tracking"],
        },
        "curve_count": {
            "estimator": "Ridge regression",
            "loss_objective": "squared error with L2 alpha selection",
            "optimizer": "closed-form Ridge",
            "threshold": "round clipped regression output to nearest count; optional abstention margin",
            "source": source_facts["curve_count"],
        },
        "bandgap": {
            "estimator": "RandomForestRegressor",
            "loss_objective": "squared error impurity",
            "optimizer": "tree bootstrap ensemble; no gradient optimizer",
            "training_config": source_facts["bandgap"].get("training_config"),
            "features": "11 composition statistics from agent/featurize.py",
            "uncertainty": "no calibrated per-sample uncertainty",
            "source": source_facts["bandgap"],
        },
    }


def _filtered_project_model_assets(root: Path) -> dict[str, Any]:
    manifest_path = root / "deploy/model_assets.manifest.json"
    manifest = _read_json_or_none(manifest_path)
    assets = manifest.get("assets") if isinstance(manifest, dict) else []
    assets = assets if isinstance(assets, list) else []
    project_prefixes = (
        "matcurvs-",
        "project-",
        "evidence-",
        "curve-",
        "band-gap-",
    )
    records: list[dict[str, Any]] = []
    for asset in assets:
        if not isinstance(asset, dict) or not str(asset.get("id", "")).startswith(project_prefixes):
            continue
        paths = [str(item) for item in asset.get("paths") or [] if str(item)]
        resolved: Path | None = None
        path_checks: list[dict[str, Any]] = []
        for relative in paths:
            path = root / relative
            status = _configured_path_status(path, root)
            status["bytes"] = path.stat().st_size if path.is_file() else None
            path_checks.append(status)
            if resolved is None and path.is_file():
                resolved = path
        actual_sha = sha256_file(resolved) if resolved is not None else None
        expected_sha = asset.get("sha256")
        primary_missing = bool(path_checks and not path_checks[0].get("is_file"))
        records.append({
            "asset_id": asset.get("id"),
            "role": asset.get("role"),
            "profiles": asset.get("profiles") or [],
            "license_spdx": (asset.get("license") or {}).get("spdx"),
            "configured_paths": path_checks,
            "resolved_path": _relative(resolved, root) if resolved is not None else None,
            "resolved_bytes": resolved.stat().st_size if resolved is not None else None,
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "sha256_matches": bool(expected_sha and actual_sha and expected_sha == actual_sha),
            "primary_path_missing": primary_missing,
            "fallback_resolved": bool(primary_missing and resolved is not None),
        })
    return {
        "manifest_path": "deploy/model_assets.manifest.json",
        "manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        "asset_count_total": len(assets),
        "project_model_asset_count": len(records),
        "project_model_assets": records,
        "license_unverified_count": sum(item["license_spdx"] == "UNVERIFIED" for item in records),
        "primary_path_missing_count": sum(item["primary_path_missing"] for item in records),
        "fallback_resolved_count": sum(item["fallback_resolved"] for item in records),
    }


def _evaluation_summary(root: Path, spec: Mapping[str, Any]) -> dict[str, Any]:
    path = root / str(spec["path"])
    payload = _read_json_or_none(path)
    base = {
        "key": spec["key"],
        "path": spec["path"],
        "exists": path.is_file(),
        "sha256": sha256_file(path) if path.is_file() else None,
        "task": spec["task"],
        "candidate": bool(spec["candidate"]),
        "validity": spec["validity"],
    }
    if not isinstance(payload, dict):
        base["status"] = "missing_or_invalid"
        return base
    dataset = payload.get("dataset") if isinstance(payload.get("dataset"), dict) else {}
    tasks_payload = payload.get("tasks") if isinstance(payload.get("tasks"), dict) else {}
    tasks: dict[str, Any] = {}
    for task_name, item in tasks_payload.items():
        if not isinstance(item, dict):
            continue
        hard_subsets = item.get("hard_subsets")
        selected_subsets: dict[str, Any] = {}
        if isinstance(hard_subsets, dict):
            for subset_name, subset in hard_subsets.items():
                if isinstance(subset, dict):
                    selected_subsets[subset_name] = {
                        "sample_count": subset.get("samples"),
                        "metrics": subset.get("metrics") if isinstance(subset.get("metrics"), dict) else subset,
                    }
        tasks[task_name] = {
            "status": item.get("status"),
            "reason": item.get("reason"),
            "metrics": item.get("metrics") if isinstance(item.get("metrics"), dict) else {},
            "hard_subsets": selected_subsets,
        }
    base.update({
        "schema_version": payload.get("schema_version"),
        "evaluation_id": payload.get("evaluation_id"),
        "dataset": {
            "id": dataset.get("id"),
            "version": dataset.get("version"),
            "digest": dataset.get("dataset_digest"),
            "manifest_sha256": dataset.get("manifest_sha256"),
            "usage_snapshot_digest": dataset.get("usage_snapshot_digest"),
            "split": dataset.get("split"),
            "locked": dataset.get("locked"),
            "tuning_allowed": dataset.get("tuning_allowed"),
            "counts": dataset.get("counts"),
        },
        "settings": payload.get("settings"),
        "performance": payload.get("performance"),
        "tasks": tasks,
        "availability": payload.get("availability"),
        "provenance": payload.get("provenance"),
    })
    return base


def collect_historical_evaluations(root: Path) -> dict[str, Any]:
    return {
        spec["key"]: _evaluation_summary(root, spec)
        for spec in EVALUATION_SPECS
    }


def collect_promotion_decisions(root: Path) -> dict[str, Any]:
    base = root / "data/model_optimization_pilot"
    decisions: list[dict[str, Any]] = []
    if base.is_dir():
        for path in sorted(base.glob("*promotion*.json")):
            payload = _read_json_or_none(path)
            if not isinstance(payload, dict) or "decision" not in payload:
                continue
            decisions.append({
                "path": _relative(path, root),
                "sha256": sha256_file(path),
                "task": payload.get("task"),
                "decision": payload.get("decision"),
                "passed": bool(payload.get("passed")),
                "production_promoted": bool(payload.get("production_promoted")),
                "checks": payload.get("checks"),
                "reasons": payload.get("reasons") or [],
                "decision_digest": payload.get("decision_digest"),
                "policy_digest": payload.get("policy_digest"),
            })
    return {
        "decision_count": len(decisions),
        "all_retain_baseline": bool(decisions) and all(item["decision"] == "retain_baseline" for item in decisions),
        "production_promoted_count": sum(item["production_promoted"] for item in decisions),
        "decisions": decisions,
    }


def _verify_declared_file_hashes(
    root: Path,
    manifest: Mapping[str, Any],
    base_dir: Path,
) -> dict[str, Any]:
    declared_files = manifest.get("manifest_files") if isinstance(manifest.get("manifest_files"), dict) else {}
    declared_hashes = manifest.get("manifest_sha256") if isinstance(manifest.get("manifest_sha256"), dict) else {}
    checks: dict[str, Any] = {}
    for role in sorted(declared_hashes):
        filename = declared_files.get(role)
        expected = declared_hashes.get(role)
        path = base_dir / str(filename or "")
        actual = sha256_file(path) if filename and path.is_file() else None
        checks[role] = {
            "path": _relative(path, root) if filename else None,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "matches": bool(expected and actual and expected == actual),
        }
    return checks


def collect_data_lineage(root: Path) -> dict[str, Any]:
    governed_dir = root / "data/governance/matcurvs_l1_stage4_v1"
    governed_manifest_path = governed_dir / "dataset_manifest.json"
    governed_manifest = _read_json_or_none(governed_manifest_path)
    governed_manifest = governed_manifest if isinstance(governed_manifest, dict) else {}
    declared_digest = str(governed_manifest.get("dataset_digest") or "")
    core = dict(governed_manifest)
    core.pop("dataset_digest", None)
    computed_digest = _stable_sha256(core) if governed_manifest else None
    governed_file_checks = _verify_declared_file_hashes(root, governed_manifest, governed_dir)
    sample_labels: Counter[str] = Counter()
    sample_count = 0
    manifest_jsonl = governed_dir / "manifest.jsonl"
    if manifest_jsonl.is_file():
        with manifest_jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                sample_count += 1
                labels = row.get("task_labels") or []
                if isinstance(labels, dict):
                    labels = labels.keys()
                sample_labels.update(str(item) for item in labels)
    governed_report = _read_json_or_none(governed_dir / "dataset_report.json")
    governed_report = governed_report if isinstance(governed_report, dict) else {}
    duplicate_report = _read_json_or_none(governed_dir / "duplicate_report.json")
    duplicate_report = duplicate_report if isinstance(duplicate_report, dict) else {}

    synthetic_dir = root / "data/synthetic/governance_charts_12k"
    synthetic_manifest_path = synthetic_dir / "dataset_manifest.json"
    synthetic_manifest = _read_json_or_none(synthetic_manifest_path)
    synthetic_manifest = synthetic_manifest if isinstance(synthetic_manifest, dict) else {}
    synthetic_declared = str(synthetic_manifest.get("dataset_digest") or "")
    synthetic_core = dict(synthetic_manifest)
    synthetic_core.pop("dataset_digest", None)
    synthetic_digest = _stable_sha256(synthetic_core) if synthetic_manifest else None
    synthetic_data_manifest_name = synthetic_manifest.get("manifest_file")
    synthetic_data_manifest_path = synthetic_dir / str(synthetic_data_manifest_name or "manifest.jsonl")
    synthetic_manifest_sha = sha256_file(synthetic_data_manifest_path) if synthetic_data_manifest_path.is_file() else None

    legacy: list[dict[str, Any]] = []
    for name in ("l1_instance_v1", "l1_instance_v2", "l1_instance_v3_overlap_ignore"):
        path = root / "data/model_datasets" / name / "dataset_report.json"
        report = _read_json_or_none(path)
        if not isinstance(report, dict):
            legacy.append({"name": name, "present": False})
            continue
        summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
        legacy.append({
            "name": name,
            "present": True,
            "report_path": _relative(path, root),
            "report_sha256": sha256_file(path),
            "schema_version": report.get("schema_version"),
            "split_panel_counts": {key: (value or {}).get("panels") for key, value in summary.items() if isinstance(value, dict)},
            "paper_overlap": report.get("paper_overlap"),
            "governance_status": "legacy_not_stage4_governed",
            "has_dataset_digest": bool(report.get("dataset_digest")),
        })

    return {
        "governed_matcurvs": {
            "path": "data/governance/matcurvs_l1_stage4_v1",
            "manifest_path": _relative(governed_manifest_path, root),
            "manifest_sha256": sha256_file(governed_manifest_path) if governed_manifest_path.is_file() else None,
            "schema_version": governed_manifest.get("schema_version"),
            "dataset_version": governed_manifest.get("dataset_version"),
            "declared_dataset_digest": declared_digest or None,
            "recomputed_dataset_digest": computed_digest,
            "dataset_digest_matches": bool(declared_digest and declared_digest == computed_digest),
            "file_hash_checks": governed_file_checks,
            "all_declared_file_hashes_match": bool(governed_file_checks) and all(item["matches"] for item in governed_file_checks.values()),
            "counts": {
                "samples_declared": governed_manifest.get("sample_count"),
                "samples_observed": sample_count,
                "curves": governed_manifest.get("curve_count"),
                "split_samples": governed_manifest.get("split_counts"),
                "holdout_groups": governed_manifest.get("holdout_group_count"),
            },
            "holdout": {
                "locked": governed_manifest.get("holdout_locked"),
                "lock_digest": governed_manifest.get("holdout_lock_digest"),
                "tuning_allowed": False,
                "wp10_use": "do_not_tune_new_candidates_on_historical_stage4_holdout",
            },
            "publication_eligible": governed_manifest.get("publication_eligible"),
            "label_origin_counts": governed_report.get("label_origin"),
            "license_status_counts": governed_report.get("license_status"),
            "quality_counts": governed_report.get("quality"),
            "review_status_counts": governed_report.get("review_status"),
            "task_label_counts": dict(sorted(sample_labels.items())),
            "legend_label_count": int(sample_labels.get("legend", 0)),
            "ocr_label_count": int(sample_labels.get("ocr", 0)),
            "duplicate_summary": {
                "exact_groups": (duplicate_report.get("counts") or {}).get("exact_groups"),
                "near_groups": (duplicate_report.get("counts") or {}).get("near_groups"),
                "policy": duplicate_report.get("policy"),
            },
        },
        "synthetic_training": {
            "path": "data/synthetic/governance_charts_12k",
            "manifest_path": _relative(synthetic_manifest_path, root),
            "manifest_sha256": sha256_file(synthetic_manifest_path) if synthetic_manifest_path.is_file() else None,
            "schema_version": synthetic_manifest.get("schema_version"),
            "generator_version": synthetic_manifest.get("generator_version"),
            "seed": synthetic_manifest.get("seed"),
            "declared_dataset_digest": synthetic_declared or None,
            "recomputed_dataset_digest": synthetic_digest,
            "dataset_digest_matches": bool(synthetic_declared and synthetic_declared == synthetic_digest),
            "declared_manifest_sha256": synthetic_manifest.get("manifest_sha256"),
            "actual_manifest_sha256": synthetic_manifest_sha,
            "data_manifest_hash_matches": bool(
                synthetic_manifest.get("manifest_sha256")
                and synthetic_manifest_sha
                and synthetic_manifest.get("manifest_sha256") == synthetic_manifest_sha
            ),
            "sample_count": synthetic_manifest.get("sample_count"),
            "curve_count": synthetic_manifest.get("curve_count"),
            "file_count": synthetic_manifest.get("data_file_count"),
            "scenario_counts": synthetic_manifest.get("scenario_counts"),
            "relation_to_wp9_2": "Separate 12k training synthetic set; not the 45-sample WP9.2 benchmark.",
        },
        "legacy_instance_datasets": legacy,
    }


def collect_bandgap_lineage(root: Path) -> dict[str, Any]:
    data_report_path = root / "data/reports/stage12/bandgap_data_audit.json"
    data_report = _read_json_or_none(data_report_path)
    data_report = data_report if isinstance(data_report, dict) else {}
    acceptance_path = root / "data/reports/stage10/stage10_material_model_acceptance.json"
    acceptance = _read_json_or_none(acceptance_path)
    acceptance = acceptance if isinstance(acceptance, dict) else {}
    meta_path = root / "models/band_gap_meta.json"
    meta = _read_json_or_none(meta_path)
    meta = meta if isinstance(meta, dict) else {}
    train_path = root / "data/datasets/bandgap_train.parquet"
    test_path = root / "data/datasets/bandgap_test.parquet"
    model_path = root / "models/band_gap_rf.pkl"
    train_sha = sha256_file(train_path) if train_path.is_file() else None
    test_sha = sha256_file(test_path) if test_path.is_file() else None
    model_sha = sha256_file(model_path) if model_path.is_file() else None
    report_train_sha = (data_report.get("train") or {}).get("sha256")
    report_test_sha = (data_report.get("test") or {}).get("sha256")
    independent = acceptance.get("independent_evaluation") if isinstance(acceptance.get("independent_evaluation"), dict) else {}
    return {
        "data_report_path": _relative(data_report_path, root),
        "data_report_sha256": sha256_file(data_report_path) if data_report_path.is_file() else None,
        "status": data_report.get("status"),
        "source_note": meta.get("source"),
        "license_status": data_report.get("license_status"),
        "license_note": data_report.get("license_note"),
        "train": {
            "path": "data/datasets/bandgap_train.parquet",
            "actual_sha256": train_sha,
            "reported_sha256": report_train_sha,
            "hash_matches_report": bool(train_sha and report_train_sha and train_sha == report_train_sha),
            "expanded_count": (data_report.get("train") or {}).get("expanded_count"),
            "unique_formula_count": (data_report.get("train") or {}).get("unique_formula_count"),
            "unique_mpid_count": (data_report.get("train") or {}).get("unique_mpid_count"),
            "duplicate_formula_count": (data_report.get("train") or {}).get("duplicate_formula_count"),
            "target_min_eV": (data_report.get("train") or {}).get("target_min_eV"),
            "target_max_eV": (data_report.get("train") or {}).get("target_max_eV"),
        },
        "test": {
            "path": "data/datasets/bandgap_test.parquet",
            "actual_sha256": test_sha,
            "reported_sha256": report_test_sha,
            "hash_matches_report": bool(test_sha and report_test_sha and test_sha == report_test_sha),
            "expanded_count": (data_report.get("test") or {}).get("expanded_count"),
            "unique_formula_count": (data_report.get("test") or {}).get("unique_formula_count"),
            "unique_mpid_count": (data_report.get("test") or {}).get("unique_mpid_count"),
        },
        "split_overlap": data_report.get("split_overlap"),
        "overlap_note": "One shared formula can represent different mp-ids/polymorphs; it is a warning, not proven leakage.",
        "test_split_role": "existing historical test split; not a newly created independent Holdout",
        "model": {
            "path": "models/band_gap_rf.pkl",
            "actual_sha256": model_sha,
            "expected_sha256": (independent.get("model") or {}).get("sha256"),
            "hash_matches_acceptance": bool(model_sha and (independent.get("model") or {}).get("sha256") == model_sha),
            "metadata": meta,
            "metrics": independent.get("metrics"),
            "uncertainty_status": independent.get("uncertainty_status"),
            "stage10_status": acceptance.get("status"),
            "stage10_fully_complete": acceptance.get("stage10_fully_complete"),
            "release_ready": acceptance.get("release_ready"),
        },
        "related_stage12_runtime_probe": "data/reports/stage12/bandgap_runtime_probe.json",
    }


def collect_mlip_state(root: Path) -> dict[str, Any]:
    weight_path = root / "models/mlip/mace-mp-0b3-medium.model"
    acceptance_path = root / "docs/audit/wp8_batch_acceptance_20261229T094147Z/wp8_4_mlip_acceptance.json"
    acceptance = _read_json_or_none(acceptance_path)
    acceptance = acceptance if isinstance(acceptance, dict) else {}
    actual_sha = sha256_file(weight_path) if weight_path.is_file() else None
    return {
        "weight": {
            "path": "models/mlip/mace-mp-0b3-medium.model",
            "exists": weight_path.is_file(),
            "bytes": weight_path.stat().st_size if weight_path.is_file() else None,
            "actual_sha256": actual_sha,
            "reported_sha256": (acceptance.get("weight") or {}).get("sha256"),
            "hash_matches": bool(actual_sha and (acceptance.get("weight") or {}).get("sha256") == actual_sha),
        },
        "status": acceptance.get("status"),
        "capability_state": acceptance.get("capability_state"),
        "manifest_registered": (acceptance.get("manifest") or {}).get("registered"),
        "runtime": acceptance.get("runtime"),
        "blocked_reasons": acceptance.get("blocked_reasons") or [],
        "scientific_verified": bool(acceptance.get("scientific_verified")),
        "production_enabled": bool(acceptance.get("production_enabled")),
        "evidence_path": _relative(acceptance_path, root),
    }


def collect_model_release_artifacts(root: Path) -> dict[str, Any]:
    manifests: list[dict[str, Any]] = []
    dist_dir = root / "dist"
    if dist_dir.is_dir():
        for manifest_path in sorted(dist_dir.glob("*/RELEASE_MANIFEST.json")):
            payload = _read_json_or_none(manifest_path)
            if not isinstance(payload, dict):
                manifests.append({
                    "path": _relative(manifest_path, root),
                    "valid_json": False,
                    "platform_formal_release": False,
                })
                continue
            package_dir = manifest_path.parent
            file_checks: list[dict[str, Any]] = []
            for item in payload.get("files") or []:
                if not isinstance(item, dict):
                    continue
                relative = str(item.get("path") or "")
                package_file = package_dir / relative
                actual_sha = sha256_file(package_file) if package_file.is_file() else None
                expected_sha = item.get("sha256")
                file_checks.append({
                    "path": _relative(package_file, root),
                    "exists": package_file.is_file(),
                    "bytes": package_file.stat().st_size if package_file.is_file() else None,
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                    "sha256_matches": bool(expected_sha and actual_sha and expected_sha == actual_sha),
                })
            manifests.append({
                "path": _relative(manifest_path, root),
                "manifest_sha256": sha256_file(manifest_path),
                "valid_json": True,
                "schema_version": payload.get("schema_version"),
                "release_id": payload.get("release_id"),
                "created_at": payload.get("created_at"),
                "target_repository": payload.get("target_repository"),
                "initial_visibility": payload.get("initial_visibility"),
                "visibility_after_verification": payload.get(
                    "visibility_after_verification"
                ),
                "declared_file_count": len(file_checks),
                "matched_file_count": sum(
                    item["exists"] and item["sha256_matches"] for item in file_checks
                ),
                "all_files_present": bool(file_checks)
                and all(item["exists"] for item in file_checks),
                "all_hashes_match": bool(file_checks)
                and all(item["sha256_matches"] for item in file_checks),
                "file_checks": file_checks,
                "platform_formal_release": False,
                "interpretation": (
                    "Candidate model-assets distribution manifest; it is not a formal "
                    "Mat-AI platform Release Manifest and does not approve a license."
                ),
            })
    return {
        "manifest_count": len(manifests),
        "manifests": manifests,
        "all_discovered_hashes_match": all(
            bool(item.get("all_hashes_match")) for item in manifests
        ),
    }


def _rounded(value: Any, digits: int = 4) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return round(float(value), digits)
    return value


def _optimization_priorities(audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    evaluations = audit["model_history"]["historical_evaluations"]
    coverage = audit["model_history"]["stage10_task_coverage"]
    foreground_base = evaluations["foreground_baseline"]["tasks"].get("foreground", {}).get("metrics", {})
    foreground_v2 = evaluations["foreground_candidate_v2"]["tasks"].get("foreground", {}).get("metrics", {})
    foreground_v3 = evaluations["foreground_candidate_v3"]["tasks"].get("foreground", {}).get("metrics", {})
    embedding_base = evaluations["embedding_baseline"]["tasks"].get("embedding_centerline", {}).get("metrics", {})
    embedding_v2 = evaluations["embedding_candidate_v2"]["tasks"].get("embedding_centerline", {}).get("metrics", {})
    tracking_base = evaluations["tracking_baseline"]["tasks"].get("curve_tracking", {}).get("metrics", {})
    tracking_candidate = evaluations["tracking_candidate_v1"]["tasks"].get("curve_tracking", {}).get("metrics", {})
    count_base = evaluations["curve_count_baseline"]["tasks"].get("curve_count", {}).get("metrics", {})
    count_candidate = evaluations["curve_count_candidate_v1"]["tasks"].get("curve_count", {}).get("metrics", {})
    bandgap = audit["data_lineage"]["bandgap"]
    coverage_counts = Counter(
        str((value or {}).get("status") or "unknown")
        for value in (coverage.get("tasks") or {}).values()
    )
    coverage_summary = ", ".join(
        f"{status}={count}" for status, count in sorted(coverage_counts.items())
    )
    priorities = [
        {
            "priority": "P0",
            "task": "baseline_and_reproducibility_freeze",
            "decision": "freeze_effective_baseline_before_any_training",
            "evidence": [
                f"{audit['model_history']['legacy_training_runs']['counts']['run_directories']} legacy run directories, "
                f"{audit['model_history']['legacy_training_runs']['counts']['with_run_manifest']} with run_manifest.json",
                f"{audit['training_config']['finding_count']} training-config/documentation findings",
                f"{audit['model_history']['project_model_assets']['primary_path_missing_count']} project model primary paths require fallback resolution",
            ],
            "proposed_action": (
                "In WP10.1, freeze source revision, effective command/config, dataset digest, "
                "checkpoint SHA-256, inference/post-processing settings, seed, and environment. "
                "Do not treat the 71 legacy directories as equally reproducible."
            ),
            "stop_condition": "Stop if an effective parameter or weight cannot be traced; do not infer a missing historical value.",
        },
        {
            "priority": "P1",
            "task": "curve_tracking_false_merge",
            "decision": "optimize_guard_metric_before_promotion",
            "evidence": [
                f"curve_lr05 {tracking_base.get('curve_lr05')} -> {tracking_candidate.get('curve_lr05')}",
                f"false_merge_rate {tracking_base.get('false_merge_rate')} -> {tracking_candidate.get('false_merge_rate')}",
                f"false_split_rate {tracking_base.get('false_split_rate')} -> {tracking_candidate.get('false_split_rate')}",
            ],
            "proposed_action": (
                "Improve same-curve versus different-curve decision separation, especially hard pairs near intersections and dense clusters; "
                "retain the existing false-merge guard. Select only on Train/Validation or a newly authorized reference split."
            ),
            "avoid": "Do not tune on the Stage 4 Holdout used by the historical candidates and do not promote on LR@0.5 alone.",
            "stop_condition": "Any LR improvement that raises false merge beyond policy remains rejected.",
        },
        {
            "priority": "P1",
            "task": "governed_labels_for_missing_tasks",
            "decision": "acquire_data_before_model_work",
            "evidence": [
                f"Stage 10 task status: {coverage_summary}",
                f"governed legend labels={audit['data_lineage']['governed_matcurvs']['legend_label_count']}, "
                f"ocr labels={audit['data_lineage']['governed_matcurvs']['ocr_label_count']}",
                "Evidence Fusion candidates fail governance binding and lack Holdout candidates",
            ],
            "proposed_action": (
                "Build governed annotations for Evidence Fusion, Legend Binding, and OCR, with sample/image/annotation hashes and "
                "paper-group isolation. Keep deterministic fallbacks until labels and review are complete."
            ),
            "avoid": "Do not synthesize labels from model predictions and call them ground truth.",
        },
        {
            "priority": "P2",
            "task": "foreground_precision_and_hard_subsets",
            "decision": "candidate_search_after_baseline_freeze",
            "evidence": [
                f"baseline IoU={foreground_base.get('iou')}, candidate_v2 IoU={foreground_v2.get('iou')}, candidate_v3 IoU={foreground_v3.get('iou')}",
                f"candidate_v2 thin_line_recall={foreground_v2.get('thin_line_recall')}, candidate_v3 thin_line_recall={foreground_v3.get('thin_line_recall')}",
                f"candidate_v2 background_false_positive={foreground_v2.get('background_false_positive')}, candidate_v3={foreground_v3.get('background_false_positive')}",
            ],
            "proposed_action": (
                "Target the precision/recall trade-off and crossing/long-curve guards. Use controlled synthetic additions only with a fixed "
                "scenario sampler and source weighting, while checking thin-line recall and background false positives."
            ),
            "avoid": "Do not add synthetic data merely to raise aggregate IoU; v3 raised recall but worsened background false positives.",
        },
        {
            "priority": "P2",
            "task": "embedding_centerline_crossing_regression",
            "decision": "defer_until_foreground_and_lineage_baseline",
            "evidence": [
                f"baseline embedding_lr05={embedding_base.get('embedding_lr05')}, candidate_v2={embedding_v2.get('embedding_lr05')}",
                f"mean_matched_iou {embedding_base.get('mean_matched_iou')} -> {embedding_v2.get('mean_matched_iou')}",
                "candidate_v2 regressed on crossing, crowded, and long-curve subsets",
            ],
            "proposed_action": (
                "Improve pixel embedding separation at overlaps and crossing regions, and validate centerline output with an independent "
                "loader/evaluation contract before changing the production router."
            ),
            "avoid": "Do not interpret clustering on one Holdout as a general instance-separation gain.",
        },
        {
            "priority": "P2",
            "task": "axis_tick_and_coordinate_coverage",
            "decision": "build_independent_diagnostic_set_first",
            "evidence": [
                "Stage 4 axis report is diagnostic after coordinate-issue debugging",
                "Tick truth coverage is partial, especially on the y axis; valid y calibration evidence is sparse",
            ],
            "proposed_action": (
                "Expand reviewed tick annotations and evaluate axis geometry, tick detection, and mapping separately on a fresh non-tuning split."
            ),
            "avoid": "Do not use the diagnostic holdout as a formal promotion set.",
        },
        {
            "priority": "P3",
            "task": "curve_count_regression_candidate",
            "decision": "keep_deterministic_baseline",
            "evidence": [
                f"deterministic exact_k_rate={count_base.get('exact_k_rate')}, candidate={count_candidate.get('exact_k_rate')}",
                f"deterministic MAE={count_base.get('mean_abs_error')}, candidate={count_candidate.get('mean_abs_error')}",
                f"deterministic ECE={count_base.get('ece')}, candidate={count_candidate.get('ece')}",
            ],
            "proposed_action": (
                "Keep the deterministic baseline. Only revisit Ridge/Auto-K after adding features that separate dense panels, and optimize "
                "exact-K and calibration rather than within-1 alone."
            ),
            "avoid": "Do not promote a model whose Exact-K and ECE regress.",
        },
        {
            "priority": "P1",
            "task": "bandgap_governance_before_optimization",
            "decision": "verify_license_and_independent_split_first",
            "evidence": [
                f"train/test expanded counts={bandgap['train'].get('expanded_count')}/{bandgap['test'].get('expanded_count')}",
                f"license_status={bandgap.get('license_status')}",
                f"split_overlap={bandgap.get('split_overlap')}",
                f"metrics={bandgap['model'].get('metrics')}",
            ],
            "proposed_action": (
                "Resolve source/license and create an independent, versioned evaluation split or external reference before optimizing the model. "
                "Then assess composition features, structural descriptors, calibration, and domain coverage separately."
            ),
            "avoid": "Do not report R²=0.615 as sample-level confidence or optimize on the current test file.",
        },
        {
            "priority": "P4",
            "task": "mlip",
            "decision": "blocked_not_in_current_wp10_delivery",
            "evidence": [
                f"weight exists={audit['model_history']['mlip']['weight']['exists']}",
                f"status={audit['model_history']['mlip'].get('status')}",
                f"blocked_reasons={audit['model_history']['mlip'].get('blocked_reasons')}",
            ],
            "proposed_action": "Keep the interface fail-closed. Revisit only after dependency, manifest, source/license, and isolated validation authorization are supplied.",
            "avoid": "Do not treat weight presence or ZIP validity as model execution or scientific validation.",
        },
    ]
    return sorted(
        priorities,
        key=lambda item: int(str(item.get("priority", "P99"))[1:]),
    )


def collect_evidence_sources(root: Path) -> list[dict[str, Any]]:
    sources = []
    for relative in EVIDENCE_PATHS:
        path = root / relative
        sources.append(_file_ref(path, root))
    return sources


def build_wp10_0_audit(project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root or Path(__file__).resolve().parents[2]).expanduser().resolve()
    git_state = audit_git_state(root)
    legacy_runs = inventory_legacy_training_runs(root)
    candidate_runs = inventory_pilot_candidate_runs(root)
    configs = inventory_optimization_configs(root)
    source_facts = _extract_source_facts(root)
    config_findings = audit_training_config_findings(configs, source_facts, candidate_runs)
    runtime_config = _runtime_config_evidence(source_facts)
    project_assets = _filtered_project_model_assets(root)
    evaluations = collect_historical_evaluations(root)
    promotions = collect_promotion_decisions(root)
    lineage = collect_data_lineage(root)
    bandgap = collect_bandgap_lineage(root)
    task_coverage = _read_json_or_none(root / "data/reports/stage10/task_coverage.json")
    task_coverage = task_coverage if isinstance(task_coverage, dict) else {}
    mlip = collect_mlip_state(root)
    release_artifacts = collect_model_release_artifacts(root)
    evidence_sources = collect_evidence_sources(root)
    missing_evidence = [item["path"] for item in evidence_sources if not item.get("exists")]
    missing_evaluations = [
        key for key, item in evaluations.items() if not item.get("exists")
    ]
    resolved_project_assets = sum(
        bool(item.get("resolved_path")) for item in project_assets.get("project_model_assets", [])
    )
    validation_results = {
        "all_evidence_sources_present": not missing_evidence,
        "missing_evidence_sources": missing_evidence,
        "all_historical_evaluations_present": not missing_evaluations,
        "missing_historical_evaluations": missing_evaluations,
        "promotion_decision_count": promotions.get("decision_count"),
        "all_promotion_decisions_retain_baseline": promotions.get("all_retain_baseline"),
        "governed_dataset_digest_matches": lineage["governed_matcurvs"][
            "dataset_digest_matches"
        ],
        "governed_declared_file_hashes_match": lineage["governed_matcurvs"][
            "all_declared_file_hashes_match"
        ],
        "synthetic_dataset_digest_matches": lineage["synthetic_training"][
            "dataset_digest_matches"
        ],
        "synthetic_manifest_hash_matches": lineage["synthetic_training"][
            "data_manifest_hash_matches"
        ],
        "all_project_model_assets_resolved": (
            project_assets.get("project_model_asset_count", 0) > 0
            and resolved_project_assets == project_assets.get("project_model_asset_count")
        ),
        "nonformal_model_release_manifest_count": release_artifacts["manifest_count"],
        "nonformal_model_release_hashes_match": release_artifacts[
            "all_discovered_hashes_match"
        ],
    }
    audit_complete = all(
        (
            validation_results["all_evidence_sources_present"],
            validation_results["all_historical_evaluations_present"],
            validation_results["all_promotion_decisions_retain_baseline"],
            validation_results["governed_dataset_digest_matches"],
            validation_results["governed_declared_file_hashes_match"],
            validation_results["synthetic_dataset_digest_matches"],
            validation_results["synthetic_manifest_hash_matches"],
            validation_results["all_project_model_assets_resolved"],
            validation_results["nonformal_model_release_hashes_match"],
        )
    )

    audit: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA,
        "stage": STAGE,
        "generated_at": utc_now_iso(),
        "scope": {
            "read_only_audit": True,
            "training_executed": False,
            "inference_executed": False,
            "model_weights_modified": False,
            "dataset_modified": False,
            "holdout_modified": False,
            "service_started_or_stopped": False,
            "dependencies_installed": False,
            "downloads_executed": False,
            "git_write_operations_performed": False,
            "formal_release_manifest_created": False,
        },
        "git_state": git_state,
        "evidence_sources": evidence_sources,
        "validation_results": validation_results,
        "model_history": {
            "legacy_training_runs": legacy_runs,
            "candidate_training_runs": candidate_runs,
            "historical_evaluations": evaluations,
            "promotion_decisions": promotions,
            "stage10_task_coverage": task_coverage,
            "project_model_assets": project_assets,
            "model_release_artifacts": release_artifacts,
            "bandgap": bandgap,
            "mlip": mlip,
        },
        "training_config": {
            "config_inventory": configs,
            "runtime_implementation": runtime_config,
            "source_inventory": source_facts,
            "findings": config_findings,
            "finding_count": len(config_findings),
        },
        "data_lineage": {
            "governed_matcurvs": lineage["governed_matcurvs"],
            "synthetic_training": lineage["synthetic_training"],
            "legacy_instance_datasets": lineage["legacy_instance_datasets"],
            "bandgap": bandgap,
            "data_governance_boundary": {
                "wp9_reference_benchmark_is_separate": True,
                "round2_holdout_must_not_be_reused": True,
                "stage4_holdout_already_used_by_historical_candidates": True,
                "axis_holdout_is_diagnostic_only": True,
                "legend_and_ocr_labels_absent": (
                    lineage["governed_matcurvs"]["legend_label_count"] == 0
                    and lineage["governed_matcurvs"]["ocr_label_count"] == 0
                ),
            },
        },
        "acceptance": {
            "wp10_0_audit_complete": audit_complete,
            "wp10_1_started": False,
            "model_training_started": False,
            "model_promotion_allowed": False,
            "scientific_validation_complete": False,
            "g7_ready": False,
            "g8_approved": False,
            "release_ready": False,
            "historical_reports_overwritten": False,
        },
    }
    audit["optimization_priorities"] = _optimization_priorities(audit)
    return _sanitize_absolute_paths(audit, root)


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(
                str(item).replace("|", "/").replace("\n", " ")
                for item in row
            ) + " |"
        )
    return "\n".join(lines)


def _pct(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.2f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _metrics(evaluations: Mapping[str, Any], key: str, task: str | None = None) -> dict[str, Any]:
    entry = evaluations.get(key) or {}
    tasks = entry.get("tasks") or {}
    selected_task = task or ((entry.get("task") or "").replace("embedding_centerline", "embedding_centerline"))
    metrics = ((tasks.get(selected_task) or {}).get("metrics") or {})
    return metrics if isinstance(metrics, dict) else {}


def render_reports(audit: Mapping[str, Any]) -> dict[str, str]:
    evaluations = audit["model_history"]["historical_evaluations"]
    promotions = audit["model_history"]["promotion_decisions"]
    legacy = audit["model_history"]["legacy_training_runs"]
    candidate_runs = audit["model_history"]["candidate_training_runs"]
    assets = audit["model_history"]["project_model_assets"]
    release_artifacts = audit["model_history"]["model_release_artifacts"]
    task_coverage = audit["model_history"]["stage10_task_coverage"]
    bandgap = audit["data_lineage"]["bandgap"]
    mlip = audit["model_history"]["mlip"]

    foreground_rows = []
    for label, key in (
        ("基线", "foreground_baseline"),
        ("候选 v1", "foreground_candidate_v1"),
        ("候选 v2", "foreground_candidate_v2"),
        ("候选 v3", "foreground_candidate_v3"),
    ):
        m = _metrics(evaluations, key, "foreground")
        foreground_rows.append([
            label,
            _num(m.get("iou")),
            _num(m.get("precision")),
            _num(m.get("recall")),
            _num(m.get("f1")),
            _num(m.get("thin_line_recall")),
            _num(m.get("background_false_positive")),
        ])
    foreground_table = _markdown_table(
        ("版本", "IoU", "Precision", "Recall", "F1", "Thin-line Recall", "Background FP"),
        foreground_rows,
    )

    embedding_rows = []
    for label, key in (("基线", "embedding_baseline"), ("候选 v2", "embedding_candidate_v2")):
        m = _metrics(evaluations, key, "embedding_centerline")
        embedding_rows.append([
            label,
            _pct(m.get("embedding_lr05")),
            _pct(m.get("embedding_lr06")),
            _pct(m.get("embedding_lr07")),
            _num(m.get("mean_matched_iou")),
            _num(m.get("centerline_f1")),
        ])
    embedding_table = _markdown_table(
        ("版本", "Embedding LR@0.5", "LR@0.6", "LR@0.7", "Matched IoU", "Centerline F1"),
        embedding_rows,
    )

    tracking_rows = []
    for label, key in (("基线", "tracking_baseline"), ("候选 v1", "tracking_candidate_v1")):
        m = _metrics(evaluations, key, "curve_tracking")
        tracking_rows.append([
            label,
            _pct(m.get("curve_lr05")),
            _pct(m.get("false_merge_rate")),
            _pct(m.get("false_split_rate")),
            _num(m.get("mean_matched_iou")),
            _num(m.get("pair_roc_auc")),
        ])
    tracking_table = _markdown_table(
        ("版本", "LR@0.5", "False Merge", "False Split", "Matched IoU", "Pair ROC AUC"),
        tracking_rows,
    )

    count_rows = []
    for label, key in (("确定性基线", "curve_count_baseline"), ("Ridge 候选", "curve_count_candidate_v1")):
        m = _metrics(evaluations, key, "curve_count")
        count_rows.append([
            label,
            _pct(m.get("exact_k_rate")),
            _pct(m.get("within_1_rate")),
            _num(m.get("mean_abs_error"), 5),
            _num(m.get("ece")),
        ])
    count_table = _markdown_table(
        ("版本", "Exact-K", "Within-1", "MAE", "ECE"),
        count_rows,
    )

    axis_entry = evaluations["axis_baseline"]
    axis_metrics = ((axis_entry.get("tasks") or {}).get("axis_calibration") or {}).get("metrics") or {}
    coord_metrics = ((axis_entry.get("tasks") or {}).get("coordinate_calibration") or {}).get("metrics") or {}
    axis_table = _markdown_table(
        ("字段", "值"),
        [
            ("Axis Detection F1", _num(axis_metrics.get("axis_detection_f1"))),
            ("Plot Box IoU", _num(axis_metrics.get("plot_box_iou"))),
            ("Tick Detection F1", _num(axis_metrics.get("tick_detection_f1"))),
            ("Strict Tick F1", _num(axis_metrics.get("tick_detection_strict_f1"))),
            ("Tick truth coverage", _pct(axis_metrics.get("tick_truth_coverage"))),
            ("x calibrated rate", _pct(coord_metrics.get("x_axis_calibrated_rate"))),
            ("y calibrated rate", _pct(coord_metrics.get("y_axis_calibrated_rate"))),
            ("x normalized error mean", _num(coord_metrics.get("x_tick_error_mean_norm"), 5)),
            ("y normalized error mean", _num(coord_metrics.get("y_tick_error_mean_norm"), 5)),
        ],
    )

    promotion_rows = [
        (
            item.get("task") or "—",
            item.get("decision"),
            "是" if item.get("production_promoted") else "否",
            len(item.get("reasons") or []),
            item.get("path"),
        )
        for item in promotions.get("decisions", [])
    ]
    promotion_table = _markdown_table(
        ("任务", "结论", "进入生产", "原因数", "证据"),
        promotion_rows,
    )

    coverage_rows = [
        (name, value)
        for name, value in sorted((task_coverage.get("tasks") or {}).items())
    ]
    coverage_table = _markdown_table(
        ("任务", "状态"),
        [(name, (value or {}).get("status")) for name, value in coverage_rows],
    )

    asset_rows = []
    for item in assets.get("project_model_assets", []):
        path_summary = item.get("resolved_path") or "缺失"
        if item.get("fallback_resolved"):
            path_summary += "（主路径缺失，已用回退）"
        asset_rows.append([
            item.get("asset_id"),
            path_summary,
            "匹配" if item.get("sha256_matches") else "不匹配/未核验",
            item.get("license_spdx"),
        ])
    asset_table = _markdown_table(
        ("资产", "当前解析路径", "SHA-256", "许可标记"),
        asset_rows,
    )
    release_manifest_rows = [
        [
            item.get("path"),
            item.get("release_id"),
            item.get("initial_visibility"),
            f"{item.get('matched_file_count')}/{item.get('declared_file_count')}",
            "是" if item.get("platform_formal_release") else "否",
        ]
        for item in release_artifacts.get("manifests", [])
    ]
    release_manifest_table = _markdown_table(
        ("候选模型分发清单", "Release ID", "初始可见性", "哈希匹配文件", "正式平台清单"),
        release_manifest_rows,
    )
    if release_manifest_rows:
        release_manifest_summary = (
            f"发现 {release_artifacts.get('manifest_count')} 份候选模型资产分发清单。"
            "它是模型文件打包与可见性记录，不是正式平台 Release Manifest，也不代表许可审批通过。\n\n"
            f"{release_manifest_table}"
        )
    else:
        release_manifest_summary = "未发现候选模型资产分发清单。"

    evidence_fusion = evaluations["evidence_fusion_availability"]
    evidence_reason = ((evidence_fusion.get("tasks") or {}).get("evidence_fusion") or {}).get("reason") or "—"
    task_status_counts = Counter(
        str((value or {}).get("status") or "unknown")
        for value in (task_coverage.get("tasks") or {}).values()
    )
    task_status_summary = "、".join(
        f"{status} {count}" for status, count in sorted(task_status_counts.items())
    ) or "无可用状态"
    promotion_count = promotions.get("decision_count", 0)
    promotion_summary = (
        f"历史记录中已有 {promotion_count} 项正式候选晋级判断，结论全部为 `retain_baseline`，没有任何候选被记录为生产晋级。"
        if promotions.get("all_retain_baseline")
        else f"历史记录中有 {promotion_count} 项候选晋级判断，但并非全部为 `retain_baseline`；需要人工复核对应证据。"
    )
    candidate_runs_list = candidate_runs.get("runs", [])
    dataset_snapshot_count = sum(
        isinstance(item.get("dataset_usage_snapshot"), dict)
        for item in candidate_runs_list
    )
    dataset_snapshot_match_count = sum(
        bool((item.get("dataset_usage_snapshot") or {}).get("snapshot_digest_matches"))
        for item in candidate_runs_list
    )
    synthetic_snapshot_count = sum(
        isinstance(item.get("synthetic_usage_snapshot"), dict)
        for item in candidate_runs_list
    )
    synthetic_snapshot_match_count = sum(
        bool((item.get("synthetic_usage_snapshot") or {}).get("snapshot_digest_matches"))
        for item in candidate_runs_list
    )
    candidate_run_rows = []
    for item in candidate_runs_list:
        flags = item.get("command_flags") if isinstance(item.get("command_flags"), dict) else {}
        dataset_snapshot = item.get("dataset_usage_snapshot") or {}
        synthetic_snapshot = item.get("synthetic_usage_snapshot") or {}
        model_files = item.get("model_files") if isinstance(item.get("model_files"), list) else []
        model_prefix = "—"
        if model_files and model_files[0].get("sha256"):
            model_prefix = str(model_files[0]["sha256"])[:12]
        lr_value = flags.get("lr")
        if lr_value is None and str(item.get("run", "")).startswith("foreground_"):
            lr_value = "未传（脚本默认 5e-05）"
        candidate_run_rows.append([
            item.get("run"),
            flags.get("epochs") or "—",
            lr_value if lr_value is not None else "—",
            (
                f"{str(dataset_snapshot.get('snapshot_digest') or '')[:12]} "
                f"({'匹配' if dataset_snapshot.get('snapshot_digest_matches') else '未核验'})"
                if dataset_snapshot else "缺失"
            ),
            (
                f"{synthetic_snapshot.get('selected_samples')} 张 / "
                f"{'匹配' if synthetic_snapshot.get('snapshot_digest_matches') else '未核验'}"
                if synthetic_snapshot else "—"
            ),
            model_prefix,
        ])
    candidate_run_table = _markdown_table(
        ("候选运行", "Epochs", "学习率", "数据使用快照", "合成快照", "模型 SHA-256 前缀"),
        candidate_run_rows,
    )

    history_md = f"""# WP10.0 历史模型审计

生成时间：`{audit['generated_at']}`  
审计状态：只读，未训练模型，未执行推理，未修改权重或数据。

## 结论

1. {promotion_summary}
2. 本轮只读了 Stage 4–Stage 10 的现有报告、训练记录和权重指纹，没有把历史测试指标重新包装成当前实测或科学验证结果。
3. Stage 10 的任务覆盖目前为：{task_status_summary}；当前不具备据此启动 WP10 正式晋级或发布的条件。
4. 正式平台 Release Manifest 未创建，`release_ready=false`，WP10.1 尚未开始；仓库已有的候选模型分发清单不会被当作正式平台发布。

## 历史训练与运行目录

{_markdown_table(("项目", "数量"), [
    ("training_runs 目录", legacy['counts']['run_directories']),
    ("含 run_manifest.json", legacy['counts']['with_run_manifest']),
    ("含 metrics.csv", legacy['counts']['with_metrics_csv']),
    ("含 progress.json", legacy['counts']['with_progress_json']),
    ("含 split.json", legacy['counts']['with_split_json']),
    ("含权重或模型 JSON", legacy['counts']['with_weight_or_model_file']),
    ("data/model_optimization_pilot 候选运行", candidate_runs['candidate_run_count']),
])}

早期运行目录缺少完整独立配置的情况较多，不能把目录存在等同于可复现训练。

{len(candidate_runs_list)} 个候选运行中，`dataset_usage_snapshot` 存在 `{dataset_snapshot_count}` 个，摘要复核一致 `{dataset_snapshot_match_count}` 个；合成使用快照存在 `{synthetic_snapshot_count}` 个，摘要复核一致 `{synthetic_snapshot_match_count}` 个。

{candidate_run_table}

## 各任务历史结果

### Foreground

{foreground_table}

候选 v2 的 IoU 提升约 1.27 个百分点，候选 v3 提升约 1.21 个百分点，均低于 2 个百分点门禁；v3 的召回与细线召回更高，但背景误报也更高。三项均未晋级。

### Embedding / Centerline

{embedding_table}

候选 v2 的 `embedding_lr05` 和匹配 IoU 均下降，交叉、密集、长曲线子集也没有通过门禁。

### Curve Tracking

{tracking_table}

候选显著提高了曲线召回和连续性，但把不同曲线错误合并的比率从基线大幅抬高；门禁因此保留了生产基线。

### Curve Count

{count_table}

Ridge 候选虽然提高了 Within-1，但 Exact-K、MAE 和 ECE 均变差，确定性基线仍是更稳妥的默认路径。

### Axis / Coordinate Calibration

{axis_table}

该报告已参与过坐标问题定位，按 Stage 4 报告只能作为诊断结果，不能再作为正式晋级证据。刻度真值覆盖也不完整，尤其 y 轴证据较少。

### Evidence Fusion

当前状态为不可评估。主要阻断：`{evidence_reason}`。生产路径继续使用确定性 Evidence 规则，不能用缺失候选或空指标补齐。

## 历史晋级判断

{promotion_table}

## Stage 10 任务状态

{coverage_table}

## 项目模型资产

{asset_table}

这些项目模型统一带有 `UNVERIFIED` 许可标记，因此即使文件指纹匹配，也不能据此宣称许可或正式发布已通过。主路径缺失但回退路径可解析的资产已在表中标出。

## 候选模型资产分发清单

{release_manifest_summary}

## BandGap 与 MLIP 历史状态

- BandGap：模型、元数据和历史测试文件存在；R²=`{_num((bandgap['model']['metrics'] or {}).get('r2'))}`，MAE=`{_num((bandgap['model']['metrics'] or {}).get('mae'))}` eV。数据许可仍为 `{bandgap.get('license_status')}`，现有测试文件不是新建 Holdout，且模型只使用成分特征。
- MLIP：权重存在={mlip['weight']['exists']}，历史状态=`{mlip.get('status')}`，科学验证={mlip.get('scientific_verified')}。MACE 依赖、Manifest 登记、来源/许可和隔离运行授权仍未闭合，不能因权重存在而视为可运行或已验证。

## 本轮未做的事

- 没有训练或微调任何模型。
- 没有加载权重做推理，也没有重新计算历史指标。
- 没有修改 MatCurvs Train、Validation、Holdout 或 WP9.2 Benchmark。
- 没有启动、停止或重启服务。
- 没有执行 Git add、commit、push、merge、tag。
"""

    config_rows = []
    configs_by_path = {
        item.get("path"): item for item in audit["training_config"]["config_inventory"].get("configs", [])
        if isinstance(item, dict)
    }
    candidate_by_name = {
        item.get("run"): item for item in candidate_runs.get("runs", [])
        if isinstance(item, dict)
    }
    for path, item in sorted(configs_by_path.items()):
        if item.get("kind") != "training":
            continue
        training = item.get("training") if isinstance(item.get("training"), dict) else {}
        dataset = item.get("dataset") if isinstance(item.get("dataset"), dict) else {}
        if isinstance(dataset.get("training_splits"), list):
            split_semantics = "字段声明=" + ",".join(
                str(value) for value in dataset.get("training_splits")
            )
        elif dataset.get("fit_split") or dataset.get("selection_split"):
            split_semantics = (
                f"fit={dataset.get('fit_split') or '—'}; "
                f"select={dataset.get('selection_split') or '—'}"
            )
        else:
            split_semantics = "未声明"
        config_rows.append([
            path,
            item.get("schema_version"),
            split_semantics,
            training.get("optimizer") or training.get("estimator"),
            training.get("learning_rate") or training.get("alpha_grid") or "隐含/不适用",
            item.get("loss") if item.get("loss") is not None else "estimator objective",
        ])
    config_table = _markdown_table(
        ("配置文件", "Schema", "数据划分语义", "优化器/估计器", "LR 或搜索空间", "损失/目标"),
        config_rows,
    )

    runtime = audit["training_config"]["runtime_implementation"]
    runtime_rows = [
        ("Foreground", runtime["foreground"]["model_family"], runtime["foreground"]["optimizer"], runtime["foreground"]["loss_modes"], runtime["foreground"]["selection"]),
        ("Embedding / Centerline", "EmbeddingCenterline / Independent / Precision variants", runtime["embedding"]["optimizer"], runtime["embedding"]["loss"], runtime["embedding"]["selection"]),
        ("Curve Tracking", "Linear pair scorer", "lbfgs", "balanced binary logistic objective", "validation curve LR@0.5 plus tie-breakers"),
        ("Curve Count", "Ridge regression", "closed-form Ridge", "squared error + L2", "validation exact_k_rate"),
        ("BandGap", "RandomForestRegressor", "tree ensemble", "squared error impurity", "fixed existing test file (not independent Holdout)"),
    ]
    runtime_table = _markdown_table(
        ("任务", "模型", "优化器", "损失/目标", "选择依据"),
        runtime_rows,
    )

    finding_rows = []
    for item in audit["training_config"].get("findings", []):
        finding_rows.append([
            item.get("finding_id"),
            item.get("severity"),
            item.get("path"),
            item.get("detail"),
        ])
    finding_table = _markdown_table(
        ("编号", "等级", "位置", "发现"),
        finding_rows,
    )

    fg_defaults = audit["training_config"]["source_inventory"]["scripts"]["scripts/train_l1_foreground.py"].get("argparse_defaults", {})
    emb_defaults = audit["training_config"]["source_inventory"]["scripts"]["scripts/train_l1_embedding.py"].get("argparse_defaults", {})
    bandgap_config = runtime["bandgap"].get("training_config") or {}

    config_md = f"""# WP10.0 训练配置审计

生成时间：`{audit['generated_at']}`  
本报告检查配置声明与当前训练代码是否一致，不修改训练脚本、配置或权重。

## 配置清单

{config_table}

## 当前实现摘要

{runtime_table}

### Foreground 实现

- 模型：`Mask2FormerStyleModel`，MiT-B3 encoder，hidden 256，12 queries，3 decoder layers。
- 优化：AdamW，weight decay `0.05`，脚本默认学习率 `{fg_defaults.get('--lr', {}).get('declared_default')}`，warmup 默认 `{fg_defaults.get('--warmup-epochs', {}).get('declared_default')}`，梯度裁剪 `1.0`。
- 损失：默认 `bce_dice_iou` 为 `0.5*BCE + 0.3*Dice + 0.2*IoU`；另一个模式为 real/synthetic 来源加权的 soft IoU。
- 增强：亮度/对比度/gamma/HSV/噪声/模糊/JPEG，水平翻转，约 ±2° 旋转和 0.94–1.06 缩放。
- 推理与后处理：query、aux 或 fused head 输出概率；治理评测使用阈值 0.5；实例拆分依赖前景门控与聚类。

### Embedding / Centerline 实现

- 优化：AdamW，weight decay `0.05`，脚本默认学习率 `{emb_defaults.get('--lr', {}).get('declared_default')}`，梯度裁剪 `1.0`。
- 损失：前景 union 项 + centerline 项 + embedding pull/push 项 + 可选 Tversky precision 项；默认 embedding/centerline 权重均为 `0.5`，margin 默认 `{emb_defaults.get('--margin', {}).get('declared_default')}`。
- 选择：Validation 的 embedding LR@0.5、centerline F1 或二者加权 composite。
- 评测：前景门控后使用 KMeans 与 Hungarian 匹配；该步骤是评测协议的一部分，不能单独证明真实实例分离能力。

### 线性/树模型实现

- Curve Tracking：`LogisticRegression`，`class_weight=balanced`，`solver=lbfgs`，对同曲线正样本和不同曲线/非相邻负样本训练，输出阈值默认 0.5。
- Curve Count：Ridge 回归，先标准化特征再导出线性权重，按 Validation Exact-K 选择 alpha；输出取整后可选 abstention margin。
- BandGap：{bandgap_config}；输入为 `agent/featurize.py` 的 11 维成分统计，不包含晶体结构、温度、缺陷或实验条件。

## 配置与可复现性发现

{finding_table}

## 判断

- Foreground 和 Embedding 的 JSON 配置文件是说明性配置，不是训练脚本实际读取的配置文件；当前生产候选命令以 CLI 参数和代码默认值为准。
- `['train', 'val']` 容易被误解为“把 Validation 用来训练”。代码实际是用 Train 拟合，Validation 只用于选择 checkpoint，但配置字段应澄清。
- Foreground 配置没有显式记录学习率，实际运行依赖脚本默认值；WP10.1 必须先冻结有效参数，不能事后补写一个看似原始的配置。
- 当前不修改这些历史文件，避免把审计动作变成对历史实验的改写。
"""

    governed = audit["data_lineage"]["governed_matcurvs"]
    synthetic = audit["data_lineage"]["synthetic_training"]
    legacy_datasets = audit["data_lineage"]["legacy_instance_datasets"]
    lineage_rows = [
        ("MatCurvs L1", f"{governed.get('dataset_version')}", f"{governed.get('counts', {}).get('samples_observed')} panels / {governed.get('counts', {}).get('curves')} curves", f"digest match={governed.get('dataset_digest_matches')}"),
        ("MatCurvs L1 splits", "stage4-v1", str(governed.get("counts", {}).get("split_samples")), f"holdout_locked={governed.get('holdout', {}).get('locked')}"),
        ("Synthetic charts", f"{synthetic.get('generator_version')} / seed {synthetic.get('seed')}", f"{synthetic.get('sample_count')} charts / {synthetic.get('curve_count')} curves", f"digest match={synthetic.get('dataset_digest_matches')}"),
        ("BandGap", "existing test split", f"{bandgap['train'].get('expanded_count')} train / {bandgap['test'].get('expanded_count')} test", f"license={bandgap.get('license_status')}"),
    ]
    lineage_table = _markdown_table(
        ("数据集", "版本/生成器", "规模", "完整性/边界"),
        lineage_rows,
    )
    legacy_rows = [
        (
            item.get("name"),
            item.get("schema_version") or "—",
            item.get("split_panel_counts") or {},
            "否" if not item.get("has_dataset_digest") else "是",
        )
        for item in legacy_datasets
    ]
    legacy_table = _markdown_table(
        ("旧实例清单", "Schema", "各 split panel 数", "有统一 dataset_digest"),
        legacy_rows,
    )
    label_rows = [(key, value) for key, value in sorted((governed.get("task_label_counts") or {}).items())]
    label_table = _markdown_table(("task label", "样本数"), label_rows)

    lineage_md = f"""# WP10.0 数据血缘审计

生成时间：`{audit['generated_at']}`  
本报告只读核对现有摘要、清单文件、划分和哈希，不覆盖任何数据或历史验收报告。

## 数据清单

{lineage_table}

## 当前治理数据：MatCurvs L1 `stage4-v1`

- 目录：`data/governance/matcurvs_l1_stage4_v1`
- 样本/曲线：204 / 455；划分：Train 91、Validation 23、Holdout 90（历史报告计数）。
- Holdout 分组数：`{governed.get('counts', {}).get('holdout_groups')}`，锁定值：`{governed.get('holdout', {}).get('locked')}`。
- dataset digest 复核：`{governed.get('dataset_digest_matches')}`；所有声明文件哈希复核：`{governed.get('all_declared_file_hashes_match')}`。
- 可发布标记：`{governed.get('publication_eligible')}`；许可状态为 access-controlled，当前不能当作公开可再分发数据。
- 质量：`{governed.get('quality_counts')}`；审核：`{governed.get('review_status_counts')}`。
- 重复：精确重复组 `{governed.get('duplicate_summary', {}).get('exact_groups')}`，近重复组 `{governed.get('duplicate_summary', {}).get('near_groups')}`；候选训练快照中的跨 split 重复被隔离，而不是改写源划分。

标注任务分布：

{label_table}

当前没有 `legend` 和 `ocr` 任务标签；这两个任务不能从现有 Manifest 直接训练。

## Synthetic 训练数据

- 12,000 张图、44,723 条曲线、125,446 个文件，12 个场景，seed `{synthetic.get('seed')}`。
- generator：`{synthetic.get('generator_version')}`。
- 独立 digest 复核：`{synthetic.get('dataset_digest_matches')}`；数据清单哈希复核：`{synthetic.get('data_manifest_hash_matches')}`。
- 候选 v3 使用的是按场景轮询抽取的 2,000 张子集，快照记录了抽取策略和样本哈希。
- 这是历史训练合成数据，和 WP9.2 的 45 样本独立参考 Benchmark 是两个对象，不能混写。

## 旧实例清单

{legacy_table}

这些旧清单早于统一 `stage4-v1` 治理，Schema、划分和字段并不完全一致；审计中不把它们当作当前治理数据，也不据此重新训练。

## BandGap 数据

- 来源标记：`{bandgap.get('source_note')}`。
- 数据许可状态：`{bandgap.get('license_status')}`；不能把历史服务可用等同于可再分发或可正式训练。
- 训练/测试展开样本数：{bandgap['train'].get('expanded_count')} / {bandgap['test'].get('expanded_count')}；当前文件 SHA-256 与历史审计报告分别匹配：{bandgap['train'].get('hash_matches_report')} / {bandgap['test'].get('hash_matches_report')}。
- 重叠：{bandgap.get('split_overlap')}。共享化学式可能对应不同 mp-id/晶型，只能作为 warning，不能直接判成泄漏。
- 现有测试文件是历史独立测试切分，不是 WP10 新锁定的 Holdout。

## 划分和复用边界

- WP9.2 的三层 Reference Benchmark 与 MatCurvs 训练数据是独立对象。
- 历史 Round 2 Holdout 已被消耗，禁止复用、调参或晋级。
- Stage 4 的多项历史候选已在锁定 Holdout 上评估过；WP10 新候选不应在这份已用于历史决策的集合上调参。
- Axis 报告在坐标问题定位后只能作诊断，不应当作正式晋级证据。
- WP10.0 没有修改 Holdout、数据版本或任何历史报告。
"""

    priority_rows = [
        (
            item.get("priority"),
            item.get("task"),
            item.get("decision"),
            item.get("proposed_action"),
        )
        for item in audit["optimization_priorities"]
    ]
    priority_table = _markdown_table(
        ("优先级", "事项", "决定", "建议动作"),
        priority_rows,
    )
    detail_sections = []
    for item in audit["optimization_priorities"]:
        evidence = "\n".join(f"  - {entry}" for entry in item.get("evidence") or [])
        detail_sections.append(
            f"### {item.get('priority')} — {item.get('task')}\n\n"
            f"{evidence}\n\n"
            f"- 建议：{item.get('proposed_action')}\n"
            f"- 禁止/边界：{item.get('avoid') or item.get('stop_condition') or '以 WP10.1 冻结结果为准。'}\n"
        )

    priority_md = f"""# WP10.0 优化优先级

生成时间：`{audit['generated_at']}`  
这些优先级来自本轮读取的历史证据，不来自提前训练后的反向解释。

## 总表

{priority_table}

## 逐项依据

{chr(10).join(detail_sections)}

## 接下来必须遵守的顺序

1. 先完成 WP10.1，冻结真正可复现的 Baseline、有效配置、数据/权重指纹、推理与后处理参数。
2. 再按 WP10.2 审阅上述优先级；不要把所有任务一起训练。
3. 新候选只使用允许的 Train/Validation 选择参数，并使用新的独立评测层做最终判断。
4. 没有外部授权、独立参考或人工证据时，保持 deterministic baseline、`needs_review`、`blocked` 状态。
5. WP10.0 到此停止；不自动启动 WP10.1，不宣布任何模型晋级或发布就绪。
"""

    return {
        "WP10_0_MODEL_HISTORY_AUDIT.md": history_md,
        "WP10_0_TRAINING_CONFIG_AUDIT.md": config_md,
        "WP10_0_DATA_LINEAGE_AUDIT.md": lineage_md,
        "WP10_0_OPTIMIZATION_PRIORITY.md": priority_md,
    }


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def write_wp10_0_audit(project_root: str | Path, audit_dir: str | Path) -> dict[str, Any]:
    root = Path(project_root).expanduser().resolve()
    destination = Path(audit_dir).expanduser().resolve()
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(f"audit path exists and is not a directory: {destination}")
        if any(destination.iterdir()):
            raise FileExistsError(f"audit directory already exists and is not empty: {destination}")

    audit = build_wp10_0_audit(root)
    reports = render_reports(audit)
    destination.mkdir(parents=True, exist_ok=True)
    _write_json(destination / "WP10_0_AUDIT.json", audit)
    for filename, text in reports.items():
        _write_text(destination / filename, text)

    candidate_paths = [
        path for path in destination.iterdir()
        if path.is_file() and path.name not in {"ARTIFACT_MANIFEST.json", "SHA256SUMS"}
    ]
    for relative in (
        "matcurvs_patch/model_optimization/model_history_audit.py",
        "scripts/run_wp10_0_model_history_audit.py",
        "agent/tests/test_wp10_0_model_history_audit.py",
    ):
        source_path = root / relative
        if source_path.is_file():
            candidate_paths.append(source_path)

    def artifact_path(path: Path) -> str:
        for base in (root, destination):
            try:
                return path.resolve().relative_to(base.resolve()).as_posix()
            except ValueError:
                continue
        return path.name

    unique_paths = sorted(
        {path.resolve(): path for path in candidate_paths}.values(),
        key=artifact_path,
    )
    artifacts = [
        {
            "path": artifact_path(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in unique_paths
    ]
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "stage": STAGE,
        "generated_at": audit["generated_at"],
        "artifacts": artifacts,
        "artifact_count": len(artifacts),
    }
    _write_json(destination / "ARTIFACT_MANIFEST.json", manifest)
    all_for_sums = artifacts + [{
        "path": artifact_path(destination / "ARTIFACT_MANIFEST.json"),
        "sha256": sha256_file(destination / "ARTIFACT_MANIFEST.json"),
    }]
    _write_text(
        destination / "SHA256SUMS",
        "\n".join(f"{item['sha256']}  {item['path']}" for item in all_for_sums),
    )
    return {
        "ok": bool(audit["acceptance"]["wp10_0_audit_complete"]),
        "audit_dir": str(destination),
        "artifact_count": len(artifacts),
        "finding_count": audit["training_config"]["finding_count"],
        "priority_count": len(audit["optimization_priorities"]),
        "validation_results": audit["validation_results"],
        "release_ready": False,
    }


def audit_dir_name(timestamp: datetime | None = None) -> str:
    stamp = (timestamp or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"wp10_0_model_history_audit_{stamp}"

