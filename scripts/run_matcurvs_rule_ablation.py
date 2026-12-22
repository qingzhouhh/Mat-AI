#!/usr/bin/env python3
"""Run isolated Hold90 rule ablations and reject non-beneficial rules.

Each profile runs the normal evaluator in fresh shard processes. Tracking
profiles skip the separate auto-K pass; explicit auto-K profiles keep it. The
runner merges shards, compares every profile with the locked baseline, and
reports the marginal effect of enabling one rule relative to the same code with
that rule disabled.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.matcurvs_eval_gate import (  # noqa: E402
    AUTO_K_METRICS,
    compare_metric_maps,
    compare_tracking_to_baseline,
    auto_k_metrics_from_report,
    rule_gain,
    tracking_metrics_from_report,
)
from mcp_servers.curve_tracking_utils import (  # noqa: E402
    EXPERIMENTAL_RULES,
    EXPERIMENTAL_RULES_ENV,
    KNOWN_ABLATION_RULES,
)


DATA_ROOT = Path(
    os.environ.get(
        "MATCURVS_DATA_ROOT",
        str(ROOT / "data" / "matcurvs_l1"),
    )
)
DEFAULT_BASELINE = Path(
    os.environ.get(
        "MATCURVS_BASELINE",
        str(ROOT / "eval" / "baselines" / "matcurvs_hold90_locked_baseline_v1.json"),
    )
)
EVALUATOR = ROOT / "scripts" / "evaluate_agent_hybrid_hold90.py"


PROFILES: dict[str, dict[str, Any]] = {
    "current": {"mode": "tracking", "disabled": []},
    "without_occlusion_bridging": {
        "mode": "tracking",
        "disabled": ["occlusion_bridging"],
        "rule": "occlusion_bridging",
    },
    "without_tangent_identity": {
        "mode": "tracking",
        "disabled": ["tangent_identity"],
        "rule": "tangent_identity",
    },
    "without_global_cluster_assignment": {
        "mode": "tracking",
        "disabled": ["global_cluster_assignment"],
        "rule": "global_cluster_assignment",
    },
    "without_endpoint_recovery": {
        "mode": "tracking",
        "disabled": ["endpoint_recovery"],
        "rule": "endpoint_recovery",
    },
    "without_steep_segment_densification": {
        "mode": "tracking",
        "disabled": ["steep_segment_densification"],
        "rule": "steep_segment_densification",
    },
    "without_connection_scorer": {
        "mode": "tracking",
        "disabled": ["connection_scorer"],
        "rule": "connection_scorer",
    },
    "without_label_hungarian": {
        "mode": "tracking",
        "disabled": ["label_hungarian"],
        "rule": "label_hungarian",
        "accuracy_gt_available": False,
    },
    "auto_k_current": {"mode": "auto-k", "disabled": []},
    "without_auto_k_arbiter": {
        "mode": "auto-k",
        "disabled": ["auto_k_arbiter"],
        "rule": "auto_k_arbiter",
    },
}

DEFAULT_SELECTION = [
    "current",
    "without_occlusion_bridging",
    "without_tangent_identity",
    "without_global_cluster_assignment",
    "without_endpoint_recovery",
    "without_steep_segment_densification",
    "without_connection_scorer",
    "auto_k_current",
    "without_auto_k_arbiter",
]


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected JSON object")
    return payload


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _evaluator_command(
    *,
    profile_name: str,
    profile: dict[str, Any],
    output: Path,
    shard_index: int,
    shard_count: int,
    args: argparse.Namespace,
    merge_inputs: list[Path] | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(EVALUATOR),
        "--data-root",
        str(args.data_root),
        "--hold",
        str(args.hold),
        "--output",
        str(output),
        "--run-id",
        f"ablation_{profile_name}",
    ]
    if merge_inputs is None:
        command.extend([
            "--shard-index",
            str(shard_index),
            "--shard-count",
            str(shard_count),
        ])
    else:
        command.append("--merge-inputs")
        command.extend(str(path) for path in merge_inputs)
    if profile["mode"] == "tracking":
        command.append("--no-auto-k")
    for rule in profile.get("disabled") or []:
        command.extend(["--disable-rule", rule])
    return command


def _profile_environment(
    profile: dict[str, Any],
    artifact_root: Path,
) -> dict[str, str]:
    """Build the isolated environment used by one controlled ablation profile."""
    disabled_for_profile = set(profile.get("disabled") or [])
    return {
        "MATCURVS_OUTPUT_ROOT": str(artifact_root),
        EXPERIMENTAL_RULES_ENV: ",".join(
            sorted(EXPERIMENTAL_RULES - disabled_for_profile)
        ),
    }


def _run_command(
    command: list[str],
    *,
    label: str,
    env_extra: dict[str, str] | None = None,
) -> None:
    environment = os.environ.copy()
    if env_extra:
        environment.update(env_extra)
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        env=environment,
        text=True,
        capture_output=True,
    )
    if completed.returncode == 0:
        return
    tail = "\n".join((completed.stdout + "\n" + completed.stderr).splitlines()[-30:])
    raise RuntimeError(
        f"{label} failed with exit code {completed.returncode}\n{tail}"
    )


def _run_profile(
    name: str,
    profile: dict[str, Any],
    *,
    args: argparse.Namespace,
) -> Path:
    profile_dir = args.output_dir / name
    profile_dir.mkdir(parents=True, exist_ok=True)
    merged_path = profile_dir / "merged.json"
    # Controlled ablations compare the experimental rule enabled in "current"
    # against the same code with that rule explicitly disabled. Production
    # leaves the rule off unless an operator sets this opt-in themselves.
    profile_env = _profile_environment(
        profile,
        profile_dir / "artifacts",
    )
    if args.resume and merged_path.is_file():
        print(f"[resume] {name}: {merged_path}", flush=True)
        return merged_path

    shard_paths = [profile_dir / f"shard_{index}.json" for index in range(args.shards)]
    pending: list[tuple[int, Path]] = []
    for index, path in enumerate(shard_paths):
        if args.resume and path.is_file():
            continue
        pending.append((index, path))

    if args.dry_run:
        for index, path in pending:
            command = _evaluator_command(
                profile_name=name,
                profile=profile,
                output=path,
                shard_index=index,
                shard_count=args.shards,
                args=args,
            )
            print(" ".join(command))
        return merged_path

    with ThreadPoolExecutor(max_workers=max(1, args.max_parallel)) as pool:
        futures = {}
        for index, path in pending:
            command = _evaluator_command(
                profile_name=name,
                profile=profile,
                output=path,
                shard_index=index,
                shard_count=args.shards,
                args=args,
            )
            future = pool.submit(
                _run_command,
                command,
                label=f"{name}/shard_{index}",
                env_extra=profile_env,
            )
            futures[future] = index
        for future in as_completed(futures):
            future.result()
            print(f"[done] {name}: shard {futures[future]}", flush=True)

    merge_command = _evaluator_command(
        profile_name=name,
        profile=profile,
        output=merged_path,
        shard_index=0,
        shard_count=args.shards,
        args=args,
        merge_inputs=shard_paths,
    )
    _run_command(merge_command, label=f"{name}/merge", env_extra=profile_env)
    print(f"[done] {name}: {merged_path}", flush=True)
    return merged_path


def _auto_k_gain(
    current_report: dict[str, Any],
    disabled_report: dict[str, Any],
) -> dict[str, Any]:
    current = auto_k_metrics_from_report(current_report)
    disabled = auto_k_metrics_from_report(disabled_report)
    if current is None or disabled is None:
        return {"retain_rule": False, "reason": "auto_k_metrics_unavailable"}
    comparison = compare_metric_maps(current, disabled, AUTO_K_METRICS)
    gains = {
        name: float(item["gain"])
        for name, item in comparison["checks"].items()
        if item.get("gain") is not None
    }
    improved = [name for name, delta in gains.items() if delta > 1e-9]
    regressed = [name for name, delta in gains.items() if delta < -1e-9]
    return {
        "gains_when_enabled": gains,
        "improved_metrics": improved,
        "regressed_metrics": regressed,
        "has_any_gain": bool(improved),
        "has_any_regression": bool(regressed),
        "retain_rule": bool(improved) and not regressed,
    }


def _tracking_rule_activations(report: dict[str, Any]) -> dict[str, int]:
    """Return rule-trigger counts observed in one tracking report."""
    activity = (report.get("metrics") or {}).get("tracking_rule_activity") or {}
    if not isinstance(activity, dict):
        activity = {}
    assignment_methods = activity.get("assignment_methods") or {}
    assignment_count = int(
        activity.get("global_cluster_assignment_curves") or 0
    )
    if not assignment_count and isinstance(assignment_methods, dict):
        # Backward compatibility for reports written before the explicit
        # activation counter was added.  Count only the enabled Hungarian
        # route; greedy fallback records are not evidence that the rule ran.
        assignment_count = int(
            assignment_methods.get("hungarian_velocity_with_shared_crossing") or 0
        )
    return {
        "occlusion_bridging": int(activity.get("occlusion_bridges") or 0),
        "tangent_identity": int(activity.get("tangent_repairs") or 0),
        "endpoint_recovery": int(
            activity.get("endpoint_recovery_applied_curves") or 0
        ),
        "steep_segment_densification": int(
            activity.get("steep_segment_gaps_densified") or 0
        ),
        "connection_scorer": int(
            activity.get("connection_model_curves") or 0
        ),
        "global_cluster_assignment": assignment_count,
    }


def _auto_k_arbiter_activations(report: dict[str, Any]) -> dict[str, int]:
    """Return auto-K arbiter execution and override counts for one report."""
    metrics = (report.get("metrics") or {}).get("five_segment_summary") or {}
    auto_k = (metrics.get("auto_k") or {}).get("metrics") or {}
    if not isinstance(auto_k, dict):
        return {"evaluated": 0, "overrides": 0}
    return {
        "evaluated": int(auto_k.get("arbiter_evaluated_panels") or 0),
        "overrides": int(auto_k.get("arbiter_overrides") or 0),
    }


def _auto_k_non_gain_reason(activations: dict[str, int]) -> str:
    """Explain a non-gaining auto-K rule without conflating execution/effect."""
    if activations.get("evaluated", 0) <= 0:
        return "rule_not_exercised_on_hold90"
    if activations.get("overrides", 0) <= 0:
        return "arbiter_evaluated_without_override"
    return "activated_without_net_metric_gain"


def _analyze(
    selected: list[str],
    reports: dict[str, dict[str, Any]],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    baseline_tracking = dict((baseline.get("tracking_oracle_k") or {}).get("metrics") or {})
    baseline_auto_k = dict((baseline.get("automatic_k") or {}).get("metrics") or {})
    profile_results: dict[str, Any] = {}
    for name in selected:
        report = reports[name]
        profile = PROFILES[name]
        if profile["mode"] == "tracking":
            profile_results[name] = {
                "metrics": tracking_metrics_from_report(report),
                "locked_v92_gate": compare_tracking_to_baseline(report, baseline_tracking),
                "rule_activations": _tracking_rule_activations(report),
            }
        else:
            auto_metrics = auto_k_metrics_from_report(report)
            profile_results[name] = {
                "metrics": auto_metrics or {},
                "locked_v93_gate": (
                    compare_metric_maps(auto_metrics, baseline_auto_k, AUTO_K_METRICS)
                    if auto_metrics is not None else {"passed": False, "missing_metrics": list(AUTO_K_METRICS)}
                ),
                "auto_k_arbiter_activations": _auto_k_arbiter_activations(report),
            }

    rule_decisions: dict[str, Any] = {}
    for name in selected:
        profile = PROFILES[name]
        rule = profile.get("rule")
        if not rule:
            continue
        if profile["mode"] == "tracking":
            if "current" not in reports:
                rule_decisions[rule] = {"retain_rule": False, "reason": "current_profile_missing"}
                continue
            if profile.get("accuracy_gt_available") is False:
                rule_decisions[rule] = {
                    "retain_rule": False,
                    "reason": "hold90_has_no_legend_binding_ground_truth",
                    "requires_separate_calibration_set": True,
                }
                continue
            rule_decisions[rule] = rule_gain(
                tracking_metrics_from_report(reports["current"]),
                tracking_metrics_from_report(reports[name]),
            )
            activation = _tracking_rule_activations(reports["current"]).get(rule)
            rule_decisions[rule]["activation_count"] = activation
            if activation is not None and not rule_decisions[rule].get("has_any_gain"):
                rule_decisions[rule]["reason"] = (
                    "rule_not_exercised_on_hold90"
                    if activation == 0
                    else "activated_without_net_metric_gain"
                )
        else:
            if "auto_k_current" not in reports:
                rule_decisions[rule] = {"retain_rule": False, "reason": "auto_k_current_profile_missing"}
                continue
            rule_decisions[rule] = _auto_k_gain(
                reports["auto_k_current"],
                reports[name],
            )
            activations = _auto_k_arbiter_activations(reports["auto_k_current"])
            rule_decisions[rule]["evaluation_count"] = activations["evaluated"]
            rule_decisions[rule]["activation_count"] = activations["overrides"]
            rule_decisions[rule]["override_count"] = activations["overrides"]
            if not rule_decisions[rule].get("has_any_gain"):
                rule_decisions[rule]["reason"] = _auto_k_non_gain_reason(
                    activations
                )

    return {
        "schema_version": "mat-ai/matcurvs-rule-ablation/v1",
        "profiles": selected,
        "profile_results": profile_results,
        "rule_decisions": rule_decisions,
        "promotion_policy": {
            "locked_v92_tracking_gate_must_pass": True,
            "rule_requires_any_gain_and_no_regression": True,
            "label_binding_requires_separate_ground_truth": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument(
        "--hold",
        type=Path,
        default=DATA_ROOT / "leakage_clean_hold.txt",
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument(
        "--profile",
        action="append",
        choices=sorted(PROFILES),
        default=[],
        help="run only selected profiles; repeat for multiple profiles",
    )
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.shards < 1:
        parser.error("--shards must be positive")
    args.output_dir = args.output_dir.resolve()
    args.data_root = args.data_root.resolve()
    args.hold = args.hold.resolve()
    args.baseline = args.baseline.resolve()

    selected = list(dict.fromkeys(args.profile or DEFAULT_SELECTION))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict[str, Any]] = {}
    for name in selected:
        merged = _run_profile(name, PROFILES[name], args=args)
        if not args.dry_run:
            reports[name] = _read_json(merged)

    if args.dry_run:
        return
    baseline = _read_json(args.baseline)
    summary = _analyze(selected, reports, baseline)
    _atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
