#!/usr/bin/env python3
"""Fail a MatCurvs candidate when it does not beat the locked Hold90 baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.matcurvs_eval_gate import (  # noqa: E402
    compare_auto_k_to_baseline,
    compare_tracking_to_baseline,
)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _coverage_check(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    hold = baseline.get("hold") if isinstance(baseline.get("hold"), dict) else {}
    metrics = candidate.get("metrics") if isinstance(candidate.get("metrics"), dict) else {}
    expected_panels = int(hold.get("panels") or 0)
    expected_curves = int(hold.get("curves_gt") or 0)
    checks = {
        "panel_manifest_path": (
            str(candidate.get("panel_manifest") or "")
            == str(hold.get("panel_manifest") or "")
        ),
        "panels_expected": int(metrics.get("panels_expected") or 0) == expected_panels,
        "panels_valid": int(metrics.get("panels_valid") or 0) == expected_panels,
        "errors_zero": int(metrics.get("errors") or 0) == 0,
        "curves_gt": int(metrics.get("curves_gt") or 0) == expected_curves,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _manifest_check(baseline: dict[str, Any]) -> dict[str, Any]:
    hold = baseline.get("hold") if isinstance(baseline.get("hold"), dict) else {}
    manifest = Path(str(hold.get("panel_manifest") or ""))
    expected_hash = str(hold.get("manifest_sha256") or "")
    if not manifest.is_file():
        return {
            "passed": True,
            "skipped": True,
            "reason": "panel_manifest_not_available_on_this_host",
            "path": str(manifest),
        }
    actual_hash = _sha256(manifest)
    return {
        "passed": actual_hash == expected_hash,
        "skipped": False,
        "expected_sha256": expected_hash,
        "actual_sha256": actual_hash,
        "path": str(manifest),
    }


def evaluate_gate(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    scope: str,
) -> dict[str, Any]:
    coverage = _coverage_check(candidate, baseline)
    manifest = _manifest_check(baseline)
    result: dict[str, Any] = {
        "schema_version": "mat-ai/matcurvs-regression-gate-result/v1",
        "scope": scope,
        "baseline_lock": baseline.get("locked_at"),
        "coverage": coverage,
        "manifest": manifest,
    }
    passed = bool(coverage["passed"] and manifest["passed"])
    if scope in {"tracking", "all"}:
        tracking_baseline = baseline.get("tracking_oracle_k") or {}
        tracking = compare_tracking_to_baseline(
            candidate,
            dict(tracking_baseline.get("metrics") or {}),
        )
        result["tracking"] = tracking
        passed = passed and bool(tracking["passed"])
    if scope in {"auto-k", "all"}:
        auto_baseline = baseline.get("automatic_k") or {}
        auto_k = compare_auto_k_to_baseline(
            candidate,
            dict(auto_baseline.get("metrics") or {}),
        )
        result["automatic_k"] = auto_k
        passed = passed and bool(auto_k["passed"])
    result["passed"] = passed
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--scope",
        choices=("tracking", "auto-k", "all"),
        default="tracking",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_gate(
        _read_json(args.candidate),
        _read_json(args.baseline),
        scope=args.scope,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
