"""Command-line adapters for the versioned pseudo-label workflow."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    read_jsonl,
    write_json,
)
from matcurvs_patch.pseudolabels.calibration import calibrate_policy
from matcurvs_patch.pseudolabels.contracts import PseudoLabelError
from matcurvs_patch.pseudolabels.policy import load_policy, write_policy
from matcurvs_patch.pseudolabels.workflow import (
    build_pseudo_label_version,
    load_holdout_protection,
    record_review_decisions,
    rollback_pseudo_label_version,
    validate_pseudo_label_version,
)


def _error_payload(exc: BaseException) -> dict[str, Any]:
    code = str(getattr(exc, "code", "") or "pseudo_label_error")
    return {
        "ok": False,
        "error": {
            "code": code,
            "message": str(exc),
        },
    }


def _print_error(exc: BaseException, *, json_output: bool) -> int:
    payload = _error_payload(exc)
    if json_output:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        error = payload["error"]
        print(f"ERROR {error['code']}: {error['message']}", file=sys.stderr)
    return 2


def _load_review_rows(paths: Sequence[str | Path]) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"review input not found: {path}")
        if path.suffix.lower() == ".jsonl":
            payload_rows: Any = read_jsonl(path)
        else:
            payload = read_json(path)
            if isinstance(payload, Mapping):
                if isinstance(payload.get("reviews"), list):
                    payload_rows = payload["reviews"]
                elif isinstance(payload.get("records"), list):
                    payload_rows = payload["records"]
                else:
                    payload_rows = [payload]
            elif isinstance(payload, list):
                payload_rows = payload
            else:
                raise PseudoLabelError(
                    "review_payload_invalid",
                    f"{path}: expected an object, list, reviews array, or records array",
                )
        for index, row in enumerate(payload_rows, start=1):
            if not isinstance(row, Mapping):
                raise PseudoLabelError(
                    "review_event_not_object",
                    f"{path}: review {index} is not an object",
                )
            rows.append(row)
    if not rows:
        raise PseudoLabelError(
            "review_input_empty",
            "at least one review event is required",
        )
    return rows


def calibrate_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate an automatic-accept threshold on validation candidates.",
    )
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--base-policy", required=True)
    parser.add_argument("--holdout", nargs="*", default=[])
    parser.add_argument("--output-policy", required=True)
    parser.add_argument("--report")
    parser.add_argument("--target-precision", type=float, default=0.95)
    parser.add_argument("--min-validation-groups", type=int, default=10)
    parser.add_argument("--min-accepted-groups", type=int, default=1)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        base_policy = load_policy(args.base_policy)
        holdout_samples, holdout_groups, _holdout_sources = load_holdout_protection(
            args.holdout
        )
        calibrated, report = calibrate_policy(
            args.candidates,
            args.truth,
            base_policy,
            target_precision=args.target_precision,
            min_validation_groups=args.min_validation_groups,
            min_accepted_groups=args.min_accepted_groups,
            holdout_sample_ids=holdout_samples,
            holdout_group_ids=holdout_groups,
        )
        output_path = Path(args.output_policy).expanduser().resolve()
        write_policy(output_path, calibrated)
        if args.report:
            write_json(Path(args.report).expanduser().resolve(), report)
        result = {
            "ok": True,
            "policy_path": str(output_path),
            "policy_sha256": calibrated.digest(),
            "policy_mode": calibrated.mode,
            "accept_threshold": calibrated.accept_threshold,
            "threshold_kind": "decision_score_not_probability",
            "result": report["result"],
            "report_path": (
                str(Path(args.report).expanduser().resolve())
                if args.report
                else None
            ),
        }
    except (PseudoLabelError, FileNotFoundError, OSError, ValueError) as exc:
        return _print_error(exc, json_output=args.json)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"calibrated policy: {result['policy_path']}")
        print(f"accept threshold: {result['accept_threshold']:.6f}")
        print(f"validation precision: {result['result']['achieved_precision']:.6f}")
        print(f"coverage: {result['result']['coverage']:.6f}")
    return 0


def build_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build an immutable, reviewable pseudo-label version.",
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--candidates", nargs="+", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--holdout", nargs="+", required=True)
    parser.add_argument("--version-id")
    parser.add_argument("--no-activate", action="store_true")
    parser.add_argument("--created-at")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        result = build_pseudo_label_version(
            args.root,
            args.candidates,
            load_policy(args.policy),
            version_id=args.version_id,
            holdout_paths=args.holdout,
            activate=not args.no_activate,
            created_at=args.created_at,
        )
    except (PseudoLabelError, FileNotFoundError, OSError, ValueError) as exc:
        return _print_error(exc, json_output=args.json)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"built {result['version_id']} at {result['version_dir']}")
        print(f"grades: {result['grade_counts']}")
        print(f"statuses: {result['status_counts']}")
        print(f"training eligible: {result['training_eligible_count']}")
    return 0


def review_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Append human review decisions and rebuild training export.",
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--review", nargs="+", required=True)
    parser.add_argument("--allow-inactive", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        rows = _load_review_rows(args.review)
        result = record_review_decisions(
            args.root,
            args.version,
            rows,
            require_active=not args.allow_inactive,
        )
    except (PseudoLabelError, FileNotFoundError, OSError, ValueError) as exc:
        return _print_error(exc, json_output=args.json)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"version: {result['version_id']}")
        print(f"new review events: {result['added_events']}")
        print(f"skipped duplicates: {result['skipped_duplicate_events']}")
        print(f"training eligible: {result['training_eligible_count']}")
    return 0


def validate_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate pseudo-label hashes, arbitration, reviews, and holdout isolation.",
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--version")
    parser.add_argument("--allow-inactive", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        result = validate_pseudo_label_version(
            args.root,
            version_id=args.version,
            require_active=not args.allow_inactive,
        )
    except (PseudoLabelError, FileNotFoundError, OSError, ValueError) as exc:
        return _print_error(exc, json_output=args.json)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        print(
            f"{status}: version={result.get('version_id')} "
            f"decisions={result.get('checked', {}).get('decisions', 0)} "
            f"training_eligible={result.get('checked', {}).get('training_eligible', 0)}"
        )
        for error in result.get("errors", []):
            print(f"ERROR {error['code']}: {error['message']}")
    return 0 if result["ok"] else 1


def rollback_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Switch the active pseudo-label version after validating the target.",
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--reason", default="rollback")
    parser.add_argument("--created-at")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        result = rollback_pseudo_label_version(
            args.root,
            args.version,
            reason=args.reason,
            created_at=args.created_at,
        )
    except (PseudoLabelError, FileNotFoundError, OSError, ValueError) as exc:
        return _print_error(exc, json_output=args.json)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"active version: {result['active_version']}")
        print(f"previous version: {result['previous_version']}")
        print(f"changed: {result['changed']}")
    return 0
