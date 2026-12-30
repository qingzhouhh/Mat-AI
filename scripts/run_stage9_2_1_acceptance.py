#!/usr/bin/env python3
"""Run the phase 9.2.1 external-source review without downloading data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import read_json  # noqa: E402
from matcurvs_patch.data_governance.external_source_review import (  # noqa: E402
    build_stage9_2_1_reports,
    merge_external_source_reviews_into_registry,
    validate_external_source_reviews,
    verify_protected_baselines,
    write_stage9_2_1_reports,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--reviews",
        type=Path,
        default=ROOT
        / "configs"
        / "data_governance"
        / "external_source_reviews.v1.json",
    )
    parser.add_argument(
        "--registry-path",
        type=Path,
        default=ROOT
        / "data"
        / "external"
        / "registry"
        / "external_dataset_registry.json",
    )
    parser.add_argument(
        "--base-registry",
        type=Path,
        help=(
            "Read-only registry baseline used for the update record; defaults to "
            "the phase 9.1 registry snapshot when present."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "reports" / "stage9_2_1",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and build reports without writing files.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    reviews_path = args.reviews.expanduser().resolve()
    registry_path = args.registry_path.expanduser().resolve()
    default_base = (
        root
        / "data"
        / "external"
        / "registry"
        / "stage9_1_external_dataset_registry.json"
    )
    base_registry_path = (
        args.base_registry.expanduser().resolve()
        if args.base_registry
        else default_base.resolve()
        if default_base.is_file()
        else registry_path
    )
    output_dir = args.output_dir.expanduser().resolve()

    reviews = read_json(reviews_path)
    validation = validate_external_source_reviews(reviews)
    if not validation["ok"]:
        payload: dict[str, Any] = {
            "ok": False,
            "phase": "9.2.1",
            "status": "invalid_review_contract",
            "errors": validation["errors"],
            "warnings": validation["warnings"],
        }
        _print_result(payload, as_json=args.as_json)
        return 2

    protected = verify_protected_baselines(root, reviews)
    if not protected["ok"]:
        payload = {
            "ok": False,
            "phase": "9.2.1",
            "status": "protected_asset_mismatch",
            "protected_asset_verification": protected,
        }
        _print_result(payload, as_json=args.as_json)
        return 3

    base_registry = read_json(base_registry_path)
    updated_registry = merge_external_source_reviews_into_registry(
        base_registry,
        reviews,
        validation=validation,
    )
    if not updated_registry.get("ok"):
        payload = {
            "ok": False,
            "phase": "9.2.1",
            "status": "registry_update_failed",
            "errors": updated_registry.get("errors") or [],
        }
        _print_result(payload, as_json=args.as_json)
        return 4

    reports = build_stage9_2_1_reports(
        root,
        reviews,
        base_registry,
        updated_registry,
        base_registry_path=base_registry_path,
        validation=validation,
        protected_baselines=protected,
    )
    acceptance = reports["stage9_2_1_acceptance"]
    if not acceptance.get("ok"):
        payload = {
            "ok": False,
            "phase": "9.2.1",
            "status": acceptance.get("status"),
            "failed_checks": acceptance.get("failed_checks") or [],
        }
        _print_result(payload, as_json=args.as_json)
        return 5

    written: dict[str, str] = {}
    if not args.dry_run:
        written = write_stage9_2_1_reports(
            reports,
            output_dir,
            project_root=root,
            registry_path=registry_path,
            reviews_path=reviews_path,
        )

    payload = {
        "ok": True,
        "phase": "9.2.1",
        "status": acceptance["status"],
        "dry_run": args.dry_run,
        "downloads_performed": False,
        "training_started": False,
        "holdout_modified": False,
        "release_ready": False,
        "release_manifest": False,
        "next_phase_started": False,
        "user_review_required": True,
        "output_dir": str(output_dir),
        "registry_path": str(registry_path),
        "base_registry_path": str(base_registry_path),
        "source_count": acceptance["summary"]["source_count"],
        "right_components_pending_review": acceptance["summary"][
            "right_components_pending_review"
        ],
        "written_files": written,
    }
    _print_result(payload, as_json=args.as_json)
    return 0


def _print_result(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(
        f"phase={payload.get('phase')} status={payload.get('status')} "
        f"ok={payload.get('ok')} downloads_performed="
        f"{payload.get('downloads_performed', False)}"
    )
    if payload.get("errors"):
        for error in payload["errors"]:
            print(f"error: {error}")
    if payload.get("failed_checks"):
        print("failed_checks=" + ", ".join(payload["failed_checks"]))
    if payload.get("written_files"):
        print(f"written_files={len(payload['written_files'])}")


if __name__ == "__main__":
    raise SystemExit(main())
