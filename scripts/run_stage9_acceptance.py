#!/usr/bin/env python3
"""Audit local material data assets and build the external source registry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.asset_registry import (  # noqa: E402
    run_stage9_acceptance,
    write_stage9_reports,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "reports" / "stage9")
    parser.add_argument(
        "--registry-path",
        type=Path,
        default=ROOT / "data" / "external" / "registry" / "external_dataset_registry.json",
    )
    parser.add_argument("--no-write-registry", action="store_true")
    parser.add_argument(
        "--require-ingested-datasets",
        action="store_true",
        help="Return non-zero unless an external source has completed audited ingestion.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    registry_path = None if args.no_write_registry else args.registry_path
    report = run_stage9_acceptance(
        root,
        catalog_path=args.catalog,
        write_registry=not args.no_write_registry,
        registry_path=registry_path,
    )
    written = write_stage9_reports(report, args.output_dir, registry_path=registry_path)
    report["written_files"] = written
    write_stage9_reports(report, args.output_dir, registry_path=None)

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"status={report.get('status')} ok={report.get('ok')} "
            f"downloads_performed={report.get('downloads_performed')} reports={args.output_dir}"
        )
        for requirement in report.get("requirements") or []:
            print(f"{str(requirement.get('status')):>21} {requirement.get('id')}: {requirement.get('detail')}")
    ok = bool(report.get("ok"))
    if args.require_ingested_datasets:
        ok = ok and report.get("status") == "verified"
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
