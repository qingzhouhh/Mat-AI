#!/usr/bin/env python3
"""Validate dataset provenance, split isolation, and the locked holdout set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.validation import validate_governance_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--skip-source-assets", action="store_true")
    parser.add_argument("--skip-image-quality", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = validate_governance_dataset(
        args.output_dir,
        data_root=args.data_root,
        verify_source_assets=not args.skip_source_assets,
        verify_image_quality=not args.skip_image_quality,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        status = "PASS" if result["ok"] else "FAIL"
        print(
            f"{status}: {result['checked'].get('samples', 0)} samples, "
            f"{result['failure_count']} errors, {result['warning_count']} warnings"
        )
        for error in result["errors"]:
            print(f"ERROR {error['code']}: {error['message']}")
        for warning in result["warnings"]:
            print(f"WARN  {warning['code']}: {warning['message']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
