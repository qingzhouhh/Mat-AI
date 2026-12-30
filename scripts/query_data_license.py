#!/usr/bin/env python3
"""Query redistribution status for a local dataset source."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.licenses import (
    get_license_record,
    license_registry_snapshot,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="registered source name; omit to list all")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = (
        get_license_record(args.source)
        if args.source
        else license_registry_snapshot()
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    elif args.source:
        print(f"{result['source']}: {result['license_status']} / {result['redistribution']}")
        if result.get("official_url"):
            print(result["official_url"])
        print(result["notes"])
    else:
        for source, record in result["sources"].items():
            print(f"{source}: {record['license_status']} / {record['redistribution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
