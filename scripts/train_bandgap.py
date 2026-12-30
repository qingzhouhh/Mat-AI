#!/usr/bin/env python3
"""Train the deterministic composition-only BandGap baseline.

The source parquet files contain Materials Project-derived band gaps.  The
default output remains ``models/`` for compatibility.  Pass ``--output-dir`` to
write an isolated candidate without replacing the production model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_services.bandgap import train_bandgap_candidate  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Model output directory. Defaults to <root>/models; use a separate "
            "directory for reproducible candidate training."
        ),
    )
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--test-data", type=Path)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)

    report = train_bandgap_candidate(
        args.root,
        args.output_dir,
        train_path=args.train_data,
        test_path=args.test_data,
    )
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        if report.get("ok"):
            metrics = report.get("metrics") or {}
            print(
                f"展开样本：train={report.get('train_samples')}, "
                f"test={report.get('test_samples')}"
            )
            print(
                f"测试集 R²={float(metrics.get('r2', 0.0)):.4f}  "
                f"MAE={float(metrics.get('mae', 0.0)):.4f} eV"
            )
            for role, path in (report.get("files") or {}).items():
                if role != "model_sha256":
                    print(f"{role}: {path}")
        else:
            print("BandGap training did not run; see JSON report for details.")
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
