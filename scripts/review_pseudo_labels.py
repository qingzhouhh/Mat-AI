#!/usr/bin/env python3
"""Record human pseudo-label review decisions and rebuild training exports."""
from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.pseudolabels.cli import review_main


if __name__ == "__main__":
    raise SystemExit(review_main())
