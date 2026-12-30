#!/usr/bin/env python3
"""Build an immutable pseudo-label version with arbitration and review queues."""
from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.pseudolabels.cli import build_main


if __name__ == "__main__":
    raise SystemExit(build_main())
