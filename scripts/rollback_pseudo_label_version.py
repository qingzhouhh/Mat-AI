#!/usr/bin/env python3
"""Switch the active pseudo-label registry entry to a validated older version."""
from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.pseudolabels.cli import rollback_main


if __name__ == "__main__":
    raise SystemExit(rollback_main())
