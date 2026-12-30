#!/usr/bin/env python3
"""Calibrate a pseudo-label automatic-accept threshold on validation data."""
from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.pseudolabels.cli import calibrate_main


if __name__ == "__main__":
    raise SystemExit(calibrate_main())
