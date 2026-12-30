#!/usr/bin/env python3
"""Validate pseudo-label version hashes, decisions, reviews, and holdout isolation."""
from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.pseudolabels.cli import validate_main


if __name__ == "__main__":
    raise SystemExit(validate_main())
