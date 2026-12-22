"""Specialized family analyzers used by the chart-analysis compatibility layer."""
# ##20261220 qing.zhou [PROJECT-ONLY] [MODULARIZATION]
# Official MatCurvs stops at curve extraction.  The Agent adds family-aware
# contracts, explicit refusal conditions and research-readiness boundaries.
from .registry import analyze_family_profile, supported_families

__all__ = ["analyze_family_profile", "supported_families"]
