"""Top-level component assembly for the single-Agent runtime."""
from agent.orchestration.runtime import OrchestrationRuntime
from agent.orchestration.runtime_v2 import (
    EvidenceVerifierV2,
    ORCHESTRATION_PROFILE_ENV,
    OrchestrationRuntimeV2,
    build_orchestration_runtime,
    current_orchestration_profile,
)

__all__ = [
    "EvidenceVerifierV2",
    "ORCHESTRATION_PROFILE_ENV",
    "OrchestrationRuntime",
    "OrchestrationRuntimeV2",
    "build_orchestration_runtime",
    "current_orchestration_profile",
]
