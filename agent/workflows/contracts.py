"""Serializable contracts for deterministic research task workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


TASK_ROUTE_SCHEMA = "mat-ai/task-route/v1"
WORKFLOW_SCHEMA = "mat-ai/workflow-result/v1"
TRACE_BUNDLE_SCHEMA = "mat-ai/trace-bundle/v1"

TASK_TYPES: tuple[str, ...] = (
    "literature_search",
    "pdf_parse",
    "knowledge_qa",
    "material_structure",
    "material_property",
    "curve_extraction",
    "xrd_analysis",
    "spectrum_analysis",
    "data_governance",
    "eln",
)

WORKFLOW_IDS: tuple[str, ...] = (
    "paper_to_knowledge",
    "paper_figures_to_curves",
    "material_structure_xrd",
    "multi_source_evidence_qa",
)

VERIFICATION_STATUSES: tuple[str, ...] = (
    "verified",
    "contract_verified",
    "degraded",
    "needs_review",
    "failed",
    "requires_live_dataset",
    "requires_live_model",
    "unavailable",
)


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _plain(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(nested) for nested in value]
    return value


@dataclass(frozen=True)
class TaskRoute:
    """Task classification plus the execution and verification requirements."""

    task_type: str
    required_tools: tuple[str, ...]
    required_inputs: tuple[str, ...]
    execution_plan: tuple[dict[str, Any], ...]
    verification_requirements: tuple[str, ...]
    expected_artifacts: tuple[str, ...]
    status: str = "contract_verified"
    route_source: str = "deterministic"
    reason: str = ""
    workflow_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TASK_ROUTE_SCHEMA,
            "task_type": self.task_type,
            "required_tools": list(self.required_tools),
            "required_inputs": list(self.required_inputs),
            "execution_plan": _plain(self.execution_plan),
            "verification_requirements": list(
                self.verification_requirements
            ),
            "expected_artifacts": list(self.expected_artifacts),
            "status": self.status,
            "route_source": self.route_source,
            "reason": self.reason,
            "workflow_id": self.workflow_id,
            "metadata": _plain(self.metadata),
        }


@dataclass(frozen=True)
class WorkflowSpec:
    """Static description of one end-to-end research workflow."""

    workflow_id: str
    task_types: tuple[str, ...]
    input_modalities: tuple[str, ...]
    stages: tuple[str, ...]
    tool_sequence: tuple[str, ...]
    verification_requirements: tuple[str, ...]
    expected_artifacts: tuple[str, ...]
    live_requirements: tuple[str, ...] = ()
    degradation_policy: str = "preserve_partial_result_and_mark_review"

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "mat-ai/workflow-spec/v1",
            "workflow_id": self.workflow_id,
            "task_types": list(self.task_types),
            "input_modalities": list(self.input_modalities),
            "stages": list(self.stages),
            "tool_sequence": list(self.tool_sequence),
            "verification_requirements": list(
                self.verification_requirements
            ),
            "expected_artifacts": list(self.expected_artifacts),
            "live_requirements": list(self.live_requirements),
            "degradation_policy": self.degradation_policy,
        }
