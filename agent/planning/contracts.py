"""Structured planning contracts shared by Planner, Router and Validator."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator


PLAN_SCHEMA_VERSION = "1.0"
PLAN_VALIDATION_SCHEMA_VERSION = "1.0"
PlanSeverity = Literal["error", "warning", "info"]


class PlanStep(BaseModel):
    """One tool step. ``input`` and ``dependencies`` remain accepted for clients."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    step_id: str = Field(
        default="",
        validation_alias=AliasChoices("step_id", "id"),
    )
    tool: str
    args: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("args", "input", "parameters"),
    )
    depends_on: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("depends_on", "dependencies"),
    )
    description: str | None = None
    confirmed: bool = False

    @field_validator("tool")
    @classmethod
    def _normalize_tool(cls, value: str) -> str:
        normalized = str(value or "").strip()
        if not normalized:
            raise ValueError("tool must not be empty")
        return normalized

    @field_validator("step_id", mode="before")
    @classmethod
    def _normalize_step_id(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("args", mode="before")
    @classmethod
    def _normalize_args(cls, value: Any) -> Any:
        return {} if value is None else value

    @field_validator("depends_on", mode="before")
    @classmethod
    def _normalize_dependencies(cls, value: Any) -> list[str]:
        if value is None:
            return []
        values = value if isinstance(value, (list, tuple, set)) else [value]
        return [str(item).strip() for item in values if str(item).strip()]

    def to_legacy_decision(
        self,
        *,
        thought: str | None = None,
    ) -> dict[str, Any]:
        return {
            "thought": thought if thought is not None else (self.description or ""),
            "tool": self.tool,
            "args": dict(self.args),
        }


class ExecutionPlan(BaseModel):
    """Serializable plan; the Planner only produces it and never executes tools."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    schema_version: Literal["1.0"] = PLAN_SCHEMA_VERSION
    task_id: str = ""
    goal: str = ""
    steps: list[PlanStep] = Field(default_factory=list)
    planner_format: str = "structured"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _assign_identity(self) -> "ExecutionPlan":
        existing_ids = {
            step.step_id
            for step in self.steps
            if step.step_id
        }
        next_index = 1
        for step in self.steps:
            if step.step_id:
                continue
            while f"step_{next_index}" in existing_ids:
                next_index += 1
            step.step_id = f"step_{next_index}"
            existing_ids.add(step.step_id)
            next_index += 1
        if not self.task_id:
            fingerprint = json.dumps(
                {
                    "goal": self.goal,
                    "steps": [
                        {"tool": step.tool, "args": step.args}
                        for step in self.steps
                    ],
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            self.task_id = "plan_" + hashlib.sha256(
                fingerprint.encode("utf-8")
            ).hexdigest()[:12]
        return self

    @classmethod
    def from_legacy_decision(
        cls,
        decision: dict[str, Any],
        *,
        goal: str,
        planner_format: str = "legacy_single_step",
    ) -> "ExecutionPlan":
        raw = dict(decision or {})
        tool = str(raw.get("tool") or "finish").strip() or "finish"
        args = raw.get("args")
        if not isinstance(args, dict):
            args = {}
        return cls(
            goal=goal,
            planner_format=planner_format,
            steps=[PlanStep(
                step_id="step_1",
                tool=tool,
                args=args,
                description=str(raw.get("thought") or ""),
            )],
            metadata={
                "thought": str(raw.get("thought") or ""),
                "raw_keys": sorted(raw),
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PlanValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    severity: PlanSeverity = "error"
    message: str
    step_id: str | None = None
    field: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PlanValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = PLAN_VALIDATION_SCHEMA_VERSION
    valid: bool
    executable: bool
    requires_confirmation: bool = False
    issues: list[PlanValidationIssue] = Field(default_factory=list)
    normalized_plan: dict[str, Any] | None = None

    @property
    def errors(self) -> list[PlanValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[PlanValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def error_codes(self) -> list[str]:
        return [issue.code for issue in self.errors]

    def to_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["error_codes"] = self.error_codes
        payload["error_count"] = len(self.errors)
        payload["warning_count"] = len(self.warnings)
        return payload
