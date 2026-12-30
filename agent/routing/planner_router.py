"""Semantic route selection built from Planner + Plan Validator.

Explicit attachment or API constraints may be supplied as ``hard_tool``.  The
router contains no natural-language keyword table; semantic selection remains
with the planner and deterministic policy stays in the validator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.planning.contracts import ExecutionPlan, PlanStep, PlanValidationResult
from agent.planning.plan_validator import PlanValidator
from agent.planning.planner import StructuredPlanner


@dataclass(frozen=True)
class RouteResult:
    plan: ExecutionPlan
    validation: PlanValidationResult
    decision: dict[str, Any]
    remaining_steps: tuple[PlanStep, ...] = ()


class PlannerRouter:
    def __init__(
        self,
        planner: StructuredPlanner,
        validator: PlanValidator,
    ) -> None:
        self.planner = planner
        self.validator = validator

    def route(
        self,
        question: str,
        history: list[dict[str, Any]],
        *,
        hard_tool: str | None = None,
        hard_args: dict[str, Any] | None = None,
        hard_thought: str | None = None,
        confirmed_steps: set[str] | None = None,
    ) -> RouteResult:
        if hard_tool:
            plan = ExecutionPlan(
                goal=str(question),
                planner_format="hard_constraint",
                steps=[PlanStep(
                    step_id="step_1",
                    tool=str(hard_tool),
                    args=dict(hard_args or {}),
                    description=str(hard_thought or "确定性约束指定工具"),
                )],
                metadata={"hard_constraint": True},
            )
            decision = plan.steps[0].to_legacy_decision(
                thought=str(hard_thought or "确定性约束指定工具")
            )
            remaining: tuple[PlanStep, ...] = ()
        else:
            outcome = self.planner.plan(question, history)
            plan = outcome.plan
            decision = outcome.decision
            remaining = tuple(plan.steps[1:])

        validation = self.validator.validate(
            plan,
            confirmed_steps=confirmed_steps,
        )
        if not validation.valid:
            codes = "、".join(dict.fromkeys(validation.error_codes)) or "unknown"
            decision = {
                "thought": f"计划未通过确定性校验（{codes}），停止执行该工具",
                "tool": "finish",
                "args": {},
            }
            remaining = ()
        return RouteResult(
            plan=plan,
            validation=validation,
            decision=decision,
            remaining_steps=remaining,
        )
