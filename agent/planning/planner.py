"""Planner adapter: semantic model output -> validated, serializable plan."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import ValidationError

from agent.planning.contracts import ExecutionPlan, PlanStep


@dataclass(frozen=True)
class PlanningOutcome:
    plan: ExecutionPlan
    decision: dict[str, Any]
    raw_text: str = ""
    parse_error: str | None = None


def parse_json_object(raw: str) -> dict[str, Any] | None:
    """Parse one JSON object while tolerating fences and surrounding prose."""
    text = str(raw or "").strip()
    if not text:
        return None
    candidates = [text]
    if "```" in text:
        stripped = text.replace("```json", "```").replace("```JSON", "```")
        for chunk in stripped.split("```"):
            candidate = chunk.strip()
            if candidate:
                candidates.append(candidate)
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


class StructuredPlanner:
    """Wrap the existing planner model without giving it tool execution access."""

    def __init__(
        self,
        chat: Callable[..., str],
        *,
        system_prompt: str,
        tool_descriptions: str = "",
        temperature: float = 0.1,
        think: bool = False,
    ) -> None:
        self.chat = chat
        self.system_prompt = str(system_prompt or "")
        self.tool_descriptions = str(tool_descriptions or "")
        self.temperature = float(temperature)
        self.think = bool(think)

    def plan(
        self,
        question: str,
        history: list[dict[str, Any]],
    ) -> PlanningOutcome:
        brief = [
            {
                "tool": item.get("tool"),
                "summary": str(item.get("result", {}))[:250],
            }
            for item in history
            if isinstance(item, dict)
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    self.system_prompt
                    + (
                        "\n\n统一 MCP Tool Registry（以这里的工具名和用途为准）：\n"
                        + self.tool_descriptions
                        if self.tool_descriptions
                        else ""
                    )
                ),
            },
            {
                "role": "user",
                "content": (
                    f"用户问题：{question}\n\n已获得的证据："
                    f"{json.dumps(brief, ensure_ascii=False)}"
                ),
            },
        ]
        raw = self.chat(
            messages,
            temperature=self.temperature,
            json_mode=True,
            think=self.think,
        )
        payload = parse_json_object(raw)
        if payload is None:
            plan = ExecutionPlan(
                goal=str(question),
                planner_format="fallback_finish",
                steps=[PlanStep(
                    step_id="step_1",
                    tool="finish",
                    description="规划器未返回有效 JSON",
                )],
                metadata={"parse_error": True},
            )
            return PlanningOutcome(
                plan=plan,
                decision={
                    "thought": "规划器未返回有效 JSON，按已有证据回答",
                    "tool": "finish",
                    "args": {},
                },
                raw_text=str(raw or ""),
                parse_error="invalid_json_object",
            )

        try:
            plan, decision = self._build_plan(
                payload,
                question=str(question),
            )
        except (ValidationError, TypeError, ValueError) as exc:
            plan = ExecutionPlan(
                goal=str(question),
                planner_format="fallback_finish",
                steps=[PlanStep(
                    step_id="step_1",
                    tool="finish",
                    description="规划输出不符合计划契约",
                )],
                metadata={"parse_error": type(exc).__name__},
            )
            return PlanningOutcome(
                plan=plan,
                decision={
                    "thought": "规划输出不符合计划契约，按已有证据回答",
                    "tool": "finish",
                    "args": {},
                },
                raw_text=str(raw or ""),
                parse_error="invalid_plan_contract",
            )
        return PlanningOutcome(
            plan=plan,
            decision=decision,
            raw_text=str(raw or ""),
        )

    @staticmethod
    def _build_plan(
        payload: dict[str, Any],
        *,
        question: str,
    ) -> tuple[ExecutionPlan, dict[str, Any]]:
        if "steps" in payload:
            raw_steps = payload.get("steps")
            if not isinstance(raw_steps, list):
                raise ValueError("steps must be a list")
            steps: list[PlanStep] = []
            for raw_step in raw_steps:
                if not isinstance(raw_step, dict):
                    raise ValueError("each plan step must be an object")
                step_payload = dict(raw_step)
                # The semantic model may propose a plan but cannot approve it.
                step_payload["confirmed"] = False
                steps.append(PlanStep.model_validate(step_payload))
            plan = ExecutionPlan.model_validate({
                "task_id": payload.get("task_id") or "",
                "goal": str(payload.get("goal") or question),
                "steps": steps,
                "planner_format": "structured",
                "metadata": {
                    "thought": str(payload.get("thought") or ""),
                    "raw_keys": sorted(payload),
                },
            })
            thought = str(payload.get("thought") or "")
            first = plan.steps[0] if plan.steps else PlanStep(tool="finish")
            decision = {
                "thought": thought or first.description or "",
                "tool": first.tool,
                "args": dict(first.args),
            }
            return plan, decision

        tool = str(payload.get("tool") or "finish").strip() or "finish"
        raw_args = payload.get("args")
        args = dict(raw_args) if isinstance(raw_args, dict) else {}
        thought = str(payload.get("thought") or "")
        decision = {
            key: value
            for key, value in payload.items()
            if key in {"thought", "tool", "args"}
        }
        decision["thought"] = thought
        decision["tool"] = tool
        decision["args"] = args
        plan = ExecutionPlan(
            goal=question,
            planner_format="legacy_single_step",
            steps=[PlanStep(
                step_id="step_1",
                tool=tool,
                args=args,
                description=thought,
            )],
            metadata={
                "thought": thought,
                "raw_keys": sorted(payload),
            },
        )
        return plan, decision
