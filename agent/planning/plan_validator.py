"""Deterministic validation for plans produced by the semantic planner."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Callable

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from agent.planning.contracts import (
    ExecutionPlan,
    PlanStep,
    PlanValidationIssue,
    PlanValidationResult,
)
from agent.planning.references import STEP_REFERENCE, iter_step_references
from agent.tool_contracts import ToolRegistryContract


TERMINAL_TOOLS = frozenset({"finish"})


def _contract_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, ToolRegistryContract):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dict(dump(mode="json"))
    return {}


def _contains_step_reference(value: Any) -> bool:
    if isinstance(value, str):
        return bool(STEP_REFERENCE.match(value))
    if isinstance(value, Mapping):
        return any(_contains_step_reference(nested) for nested in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_step_reference(nested) for nested in value)
    return False


class PlanValidator:
    """Check tools, arguments, dependencies, confirmation and risk boundaries."""

    def __init__(
        self,
        tool_contracts: Mapping[str, Any] | None = None,
        *,
        input_schemas: Mapping[str, Mapping[str, Any]] | None = None,
        input_schema_resolver: Callable[[str], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self.tool_contracts = {
            str(name): _contract_mapping(contract)
            for name, contract in (tool_contracts or {}).items()
        }
        self.input_schemas = {
            str(name): dict(schema)
            for name, schema in (input_schemas or {}).items()
            if isinstance(schema, Mapping)
        }
        self.input_schema_resolver = input_schema_resolver

    def validate(
        self,
        plan: ExecutionPlan | Mapping[str, Any] | PlanStep | Mapping[str, Any],
        *,
        confirmed_steps: Iterable[str] | None = None,
    ) -> PlanValidationResult:
        issues: list[PlanValidationIssue] = []
        normalized_plan: dict[str, Any] | None = None
        parsed: ExecutionPlan | None = None
        try:
            if isinstance(plan, ExecutionPlan):
                parsed = plan
            elif isinstance(plan, PlanStep):
                parsed = ExecutionPlan(steps=[plan])
            else:
                raw = dict(plan)
                if "steps" not in raw and "tool" in raw:
                    raw = {
                        "goal": str(raw.get("goal") or ""),
                        "steps": [raw],
                    }
                parsed = ExecutionPlan.model_validate(raw)
            normalized_plan = parsed.to_dict()
        except (ValidationError, TypeError, ValueError) as exc:
            issues.append(PlanValidationIssue(
                code="invalid_plan_shape",
                message=f"计划结构无法解析：{type(exc).__name__}",
            ))
            return PlanValidationResult(
                valid=False,
                executable=False,
                issues=issues,
                normalized_plan=None,
            )

        if not parsed.steps:
            issues.append(PlanValidationIssue(
                code="empty_plan",
                message="计划至少需要一个工具步骤或 finish 步骤。",
            ))
            return PlanValidationResult(
                valid=False,
                executable=False,
                issues=issues,
                normalized_plan=normalized_plan,
            )

        confirmed = {str(item) for item in (confirmed_steps or ())}
        step_positions: dict[str, int] = {}
        tool_positions: dict[str, list[int]] = {}
        requires_confirmation = False

        for index, step in enumerate(parsed.steps):
            if step.confirmed:
                confirmed.add(step.step_id)
            if step.step_id in step_positions:
                issues.append(PlanValidationIssue(
                    code="duplicate_step_id",
                    message=f"步骤编号重复：{step.step_id}",
                    step_id=step.step_id,
                    field="step_id",
                ))
            else:
                step_positions[step.step_id] = index
            tool_positions.setdefault(step.tool, []).append(index)

            for key in step.args:
                if str(key).startswith("__"):
                    issues.append(PlanValidationIssue(
                        code="reserved_argument_name",
                        message=f"参数名不能以双下划线开头：{key}",
                        step_id=step.step_id,
                        field=str(key),
                    ))

            if step.tool in TERMINAL_TOOLS:
                if step.depends_on:
                    issues.append(PlanValidationIssue(
                        code="terminal_step_has_dependency",
                        message="finish 步骤不应依赖其他步骤。",
                        step_id=step.step_id,
                        field="depends_on",
                        severity="warning",
                    ))
                continue

            contract = self.tool_contracts.get(step.tool)
            if contract is None:
                issues.append(PlanValidationIssue(
                    code="tool_not_found",
                    message=f"工具未在 Registry 中登记：{step.tool}",
                    step_id=step.step_id,
                    field="tool",
                ))
                continue

            self._validate_arguments(
                step,
                contract,
                issues,
            )
            self._validate_authorization(
                step,
                contract,
                confirmed,
                issues,
            )
            if bool(contract.get("requires_confirmation")):
                requires_confirmation = requires_confirmation or (
                    step.step_id not in confirmed
                )

        self._validate_dependencies(
            parsed.steps,
            step_positions,
            tool_positions,
            issues,
        )

        valid = not any(issue.severity == "error" for issue in issues)
        executable = valid and not requires_confirmation
        return PlanValidationResult(
            valid=valid,
            executable=executable,
            requires_confirmation=requires_confirmation,
            issues=issues,
            normalized_plan=normalized_plan,
        )

    def _validate_arguments(
        self,
        step: PlanStep,
        contract: dict[str, Any],
        issues: list[PlanValidationIssue],
    ) -> None:
        schema = self.input_schemas.get(step.tool) or contract.get("input_schema")
        if not schema and self.input_schema_resolver is not None:
            try:
                schema = self.input_schema_resolver(step.tool)
            except Exception as exc:
                issues.append(PlanValidationIssue(
                    code="schema_resolution_failed",
                    message=(
                        f"工具 {step.tool} 的输入 Schema 无法解析："
                        f"{type(exc).__name__}"
                    ),
                    step_id=step.step_id,
                    field="input_schema",
                    severity="warning",
                ))
                schema = None
        if not isinstance(schema, Mapping) or not schema:
            return
        try:
            validator = Draft202012Validator(dict(schema))
        except Exception as exc:
            issues.append(PlanValidationIssue(
                code="invalid_tool_schema",
                message=(
                    f"工具 {step.tool} 的输入 Schema 无法解析："
                    f"{type(exc).__name__}"
                ),
                step_id=step.step_id,
                field="input_schema",
                severity="warning",
            ))
            return
        for error in sorted(
            validator.iter_errors(step.args),
            key=lambda item: tuple(str(part) for part in item.path),
        ):
            path = ".".join(str(part) for part in error.path) or "$"
            if error.validator != "required" and len(error.path) >= 1:
                root_arg = error.path[0]
                if (
                    isinstance(root_arg, str)
                    and _contains_step_reference(step.args.get(root_arg))
                ):
                    continue
            if error.validator == "required":
                required = list(error.validator_value or [])
                matching = [
                    name for name in required
                    if str(name) in error.message
                ] or required
                for missing in matching:
                    issues.append(PlanValidationIssue(
                        code="missing_required_argument",
                        message=f"缺少必填参数：{missing}",
                        step_id=step.step_id,
                        field=str(missing),
                        metadata={"schema_path": path},
                    ))
                continue
            issues.append(PlanValidationIssue(
                code="invalid_tool_input",
                message=f"参数不符合工具 Schema：{error.message}",
                step_id=step.step_id,
                field=path,
                metadata={"validator": str(error.validator)},
            ))

    def _validate_authorization(
        self,
        step: PlanStep,
        contract: dict[str, Any],
        confirmed: set[str],
        issues: list[PlanValidationIssue],
    ) -> None:
        requires_confirmation = bool(contract.get("requires_confirmation"))
        risk_level = str(contract.get("risk_level") or "low").lower()
        if requires_confirmation and step.step_id not in confirmed:
            issues.append(PlanValidationIssue(
                code="confirmation_required",
                message=f"工具 {step.tool} 是写操作，执行前需要人工确认。",
                step_id=step.step_id,
                field="confirmed",
            ))
        if risk_level in {"high", "critical"} and step.step_id not in confirmed:
            issues.append(PlanValidationIssue(
                code="dangerous_operation",
                message=f"工具 {step.tool} 被标记为 {risk_level} 风险，需要确认后才能执行。",
                step_id=step.step_id,
                field="risk_level",
                metadata={"risk_level": risk_level},
            ))

    def _validate_dependencies(
        self,
        steps: list[PlanStep],
        step_positions: dict[str, int],
        tool_positions: dict[str, list[int]],
        issues: list[PlanValidationIssue],
    ) -> None:
        edges: dict[str, set[str]] = {}
        for index, step in enumerate(steps):
            dependencies = list(step.depends_on)
            dependencies.extend(iter_step_references(step.args))
            edges[step.step_id] = set()
            for dependency in dependencies:
                if dependency == step.step_id:
                    issues.append(PlanValidationIssue(
                        code="self_dependency",
                        message=f"步骤 {step.step_id} 不能依赖自身。",
                        step_id=step.step_id,
                        field="depends_on",
                    ))
                    continue
                position = step_positions.get(dependency)
                if position is None:
                    issues.append(PlanValidationIssue(
                        code="missing_dependency",
                        message=f"依赖的步骤不存在：{dependency}",
                        step_id=step.step_id,
                        field="depends_on",
                    ))
                    continue
                if position >= index:
                    issues.append(PlanValidationIssue(
                        code="dependency_not_before_step",
                        message=f"步骤 {step.step_id} 依赖了未先执行的步骤 {dependency}。",
                        step_id=step.step_id,
                        field="depends_on",
                    ))
                edges[step.step_id].add(dependency)

            contract = self.tool_contracts.get(step.tool) or {}
            predecessors = [
                str(item)
                for item in (contract.get("required_predecessors") or [])
                if str(item).strip()
            ]
            for predecessor in predecessors:
                prior_tool = any(
                    position < index and steps[position].tool == predecessor
                    for position in tool_positions.get(predecessor, [])
                )
                prior_step = step_positions.get(predecessor, index) < index
                if not (prior_tool or prior_step):
                    issues.append(PlanValidationIssue(
                        code="missing_prerequisite",
                        message=f"工具 {step.tool} 缺少前置步骤：{predecessor}",
                        step_id=step.step_id,
                        field="depends_on",
                    ))

        visiting: set[str] = set()
        visited: set[str] = set()

        def has_cycle(node: str) -> bool:
            if node in visiting:
                return True
            if node in visited:
                return False
            visiting.add(node)
            for dependency in edges.get(node, set()):
                if has_cycle(dependency):
                    return True
            visiting.remove(node)
            visited.add(node)
            return False

        if any(has_cycle(step.step_id) for step in steps):
            issues.append(PlanValidationIssue(
                code="dependency_cycle",
                message="计划中的步骤依赖形成了循环。",
                field="depends_on",
            ))
