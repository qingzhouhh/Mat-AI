"""Execute the four deterministic research workflows with verification."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from agent.execution import ToolExecutor
from agent.planning import PlanValidator, resolve_step_references
from agent.tool_registry import load_tool_contracts, load_tool_policies
from agent.trace_store import ToolTraceStore
from agent.workflows.contracts import WORKFLOW_SCHEMA, TaskRoute
from agent.workflows.plans import build_workflow_plan
from agent.workflows.trace_bundle import TraceBundleBuilder, collect_artifacts
from agent.workflows.verifier import AgentTaskVerifier


class WorkflowExecutor:
    """Run a workflow plan using the same executor and verifier as the Agent."""

    def __init__(
        self,
        tools: Mapping[str, Callable[..., Any]],
        *,
        policies: Mapping[str, Any] | None = None,
        contracts: Mapping[str, Any] | None = None,
        verifier: AgentTaskVerifier | None = None,
        trace_bundle_builder: TraceBundleBuilder | None = None,
        tool_executor_factory: Callable[..., ToolExecutor] | None = None,
    ) -> None:
        self.tools = dict(tools)
        self.policies = (
            dict(policies)
            if policies is not None
            else load_tool_policies()
        )
        self.contracts = (
            dict(contracts)
            if contracts is not None
            else load_tool_contracts()
        )
        self.verifier = verifier or AgentTaskVerifier()
        self.trace_bundles = trace_bundle_builder or TraceBundleBuilder()
        self.tool_executor_factory = tool_executor_factory

    def execute(
        self,
        workflow_id: str,
        inputs: Mapping[str, Any],
        *,
        route: TaskRoute | None = None,
        execution_mode: str = "live",
        answer: str = "",
        citations: list[dict[str, Any]] | None = None,
        confirmed_steps: set[str] | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        plan = build_workflow_plan(workflow_id, inputs)
        validator = PlanValidator(self.contracts)
        validation = validator.validate(
            plan,
            confirmed_steps=confirmed_steps,
        )
        effective_trace_id = trace_id or ToolTraceStore.new_trace_id()
        if not validation.valid or not validation.executable:
            verification = {
                "schema_version": "mat-ai/agent-verification/v1",
                "status": "needs_review",
                "passed": False,
                "execution_mode": execution_mode,
                "issues": [
                    issue.model_dump(mode="json")
                    for issue in validation.issues
                ],
                "review_required": True,
                "boundary": "计划未通过确定性校验，未执行任何工具。",
            }
            bundle = self.trace_bundles.build(
                task_id=plan.task_id,
                trace_id=effective_trace_id,
                user_intent=plan.goal,
                route=route,
                task_plan=plan,
                tool_calls=[],
                model_calls=[],
                verification=verification,
                errors=[{
                    "code": "plan_validation_failed",
                    "issues": verification["issues"],
                }],
                final_status="needs_review",
            )
            return {
                "schema_version": WORKFLOW_SCHEMA,
                "workflow_id": workflow_id,
                "task_id": plan.task_id,
                "trace_id": effective_trace_id,
                "status": "needs_review",
                "plan": plan.to_dict(),
                "plan_validation": validation.to_dict(),
                "tool_calls": [],
                "evidence": [],
                "artifacts": [],
                "verification": verification,
                "trace_bundle": bundle,
            }

        executor_options = dict(
            tools=self.tools,
            policies=self.policies,
            versions={
                str(key): str(
                    getattr(value, "version", "1.0")
                )
                for key, value in self.contracts.items()
            },
            default_timeout_seconds=300,
            fallback_max_tries=1,
            default_backoff_seconds=0.0,
            observer=None,
            retry_sleep=None,
        )
        executor = (
            self.tool_executor_factory(**executor_options)
            if self.tool_executor_factory is not None
            else ToolExecutor(**executor_options)
        )
        step_results: dict[str, Any] = {}
        tool_calls: list[dict[str, Any]] = []
        for step_index, step in enumerate(plan.steps, 1):
            resolved_args = resolve_step_references(
                step.args,
                step_results,
            )
            envelope = executor.execute(
                step.tool,
                dict(resolved_args),
                trace_id=effective_trace_id,
            )
            call = {
                "step_id": step.step_id,
                "step_index": step_index,
                "trace_id": effective_trace_id,
                "tool": step.tool,
                "args": resolved_args,
                "envelope": envelope,
            }
            tool_calls.append(call)
            step_results[step.step_id] = envelope
            if str(envelope.get("status") or "").lower() == "error":
                break

        artifacts = collect_artifacts(tool_calls)
        evidence = [
            {
                "tool": call["tool"],
                "args": call["args"],
                "result": call["envelope"],
            }
            for call in tool_calls
        ]
        if route is None:
            required_tools = tuple(
                dict.fromkeys(step.tool for step in plan.steps)
            )
            route = TaskRoute(
                task_type=workflow_id,
                required_tools=required_tools,
                required_inputs=tuple(sorted(inputs.keys())),
                execution_plan=tuple(
                    {
                        "stage": step.step_id,
                        "tool": step.tool,
                        "description": step.description,
                    }
                    for step in plan.steps
                ),
                verification_requirements=(
                    "tool_success",
                    "source_provenance",
                ),
                expected_artifacts=(),
                status="contract_verified",
                route_source="workflow_template",
                reason="workflow execution",
                workflow_id=workflow_id,
            )
        verification = self.verifier.verify(
            route,
            tool_calls,
            answer=answer,
            citations=citations,
            artifacts=artifacts,
            execution_mode=execution_mode,
        )
        bundle = self.trace_bundles.build(
            task_id=plan.task_id,
            trace_id=effective_trace_id,
            user_intent=plan.goal,
            route=route,
            task_plan=plan,
            tool_calls=tool_calls,
            model_calls=[],
            input_artifacts=[
                value
                for key, value in inputs.items()
                if key in {
                    "pdf_path", "image_path", "curve_file", "structure_file",
                } and value
            ],
            output_artifacts=artifacts,
            evidence=evidence,
            citations=citations,
            verification=verification,
            final_status=verification.get("status"),
        )
        return {
            "schema_version": WORKFLOW_SCHEMA,
            "workflow_id": workflow_id,
            "task_id": plan.task_id,
            "trace_id": effective_trace_id,
            "status": verification.get("status"),
            "plan": plan.to_dict(),
            "plan_validation": validation.to_dict(),
            "tool_calls": tool_calls,
            "evidence": evidence,
            "artifacts": artifacts,
            "verification": verification,
            "trace_bundle": bundle,
        }
