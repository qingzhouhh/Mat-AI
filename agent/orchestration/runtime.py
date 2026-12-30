"""Assembly boundary for Planner, Router, Executor and Evidence Verifier."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from agent.execution import ToolAttemptEvent, ToolExecutor
from agent.planning import PlanValidator, StructuredPlanner
from agent.routing import PlannerRouter
from agent.tool_contracts import ToolCallPolicy, ToolRegistryContract
from agent.tool_registry import load_tool_contracts
from agent.verification import EvidenceVerifier
from agent.workflows import (
    AgentTaskVerifier,
    TaskRouter,
    TraceBundleBuilder,
    WorkflowExecutor,
)


class OrchestrationRuntime:
    """Stateless component factory used by the compatibility Agent facade."""

    def __init__(self, verifier: EvidenceVerifier | None = None) -> None:
        self.verifier = verifier or EvidenceVerifier()

    @staticmethod
    def component_contract() -> dict[str, Any]:
        """Describe the single assembly boundary and component ownership."""
        return {
            "schema_version": "mat-ai/orchestration-contract/v1",
            "compatibility_facade": "agent.core.MaterialsAgent",
            "assembly_boundary": "agent.orchestration.runtime.OrchestrationRuntime",
            "single_orchestrator": True,
            "second_execution_state_store": False,
            "session_state_owner": "agent.core.MaterialsAgent",
            "persistent_trace_owner": "agent.trace_store.ToolTraceStore",
            "components": {
                "planner": "agent.planning.StructuredPlanner",
                "plan_validator": "agent.planning.PlanValidator",
                "planner_router": "agent.routing.PlannerRouter",
                "task_router": "agent.workflows.TaskRouter",
                "tool_executor": "agent.execution.ToolExecutor",
                "verifier": "agent.verification.EvidenceVerifier",
                "task_verifier": "agent.workflows.AgentTaskVerifier",
                "workflow_executor": "agent.workflows.WorkflowExecutor",
                "trace_bundle_builder": "agent.workflows.TraceBundleBuilder",
            },
            "workflow_boundary": {
                "uses_shared_tool_executor": True,
                "uses_shared_verifier": True,
                "trace_id_propagated_to_tool_calls": True,
                "does_not_create_job_or_review_state": True,
            },
        }

    def verify(
        self,
        answer: str,
        evidence: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self.verifier.verify(answer, evidence)

    def tool_executor(
        self,
        *,
        tools: Mapping[str, Callable[..., Any]],
        policies: Mapping[str, ToolCallPolicy] | None,
        versions: Mapping[str, str] | None,
        default_timeout_seconds: float,
        fallback_max_tries: int,
        default_backoff_seconds: float,
        observer: Callable[[ToolAttemptEvent], None] | None = None,
        retry_sleep: Callable[[int, float], None] | None = None,
        max_total_retry_seconds: float | None = 120.0,
        max_backoff_seconds: float = 30.0,
    ) -> ToolExecutor:
        return ToolExecutor(
            tools=tools,
            policies=policies,
            versions=versions,
            default_timeout_seconds=default_timeout_seconds,
            fallback_max_tries=fallback_max_tries,
            default_backoff_seconds=default_backoff_seconds,
            observer=observer,
            retry_sleep=retry_sleep,
            max_total_retry_seconds=max_total_retry_seconds,
            max_backoff_seconds=max_backoff_seconds,
        )

    def planner_router(
        self,
        *,
        chat: Callable[..., str],
        system_prompt: str,
        tool_descriptions: str,
        temperature: float,
        think: bool,
        tool_names: list[str],
        policies: Mapping[str, ToolCallPolicy] | None = None,
        input_schemas: Mapping[str, Mapping[str, Any]] | None = None,
        input_schema_resolver: Callable[[str], Mapping[str, Any] | None] | None = None,
    ) -> PlannerRouter:
        contracts = self._contracts_for_agent(tool_names, policies or {})
        planner = StructuredPlanner(
            chat,
            system_prompt=system_prompt,
            tool_descriptions=tool_descriptions,
            temperature=temperature,
            think=think,
        )
        validator = PlanValidator(
            contracts,
            input_schemas=input_schemas,
            input_schema_resolver=input_schema_resolver,
        )
        return PlannerRouter(planner, validator)

    @staticmethod
    def task_router() -> TaskRouter:
        """Create the deterministic stage-11 task router."""
        return TaskRouter()

    def workflow_executor(
        self,
        *,
        tools: Mapping[str, Callable[..., Any]],
        policies: Mapping[str, ToolCallPolicy] | None = None,
        contracts: Mapping[str, Any] | None = None,
    ) -> WorkflowExecutor:
        """Create a workflow runner sharing the Agent's evidence verifier."""
        return WorkflowExecutor(
            tools,
            policies=policies,
            contracts=contracts,
            verifier=AgentTaskVerifier(self.verifier),
            tool_executor_factory=lambda **options: self.tool_executor(**options),
        )

    @staticmethod
    def trace_bundle_builder() -> TraceBundleBuilder:
        """Create a task-level bundle builder over the existing trace store."""
        return TraceBundleBuilder()

    @staticmethod
    def _contracts_for_agent(
        tool_names: list[str],
        policies: Mapping[str, ToolCallPolicy],
    ) -> dict[str, ToolRegistryContract]:
        contracts = load_tool_contracts()
        for name in tool_names:
            if name in contracts:
                continue
            policy = policies.get(name)
            if policy is None:
                # Preserve compatibility for callers that register a custom
                # callable without an explicit policy.  The execution fallback
                # is single-attempt, read-only and does not self-confirm.
                contracts[name] = ToolRegistryContract(
                    tool_name=name,
                    category="qa",
                    read_only=True,
                    idempotent=True,
                    risk_level="low",
                    requires_confirmation=False,
                    permissions=["read"],
                    timeout_seconds=300,
                    max_attempts=1,
                    retry_backoff_seconds=1.0,
                    retryable_outcomes=[],
                    retry_policy={
                        "max_attempts": 1,
                        "retry_backoff_seconds": 1.0,
                        "retryable_outcomes": [],
                        "read_only": True,
                        "idempotent": True,
                    },
                )
                continue
            contracts[name] = ToolRegistryContract(
                tool_name=name,
                category="qa",
                read_only=policy.read_only,
                idempotent=policy.idempotent,
                risk_level="low" if policy.read_only else "high",
                requires_confirmation=not policy.read_only,
                permissions=["read"] if policy.read_only else ["write", "confirm"],
                timeout_seconds=int(policy.timeout_seconds),
                max_attempts=policy.max_attempts,
                retry_backoff_seconds=policy.retry_backoff_seconds,
                retryable_outcomes=sorted(policy.retryable_outcomes),
                retry_policy=policy.to_dict(),
            )
        return contracts
