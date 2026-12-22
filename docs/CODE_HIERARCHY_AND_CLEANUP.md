# Code Hierarchy and Cleanup Policy

## Current hierarchy

```text
web/                 presentation only
agent/               orchestration, API, jobs, contracts, tracing
mcp_servers/         executable tool adapters
matcurvs_patch/      project-specific MatCurvs algorithms
scripts/             CLI, evaluation, training and maintenance entrypoints
deploy/              registry and deployment metadata
config.json          runtime configuration
data/                inputs, state and generated business outputs
eval/                evaluation reports and optional reproducible caches
training_runs/       checkpoints and experiment runs
docs/                architecture and interview documents
```

This is reasonable for a single-host research platform. The runtime path is
clear:

```text
web -> agent/api -> job queue -> agent/worker -> MCP tools -> artifacts
```

## Where each concern belongs

| Concern | Location |
| --- | --- |
| HTTP/SSE | `agent/api.py` |
| Agent planning and answer composition | `agent/core.py` |
| LLM provider | `agent/llm_provider.py` |
| Job state machine | `agent/job_store.py` |
| Execution/retry/cancel | `agent/worker.py` |
| Tool contracts | `agent/tool_contracts.py` |
| Trace persistence | `agent/trace_store.py` |
| Tool registry | `deploy/mcp_registry.json` |
| Executable tools | `mcp_servers/` |
| MatCurvs patches | `matcurvs_patch/` |
| UI | `web/` |

## Large modules

The following files are large but not automatically wrong:

```text
mcp_servers/matcurvs_tool.py
agent/worker.py
mcp_servers/document_tool.py
agent/core.py
```

They should be split only around real failure domains:

```text
MatCurvs: extraction / calibration / counting / export
worker: handlers / process control / artifact delivery
document: parse / figure / panel / curve workflow
agent: planner / deterministic router / answer formatter
```

Do not split merely to reduce line count. A split is useful only when it:

- reduces state coupling;
- creates a testable facade;
- separates production from experimental paths;
- prevents circular dependencies.

## Generated and temporary data

Safe to delete:

```text
__pycache__/
*.pyc
.pytest_cache/
eval/cache/
old dist/20*/
stale data/runtime/job-results/*.json
```

Do not delete automatically:

```text
data/uploads/
data/artifacts/
data/documents/
data/eln/
training_runs/ checkpoints
eval experiment reports
registered user outputs
```

Use:

```bash
$PY scripts/maintenance_cleanup.py
$PY scripts/maintenance_cleanup.py --apply
```

The script defaults to dry-run and keeps the latest release package.

## Current cleanup result

Removed reproducible artifacts:

```text
15 historical full dist packages
Python bytecode caches
.pytest cache
eval/cache
```

Result:

```text
disk usage: 92% -> 79%
free space: 13 GiB -> 32 GiB
latest dist retained: 1.4 GiB
```

## Simplicity rule

Keep the common path explicit:

```text
simple deterministic route when input type is known
bounded LLM planner only when tool choice is ambiguous
```

Do not add:

- another registry;
- another result schema;
- a second model client abstraction;
- a separate frontend backend for the same endpoint;
- a new workflow when a single tool already solves the task.
