from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.api import app


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "web" / "assets" / "mat-ai-workbench.js"
STYLES = ROOT / "web" / "assets" / "mat-ai-workbench.css"
STUDIO = ROOT / "web" / "studio.html"


def _run_node(harness: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required for Research Workbench frontend tests")
    source = SCRIPT.read_text(encoding="utf-8")
    program = f"""
const vm = require("vm");
class FakeElement {{
  constructor(tag, doc) {{
    this.tagName = String(tag || "div").toUpperCase();
    this.ownerDocument = doc;
    this.children = [];
    this._text = "";
    this._className = "";
    this.dataset = {{}};
    this.listeners = new Map();
    this.open = false;
    this.disabled = false;
    this.classList = {{
      contains: (name) => this._className.split(/\\s+/).includes(name),
      add: (...names) => {{
        const values = new Set(this._className.split(/\\s+/).filter(Boolean));
        names.forEach((name) => values.add(name));
        this._className = [...values].join(" ");
      }},
      remove: (...names) => {{
        const remove = new Set(names);
        this._className = this._className.split(/\\s+/).filter((name) => name && !remove.has(name)).join(" ");
      }},
      toggle: (name, force) => {{
        const shouldAdd = force === undefined ? !this.classList.contains(name) : Boolean(force);
        if (shouldAdd) this.classList.add(name); else this.classList.remove(name);
        return shouldAdd;
      }},
    }};
  }}
  get className() {{ return this._className; }}
  set className(value) {{ this._className = String(value || ""); }}
  get textContent() {{
    return (this._text || "") + this.children.map((child) => child.textContent || "").join("");
  }}
  set textContent(value) {{
    this._text = value === null || value === undefined ? "" : String(value);
    this.children = [];
  }}
  get lastElementChild() {{ return this.children[this.children.length - 1] || null; }}
  append(...nodes) {{ nodes.forEach((child) => this.appendChild(child)); }}
  appendChild(child) {{
    if (child === null || child === undefined) return child;
    if (Array.isArray(child)) {{ child.forEach((item) => this.appendChild(item)); return child; }}
    this.children.push(child);
    return child;
  }}
  replaceChildren(...nodes) {{ this.children = []; this._text = ""; this.append(...nodes); }}
  setAttribute(name, value) {{ this[name] = String(value); }}
  addEventListener(name, handler) {{
    if (!this.listeners.has(name)) this.listeners.set(name, []);
    this.listeners.get(name).push(handler);
  }}
  dispatch(name) {{ (this.listeners.get(name) || []).forEach((handler) => handler({{target: this}})); }}
  querySelector(selector) {{
    if (!selector.startsWith("#")) return null;
    const id = selector.slice(1);
    const queue = [...this.children];
    while (queue.length) {{
      const item = queue.shift();
      if (item && item.id === id) return item;
      if (item && item.children) queue.push(...item.children);
    }}
    return null;
  }}
  remove() {{}}
  click() {{}}
}}
class FakeDocument {{
  constructor() {{ this.roots = []; this.body = new FakeElement("body", this); }}
  createElement(tag) {{ return new FakeElement(tag, this); }}
  createDocumentFragment() {{ return new FakeElement("#fragment", this); }}
  getElementById(id) {{
    for (const root of [...this.roots, this.body]) {{
      if (root.id === id) return root;
      const found = root.querySelector(`#${{id}}`);
      if (found) return found;
    }}
    return null;
  }}
}}
const document = new FakeDocument();
const root = document.createElement("div");
root.id = "workbenchApp";
document.roots.push(root);
const ids = [
  "wbJobList", "wbJobCount", "wbJobDetail", "wbSystemStatus",
  "wbDiagnostics", "wbDiagnosticsBody", "wbRefreshJobs", "wbRefreshSystem"
];
const byId = {{}};
for (const id of ids) {{
  const element = document.createElement("div");
  element.id = id;
  root.appendChild(element);
  byId[id] = element;
}}
const context = {{
  console,
  setTimeout,
  clearTimeout,
  AbortController,
  URL,
  document,
  location: {{hostname: ""}},
}};
context.globalThis = context;
context.window = context;
const source = {json.dumps(source)};
vm.runInNewContext(source, context, {{filename: "mat-ai-workbench.js"}});
(async () => {{
{harness}
}})().catch((error) => {{
  console.error(error && error.stack || error);
  process.exit(1);
}});
"""
    completed = subprocess.run(
        [node, "-e", program],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_studio_keeps_original_entries_and_serves_workbench_assets() -> None:
    with TestClient(app) as client:
        studio = client.get("/studio")
        script = client.get("/assets/mat-ai-workbench.js")
        styles = client.get("/assets/mat-ai-workbench.css")

    assert studio.status_code == 200
    assert script.status_code == 200
    assert styles.status_code == 200
    assert studio.content == STUDIO.read_bytes()
    assert script.content == SCRIPT.read_bytes()
    assert styles.content == STYLES.read_bytes()
    assert "public" in script.headers["cache-control"]
    assert "public" in styles.headers["cache-control"]
    assert "/assets/mat-ai-workbench.js" in studio.text
    assert "/assets/mat-ai-workbench.css" in studio.text
    assert 'id="workbenchApp"' in studio.text
    assert 'id="panel-workbench"' in studio.text
    for tab in (
        "chat",
        "materials",
        "batch",
        "image",
        "xrd",
        "literature",
        "experiment",
        "tools",
        "workbench",
    ):
        assert f'data-tab="{tab}"' in studio.text

    # All tool/result text is inserted through DOM text nodes.
    assert "innerHTML" not in script.text
    assert "textContent" in script.text
    assert "MatAIJobStream" in script.text
    assert "MatAiResearchReadiness" in script.text
    assert "/v1/jobs/" in script.text
    assert "/workbench?" in script.text
    assert "/v1/diagnostics/readiness" in script.text


def test_workbench_helpers_map_quality_without_false_success() -> None:
    output = _run_node(
        r"""
const api = context.MatAIWorkbench;
const summary = api.summarizeWorkbench({
  job: {status: "succeeded"},
  result: {available: true, status: "degraded"},
  aggregation: {complete: false},
  artifacts: {items: [1, 2]},
  traces: {items: []},
  reviews: {items: [1]},
});
console.log(JSON.stringify({
  degraded: api.formatStatus("degraded"),
  degradedClass: api.statusClass("degraded"),
  completedJob: api.formatStatus("succeeded"),
  partial: api.formatStatus("partial"),
  unavailable: api.formatStatus("unavailable"),
  safeUrl: api.safeDownloadUrl("/v1/artifacts/a/download"),
  unsafeUrl: api.safeDownloadUrl("https://evil.example/a"),
  traversal: api.safeDownloadUrl("/v1/artifacts/../secret/download"),
  summary,
}));
"""
    )
    assert output["degraded"] == "降级"
    assert output["degradedClass"] == "degraded"
    assert output["completedJob"] == "执行完成"
    assert output["partial"] == "部分可用"
    assert output["unavailable"] == "不可用"
    assert output["safeUrl"] == "/v1/artifacts/a/download"
    assert output["unsafeUrl"] is None
    assert output["traversal"] is None
    assert output["summary"] == {
        "job_status": "succeeded",
        "result_status": "degraded",
        "aggregation_complete": False,
        "artifact_count": 2,
        "trace_count": 0,
        "review_count": 1,
    }


def test_workbench_renders_partial_unavailable_and_xss_literally() -> None:
    output = _run_node(
        r"""
const payload = {
  schema_version: "materials-agent/job-workbench/v1",
  job: {
    job_id: "job_xss", operation: "<img src=x onerror=alert(1)>",
    status: "succeeded", progress: 1, attempt_count: 1, max_attempts: 2,
    created_at: "2026-12-29T08:00:00Z", updated_at: "2026-12-29T08:01:00Z",
    input: {summary: {message: "请分析任务输入"}},
  },
  result: {
    available: true, status: "degraded", outcome_class: "degraded",
    review_required: true, summary: "部分结果",
    readiness: {level: "needs_review", label: "需人工复核", summary: "先复核坐标轴"},
    counts: {artifact_ids: 1, trace_ids: 1, review_ids: 1},
    omitted_fields: ["curves"],
  },
  events: {status: "partial", items: [{event_id: 1, event_type: "status", summary: "running", created_at: "2026-12-29T08:00:00Z"}], total: 2, truncated: true},
  artifacts: {status: "unavailable", items: [], warnings: ["artifact_store_unavailable"], missing_reference_ids: ["missing_1"]},
  traces: {status: "ok", items: [], total: 0, truncated: false},
  reviews: {status: "partial", items: [], total: 1, truncated: false},
  aggregation: {complete: false, warnings: ["artifact_store_unavailable"]},
};
const calls = [];
const request = async (path) => {
  calls.push(path);
  if (path.startsWith("/v1/jobs?")) return {jobs: [{job_id: "job_xss", operation: payload.job.operation, status: "succeeded", progress: 1}]};
  if (path.includes("/workbench?")) return payload;
  if (path === "/ready") return {ready: false, core_ready: true, capabilities: {chat: "degraded"}, gpu_integrity: "not_checked"};
  if (path === "/version") return {planner_model: "qwen3-14b", retrieval_algorithm: "BM25"};
  if (path === "/v1/mcp/registry") return {servers: []};
  throw new Error(`unexpected path: ${path}`);
};
const controller = context.MatAIWorkbench.mount(root, {request, headers: () => ({}), userId: "alice"});
await controller.activate();
console.log(JSON.stringify({
  text: root.textContent,
  calls,
  hasDiagnosticsCall: calls.includes("/v1/diagnostics/readiness"),
}));
"""
    )
    rendered = output["text"]
    assert "<img src=x onerror=alert(1)>" in rendered
    assert "当前证据未完整聚合" in rendered
    assert "任务工作流" in rendered
    assert "任务输入" in rendered
    assert "路由与规划" in rendered
    assert "部分可用" in rendered
    assert "已截断" in rendered
    assert "Artifact 存储不可用" in rendered
    assert "需人工复核" in rendered
    assert "任务输入：请分析任务输入" in rendered
    assert "结果摘要：部分结果" in rendered
    assert "不是科学准确率" in rendered
    assert output["hasDiagnosticsCall"] is False
    assert "/v1/jobs?limit=50" in output["calls"]
    assert any("/workbench?" in item for item in output["calls"])


def test_workbench_renders_workflow_graph_from_trace_and_artifacts() -> None:
    output = _run_node(
        r"""
const payload = {
  schema_version: "materials-agent/job-workbench/v1",
  job: {
    job_id: "job_flow", operation: "agent.chat", workflow_id: "paper_figures_to_curves",
    status: "succeeded", progress: 1, attempt_count: 1, max_attempts: 2,
    created_at: "2026-12-29T08:00:00Z", updated_at: "2026-12-29T08:01:00Z",
    input: {sha256: "a".repeat(64), summary: {message: "提取谱图曲线"}},
  },
  result: {
    available: true, status: "degraded", outcome_class: "degraded",
    review_required: true, summary: "曲线已提取，需复核图例",
    counts: {artifact_ids: 1, trace_ids: 1, review_ids: 1},
  },
  events: {status: "ok", items: [], total: 0, truncated: false},
  artifacts: {
    status: "ok", items: [{artifact_id: "artifact_1", artifact_type: "curve_points.csv", availability: "available"}],
    total: 1, truncated: false,
  },
  traces: {
    status: "ok", total: 1, truncated: false,
    items: [{
      trace_id: "trace_flow", availability: "available", step_count: 2,
      invocation_count: 3, latest_status: "ok", review_required: true, duration_ms: 1300,
      steps: [
        {step_id: 1, tool_name: "<b>extract_curves</b>", status: "degraded", attempts: 2, duration_ms: 1234, fallback_tool: "opencv"},
        {step_id: 2, tool_name: "analyze_curve_file", status: "ok", attempts: 1, duration_ms: 66},
      ],
    }],
  },
  reviews: {
    status: "ok", total: 1, truncated: false,
    items: [{review_id: "review_1", display_name: "图例绑定", status: "pending"}],
  },
  aggregation: {complete: true, warnings: []},
};
const request = async (path) => {
  if (path.startsWith("/v1/jobs?")) return {jobs: [{job_id: "job_flow", operation: "agent.chat", status: "succeeded", progress: 1}]};
  if (path.includes("/workbench?")) return payload;
  if (path === "/ready") return {ready: true, core_ready: true, capabilities: {}, gpu_integrity: "passed"};
  if (path === "/version") return {planner_model: "qwen3-14b", retrieval_algorithm: "BM25"};
  if (path === "/v1/mcp/registry") return {servers: []};
  throw new Error(path);
};
const controller = context.MatAIWorkbench.mount(root, {request, headers: () => ({}), userId: "alice"});
await controller.activate();
const counts = {svg: 0, rect: 0, path: 0, text: 0, group: 0};
const queue = [...root.children];
while (queue.length) {
  const item = queue.shift();
  if (!item) continue;
  if (item.tagName === "SVG") counts.svg += 1;
  if (item.tagName === "RECT") counts.rect += 1;
  if (item.tagName === "PATH") counts.path += 1;
  if (item.tagName === "TEXT") counts.text += 1;
  if (item.tagName === "G") counts.group += 1;
  if (item.children) queue.push(...item.children);
}
console.log(JSON.stringify({text: root.textContent, counts}));
"""
    )
    rendered = output["text"]
    assert "<b>extract_curves</b>" in rendered
    assert "任务工作流" in rendered
    assert "paper_figures_to_curves" in rendered
    assert "2 次尝试" in rendered
    assert "1.23 s" in rendered
    assert "降级 → opencv" in rendered
    assert "analyze_curve_file" in rendered
    assert "人工复核" in rendered
    assert "1 项 · 1 项待处理" in rendered
    assert "未记录步骤不会补写" in rendered
    assert "不展示模型隐藏思维链" in rendered
    assert output["counts"]["svg"] == 1
    assert output["counts"]["group"] >= 5
    assert output["counts"]["path"] >= 4
    assert output["counts"]["text"] >= 15


def test_workflow_graph_caps_visible_steps_and_keeps_trace_total() -> None:
    output = _run_node(
        r"""
const steps = Array.from({length: 14}, (_, index) => ({
  step_id: index + 1,
  tool_name: `tool_${index + 1}`,
  status: "ok",
  attempts: 1,
  duration_ms: 10,
}));
const graph = context.MatAIWorkbench.buildWorkflowGraph({
  job: {job_id: "job_long", operation: "agent.chat", workflow_id: "workflow_long", status: "succeeded"},
  result: {available: true, status: "ok", counts: {artifact_ids: 0, trace_ids: 1, review_ids: 0}},
  traces: {items: [{trace_id: "trace_long", availability: "available", steps}]},
  artifacts: {status: "ok", items: []},
  reviews: {status: "ok", items: []},
});
console.log(JSON.stringify({
  shown_steps: graph.shown_steps,
  total_steps: graph.total_steps,
  truncated: graph.truncated,
  tool_nodes: graph.nodes.filter((item) => String(item.eyebrow || "").startsWith("TRACE ")).length,
}));
"""
    )
    assert output == {
        "shown_steps": 12,
        "total_steps": 14,
        "truncated": True,
        "tool_nodes": 12,
    }


def test_slow_system_probe_does_not_block_job_detail_and_stream_refreshes_once() -> None:
    output = _run_node(
        r"""
let releaseReady;
const slowReady = new Promise((resolve) => { releaseReady = resolve; });
let releaseStream;
const streamEvents = [];
let workbenchCalls = 0;
const runningPayload = {
  job: {job_id: "job_live", operation: "agent.chat", status: "running", progress: 0.4, attempt_count: 1, max_attempts: 2, created_at: "2026-12-29T08:00:00Z", updated_at: "2026-12-29T08:00:01Z"},
  result: {available: false},
  events: {status: "ok", items: [], total: 0, truncated: false},
  artifacts: {status: "ok", items: [], total: 0, truncated: false},
  traces: {status: "ok", items: [], total: 0, truncated: false},
  reviews: {status: "ok", items: [], total: 0, truncated: false},
  aggregation: {complete: true, warnings: []},
};
const request = async (path) => {
  if (path.startsWith("/v1/jobs?")) return {jobs: [{job_id: "job_live", operation: "agent.chat", status: "running", progress: 0.4}]};
  if (path.includes("/workbench?")) { workbenchCalls += 1; return runningPayload; }
  if (path === "/ready") return slowReady;
  if (path === "/version") return {planner_model: "qwen3-14b", retrieval_algorithm: "BM25"};
  if (path === "/v1/mcp/registry") return {servers: []};
  throw new Error(path);
};
const jobStream = {
  wait(jobId, options) {
    streamEvents.push(["wait", jobId]);
    options.onProgress({status: "running", progress: 0.75}, 1);
    return new Promise((resolve) => { releaseStream = resolve; });
  }
};
const controller = context.MatAIWorkbench.mount(root, {request, headers: () => ({}), jobStream, userId: "alice"});
const activation = controller.activate();
await new Promise((resolve) => setTimeout(resolve, 20));
const beforeReady = {
  text: root.textContent,
  workbenchCalls,
  streamEvents,
};
releaseStream({status: "succeeded"});
await new Promise((resolve) => setTimeout(resolve, 20));
const afterTerminal = {
  workbenchCalls,
  streamEvents,
};
releaseReady({ready: true, core_ready: true, capabilities: {}, gpu_integrity: "passed"});
await activation;
console.log(JSON.stringify({beforeReady, afterTerminal, finalText: root.textContent}));
"""
    )
    assert "agent.chat" in output["beforeReady"]["text"]
    assert "进度 75%" in output["beforeReady"]["text"]
    assert output["beforeReady"]["workbenchCalls"] == 1
    assert output["beforeReady"]["streamEvents"] == [["wait", "job_live"]]
    # One Workbench refresh after the terminal event, never per progress update.
    assert output["afterTerminal"]["workbenchCalls"] == 2
    assert output["afterTerminal"]["streamEvents"] == [["wait", "job_live"]]
    assert "配置存在不代表权重加载" in output["finalText"]
