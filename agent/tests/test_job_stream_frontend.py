from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "web" / "assets" / "mat-ai-job-stream.js"


def _run_node(harness: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is required for browser transport contract tests")
    source = SCRIPT.read_text(encoding="utf-8")
    program = f"""
const vm = require("vm");
const source = {json.dumps(source)};
const context = {{
  console,
  setTimeout,
  clearTimeout,
  AbortController,
  TextDecoder,
  TextEncoder,
  Response,
  ReadableStream,
  location: {{hostname: ""}},
}};
context.globalThis = context;
context.window = {{fetch: async () => {{ throw new Error("unused"); }}}};
vm.runInNewContext(source, context, {{filename: "mat-ai-job-stream.js"}});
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
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_job_stream_polls_through_tunnel_and_returns_durable_result() -> None:
    output = _run_node(
        r"""
const calls = [];
const states = [
  {job: {status: "queued", progress: 0, attempt_count: 0, max_attempts: 1}},
  {job: {status: "running", progress: 0.4, attempt_count: 1, max_attempts: 1,
         checkpoint_json: {stage: "parse", detail: "解析论文"}}},
  {job: {status: "succeeded", progress: 1, attempt_count: 1, max_attempts: 1}},
];
const progress = [];
const payload = await context.MatAIJobStream.wait("job_tunnel", {
  headers: {"X-API-Key": "test"},
  preferPolling: true,
  pollIntervalMs: 1,
  requestTimeoutMs: 1000,
  onProgress: (job) => progress.push([job.status, job.progress]),
  fetchImpl: async (url) => {
    calls.push(url);
    if (url.includes("/result")) {
      return new Response(JSON.stringify({
        status: "succeeded",
        result: {answer: "durable result"},
      }), {status: 200});
    }
    return new Response(JSON.stringify(states.shift()), {status: 200});
  },
});
console.log(JSON.stringify({payload, calls, progress}));
"""
    )
    assert output["payload"]["status"] == "succeeded"
    assert output["payload"]["transport"] == "poll"
    assert output["payload"]["result"]["answer"] == "durable result"
    assert any("/events" in url for url in output["calls"]) is False
    assert sum("/result" in url for url in output["calls"]) == 1
    assert output["progress"][0] == ["queued", 0]
    assert output["progress"][-1] == ["succeeded", 1]


def test_job_stream_falls_back_to_polling_when_sse_breaks() -> None:
    output = _run_node(
        r"""
const calls = [];
const payload = await context.MatAIJobStream.wait("job_fallback", {
  headers: {},
  preferPolling: false,
  connectTimeoutMs: 100,
  idleTimeoutMs: 500,
  pollIntervalMs: 1,
  requestTimeoutMs: 1000,
  fetchImpl: async (url) => {
    calls.push(url);
    if (url.includes("/events")) throw new TypeError("tunnel stream reset");
    if (url.includes("/result")) {
      return new Response(JSON.stringify({
        status: "succeeded",
        result: {answer: "recovered by polling"},
      }), {status: 200});
    }
    return new Response(JSON.stringify({
      job: {status: "succeeded", progress: 1},
    }), {status: 200});
  },
});
console.log(JSON.stringify({payload, calls}));
"""
    )
    assert output["payload"]["status"] == "succeeded"
    assert output["payload"]["transport"] == "poll"
    assert output["payload"]["result"]["answer"] == "recovered by polling"
    assert "/events" in output["calls"][0]
    assert any("/result" in url for url in output["calls"])


def test_job_stream_reads_complete_sse_result_without_polling() -> None:
    output = _run_node(
        r"""
const calls = [];
const sse = [
  'event: status\ndata: {"status":"running","progress":0.5,"attempt_count":1,"max_attempts":1,"checkpoint":{"stage":"extract","detail":"提取曲线"}}\n\n',
  'event: result\ndata: {"answer":"sse result"}\n\n',
  'event: done\ndata: {"status":"succeeded","job_id":"job_sse"}\n\n',
].join("");
const payload = await context.MatAIJobStream.wait("job_sse", {
  headers: {},
  preferPolling: false,
  connectTimeoutMs: 1000,
  idleTimeoutMs: 1000,
  fetchImpl: async (url) => {
    calls.push(url);
    return new Response(new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(sse));
        controller.close();
      },
    }), {status: 200, headers: {"Content-Type": "text/event-stream"}});
  },
});
console.log(JSON.stringify({payload, calls}));
"""
    )
    assert output["payload"]["status"] == "succeeded"
    assert output["payload"]["transport"] == "sse"
    assert output["payload"]["result"]["answer"] == "sse result"
    assert len(output["calls"]) == 1
    assert "/events" in output["calls"][0]


def test_job_stream_maps_known_failures_to_actionable_chinese() -> None:
    output = _run_node(
        r"""
const attachment = context.MatAIJobStream.errorMessage(
  "attachment_required",
  "attachment_required"
);
const model = context.MatAIJobStream.errorMessage(
  "model_unavailable",
  "ConnectError: [Errno 111] Connection refused"
);
const custom = context.MatAIJobStream.errorMessage(
  "custom_error",
  "可复核的原始错误说明"
);
console.log(JSON.stringify({attachment, model, custom}));
"""
    )
    assert "请先添加要分析的图谱或 PDF 附件" in output["attachment"]
    assert "模型服务暂不可用" in output["model"]
    assert "ConnectError" not in output["model"]
    assert output["custom"] == "可复核的原始错误说明"


def test_job_stream_formats_structured_validation_errors_without_object_strings() -> None:
    output = _run_node(
        r"""
const detail = [
  {
    type: "string_too_long",
    loc: ["body", "conversation", 2, "content"],
    msg: "String should have at most 4000 characters",
    ctx: {max_length: 4000},
  },
];
const message = context.MatAIJobStream.errorMessage(
  "request_validation_failed",
  detail
);
const nested = context.MatAIJobStream.errorMessage(
  {code: "custom_error"},
  {error: {detail: "上游返回可读说明"}}
);
const objectOnly = context.MatAIJobStream.errorMessage(
  "server_error",
  {unknown: true},
  "服务返回未知错误"
);
console.log(JSON.stringify({message, nested, objectOnly}));
"""
    )
    assert "会话历史.2.消息内容" in output["message"]
    assert "String should have at most 4000 characters" in output["message"]
    assert "[object Object]" not in output["message"]
    assert output["nested"] == "上游返回可读说明"
    assert output["objectOnly"] == "服务返回未知错误"


def test_job_stream_does_not_misreport_dead_tunnel_as_missing_job() -> None:
    output = _run_node(
        r"""
async function capture(response) {
  try {
    await context.MatAIJobStream.wait("job_tunnel_route", {
      preferPolling: true,
      requestTimeoutMs: 1000,
      fetchImpl: async () => response,
    });
    return null;
  } catch (error) {
    return {
      message: error.message,
      code: error.code,
      status: error.status,
      retryable: error.retryable,
    };
  }
}
const expiredTunnel = await capture(new Response(
  "No matching tunnelmole domain for expired-route.tunnelmole.net",
  {status: 404, headers: {"Content-Type": "text/plain"}}
));
const missingJob = await capture(new Response(
  JSON.stringify({detail: "job not found"}),
  {status: 404, headers: {"Content-Type": "application/json"}}
));
console.log(JSON.stringify({expiredTunnel, missingJob}));
"""
    )
    assert "分享链接已失效" in output["expiredTunnel"]["message"]
    assert "任务不存在" not in output["expiredTunnel"]["message"]
    assert output["expiredTunnel"]["code"] == "tunnel_route_unavailable"
    assert output["expiredTunnel"]["retryable"] is False
    assert "任务不存在" in output["missingJob"]["message"]
