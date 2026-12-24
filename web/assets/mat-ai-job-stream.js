/* Shared durable job transport for Mat-AI browser pages.
 *
 * Local pages use the low-latency SSE endpoint. Public tunnels and interrupted
 * streams fall back to short HTTP status polls, so a dropped stream never
 * turns a durable backend job into a false UI failure.
 */
(() => {
  "use strict";

  const TERMINAL = new Set(["succeeded", "failed", "cancelled"]);
  const RETRYABLE_HTTP = new Set([408, 425, 429, 500, 502, 503, 504]);
  const DEFAULTS = {
    connectTimeoutMs: 6000,
    idleTimeoutMs: 45000,
    requestTimeoutMs: 15000,
    pollIntervalMs: 1000,
    maxTransientFailures: 24,
  };

  const FRIENDLY_ERRORS = Object.freeze({
    attachment_required: "请先添加要分析的图谱或 PDF 附件。",
    model_unavailable: "模型服务暂不可用；图片或 PDF 的确定性分析仍可正常使用。",
    service_unavailable: "依赖服务暂不可用，请稍后重试；图片或 PDF 的确定性分析通常不依赖模型。",
  });

  const FIELD_LABELS = Object.freeze({
    body: "请求体",
    message: "问题内容",
    attachment_path: "附件路径",
    conversation: "会话历史",
    role: "消息角色",
    content: "消息内容",
    answer_mode: "回答模式",
    session_id: "会话编号",
    tool_name: "工具名称",
    arguments: "工具参数",
  });

  function detailText(value, depth = 0) {
    if (value === null || value === undefined || depth > 5) return "";
    if (typeof value === "string") return value.trim();
    if (typeof value === "number" || typeof value === "boolean") return String(value);
    if (Array.isArray(value)) {
      return value
        .map((item) => detailText(item, depth + 1))
        .filter(Boolean)
        .join("；");
    }
    if (typeof value !== "object") return String(value || "").trim();

    // FastAPI/Pydantic validation items: {loc: ["body", "conversation", 2, "content"], msg, type}
    if (Array.isArray(value.loc) || value.loc || value.msg || value.type) {
      const loc = Array.isArray(value.loc)
        ? value.loc.map((part) => FIELD_LABELS[String(part)] || String(part)).join(".")
        : String(value.loc || "");
      const message = detailText(value.msg || value.message || value.type || "", depth + 1);
      return [loc, message].filter(Boolean).join("：");
    }

    const candidates = [
      value.detail,
      value.error_detail,
      value.message,
      value.msg,
      value.payload?.detail,
      value.payload?.message,
      value.error?.detail,
      value.error?.message,
      value.error,
      value.cause?.message,
    ];
    for (const candidate of candidates) {
      if (candidate === undefined || candidate === value) continue;
      const text = detailText(candidate, depth + 1);
      if (text) return text;
    }
    return "";
  }

  function errorCode(value) {
    if (typeof value === "string") return value.trim();
    if (!value || typeof value !== "object") return "";
    for (const candidate of [
      value.error_code,
      value.code,
      value.error?.code,
      value.detail,
    ]) {
      if (typeof candidate === "string" && candidate.trim()) return candidate.trim();
    }
    return "";
  }

  function errorMessage(code, detail = "", fallback = "") {
    const normalizedCode = errorCode(code);
    if (FRIENDLY_ERRORS[normalizedCode]) {
      return FRIENDLY_ERRORS[normalizedCode];
    }
    const normalizedDetail = detailText(detail);
    if (normalizedDetail && normalizedDetail !== "[object Object]") {
      return normalizedDetail;
    }
    const normalizedFallback = detailText(fallback);
    if (normalizedFallback && normalizedFallback !== "[object Object]") {
      return normalizedFallback;
    }
    return normalizedCode ? `请求失败（${normalizedCode}）。` : "请求失败，请稍后重试。";
  }

  class JobStreamError extends Error {
    constructor(message, {status = 0, code = "job_stream_error", retryable = false, jobId = "", cause} = {}) {
      super(message);
      this.name = "JobStreamError";
      this.status = status;
      this.code = code;
      this.retryable = retryable;
      this.jobId = jobId;
      if (cause) this.cause = cause;
    }
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));

  function normalizeJob(raw, jobId) {
    const checkpoint = raw?.checkpoint || raw?.checkpoint_json || {};
    return {
      ...(raw || {}),
      job_id: jobId,
      status: String(raw?.status || "queued"),
      progress: Number(raw?.progress || 0),
      checkpoint,
      checkpoint_json: checkpoint,
    };
  }

  function httpError(status, payload = {}, jobId = "", responseMeta = {}) {
    const rawText = String(responseMeta.rawText || "");
    const isJson = responseMeta.isJson !== false;
    const tunnelDomainLost = /no matching tunnelmole domain/i.test(rawText);
    const nonJsonGateway404 = status === 404 && !isJson;
    let code = errorCode(payload) || `http_${status}`;
    let message = `任务状态查询失败（HTTP ${status}/${code}）。`;
    if (status === 401 || status === 403) message = "访问凭证已失效或无权限，请重新打开分享链接。";
    if (tunnelDomainLost) {
      code = "tunnel_route_unavailable";
      message = "当前分享链接已失效，请重新打开最新分享链接；后台任务不会因此丢失。";
    } else if (nonJsonGateway404) {
      code = "tunnel_route_unavailable";
      message = "当前访问入口已失效或不可达，请重新打开最新分享链接；后台任务不会因此丢失。";
    } else if (status === 404) {
      message = "任务不存在，或当前账号无权访问该任务。";
    }
    return new JobStreamError(message, {
      status,
      code,
      retryable: RETRYABLE_HTTP.has(status),
      jobId,
    });
  }

  async function responseDetails(response) {
    let rawText = "";
    try { rawText = await response.text(); } catch (_error) { rawText = ""; }
    let payload = {};
    let isJson = false;
    if (rawText.trim()) {
      try {
        payload = JSON.parse(rawText);
        isJson = true;
      } catch (_error) {
        payload = {};
        isJson = false;
      }
    }
    return {payload, rawText, isJson};
  }

  async function requestJson(url, options) {
    const controller = new AbortController();
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, options.requestTimeoutMs);
    try {
      const response = await options.fetchImpl(url, {
        headers: options.headers,
        cache: "no-store",
        signal: controller.signal,
      });
      const details = await responseDetails(response);
      if (!response.ok) {
        throw httpError(response.status, details.payload, options.jobId, details);
      }
      return details.payload;
    } catch (error) {
      if (error instanceof JobStreamError) throw error;
      throw new JobStreamError(
        timedOut ? "任务状态查询超时，正在重试。" : "网络连接中断，正在重试。",
        {
          code: timedOut ? "timeout" : "network_error",
          retryable: true,
          jobId: options.jobId,
          cause: error,
        }
      );
    } finally {
      clearTimeout(timer);
    }
  }

  function parseSseBlock(block) {
    let eventName = "message";
    let dataText = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      if (line.startsWith("data:")) dataText += line.slice(5).trim();
    }
    return dataText ? {eventName, data: JSON.parse(dataText)} : null;
  }

  async function readSse(jobId, options) {
    const controller = new AbortController();
    let timer = null;
    let timedOut = false;
    const arm = (milliseconds) => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, milliseconds);
    };
    let updates = 0;
    try {
      arm(options.connectTimeoutMs);
      const response = await options.fetchImpl(
        `/v1/jobs/${encodeURIComponent(jobId)}/events?after_event_id=0`,
        {headers: options.headers, cache: "no-store", signal: controller.signal}
      );
      clearTimeout(timer);
      if (!response.ok) {
        const details = await responseDetails(response);
        throw httpError(response.status, details.payload, jobId, details);
      }
      if (!response.body?.getReader) {
        throw new JobStreamError("当前浏览器不支持流式读取。", {code: "sse_unavailable", retryable: true, jobId});
      }

      arm(options.idleTimeoutMs);
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finalStatus = "";
      let finalResult = null;
      let lastState = null;
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        arm(options.idleTimeoutMs);
        buffer += decoder.decode(value, {stream: true}).replace(/\r\n/g, "\n");
        let boundary = buffer.indexOf("\n\n");
        while (boundary >= 0) {
          const block = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          let event = null;
          try { event = parseSseBlock(block); } catch (_error) {
            throw new JobStreamError("SSE 数据不完整。", {code: "sse_parse_error", retryable: true, jobId});
          }
          if (event?.eventName === "status") {
            lastState = normalizeJob(event.data, jobId);
            options.onProgress(lastState, updates++);
          } else if (event?.eventName === "answer_delta") {
            const delta = String(event.data?.delta || "");
            if (delta) options.onAnswerDelta(delta, event.data);
          } else if (event?.eventName === "result") {
            finalResult = event.data || {};
          } else if (event?.eventName === "done") {
            finalStatus = String(event.data?.status || "");
          }
          boundary = buffer.indexOf("\n\n");
        }
      }
      if (TERMINAL.has(finalStatus) && finalResult !== null) {
        return {
          status: finalStatus,
          result: finalResult,
          job: normalizeJob({...lastState, status: finalStatus, progress: 1}, jobId),
          error_code: lastState?.error_code || null,
          error_detail: lastState?.error_detail || null,
          transport: "sse",
        };
      }
      throw new JobStreamError("SSE 连接提前结束。", {code: "sse_incomplete", retryable: true, jobId});
    } catch (error) {
      if (error instanceof JobStreamError) throw error;
      throw new JobStreamError("SSE 连接中断。", {
        code: timedOut ? "sse_timeout" : "sse_network_error",
        retryable: true,
        jobId,
        cause: error,
      });
    } finally {
      clearTimeout(timer);
      controller.abort();
    }
  }

  async function pollJob(jobId, options) {
    let failures = 0;
    let updates = 0;
    let lastSignature = "";
    const seenAnswerEvents = new Set();
    const failOrWait = async (error, exhaustedMessage) => {
      if (!(error instanceof JobStreamError) || !error.retryable) throw error;
      failures += 1;
      if (failures >= options.maxTransientFailures) {
        throw new JobStreamError(`${exhaustedMessage}（${jobId}）`, {
          status: error.status,
          code: error.code,
          retryable: false,
          jobId,
          cause: error,
        });
      }
      await sleep(Math.min(4000, 600 * 2 ** Math.min(failures - 1, 3)));
    };

    while (true) {
      let detail;
      try {
        detail = await requestJson(
          `/v1/jobs/${encodeURIComponent(jobId)}?include_result=false`,
          {...options, jobId}
        );
        if (!detail?.job || typeof detail.job !== "object") {
          throw new JobStreamError("任务状态响应格式异常。", {code: "invalid_job_detail", retryable: true, jobId});
        }
        failures = 0;
      } catch (error) {
        await failOrWait(error, "网络持续中断，任务仍在后台运行，恢复后可继续查询");
        continue;
      }

      const job = normalizeJob(detail.job, jobId);
      for (const item of detail.events || []) {
        if (item?.event_type !== "answer_delta") continue;
        const marker = item.event_id ?? item.payload_json?.sequence;
        if (marker !== undefined && marker !== null) {
          if (seenAnswerEvents.has(String(marker))) continue;
          seenAnswerEvents.add(String(marker));
        }
        const delta = String(item.payload_json?.delta || "");
        if (delta) options.onAnswerDelta(delta, item);
      }
      const signature = JSON.stringify([
        job.status, job.progress, job.attempt_count, job.max_attempts,
        job.checkpoint, job.error_code, job.error_detail,
      ]);
      if (signature !== lastSignature) {
        lastSignature = signature;
        options.onProgress(job, updates++);
      }
      if (!TERMINAL.has(job.status)) {
        await sleep(options.pollIntervalMs);
        continue;
      }

      while (true) {
        try {
          const resultPayload = await requestJson(
            `/v1/jobs/${encodeURIComponent(jobId)}/result`,
            {...options, jobId}
          );
          if (!resultPayload?.status) {
            throw new JobStreamError("任务结果响应格式异常。", {code: "invalid_job_result", retryable: true, jobId});
          }
          const status = String(resultPayload.status);
          return {
            status,
            result: resultPayload.result || {},
            job: normalizeJob({
              ...job,
              status,
              progress: 1,
              error_code: resultPayload.error_code ?? job.error_code,
              error_detail: resultPayload.error_detail ?? job.error_detail,
            }, jobId),
            error_code: resultPayload.error_code ?? job.error_code ?? null,
            error_detail: resultPayload.error_detail ?? job.error_detail ?? null,
            transport: "poll",
          };
        } catch (error) {
          await failOrWait(error, "任务已结束，但结果暂时无法下载，请稍后重试");
        }
      }
    }
  }

  async function wait(jobId, options = {}) {
    if (!jobId) throw new JobStreamError("缺少任务编号。", {code: "missing_job_id"});
    const config = {...DEFAULTS, ...options, jobId};
    config.headers = typeof options.headers === "function" ? options.headers() : {...(options.headers || {})};
    config.fetchImpl = options.fetchImpl || window.fetch.bind(window);
    config.onProgress = typeof options.onProgress === "function" ? options.onProgress : () => {};
    config.onAnswerDelta = typeof options.onAnswerDelta === "function" ? options.onAnswerDelta : () => {};

    const host = String(globalThis.location?.hostname || "").toLowerCase();
    const preferPolling = options.preferPolling ?? /(^|\.)tunnelmole\.net$/.test(host);
    if (!preferPolling) {
      try {
        return await readSse(jobId, config);
      } catch (error) {
        if (!(error instanceof JobStreamError) || !error.retryable || [401, 403, 404].includes(error.status)) {
          throw error;
        }
      }
    }
    return pollJob(jobId, config);
  }

  globalThis.MatAIJobStream = Object.freeze({
    wait,
    errorMessage,
    formatErrorDetail: (value) => detailText(value),
    errorCode,
    JobStreamError,
  });
})();
