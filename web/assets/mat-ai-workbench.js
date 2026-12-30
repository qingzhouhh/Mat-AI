/* Research Workbench: read-only Job evidence UI.
 *
 * The page is a presentation layer over persisted Job/Artifact/Trace/Review
 * data. It never creates or mutates jobs, tools, reviews or artifacts.
 */
(() => {
  "use strict";

  const TERMINAL = new Set(["succeeded", "failed", "cancelled"]);
  const STATUS_LABELS = Object.freeze({
    queued: "排队中",
    running: "运行中",
    succeeded: "执行完成",
    failed: "执行失败",
    cancelled: "已取消",
    ok: "正常",
    success: "成功",
    degraded: "降级",
    needs_review: "需人工复核",
    pending: "待复核",
    accepted: "已接受",
    rejected: "已拒绝",
    changes_requested: "已请求修改",
    partial: "部分可用",
    unavailable: "不可用",
    error: "错误",
    missing: "缺失",
    passed: "通过",
    not_checked: "未检查",
    stale: "已过期",
    unknown: "未知"
  });
  const STATUS_TONES = new Set([
    "queued", "running", "succeeded", "failed", "cancelled", "ok",
    "success", "degraded", "needs_review", "pending", "accepted",
    "rejected", "changes_requested", "partial", "unavailable", "error",
    "missing", "not_checked", "unknown", "stale"
  ]);
  const REVIEW_LABELS = Object.freeze({
    pending: "待复核",
    accepted: "已接受",
    rejected: "已拒绝",
    changes_requested: "已请求修改"
  });
  const REVIEW_DECISIONS = Object.freeze({
    accept: "接受",
    reject: "拒绝",
    request_changes: "请求修改"
  });
  const TRACE_LABELS = Object.freeze({
    success: "成功",
    degraded: "降级",
    timeout: "超时",
    model_failure: "模型失败",
    internal_failure: "内部失败",
    unavailable: "服务不可用",
    error: "错误"
  });

  function text(value, fallback = "") {
    if (value === null || value === undefined) return fallback;
    const result = String(value).trim();
    return result || fallback;
  }

  function number(value, fallback = 0) {
    const result = Number(value);
    return Number.isFinite(result) ? result : fallback;
  }

  function formatStatus(status) {
    const key = text(status, "unknown").toLowerCase();
    return STATUS_LABELS[key] || key;
  }

  function statusClass(status) {
    const key = text(status, "unknown").toLowerCase();
    if (STATUS_TONES.has(key)) return key;
    return "unknown";
  }

  function formatTime(value) {
    const raw = text(value);
    if (!raw) return "—";
    const parsed = new Date(raw);
    if (Number.isNaN(parsed.getTime())) return raw;
    return parsed.toLocaleString("zh-CN", {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false
    });
  }

  function formatDuration(value) {
    if (value === null || value === undefined || value === "") return "—";
    const ms = number(value, NaN);
    if (!Number.isFinite(ms)) return "—";
    if (ms < 1000) return `${Math.round(ms * 10) / 10} ms`;
    if (ms < 60000) return `${(ms / 1000).toFixed(2)} s`;
    return `${(ms / 60000).toFixed(2)} min`;
  }

  function formatBytes(value) {
    const bytes = number(value, NaN);
    if (!Number.isFinite(bytes) || bytes < 0) return "—";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  }

  function shortId(value, size = 14) {
    const raw = text(value, "—");
    return raw.length > size ? `${raw.slice(0, size)}…` : raw;
  }

  function safeDownloadUrl(value) {
    const raw = text(value);
    if (!raw.startsWith("/v1/") || raw.startsWith("//") || raw.includes("..")) {
      return null;
    }
    return raw;
  }

  function sectionLabel(section) {
    const status = text(section?.status, "unknown");
    return formatStatus(status);
  }

  function summarizeWorkbench(payload) {
    const value = payload && typeof payload === "object" ? payload : {};
    return {
      job_status: text(value.job?.status, "unknown"),
      result_status: text(value.result?.status, value.result?.available ? "unknown" : "unavailable"),
      aggregation_complete: value.aggregation?.complete === true,
      artifact_count: Array.isArray(value.artifacts?.items) ? value.artifacts.items.length : 0,
      trace_count: Array.isArray(value.traces?.items) ? value.traces.items.length : 0,
      review_count: Array.isArray(value.reviews?.items) ? value.reviews.items.length : 0
    };
  }

  function summarizeJobInput(input) {
    const summary = input && typeof input === "object" ? input.summary : input;
    if (!summary || typeof summary !== "object" || Array.isArray(summary)) {
      return "";
    }
    for (const key of ["message", "question", "prompt", "goal"]) {
      const value = text(summary[key]);
      if (value) return value;
    }
    const tool = text(summary.tool_name);
    if (tool) {
      const args = summary.arguments && typeof summary.arguments === "object"
        ? JSON.stringify(summary.arguments)
        : "";
      return text(args ? `${tool} · ${args}` : tool).slice(0, 500);
    }
    const compact = JSON.stringify(summary);
    return compact && compact !== "{}" ? compact.slice(0, 500) : "";
  }

  function safeErrorText(error, fallback = "请求失败，请稍后重试。") {
    if (!error) return fallback;
    if (typeof error === "string") return text(error, fallback);
    const message = text(error.message);
    const code = text(error.code || error.data?.error_code || error.data?.detail);
    if (message && !/\[object Object\]/.test(message)) return message;
    return code || fallback;
  }

  function node(doc, tag, className = "", value = "") {
    const element = doc.createElement(tag);
    if (className) element.className = className;
    if (value !== "") element.textContent = value;
    return element;
  }

  function appendKv(doc, container, entries) {
    const list = node(doc, "dl");
    for (const [label, value, mono = false] of entries) {
      if (value === null || value === undefined || value === "") continue;
      const term = node(doc, "dt", "", label);
      const detail = node(doc, "dd", mono ? "mono" : "", String(value));
      list.append(term, detail);
    }
    container.appendChild(list);
    return list;
  }

  function badge(doc, status, label = "") {
    const value = text(status, "unknown").toLowerCase();
    return node(
      doc,
      "span",
      `wb-status ${statusClass(value)}`,
      label || formatStatus(value)
    );
  }

  function statusSummary(doc, section) {
    const wrap = node(doc, "div", "wb-section-heading");
    const title = node(doc, "h4", "", section.title || "证据");
    const meta = node(doc, "div", "wb-chip-row");
    meta.append(badge(doc, section.status));
    if (section.truncated) meta.append(node(doc, "span", "wb-chip", "已截断"));
    wrap.append(title, meta);
    return wrap;
  }

  function warningText(warnings) {
    return Array.isArray(warnings) && warnings.length
      ? warnings.map((item) => text(item)).filter(Boolean).join(" · ")
      : "";
  }

  class Workbench {
    constructor(root, options = {}) {
      this.root = root;
      this.options = options;
      this.doc = root.ownerDocument || globalThis.document;
      this.request = typeof options.request === "function" ? options.request : null;
      this.headers = typeof options.headers === "function"
        ? options.headers
        : () => ({});
      this.fetchImpl = options.fetchImpl ||
        (typeof globalThis.fetch === "function" ? globalThis.fetch.bind(globalThis) : null);
      this.jobStream = options.jobStream || globalThis.MatAIJobStream || null;
      this.readiness = options.readiness || globalThis.MatAiResearchReadiness || null;
      this.jobs = [];
      this.selectedJobId = null;
      this.workbench = null;
      this.jobAbort = null;
      this.selectionToken = 0;
      this.streamToken = 0;
      this.loaded = false;
      this.systemLoaded = false;
      this.diagnosticsLoaded = false;

      this.els = {
        jobList: this.byId("wbJobList"),
        jobCount: this.byId("wbJobCount"),
        detail: this.byId("wbJobDetail"),
        system: this.byId("wbSystemStatus"),
        diagnostics: this.byId("wbDiagnostics"),
        diagnosticsBody: this.byId("wbDiagnosticsBody"),
        refreshJobs: this.byId("wbRefreshJobs"),
        refreshSystem: this.byId("wbRefreshSystem")
      };
      this.bind();
    }

    byId(id) {
      return this.root.querySelector(`#${id}`) || this.doc.getElementById(id);
    }

    bind() {
      this.els.refreshJobs?.addEventListener("click", () => {
        this.loadJobs().catch(() => {});
      });
      this.els.refreshSystem?.addEventListener("click", () => {
        this.loadSystem().catch(() => {});
      });
      this.els.diagnostics?.addEventListener("toggle", () => {
        if (this.els.diagnostics.open && !this.diagnosticsLoaded) {
          this.loadDiagnostics().catch(() => {});
        }
      });
    }

    async call(path, options = {}) {
      if (this.request) return this.request(path, options);
      if (!this.fetchImpl) throw new Error("浏览器 fetch 不可用");
      const response = await this.fetchImpl(path, {
        ...options,
        headers: { ...this.headers(options.json === true), ...(options.headers || {}) }
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        const failure = new Error(text(payload.detail || payload.error_code, `HTTP ${response.status}`));
        failure.status = response.status;
        failure.code = text(payload.error_code || payload.detail);
        failure.data = payload;
        throw failure;
      }
      return payload;
    }

    activate() {
      if (this.loaded) return Promise.resolve();
      this.loaded = true;
      // Start independently so a slow system probe cannot delay the Job list.
      const jobsPromise = this.loadJobs();
      const systemPromise = this.loadSystem();
      return Promise.allSettled([jobsPromise, systemPromise]);
    }

    async loadJobs() {
      if (this.els.refreshJobs) this.els.refreshJobs.disabled = true;
      if (this.els.jobList) {
        this.els.jobList.replaceChildren(node(this.doc, "div", "wb-loading", "正在读取任务列表…"));
      }
      try {
        const payload = await this.call("/v1/jobs?limit=50");
        this.jobs = Array.isArray(payload?.jobs) ? payload.jobs : [];
        this.renderJobs();
        const preferred = this.jobs.find((item) => item.job_id === this.selectedJobId) || this.jobs[0];
        if (!this.selectedJobId && preferred) {
          await this.selectJob(preferred.job_id);
        } else if (this.selectedJobId) {
          this.renderJobs();
        }
      } catch (error) {
        if (this.els.jobList) {
          this.els.jobList.replaceChildren(
            node(this.doc, "div", "wb-error", `任务列表读取失败：${safeErrorText(error)}`)
          );
        }
      } finally {
        if (this.els.refreshJobs) this.els.refreshJobs.disabled = false;
      }
    }

    renderJobs() {
      if (!this.els.jobList) return;
      this.els.jobList.replaceChildren();
      if (this.els.jobCount) this.els.jobCount.textContent = `${this.jobs.length} 个`;
      if (!this.jobs.length) {
        this.els.jobList.append(node(this.doc, "div", "wb-empty", "当前身份下没有任务。先在对话或工具入口提交任务，再回到这里查看证据。"));
        return;
      }
      for (const job of this.jobs) {
        const button = node(this.doc, "button", "wb-job-item");
        button.type = "button";
        button.dataset.jobId = text(job.job_id);
        if (job.job_id === this.selectedJobId) button.classList.add("active");
        const head = node(this.doc, "div", "wb-job-meta");
        head.append(
          node(this.doc, "strong", "", text(job.operation, "未命名任务")),
          badge(this.doc, job.status)
        );
        button.append(
          head,
          node(this.doc, "small", "wb-mono", shortId(job.job_id, 22)),
          node(this.doc, "small", "", `${Math.round(number(job.progress) * 100)}% · ${formatTime(job.created_at)}`)
        );
        button.addEventListener("click", () => this.selectJob(job.job_id));
        this.els.jobList.appendChild(button);
      }
    }

    async selectJob(jobId) {
      const normalized = text(jobId);
      if (!normalized) return;
      this.selectedJobId = normalized;
      this.selectionToken += 1;
      this.streamToken += 1;
      const token = this.selectionToken;
      this.jobAbort?.abort?.();
      const controller = typeof AbortController === "function" ? new AbortController() : null;
      this.jobAbort = controller;
      this.renderJobs();
      this.renderLoading();
      await this.loadCurrentWorkbench(token, { controller, watch: true });
    }

    async loadCurrentWorkbench(token, { controller = null, watch = false } = {}) {
      if (!this.selectedJobId) return;
      try {
        const jobId = encodeURIComponent(this.selectedJobId);
        const payload = await this.call(
          `/v1/jobs/${jobId}/workbench?event_limit=50&artifact_limit=50&trace_limit=20&review_limit=50`,
          controller ? { signal: controller.signal } : {}
        );
        if (token !== this.selectionToken) return;
        this.workbench = payload;
        this.renderWorkbench(payload);
        const job = payload?.job || {};
        if (watch && !TERMINAL.has(text(job.status)) && this.jobStream?.wait) {
          this.watchRunningJob(jobId, job);
        }
      } catch (error) {
        if (error?.name === "AbortError" || token !== this.selectionToken) return;
        this.renderDetailError(error);
      } finally {
        if (this.jobAbort === controller) this.jobAbort = null;
      }
    }

    refreshSelectedJob() {
      if (!this.selectedJobId) return Promise.resolve();
      this.selectionToken += 1;
      const token = this.selectionToken;
      return this.loadCurrentWorkbench(token, { watch: true });
    }

    watchRunningJob(jobId, initialJob) {
      const streamToken = ++this.streamToken;
      this.updateLiveProgress(initialJob, 0);
      this.jobStream.wait(jobId, {
        headers: this.headers(false),
        fetchImpl: this.fetchImpl || undefined,
        onProgress: (job, updates) => {
          if (streamToken !== this.streamToken) return;
          this.updateLiveProgress(job, updates);
        }
      }).then(() => {
        if (streamToken !== this.streamToken || jobId !== this.selectedJobId) return;
        // Refresh once on terminal state, not for every streamed progress event.
        this.selectionToken += 1;
        this.loadCurrentWorkbench(this.selectionToken, { watch: false }).catch(() => {});
      }).catch((error) => {
        if (streamToken !== this.streamToken) return;
        this.setLiveWarning(`实时状态流中断，任务仍在后台运行：${safeErrorText(error)}`);
      });
    }

    updateLiveProgress(job, updates) {
      const target = this.byId("wbLiveProgress");
      if (!target) return;
      target.classList.remove("wb-hidden");
      target.textContent = `任务${formatStatus(job.status)} · 进度 ${Math.round(number(job.progress) * 100)}% · 已接收 ${number(updates)} 次更新`;
    }

    setLiveWarning(message) {
      const target = this.byId("wbLiveWarning");
      if (!target) return;
      target.classList.remove("wb-hidden");
      target.textContent = message;
    }

    renderLoading() {
      if (!this.els.detail) return;
      this.els.detail.replaceChildren(
        node(this.doc, "div", "wb-loading", "正在聚合任务、Artifact、Trace 与 Review 证据…")
      );
    }

    renderDetailError(error) {
      if (!this.els.detail) return;
      const box = node(this.doc, "div", "wb-error");
      box.append(node(this.doc, "strong", "", "任务证据加载失败"));
      const detail = node(this.doc, "p", "", safeErrorText(error));
      const retry = node(this.doc, "button", "wb-button", "重试");
      retry.type = "button";
      retry.addEventListener("click", () => this.refreshSelectedJob());
      box.append(detail, retry);
      this.els.detail.replaceChildren(box);
    }

    renderWorkbench(payload) {
      if (!this.els.detail) return;
      this.els.detail.replaceChildren();
      const inner = node(this.doc, "div", "wb-detail-inner");
      this.els.detail.appendChild(inner);

      const aggregation = payload?.aggregation || {};
      if (aggregation.complete !== true) {
        const warnings = warningText(aggregation.warnings);
        inner.append(node(
          this.doc,
          "div",
          "wb-banner",
          `当前证据未完整聚合${warnings ? `：${warnings}` : "，部分分区可能不可用。"}`
        ));
      }
      inner.append(this.renderJobCard(payload));
      inner.append(node(this.doc, "div", "wb-card", ""));
      inner.lastElementChild.append(this.renderResultCard(payload));
      inner.append(this.renderEventsSection(payload.events));
      inner.append(this.renderArtifactsSection(payload.artifacts));
      inner.append(this.renderTracesSection(payload.traces));
      inner.append(this.renderReviewsSection(payload.reviews));
    }

    renderJobCard(payload) {
      const job = payload?.job || {};
      const card = node(this.doc, "section", "wb-card");
      const head = node(this.doc, "div", "wb-card-head");
      const titleBox = node(this.doc, "div");
      titleBox.append(
        node(this.doc, "span", "wb-eyebrow", "Research Task"),
        node(this.doc, "h4", "", text(job.operation, "任务"))
      );
      const statuses = node(this.doc, "div", "wb-chip-row");
      statuses.append(badge(this.doc, job.status, `Job: ${formatStatus(job.status)}`));
      if (job.review_required) statuses.append(badge(this.doc, "needs_review"));
      head.append(titleBox, statuses);
      card.appendChild(head);

      const progress = node(this.doc, "progress");
      progress.max = 1;
      progress.value = Math.max(0, Math.min(1, number(job.progress)));
      progress.setAttribute("aria-label", "任务进度");
      card.appendChild(progress);
      const live = node(this.doc, "div", "wb-note wb-hidden", "");
      live.id = "wbLiveProgress";
      const warning = node(this.doc, "div", "wb-note wb-hidden", "");
      warning.id = "wbLiveWarning";
      card.append(live, warning);

      const inputSummary = summarizeJobInput(job.input);
      if (inputSummary) {
        card.append(node(this.doc, "p", "wb-note", `任务输入：${inputSummary}`));
      }

      appendKv(this.doc, card, [
        ["Job ID", text(job.job_id), true],
        ["工作流", text(job.workflow_id)],
        ["资源队列", text(job.resource_class)],
        ["创建时间", formatTime(job.created_at)],
        ["更新时间", formatTime(job.updated_at)],
        ["重试", `${number(job.attempt_count)} / ${number(job.max_attempts, 1)}`],
        ["错误码", text(job.error?.code), true],
        ["错误说明", text(job.error?.detail)]
      ]);
      return card;
    }

    renderResultCard(payload) {
      const fragment = this.doc.createDocumentFragment();
      fragment.append(
        node(this.doc, "span", "wb-eyebrow", "Result & Evidence"),
        node(this.doc, "h4", "", "结果质量与证据")
      );
      const result = payload?.result || {};
      if (result.available !== true) {
        fragment.append(node(this.doc, "p", "", "尚无可用结果，或结果存储不可用。"));
        return fragment;
      }
      const chips = node(this.doc, "div", "wb-chip-row");
      chips.append(
        badge(this.doc, result.status),
        badge(this.doc, result.outcome_class || "unknown"),
        badge(this.doc, result.review_required ? "needs_review" : "ok")
      );
      fragment.appendChild(chips);
      const summary = text(result.summary);
      if (summary) {
        fragment.append(node(this.doc, "p", "", `结果摘要：${summary}`));
      } else {
        fragment.append(node(this.doc, "p", "wb-note", "当前结果没有可展示的回答摘要；可继续查看 Trace、Artifact 或人工复核信息。"));
      }
      const readiness = result.readiness;
      if (readiness && typeof readiness === "object") {
        const readinessText = `${text(readiness.label || formatStatus(readiness.level), "未标记")}${text(readiness.summary) ? `：${text(readiness.summary)}` : ""}`;
        fragment.append(node(this.doc, "p", "", readinessText));
      }
      const counts = result.counts || {};
      appendKv(this.doc, fragment, [
        ["引用 Artifact", number(counts.artifact_ids)],
        ["引用 Trace", number(counts.trace_ids)],
        ["引用 Review", number(counts.review_ids)],
        ["省略字段", Array.isArray(result.omitted_fields) ? result.omitted_fields.join("、") : ""]
      ]);
      fragment.append(node(this.doc, "p", "wb-note", "结果状态描述任务产出的可用性与证据边界，不是科学准确率，也不能替代人工复核。"));
      return fragment;
    }

    renderEventsSection(section) {
      const wrap = node(this.doc, "section", "wb-section");
      wrap.append(statusSummary(this.doc, { title: "任务事件", ...(section || {}) }));
      if (!section || section.status === "unavailable") {
        wrap.append(node(this.doc, "p", "wb-note", "事件存储不可用；任务详情仍按数据库状态展示。"));
        return wrap;
      }
      const items = Array.isArray(section.items) ? section.items : [];
      if (!items.length) {
        wrap.append(node(this.doc, "p", "wb-note", "暂无任务事件。"));
        return wrap;
      }
      const list = node(this.doc, "div", "wb-stack");
      for (const item of items) {
        const row = node(this.doc, "div", "wb-item");
        const head = node(this.doc, "div", "wb-item-head");
        head.append(
          node(this.doc, "strong", "", `#${number(item.event_id)} · ${text(item.event_type, "event")}`),
          node(this.doc, "small", "", formatTime(item.created_at))
        );
        row.append(head, node(this.doc, "small", "", text(item.summary, "无摘要")));
        list.appendChild(row);
      }
      wrap.appendChild(list);
      return wrap;
    }

    renderArtifactsSection(section) {
      const wrap = node(this.doc, "section", "wb-section");
      wrap.append(statusSummary(this.doc, { title: "Artifacts", ...(section || {}) }));
      if (!section || section.status === "unavailable") {
        wrap.append(node(this.doc, "p", "wb-note", "Artifact 存储不可用，未创建替代记录。"));
        return wrap;
      }
      const items = Array.isArray(section.items) ? section.items : [];
      if (!items.length) {
        wrap.append(node(this.doc, "p", "wb-note", "当前任务没有显式关联的 Artifact。"));
        return wrap;
      }
      const list = node(this.doc, "div", "wb-stack");
      for (const item of items) {
        const row = node(this.doc, "div", "wb-item");
        const head = node(this.doc, "div", "wb-item-head");
        const title = node(this.doc, "strong", "", text(item.artifact_type, "artifact"));
        const chips = node(this.doc, "div", "wb-chip-row");
        chips.append(badge(this.doc, item.availability || (item.download_url ? "ok" : "missing")));
        head.append(title, chips);
        row.append(
          head,
          node(this.doc, "small", "wb-mono", text(item.artifact_id, "—")),
          node(this.doc, "small", "", `关联：${text(item.association_source, "unknown")} · ${formatBytes(item.size_bytes)} · ${formatTime(item.created_at)}`),
          node(this.doc, "small", "wb-mono", item.sha256 ? `SHA-256 ${shortId(item.sha256, 24)}` : "")
        );
        const url = safeDownloadUrl(item.download_url);
        if (url) {
          const tools = node(this.doc, "div", "wb-detail-tools");
          const download = node(this.doc, "button", "wb-button small", "下载");
          download.type = "button";
          download.addEventListener("click", () => this.downloadArtifact(url, item.artifact_id));
          tools.appendChild(download);
          row.appendChild(tools);
        }
        list.appendChild(row);
      }
      wrap.appendChild(list);
      const missing = Array.isArray(section.missing_reference_ids) ? section.missing_reference_ids : [];
      if (missing.length) {
        wrap.append(node(this.doc, "p", "wb-note", `缺失引用：${missing.join("、")}`));
      }
      const warnings = warningText(section.warnings);
      if (warnings) wrap.append(node(this.doc, "p", "wb-note", `提示：${warnings}`));
      return wrap;
    }

    renderTracesSection(section) {
      const wrap = node(this.doc, "section", "wb-section");
      wrap.append(statusSummary(this.doc, { title: "Trace 与工具调用", ...(section || {}) }));
      if (!section || section.status === "unavailable") {
        wrap.append(node(this.doc, "p", "wb-note", "Trace 存储不可用；不会从 task_id 或 workflow_id 猜测关联。"));
        return wrap;
      }
      const items = Array.isArray(section.items) ? section.items : [];
      if (!items.length) {
        wrap.append(node(this.doc, "p", "wb-note", "当前任务未声明可查询的 Trace。"));
        return wrap;
      }
      const list = node(this.doc, "div", "wb-stack");
      for (const trace of items) {
        const row = node(this.doc, "div", "wb-item");
        const head = node(this.doc, "div", "wb-item-head");
        const title = node(this.doc, "strong", "wb-mono", text(trace.trace_id, "trace"));
        const chips = node(this.doc, "div", "wb-chip-row");
        chips.append(
          badge(this.doc, trace.availability || "unknown"),
          badge(this.doc, trace.latest_status || "unknown"),
          trace.review_required ? badge(this.doc, "needs_review") : badge(this.doc, "ok")
        );
        head.append(title, chips);
        row.append(
          head,
          node(this.doc, "small", "", `${number(trace.step_count)} 步 · ${number(trace.invocation_count)} 次调用 · ${formatDuration(trace.duration_ms)}`)
        );
        const steps = Array.isArray(trace.steps) ? trace.steps : [];
        if (steps.length) {
          const stepList = node(this.doc, "div", "wb-steps");
          for (const step of steps) {
            const stepBox = node(this.doc, "div", `wb-step ${statusClass(step.status)}`);
            const retry = Array.isArray(step.retry_reasons) && step.retry_reasons.length
              ? ` · 重试原因：${step.retry_reasons.join("、")}`
              : "";
            const fallback = text(step.fallback_tool)
              ? ` · 降级到 ${text(step.fallback_tool)}`
              : "";
            stepBox.append(
              node(this.doc, "strong", "", `#${number(step.step_id)} ${text(step.tool_name, "tool")}`),
              node(this.doc, "small", "", `${formatStatus(step.status)} · ${number(step.attempts)} 次尝试 · ${formatDuration(step.duration_ms)}${retry}${fallback}`),
              node(this.doc, "small", "", TRACE_LABELS[text(step.outcome_class)] || text(step.outcome_class, "未分类"))
            );
            stepList.appendChild(stepBox);
          }
          row.appendChild(stepList);
        }
        if (trace.steps_truncated) row.append(node(this.doc, "small", "", "步骤列表已截断，请打开完整 Trace。"));
        const tools = node(this.doc, "div", "wb-detail-tools");
        const detailButton = node(this.doc, "button", "wb-button small", "查看完整 Trace");
        detailButton.type = "button";
        const detail = node(this.doc, "div", "wb-stack");
        detailButton.addEventListener("click", () => this.loadTraceDetail(trace.trace_id, detail));
        tools.append(detailButton);
        row.append(tools, detail);
        list.appendChild(row);
      }
      wrap.appendChild(list);
      return wrap;
    }

    renderReviewsSection(section) {
      const wrap = node(this.doc, "section", "wb-section");
      wrap.append(statusSummary(this.doc, { title: "人工复核与不可变修订", ...(section || {}) }));
      if (!section || section.status === "unavailable") {
        wrap.append(node(this.doc, "p", "wb-note", "Review 存储不可用；原始任务结果仍保留。"));
        return wrap;
      }
      const items = Array.isArray(section.items) ? section.items : [];
      if (!items.length) {
        appendNode(wrap, node(this.doc, "p", "wb-note", "当前任务没有人工复核项。"));
        return wrap;
      }
      const list = node(this.doc, "div", "wb-stack");
      const reviewIds = [];
      for (const review of items) {
        if (text(review.review_id)) reviewIds.push(text(review.review_id));
        const row = node(this.doc, "div", "wb-item");
        const head = node(this.doc, "div", "wb-item-head");
        const chips = node(this.doc, "div", "wb-chip-row");
        chips.append(badge(this.doc, review.status || "pending", REVIEW_LABELS[review.status] || formatStatus(review.status)));
        head.append(
          node(this.doc, "strong", "", text(review.display_name || review.panel_id || review.review_id, "复核项")),
          chips
        );
        row.append(head);
        if (text(review.caveat)) row.append(node(this.doc, "small", "", text(review.caveat)));
        if (Array.isArray(review.reasons) && review.reasons.length) {
          row.append(node(this.doc, "small", "", `原因：${review.reasons.map((item) => text(item)).filter(Boolean).join(" · ")}`));
        }
        row.append(node(
          this.doc,
          "small",
          "",
          `决定：${REVIEW_DECISIONS[text(review.decision)] || text(review.decision, "尚未决定")} · 复核人：${text(review.reviewer, "—")}`
        ));
        const revisions = Array.isArray(review.revisions) ? review.revisions : [];
        for (const revision of revisions) {
          const revisionBox = node(this.doc, "div", "wb-step");
          revisionBox.append(
            node(this.doc, "strong", "wb-mono", text(revision.revision_id, "revision")),
            node(this.doc, "small", "", `人工修订 · ${text(revision.corrected_by, "—")} · ${formatTime(revision.created_at)} · ${formatStatus(revision.availability || "missing")}`)
          );
          const url = safeDownloadUrl(revision.download_url);
          if (url) {
            const button = node(this.doc, "button", "wb-button small", "下载修订");
            button.type = "button";
            button.addEventListener("click", () => this.downloadArtifact(url, revision.artifact_id));
            revisionBox.appendChild(button);
          }
          row.appendChild(revisionBox);
        }
        const tools = node(this.doc, "div", "wb-detail-tools");
        const detailButton = node(this.doc, "button", "wb-button small", "查看复核详情");
        detailButton.type = "button";
        const detail = node(this.doc, "div", "wb-stack");
        detailButton.addEventListener("click", () => this.loadReviewDetail(review.review_id, detail));
        tools.append(detailButton);
        row.append(tools, detail);
        list.appendChild(row);
      }
      wrap.appendChild(list);
      if (this.readiness?.renderReview && reviewIds.length) {
        const entry = node(this.doc, "div", "wb-stack");
        entry.append(node(this.doc, "p", "wb-note", "人工审核只追加决定与不可变修订，不覆盖原始提取结果。"));
        this.readiness.renderReview(entry, { review_ids: reviewIds }, {
          headers: this.headers,
          reviewer: text(this.options.userId, "web-user"),
          open: false,
          onDecision: () => this.refreshSelectedJob()
        });
        wrap.appendChild(entry);
      }
      return wrap;
    }

    async loadTraceDetail(traceId, container) {
      if (!container) return;
      container.replaceChildren(node(this.doc, "div", "wb-loading", "正在读取完整 Trace…"));
      try {
        const payload = await this.call(`/v1/traces/${encodeURIComponent(traceId)}`);
        container.replaceChildren();
        const card = node(this.doc, "div", "wb-card");
        card.append(node(this.doc, "strong", "", "完整调用链"));
        appendKv(this.doc, card, [
          ["Trace ID", payload.trace_id, true],
          ["步骤", number(payload.chain?.step_count)],
          ["调用", number(payload.chain?.invocation_count)],
          ["调用列表截断", payload.invocations_truncated ? "是" : "否"]
        ]);
        if (payload.model_trace) {
          const model = payload.model_trace;
          appendKv(this.doc, card, [
            ["模型", text(model.model_id, "—")],
            ["模型版本", text(model.model_version, "—")],
            ["数据版本", text(model.data_version, "—")],
            ["状态", formatStatus(model.status)],
            ["延迟", formatDuration(model.latency_ms ?? model.duration_ms)]
          ]);
        }
        const pre = node(this.doc, "pre", "");
        pre.textContent = JSON.stringify({
          chain: payload.chain,
          model_trace: payload.model_trace || null
        }, null, 2);
        card.appendChild(pre);
        container.appendChild(card);
      } catch (error) {
        container.replaceChildren(node(this.doc, "div", "wb-error", `Trace 读取失败：${safeErrorText(error)}`));
      }
    }

    async loadReviewDetail(reviewId, container) {
      if (!container) return;
      container.replaceChildren(node(this.doc, "div", "wb-loading", "正在读取复核详情…"));
      try {
        const payload = await this.call(`/v1/reviews/${encodeURIComponent(reviewId)}`);
        const review = payload.review || {};
        const card = node(this.doc, "div", "wb-card");
        card.append(node(this.doc, "strong", "", "复核记录"));
        appendKv(this.doc, card, [
          ["Review ID", text(review.review_id), true],
          ["状态", REVIEW_LABELS[review.status] || formatStatus(review.status)],
          ["决定", REVIEW_DECISIONS[review.decision] || text(review.decision, "尚未决定")],
          ["复核人", text(review.reviewer, "—")],
          ["备注", text(review.notes, "—")],
          ["更新时间", formatTime(review.updated_at)],
          ["修订数量", Array.isArray(payload.revisions) ? payload.revisions.length : 0]
        ]);
        container.replaceChildren(card);
      } catch (error) {
        container.replaceChildren(node(this.doc, "div", "wb-error", `复核详情读取失败：${safeErrorText(error)}`));
      }
    }

    async downloadArtifact(url, artifactId) {
      const safeUrl = safeDownloadUrl(url);
      if (!safeUrl || !this.fetchImpl) return;
      try {
        const response = await this.fetchImpl(safeUrl, { headers: this.headers(false) });
        if (!response.ok) {
          let payload = {};
          try { payload = await response.json(); } catch (_) { payload = {}; }
          throw new Error(text(payload.detail || payload.error_code, `HTTP ${response.status}`));
        }
        const blob = await response.blob();
        const objectUrl = URL.createObjectURL(blob);
        const link = this.doc.createElement("a");
        link.href = objectUrl;
        link.download = text(artifactId, "artifact");
        this.doc.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      } catch (error) {
        this.setLiveWarning(`下载失败：${safeErrorText(error)}`);
      }
    }

    async loadSystem() {
      if (this.els.refreshSystem) this.els.refreshSystem.disabled = true;
      if (this.els.system) {
        this.els.system.replaceChildren(node(this.doc, "div", "wb-loading", "正在读取系统配置与就绪状态…"));
      }
      try {
        const [readyResult, versionResult, registryResult] = await Promise.allSettled([
          this.call("/ready"),
          this.call("/version"),
          this.call("/v1/mcp/registry")
        ]);
        const ready = readyResult.status === "fulfilled" ? readyResult.value : null;
        const version = versionResult.status === "fulfilled" ? versionResult.value : null;
        const registry = registryResult.status === "fulfilled" ? registryResult.value : null;
        this.renderSystem(ready, version, registry, {
          ready: readyResult.status === "rejected" ? readyResult.reason : null,
          version: versionResult.status === "rejected" ? versionResult.reason : null,
          registry: registryResult.status === "rejected" ? registryResult.reason : null
        });
        this.systemLoaded = true;
      } catch (error) {
        if (this.els.system) {
          this.els.system.replaceChildren(node(this.doc, "div", "wb-error", `系统状态读取失败：${safeErrorText(error)}`));
        }
      } finally {
        if (this.els.refreshSystem) this.els.refreshSystem.disabled = false;
      }
    }

    renderSystem(ready, version, registry, failures) {
      if (!this.els.system) return;
      this.els.system.replaceChildren();
      const body = node(this.doc, "div", "wb-system-body");
      const capabilities = ready?.capabilities && typeof ready.capabilities === "object"
        ? Object.entries(ready.capabilities)
        : [];
      const core = node(this.doc, "div", "wb-system-group");
      core.append(node(this.doc, "h4", "", "系统"));
      core.append(
        node(this.doc, "p", "", `核心服务：${ready ? (ready.core_ready ? "核心就绪" : "核心未就绪") : "不可读取"}`),
        node(this.doc, "p", "", `完整能力：${ready ? (ready.ready ? "就绪" : "未全部就绪") : "不可读取"}`),
        node(this.doc, "p", "", `GPU 完整性：${ready ? formatStatus(ready.gpu_integrity) : "不可读取"}`)
      );
      body.appendChild(core);

      const model = node(this.doc, "div", "wb-system-group");
      model.append(node(this.doc, "h4", "", "模型与检索（配置态）"));
      model.append(
        node(this.doc, "p", "", `Planner 配置：${text(version?.planner_model, "不可读取")}`),
        node(this.doc, "p", "", `检索配置：${text(version?.retrieval_algorithm, "不可读取")}`),
        node(this.doc, "p", "", "配置存在不代表权重加载、GPU 推理或科学有效性已通过。")
      );
      body.appendChild(model);

      const tools = node(this.doc, "div", "wb-system-group");
      tools.append(node(this.doc, "h4", "", "工具与数据边界"));
      const serverCount = Array.isArray(registry?.servers) ? registry.servers.length : null;
      tools.append(
        node(this.doc, "p", "", serverCount === null ? "MCP 注册表：不可读取" : `MCP 服务：${serverCount} 个`),
        node(this.doc, "p", "", "数据源的生产使用权不由此页面推断；未明确授权时保持 fail-closed。")
      );
      if (capabilities.length) {
        const chips = node(this.doc, "div", "wb-chip-row");
        for (const [name, state] of capabilities) {
          chips.append(node(this.doc, "span", "wb-chip", `${name}: ${text(state, "unknown")}`));
        }
        tools.appendChild(chips);
      }
      body.appendChild(tools);

      const failed = Object.entries(failures || {}).filter(([, value]) => value);
      if (failed.length) {
        const partial = node(this.doc, "div", "wb-system-group");
        partial.append(node(this.doc, "h4", "", "局部读取失败"));
        for (const [name, error] of failed) {
          partial.append(node(this.doc, "p", "wb-note", `${name}: ${safeErrorText(error)}`));
        }
        body.appendChild(partial);
      }
      this.els.system.appendChild(body);
    }

    async loadDiagnostics() {
      if (this.els.diagnosticsBody) {
        this.els.diagnosticsBody.replaceChildren(node(this.doc, "div", "wb-loading", "正在读取详细诊断…"));
      }
      try {
        const report = await this.call("/v1/diagnostics/readiness");
        const safe = {
          ready: report?.ready,
          core_ready: report?.core_ready,
          capabilities: report?.capabilities || {},
          checks: report?.checks || {},
          gpu_integrity: report?.gpu_integrity,
          mcp_servers: Array.isArray(report?.mcp_servers)
            ? report.mcp_servers.map((item) => ({
                name: text(item?.name),
                healthy: item?.healthy,
                status: text(item?.status)
              }))
            : [],
          generated_at: text(report?.generated_at)
        };
        const pre = node(this.doc, "pre");
        pre.textContent = JSON.stringify(safe, null, 2);
        this.els.diagnosticsBody?.replaceChildren(pre);
        this.diagnosticsLoaded = true;
      } catch (error) {
        this.els.diagnosticsBody?.replaceChildren(
          node(this.doc, "div", "wb-error", `详细诊断读取失败：${safeErrorText(error)}`)
        );
      }
    }
  }

  function appendNode(parent, child) {
    parent.appendChild(child);
    return child;
  }

  function mount(root, options = {}) {
    if (!root) throw new Error("Workbench root element is required");
    return new Workbench(root, options);
  }

  globalThis.MatAIWorkbench = Object.freeze({
    mount,
    formatStatus,
    statusClass,
    formatTime,
    formatDuration,
    formatBytes,
    safeDownloadUrl,
    sectionLabel,
    summarizeWorkbench,
    safeErrorText
  });
})();
