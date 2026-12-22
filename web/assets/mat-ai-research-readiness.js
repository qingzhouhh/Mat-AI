(function installMatAiResearchReadiness(global) {
  "use strict";

  // ##20261219 qing.zhou [PROJECT-ONLY] [HARD-PATH]
  // One shared browser adapter for research-readiness cards and the durable
  // review queue.  It only renders server-provided metadata and never mutates
  // extraction artifacts.  Every dynamic string is inserted with textContent.
  const SCHEMA_VERSION = "materials-research-readiness/v1";
  const LEVELS = {
    usable_with_limits: {
      label: "可辅助分析（需遵守边界）",
      short: "可辅助分析",
      tone: "ready"
    },
    needs_review: {
      label: "需人工复核",
      short: "需复核",
      tone: "review"
    },
    trend_only: {
      label: "仅适合趋势分析",
      short: "仅趋势",
      tone: "trend"
    },
    insufficient_input: {
      label: "输入不足",
      short: "输入不足",
      tone: "insufficient"
    }
  };
  const LEVEL_SEVERITY = {
    usable_with_limits: 0,
    trend_only: 1,
    needs_review: 2,
    insufficient_input: 3
  };
  const REVIEW_STATUS = {
    pending: "待复核",
    accepted: "已接受",
    rejected: "已拒绝",
    changes_requested: "已请求修改"
  };
  const SKIP_RECURSION_KEYS = new Set([
    "points",
    "pixel_points",
    "real_points",
    "x_real_y_pixel_points",
    "normalized_points",
    "trace",
    "artifacts"
  ]);

  function text(value, fallback = "") {
    const result = value == null ? fallback : String(value);
    return result.trim();
  }

  function dedupe(values) {
    const seen = new Set();
    const result = [];
    for (const value of values || []) {
      const item = text(value);
      if (!item || seen.has(item)) continue;
      seen.add(item);
      result.push(item);
    }
    return result;
  }

  function levelMeta(level) {
    return LEVELS[level] || LEVELS.needs_review;
  }

  function normalizeReadiness(value) {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    const level = text(value.level);
    if (!(level in LEVELS)) return null;
    const structured = value.schema_version === SCHEMA_VERSION ||
      Array.isArray(value.can_use_for) ||
      Array.isArray(value.do_not_use_for) ||
      value.confidence_model === "rule_based_triage_not_calibrated_probability";
    const compact = typeof value.label === "string" &&
      (Array.isArray(value.next_actions) || Array.isArray(value.issues));
    if (!structured && !compact) return null;
    const meta = levelMeta(level);
    return {
      schema_version: text(value.schema_version, SCHEMA_VERSION),
      level,
      label: text(value.label, meta.label),
      summary: text(value.summary),
      confidence_model: text(value.confidence_model),
      family: text(value.family, "General"),
      can_use_for: dedupe(value.can_use_for),
      do_not_use_for: dedupe(value.do_not_use_for),
      next_actions: dedupe(value.next_actions),
      issues: (value.issues || [])
        .map((item) => typeof item === "string" ? item : text(item?.label || item?.code))
        .filter(Boolean),
      evidence: value.evidence && typeof value.evidence === "object" ? value.evidence : {}
    };
  }

  function fingerprint(readiness) {
    return JSON.stringify([
      readiness.level,
      readiness.family,
      readiness.summary,
      readiness.can_use_for,
      readiness.do_not_use_for,
      readiness.next_actions,
      readiness.issues
    ]);
  }

  function collectReadiness(result, limit = 16) {
    if (!result || typeof result !== "object") return [];
    const queue = [{ value: result, label: "", depth: 0, key: "" }];
    const visited = new WeakSet();
    const found = [];
    const seenFingerprints = new Set();
    while (queue.length && found.length < limit) {
      const current = queue.shift();
      const { value, label, depth, key } = current;
      if (!value || typeof value !== "object" || depth > 8) continue;
      if (visited.has(value)) continue;
      visited.add(value);
      if (!Array.isArray(value)) {
        const readiness = normalizeReadiness(value);
        if (readiness) {
          const digest = fingerprint(readiness);
          if (!seenFingerprints.has(digest)) {
            seenFingerprints.add(digest);
            found.push({ readiness, label });
          }
          continue;
        }
      }
      if (Array.isArray(value)) {
        if (SKIP_RECURSION_KEYS.has(key)) continue;
        value.slice(0, 40).forEach((child, index) => {
          queue.push({
            value: child,
            label: label,
            depth: depth + 1,
            key: ""
          });
        });
        continue;
      }
      const childLabel = text(
        value.display_name ||
        value.panel_id ||
        value.panel?.panel_id ||
        value.label ||
        value.name ||
        label
      );
      for (const [childKey, child] of Object.entries(value)) {
        if (SKIP_RECURSION_KEYS.has(childKey)) continue;
        queue.push({
          value: child,
          label: childLabel,
          depth: depth + 1,
          key: childKey
        });
      }
    }
    return found;
  }

  function aggregateLevel(items) {
    let level = "usable_with_limits";
    for (const item of items) {
      if ((LEVEL_SEVERITY[item.readiness.level] || 0) >
          (LEVEL_SEVERITY[level] || 0)) {
        level = item.readiness.level;
      }
    }
    return level;
  }

  function aggregateCounts(items) {
    const counts = {};
    for (const level of Object.keys(LEVELS)) counts[level] = 0;
    for (const item of items) counts[item.readiness.level] += 1;
    return counts;
  }

  function collectList(items, field) {
    return dedupe(items.flatMap((item) => item.readiness[field] || []));
  }

  function rowElement(doc, term, values, tone = "") {
    if (!values.length) return null;
    const row = doc.createElement("div");
    row.className = `ma-readiness-row${tone ? ` ${tone}` : ""}`;
    const label = doc.createElement("span");
    label.className = "ma-readiness-term";
    label.textContent = term;
    const body = doc.createElement("span");
    body.className = "ma-readiness-values";
    const shown = values.slice(0, 3);
    body.textContent = shown.join("；") + (values.length > shown.length ? "；…" : "");
    row.append(label, body);
    return row;
  }

  function appendReadinessRows(doc, container, readiness) {
    const rows = [
      rowElement(doc, "可用于", readiness.can_use_for.slice(0, 3)),
      rowElement(doc, "避免用于", readiness.do_not_use_for.slice(0, 3), "ma-readiness-avoid"),
      rowElement(doc, "下一步", readiness.next_actions.slice(0, 3), "ma-readiness-next"),
      rowElement(doc, "冲突项", readiness.issues.slice(0, 3), "ma-readiness-avoid")
    ].filter(Boolean);
    for (const row of rows) container.appendChild(row);
  }

  function build(result) {
    if (!global.document || typeof global.document.createElement !== "function") {
      return null;
    }
    const items = collectReadiness(result);
    if (!items.length) return null;
    const doc = global.document;
    const level = aggregateLevel(items);
    const tone = levelMeta(level).tone;
    const counts = aggregateCounts(items);
    const card = doc.createElement("section");
    card.className = `ma-readiness-card ma-readiness-${tone}`;
    card.dataset.readinessLevel = level;

    const head = doc.createElement("div");
    head.className = "ma-readiness-head";
    const kicker = doc.createElement("span");
    kicker.className = "ma-readiness-kicker";
    kicker.textContent = "科研可用性 · 规则分流（非校准概率）";
    const badge = doc.createElement("span");
    badge.className = "ma-readiness-badge";
    if (items.length === 1) {
      badge.textContent = items[0].readiness.label;
    } else {
      const parts = Object.entries(counts)
        .filter(([, count]) => count > 0)
        .map(([key, count]) => `${levelMeta(key).short} ${count}`);
      badge.textContent = parts.join(" · ");
    }
    head.append(kicker, badge);
    card.appendChild(head);

    if (items.length === 1) {
      const summary = doc.createElement("p");
      summary.className = "ma-readiness-summary";
      summary.textContent = items[0].readiness.summary ||
        "请根据下列使用边界判断结果是否适合当前科研任务。";
      card.appendChild(summary);
      appendReadinessRows(doc, card, items[0].readiness);
      return card;
    }

    const summary = doc.createElement("p");
    summary.className = "ma-readiness-summary";
    summary.textContent = `共识别 ${items.length} 项分析结果；以下按使用边界汇总。`;
    card.appendChild(summary);
    const aggregated = {
      can_use_for: collectList(items, "can_use_for"),
      do_not_use_for: collectList(items, "do_not_use_for"),
      next_actions: collectList(items, "next_actions"),
      issues: collectList(items, "issues")
    };
    appendReadinessRows(doc, card, aggregated);

    const details = doc.createElement("details");
    details.className = "ma-readiness-details";
    const summaryNode = doc.createElement("summary");
    summaryNode.textContent = `查看逐项可用性（${items.length}）`;
    details.appendChild(summaryNode);
    for (const item of items) {
      const row = doc.createElement("div");
      row.className = "ma-readiness-item";
      const name = doc.createElement("strong");
      name.textContent = item.label || item.readiness.family || "分析结果";
      const state = doc.createElement("span");
      state.className = `ma-readiness-badge ma-readiness-badge-mini ma-readiness-${levelMeta(item.readiness.level).tone}`;
      state.textContent = item.readiness.label;
      row.append(name, state);
      details.appendChild(row);
    }
    card.appendChild(details);
    return card;
  }

  function render(container, result, options = {}) {
    const card = build(result);
    if (!container || !card) return card;
    if (options.prepend) container.prepend(card);
    else container.appendChild(card);
    return card;
  }

  function resolveHeaders(source, json) {
    let headers;
    if (typeof source === "function") headers = source(Boolean(json));
    else headers = source && typeof source === "object" ? { ...source } : {};
    headers = { ...headers };
    if (json) headers["Content-Type"] = "application/json";
    return headers;
  }

  function collectReviewIds(result, options = {}) {
    const ids = [];
    const seen = new Set();
    const add = (value) => {
      const id = text(value);
      if (!id || seen.has(id)) return;
      seen.add(id);
      ids.push(id);
    };
    for (const value of options.reviewIds || []) add(value);
    for (const value of result?.review_ids || []) add(value);
    for (const item of result?.items || []) {
      for (const value of item?.review_ids || []) add(value);
      for (const value of item?.result?.review_ids || []) add(value);
    }
    return ids;
  }

  async function fetchReview(reviewId, options) {
    const response = await global.fetch(
      `/v1/reviews/${encodeURIComponent(reviewId)}`,
      { headers: resolveHeaders(options.headers, false) }
    );
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const code = payload.detail || payload.error || `HTTP ${response.status}`;
      throw new Error(String(code));
    }
    return payload.review;
  }

  async function submitReview(reviewId, decision, notes, options, corrections = null) {
    const response = await global.fetch(
      `/v1/reviews/${encodeURIComponent(reviewId)}/decision`,
      {
        method: "POST",
        headers: resolveHeaders(options.headers, true),
        body: JSON.stringify({
          decision,
          reviewer: options.reviewer || "web-user",
          notes: text(notes),
          ...(corrections && Object.keys(corrections).length ? { corrections } : {})
        })
      }
    );
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      const code = payload.detail || payload.error || `HTTP ${response.status}`;
      throw new Error(String(code));
    }
    return payload;
  }

  function parseIndexedLines(raw, valueParser) {
    const output = [];
    for (const line of text(raw).split(/[;\n]+/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const separator = trimmed.search(/[:=：]/);
      if (separator < 1) continue;
      const index = Number(trimmed.slice(0, separator).trim());
      if (!Number.isInteger(index) || index < 1) continue;
      const value = valueParser(trimmed.slice(separator + 1).trim());
      if (value === null || value === undefined || value === "") continue;
      output.push({ curve_index: index, value });
    }
    return output;
  }

  function collectCorrections(editor) {
    const corrections = {};
    const slope = editor.querySelector("[data-correction='axis-slope']").value.trim();
    const intercept = editor.querySelector("[data-correction='axis-intercept']").value.trim();
    if (slope !== "" || intercept !== "") {
      const slopeValue = Number(slope || "1");
      const interceptValue = Number(intercept || "0");
      if (Number.isFinite(slopeValue) && Number.isFinite(interceptValue)) {
        corrections.axis_mapping = {
          slope: slopeValue,
          intercept: interceptValue,
          kind: editor.querySelector("[data-correction='axis-kind']").value,
          source: editor.querySelector("[data-correction='axis-source']").value
        };
      }
    }
    const family = editor.querySelector("[data-correction='family']").value.trim();
    if (family) corrections.family = family;
    const enabledRaw = editor.querySelector("[data-correction='enabled-curves']").value.trim();
    if (enabledRaw) {
      const enabled = enabledRaw.split(/[,，\s]+/).map(Number).filter((value) => Number.isInteger(value) && value > 0);
      if (enabled.length) corrections.enabled_curves = [...new Set(enabled)];
    }
    const legendRows = parseIndexedLines(
      editor.querySelector("[data-correction='legend-bindings']").value,
      (value) => value
    );
    if (legendRows.length) {
      corrections.legend_bindings = legendRows.map((item) => ({
        curve_index: item.curve_index,
        label: item.value
      }));
    }
    const peakRows = parseIndexedLines(
      editor.querySelector("[data-correction='peaks']").value,
      (value) => value.split(/[,，\s]+/).map(Number).filter(Number.isFinite)
    );
    if (peakRows.length) {
      corrections.peaks = peakRows.map((item) => ({
        curve_index: item.curve_index,
        peaks: item.value
      }));
    }
    return corrections;
  }

  function buildCorrectionEditor(doc, review) {
    const saved = review.corrections && typeof review.corrections === "object" ? review.corrections : {};
    const details = doc.createElement("details");
    details.className = "ma-review-correction";
    const summary = doc.createElement("summary");
    summary.textContent = "结构化修正（可选：坐标轴、图例、峰位、曲线筛选）";
    details.appendChild(summary);
    const grid = doc.createElement("div");
    grid.className = "ma-review-correction-grid";
    const field = (label, control) => {
      const wrapper = doc.createElement("label");
      const caption = doc.createElement("span");
      caption.textContent = label;
      wrapper.append(caption, control);
      grid.appendChild(wrapper);
    };
    const input = (name, placeholder, value = "", type = "text") => {
      const node = doc.createElement("input");
      node.type = type;
      node.dataset.correction = name;
      node.placeholder = placeholder;
      node.value = text(value);
      return node;
    };
    const select = (name, options, value = "") => {
      const node = doc.createElement("select");
      node.dataset.correction = name;
      for (const [value, label] of options) {
        const option = doc.createElement("option");
        option.value = value;
        option.textContent = label;
        node.appendChild(option);
      }
      if (value !== null && value !== undefined && value !== "") node.value = text(value);
      return node;
    };
    const mapping = saved.axis_mapping && typeof saved.axis_mapping === "object" ? saved.axis_mapping : {};
    const slopeValue = mapping.slope ?? (Array.isArray(mapping.coefficients) ? mapping.coefficients[0] : "");
    const interceptValue = mapping.intercept ?? (Array.isArray(mapping.coefficients) ? mapping.coefficients[1] : "");
    field("x 轴斜率", input("axis-slope", "例如 0.1", slopeValue, "number"));
    field("x 轴截距", input("axis-intercept", "例如 5", interceptValue, "number"));
    field("轴映射类型", select("axis-kind", [["linear", "线性"], ["log10", "log10"]], mapping.kind || "linear"));
    field("轴来源", select("axis-source", [["pixel", "像素点"], ["current_x", "当前 x"]], mapping.source || "pixel"));
    field("图型", input("family", "XRD / Raman / XPS ...", saved.family || ""));
    field("保留曲线序号", input("enabled-curves", "例如 1,2,3", Array.isArray(saved.enabled_curves) ? saved.enabled_curves.join(",") : ""));
    details.appendChild(grid);
    const legendText = Array.isArray(saved.legend_bindings)
      ? saved.legend_bindings.map((item) => `${item.curve_index}: ${item.label || ""}`).join("; ")
      : "";
    const legendLabel = doc.createElement("label");
    legendLabel.className = "ma-review-correction-wide";
    const legendCaption = doc.createElement("span");
    legendCaption.textContent = "图例绑定（每行/分号：曲线号: 样品名）";
    const legendInput = doc.createElement("textarea");
    legendInput.rows = 2;
    legendInput.dataset.correction = "legend-bindings";
    legendInput.placeholder = "1: nano-Si; 2: Si/C";
    legendInput.value = legendText;
    legendLabel.append(legendCaption, legendInput);
    details.appendChild(legendLabel);
    const peakText = Array.isArray(saved.peaks)
      ? saved.peaks.map((item) => `${item.curve_index}: ${(item.peaks || []).map((peak) => typeof peak === "object" ? (peak.peak_position ?? peak.binding_energy_eV ?? peak.x) : peak).filter((value) => value !== null && value !== undefined).join(", ")}`).join("; ")
      : "";
    const peakLabel = doc.createElement("label");
    peakLabel.className = "ma-review-correction-wide";
    const peakCaption = doc.createElement("span");
    peakCaption.textContent = "修正峰位（曲线号: 峰1, 峰2；use x 真实单位）";
    const peakInput = doc.createElement("textarea");
    peakInput.rows = 2;
    peakInput.dataset.correction = "peaks";
    peakInput.placeholder = "1: 99.0, 102.9; 2: 75.4";
    peakInput.value = peakText;
    peakLabel.append(peakCaption, peakInput);
    details.appendChild(peakLabel);
    return details;
  }

  function renderReviewItem(doc, review, options, correctionRevision = null) {
    const wrapper = doc.createElement("div");
    wrapper.className = "ma-review-item";
    wrapper.dataset.reviewId = review.review_id;
    const head = doc.createElement("div");
    head.className = "ma-review-item-head";
    const title = doc.createElement("strong");
    title.textContent = review.display_name || review.panel_id || review.review_id;
    const status = doc.createElement("span");
    status.className = `ma-review-status ma-review-${review.status || "pending"}`;
    status.textContent = REVIEW_STATUS[review.status] || review.status || "待复核";
    head.append(title, status);
    wrapper.appendChild(head);

    const reasons = dedupe(review.reasons || []);
    if (reasons.length) {
      const why = doc.createElement("div");
      why.className = "ma-review-reasons";
      why.textContent = `复核原因：${reasons.join(" · ")}`;
      wrapper.appendChild(why);
    }
    const notes = doc.createElement("input");
    notes.className = "ma-review-notes";
    notes.type = "text";
    notes.placeholder = "复核备注（可选）";
    notes.value = text(review.notes);
    wrapper.appendChild(notes);

    const correctionEditor = buildCorrectionEditor(doc, review);
    wrapper.appendChild(correctionEditor);

    if (correctionRevision && correctionRevision.revision_id) {
      const revision = doc.createElement("div");
      revision.className = "ma-review-revision";
      const fingerprint = correctionRevision.corrected_sha256
        ? ` · SHA256 ${correctionRevision.corrected_sha256.slice(0, 12)}`
        : "";
      revision.textContent = `已生成不可变修正版本：${correctionRevision.revision_id}${fingerprint}`;
      wrapper.appendChild(revision);
    }

    const actions = doc.createElement("div");
    actions.className = "ma-review-actions";
    const decisions = [
      ["accept", "接受结果", "primary"],
      ["request_changes", "请求修改", ""],
      ["reject", "拒绝", "danger"]
    ];
    for (const [decision, label, className] of decisions) {
      const button = doc.createElement("button");
      button.type = "button";
      button.className = `ma-review-action ${className}`.trim();
      button.textContent = label;
      button.disabled = review.decision === decision;
      button.addEventListener("click", async () => {
        const buttons = actions.querySelectorAll("button");
        buttons.forEach((item) => { item.disabled = true; });
        try {
          const response = await submitReview(
            review.review_id,
            decision,
            notes.value,
            options,
            decision === "reject" ? {} : collectCorrections(correctionEditor)
          );
          const updated = response.review || response;
          const nextItem = renderReviewItem(
            doc,
            updated,
            options,
            response.correction_revision || null
          );
          wrapper.replaceWith(nextItem);
          if (typeof options.onDecision === "function") {
            options.onDecision(updated, response.correction_revision || null);
          }
        } catch (error) {
          buttons.forEach((item) => { item.disabled = false; });
          const failure = doc.createElement("span");
          failure.className = "ma-review-error";
          failure.textContent = `保存失败：${error.message || error}`;
          wrapper.appendChild(failure);
        }
      });
      actions.appendChild(button);
    }
    wrapper.appendChild(actions);
    return wrapper;
  }

  function renderReview(container, result, options = {}) {
    if (!container || !global.document) return null;
    const reviewIds = collectReviewIds(result, options);
    if (!reviewIds.length) return null;
    const doc = global.document;
    const details = doc.createElement("details");
    details.className = "ma-review-panel";
    details.open = Boolean(options.open);
    const summary = doc.createElement("summary");
    summary.textContent = `人工复核 · ${reviewIds.length} 项`;
    details.appendChild(summary);
    const body = doc.createElement("div");
    body.className = "ma-review-body";
    const intro = doc.createElement("p");
    intro.className = "ma-review-intro";
    intro.textContent = "复核结论只记录在审核队列，不会改写原始提取文件。";
    body.appendChild(intro);
    details.appendChild(body);

    let loaded = false;
    details.addEventListener("toggle", async () => {
      if (!details.open || loaded) return;
      loaded = true;
      body.replaceChildren(intro);
      const loading = doc.createElement("div");
      loading.className = "ma-review-loading";
      loading.textContent = "正在读取复核状态…";
      body.appendChild(loading);
      try {
        const reviews = await Promise.all(
          reviewIds.map((reviewId) => fetchReview(reviewId, options))
        );
        body.replaceChildren(intro);
        for (const review of reviews) {
          if (!review) continue;
          body.appendChild(renderReviewItem(doc, review, options));
        }
      } catch (error) {
        body.replaceChildren(intro);
        const failure = doc.createElement("div");
        failure.className = "ma-review-error";
        failure.textContent = `复核队列读取失败：${error.message || error}`;
        body.appendChild(failure);
        loaded = false;
      }
    });
    container.appendChild(details);
    return details;
  }

  function levelClass(level) {
    return `ma-readiness-${levelMeta(level).tone}`;
  }

  global.MatAiResearchReadiness = {
    define: {
      SCHEMA_VERSION,
      LEVELS
    },
    collect: collectReadiness,
    build,
    render,
    renderReview,
    levelClass
  };
})(window);
