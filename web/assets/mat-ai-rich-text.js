(function installMatAiRichText(global) {
  "use strict";

  const labels = [
    "结论", "一句话结论", "数据结论", "原理解释", "实验建议", "边界",
    "中文", "英文", "English", "EN",
    "标题", "中文标题", "标题（EN）", "标题（中文）", "论文", "文档",
    "摘要", "摘要（中文）", "摘要（English）",
    "材料与元素", "材料/谱图信息", "材料信息", "化学式", "元素", "材料类型",
    "方法与表征", "方法与表征", "方法", "表征",
    "实验条件与量化信息", "实验条件", "温度", "时间", "压力", "气氛", "浓度",
    "电压", "电流密度", "循环/迭代", "比例/提升", "pH",
    "材料/谱图信息",
    "材料信息",
    "图谱结论", "材料与图例", "曲线与峰位", "指标与计算", "方法与证据",
    "坐标与标定", "可靠性与限制", "数据与下载",
    "图型分析", "图型", "图表与曲线", "图表", "曲线数",
    "文档",
    "自动选图",
    "坐标", "x 轴", "y 轴", "x 轴刻度", "x 轴标定", "x 轴可读刻度范围",
    "坐标空间",
    "可靠性", "可靠性分数", "可靠性分数（启发式）", "关键结论（中英对照）",
    "限制", "降级原因",
    "说明",
    "证据边界",
    "验证",
    "失败",
    "问题计算",
    "样品/曲线",
    "图例/标注",
    "已保存",
  ];
  const labelPattern = new RegExp(
    `^\\s*(${labels.map((value) =>
      value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
    ).join("|")}|curve_?\\d+|曲线\\s*\\d+)([：:])\\s*(.*)$`,
    "i"
  );
  const inlinePattern = /(\*\*[^*\n]+\*\*)|(\[来源[:：][^\]\n]+\])|((?:主峰|次峰|肩峰|峰值|峰位|点数|规则质量分|质量分|置信度|坐标标定置信度|R_?wp|耗时|摩尔质量|相对强度|x_pixel|y_pixel)(?:（非概率）)?\s*(?:为|是)?\s*[：:=]?\s*[-+]?\d+(?:\.\d+)?(?:\s*(?:eV|nm|μm|Å|degree|°|cm(?:⁻¹|\^[-−]?1|[-−]1)|g\/mol|%|s|秒))?)/g;

  function toneFor(value) {
    const text = String(value || "").trim();
    if (/^(?:限制|可靠性|可靠性分数|可靠性与限制|证据边界|边界|失败|降级原因|不可用于)/.test(text)) return "caution";
    if (/^(?:材料|材料与图例|化学式|元素|材料类型|样品\/曲线|图例)/.test(text)) return "material";
    if (/^(?:图型|图表|坐标|坐标与标定|曲线|曲线与峰位|指标与计算|x 轴|y 轴|主峰|次峰|肩峰|峰位)/.test(text)) return "chart";
    if (/^(?:升温速率|温度|时间|压力|气氛|浓度|电压|电流密度|循环\/迭代|比例\/提升|pH)/.test(text)) return "condition";
    if (/^(?:方法与表征|方法与证据|方法|表征)/.test(text)) return "method";
    if (/^(?:数据与下载|数据)/.test(text)) return "data";
    if (/^(?:结论|一句话结论|数据结论|关键结论|图谱结论)/.test(text)) return "conclusion";
    if (/^(?:标题|中文标题|论文|摘要|文档)/.test(text)) return "identity";
    if (/^(?:English|英文|EN)/i.test(text)) return "english";
    return "";
  }

  function applyTone(node, value) {
    const tone = toneFor(value);
    if (tone) {
      node.classList.add(`rich-tone-${tone}`);
    }
    return tone;
  }

  function appendInline(parent, source) {
    const text = String(source || "");
    let cursor = 0;
    for (const match of text.matchAll(inlinePattern)) {
      if (match.index > cursor) {
        parent.appendChild(document.createTextNode(text.slice(cursor, match.index)));
      }
      if (match[1]) {
        const strong = document.createElement("strong");
        strong.className = "rich-inline-strong";
        strong.textContent = match[1].slice(2, -2);
        parent.appendChild(strong);
      } else if (match[2]) {
        const badge = document.createElement("span");
        badge.className = "inline-source";
        badge.textContent = match[2]
          .slice(1, -1)
          .replace(/^来源\s*[:：]\s*/, "来源 · ");
        parent.appendChild(badge);
      } else if (match[3]) {
        const metric = document.createElement("strong");
        metric.className = "rich-metric";
        metric.textContent = match[3];
        parent.appendChild(metric);
      }
      cursor = match.index + match[0].length;
    }
    if (cursor < text.length) {
      parent.appendChild(document.createTextNode(text.slice(cursor)));
    }
  }

  function render(container, value, options = {}) {
    if (!container) return;
    const text = String(value ?? "").replace(/\r\n?/g, "\n");
    if (options.rich === false) {
      container.classList.remove("rich-text");
      container.textContent = text;
      return;
    }
    container.replaceChildren();
    container.classList.add("rich-text");
    const lines = text.split("\n");
    for (const line of lines) {
      if (!line.trim()) {
        const spacer = document.createElement("div");
        spacer.className = "rich-spacer";
        container.appendChild(spacer);
        continue;
      }

      const heading = line.match(/^\s*(#{1,4})\s+(.+)$/);
      if (heading) {
        const node = document.createElement("div");
        node.className = `rich-heading rich-level-${heading[1].length}`;
        applyTone(node, heading[2]);
        appendInline(node, heading[2]);
        container.appendChild(node);
        continue;
      }

      const bullet = line.match(/^\s*[-*•]\s+(.+)$/);
      if (bullet) {
        const row = document.createElement("div");
        row.className = "rich-bullet";
        applyTone(row, bullet[1]);
        const marker = document.createElement("span");
        marker.className = "rich-marker";
        marker.textContent = "•";
        const body = document.createElement("div");
        body.className = "rich-body";
        const labelled = bullet[1].match(labelPattern);
        if (labelled) {
          const strong = document.createElement("strong");
          strong.className = "rich-label";
          if (toneFor(labelled[1])) strong.classList.add(`rich-label-${toneFor(labelled[1])}`);
          strong.textContent = `${labelled[1]}${labelled[2]}`;
          const value = document.createElement("span");
          appendInline(value, labelled[3]);
          body.append(strong, document.createTextNode(" "), value);
        } else {
          appendInline(body, bullet[1]);
        }
        row.append(marker, body);
        container.appendChild(row);
        continue;
      }

      const numbered = line.match(/^\s*(\d+)[.、)]\s+(.+)$/);
      if (numbered) {
        const row = document.createElement("div");
        row.className = "rich-numbered";
        applyTone(row, numbered[2]);
        const marker = document.createElement("span");
        marker.className = "rich-marker";
        marker.textContent = `${numbered[1]}.`;
        const body = document.createElement("div");
        body.className = "rich-body";
        const labelled = numbered[2].match(labelPattern);
        if (labelled) {
          const strong = document.createElement("strong");
          strong.className = "rich-label";
          if (toneFor(labelled[1])) strong.classList.add(`rich-label-${toneFor(labelled[1])}`);
          strong.textContent = `${labelled[1]}${labelled[2]}`;
          const value = document.createElement("span");
          appendInline(value, labelled[3]);
          body.append(strong, document.createTextNode(" "), value);
        } else {
          appendInline(body, numbered[2]);
        }
        row.append(marker, body);
        container.appendChild(row);
        continue;
      }

      const labelled = line.match(labelPattern);
      if (labelled) {
        const row = document.createElement("div");
        row.className = "rich-line";
        const tone = applyTone(row, labelled[1]);
        const strong = document.createElement("strong");
        strong.className = "rich-label";
        if (tone) strong.classList.add(`rich-label-${tone}`);
        strong.textContent = `${labelled[1]}${labelled[2]}`;
        const body = document.createElement("span");
        appendInline(body, labelled[3]);
        row.append(strong, document.createTextNode(" "), body);
        container.appendChild(row);
        continue;
      }

      const paragraph = document.createElement("div");
      paragraph.className = "rich-line";
      applyTone(paragraph, line);
      appendInline(paragraph, line);
      container.appendChild(paragraph);
    }
  }

  global.MatAiRichText = { render };
})(window);
