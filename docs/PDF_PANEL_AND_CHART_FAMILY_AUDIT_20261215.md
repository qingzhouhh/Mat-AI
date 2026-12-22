# PDF 抽图、Panel 与图型过滤审计（2026-12-15）

本文记录两篇真实论文上的 PDF 图表链路问题、修复和剩余边界。

审计对象：

1. `upload_8e76152c6e3a48769ed13fc423645466.pdf`
   - ChemistrySelect 2020, Cui et al.
   - *Predicting Transition-Metal Benzenehexathiol Systems as Effective Cathodes of Li-S batteries*
2. `upload_2c3986971bfe4e25a18b19beed4f0325.pdf`
   - P06 Wang 2017 STAM
   - *Quantitative description on structure–property relationships of Li-ion battery materials for high-throughput computations*

## 1. 先给结论

这两篇论文里**都没有 XRD 图**。用户要求“提取 XRD 曲线”时，旧链路的问题不是
“XRD 峰没找准”，而是没有先判断题目的图型是否与论文中的 Figure 匹配，导致
把 GCD、DOS、EIS、能量曲线等非 XRD 内容继续往 XRD 路径送，最后输出的图型、
坐标和摘要自然都不合理。

现在链路改为：

```text
请求文本
  -> 识别当前请求图型（XRD / Raman / XPS / EIS / GCD ...）
  -> 解析 PDF 并绑定图注/Figure
  -> 先用图注家族过滤明显不匹配的 Figure
  -> Generic 图注才允许进入 panel 级候选提取
  -> 每个 panel 再判断图型
  -> 仍然没有匹配 panel 时返回 needs_selection，而不是硬报成功
```

关键原则：

- 不把 `Generic` 自动当成用户请求的图谱类型；
- 不把 `degraded` 当成功；
- 不把 `normalized_manual` 或 `pixel` 当真实物理坐标；
- 没有匹配图时明确返回“未发现”，同时列出论文里实际有哪些曲线图。

## 2. 两篇论文实际有哪些图

### 2.1 Cui 2020

Figure 3（第 4 页）：

- 2 个曲线 panel；
- 图型：`AdsorptionEnergy`、`EnergyProfile`；
- 不是 XRD。

Figure 4（第 5 页）：

- 3 个曲线 panel；
- 图型：`DOS`；
- 不是 XRD。

Figure 5（第 6 页）：

- 3 个曲线 panel；
- 图型：`GCD` / 电压平台曲线；
- 不是 XRD。

旧结果里的两个问题：

1. 正文句子 `Figure 1a–b presents ...` 被误当成图注，生成了假的 Figure 1A。
2. 图注写了 3 个 panel，旧切分只得到 2 个，b/c 被合并，导致曲线数和 panel
   对应关系不合理。

### 2.2 P06 Wang 2017

Figure 3（第 4 页）：

- 1 个曲线 panel；
- 图型：`GCD` / voltage profile；
- 不是 XRD。

Figure 4（第 5 页）：

- 2 个曲线 panel；
- 浅色/彩色背景的谱图，旧 OpenCV 分类因为“非白像素占比”过高，曾把它判成
  `other`；
- 修复后识别为 2 个 `line_chart` panel，但图型只能判为 `Generic`；
- 不是 XRD。

Figure 5（第 7 页）：

- 图注明确 `(a)` 到 `(h)` 共 8 个 panel；
- 图型组合：`EIS / BandStructure / Cycling / GCD`；
- 旧结果只切出 5 个 panel，e～h 被合并；
- 修复后切出 8 个 panel。

## 3. 根因定位

### 3.1 把“分析曲线”无条件解释成 XRD

旧逻辑在用户明确写“XRD”时，没有把 `requested_family` 传到 PDF 找图和 panel
判定阶段；或者即使面板已经判断为 DOS/GCD，也继续输出“提取成功”。

### 3.2 图注门禁不严

正文中的 `Figure 1a–b presents` 被误当图注，说明仅靠关键词匹配不够。现在
图注需要更强的 Figure caption 形态约束，并结合页码、图注结构和图像位置。

### 3.3 Panel 数没有和 captions 对账

图注写明 3 个或 8 个 panel，但实际切分少于这个数量时，旧结果仍当作正常。
现在报告会保留 `expected_panel_count` 和 `panel_count_mismatch`，提醒复核。

### 3.4 浅色背景被错误排除

旧分类逻辑主要看“非白像素比例”，彩色或浅色底图容易误判为示意图。现在分类
同时看：

- 深色墨迹比例（灰度 < 180）；
- 最长水平轴线；
- 最长垂直轴线；
- 曲线前景和坐标框结构。

这样 P06 Figure 4 的两个浅底 panel 能被识别为曲线图，结构示意图仍会被排除。

### 3.5 Plottracer 输出名带 `/` 导致路径问题

部分图例名称包含 `/`，例如 `C/2`。Plottracer 如果按 panel 名称写文件，可能
产生 `out_C/2.csv` 这类不存在的子路径。

修复方式：

- 多 panel 请求优先让 Plottracer 直接输出合并 CSV 到 stdout；
- 对仍在运行的旧版常驻 Plottracer service，如果返回空 CSV，adapter 自动回退
  到直接 CLI；
- 不需要立刻重启 service 才能避免这个错误。

### 3.6 Axis YOLO 在 CUDA 异常时不能直接失败

运行环境出现 CUDA index/显存异常时，坐标轴检测会记录错误日志。链路增加了
CPU fallback；失败时保留原因和坐标空间，不把像素坐标伪装成真实坐标。

## 4. 本轮代码改动

### `mcp_servers/document_tool.py`

- `process_pdf_chart_workflow()` 和 `process_pdf_document_figures()` 支持
  `requested_family`；
- 新增图型过滤和 `skipped_figures`；
- 单图 workflow 在没有匹配 Figure 时返回：
  - `status=needs_selection`
  - `selection_status=no_matching_figure`
  - `requested_family`
  - `rejected_figure`
  - `available_figures`
- panel 提取后仍不匹配时返回：
  - `selection_status=no_matching_panel_after_extraction`
  - `matched_panel_count=0`
  - `available_figures`
  - `rejected_candidates`
- 图型严格匹配：`Generic` 不再自动算作匹配请求图型；
- P06 Figure 4 这类泛化图注会先作为候选尝试，但提取后仍不匹配时不会被标成
  XRD；
- `_classify_panel()` 增加浅色底图判断；
- 结果中的坐标空间、标定状态、panel 数、曲线数、复核原因保持可追溯。

### `agent/core.py`

- 只从当前问题解析请求图型，不继承历史对话中的旧目标；
- 无匹配图型时，回答明确说明“论文中有哪些曲线图，但没有 XRD”，而不是输出
  一份看似成功的 XRD 提取；
- 单图拒绝后，不会再在“其他曲线图”中重复列出同一张被拒绝的图；
- 批量 PDF 同样说明实际定位到的曲线图家族。

### `matcurvs_patch/plottracer_adapter.py`

- 多 panel 使用 `csv_to_stdout` 合并 CSV；
- 兼容旧常驻 service；
- CSV 解析、曲线数、panel 名称和输出文件保持一致。

### `scripts/plottracer_service.py`

- HTTP 请求支持 `csv_to_stdout`；
- 不传 `-o`，由服务直接返回 `csv_text`；
- 返回 `csv_mode`，方便 adapter 判断是否回退。

## 5. 本次冷启动验证

验证环境：

```text
Python: /root/autodl-tmp/local-llama/venv/bin/python
PYTHONPATH=.:/root/for_SICCAS/Mat-AI/matcurvs/src
```

### 5.1 定向测试

```bash
PYTHONPATH=.:/root/for_SICCAS/Mat-AI/matcurvs/src \
  /root/autodl-tmp/local-llama/venv/bin/python -m pytest -q \
  agent/tests/test_tool_contracts.py \
  agent/tests/test_plottracer_adapter.py \
  agent/tests/test_chart_analyzer.py
```

结果：

```text
45 passed
```

项目根目录全量回归另见：

```text
306 passed, 21 subtests passed in 27.23s
```

### 5.2 P06 Wang：找图与 panel

冷目录重跑 `find_pdf_figures()` 后：

```text
Figure 3：1 个曲线 panel，GCD
Figure 4：2 个曲线 panel，浅色背景已正确分类
Figure 5：8 个曲线 panel，EIS / BandStructure / Cycling / GCD
```

结构图、示意图和流程图保持 `line_panels=0`，不会进入曲线提取。

### 5.3 P06 Wang：明确请求 XRD

返回：

```text
status = needs_selection
selection_status = no_matching_panel_after_extraction
requested_family = XRD
matched_panel_count = 0
available_figures = Figure 3 (GCD), Figure 4 (Generic), Figure 5 (EIS/BandStructure/Cycling/GCD)
rejected_candidates = Figure 4 (Generic, 2 panels extracted)
```

回答会写明“未发现明确的 XRD 曲线图，本次没有把其他类型曲线误当作 XRD 提取”。

### 5.4 Cui 2020：明确请求 XRD

返回：

```text
status = needs_selection
selection_status = no_matching_figure
requested_family = XRD
figures_requested = 0
skipped_figures = Figure 3 (AdsorptionEnergy/EnergyProfile),
                  Figure 4 (DOS), Figure 5 (GCD)
```

不再执行非 XRD 曲线提取，也不会生成“XRD 成功提取”的假结果。

## 6. 用户该怎么提问

如果只写“提取曲线”，系统会走全篇候选 Figure 扫描；如果明确写了图型，系统会
先按图型过滤。

推荐写法：

```text
提取上传 PDF 中的 XRD 曲线、峰位、坐标空间和可靠性。
```

如果论文没有 XRD，建议直接按实际图型问：

```text
提取 Figure 3 的 GCD 曲线，并说明坐标空间和可靠性。
提取 Figure 4 的 DOS 图，列出坐标轴标定情况。
提取 Figure 5 的 EIS 和 cycling 曲线，并标出未标定坐标。
```

## 7. 剩余风险和不能夸大的地方

1. **不是官方完整 checkpoint 复现**
   当前链路是官方接口优先 + 本地 fallback；不能声称完整复现 MinerU +
   subfigure-YOLO + Mask2Former checkpoint。

2. **`line_chart` 只表示“像曲线图”**
   它不等于已经精确识别为 Raman、XPS、XRD 或 EIS。图型仍可能落到 Generic，
   这比强行猜成错误类型更安全。

3. **泛化图注会带来试探性提取成本**
   为了不漏掉图注写得含糊但实际是目标图型的 Figure，`Generic` 图注可能先
   提取再判断。若没有匹配，状态会降级为 `needs_selection`，但会产生诊断文件；
   后续可按论文/图注置信度决定是否提前停止。

4. **坐标轴标定仍依赖 OCR**
   没有读清真实刻度时，必须保留 `pixel` 或 `normalized_manual`，不能输出
   物理量计算。标定置信度低时必须进入复核。

5. **复杂多栏图仍可能需要人工复核**
   Panel 切分受图注、版式和背景影响；`panel_count_mismatch` 是风险提示，不是
   自动修复。

6. **运行中的常驻服务可能仍是旧代码**
   本轮代码和测试已在仓库完成；线上 Studio/worker/MCP 若仍运行旧进程，需要
   按安全窗口重启后才在网页端看到最新行为。重启前应确认没有正在执行的长任务。

## 8. 相关文档

- [STUDIO_FUNCTIONAL_MAP_AND_POSITIONING.md](STUDIO_FUNCTIONAL_MAP_AND_POSITIONING.md)
- [PDF_AGENT_INTEGRATION.md](PDF_AGENT_INTEGRATION.md)
- [CHART_FAMILY_DATA_OUTPUTS.md](CHART_FAMILY_DATA_OUTPUTS.md)
- [REAL_COORDINATE_AUDIT.md](REAL_COORDINATE_AUDIT.md)

