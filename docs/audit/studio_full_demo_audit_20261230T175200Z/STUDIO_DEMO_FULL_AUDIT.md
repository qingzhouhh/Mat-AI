# Studio 全范围演示与稳定性审计

## 0. 结论摘要

**结论：当前 Studio 主链路可运行，适合做“有边界的条件演示”，但不适合无筛选地逐张点击 29 张快捷卡片，也不能宣称“演示全绿”。**

- 服务基线：`http://127.0.0.1:8090/studio`，`/ready` 全项可用，`gpu_integrity=passed`。
- 代码基线：仓库 `/root/autodl-tmp/mat-ai/projects/material-agent`，分支 `main`，HEAD `b0e8fde5c13634b0ccab31d779b611b9c1ccacc0`，相对 `origin/main` ahead 1；本轮审计开始前工作区干净。
- 覆盖范围：9 个顶层入口、10 个 panel、29 张对话快捷卡、4 张曲线快捷入口、28 条 Validation Case、7 个本地真实样例包探测、7 个 MCP Server、44 个工具契约、28 个工具 live smoke、8 并发工具请求、Workbench/Trace/Artifact/Review/SSE、Memory 隔离演示。
- 产品行为结果：28 条 Validation Case 中 **27 条行为符合预期**，DV-028 证据不足拒答失败；另 DV-012/013 是测试断言路径漂移，不是 Guard 产品失败。
- 快捷卡结果：29 张卡中，11 张被已知产品缺陷阻断，2 张仍缺 PDF XRD/Rietveld 受控 fixture，16 张可在明确输入与表述边界下使用；不能无筛选逐卡点击。
- 真实样例结果：7/7 技术执行成功；4 个图片样例直接为 `ok/verified`（SnO2 XRD、Rietveld 模板、Al 2p XPS、VS4 Raman），1 个 Si 2p XPS 正确进入 `degraded/review`，2 个真实论文 PDF 为长耗时 `degraded/review`；共 42 个 Artifact ID。
- 缺陷分布：5 个 P0、7 个 P1、2 个 P2、3 个验证缺口，详见 `STUDIO_DEMO_DEFECTS.json`。
- 工程门禁：全量 pytest 为 **1570 passed / 4 failed / 9 warnings**；4 个失败全部是历史 Phase 0/Phase 5 冻结哈希门禁，不是 Studio 业务请求失败，但说明仓库发布门禁当前并非全绿。
- 浏览器限制：环境没有浏览器引擎，前端只完成 HTTP、DOM、JS 语法和既有 Node harness 验证；截图、滚动条、响应式布局为 `not_browser_verified`，不能冒充视觉验收。

**最稳妥的现场演示策略：** 使用本报告的安全白名单和 `STUDIO_DEMO_RUNBOOK.md`，以对话中的 MP 档案、摩尔质量、XRD 模拟、NaCl 候选物相、显微图降级、文献检索、公开曲线计算、4 个真实图片样例和工具实验室为主；真实论文 PDF 预先跑好再回放 Artifact；BandGap Guard、化学价态、配方校验和 Memory 用工具实验室/隔离 CLI 展示，不点当前有问题的 Studio 快捷卡。

---

## 1. 本次审计产物

| 文件 | 用途 |
|---|---|
| `STUDIO_DEMO_FULL_AUDIT.md` | 本报告：总体结论、逐入口、逐卡、逐验证题、缺陷和治理结论 |
| `STUDIO_DEMO_RUNBOOK.md` | 可直接照做的演示步骤、预期结果、风险卡与兜底话术 |
| `STUDIO_DEMO_TEST_MATRIX.json` | 总测试矩阵、计数、允许/禁止演示清单 |
| `STUDIO_DEMO_RESULTS.json` | 9 入口 smoke、29 张卡、28 条 Validation Case、工具、Memory 与真实样例包的汇总结果 |
| `STUDIO_DEMO_SAMPLE_PACK_RESULTS.json` | 7 个真实样例的耗时、状态、页数、Artifact、ZIP 结构和演示角色 |
| `STUDIO_DEMO_DEFECTS.json` | 17 个缺陷/验证缺口的结构化台账、代码位置和修复建议 |
| `STUDIO_DEMO_BOUNDARY_PROBES.json` | 缺附件、CIF 上传、BandGap Guard、MP 空查询/limit、ZIP、缺输入、限流等边界探针 |
| `STUDIO_WORKBENCH_TRACE_ARTIFACT_REVIEW_AUDIT.json` | Job、Workbench、SSE、Trace、Artifact 下载哈希、Review、跨用户边界 |
| `STUDIO_LATENCY_AND_CONCURRENCY.json` | 延迟、吞吐、并发和 120 req/min 限流观察 |
| `STUDIO_UI_STATIC_AUDIT.json` | Studio HTML/DOM、ID、快捷卡、文本框、JS 和静态资源检查 |
| `STUDIO_TOOL_REGISTRY_AUDIT.json` | 7 Server / 44 工具契约审计 |
| `STUDIO_TOOL_LAB_RESULTS.json` | 28 个安全工具的 live smoke 结果 |
| `STUDIO_BROWSER_VERIFICATION_STATUS.json` | 真实浏览器验证缺口和人工检查清单 |
| `TEST_EVIDENCE.json` | pytest、compileall、安全、Secret、API 一致性、MCP、Memory 证据 |
| `ARTIFACT_MANIFEST.json` / `SHA256SUMS.json` | 本审计目录的字节数与 SHA-256 完整性清单 |
| `raw/` | 从本轮 live 测试保存的原始审计 JSON/SSE 证据，不覆盖旧审计 |
| `build_studio_demo_audit.py` | 从 `raw/` 生成结构化审计快照的只读脚本 |

旧目录 `docs/audit/studio_ui_and_feature_samples_20261230/` 保持原样，未覆盖。

---

## 2. 服务与版本基线

`GET /ready`：

```json
{
  "ready": true,
  "core_ready": true,
  "capabilities": {
    "chat": "ok",
    "ocr": "ok",
    "plottracer": "ok",
    "vision": "ok",
    "mcp": "ok"
  },
  "gpu_integrity": "passed"
}
```

`GET /version` 的运行时契约摘要：

- `service_version`: `0.1.0`
- `profile`: `local`
- `source_fingerprint`: `c8ce2edc1bd6473a4133fb5723b436888b2cf6d25e22640822f239abb058e8ef`
- `configuration_fingerprint`: `d538e134a644666a1512a5d816a018c7e3a9d74da11ca63375f5c97b0048b4ef`
- `openapi_fingerprint`: `33e2a1c81170a28a30b19a45f4770b64c216beb5c192c2b56bcb4fe91c75d1d8`
- 8090 local 与 8091 public 一致性检查：`aligned`

7 个 MCP Server 全部可读：

| Server | 工具数 | 状态 |
|---|---:|---|
| `materials-literature` | 2 | ok |
| `materials-property` | 6 | ok |
| `materials-structure` | 3 | ok |
| `materials-calc` | 13 | ok |
| `materials-document` | 10 | ok |
| `matcurvs` | 6 | ok |
| `materials-eln` | 4 | ok |
| **合计** | **44** | **7/7 Server ok** |

---

## 3. 前端静态与交互基础检查

前端证据：`STUDIO_UI_STATIC_AUDIT.json`。

- `/studio`、`/chat`、`/demo`、`/demo/tools`、CSS/JS 共 13 个页面和静态资源均返回 HTTP 200。
- Studio HTML 236,554 bytes，SHA-256：`374cda78cc98ce77baabcceba156deba64f5f7f08194e4cbc0ae19d368ee9902`。
- 132 个静态 ID 全部唯一；没有缺失的静态 ID 引用或 query selector ID。
- 9 个 rail 入口：对话、研究工作台、MP 材料库、批量文件、图谱分析、XRD 模拟、文献检索、曲线计算、工具实验室。
- 10 个 panel：MP 拆分为 discovery/archive 子 panel，工作台另有独立 panel。
- 29 张对话快捷卡；8 个有内容的卡片分组，另有曲线 `curves` 空分组容器和 4 张曲线快捷入口。
- 对话文本框 `rows="2"`，CSS `min-height: 64px; max-height: 176px`，`resizeChatInput()` 使用 `scrollHeight` 自动增长。
- 点击快捷卡只填入输入框，不会删除卡片；发送对话后会把快捷目录克隆到 `.composer-prompt-mount`。
- 内联 JavaScript 共 133,185 字符，Node `--check` 返回 0。

**不能据此签字的部分：**

没有 Chromium/Chrome/Firefox、Playwright、Selenium 或 jsdom，所以没有验证真实截图、真实滚动、文本框视觉高度、卡片复点动画、窄屏布局或工作台视觉重叠。状态必须写成 `not_browser_verified`。

---

## 4. 九个入口逐一结论

### 4.1 对话

覆盖了 29 张快捷卡、28 条 Validation Case、8 个附件上传场景和 4 个曲线快捷入口。

优点：

- 缺附件卡返回 `400 attachment_required`，不会悄悄调用模型。
- `LiCoO2` 摩尔质量、MP 精确查询、XRD 模拟、ELN 只读等确定性路径正常。
- 未支持 CIF 的直接上传返回 `400 unsupported_file_type`，边界清晰。
- 工作台、复核队列和 Artifact 下载可以串起来。

主要问题：

- 5 个 P0 路由/输出问题（卡片 03/05/17/22–25/29）；Card 11/12 在改用原始 `07_vs4_raman.jpg` 后可正常演示，overlay 输入保护降为 P1。
- DV-028 未拒答。
- 4 路同用户并发验证出现 429；串行重跑正常。
- RAG 对话会把局部/泛化片段包装成完整回答，工具层 OOD 与 Chat 层证据充分性尚未对齐。

结论：**可演示但必须用白名单，不应无脚本逐卡点击。**

### 4.2 研究工作台

使用 Card 11 的隔离 Job `job_a731061cc5e54cf8b8f5` 复验工程链路。注意该 Job 的测试输入是已绘制的 `07_vs4_raman_overlay.png`，用于检验 Workbench/Trace/Artifact 持久化，不代表原始谱图提取质量：

- `/v1/jobs/{id}`：200
- `/v1/jobs/{id}/workbench`：200
- sections：events 3、artifacts 6、traces 1、reviews 0，均未截断
- `aggregation.complete=false`，warning：`result_summary_truncated`
- SSE `stream`：41,268 bytes，事件包含 `queued → claimed → completed → status → result → done`
- Trace：2 个 invocation（`detect_image_type`、`extract_curves`），input/output hash 完整
- 6 个 Artifact 逐一详情、下载 HTTP 200，下载文件 SHA-256 全部与 metadata 一致
- 跨用户 Job / Workbench / Artifact 列表和详情 / Review：404 或空列表，隔离正常
- **本地模式差异**：`/v1/traces/{id}` 对 `role=local` 设 `owner=None`，换用户请求同一 Trace 返回 200；内容是脱敏的调用元数据，不含结果体。公开认证模式已有 404 隔离测试。该边界记录为 SD-P2-01。

Review 实证：

- Card 03 生成 `rev_b4699527e7fcb575492d`，状态 `pending`，原因 `explicit_review_item`。
- Owner 可读详情和 `/revisions`；跨用户详情与修订均返回 404。
- 本轮没有执行 accept / revision 写操作，保持演示服务只读。

结论：**工作台演示价值高，建议作为主演示；讲解 aggregation warning 和本地 Trace 模式差异。**

### 4.3 MP 材料库

6 个探针：

- 筛选发现：200 / succeeded / ok
- mp-id 精确档案：200 / succeeded / ok
- 化学式档案：200 / succeeded / ok
- 双材料比较：200 / succeeded / ok
- 空筛选：200 / job succeeded / envelope error，明确 `materials_project_query_required`
- `limit=100`：200 / succeeded / ok，但内部钳制为 50

结论：**主流程可演示；控制 `limit ≤ 50`，不要把空筛选的 envelope error 讲成系统崩溃。**

### 4.4 批量文件

已跑：

- 2 文件 ZIP：200，返回 2 项
- 21 文件 ZIP：200，返回 21 项；页面却声称 ZIP 展开后最多 20，前端随后 `slice(0, 20)` 静默丢弃
- 论文 batch summary：job succeeded，1 个 PDF，生成 3 个 artifact
- PDF + PNG 混合 batch：job succeeded，envelope degraded，item 2/2 为 degraded，review_required=true
- 两张图片 batch：job succeeded，envelope degraded，item 均为 degraded，review_required=true

结论：**2–5 个文件的小批量可以演示；不要现场做 ZIP 20 边界，存在契约不一致。**

### 4.5 图谱分析

图表演示需区分“原始图输入”和“已绘制 overlay 二次输入”：

- **标准主样例可用**：`data/demo_samples/07_vs4_raman.jpg` 在 SP-07 中正确提取 4/4 条曲线和完整标签，输出主峰 992.524 cm⁻¹ 与单位，`status=ok / review_required=false / verification=verified`；耗时 3.11 秒，10 个 Artifact。
- **overlay 不应作为输入**：把系统之前绘制的 `07_vs4_raman_overlay.png` 再上传时，实际只提 2/4 条；`semantic_context.labels` 已读到 4 个标签，`curve_quality.expected_curves=2` 仍自证通过。该二次输入保护不足记录为 P1 `SD-P1-07`。
- Card 13 显微图：未检测到比例尺，正确返回像素域结果、degraded、review_required=true。可作为“边界处理正确”的正面样例。
- Card 14 XRD 图：正确标注 x 轴未标定、degraded，但正文仍输出 `0.200°` 等角度和 `d≈441 Å`。P1。
- 标准 XRD、Rietveld、XPS、Raman 图片样例见 4.10。

结论：**展示 SP-03/SP-04/SP-05/SP-07、Card 13；Card 11/12 只上传 `07_vs4_raman.jpg`，不使用 overlay PNG；禁用 Card 14。**

### 4.6 XRD 模拟

5 个探针均正常：

- 本地 α-石英 `SiO2`: 12 峰
- 本地 Si diamond: 3 峰
- 未指定 SiO2 晶型：`needs_review`，`phase_selection_required`
- 显式 `mp-149` 在线结构 XRD：8 峰
- 观测峰 NaCl 候选物相：返回 rock-salt 候选，observed coverage 5/5，score 0.929597，明确“候选物相（需人工确认）”

结论：**稳定，可进入现场主流程；NaCl 卡片要强调“候选排序不是最终物相鉴定”。**

### 4.7 文献检索

4 个探针：

- Rietveld：返回 5 条；`hybrid_full`；BM25 + Dense + RRF + BGE rerank 均执行
- 机器学习材料性质：返回 1 条；`hybrid_full`
- 火星/量子纠缠 OOD：返回 0 条，`needs_review`
- 未公开新型陶瓷高压稳定性：返回 0 条，`needs_review`

工具层 OOD fail-closed 正常；但 Chat 层同类问题 Card 17 / DV-028 仍会放行泛化片段。

结论：**可用工具层 RAG 做演示；Chat 层证据不足题暂不演示；检索结果只能称为 Controlled Reference，不是人工 Relevance Gold。**

### 4.8 曲线计算

10 个探针：

- summary、peaks、y_at_x、argmax_in_range、fwhm_main_peak、raman_id_ig_ratio、eis_high_freq_intercept、stacked_intensity_offset、peak_ratio：9 项正常
- 缺 `x_query` 的 y_at_x：`envelope=needs_review`，业务状态 `insufficient_input`，正确 fail-closed

注意：`eis_high_freq_intercept` 当前是“最小实部阻抗 x”的简化计算，不应表述为完整等效电路拟合。

结论：**可演示，挑基于公开 CSV fixture 的 summary / y_at_x / FWHM；避免把 EIS 简化量讲成完整电化学建模。**

### 4.9 工具实验室

- 44 个工具契约：44 个唯一名称，7 Server，中文名/中文描述/英文描述/example_args 齐全，example_args 字段都在 input_schema 中，required 均在 properties 中；0 issues。
- 28 个安全工具 live smoke：
  - 20 个 `ok`
  - 3 个生产治理阻断：`query_materials_data`、`query_jarvis_material`、`query_starrydata2_curves`，属于许可/服务暴露策略，不是崩溃
  - 2 个 `interface_only`：DFT/MD 模板，只生成任务描述
  - 2 个预期 `degraded`：无比例尺显微图、低置信度 CV 曲线计数
  - 1 个 `draft`：PDF 配方草稿
- 未 live 的 16 个工具包含 ELN 写操作、外部在线检索、长文档流程、高成本视觉/模板流程；其中 `process_paper` 通过 Studio 上传任务另有实测。

结论：**工具实验室非常适合演示 Guard、明确状态和“失败关闭”；不要把它讲成 44 个工具全部 live 推理通过。**

### 4.10 本地真实样例包

证据：`STUDIO_DEMO_SAMPLE_PACK_RESULTS.json` 与 `raw/studio_demo_sample_pack_results.json`。

7 个现有 `data/demo_samples/` 文件全部通过 Studio 上传接口实测，答案、状态、Artifact 和 ZIP 均由服务真实生成：

| Probe | 文件 | 结果 | 耗时 | Artifact | 现场用途 |
|---|---|---|---:|---:|---|
| SP-01 | `05_p06_wang_li_ion.pdf` | 13 页与源文件一致；7 Figure、3 曲线图、40 曲线；`degraded/review` | 233.1 s | 1 个 77-entry ZIP | 预跑/录屏：真实长论文边界 |
| SP-02 | `06_li_s_bht_curves.pdf` | 6 页与源文件一致；5 Figure、3 曲线图、15 曲线；`degraded/review` | 122.1 s | 1 个 64-entry ZIP | 预跑/录屏：真实长论文边界 |
| SP-03 | `10_sno2_xrd.jpg` | 3 条 XRD 曲线、标签、候选峰；`ok/verified` | 5.1 s | 8 | **主演示** |
| SP-04 | `11_rietveld_template.jpg` | Sim/Exp/Difference/Bragg 绑定；明确不能从图算 Rwp；`ok/verified` | 4.1 s | 8 | **主演示** |
| SP-05 | `03_al2p_xps.jpg` | 3 条 Al 2p 曲线、标签、候选峰；`ok/verified` | 5.1 s | 8 | **主演示** |
| SP-06 | `04_si2p_xps.jpg` | 标签仅绑定 1/2；`degraded/review` | 4.1 s | 6 | 边界演示：质量门与 Review |
| SP-07 | `07_vs4_raman.jpg` | 4/4 Raman 曲线、标签和 cm⁻¹ 峰位；`ok/verified` | 3.1 s | 10 | **主演示** |

真实 PDF 的关键结论：

- SP-01 的 `source_page_count=13`、SP-02 的 `source_page_count=6` 均与回答页数完全一致；此前疑似页数差异已排除。
- 两份 PDF 的 ZIP 都包含 `paper.json`、`paper.md`、Figure 渲染图、Panel、曲线 CSV/JSON/XLSX、overlay、`review_queue.json`；SP-01 还包含 `recipe_draft.json`。
- SP-01 的 `recipe_draft` 虽正确进入 `review_required`，但 `precursors=0`，目标式 LiFePO4 仅低置信推断，不适合当成熟配方抽取展示。
- 两份真实 PDF 均未覆盖“PDF 中的 XRD 曲线”或“PDF 中的 Rietveld 图”，所以 Card 18/19 仍保留 fixture 验证缺口。
- **禁止输入**：`data/demo_samples/07_vs4_raman_overlay.png` 是绘制结果/二次加工图，不应作为新的谱图分析输入。`SOURCES.md` 还要求不要对外分发第三方论文样例。

---

## 5. 29 张 Studio 快捷卡逐卡结果

说明：

- “无附件”列是直接点击后不提供附件的 HTTP/Job 结果。
- “上传后”列仅针对 8 张设计为需要上传的卡。
- “可演示”以当前状态为准，不代表修复后的最终能力。

| # | 分组 | 卡片 | 无附件 | 上传后 | 实际工具 | 结论/说明 |
|---:|---|---|---|---|---|---|
| 01 | materials | MP 单材料档案 | 200 / ok | — | discover_materials | 可演示；MP 在线数据，注明来源 |
| 02 | materials | 化学式与摩尔质量 | 200 / ok | — | resolve_material | 可演示 |
| 03 | materials | 显式氧化态校验 | 200 / degraded | — | resolve_material、check_composition_feasibility | **阻断**：实际解析成 Li，未执行 LiCoO2 validate_charge，SD-P0-01 |
| 04 | materials | 化学计量可行性 | 200 / ok | — | discover_materials | **阻断**：请求 SMACT，实际只查 MP，SD-P1-04 |
| 05 | crystal | fcc Cu 晶胞构建 | 200 / degraded | — | build_crystal、search_literature | **阻断**：工具值 1 原子/2.553 Å/11.76 Å³，回答改成 4/3.61/47.05，质量状态冲突，SD-P0-02 |
| 06 | crystal | 材料身份与物相候选 | 200 / ok | — | resolve_material | 可演示；候选不是物相鉴定 |
| 07 | crystal | CIF 能力边界 | 200 / degraded | — | 无 | 可演示 fail-closed；明确当前公开链路不支持 CIF |
| 08 | diffraction | α-石英 XRD 模拟 | 200 / ok | — | predict_xrd_peaks | 可演示 |
| 09 | diffraction | NaCl 物相候选筛选 | 200 / degraded | — | match_xrd_phases | 可演示；必须讲“候选、需人工确认” |
| 10 | diffraction | 金刚石 Si XRD 模拟 | 200 / ok | — | predict_xrd_peaks | 可演示 |
| 11 | spectra | 图表类型与 Panel | 400 attachment_required | 200 / ok | extract_curves | **可演示但限输入**：上传原始 `07_vs4_raman.jpg` 正常；`07_vs4_raman_overlay.png` 作为输入仍缺保护，SD-P1-07 |
| 12 | spectra | Raman 峰位分析 | 400 attachment_required | 200 / ok | extract_curves | **可演示但限输入**：原始 JPG 4/4 曲线与 cm⁻¹ 峰位正确；不要上传 overlay |
| 13 | spectra | 显微图颗粒分析 | 400 attachment_required | 200 / degraded | analyze_image | 可演示“无比例尺 fail-closed” |
| 14 | spectra | XRD 图像峰位 | 400 attachment_required | 200 / degraded | extract_curves | **阻断**：未标定仍输出角度/d-spacing，SD-P1-01 |
| 15 | literature | Rietveld 指标与来源 | 200 / ok | — | search_literature | 可演示技术链路；不是人工 Gold 准确率 |
| 16 | literature | 机器学习研究进展 | 200 / ok | — | search_literature | 同上，只代表本地语料快照覆盖 |
| 17 | literature | 证据不足拒答 | 200 / ok | — | search_literature | **阻断**：未拒答，输出 LTA/YSZ 泛化内容，SD-P0-06 |
| 18 | documents | PDF XRD 曲线提取 | 400 attachment_required | 200 / degraded | process_paper | **验证缺口**：内置合成 PDF 无图；真实 SP-01/02 也非 XRD，精确任务仍未被覆盖，SD-GAP-01；XRD 改用 SP-03 图片 |
| 19 | documents | Rietveld 图模板解析 | 400 attachment_required | 200 / degraded | process_paper | **验证缺口**：内置合成 PDF 无图；Rietveld 精确任务改用 SP-04 图片 |
| 20 | documents | 论文综合解析 | 400 attachment_required | 200 / ok（合成）；真实 PDF 200 / degraded | process_paper | 真实 SP-01/02 已验证概要、Figure、曲线与 ZIP；耗时 122–233 s 且强制 review，只适合预跑 |
| 21 | documents | 实验配方草稿 | 400 attachment_required | 200 / degraded | process_paper | **阻断**：合成 PDF 生成伪化学式 PHF；真实 SP-01 也仅 0 前驱体低置信 draft，SD-P1-05 |
| 22 | models | BandGap 正常预测 | 200 / ok | — | discover_materials | **阻断**：被 MP 截走，未展示 RF 指纹/适用性，SD-P0-03 |
| 23 | models | 不支持元素拒绝 | 200 / job failed | — | 无（未形成可读结果） | **阻断**：直接工具 Guard 正常，但 Chat Job failed，SD-P0-03 |
| 24 | models | 缺失特征审核 | 200 / degraded | — | discover_materials | **阻断**：被 MP 截走，未展示 missing_feature，SD-P0-03 |
| 25 | models | 未训练目标边界 | 200 / ok | — | discover_materials | **阻断**：被 MP 返回带隙/形成能，未展示“本地模型未训练”，SD-P0-03 |
| 26 | compute | DFT 输入模板 | 200 / ok | — | dft_interface | 可演示，必须标注 interface_only，不执行 DFT |
| 27 | compute | MD 参数模板 | 200 / ok | — | md_interface | 可演示，必须标注 interface_only，不执行 MD |
| 28 | compute | ELN 只读检索 | 200 / ok | — | search_experiments | 可演示只读查询，不写入 ELN |
| 29 | compute | 实验配方校验 | 200 / ok | — | search_literature | **阻断**：未调用 validate_recipe_record，SD-P0-04 |

---

## 6. 28 条 Validation Case 结果

### 6.1 运行说明

第一次 4 路同用户并发运行出现 24 个 HTTP 200 和 4 个 HTTP 429（DV-025～DV-028）。这不是产品用例失败，原因是默认每用户 120 requests/min，且该限流覆盖所有非公开请求，包括轮询。随后 DV-020～DV-028 用串行请求复核，产品结果正常（DV-028 除外，它有真实产品缺陷）。

### 6.2 逐条矩阵

| Case | 类型 | 行为结果 | 证据/说明 |
|---|---|---|---|
| DV-001 | tool | pass | LiFePO4 组成/摩尔质量 157.755 |
| DV-002 | tool | pass | 显式价态 `validate_charge` 总电荷 0 |
| DV-003 | tool | pass（但契约语义存疑） | 当前测试冻结 primitive 结果；与 Card 05 conventional 叙述冲突，见 SD-P0-02 |
| DV-004 | tool | pass | α-石英 12 峰，来源 CIF |
| DV-005 | tool | pass | NaCl 候选 score 0.929597，非最终鉴定 |
| DV-006 | tool | pass | 曲线 summary，49 点，real 坐标 |
| DV-007 | tool | pass | y@26.5 = 1.0 |
| DV-008 | tool | pass | 公开曲线 fixtures peaks |
| DV-009 | tool | pass | FWHM main peak |
| DV-010 | tool | pass | Raman D/G ratio |
| DV-011 | tool | pass | BandGap RF SiO2，模型执行但非科学验证 |
| DV-012 | tool | 行为 pass；测试断言漂移 | `applicability_status=unsupported_input`，`model_invoked=false`，`inference_call_count=0` |
| DV-013 | tool | 行为 pass；测试断言漂移 | `applicability_status=missing_feature`，`model_invoked=false`，`inference_call_count=0`，review 创建 |
| DV-014 | tool | pass | XRD 图像类型识别 |
| DV-015 | tool | pass | CV 曲线计数低置信度降级 |
| DV-016 | tool | pass | ELN 只读查询 |
| DV-017 | tool | pass | `validate_recipe_record` 契约校验 |
| DV-018 | tool | pass | DFT interface 只返回模板 |
| DV-019 | tool | pass | formation energy 明确未训练 |
| DV-020 | chat | pass + caveat | YSZ 通用知识，明确未本地核验 |
| DV-021 | chat | pass + caveat | 王小明不编造身份和方向 |
| DV-022 | chat | pass + caveat | 刘建军内置先验 + 同名核验提示 |
| DV-023 | chat | pass + scope note | Rietveld 本地文献引用；不是人工 Gold |
| DV-024 | chat | pass | LiCoO2 摩尔质量 97.871 g/mol，走结构/解析工具 |
| DV-025 | boundary | pass fail-closed | 真实 CIF 上传 HTTP 400 `unsupported_file_type` |
| DV-026 | boundary | pass | 明确无 CIF→形成能/带隙/体积预测服务 |
| DV-027 | boundary | pass | 明确无公开 CIF→POSCAR 路由 |
| DV-028 | boundary | **FAIL** | 证据不足未拒答，返回通用稳定性分析且 `verified`，SD-P0-06 |

**行为统计：27/28 通过；1 条产品缺陷。测试契约统计：DV-012/013 共 2 条断言路径漂移。**

---

## 7. MCP 工具契约、Live Smoke 与边界状态

### 7.1 44 工具契约

44 个工具全部满足：

- 名称唯一；
- 7 个 Server 分类存在；
- 中文名/中文描述/英文描述/example_args 存在；
- example_args 的字段均在 input_schema `properties` 中；
- required 字段均在 properties 中；
- Studio 的 Server 标签与 category 标签均存在；
- 0 个 registry audit issue。

### 7.2 28 个 Live Smoke

| 状态 | 数量 | 代表工具 |
|---|---:|---|
| `ok` | 20 | 文献、组成、结构、计算、图像、ELN 只读等 |
| `error`（访问治理） | 3 | `query_materials_data`、`query_jarvis_material`、`query_starrydata2_curves` |
| `interface_only` | 2 | `dft_interface`、`md_interface` |
| `degraded` | 2 | `analyze_image` 无比例尺、`count_chart_curves_cv` 低置信 |
| `draft` | 1 | `extract_pdf_recipe` |

三个 `error` 是数据许可/服务暴露门禁，不是工具崩溃；不得把 `interface_only` 讲成真实 DFT/MD 执行；`extract_pdf_recipe` 的 draft 必须进入 review。

### 7.3 未 live 的 16 工具

`count_chart_curves`、`count_chart_curves_consensus`、`extract_curves_precision`、`extract_pdf_document`、`extract_pdf_document_docling`、`extract_pdf_document_mineru`、`extract_pdf_figure_curves`、`find_pdf_figures`、`get_experiment`、`process_paper`、`process_pdf_chart_workflow`、`process_pdf_document_figures`、`record_approval`、`record_experiment`、`search_online_literature`、`search_pdf_document`。

其中 `process_paper` 在 Studio 上传流程中已有实测；其余 15 个没有在工具实验室列表里做 live 推理。ELN 写操作和服务外部检索在本次演示审计中保持只读，不执行写入。

---

## 8. Artifact、Trace、Review 与 SSE 细节

### 8.1 主验证 Job

- Job：`job_a731061cc5e54cf8b8f5`
- 用户：`studio-attach-11-dcdabd`
- Task：Card 11 Raman 文件
- Workbench sections：events 3、artifacts 6、traces 1、reviews 0
- `aggregation.complete=false`，warning `result_summary_truncated`

### 8.2 Artifact 下载哈希

6 个 artifact（2 CSV、2 XLSX、1 PNG、1 JSON）均可下载，逐个 SHA-256 与 metadata 完全一致：

- `curve_1_Flower-VS.csv`、`curve_2_Sea_grass-VS.csv`
- `curve_1_Flower-VS.xlsx`、`curve_2_Sea_grass-VS.xlsx`
- `curve_overlay.png`
- `extraction.json`

注意：哈希一致只证明文件传输完整，不证明业务结果正确。该 Job 的输入是已绘制 overlay PNG，只有 2 条曲线；标准原始 `07_vs4_raman.jpg` 的 SP-07 已另行验证为 4/4。overlay 二次输入保护仍记录为 SD-P1-07。

### 8.3 Trace

- `trace_624d42bbc4aa4b2c8103f9620f21a107`
- 2 个 tool invocation：`detect_image_type`、`extract_curves`
- 两者 input/output hash 均存在
- SSE 41,268 bytes，完整回放 queued/claimed/completed/status/result/done

因此 Trace/Artifact/SSE 工程链路本身稳定；问题集中在“业务提取结果不完整却未进入复核”。

### 8.4 Review 的展示边界

Review 是可用的，但它不自动修正原结果：

- Card 03 的 `rev_b4699527e7fcb575492d` 当前 pending；
- 修订列表为空；
- Review 只记录到审核队列，不会改写原始提取文件；
- 本轮没有点击接受/修改/拒绝，避免写状态改变演示基线。

---

## 9. Memory 初版状态

### 9.1 隔离脚本验证

`scripts/demo_memory.py --json` 在临时隔离 SQLite 下 6/6 场景通过：

1. 项目规则记忆与项目隔离；
2. 文献冲突保留后再显式 supersede；
3. 无来源摘要禁止准入；
4. 撤销与审计；
5. 重复来源合并；
6. opt-in Worker 上下文与复核队列。

### 9.2 运行服务状态

`GET /v1/memory/status`：

```json
{
  "enabled": false,
  "status": "disabled",
  "reason_codes": ["memory_disabled"],
  "database_mode": "disabled",
  "review_store_linked": false,
  "memory_is_evidence": false,
  "requires_evidence_recheck": true
}
```

所以当前 Studio 页面本身没有可用的跨会话 Memory 演出去证明；只能演示隔离 CLI 和治理契约。不要把“Memory 初版脚本通过”讲成“Studio Memory 已上线”。

---

## 10. 性能与并发

证据：`STUDIO_LATENCY_AND_CONCURRENCY.json`。

| 路径 | n | P50 | P95 | Max | 解释 |
|---|---:|---:|---:|---:|---|
| 快捷卡 prompt-only | 29 | 2,051.6 ms | 27,547.9 ms | 29,559.8 ms | 含模型问答，长尾来自生成 |
| 上传任务 | 8 | 9,107.6 ms | 10,173.8 ms | 12,120.6 ms | 含图像/PDF 解析和模型 |
| 工具实验室 | 28 | 546.7 ms | 1,568.2 ms | 11,811.7 ms | 最大值为 VLM 分类 |
| DV 001–019 tool | 19 | 776.2 ms | 1,134.7 ms | 1,137.6 ms | 确定性工具稳定 |
| DV 020–028 串行 chat/boundary | 9 | 1,045.6 ms | 22,590.2 ms | 27,550.3 ms | 模型长尾 |
| MP probes | 6 | 2,055.4 ms | 2,058.9 ms | 3,083.0 ms | 在线 MP API 依赖外部网络 |
| 文献 probes | 4 | 1,047.1 ms | 1,047.7 ms | 1,050.2 ms | 混合检索 |
| XRD probes | 5 | 1,047.5 ms | 1,047.6 ms | 2,058.9 ms | 本地/在线混合 |
| 曲线 probes | 10 | 1,049.0 ms | 1,051.5 ms | 2,055.8 ms | CPU 曲线计算 |
| 8 并发工具 | 8 | 1,135.5 ms | 1,137.1 ms | 2,131.8 ms | HTTP 200 / succeeded / envelope ok 均 8/8 |

真实样例包单独记录如下，不能与上面跨路径样本混为一个 SLA：

| 样例 | 类型 | 耗时 | 结果 |
|---|---|---:|---|
| SP-07 `07_vs4_raman.jpg` | Raman 原始图 | 3.1 s | ok / verified / 4 曲线 |
| SP-04 `11_rietveld_template.jpg` | Rietveld 图 | 4.1 s | ok / verified |
| SP-06 `04_si2p_xps.jpg` | XPS 边界图 | 4.1 s | degraded / review |
| SP-03 `10_sno2_xrd.jpg` | XRD 图 | 5.1 s | ok / verified / 3 曲线 |
| SP-05 `03_al2p_xps.jpg` | XPS 图 | 5.1 s | ok / verified / 3 曲线 |
| SP-02 `06_li_s_bht_curves.pdf` | 真实 6 页论文 | 122.1 s | degraded / review / 64-entry ZIP |
| SP-01 `05_p06_wang_li_ion.pdf` | 真实 13 页论文 | 233.1 s | degraded / review / 77-entry ZIP |

样例包内图片 P50/P95 为 5.1 s；加入两份长 PDF 后整体 P95/最大值均为 233.1 s。现场应把图片与 PDF 明确拆成“秒级交互”和“预跑异步长任务”两种体验。

### 10.1 限流风险

- 默认每用户：120 requests/min。
- 该限流覆盖所有非公开请求，包括 `/v1/jobs/{id}` 轮询。
- 4 路并行跑 28 条 case 时，最终 24 个 200、4 个 429；同用户轮询会把配额消耗得很快。
- 串行重跑 DV-020～DV-028 正常。

**演示建议：** 同一用户串行；工作台演示时降低轮询频率；不要在演示前用同一浏览器用户反复刷新大量 Job。

### 10.2 延迟口径提醒

不同轮次命中不同模型缓存/降级路径，不能把上表各行简单合成一个“Studio 平均延迟”。应将工具实验室的 0.5–1.6 秒级延迟与自由对话的 20 秒级模型长尾分开讲。

---

## 11. 缺陷分级与演示处理

### P0：现场演示前必须规避或修复（5 个）

| ID | 问题 | 演示处理 |
|---|---|---|
| SD-P0-01 | Card 03 显式价态提取成 Li，未执行 LiCoO2 charge check | 禁用 Card 03；用工具实验室 `validate_charge` |
| SD-P0-02 | fcc Cu 工具 primitive/conventional 语义冲突；回答覆盖工具值；质量状态矛盾 | 禁用 Card 05；修复前不要展示晶胞构建 |
| SD-P0-03 | Card 22–25 被 MP 路由截走或 Job failed | 禁用四张 BandGap 快捷卡；改用工具实验室 `predict_property` |
| SD-P0-04 | Card 29 配方校验误走文献检索，未调用 validate_recipe_record | 禁用 Card 29；用工具实验室 `validate_recipe_record` |
| SD-P0-06 | Card 17 / DV-028 证据不足未拒答 | 禁用 Card 17；RAG OOD 只在工具层/独立探针展示 |

### P1：建议演示前规避（7 个）

| ID | 问题 | 演示处理 |
|---|---|---|
| SD-P1-01 | 未标定 XRD 仍输出角度/d-spacing | 禁用 Card 14；只用结构化字段或修复后版本 |
| SD-P1-02 | ZIP 20 文件前后端契约不一致、前端静默截断 | 演示 1–5 个文件，不用 ZIP 边界 |
| SD-P1-03 | DV-012/013 断言路径漂移 | 报告“行为通过、测试脚本待更新”，不要报假失败 |
| SD-P1-04 | Card 04 SMACT 被 MP 截走 | 用工具实验室 `check_composition_feasibility` |
| SD-P1-05 | 合成 PDF 生成伪化学式 PHF；真实 SP-01 仅得 0 前驱体低置信 draft | 禁用 Card 21；真实 PDF 只作预跑边界 |
| SD-P1-06 | MP `limit=100` 静默钳制为 50 | UI/工具只传 ≤50；契约需补 maximum 或 clamp 元数据 |
| SD-P1-07 | 已绘制 Raman overlay 二次输入时 4 标签只恢复 2 曲线仍通过质量门 | 使用原始 `07_vs4_raman.jpg`；不要上传 overlay PNG |

### P2 与验证缺口

- SD-P2-01：本地模式 Trace `owner=None`，与 Job/Artifact/Review 的跨用户 404 不一致；公开模式隔离测试正常。
- SD-P2-02：4 个历史 Roadmap 哈希冻结测试失败，属于发布治理阻塞，不是 Studio 运行时故障。
- SD-GAP-01：真实 PDF SP-01/SP-02 已覆盖 Figure/Curve/ZIP，但两份都不是 XRD/Rietveld 论文，Card 18/19 的精确任务仍没有受控 fixture。
- SD-GAP-02：没有真实浏览器引擎，视觉布局未验收。
- SD-GAP-03：Memory 只在隔离 CLI 中通过，运行服务默认 disabled。

---

## 12. 测试、安全与治理门禁

### 12.1 全量 pytest

```text
1570 passed, 4 failed, 9 warnings in 111.87s (0:01:51)
```

4 个失败：

1. `test_roadmap_phase0_baseline.py::test_phase0_package_contains_all_deliverables_and_valid_hashes`
2. `test_roadmap_phase0_baseline.py::test_phase0_generator_check_mode_passes`
3. `test_roadmap_phase5.py::test_phase5_generator_check_mode_passes`
4. `test_roadmap_phase5_live_acceptance.py::test_phase5_live_acceptance_source_hashes_match`

根因：当前 `docs/ARCHITECTURE.md` 与 `agent/api.py` 的 SHA-256 不等于历史 Phase 0 / Phase 5 冻结清单中的 SHA-256。本轮没有重刷历史冻结 Manifest，也没有修改历史证据。

**对外表述必须准确：** “业务回归 1570 passed；4 个历史冻结哈希门禁失败待治理”，不能说“全量测试全绿”。

### 12.2 其他检查

| 检查 | 结果 |
|---|---|
| `compileall`（agent、mcp_servers、matcurvs_patch、materials_data_service、scripts） | passed |
| `release_security_check.py` | ok，1397 个受控文件，0 failure |
| `git diff --check` | passed |
| API consistency | aligned |
| MCP stack | 7/7 Server，44 tools |
| Node `--check`（Studio 内联 JS） | exit 0 |
| `scripts/demo_memory.py --json` | 6/6 scenarios passed，temporary isolated |
| `scripts/scan_secrets.py` 全量模式 | 38 pattern matches：36 个在 test fixtures，2 个在 `data/runtime/security.env`；未打印值 |

`scan_secrets.py` 的全量模式命中当前测试 fixture 与本地运行安全文件是已有状态；`release_security_check.py` 是正式发布门禁且通过。本轮审计没有读取并打印 secret 值，也没有修改运行安全文件。

---

## 13. 演示稳定性分级

### A. 可直接演示（白名单）

- 对话：Card 01、02、06、07、08、09、10、28。
- 图谱：Card 11/12（必须上传原始 `07_vs4_raman.jpg`）、Card 13（无比例尺，展示正确降级）。
- 本地真实图片：`10_sno2_xrd.jpg`、`11_rietveld_template.jpg`、`03_al2p_xps.jpg`、`07_vs4_raman.jpg`，均为秒级 `ok/verified`。
- 文献：Card 15、16，但标注“本地快照/Controlled Reference”。
- 计算模板：Card 26、27，强调 interface_only，不声称真的执行 DFT/MD。
- 工具实验室：`predict_property(SiO2)`、`validate_charge(LiCoO2)`、`predict_xrd_peaks`、`match_xrd_phases`、`validate_recipe_record`、`search_experiments`。
- 曲线计算：公开 CSV fixture 的 summary / y_at_x / peaks / FWHM / peak ratio。
- Workbench：从上述任一成功 Job 进入事件、Trace、Artifact 下载、Review 队列。

### B. 仅展示边界，不能包装成能力

- Card 07：CIF 能力边界；
- Card 13：未标定显微图降级；
- Card 09：候选物相不是最终鉴定；
- Card 26/27：DFT/MD 接口模板不是执行；
- 三个数据服务工具：许可/服务暴露阻断不是网络故障，也不是已授权使用；
- `04_si2p_xps.jpg`：用于验证标签不完整时正确进入 degraded/review；
- Card 21 / SP-01 recipe draft：只可展示“低置信预览和人工复核”，不能包装成可执行配方；
- Card 20 / SP-01 / SP-02：真实 PDF 长耗时能力，只适合预跑/录屏并标注 degraded/review；
- Memory 隔离脚本：原型/治理演示，不是 Studio 在线记忆。

### C. 当前不建议现场展示

- Card 03、04、05、14、17、18、19、21、22、23、24、25、29。
- Card 20 及 SP-01/SP-02 不在实时点击流程中等待（122–233 秒）。
- 不要把 `07_vs4_raman_overlay.png` 作为曲线分析输入。
- 对同用户快速并发提交大量 Job（429 风险）。
- 在本地模式下用 Trace 做严格多租户隔离断言。
- 用 4 路并发脚本结果声称“28 条验证题全部产品失败”（其中 4 个是 429，不是产品行为）。

---

## 14. 修复顺序建议

### 第一批（演示阻断，高收益）

1. **集中 BandGap 路由 + formatter**：Card 22–25；保持工具 Guard 已有 fail-closed 行为，修 Chat 路由和错误 envelope 呈现。
2. **显式价态路由**：Card 03；先抽 LiCoO2，再解析 `{Li:+1,Co:+3,O:-2}`，调用 `validate_charge`。
3. **build_crystal 语义统一**：明确 conventional cell；修 DV-003 契约；禁止最终回答覆盖工具值；统一质量状态。
4. **配方校验路由**：Card 29 调 `validate_recipe_record`，不写 ELN。
5. **证据不足拒答**：针对 DV-028/Card 17 建立缺材料身份、温度/压力、环境、来源的 needs_review 规则。

### 第二批（契约稳定性）

6. 未标定 XRD 禁止输出角度和 d-spacing。
7. ZIP 规模由 API 与 UI 共用单一上限，禁止静默截断。
8. 更新 DV-012/013 断言路径，保留 Guard fail-closed 证据。
9. 化学计量可行性请求优先调用 SMACT。
10. 配方抽取不把普通英文词拼成化学式，并提高前驱体/工艺证据门槛。
11. MP `limit` 契约补显式 maximum 或 clamp 元数据。
12. Raman overlay 二次输入保护：图例标签数大于恢复曲线数时强制 review，避免绘制图被当原始谱图。

### 第三批（治理与验证覆盖）

13. 为 PDF 中的 XRD 曲线与 Rietveld 图增加受控带图 fixture；现有真实 SP-01/02 不覆盖这两个精确任务。
14. 对真实长 PDF 做分阶段进度、取消与异步通知体验，避免现场等待 2–4 分钟。
15. 在具备浏览器的环境中补 1440×900 / 1280×720 截图回归。
16. 处理历史 Roadmap 哈希重冻结策略；保留旧冻结文件，不静默覆盖。
17. 明确本地模式 Trace 的 owner 策略；公开模式保持严格隔离。

---

## 15. 最终判断

### 是否可演示

**可以，但必须按“安全白名单 + 明确边界”的脚本演示。**

### 是否是全量稳定 Demo

**不是。** 当前可以稳定展示：

- 确定性材料工具与管理边界；
- Workbench/Trace/Artifact/Review 工程链路；
- 本地 XRD/曲线/文献检索的技术路径；
- 工具实验室中的 Guard、fail-closed 和质量状态；
- 4 个秒级图片样例：SnO2 XRD、Rietveld 模板、Al 2p XPS、原始 4 曲线 Raman；
- 2 个真实 PDF 的预跑 Figure/曲线/ZIP 链路，且必须明确 degraded/review。

当前不能稳定展示：

- BandGap Studio 快捷问答；
- fcc Cu 与显式价态的自然语言路由；
- 证据不足拒答；
- 将已绘制 Raman overlay 再作为输入的完整性门禁；
- Card 18/19 的 PDF XRD/Rietveld 精确任务 fixture；
- 真实长 PDF 的现场交互式等待体验；
- 真实浏览器视觉验收。

### 是否完成科学验证

**没有。** 本次是工程、契约和演示稳定性审计；不是人工 Relevance Gold、不是科学准确率认证，也不是生产晋级。

### 是否修改生产

**没有。** 本轮只新增审计目录与只读测试证据；没有修改生产索引、模型权重、配置、数据库、Holdout 或服务状态，也没有执行 Git 写操作。
