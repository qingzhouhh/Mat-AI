# Mat-AI Studio 演示与稳定性验证 Runbook

## 0. 使用边界

本 Runbook 基于以下冻结证据：

- `STUDIO_DEMO_FULL_AUDIT.md`
- `STUDIO_DEMO_RESULTS.json`
- `STUDIO_DEMO_SAMPLE_PACK_RESULTS.json`
- `STUDIO_DEMO_DEFECTS.json`
- `STUDIO_WORKBENCH_TRACE_ARTIFACT_REVIEW_AUDIT.json`
- `TEST_EVIDENCE.json`

演示入口：`http://127.0.0.1:8090/studio`。

本 Runbook 的目标是“稳定展示已证实能力并准确表达边界”，不是证明所有 44 个工具、所有 29 张卡片或所有自然语言问题都已达到生产可用。

固定表述：

- 模型执行成功不等于科学验证成功；
- 检索结果只能称 Controlled/Snapshot 结果，不能称人工 Relevance Gold；
- 候选物相不是最终物相鉴定；
- interface_only 不是实际执行 DFT/MD；
- 内部切分和合成数据不是独立 Holdout 或 Human Gold；
- Review 队列记录人工判断，不自动改写原始结果。

## 1. 演示前 5 分钟检查

### 1.1 服务与版本

在终端执行：

```bash
curl -fsS http://127.0.0.1:8090/ready
curl -fsS http://127.0.0.1:8090/version
curl -fsS -o /dev/null -w 'studio_http=%{http_code}\n' http://127.0.0.1:8090/studio
```

预期：

- `/ready`：`ready=true`、`core_ready=true`，capability 的 `chat/ocr/plottracer/vision/mcp` 均为 `ok`，`gpu_integrity=passed`。
- `/version`：记录当前 `source_fingerprint`、`configuration_fingerprint`、`openapi_fingerprint`，不要口头报旧版本号。
- `/studio`：GET 返回 HTTP 200；该路由不接受 HEAD，因此不要用 `curl -I` 判断。

本轮冻结基线：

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

### 1.2 本地文件

确认以下文件存在，且只从仓库本地选取：

| 作用 | 文件 | 本轮结果 |
|---|---|---|
| Raman 主样例 | `data/demo_samples/07_vs4_raman.jpg` | 4/4 曲线，3.1 s，`ok/verified` |
| SnO2 XRD 主样例 | `data/demo_samples/10_sno2_xrd.jpg` | 3 曲线，5.1 s，`ok/verified` |
| Rietveld 模板主样例 | `data/demo_samples/11_rietveld_template.jpg` | Sim/Exp/Difference/Bragg，4.1 s，`ok/verified` |
| Al 2p XPS 主样例 | `data/demo_samples/03_al2p_xps.jpg` | 3 曲线，5.1 s，`ok/verified` |
| XPS 复核边界 | `data/demo_samples/04_si2p_xps.jpg` | 标签覆盖不足，`degraded/review` |
| 公开曲线 fixture | `data/demo_samples/08_calibrated_peak_curve.csv` | 曲线计算 |
| Raman 曲线 fixture | `data/demo_samples/09_raman_id_ig_demo.csv` | I_D/I_G 演示 |
| 真实长 PDF | `data/demo_samples/05_p06_wang_li_ion.pdf` | 13 页；预跑 233 s；`degraded/review` |
| 真实长 PDF | `data/demo_samples/06_li_s_bht_curves.pdf` | 6 页；预跑 122 s；`degraded/review` |

绝对禁止把以下文件作为分析输入：

```text
data/demo_samples/07_vs4_raman_overlay.png
```

它是已绘制的结果图，不是原始谱图。只有把原始 JPG 当输入，才可展示 4/4 曲线与正确 `cm⁻¹` 单位。

### 1.3 浏览器与操作习惯

- 建议使用 1440×900；至少再用 1280×720 检查一次。
- 演示前人工确认：9 个 rail 入口可切换、主区与侧栏不重叠、滚动条仅在结果容器出现、输入框初始两行且随内容增长。
- 点击快捷卡后应只填充输入框，卡片继续保留，可以再次点击；发送后快捷目录应保留在 composer 区域。
- 同一用户串行提交；不要在短时间内同时点多个任务。默认限流为 120 requests/min，且 Job 轮询也计数。
- 若需预跑真实 PDF，提前 5–10 分钟启动，演示时只打开已生成 Workbench 与 Artifact。

### 1.4 当前不可自动签字的部分

本轮环境没有 Chromium/Chrome/Firefox、Playwright、Selenium 或 jsdom。以下项目必须由现场人员在目标浏览器手工确认：

- 真实截图、字体、间距、遮挡与滚动条；
- 文本框自动扩展与 176 px 上限；
- 快捷卡复点、composer 克隆与移动端/窄屏布局；
- 1440×900 与 1280×720 的视觉回归。

## 2. 推荐演示路线

### 2.1 15–20 分钟主路线

| 顺序 | 模块 | 内容 | 目的 |
|---:|---|---|---|
| 1 | MP 材料库 | `mp-149` 档案 | 展示在线权威材料数据与来源 |
| 2 | 对话 | LiFePO4 摩尔质量/元素组成 | 展示确定性成分工具 |
| 3 | XRD 模拟 | 本地 α-石英 12 峰 | 展示本地 CIF 衍射模拟 |
| 4 | 对话 | NaCl 观测峰候选物相 | 展示候选排序与人工确认边界 |
| 5 | 图谱分析 | `11_rietveld_template.jpg` | 展示 Rietveld 模板语义理解且不虚构 Rwp |
| 6 | 图谱分析 | `07_vs4_raman.jpg` | 展示 4 曲线、标签、单位与 Artifact |
| 7 | 曲线计算 | `08_calibrated_peak_curve.csv` | 展示坐标化数值分析 |
| 8 | 文献检索 | Rietveld 本地检索 | 展示 BM25/Dense/Reranker 的可追溯引用 |
| 9 | 批量文件 | 2 个受控文件 | 展示 Job、逐项状态与 Artifact |
| 10 | 研究工作台 | 成功 Job + 复核 Job | 展示 Event/Trace/Artifact/Review 闭环 |
| 11 | 工具实验室 | Guard、fail-closed、interface_only | 展示工程治理 |

### 2.2 可选加演

- 15 分钟内加演：`10_sno2_xrd.jpg`、`03_al2p_xps.jpg`、`04_si2p_xps.jpg` 复核边界。
- 技术深挖加演：8 并发安全工具与 429 限流说明。
- 独立 CLI：Memory 临时 SQLite 6 场景。
- 真实 PDF：只展示提前完成的 SP-01/SP-02 Workbench 和 ZIP，不现场等 2–4 分钟。

## 3. 主演示逐步操作

### Step 1：MP 材料库在线档案

操作：

1. 打开左侧 `MP 材料库`。
2. 在 discovery 入口查询精确 ID：`mp-149`。
3. 记录返回的材料名称、带隙、密度、数据来源与单位。

预期：

- HTTP 200、Job `succeeded`、envelope `ok`。
- 页面明确来自 Materials Project；它与本地 `summary.jsonl`、JARVIS、Starrydata2 不是同一数据域。

原理：

- 该入口调用 `discover_materials`，当服务配置了 `MATERIALS_PROJECT_API_KEY` 时走在线 MP API。
- 在线 API 查询证明“当前可查”，不能推导出离线可复现或本地训练可用。

兜底：

- MP 网络慢：不要重复提交，切到本地 XRD/曲线模块。
- 空条件查询：页面会返回明确的 envelope error `materials_project_query_required`，应解释为输入校验，不是服务崩溃。

### Step 2：LiFePO4 摩尔质量、元素组成与质量分数

操作：

1. 切回 `对话`。
2. 输入：“计算 LiFePO4 的摩尔质量、元素组成和质量分数。”

预期：

- 摩尔质量约 `157.755 g/mol`。
- 返回 Li、Fe、P、O 的元素组成和质量分数。
- 使用 `resolve_material` / 成分解析路径，不依赖语言模型猜数字。

原理：

- 化学式先由确定性解析器转换为元素计数，再按元素原子量计算组成。
- 所有数值都应保留单位 `g/mol` 或 `%`。

兜底：

- 如果系统再次出现跨轮上下文冲突，检查会话是否残留 SQL/旧化学式上下文；切新会话重试，不修改公式。

### Step 3：α-石英本地 XRD 模拟

操作：

1. 打开 `XRD 模拟`。
2. 输入 `SiO2`，显式选择或填写晶型 `alpha-quartz`，来源设为 `local`。

预期：

- HTTP 200、Job `succeeded`、envelope `ok`。
- 返回 12 个本地衍射峰及相来源。
- 若只填 `SiO2` 不指定晶型，系统应进入 `needs_review / phase_selection_required`，不能任意选相。

原理：

- 本地已验证 CIF 先提供结构和晶胞，再计算 Cu-Kα 衍射峰。
- “未指定晶型”是歧义输入，确定性系统必须停下来要求选择。

兜底：

- 若没有 `alpha-quartz` 选项，展示 Si diamond 并明确这是另一相，不能把两者混用。

### Step 4：NaCl 候选物相筛选

操作：

1. 在对话或 XRD 入口输入：

> 用观测峰 [31.7, 45.45, 56.47, 66.24, 75.3]° 筛选 NaCl 候选物相，并说明为什么不能直接宣布最终物相。

预期：

- 调用 `match_xrd_phases`。
- NaCl rock-salt 排名第一，观测峰覆盖 5/5，`score≈0.93`。
- 明确标注“候选物相（需人工确认）”，并进入 Review 或提示复核。

原理：

- 匹配基于本地已验证 CIF 理想峰位与观测峰覆盖，不是完整晶体学精修。
- 没有峰宽、应变、择优取向、仪器展宽、杂相和完整相库时，不能宣布最终物相。

兜底：

- 若候选分数不高，保留全部候选与覆盖字段，不要只盯第一名。

### Step 5：Rietveld 图模板解析

操作：

1. 打开 `图谱分析`。
2. 上传 `data/demo_samples/11_rietveld_template.jpg`。
3. 使用提示：“解析这张 Rietveld 图模板，识别 Sim、Exp、Difference、Bragg 反射标记、坐标空间与可靠性；不要臆造 Rwp 数值。”

预期：

- 约 4.1 秒，8 个 Artifact，`ok / verified / review_required=false`。
- 正确绑定 `Sim`、`Exp`、`Difference` 与 Bragg 刻度。
- 回答明确：图中没有原始精修输出，不能从渲染图计算 Rwp/GOF 或相含量。

原理：

- 这里的任务是“图中文字/曲线语义解析”，不是 Rietveld 精修。
- d-spacing 只能是附带波长假设的近似，必须保留假设。

兜底：

- 若 OCR 漏掉图例，使用回答中的 degraded 状态，不手工补成确定结果。

### Step 6：原始四曲线 Raman 图

操作：

1. 留在 `图谱分析`。
2. 上传 `data/demo_samples/07_vs4_raman.jpg`，不要上传 overlay PNG。
3. 使用提示：“分析这张 Raman 对比谱，识别曲线数量和图例绑定，并提取每条曲线的候选峰位。”

预期：

- 约 3.1 秒，10 个 Artifact，`ok / verified / review_required=false`。
- 输出 4 条曲线：Urchin-VS4、Sea grass-VS4、Octopus-VS4、Flower-VS4。
- 主峰显示 `992.524 cm⁻¹`，单位写法正确。
- 明确 y 轴未标定，不能报绝对强度、积分面积或定量含量。

原理：

- 输入是原始图像，横轴有可读 cm⁻¹ 刻度；输出是候选峰位和可复核曲线点集。
- 峰位归属仍需已知样品与文献，不由一张图唯一决定。

兜底：

- 如果只出现两条曲线，先核对是否误传 `07_vs4_raman_overlay.png`；这是已知二次输入边界，不是原始 JPG 的主路径失败。

### Step 7：SnO2 XRD 可选主样例

操作：

1. 上传 `data/demo_samples/10_sno2_xrd.jpg`。
2. 提示：“分析这张 XRD 图谱，提取曲线与候选峰位，并说明坐标标定和可靠性。”

预期：

- 约 5.1 秒，8 个 Artifact，`ok / verified`。
- 识别 3 条曲线：SnO2@TiO2/GNRs、SnO2@TiO2、SnO2。
- 输出候选 2θ 和 Bragg d 近似值，并提示需确认波长与物相卡片。

原理：

- x 轴有可读刻度，适合提取候选峰；y 轴无绝对强度刻度，不能做绝对强度或定量含量。

### Step 8：公开曲线 CSV 数值计算

操作：

1. 打开 `曲线计算`。
2. 选择/上传 `data/demo_samples/08_calibrated_peak_curve.csv`。
3. 依次演示 `summary`、`peaks`、`fwhm_main_peak`；可选 `y_at_x`。
4. 若工具实验室需要参数，示例：

```json
{
  "curve_file": "data/demo_samples/08_calibrated_peak_curve.csv",
  "task": "summary",
  "series_index": 0
}
```

预期：

- HTTP 200、Job `succeeded`、envelope `ok`。
- 保留真实 `x/y` 坐标、峰位、峰宽和单位。
- `y_at_x` 缺少 `x_query` 时应返回 `needs_review / insufficient_input`，不能猜值。

原理：

- 已标定 CSV 比从图片反推更可靠，适合展示确定性数值流程。
- FWHM 依赖峰模型和基线，必须解释方法。

注意：

- `eis_high_freq_intercept` 当前是最小实部阻抗 x 的简化计算，不要讲成完整 EIS 等效电路拟合。

### Step 9：本地文献检索

操作：

1. 打开 `文献检索`。
2. 查询：“XRD Rietveld Rwp”或“Rietveld 指标与来源”。
3. 打开至少一条结果，核对标题、来源、Chunk/片段与引用。

预期：

- 本轮探针返回 5 条本地结果，`hybrid_full`；BM25、Dense、RRF、BGE rerank 均可执行。
- OOD 查询应返回 0 条并 `needs_review`。

原理：

- 结果是本地语料快照上的 Controlled Reference，不是人工 Relevance Gold，也不代表领域全覆盖。

禁止说法：

- 不要说“检索准确率已验证”；
- 不要说“覆盖全部材料文献”；
- 不要演示 Card 17 的证据不足自由问答，该 Chat 路径当前会把缺失材料身份的问题包装成泛化稳定性分析。

### Step 10：批量文件

操作：

1. 打开 `批量文件`。
2. 选择本轮已实测的 2 个文件：`data/demo_samples/02_xrd_pattern.png` 与 `data/demo_samples/01_micrograph.png`。
3. 提交一次，等待 Job 完成，再展开每项状态与 Artifact。

预期：

- Job `succeeded`，逐项独立列出；本轮两项均因未标定/无比例尺等边界进入 `degraded`，批量 envelope 为 `degraded/review_required=true`。
- 总 Job 成功只表示所有子任务执行完毕，不表示科学结果全部可用。

原理：

- Batch 是多个隔离子任务的聚合，不应因为总 Job 完成就把每项都标为可用。

禁止：

- 不上传 21 文件 ZIP；当前前端声明 20、API 接受 21、前端再 `slice(0,20)`，存在静默截断 P1。
- 不进行同用户 4 路并发压测；容易触发 429。

### Step 11：研究工作台、Trace、Artifact、Review 与 SSE

操作：

1. 选择一个成功 Job，例如 `10_sno2_xrd.jpg` 或 `07_vs4_raman.jpg`。
2. 打开 `研究工作台`，查看 Job 状态、Events、Trace、Artifacts。
3. 下载 1 个 CSV/XLSX 与 overlay PNG；核对文件存在、大小合理、内容与任务一致。
4. 打开一个 `review_required=true` 的 Job，例如 `04_si2p_xps.jpg`，查看 Review 项。
5. 若现场解释 SSE：说明状态按 `queued → claimed → completed → status → result → done` 推送。

预期：

- 工作台 sections 有明确 total/returned/truncated；事件多时显示截断 warning，不假装完整。
- Trace 有 tool invocation、input/output hash。
- Artifact 下载成功；下载完整不等于业务结论正确，两者分别验收。
- Review 只记录判断，不改写原始提取文件。

原理：

- Job 记录任务生命周期；Trace 记录实际工具调用；Artifact 保存可下载产物；Review 保存人工审核。
- 它们互相引用但不互相替代。

边界：

- 本地无鉴权模式下，Trace 的 `role=local` 可能把 owner 置空，跨用户可读到脱敏调用元数据；不要拿本地 Trace 证明生产级多租户隔离。
- Job、Workbench、Artifact、Review 的跨用户 404/空列表已在审计中验证。

## 4. 工具实验室演示脚本

工具实验室适合展示“输入适用性、失败关闭、单位、证据与治理状态”。每项只需 10–30 秒。

### 4.1 BandGap 正常预测

工具：`predict_property`

参数：

```json
{"formula": "SiO2", "target": "band_gap"}
```

预期：

- envelope `ok`，`applicability_status=accepted`，`prediction_status=prediction_available`。
- 返回 `5.362 eV`、模型 ID/版本/权重 SHA、输入 fingerprint、feature schema。
- warning 明确包含 `composition_only_no_structure_features`、`historical_rf_baseline_only`、`independent_validation_absent`、`scientific_validity_not_established`。

讲解：

- 这是历史成分 RF 在 Guard 允许输入上的预测，不是 DFT 替代，也不是科学有效性认证。

### 4.2 不支持元素 fail-closed

参数：

```json
{"formula": "Ac2O3", "target": "band_gap"}
```

预期：

- `applicability_status=unsupported_input`，`reason_codes=[unsupported_elements_present]`。
- `model_call_permitted=false`、`model_invoked=false`、`model_inference_attempted=false`、`inference_call_count=0`。

讲解：

- 模型没有被调用，说明不是“先用默认值算完再警告”，而是入口拒绝。

### 4.3 稀有气体缺失特征

参数：

```json
{"formula": "HeNe", "target": "band_gap"}
```

预期：

- `applicability_status=missing_feature`，`reason_codes=[noble_gas_electronegativity_not_applicable]`。
- envelope `needs_review` 或 structured review；模型未调用。

讲解：

- He/Ne 电负性缺失不是数值 0；缺失不得静默替代为物理默认值。

### 4.4 显式价态校验

工具：`validate_charge`

参数：

```json
{
  "formula": "LiCoO2",
  "oxidation_states": {"Li": 1, "Co": 3, "O": -2}
}
```

预期：

- `ok`，总电荷 0。

讲解：

- 这是确定性电荷守恒检查；不要用有缺陷的 Card 03 自由问答代替。

### 4.5 配方契约校验

工具：`validate_recipe_record`

参数：

```json
{
  "record": {
    "formula": "LiFePO4",
    "components": [{"name": "Li2CO3", "amount": 1, "unit": "mol"}],
    "temperature_c": 700,
    "duration_min": 120
  }
}
```

预期：

- `valid=true`，保留 `source_span_missing`、`source_document_missing` warning。
- 只做 schema/单位/物理范围校验，不写 ELN。

### 4.6 DFT/MD 接口模板

`dft_interface` 参数：

```json
{"formula": "LiFePO4", "task": "bandgap", "functional": "PBE"}
```

`md_interface` 参数：

```json
{"formula": "LiFePO4", "ensemble": "NVT", "temperature_k": 300}
```

预期：

- 两者均返回 `interface_only`。

讲解：

- 只生成任务参数模板；本机没有执行 VASP/Quantum ESPRESSO/MD，不能展示为计算结果。

### 4.7 本地数据源治理边界

依次演示：

- `query_materials_data`
- `query_jarvis_material`
- `query_starrydata2_curves`

预期：

- 三者在当前 Studio/服务策略下返回受控 `error`/阻断，不是网络随机崩溃。

讲解：

- 许可、服务暴露与数据域隔离仍是门禁；JARVIS OptB88vdW 与现有 BandGap 标签不可直接混合。
- 不要把“工具存在”说成“数据已允许训练/生产使用”。

## 5. 复核边界演示

### 5.1 未标定显微图

在工具实验室调用 `analyze_image`：

```json
{"image_path": "@examples/sample_data/01_micrograph.png", "mode": "grain"}
```

预期：

- `degraded`，明确没有比例尺时只给像素域统计并进入复核。

讲解：

- 没有比例尺就不能给 μm 真实粒径。

### 5.2 XPS Si 2p 标签不完整

在 `图谱分析` 上传 `data/demo_samples/04_si2p_xps.jpg`。

预期：

- 约 4.1 秒，6 个 Artifact，`degraded / review_required=true`。
- 图例只绑定 1/2 条样品曲线，结果明确要求人工复核。

讲解：

- 这是正面治理样例：能提取不代表绑定完整，质量门正确阻止“verified”包装。

### 5.3 OOD 检索

工具实验室调用 `search_literature`：

```json
{"query": "火星量子纠缠陶瓷带隙", "top_k": 3}
```

预期：

- 0 条本地结果并 `needs_review`。

讲解：

- 工具层 OOD fail-closed 正常；目前不能把它上升为 Chat 层完全拒答，因为 Card 17/DV-028 仍存在前文所述缺陷。

## 6. 真实 PDF 的预跑演示

不要把 `05_p06_wang_li_ion.pdf` 或 `06_li_s_bht_curves.pdf` 放在现场实时主流程中等待。

推荐做法：

1. 演示前 10 分钟按 `STUDIO_DEMO_SAMPLE_PACK_RESULTS.json` 中的 job 复跑或预跑。
2. 演示时直接打开对应 Workbench。
3. 展示 `degraded / review_required=true`、Figure 数量、曲线图和 ZIP Artifact。
4. 下载 ZIP，展示 `paper.json`、`paper.md`、`figure_catalog.json`、`curves/`、`review_queue.json`；SP-01 另含 `recipe_draft.json`。

本轮可引用事实：

| 样例 | 源页数/输出页数 | 耗时 | Figure/曲线 | ZIP 内容 | 结论 |
|---|---|---:|---|---|---|
| SP-01 | 13 / 13 | 233.1 s | 7 / 3 图 40 曲线 | 77 entries | 真实长论文链路可运行，但慢且强制 review |
| SP-02 | 6 / 6 | 122.1 s | 5 / 3 图 15 曲线 | 64 entries | 同上 |

边界：

- SP-01/SP-02 都不是 XRD/Rietveld 论文，不能替代 Card 18/19 的受控 fixture。
- SP-01 的配方草稿只有 0 个前驱体与低置信 LiFePO4 候选，不能称为可执行配方。
- 论文样例来自 `data/demo_samples/SOURCES.md`，不要对外分发第三方论文文件。

## 7. Memory 可选演示

Studio 运行服务当前 `/v1/memory/status` 为 `disabled`，不能在 Studio UI 中声称 Memory 已上线。

只允许隔离 CLI 演示：

```bash
/root/autodl-tmp/local-llama/venv/bin/python scripts/demo_memory.py --json
```

预期：临时隔离 SQLite 下 6/6 场景通过，覆盖项目隔离、冲突保留与 supersede、无来源拒绝、撤销、来源合并、opt-in/review。

讲解边界：

- Memory 不是事实数据库，也不自动成为科研证据；
- 召回的记忆必须回到 Trace/Artifact/ELN/文献证据复核；
- 不得把隔离 SQLite 演示说成运行服务已启用。

## 8. 禁止现场演示清单

当前已知问题卡，不要作为正面能力演示：

- Card 03：显式价态被截成 Li。
- Card 04：SMACT 需求被 MP 路由截走。
- Card 05：fcc Cu primitive/conventional 数值与 verification 冲突。
- Card 14：未标定 XRD 仍输出角度/d-spacing。
- Card 17：证据不足未拒答。
- Card 18/19：缺 XRD/Rietveld 的 PDF 受控 fixture。
- Card 21：配方草稿质量弱且合成题出现 PHF。
- Card 22–25：BandGap Studio 路由被 MP 截走或失败。
- Card 29：配方校验误走文献检索。
- Card 20：能力真实存在，但 122–233 秒长耗时，不进现场点击流程。
- 任意 `*_overlay.png`：不要把系统生成的 overlay 当原始谱图再输入。
- 21 文件 ZIP：当前存在 20/21 静默截断契约问题。
- 同用户快速并发多任务：会触发 429。

工具实验室可以替代展示上述被禁卡片的核心确定性能力：

- 价态：`validate_charge`
- SMACT：`check_composition_feasibility`
- BandGap Guard：`predict_property(SiO2/Ac2O3/HeNe)`
- 配方校验：`validate_recipe_record`
- 曲线计算：`analyze_curve_file`
- OOD：`search_literature`

## 9. 故障与降级处理

### 9.1 HTTP 429

- 立即停止继续点击和刷新。
- 之前提交过的 Job 不要重复创建；去工作台查看原 Job。
- 等待限流窗口恢复后，一次只提交一个请求。
- 说明：默认 120 requests/min 包含非公开 Job 轮询。

### 9.2 长耗时或页面等待

- 不重复点击“发送”。
- 打开工作台或查询现有 Job 状态。
- 对分钟级 PDF，改用预跑 Job 或工具层小任务。

### 9.3 `degraded` / `review_required=true`

- 不要隐藏或覆盖状态。
- 说明触发原因、程序能检查和需要人工/专业计算确认的部分。
- 继续展示确定性字段、来源和可下载 Artifact。

### 9.4 MP 在线查询失败

- 切到本地 XRD、曲线或工具实验室。
- 不在演示现场修改 API Key、配置或网络环境。

### 9.5 Artifact 下载失败

- 同一个 Artifact 最多重试一次。
- 若仍失败，保留 Job ID/Artifact 元数据，不重新提交整项任务。
- 不用文件大小代替 SHA-256 完整性验证。

### 9.6 服务状态异常

- 先读取 `/ready`、`/version` 和工作台，不擅自重启或修改服务。
- 如果必须重启，应先记录故障时间、Job ID 和错误，再在获得授权后处理。

## 10. 现场验收记录表

现场人员可按此表签字，状态填写 `pass / degraded / not_run / blocked`。

| Check | 操作 | 预期 | 记录 |
|---|---|---|---|
| PF-01 | `/ready`、`/version` | ready，gpu passed，版本指纹已记录 | ☐ |
| UI-01 | 1440×900 首屏与 9 rail | 无横向溢出/遮挡，可切换 | ☐ |
| UI-02 | 1280×720 | 欢迎区、输入区和结果区可滚动 | ☐ |
| UI-03 | 输入框 | 默认两行，自动增高，不遮挡按钮 | ☐ |
| UI-04 | 快捷卡复点 | 卡片保留，可重复填充输入框 | ☐ |
| D-01 | MP `mp-149` | 200/ok，带来源与单位 | ☐ |
| D-02 | LiFePO4 摩尔质量 | 157.755 g/mol 与组成 | ☐ |
| D-03 | α-石英 XRD | 12 峰，来源明确 | ☐ |
| D-04 | NaCl 候选 | 候选排序 + 需人工确认 | ☐ |
| D-05 | Rietveld 图 | Sim/Exp/Difference/Bragg，拒绝虚造 Rwp | ☐ |
| D-06 | 原始 Raman JPG | 4/4 曲线，cm⁻¹ 正确 | ☐ |
| D-07 | 曲线 CSV | summary/peaks/FWHM 有值有单位 | ☐ |
| D-08 | 文献检索 | 引用、Chunk、Controlled 边界明确 | ☐ |
| D-09 | 2 文件 batch | 逐项状态，不以总成功覆盖 degraded | ☐ |
| W-01 | Workbench | Job/Event/Trace/Artifact 可定位 | ☐ |
| W-02 | Artifact | 可下载，内容与任务一致 | ☐ |
| W-03 | Review | 项可见，原结果不被静默改写 | ☐ |
| T-01 | `predict_property(SiO2)` | accepted，有指纹和 warning | ☐ |
| T-02 | `predict_property(Ac2O3)` | fail-closed，调用计数 0 | ☐ |
| T-03 | `predict_property(HeNe)` | missing_feature，未调用模型 | ☐ |
| T-04 | `validate_charge(LiCoO2)` | 总电荷 0 | ☐ |
| T-05 | `validate_recipe_record` | 契约校验，不写 ELN | ☐ |
| T-06 | DFT/MD interface | 明确 interface_only | ☐ |
| T-07 | 三个数据源工具 | 受控阻断，非随机崩溃 | ☐ |
| B-01 | Si 2p XPS | degraded/review | ☐ |
| B-02 | OOD 工具检索 | 0 条/needs_review | ☐ |
| M-01 | Memory 隔离 CLI | 6/6；注明 Studio disabled | ☐ |

## 11. 可复现审计命令

只读生成审计快照：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  docs/audit/studio_full_demo_audit_20261230T175200Z/build_studio_demo_audit.py
```

重新运行真实样例包会真实创建 7 个长任务，并耗时约 6 分钟，只能在预跑窗口执行，不应在正式现场演示时运行：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  docs/audit/studio_full_demo_audit_20261230T175200Z/run_demo_sample_pack_probes.py
```

校验目录完整性：

```bash
/root/autodl-tmp/local-llama/venv/bin/python -m json.tool \
  docs/audit/studio_full_demo_audit_20261230T175200Z/ARTIFACT_MANIFEST.json >/dev/null
```

最终口径必须是：**“主链路可运行、已按白名单完成条件演示；存在 5 个 P0 和若干明确边界，真实浏览器视觉回归尚未自动验证。”**
