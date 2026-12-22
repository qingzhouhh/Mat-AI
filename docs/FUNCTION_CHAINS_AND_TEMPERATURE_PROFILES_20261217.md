# 六大功能链路、lite 路径与分场景 temperature

更新日期：2026-12-17

本文回答三个问题：

1. `lite` 路径到底是什么，什么时候优先走，什么时候不走；
2. PDF 分析、图谱分析、XRD 模拟、文献检索、曲线计算、工具实验室分别从哪里进、经过什么、输出什么；
3. 不同场景的 LLM `temperature` 如何拆分，哪些功能根本不调用 LLM。

先记住一个总原则：**数值、峰位、坐标和检索结果来自确定性工具；LLM 负责规划、归纳和解释，不负责“猜”数值。**

## 1. 一张总表

| Studio 功能 | 用户输入 | 主工具 | 核心执行路径 | 主要输出 | 是否调用 LLM |
| --- | --- | --- | --- | --- | --- |
| PDF 分析 | PDF、问题、可选 Figure/页码/图型 | `process_paper`；兼容 `process_pdf_document_figures`、`process_pdf_chart_workflow` | PyMuPDF 解析 → Figure caption/panel → 曲线工具 → 配方草稿 → 打包 | `paper.json`、Figure/panel 原图、overlay、CSV/XLSX、评审队列、ZIP | 当前直连 PDF 工作流不调用；仅普通聊天证据合成时可能用 `pdf_answer` |
| 图谱分析 | JPG/PNG/TIFF、图型提示、是否知识扩展 | `detect_image_type`、`extract_curves`、`analyze_image` | 图型预判 → 确定性路由 → lite/Plottracer/trained 曲线提取 → OCR 标定 → 峰位与 QA | 图型、曲线、真实/像素坐标、峰位、置信度、overlay、CSV/XLSX/JSON | `deterministic` 不调用；要求知识扩展时用 `search_literature` + `image_knowledge` LLM |
| XRD 模拟 | 化学式、晶型、可选来源/材料 ID、最大 2θ | `predict_xrd_peaks` | 本地已审核 CIF 或显式 Materials Project → pymatgen `XRDCalculator(CuKa)` | 晶格参数、空间群、密度、峰位/d 值/HKL/multiplicity、SVG、CSV | 直接计算不调用；通用回答链路若解释该证据，使用 `xrd_simulation` |
| 文献检索 | 查询文本、`top_k` | `search_literature`；在线工具 `search_online_literature` | BM25 → 可选 Qwen dense → RRF → 可选 BGE rerank → 元数据补全 → 实体校验 | 命中片段、来源、score、元数据、实际检索路径、降级原因 | Studio 检索本身不调用；转到 Chat 综合回答时使用 `literature_answer` |
| 曲线计算 | CSV/JSON、计算任务和参数 | `analyze_curve_file` | 读取并识别坐标空间 → NumPy/SciPy 计算 → 统一分析契约 | 摘要、峰、FWHM、比率、EIS/GCD 等指标，单位/公式/警告 | 直接计算不调用；聊天解释时使用 `curve_calculation` |
| 工具实验室 | 选择已注册工具、填写 schema、上传文件 | `tool.run` → `LazyTool` → 指定 MCP 工具 | Registry 生成表单 → 上传 → 任务队列 → 进程内或 MCP HTTP 调用 → 统一 envelope | 工具原始结果、状态、耗时、置信度、review 标记、artifact | 直接执行不调用；把结果转回聊天解释时用 `tool_explanation` |

## 2. `lite` 路径到底是什么

### 2.1 定位

代码位置：

- 调度与质量门禁：`mcp_servers/matcurvs_tool.py`
- 图像算法：`matcurvs_patch/lite_engine.py`

`lite` 是本项目自研的轻量曲线提取引擎，使用 CPU、OpenCV、NumPy 和确定性颜色/骨架算法。它不依赖官方缺失的 YOLO/Mask2Former 权重，也不调用 VLM。

它解决的是官方 `MatCurvs` 只有代码、没有发布 checkpoint 的问题。对常见科研曲线图，它走一条更轻、更可控、可审计的路线：

```text
图片
→ 检测绘图区（图框线或坐标轴）
→ LAB-XY 颜色聚类
→ 连通域过滤（去掉图例线、文字、刻度）
→ 逐列骨架/填充谱中心线追踪
→ 曲线合并去重
→ 曲线数 K 门禁
→ 语义 OCR 识别图型、图例和坐标轴
→ x/y 轴标定
→ 峰位、曲线角色、可靠性与 QA
→ JSON / CSV / XLSX / overlay
```

### 2.2 它不是“所有图的默认路径”

`_should_prefer_lite_engine()` 必须同时满足以下条件，才把 `lite` 放在前面：

1. `config.json` 中 `matcurvs.use_lite_engine=true`；
2. 已经得到曲线数 `K >= 1`（显式 K、语义计数或合法缓存）；
3. 语义 OCR 可用；
4. 图型属于：

```text
ftir_transmittance
ftir_absorbance
xrd_pattern
raman_spectrum
xps_spectrum
xps_survey
xps_deconvolution
energy_curve
```

5. 底部至少有 2 个可读数字刻度；但“参考棒几何证据明确说明是 XRD”的裁剪图例外，可以在没有可读 2θ 刻度时走 lite，并诚实返回像素坐标。

未知图、复杂多 panel、轴刻度不清、图例结构异常等情况仍优先尝试更强的 Plottracer/trained 路径。因此 `lite` 是**有条件的快速首选和通用兜底**，不是无条件替代整个 MatCurvs。

### 2.3 完整选择与降级顺序

`extract_curves()` 当前顺序如下：

```text
1. 图片存在性检查
2. 语义预判：图型、图例、OCR 刻度
3. Rietveld 模板专项检测（命中则先走专项）
4. 曲线数 K 解析
5. 轨迹缓存查询
6. 若 _should_prefer_lite_engine=True：
     先走 lite；若成功且通过 K 门禁，立即返回
7. Plottracer 自动轴提取
8. trained-foreground 备用模型
9. lite 兜底
10. 若 OCR 预判明确不是 XRD，跳过 XRD 专用 OpenCV 兜底并要求复核
    若是 XRD/无法判断，才降级为 analyze_xrd_image 的像素域峰位
```

注意两个细节：

- lite 快路径失败后，不会直接结束，而是继续 Plottracer/trained 等更强路径；
- lite 输出也要过独立曲线数 K、非空点数和坐标标定质量门禁，不会“提取出来就信任”。

### 2.4 `ok` 与 `degraded` 怎么看

来源字段：

- `matcurvs_lite`：本地轻量确定性引擎；
- `plottracer` / `plottracer_local`：Plottracer 自动轴与追踪路径；
- `matcurvs_trained_foreground`：本地 trained foreground；
- `degraded:analyze_xrd_image`：最后的像素峰位兜底。

`degraded` 不等于“没有提取”，而是表示至少有重要质量项未达标，例如 x 轴标定不可靠、曲线完整度不够、曲线数与 K 不一致或标签绑定失败。`ok` 也只表示工具内部自检通过，不是统计意义上的准确率保证。

## 3. 六个入口共用的请求骨架

浏览器、CLI 或 Codex 调用进入 FastAPI 后，基本遵循同一类异步任务流程：

```text
上传/校验文件
→ POST 创建 job
→ SQLite 持久化
→ 按 resource_class 分发给 CPU/model/vision/GPU worker
→ 执行 handler 或 MaterialsAgent
→ 工具经 MCP Registry 懒加载
→ 标准化 ToolResultEnvelope
→ 保存 artifact
→ 前端用 SSE 订阅进度并接收最终结果
```

统一 envelope 的关键字段是：

```text
tool / status / outcome_class / result / source / caveat
error / confidence / review_required / fallback / attempts / duration_ms
```

`answer_mode` 的边界：

- `deterministic`：只做确定性路由和工具计算，不调用 LLM；
- `knowledge`：确定性工具结果之后，明确按需调用本地检索和 LLM 解释；
- `auto`：附件优先走确定性路由；纯文本知识问题可直达本地检索或通用知识回答。

## 4. PDF 分析链路

### 4.1 输入入口

支持三种入口：

1. Chat 上传单个 PDF：`POST /v1/uploads` → `POST /v1/chat`；
2. PDF 批量：`POST /v1/papers/batch`；
3. 工具实验室显式调用：`process_paper`、`process_pdf_document_figures` 或 `process_pdf_chart_workflow`。

常见参数：

- `pdf_path`：PDF 路径；
- `mode=auto|summary|figures|figure|recipe|full`；
- `figure_label` / `page`：只看指定 Figure 或页码；
- `requested_family`：例如只找 XRD；
- `max_figures`、`max_workers`、`panel_workers`；
- `extract_recipe`：是否生成配方/工艺草稿。

### 4.2 内部链路

统一论文工作流位于 `agent/paper_processor.py`，底层工具位于 `mcp_servers/document_tool.py`：

```text
PDF
→ 解析正文/页码/图片
   默认 PyMuPDF
   显式 Docling 失败时回退 PyMuPDF
   MinerU 仅在显式选择时使用
→ 提取元数据、摘要和关键句
→ find_pdf_figures：识别 Figure caption、绑定图像区域、渲染 figure
→ 切分 panel，过滤结构图/示意图，识别目标图族
→ 每个 panel 调 extract_curves 或对应图表分析
→ 生成曲线、峰位、坐标空间、overlay 和质量检查
→ 可选 extract_pdf_recipe：规则优先抽取前驱体、步骤、温度、时间
→ 汇总 review_queue 和 workflow summary
→ 写入 paper_bundle.zip
```

调用哪一个 PDF 工具由问题决定：

- 整篇总结/图表目录/配方/全流程：`process_paper`；
- 明确 Figure/页码：`process_pdf_chart_workflow`；
- 旧兼容整篇图批量接口：`process_pdf_document_figures`。

### 4.3 输出

主要文件位于该次任务的输出目录，常见包括：

- `paper.json`：规范化论文记录；
- `paper.md`：可读摘要；
- `document.json`：正文和页面结构；
- `figure_catalog.json`：Figure/panel 目录；
- `page_*_figure_*_render.png`、`panel_*.png`：Figure 与 panel 原图；
- `*_overlay.png`：曲线提取叠加图；
- `extraction.json`、`*.csv`、`*.xlsx`：曲线与峰位数据；
- `recipe_draft.json`：配方/工艺草稿，默认只作草稿、不自动写 ELN；
- `review_queue.json`：需人工复核项；
- `workflow_summary.json`、`paper_bundle.zip`：汇总和一键下载包。

### 4.4 降级与 LLM 边界

- Docling 不可用或失败：回退 PyMuPDF；
- 扫描 PDF 文本很少：在 review queue 标记需要 OCR，不偷偷把空摘要当成功；
- 找不到匹配图型：返回 `needs_selection` 并列出候选，不把其他图强改成目标图型；
- 某个 panel 坐标/曲线不可靠：该 panel 标 `degraded/review_required`，其他 panel 仍可保留；
- 配方默认是规则抽取草稿，必须审核；
- 当前直连 PDF 工作流的摘要和结果卡片是确定性的，不调用 LLM。若 PDF 证据经通用回答链路合成，使用 `temperature_profiles.pdf_answer`。

## 5. 图谱分析链路

### 5.1 输入入口

- Studio「图谱分析」页：上传图片后提交 `POST /v1/chat/batch`；
- Chat 附件图片：`POST /v1/uploads` → `POST /v1/chat`；
- 显式工具调用：`extract_curves`、`extract_curves_precision`、`analyze_image`、`analyze_xrd_image`。

输入可包含图型提示：XRD、Raman、XPS、Rietveld 模板、普通曲线或显微图。

### 5.2 内部链路

```text
图片
→ detect_image_type
→ 比较“用户显式图型”和“视觉检测图型”
   ├─ 明显冲突：停止曲线/峰位输出，返回 needs_review
   ├─ 曲线/谱图：extract_curves
   └─ 显微图：analyze_image
→ extract_curves 内部执行第 2 节所述 lite/Plottracer/trained/OpenCV 链
→ 轴标定：semantic OCR / RapidOCR / PaddleOCR
→ 图型、曲线角色、图例绑定（样品谱/基线/分峰/拟合包络）
→ 峰检测、D/G、XPS 峰位、Rietveld 模板轨迹等专业后处理
→ 曲线完整性和可靠性检查
→ chart_analyzer 生成页面图表卡片
```

### 5.3 输出

工具 envelope 中包括：

- `n_curves`、每条曲线的 `pixel_points` / `real_points`；
- `coordinate_space`：`real`、`x_real_y_pixel`、`pixel` 或 normalized；
- `calibration` 与 x/y 轴标定质量；
- `semantic_context`：图型、标签、OCR 刻度、技术证据；
- `peak_analysis`：峰位、相对强度、d 间距、D/G 等；
- `status`、`review_required`、`degradation_reasons`；
- `curve_overlay.png`、`extraction.json`、逐曲线 CSV/XLSX。

页面先展示可视化指标和图/下载，再显示简短文字。

### 5.4 按需知识扩展

默认“分析这个图”只返回确定性结果，不调用 LLM。用户明确说“解释原理/为什么/物理意义/结合知识库扩展”时：

```text
deterministic image evidence
→ formula + figure type 构造检索查询
→ search_literature
→ LLM 只解释确定性结果，不能改数值
→ 使用 image_knowledge temperature
→ verifier 检查是否存在无来源数值
```

## 6. XRD 模拟链路

### 6.1 入口与输入

Studio「XRD 模拟」页：

```text
POST /v1/tools/run
tool_name = predict_xrd_peaks
arguments = {
  formula, phase, source, material_id?, a?, max_two_theta?
}
```

本地 CIF 是默认来源；Materials Project 必须在请求中显式给出 `source=materials_project` 和 `material_id`，并且配置 API key。

### 6.2 内部链路

```text
formula
→ 化学式规范化
→ 本地已审核物相目录精确匹配
   ├─ 无匹配：返回不支持，不凭化学式编晶胞
   ├─ 多个晶型且未指定：返回候选，要求选 phase
   └─ 唯一/指定晶型：读取 CIF，校验路径和 SHA-256
→ 可选修改晶格 a
→ pymatgen SpacegroupAnalyzer
→ pymatgen XRDCalculator(wavelength="CuKa")
→ 计算 10° 到 max_two_theta
→ 整理峰位、d 间距、相对强度、HKL、multiplicity
→ 返回晶格、体积、密度、空间群和 provenance
```

`Materials Project` 是可选外部源，默认不联网；本地离线路线不需要购买 API。

### 6.3 输出与边界

输出可直接生成前端 SVG 峰图、参数卡、峰表并下载 CSV。它是理想运动学 XRD：

- 不代表实验峰宽、仪器展宽、织构、择优取向或非晶背景；
- 不能代替 Rietveld 定量；
- 峰强是默认模型下的相对强度，不是实验绝对强度。

直接 XRD 计算是确定性的，不调用 LLM，也不受 temperature 影响。通用聊天若基于该工具证据生成文字解释，使用 `xrd_simulation=0.05`。

## 7. 文献检索链路

### 7.1 输入入口

- Studio「文献检索」页 → `POST /v1/tools/run` → `search_literature`；
- Chat 知识问题 → 自动或经规划器调用 `search_literature`；
- 在线检索：工具实验室显式调用 `search_online_literature`。

主要参数：`query`、`top_k`。

### 7.2 内部链路

```text
query
→ 读取本地 index.json
→ BM25 粗召回（始终存在）
→ 若模型和显存允许：
   Qwen3-Embedding dense 召回
   → RRF 融合
   → BGE reranker 精排
→ 元数据补全（标题、作者、年份、DOI、页码、来源文件）
→ 实体提取与 grounding
   人物/团队/机构/化学式/材料/标签必须真实出现在证据中
→ 返回 results + meta
```

`meta` 必须如实报告本次实际路径，例如：

```text
retrieval_mode = hybrid_full | hybrid_dense_only | bm25_rerank | bm25_only
dense_available / reranker / cache_hit / degradation_reasons
```

### 7.3 降级

以下任一情况会明确回退 BM25 并返回原因：

- CUDA 不可用或显存不足；
- dense 索引或 embedding 模型缺失；
- reranker 模型缺失；
- 加载时 OOM。

不会把 BM25 结果伪装成 hybrid。

### 7.4 Chat 回答与温度

```text
search_literature 返回可用证据
→ 只基于证据回答：literature_answer = 0.15

实体不在本地语料 / 空结果
→ Qwen 通用知识回答：general_knowledge = 0.35
→ 必须标注“未经本地文献或在线数据库核验”，不得伪造本地引用

“某某课题组做什么”这类人物/团队概览
→ 不查本地论文库，直接通用知识回答：general_knowledge = 0.35
```

在线检索不是 Chat 默认路径；只有工具实验室或明确请求才联网。

## 8. 曲线计算链路

### 8.1 入口与输入

Studio「曲线计算」页上传 CSV/JSON，然后调用：

```text
POST /v1/tools/run
tool_name = analyze_curve_file
arguments = {curve_file, task, series_index, curve_label?, ...任务参数}
```

### 8.2 支持的任务

当前核心任务包括：

- `summary`：点数、范围、积分/平均值等摘要；
- `y_at_x`、`argmax_in_range`、`y_amplitude`；
- `peaks`、`fit_peaks`、`fwhm_main_peak`、`peak_ratio`；
- `raman_top3_peaks`、`raman_id_ig_ratio`；
- `stacked_intensity_offset`；
- `scherrer_size`；
- `eis_high_freq_intercept`、`eis_metrics`；
- `gcd_metrics`；
- `xps_peaks`。

实现依赖 NumPy/SciPy，位于 `mcp_servers/materials_calc.py`；统一分析契约位于 `agent/materials_metrics.py`。

### 8.3 内部链路

```text
CSV / MatCurvs·Plottracer JSON
→ 识别列结构与 series_index / curve_label
→ 读取 coordinate_space
→ 校验单位、取值范围和物理前提
→ 对像素域 y 做方向修正（峰检测时通常反转像素 y）
→ NumPy/SciPy 计算
→ 输出 metrics、formula、assumptions、warnings、review_required
```

物理计算有硬前提：例如 Scherrer、真实峰位、d 间距、EIS 参数需要真实坐标；像素/归一化坐标只能做形状和相对趋势，越界请求会拒绝或明确警告。

直接计算不调用 LLM。聊天中让模型解释计算结果时使用 `curve_calculation=0.05`。

## 9. 工具实验室链路

### 9.1 注册表

入口：`GET /v1/mcp/registry`。

当前注册表：`deploy/mcp_registry.json`，共 7 个 MCP Server、41 个工具：

| Server | 工具数 | 代表工具 |
| --- | ---: | --- |
| `materials-literature` | 2 | `search_literature`、`search_online_literature` |
| `materials-property` | 3 | `predict_property`、`discover_materials`、`compare_materials` |
| `materials-structure` | 3 | `parse_composition`、`resolve_material`、`check_composition_feasibility` |
| `materials-calc` | 13 | `predict_xrd_peaks`、`analyze_curve_file`、`analyze_image` |
| `materials-document` | 10 | `process_paper`、`process_pdf_chart_workflow` |
| `matcurvs` | 6 | `extract_curves`、`classify_chart_panel` |
| `materials-eln` | 4 | `record_experiment`、`record_approval` |

Materials Project REST v2 是 `materials-property:8107` 内部的数据 Provider，
不再作为独立 MCP Server 或 8110 端口对外暴露。

Registry 会附加实时 MCP input schema 和工具策略。

### 9.2 执行链路

```text
GET /v1/mcp/registry
→ 页面动态生成参数表单
→ 文件字段先上传到 /v1/uploads
→ POST /v1/tools/run
→ worker 的 _tool_run
→ load_callable_tools()
→ LazyTool
   ├─ inprocess：进程内懒加载并调用
   ├─ mcp_http：经 Streamable HTTP 调常驻 MCP server
   └─ auto：先尝试 HTTP，满足安全条件时回退进程内
→ wrap_tool_callable 统一 envelope
→ 返回 JSON，必要时注册 artifact
```

### 9.3 通信、重试和解耦

- `LazyTool` 只在真正调用时导入模块，避免启动即加载所有重依赖；
- `MATERIAL_AGENT_TOOL_TRANSPORT` 控制 `inprocess` / `mcp_http` / `auto`；
- 写工具、非只读工具和共享服务不满足条件时，HTTP 失败不会偷偷改走本地，防止副作用执行两次；
- 重试按 Registry policy 执行；只读模型类工具最多 2 次，普通只读计算通常 1 次；写工具只有显式 `idempotent=true` 才允许重试；
- 每次尝试都记录 attempt、耗时、状态、error class、fallback 和输入/输出哈希；
- 工具之间通过 Registry 和统一 envelope 解耦，不互相直接 import 对方的内部实现。

工具实验室直接执行时不调用 LLM，因此没有 temperature。把结果转回 Chat 做文字解释时，走 `tool_explanation=0.20`。

## 10. 分场景 temperature

### 10.1 配置

`config.json` 已配置：

```json
{
  "agent": {
    "temperature": 0.2,
    "temperature_profiles": {
      "planner": 0.1,
      "pdf_answer": 0.1,
      "chart_answer": 0.1,
      "xrd_simulation": 0.05,
      "literature_answer": 0.15,
      "curve_calculation": 0.05,
      "image_knowledge": 0.2,
      "tool_explanation": 0.2,
      "general_knowledge": 0.35,
      "open_chat": 0.4
    }
  }
}
```

### 10.2 各阶段说明

| Profile | 默认值 | 使用位置 | 取值理由 |
| --- | ---: | --- | --- |
| `planner` | 0.10 | `MaterialsAgent._plan()` 的 JSON 工具规划 | 尽量稳定，减少重复调用和参数漂移 |
| `pdf_answer` | 0.10 | PDF 证据进入通用回答合成 | 紧贴摘要、Figure 和工具结果，避免改写事实 |
| `chart_answer` | 0.10 | 图谱证据进入通用回答合成 | 数值多，优先稳定复述 |
| `xrd_simulation` | 0.05 | XRD 计算证据的文字解释 | 结构参数和峰位必须严格一致 |
| `literature_answer` | 0.15 | 有本地检索证据的综合回答 | 允许自然表达，但必须受引用约束 |
| `curve_calculation` | 0.05 | 曲线计算结果的文字解释 | 单位和公式不能漂移 |
| `image_knowledge` | 0.20 | 图谱确定性结果后的按需知识扩展 | 数值锁定，允许解释性连接 |
| `tool_explanation` | 0.20 | 工具实验室结果转回 Chat 解释 | 通用但有工具事实约束 |
| `general_knowledge` | 0.35 | 实体缺口回退、人物/课题组通用问答 | 降低过度保守，又不至于明显发散 |
| `open_chat` | 0.40 | 无任何证据的普通开放聊天 | 提供更自然的对话表达 |

### 10.3 实现规则

代码位于 `agent/core.py`：

- `_resolve_temperature_profiles()`：合并默认配置和用户覆盖；
- `_temperature_for(stage)`：按阶段取温度；
- `_temperature_profile_for_answer()`：按证据中的工具名选择回答阶段；
- `_plan()` 固定使用 `planner`；
- 通用知识直答使用 `general_knowledge`；
- 图谱知识扩展使用 `image_knowledge`。

兼容规则：

1. 如果完全没配 `temperature_profiles`，所有 LLM 调用回退旧 `agent.temperature`；
2. 如果配置了 `temperature_profiles`，先加载默认表，再用用户配置覆盖；
3. 非数值、布尔值或不在 `0.0–2.0` 的值会被忽略，继续使用默认值；
4. 修改 `config.json` 后需要重启 API/worker，运行中的进程不会自动重新读取；
5. `GET /version` 会返回当前配置的 `temperature_fallback` 和 `temperature_profiles`，便于排查。

### 10.4 哪些功能不受 temperature 影响

以下都是确定性执行，不需要靠 temperature 调参：

- PDF 正文、Figure、panel、OCR、曲线与文件解析；
- 图谱检测、曲线追踪、坐标标定、峰位、overlay 和 QA；
- XRD 晶相匹配与 pymatgen 衍射计算；
- BM25/dense/RRF/rerank 检索和实体 grounding；
- `analyze_curve_file` 的 NumPy/SciPy 计算；
- 工具实验室的直接 MCP 调用。

因此，提高 temperature 不会改变这些功能的峰位或计算值，只会影响后续 LLM 怎么组织语言。

## 11. 关键代码索引

| 主题 | 文件 |
| --- | --- |
| Agent 主路由、ReAct 与分场景温度 | `agent/core.py` |
| LLM Provider 边界 | `agent/llm_provider.py`、`agent/ollama.py` |
| MatCurvs 调度与 lite 优先级 | `mcp_servers/matcurvs_tool.py` |
| lite 图像算法 | `matcurvs_patch/lite_engine.py` |
| 图谱 OpenCV/专业后处理 | `mcp_servers/materials_calc.py` |
| PDF 与论文工作流 | `agent/paper_processor.py`、`mcp_servers/document_tool.py` |
| XRD 物相库 | `agent/xrd_phase_db.py`、`data/structures/phase_catalog.json` |
| 文献检索 | `mcp_servers/literature.py` |
| 曲线分析契约 | `agent/materials_metrics.py` |
| MCP Registry 与 LazyTool | `agent/tool_registry.py`、`deploy/mcp_registry.json` |
| 工具 envelope、超时与重试策略 | `agent/tool_contracts.py` |
| 异步任务与工具执行 | `agent/api.py`、`agent/worker.py` |
| Studio 六个入口 | `web/studio.html` |

