# MCP 工具实现、数据与依赖总览

盘点日期：2026-12-31

本页按当前代码和 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 列出 **7 个 MCP Server、44 个工具** 的功能逻辑、数据来源、模型与开源组件。参数、超时、重试和只读属性仍以注册表为准；工具用途和科学边界另见 [MCP 工具清单](AGENT_TOOL_REGISTRY.md)。

本页是工程实现清单，不代表训练授权、生产发布批准或第三方资产许可已经审核。某些模型、checkpoint、OCR 服务或隔离 PDF 后端属于部署资产，仓库不携带；实际是否可用应以 `GET /v1/mcp/registry`、readiness 和模型校验结果为准。

## 1. DFT 当前状态

当前 **不支持真实 DFT 计算**。`dft_interface` 只返回 `status=interface_only` 的任务参数模板，不会调用 VASP、Quantum ESPRESSO 或其他 DFT 求解器，也不会产生能带、带隙、态密度或结构弛豫结果。

| 项目 | 当前状态 |
| --- | --- |
| `dft_interface` | 仅生成泛函、任务类型、截断能、k 点等参数模板 |
| Quantum ESPRESSO | 开源候选，当前未接入，不会执行 `pw.x` |
| VASP | 商业授权候选，当前未接入，不会执行 VASP |
| pymatgen / ASE | 结构、组成和输入输出辅助库，不是 DFT 求解器 |
| 物理结果 | 当前不计算带隙、能带、DOS、能量或弛豫结果 |
| `md_interface` | 与 DFT 接口相同，只返回 MD 参数模板，不执行长时间 MD |

如后续建设真实 DFT 能力，应作为独立计算后端增加：固定版本、伪势/基组、泛函、收敛阈值、HPC 调度、任务状态、输入输出校验和许可审查。当前阶段不能把参数模板当作计算结果。

## 2. 七个 MCP Server

| Server | 代码模块 | 工具数 | 主要职责 |
| --- | --- | ---: | --- |
| `materials-literature` | `mcp_servers.literature` | 2 | 本地文献检索、在线开放文献检索 |
| `materials-property` | `mcp_servers.property`、`mcp_servers.materials_data_tools` | 6 | BandGap 模型、在线 MP、本地 MP/JARVIS/Starrydata2 |
| `materials-structure` | `mcp_servers.structure` | 3 | 化学式解析、物相候选、SMACT 化学可行性筛查 |
| `materials-calc` | `mcp_servers.materials_calc` | 13 | 结构、单位、电荷、XRD、图像、曲线和计算接口 |
| `materials-document` | `mcp_servers.document_tool` | 10 | PDF 解析、检索、Figure 定位、曲线与论文工作流 |
| `matcurvs` | `mcp_servers.matcurvs_tool` | 6 | 面板分类、曲线计数、曲线提取与坐标标定 |
| `materials-eln` | `mcp_servers.eln` | 4 | SQLite 实验记录、查询与人工审批 |

## 3. 执行方式说明

| 执行类型 | 含义 |
| --- | --- |
| 确定性计算 | 由公式、规则、数值库或图像算法产生结果，不依赖 LLM 生成 |
| 数据查询 | 查询在线或本地结构化数据，必须保留来源、单位、版本和缺失值 |
| 模型推理 | 调用本地 RF、视觉模型或高精度曲线模型；推理成功不等于科学验证通过 |
| 工作流编排 | 组合 PDF、视觉、曲线、OCR 和排版步骤，向下游传递状态与 artifact |
| 接口模板 | 只生成参数或任务说明，不执行真实物理计算 |
| ELN 读写 | 访问 SQLite ELN；写操作需要幂等键、目标确认和人工审批边界 |

## 4. 44 个工具完整总表

| # | Server | 工具 | 功能与核心逻辑 | 数据源、模型与开源组件 | 执行类型 |
| ---: | --- | --- | --- | --- | --- |
| 1 | `materials-literature` | `search_literature` | 检索本地静态文献索引；BM25 为基线，支持可选 dense 召回、RRF 融合和 reranker；组件不可用时显式降级 | **数据：**本地文献索引快照。**算法/库：**纯 Python BM25。**模型：**可选 `Qwen3-Embedding-0.6B`、`BAAI/bge-reranker-v2-m3`；不使用生成式 LLM | 数据查询 / 模型推理 |
| 2 | `materials-literature` | `search_online_literature` | 并行检索开放文献源，按来源隔离，按 DOI 或标题去重并保留检索边界 | **数据：**OpenAlex、Crossref、arXiv、Europe PMC REST API。**库：**Python HTTP/XML/JSON。**模型：**无 | 数据查询 |
| 3 | `materials-property` | `predict_property` | `target=band_gap` 时执行输入 Guard、适用性检查、权重指纹校验与模型调用；不支持输入 fail-closed；其他 target 保留历史兼容分支，不继承 BandGap Guard 承诺 | **模型：**本地历史 Random Forest `band_gap_rf.pkl` 及元数据。**特征/库：**项目 11 维成分特征、scikit-learn。**数据：**化学式输入；不做结构感知 | 模型推理 |
| 4 | `materials-property` | `discover_materials` | 按 `mp-id` 或化学式读取材料，或按元素、带隙、能量高于凸包等条件筛选并排序 | **数据：**在线 Materials Project REST v2。**库：**`requests`。**配置：**`MATERIALS_PROJECT_API_KEY`。**模型：**无；不走本地 `summary.jsonl` | 数据查询 |
| 5 | `materials-property` | `compare_materials` | 将 2–10 个材料整理成确定性性质矩阵，比较数值、布尔值、单位和缺失项 | **数据：**在线 Materials Project REST v2。**库：**项目实现与 `requests`。**模型：**无 | 数据查询 |
| 6 | `materials-property` | `query_materials_data` | 统一查询本地已注册的 MP、JARVIS、Starrydata2 元数据、性质和晶体结构；支持 production fail-closed | **数据：**本地 MP `summary.jsonl`、JARVIS 归档、Starrydata2 文件。**服务/库：**`materials_data_service`、SQLite 索引。**模型：**无 | 数据查询 |
| 7 | `materials-property` | `query_jarvis_material` | 按 `JVASP-*` 或精确化学式查询本地 JARVIS JDFT-3D 元数据和选定性质，保留版本、缺失值和方法字段 | **数据：**本地 JARVIS JDFT-3D 数据。**库：**项目查询服务与本地索引。**模型：**无。`ehull` 单位语义仍为待审核 | 数据查询 |
| 8 | `materials-property` | `query_starrydata2_curves` | 按材料、样品、论文 SID 或 DOI 查询实验曲线及论文/样品关联，返回原始 x/y、单位和质量告警 | **数据：**本地 Starrydata2 BatteryMaterials `CSV.gz`。**库：**项目查询服务。**模型：**无；不做拟合、换算或标量抽取 | 数据查询 |
| 9 | `materials-structure` | `parse_composition` | 解析化学式为元素、原子数、原子分数、质量分数和摩尔质量；不判断物相或稳定性 | **库：**项目纯 Python 解析器和内置原子量表。**数据/模型：**无外部数据库或模型 | 确定性计算 |
| 10 | `materials-structure` | `resolve_material` | 将受控别名或化学式解析为规范组成，并分别返回本地已验证物相线索和文献命中线索 | **库：**项目别名/化学式解析器、本地 BM25。**数据：**本地已审核 CIF 物相目录、本地文献索引。**模型：**无 | 确定性计算 / 数据查询 |
| 11 | `materials-structure` | `check_composition_feasibility` | 按电荷中性和可能氧化态组合做化学可行性筛查，支持多套氧化态规则集 | **开源库：**SMACT `smact_filter`/`smact_validity`、pymatgen `Composition`。**数据：**内置氧化态集合。**模型：**无。结果不是热力学稳定性或可合成性证明 | 确定性计算 |
| 12 | `materials-calc` | `analyze_structure` | 计算化学组成的元素、原子分数、质量分数和摩尔质量 | **开源库：**pymatgen `Composition`。**数据/模型：**无 | 确定性计算 |
| 13 | `materials-calc` | `validate_units` | 校验物理量纲是否匹配，并按需转换到目标单位 | **开源库：**Pint。**数据/模型：**无 | 确定性计算 |
| 14 | `materials-calc` | `validate_charge` | 根据用户显式给出的元素氧化态计算净电荷并检查中性，不自行补全未知价态 | **库：**项目规则逻辑、pymatgen 组成解析。**数据/模型：**无 | 确定性计算 |
| 15 | `materials-calc` | `validate_recipe_record` | 在写入 ELN 前校验化学式、组分、分数、温度、时长和步骤结构等契约 | **库：**项目规则、pymatgen。**数据/模型：**无；只校验，不写 ELN | 确定性计算 |
| 16 | `materials-calc` | `build_crystal` | 构建 fcc、bcc、sc、hcp、diamond 等常见单元素晶体并返回晶胞参数和原子位置 | **开源库：**ASE `ase.build.bulk`。**数据/模型：**无；不是任意 CIF/POSCAR 解析器 | 确定性计算 |
| 17 | `materials-calc` | `predict_xrd_peaks` | 根据本地已审核 CIF 计算 Cu Kα 理想 XRD 峰位和相对强度；显式选择 MP 时才读取在线结构 | **开源库：**pymatgen `XRDCalculator`、`Structure`、`SpacegroupAnalyzer`。**数据：**本地 XRD 物相目录；可选在线 MP。**模型：**无 | 确定性计算 / 数据查询 |
| 18 | `materials-calc` | `match_xrd_phases` | 将观测 2θ 峰与本地已验证 CIF 的理想峰按容差、残余误差和相对强度排序，返回候选解释 | **库/数据：**本地 CIF 物相库、pymatgen XRD。**模型：**无；默认不联网；只做候选排序，不做最终物相鉴定 | 确定性计算 / 数据查询 |
| 19 | `materials-calc` | `analyze_image` | 对 SEM 等显微图做颗粒、晶粒或纤维的像素域统计；比例尺可靠时再换算物理尺寸 | **开源库：**OpenCV、scikit-image、项目 `micrograph_fibers.py`；比例尺可复用 PaddleOCR。**数据/模型：**无训练模型 | 确定性计算 |
| 20 | `materials-calc` | `detect_image_type` | 根据前景比例、行列方差、线条和边框等特征判断图片更像显微图、曲线图还是谱图 | **开源库：**OpenCV。**数据/模型：**无训练模型；使用确定性启发式 | 确定性计算 |
| 21 | `materials-calc` | `analyze_xrd_image` | 从 XRD 图片中按列灰度极小值、平滑、局部极大值和 NMS 提取大致像素峰位 | **开源库：**OpenCV、NumPy。**数据/模型：**无；不做 2θ 标定 | 确定性计算 |
| 22 | `materials-calc` | `dft_interface` | 生成 DFT/VASP 风格任务参数模板，包括泛函、任务类型、截断能和 k 点等 | **状态：**`interface_only`。**后端：**未接入 VASP 或 Quantum ESPRESSO。**辅助库：**无实际执行调用 | 接口模板 |
| 23 | `materials-calc` | `md_interface` | 生成体系、系综、温度和势函数等 MD 参数模板 | **状态：**`interface_only`。**候选：**ASE MolecularDynamics/EMT、旧 XMD。**当前：**不执行 MD | 接口模板 |
| 24 | `materials-calc` | `analyze_curve_file` | 对已数字化 CSV/JSON 曲线执行插值、寻峰、峰比、FWHM、Raman、Scherrer、EIS、GCD、XPS 分峰等确定性计算 | **开源库：**NumPy、SciPy `find_peaks`/`curve_fit`、项目 `materials_metrics`。**数据/模型：**无；像素曲线仅限形状和相对趋势 | 确定性计算 |
| 25 | `materials-document` | `extract_pdf_document` | 提取 PDF 逐页文本、内嵌图片、图注和页码来源，生成后续文档 JSON | **开源库：**PyMuPDF。**数据/模型：**无 | 确定性计算 |
| 26 | `materials-document` | `extract_pdf_recipe` | 从实验部分按规则抽取前驱体、配比、温度、时长和步骤，生成 ELN 草稿预览 | **开源库：**PyMuPDF、pymatgen；**项目：**`recipe_extractor.py` 规则。**模型：**无 LLM；不自动写 ELN | 确定性计算 |
| 27 | `materials-document` | `extract_pdf_document_mineru` | 调用隔离 MinerU 环境进行版面感知 PDF 解析，保留标题、段落、图片和页码结构 | **开源组件：**MinerU，独立 `.venv-mineru` 子进程。**模型/数据：**部署时按 MinerU 版本准备；不可用时显式失败 | 模型推理 / 工作流编排 |
| 28 | `materials-document` | `extract_pdf_document_docling` | 调用隔离 Docling 环境，以 native 模式提取正文、页面来源和图片 | **开源组件：**Docling，独立 `.venv-docling`；当前参数为 `--pipeline native --no-ocr`。**模型：**当前实现不启用 Docling layout 模型 | 确定性计算 / 工作流编排 |
| 29 | `materials-document` | `search_pdf_document` | 在已解析 PDF 的页面/段落文本上做关键词 BM25 检索并返回页码位置 | **算法/库：**项目纯 Python BM25。**数据：**输入文档 JSON。**模型：**无 | 确定性计算 / 数据查询 |
| 30 | `materials-document` | `find_pdf_figures` | 根据 Figure/Table 图注定位页面图像或矢量区域，绑定来源并拆分面板候选 | **开源库：**PyMuPDF、OpenCV。**规则：**文本、坐标、裁剪和面板几何启发式。**模型：**当前备用实现不依赖官方子图 checkpoint | 工作流编排 |
| 31 | `materials-document` | `extract_pdf_figure_curves` | 对指定 Figure 拆分面板、判断图型、统计曲线并调用曲线提取与坐标恢复 | **组件：**MatCurvs、OpenCV、Plottracer、OCR、Qwen2.5-VL/Qwen3-VL。**数据：**PDF 图像与版面。 | 工作流编排 |
| 32 | `materials-document` | `process_pdf_chart_workflow` | 根据问题定位相关 Figure，串行执行面板、曲线、坐标标定和质量检查 | **组件：**PDF 解析、Figure 检索、MatCurvs 曲线链路、OCR、OpenCV、本地视觉模型 | 工作流编排 |
| 33 | `materials-document` | `process_pdf_document_figures` | 批量扫描论文中带图注的折线图，逐图执行分类、曲线提取和坐标恢复 | **组件：**同上；逐项保存状态，部分失败保留 `partial`，不补成完整 | 工作流编排 |
| 34 | `materials-document` | `process_paper` | 对论文统一执行概览、关键结论、Figure 目录、可选曲线、配方草稿和 artifact 打包 | **项目：**`paper_processor.py`。**下游：**PyMuPDF、MinerU 或 Docling、MatCurvs、OCR、本地视觉模型；能力取决于实际可用通道 | 工作流编排 |
| 35 | `matcurvs` | `extract_curves` | 执行图型路由、曲线计数、Lite/Plottracer/foreground 候选提取、坐标标定、峰位与质量分级，输出 JSON/CSV/XLSX/overlay | **库/组件：**MatCurvs Lite、OpenCV、Plottracer、RapidOCR、PaddleOCR PP-OCRv5、Axis/Legend YOLO。**模型：**可选 Qwen2.5-VL/Qwen3-VL、foreground checkpoint；当前默认 `use_evidence_ranker=false`，使用确定性 evidence fusion | 模型推理 / 工作流编排 |
| 36 | `matcurvs` | `extract_curves_precision` | 以悬挂滞后和 embedding 聚类提取指定 K 条高精度候选曲线，作为普通链路的保守对照 | **开源库：**PyTorch、OpenCV、scikit-learn KMeans。**项目模型：**`l1_instance_embedding_v2_6e/embedding_best.pt`，权重需单独准备 | 模型推理 |
| 37 | `matcurvs` | `count_chart_curves` | 用单个本地视觉模型判断曲线数量；模型失败时降级到 OpenCV 计数 | **开源库：**Transformers、PyTorch、`qwen_vl_utils`。**模型：**默认 `Qwen3-VL-4B-Instruct`，支持 `Qwen2.5-VL-7B-Instruct`；**降级：**OpenCV | 模型推理 |
| 38 | `matcurvs` | `count_chart_curves_consensus` | 主模型和复核模型分别计数，再用确定性 CV 信号仲裁并暴露模型分歧 | **模型：**`Qwen2.5-VL-7B-Instruct` + `Qwen3-VL-4B-Instruct`。**组件：**项目 `curve_count_cv.py`；分歧走保守策略或显式复核 | 模型推理 / 工作流编排 |
| 39 | `matcurvs` | `count_chart_curves_cv` | 不依赖 VLM，基于颜色、连通组件、长跨度轨迹、图例和颜色聚类估计曲线数 | **开源库/组件：**OpenCV、NumPy、项目 `curve_count_cv.py`、Axis/Legend YOLO。**模型：**仅小型检测 checkpoint，无生成式模型 | 确定性计算 |
| 40 | `matcurvs` | `classify_chart_panel` | 识别 XRD、Raman、XPS、EIS、散点图或其他图型，决定后续分析路由 | **模型：**默认本地 `Qwen3-VL-4B-Instruct`（Transformers/PyTorch）；**降级：**OpenCV 轴线启发式 | 模型推理 |
| 41 | `materials-eln` | `record_experiment` | 将标准化实验、样品、配方、工艺、测量和证据写入 SQLite ELN；支持幂等键和请求哈希 | **存储：**Python `sqlite3`、`data/eln/materials_agent.db`。**校验：**artifact 文件存在时计算 SHA-256。**模型：**无 | ELN 写入 |
| 42 | `materials-eln` | `get_experiment` | 按 `experiment_id` 读取实验、测量、审批状态和审计信息 | **存储：**SQLite 只读连接。**模型：**无 | ELN 读取 |
| 43 | `materials-eln` | `search_experiments` | 按标题、样品、配方、工艺、结果或证据关键词检索实验记录并返回精简条目 | **存储/算法：**SQLite `LIKE` 查询。**模型：**无；不是向量或语义检索 | ELN 读取 |
| 44 | `materials-eln` | `record_approval` | 登记 `approved`、`rejected` 或 `changes_requested` 等人工审批结论，并保存审批人和说明 | **存储：**SQLite `approvals` 表；支持幂等键和请求哈希。**模型：**无 | ELN 写入 |

## 5. 必须保留的能力边界

1. **DFT 与 MD 接口只是模板。**`dft_interface`、`md_interface` 均返回 `interface_only`，不能作为真实计算结果引用。
2. **在线 MP 与本地 MP 是两条路径。**`discover_materials`、`compare_materials` 调用在线 Materials Project；`query_materials_data` 查询本地注册数据。不能混写成同一个来源链路。
3. **开源库不等于求解器或数据库。**pymatgen、ASE、SMACT、Pint 提供结构、组成、输入输出或规则计算能力，不自动等于 DFT、热力学稳定性或实验可合成性。
4. **模型推理成功不等于科学有效。**BandGap RF、视觉计数、图型分类和曲线模型均需保留模型版本、状态、降级原因和人工复核边界。
5. **结构化匹配不等于可信结构配对。**化学式相同不代表同一结构；候选、歧义和未匹配状态不得静默升级为 `verified`。
6. **工具存在不等于许可明确。**第三方数据库、模型权重、OCR/Plottracer 组件和论文图像的许可仍需按各自来源审核。
7. **ELN 写操作不能自动重放。**相同幂等键配不同载荷应冲突；人工审批和写库需要明确目标及审计记录。

## 6. 如何核验当前注册状态

```bash
./scripts/local_stack.sh check-http
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

服务启动后，可读取 `GET /v1/mcp/registry` 检查实时输入/输出 Schema、只读标记和调用策略。工具同时出现在注册表和页面中，只证明注册存在；完整验收还应覆盖 MCP 初始化、`tools/list`、一次真实调用及失败/降级路径。
