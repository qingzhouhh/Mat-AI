# Agent 工具注册表与调用边界

Mat-AI 当前通过 **7 个 MCP Server 提供 41 个工具**。本页说明每个入口的用途与选择规则；
参数、Schema、超时、重试和只读属性的唯一权威来源是
[`deploy/mcp_registry.json`](../deploy/mcp_registry.json)。部署与 Codex 接入见
[操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)，统一返回格式见
[工具契约与追踪](TOOL_CONTRACTS_AND_TRACING.md)。

## 1. 注册表和查询方式

```text
deploy/mcp_registry.json     7 个 Server、41 个工具、显示名、示例参数和调用策略
agent/tool_registry.py       从注册表懒加载工具
GET /v1/mcp/registry         返回实时输入/输出 Schema 和策略
```

浏览器“工具实验室”中的中文名称来自 `display_name`，说明来自 `description_zh`。修改工具
参数时，需同时更新注册表和对应测试，不能只改页面或提示词。

## 2. 七个 MCP Server

| Server | 模块与端口 | 工具数 | 主要职责 |
| --- | --- | --- | --- |
| `materials-literature` | `mcp_servers.literature`，8106 | 2 | 本地静态文献检索、显式在线开放文献检索 |
| `materials-property` | `mcp_servers.property`，8107 | 3 | 性质模型、单材料/条件筛选、多材料性质矩阵 |
| `materials-structure` | `mcp_servers.structure`，8108 | 3 | 化学式解析、名称/物相解析、化学计量可行性筛查 |
| `materials-calc` | `mcp_servers.materials_calc`，8103 | 13 | 结构、单位、电荷、XRD、显微图和曲线文件计算 |
| `materials-document` | `mcp_servers.document_tool`，8104 | 10 | PDF 解析、全文检索、Figure/panel、曲线与论文工作流 |
| `matcurvs` | `mcp_servers.matcurvs_tool`，8105 | 6 | 曲线提取、曲线计数和面板图型分类 |
| `materials-eln` | `mcp_servers.eln`，8109 | 4 | 实验记录、查询和人工审批 |

这些 Server 默认只监听 `127.0.0.1`。网页、REST、CLI 和 Codex 通过受控入口调用它们，不应
直接把 8103–8109 暴露到公网。

## 3. 工具清单

下表列出 Agent 可调用的工具名；完整参数以实时注册表为准。

### 3.1 `materials-literature`

| 工具 | 中文名称 | 做什么 | 边界 |
| --- | --- | --- | --- |
| `search_literature` | 本地文献混合检索 | 对 Agent 服务器内置的静态文献库做 BM25、embedding、RRF 和 rerank 检索 | 默认不联网；本地未收录的论文、作者或团队不会被相邻论文顶替 |
| `search_online_literature` | 在线开放文献检索 | 用户明确要求时查询 OpenAlex、Crossref、arXiv、Europe PMC | 外部结果仍需打开原文核验，不等于实时权威结论 |

远程 MCP 中 `search_literature` 的注册名为 `search_literature_tool`。

### 3.2 `materials-property`

| 工具 | 中文名称 | 做什么 | 边界 |
| --- | --- | --- | --- |
| `predict_property` | 材料性质模型预测 | 按化学式调用已训练模型，例如带隙 | 目标性质无模型时返回 `not_trained`，不猜数值 |
| `discover_materials` | 材料发现与性质筛选 | 查单个 mp-id/化学式，或按元素、带隙、能量高于凸包等条件筛选 | Materials Project 需相应 API 配置；保留筛选条件、排序规则和来源 |
| `compare_materials` | 多材料性质对比 | 将 2–10 个 mp-id 或化学式整理为数值/布尔性质矩阵 | 缺失项和字段兼容性会显式报告，不对不支持的指标硬算 |

远程 MCP 中 `predict_property` 的注册名为 `predict_property_tool`。

### 3.3 `materials-structure`

| 工具 | 中文名称 | 做什么 | 边界 |
| --- | --- | --- | --- |
| `parse_composition` | 化学式组成解析 | 返回元素、原子数、原子分数、质量分数和摩尔质量 | 组成解析不等于结构解析或稳定性判断 |
| `resolve_material` | 材料名称与物相解析 | 解析受控别名、规范组成和价态合理性；经验证物相与文献线索分字段返回 | 全大写缩写不直接按元素拆分；文献命中不等同物相鉴定，不把相近材料当成目标 |
| `check_composition_feasibility` | 化学计量可行性筛查 | 用 SMACT 规则筛查电荷中性与可能氧化态组合 | 只是化学合理性启发式，不代表可合成或热力学稳定 |

### 3.4 `materials-calc`

| 工具 | 中文名称 | 做什么 | 边界 |
| --- | --- | --- | --- |
| `analyze_structure` | 晶体材料组成计算 | 计算摩尔质量、元素质量分数等组成指标 | 不推断未知晶体结构 |
| `validate_units` | 单位与量纲校验 | 按目标量纲校验单位，并可换算目标单位 | 不接受无量纲或错误物理量混用 |
| `validate_charge` | 氧化态与电荷中性校验 | 根据显式氧化态检查总电荷 | 结果依赖调用者给出的价态假设 |
| `validate_recipe_record` | 实验配方记录校验 | 校验配方/ELN 预览结构、非负用量和工艺字段 | 契约检查不等于实验配方已核实 |
| `build_crystal` | 简单晶体结构构建 | 构建 NaCl、CsCl、FCC、BCC 等常见晶胞 | 只覆盖明确支持的结构原型 |
| `predict_xrd_peaks` | 理想 XRD 衍射峰预测 | 从本地 CIF 或显式 Materials Project 结构计算 Cu Kα 峰位、d 间距和 HKL | 理想运动学谱，不能代替实测谱或 Rietveld；范围见 [XRD 预测](XRD_PREDICTION_SCOPE.md) |
| `match_xrd_phases` | XRD 物相卡片匹配 | 将观测 2θ 峰与本地审核 CIF 的理想峰位比较并排序候选 | 输出候选，不是最终物相鉴定 |
| `analyze_image` | 显微图像颗粒统计 | 对 SEM/TEM 等显微图做颗粒/边界统计，可选纤维几何分析 | 真实尺寸需要可靠比例尺；图像统计不等于成分或缺陷定量 |
| `detect_image_type` | 图像类型自动识别 | 区分曲线图、谱图和显微图 | 分类为启发式，低置信时应复核 |
| `analyze_xrd_image` | XRD 图像像素峰位提取 | 从 XRD 图像提取候选峰横轴像素位置 | 不做 2θ 标定，像素位置不能直接当角度 |
| `dft_interface` | DFT/VASP 输入模板生成 | 生成任务参数模板 | 当前不执行真实 DFT；需要集群和相应软件 |
| `md_interface` | 分子动力学参数模板生成 | 生成 MD 参数模板 | 当前不执行完整长时 MD |
| `analyze_curve_file` | 曲线文件确定性计算 | 对已校准曲线做 XRD、Raman、XPS、EIS、GCD、CV、UV-Vis 等图型计算 | 缺少真实坐标、单位、分支或必要参数时返回 `insufficient_input` |

### 3.5 `materials-document`

| 工具 | 中文名称 | 做什么 | 边界 |
| --- | --- | --- | --- |
| `extract_pdf_document` | PDF 文档解析 | 用 PyMuPDF 提取逐页文本、图片、图注和页码 | 扫描件或复杂版面的缺失内容不会自动补写 |
| `extract_pdf_recipe` | PDF 实验配方草稿提取 | 按规则提取前驱体、配比、温度和工艺，并生成 ELN 预览 | 只生成草稿，不自动写入 ELN |
| `extract_pdf_document_mineru` | MinerU 深度文档解析 | 可选 MinerU 版面感知解析 | 需要外部服务；失败应保留来源和降级 |
| `extract_pdf_document_docling` | Docling 结构化文档解析 | 可选 Docling 解析正文、页面来源和图片 | 缺少组件或资产时不冒充成功 |
| `search_pdf_document` | 单篇 PDF 内容检索 | 对已解析文档 JSON 做 BM25 页内/跨页检索 | 结果来自解析文本，页码需回看原文 |
| `find_pdf_figures` | PDF 图表与子图定位 | 定位带标题的 Figure/Table，绑定图像或矢量区域并拆分 panel | 无 caption、跨页或复杂排版时需要复核 |
| `extract_pdf_figure_curves` | PDF 指定图曲线提取 | 对指定 Figure 做面板拆分、分类和曲线提取 | 复杂重合、遮挡和相切轨迹仍可能歧义 |
| `process_pdf_chart_workflow` | PDF 图表检索与曲线工作流 | 按问题定位相关 Figure，继续做 panel、曲线和标定工作流 | 属于有产物写入的工作流，不能无幂等依据盲目重放 |
| `process_pdf_document_figures` | PDF 全图批量曲线处理 | 对论文中多个 Figure 批量处理 | 部分失败保留 `partial`，不把缺图补成完整 |
| `process_paper` | 论文综合解析工作流 | 组合摘要、章节、Figure 目录、可选曲线和配方草稿 | 规则摘要保留英文证据；人工需核对实验条件、元素和配方 |

### 3.6 `matcurvs`

| 工具 | 中文名称 | 做什么 | 边界 |
| --- | --- | --- | --- |
| `extract_curves` | 图谱曲线与峰位提取 | 按自动路由识别图型、提取曲线、候选峰、坐标空间与可靠性 | 重合、相切、交叉和长遮挡仍可能身份歧义 |
| `extract_curves_precision` | 高精度种子曲线提取 | 用更保守的前景追踪提取指定曲线数，作为普通链路对照 | 需要明确曲线数；更保守不代表对所有图都更准 |
| `count_chart_curves` | 视觉模型曲线计数 | 用配置的视觉模型判断曲线数量 | 模型缺失或低置信时保留降级/复核状态 |
| `count_chart_curves_consensus` | 双视觉模型曲线计数共识 | 顺序运行两个视觉模型并暴露分歧 | 双模型一致也不是统计正确概率，仍需轴与曲线核对 |
| `count_chart_curves_cv` | 传统视觉曲线计数 | 用图例、颜色和连通域等信号估计曲线数 | 同色堆叠、图例缺失或背景干扰时可能失准 |
| `classify_chart_panel` | 图表类型与材料数据分类 | 判断曲线、谱图或显微图及其图型类别 | 分类只能决定处理路径，不能替代专业计算 |

### 3.7 `materials-eln`

| 工具 | 中文名称 | 做什么 | 边界 |
| --- | --- | --- | --- |
| `record_experiment` | 写入结构化实验记录 | 保存标准化实验、样品、测量和证据 | 写操作；支持 `idempotency_key`，相同键不同载荷会冲突 |
| `get_experiment` | 读取单条实验记录 | 读取实验及其测量和审批状态 | 只读查询 |
| `search_experiments` | 检索实验记录 | 在结构化实验 JSON 中检索并返回摘要 | 不是全文语义检索，结果以结构化条件为准 |
| `record_approval` | 记录人工审批结论 | 保存批准或拒绝及审批人和说明 | 写操作；审批针对明确实验/动作，不应自动重放 |

## 4. 任务与工具的选择规则

```text
PDF / 论文
  -> extract_pdf_document / find_pdf_figures / process_pdf_chart_workflow / process_paper

图片 / 图谱
  -> detect_image_type / classify_chart_panel
     -> extract_curves -> analyze_curve_file
     -> analyze_image（显微图）
     -> analyze_xrd_image（仅需要像素峰位时）

材料发现与对比
  -> resolve_material / discover_materials / compare_materials

材料基础计算
  -> parse_composition / validate_units / validate_charge
  -> build_crystal / predict_xrd_peaks / match_xrd_phases

文献证据
  -> search_literature；显式需要最新开放来源时再调用 search_online_literature

实验记录
  -> extract_pdf_recipe 生成草稿 -> 人工复核 -> record_experiment / record_approval
```

六类科研任务与 Server 的完整映射见 [`SKILLS.md`](../SKILLS.md)。

## 5. 验证

```bash
./scripts/local_stack.sh check-http
"$MATERIAL_AGENT_PYTHON" scripts/check_mcp_stack.py --host 127.0.0.1
"$MATERIAL_AGENT_PYTHON" scripts/check_agent_readiness.py
```

也可以启动服务后打开 `GET /v1/mcp/registry`，核对每个工具的实时输入 Schema、输出 Schema、
只读属性和策略。页面显示工具条目并不足以证明可调用，验收应覆盖 MCP 初始化、`tools/list`
和至少一次真实工具调用。
