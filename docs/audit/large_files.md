# 大文件与大函数清单

审计快照：`f2dc0b7`

本页只列业务模块，不把测试文件作为重构对象。行号以当前快照为准；重构后必须通过行号无关的契约测试校验行为。

## 1. 最大业务文件

| 文件 | 行数 | 主要职责 | 结构风险 |
| --- | ---: | --- | --- |
| `mcp_servers/matcurvs_tool.py` | 22,084 | 6 个 MCP 入口、图型语义、OCR、曲线提取、融合、校准、峰检测、导出和降级 | 单文件同时承担接口层、领域编排、算法规则和运行时管理 |
| `agent/core.py` | 7,838 | Agent 规划、路由、工具调用、图片/PDF 回答、缓存和最终输出 | 一个类包含大量产品路径和领域规则 |
| `matcurvs_patch/lite_engine.py` | 6,990 | 绘图区、面板、颜色、前景、marker、骨架、跟踪和组件过滤 | 核心 CV 引擎仍是大文件 |
| `mcp_servers/document_tool.py` | 3,710 | PDF 解析、Figure 定位、子图切分、图表工作流和批处理 | PDF 文本、版面、图表和导出集中在同一文件 |
| `agent/worker.py` | 3,590 | 生产任务、批处理、训练、数据构建、评测和子进程执行 | 在线 Agent 与离线训练职责混杂 |
| `mcp_servers/materials_calc.py` | 3,086 | 组成、单位、电荷、晶体、XRD、图像和曲线文件工具 | 多个科学计算子领域共享一个注册入口 |
| `agent/api.py` | 2,026 | FastAPI 路由、鉴权、SSE、上传、Review、Artifact 和健康检查 | 路由数量多，后续应保持与业务实现边界清晰 |
| `mcp_servers/curve_tracking_utils.py` | 1,961 | 轨迹连接、重叠与连接代价 | 与 MatCurvs 存在多条调用路径 |
| `scripts/evaluate_agent_hybrid_hold90.py` | 1,882 | Hold90 数据、模型调用、匹配、指标和报告 | 离线评估逻辑集中，且依赖私有数据 |
| `agent/paper_processor.py` | 1,777 | 论文解析、Figure 组装、摘要和 ZIP | 与 Document 工具存在相邻职责，需要契约区分 |

## 2. `agent/core.py`

`MaterialsAgent` 类从第 442 行延伸到文件末尾。以下为决策节点较多的主要方法；“分支计数”统计 `if`、条件表达式、循环、`try`、布尔组合和 `match` 等结构，仅用于衡量阅读复杂度。

| 方法与行号 | 行数 | 分支计数 | 当前职责 |
| --- | ---: | ---: | --- |
| `_run_uncached`（6158–7838） | 1,681 | 181 | 主执行入口、意图分流、缓存、模型/工具调用、异常与回答组装 |
| `_image_evidence_answer_flat`（4459–5806） | 1,348 | 317 | 图片证据解释、图型、峰位、可靠性和边界文本 |
| `_pdf_evidence_answer`（3356–3948） | 593 | 169 | PDF/论文证据组织与回答 |
| `_final_answer`（1040–1255） | 216 | 46 | 最终回答生成与证据拼接 |
| `_image_route_decision`（1579–1764） | 186 | 32 | 图片继承、路由和工具选择 |
| `_xrd_prediction_answer`（2711–2877） | 167 | 50 | XRD 模拟与本地/公开来源分流 |
| `_render_spectrum_templates`（5833–5987） | 155 | — | 模板谱图渲染；属于示意能力 |
| `_composition_feasibility_answer_line`（2894–3030） | 137 | 45 | 组成可行性结果解释 |
| `_extraction_quality_lines`（4210–4345） | 136 | 34 | 提取质量分与降级原因整理 |

结论：只拆文件而仍把这些长方法整体移动，收益有限。阶段 5 应按“路由、执行、证据、回答”拆分方法，同时保留外部回答结构。

## 3. `mcp_servers/matcurvs_tool.py`

| 函数与行号 | 行数 | 分支计数 | 当前职责 |
| --- | ---: | ---: | --- |
| `_degrade`（17860–19226） | 1,367 | 168 | 多级降级、不同引擎重试、foreground/Plottracer/规则路径与结果合并 |
| `_try_real_axis_calibration`（20594–21380） | 787 | 72 | OCR/Axis YOLO/语义刻度与坐标映射 |
| `_fuse_curve_candidates`（16113–16858） | 746 | 90 | 候选特征、排序、证据融合与替换门禁 |
| `_image_semantics`（4643–5331） | 689 | 136 | OCR、图例、图型、标签、坐标与语义上下文 |
| `_try_lite_extraction`（17166–17740） | 575 | 92 | Lite 引擎预判、候选生成、融合和早退 |
| `_extract_rietveld_refinement`（11791–12322） | 532 | 80 | Rietveld 图例角色、曲线、反射和差谱提取 |
| `_write_curve_overlay`（5674–6163） | 490 | 76 | overlay 绘制、坐标、标签和峰标记 |
| `_deduplicate_overlapping_curves`（14184–14651） | 468 | 80 | 重叠、重复和同源轨迹处理 |
| `extract_curves`（12325–12749） | 425 | 58 | 对外 MCP 入口及总体编排 |
| `_trace_mask_tracks`（9888–10255） | 368 | 68 | 掩膜轨迹追踪 |
| `_filter_curve_fragments`（14654–15011） | 358 | 55 | 碎片过滤与数量/质量门禁 |
| `_calibrate_x_from_semantic_ticks`（19873–20243） | 371 | 65 | X 轴语义刻度标定 |
| `_calibrate_y_from_semantic_ticks`（20275–20591） | 317 | 57 | Y 轴语义刻度标定 |

该文件的 6 个 MCP 公共入口都位于文件后半段，依赖前面约两万行的内部函数。阶段 1 应保持入口签名不变，把实现向 `matcurvs_patch` 迁移。

## 4. `matcurvs_patch/lite_engine.py`

| 函数与行号 | 行数 | 分支计数 | 当前职责 |
| --- | ---: | ---: | --- |
| `extract`（6147–6974） | 828 | 129 | Lite 提取总流程、区域、颜色、marker、骨架与结果整理 |
| `filter_components`（3970–4451） | 482 | 94 | 连通域过滤、背景/文本/框线排除 |
| `skeleton_curve`（4689–5140） | 452 | 74 | 单曲线骨架与路径构建 |
| `separate_by_color`（3600–3966） | 367 | 55 | 颜色实例分离 |
| `_trace_stacked_run_path`（2573–2895） | 323 | 62 | 多面板轨迹处理 |
| `_detect_plot_area_axis`（74–349） | 276 | 38 | 绘图区和轴线检测 |
| `_hollow_marker_chain`（5509–5751） | 243 | 43 | 空心 marker 曲线链 |
| `_marker_only_profile`（5754–5966） | 213 | 23 | 离散 marker 曲线轮廓 |

## 5. `mcp_servers/document_tool.py`

| 函数与行号 | 行数 | 分支计数 | 当前职责 |
| --- | ---: | ---: | --- |
| `_extract_pdf_figure_curves_impl`（1912–2521） | 610 | 93 | Figure 子图、分类和曲线提取 |
| `process_pdf_document_figures`（3091–3656） | 566 | 84 | 全文档图表批量处理 |
| `process_pdf_chart_workflow`（2524–3088） | 565 | 88 | 问题驱动的 PDF 图表工作流 |
| `find_pdf_figures`（1396–1633） | 238 | 41 | Figure 定位与图像绑定 |

## 6. `agent/worker.py`

| 函数与行号 | 行数 | 分支计数 | 当前职责 |
| --- | ---: | ---: | --- |
| `_agent_batch`（2439–2843） | 405 | 52 | 批量 Agent 任务 |
| `_paper_batch`（1131–1445） | 315 | 60 | 批量论文任务 |
| `_train_instance_embedding`（1816–1950） | 135 | 12 | 实例 embedding 训练子进程 |
| `_train_instance_auxiliary`（2070–2181） | 112 | 9 | 辅助模型训练子进程 |
| `_finetune_foreground`（1669–1775） | 107 | 9 | Foreground 微调子进程 |
| `_batch_training_record`（2846–2936） | 91 | 24 | 批量任务训练记录 |

这些训练处理器已经注册到在线 `HANDLERS`，并通过 Job 资源映射进入队列。它们与“Agent 不承担模型训练平台职责”的目标不一致，是阶段 1/阶段 6 需要处理的治理问题。

## 7. 重构约束

1. 先建立导入和输出契约测试，再移动函数。
2. 每个拆分步骤只改变模块归属，不改变阈值、排序、回退或输出字段。
3. 不在拆分阶段同时修改曲线算法，否则锁定 Hold90 基线无法区分“结构移动”与“效果变化”。
4. 每次拆分保留旧导出名，直到所有内部调用迁移完成。
5. 大函数拆分后需要覆盖原来由真实样本触发的分支，不能只测正常输入。
