# MatCurvs 函数与模块清单

审计快照：`f2dc0b7`  
范围：`mcp_servers/matcurvs_tool.py`、`matcurvs_patch/`、曲线辅助模块及对外 MCP 契约。

## 1. 模块职责

| 文件 | 当前职责 | 现状 | 目标方向 |
| --- | --- | --- | --- |
| `mcp_servers/matcurvs_tool.py` | 6 个 MCP 工具、语义、OCR、提取、融合、校准、峰检测、导出和降级 | 22,084 行，职责高度集中 | 逐步变为薄 MCP facade |
| `matcurvs_patch/inference_runtime.py` | 全局推理锁、CUDA cache evictor、CUDA error/poison 状态 | 已有统一保护基础 | 扩展为统一 Model Runtime 的一部分 |
| `matcurvs_patch/runtime_paths.py` | 源码目录解析、import path 配置、相对路径兼容 | 已有 | 保留，供所有 MatCurvs 模块使用 |
| `matcurvs_patch/vision_compat.py` | GPU 内存回环探针、Qwen-VL placeholder mask 兼容 | 已有 | 保留为 GPU 健康检查和模型兼容层 |
| `matcurvs_patch/foreground_engine.py` | Foreground Mask2Former 模型加载、推理、缓存与前景候选 | 已有，守卫式路径 | 抽为统一模型 Adapter |
| `matcurvs_patch/precision_engine.py` | Embedding/Centerline checkpoint 加载、推理、查询曲线与候选输出 | 已有，支持 CPU/GPU 回退 | 抽为模型 Adapter，保留输出结构 |
| `matcurvs_patch/embedding_model.py` | 实例/中心线 embedding 网络结构 | 已有 | 归入模型定义层 |
| `matcurvs_patch/centerline_model.py` | Mask2Former 风格中心线模型和解码器 | 已有 | 归入模型定义层 |
| `matcurvs_patch/lite_engine.py` | 绘图区、多面板、颜色、前景、marker、骨架、组件和轨迹提取 | 已有，6,990 行 | 进入 Extraction Pipeline，逐步细分 |
| `matcurvs_patch/curve_tracer.py` | 连通域、动态规划、互相排斥 DP 和轨迹追踪 | 已有 | 归入 Tracking |
| `matcurvs_patch/ink_router.py` | 用墨迹覆盖和 precision 判断是否采用 instance 候选 | 已有，规则明确 | 归入 Arbitration |
| `matcurvs_patch/curve_count_cv.py` | 图例、长跨度和颜色聚类计数信号 | 已有 | 归入 Curve Counting |
| `matcurvs_patch/characterization_priors.py` | XPS 轨道/自旋顺序、EIS 等表征先验 | 已有 | 归入 Semantics / Domain Priors |
| `matcurvs_patch/evidence_ranker.py` | 证据特征构造、模型加载、候选评分和同轨迹判断 | 已有，支持确定性回退 | 归入 Arbitration / Ranking |
| `matcurvs_patch/postprocess.py` | 曲线过滤、碎片合并、置信度评分 | 已有 | 归入输出后处理 |
| `matcurvs_patch/official_pipeline.py` | 官方 MatCurvs stage/schema 适配、OCR bridge 和局部 Axis 回退 | 已有，但 `official_hybrid_enabled=false` | 保持实验/替代路径边界 |
| `matcurvs_patch/plottracer_adapter.py` | Plottracer 常驻服务调用、Axis YOLO CPU 推理、坐标转换 | 已有 | 归入外部推理 Adapter |
| `mcp_servers/curve_tracking_utils.py` | 轨迹连接、重叠、交叉/相切相关工具 | 已有 | 与 Tracking/Ranking 共用实现，避免复制规则 |
| `mcp_servers/curve_overlay_utils.py` | overlay 几何和绘图辅助 | 已有 | 归入 Artifact 导出 |
| `mcp_servers/pdf_panel_geometry.py` | PDF 子图和面板几何辅助 | 已有 | 保留在 Document/Geometry 边界 |

## 2. 按职责归类的关键函数

### 模型加载、GPU Runtime 与缓存

| 函数/对象 | 位置 | 作用 |
| --- | --- | --- |
| `_VISION_CACHE`、`_load_cached_vision_model` | `matcurvs_tool.py` | Qwen-VL 视觉模型加载和缓存 |
| `_probe_vision_gpu_memory`、`_release_vision_cache_for_swap` | `matcurvs_tool.py` | 加载前检查与显存切换前释放 |
| `MODEL_INFERENCE_LOCK` | `inference_runtime.py` | 模型加载与关键 GPU 推理的串行锁 |
| `register_cuda_cache_evictor`、`evict_cuda_caches` | `inference_runtime.py` | 统一注册、调用 GPU cache evictor |
| `note_cuda_error`、`cuda_context_poisoned` | `inference_runtime.py` | CUDA 错误后阻止继续复用故障 context |
| `_load_model`、`_MODEL_CACHE` | `precision_engine.py` | Embedding / Centerline 模型加载与缓存 |
| `_load_model`、`_CACHE` | `foreground_engine.py` | Foreground checkpoint 加载与缓存 |
| `probe_gpu_memory_integrity` | `vision_compat.py` | 对指定显存执行读写回环验证 |

### 预处理、前景与实例候选

| 函数 | 位置 | 作用 |
| --- | --- | --- |
| `detect_plot_area`、`_detect_plot_area_axis` | `lite_engine.py` | 检测绘图区、轴线和图框 |
| `detect_stacked_panel_boxes`、`extract_stacked_panels` | `lite_engine.py` | 多面板与堆叠图切分 |
| `separate_by_color` | `lite_engine.py` | 按颜色分离候选实例 |
| `filter_components` | `lite_engine.py` | 连通域噪声、边框和文字过滤 |
| `foreground_engine.extract(image_path, checkpoint, n_curves, threshold, image_size, spatial_weight, separation_mode, exclude_boxes)` | `foreground_engine.py` | 运行 Foreground 模型并形成曲线候选 |
| `precision_engine.extract(image_path, n_curves, checkpoint, train_manifest, image_size, seed_ratio, low_threshold)` | `precision_engine.py` | 种子/滞后式精度优先提取 |
| `precision_engine.extract_query_embedding(image_path, n_curves, checkpoint, image_size, foreground_threshold, plot_area)` | `precision_engine.py` | 给定曲线数生成 instance 候选 |

### 中心线、骨架与轨迹连接

| 函数 | 位置 | 作用 |
| --- | --- | --- |
| `skeleton_curve` | `lite_engine.py` | 从前景连通域生成骨架曲线 |
| `component_traces`、`dp_traces`、`mutual_dp_traces` | `curve_tracer.py` | 连通域轨迹、动态规划和互斥多轨迹 |
| `trace_curves` | `curve_tracer.py` | 统一选择追踪方法并返回轨迹 |
| `_trace_mask_tracks` | `matcurvs_tool.py` | 从 mask 构建曲线轨迹 |
| `_merge_same_source_noisy_curves` | `matcurvs_tool.py` | 同源噪声轨迹合并 |
| `_deduplicate_overlapping_curves` | `matcurvs_tool.py` | 重合曲线去重 |
| `_curve_pair_overlap_evidence`、`_curve_union_overlap_evidence` | `matcurvs_tool.py` | 重叠证据计算 |

### 曲线计数与计数仲裁

| 函数 | 位置 | 作用 |
| --- | --- | --- |
| `count_chart_curves` | `matcurvs_tool.py` | 单视觉模型曲线计数 |
| `count_chart_curves_consensus` | `matcurvs_tool.py` | 主模型 + 复核模型一致性计数 |
| `count_chart_curves_cv` | `matcurvs_tool.py` | 不依赖大模型的图例/长跨度/颜色计数 |
| `_deterministic_curve_count` | `matcurvs_tool.py` | 合并规则计数证据 |
| `_cached_curve_count`、`_store_curve_count_cache` | `matcurvs_tool.py` | 计数缓存读写与语义版本判断 |
| `legend_key_count`、`trace_signals`、`estimate_curve_count` | `curve_count_cv.py` | CV 计数的三类独立信号 |

### OCR、图例、标签与语义

| 函数 | 位置 | 作用 |
| --- | --- | --- |
| `_persistent_ocr_payload`、`_run_rapid_ocr_payload` | `matcurvs_tool.py` | 常驻 OCR socket 与 RapidOCR 调用 |
| `_merge_ocr_payloads`、`_enhance_ocr_payload` | `matcurvs_tool.py` | OCR 合并、补全与重试 |
| `_image_semantics` | `matcurvs_tool.py` | 图型、轴标签、图例、系列与坐标语义 |
| `_bind_series_by_color`、`_bind_series_by_line_style`、`_bind_series_by_row_order` | `matcurvs_tool.py` | 多样例标签绑定方式 |
| `_bind_xps_survey_sample_labels`、`_deconvolution_role_bindings` | `matcurvs_tool.py` | XPS 全谱与分峰角色绑定 |
| `_bind_rietveld_roles` | `matcurvs_tool.py` | Rietveld Sim/Exp/Difference 角色绑定 |
| `parse_xps_orbital`、`classify_xps_curve_roles`、`check_xps_spin_orbit_order` | `characterization_priors.py` | XPS 轨道与自旋先验 |

### 坐标轴、刻度和峰位

| 函数 | 位置 | 作用 |
| --- | --- | --- |
| `_try_real_axis_calibration` | `matcurvs_tool.py` | Axis YOLO、OCR、语义刻度和坐标恢复总入口 |
| `_calibrate_x_from_semantic_ticks` | `matcurvs_tool.py` | X 轴刻度匹配和映射 |
| `_calibrate_y_from_semantic_ticks` | `matcurvs_tool.py` | Y 轴刻度匹配和映射 |
| `_map_curves_to_calibration` | `matcurvs_tool.py` | 将像素轨迹映射到恢复坐标 |
| `_detect_peaks_for_figure` | `matcurvs_tool.py` | 图型相关候选峰检测 |
| `_bragg_reflection_markers`、`_observed_reflections` | `matcurvs_tool.py` | XRD Bragg 反射位置与 d-spacing 辅助 |

### 候选排序、融合与路由

| 函数 | 位置 | 作用 |
| --- | --- | --- |
| `_fuse_curve_candidates` | `matcurvs_tool.py` | Lite、marker、stacked panel 与基线候选融合 |
| `_select_evidence_candidates`、`_should_replace_baseline_with_fusion` | `matcurvs_tool.py` | 候选选择与替换门禁 |
| `prepare_evidence_feature_context`、`score_evidence_candidate` | `evidence_ranker.py` | 35 维证据特征与线性评分 |
| `route_instance_candidate`、`candidate_ink_score` | `ink_router.py` | 用墨迹 precision/recall 决定是否采用 instance 候选 |
| `load_connection_model` | `curve_tracking_utils.py` | 加载 8 维连接评分模型或回退默认权重 |
| `should_remove_grid`、`plot_area_reference` | `plottracer_adapter.py` | Plottracer 网格与绘图区辅助 |

### 降级、后处理和导出

| 函数 | 位置 | 作用 |
| --- | --- | --- |
| `_degrade` | `matcurvs_tool.py` | 统一降级链、重试次数、候选回退和降级原因 |
| `_try_lite_extraction` | `matcurvs_tool.py` | Lite 预提取与早退控制 |
| `postprocess.apply`、`filter_curves`、`merge_segments`、`score_confidence` | `postprocess.py` | 后处理总入口和子步骤 |
| `_write_curve_overlay`、`_write_curve_exports` | `matcurvs_tool.py` | overlay、CSV/XLSX/JSON artifact 写出 |
| `_build_chain` | `matcurvs_tool.py` | 根据配置组织计数/提取路由器链 |

## 3. 对外 MCP 契约

以下 6 个函数由 `mcp_servers/matcurvs_tool.py::TOOLS` 暴露。阶段 1 迁移时签名和返回状态字段必须保持兼容。

```text
extract_curves(image_path, curve_count_source=None, pixel_only=False,
               output_id=None, curve_count=None, marker_hints=None,
               progress_file=None) -> dict

extract_curves_precision(image_path, curve_count, checkpoint=None,
                         seed_ratio=0.5, low_threshold=0.2) -> dict

count_chart_curves(image_path, model="qwen3-vl-4b", max_new_tokens=32,
                   unload_after=False) -> dict

count_chart_curves_consensus(image_path, primary_model="qwen2.5-vl-7b",
                             verifier_model="qwen3-vl-4b",
                             max_new_tokens=32,
                             selection_policy="balanced") -> dict

count_chart_curves_cv(image_path, axis_checkpoint=None,
                      legend_checkpoint=None) -> dict

classify_chart_panel(image_path, model="qwen3-vl-4b",
                     max_new_tokens=256, unload_after=False) -> dict
```

结果结构中需要保留的公共字段包括：

```text
tool / params / data 或结构化结果字段
status
source
caveat
confidence 或质量分
coordinate_space
warnings / degradation_reasons
review_required
artifact 路径与导出信息
```

## 4. 模型与计算状态边界

| 能力 | 当前状态 | 说明 |
| --- | --- | --- |
| Lite CV 引擎 | 默认启用 | `use_lite_engine=true` |
| Plottracer | 默认启用 | 缺失或失败时走规则/lite/fallback |
| Axis / Legend YOLO | 资产可用 | CPU 固定推理，缺失时有 OCR/几何回退 |
| Foreground checkpoint | 受保护使用 | 仅作为 guarded hybrid 分支，不等于官方完整模型 |
| Instance checkpoint | 路由候选 | 通过 `ink_router` 在 fallback 路径上受控选用 |
| Evidence fusion 规则 | 默认启用 | `use_evidence_fusion` 未写入配置，继承代码默认 `true` |
| Evidence ranker 线性模型 | 默认关闭 | `use_evidence_ranker=false`，缺失时使用确定性规则 |
| Connection scorer | 由规则开关控制 | 加载失败时使用默认连接代价 |
| 官方 MatCurvs hybrid | 关闭 | `official_hybrid_enabled=false`，缺少授权官方完整权重时不得宣称复现官方精度 |
| `postprocess` | 配置为关闭 | 配置文件 `use_postprocess=false`，代码默认值为 `true` |

## 5. 阶段 1 拆分边界

1. 先抽离 GPU Runtime 和模型 Adapter，但保持原缓存键、锁粒度和错误状态。
2. 再抽离语义、校准、融合、降级和导出函数；这些函数先保持纯函数或无副作用边界。
3. `mcp_servers/matcurvs_tool.py` 改成 facade 后，旧函数名继续作为兼容转发导出。
4. 每移动一组函数，都要比较拆分前后的结果字典、artifact 列表和降级原因。
5. 不在此阶段调整 Axial/Legend/Foreground 阈值、Evidence Ranker 开关或当前降级链顺序。
