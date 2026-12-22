# MatCurvs 当前链路、官方差异、模型训练与最新评测（2026-12-22）

> 适用场景：面试讲解、技术复盘、给同事快速接入 MatCurvs。
> 先记住边界：官方 MatCurvs 只公开了代码，完整 checkpoint 和 raw40k 数据没有公开，当前 `official_hybrid_enabled=false`。本项目做的是“官方参考实现 + 项目级替代链路”，不是声称复现官方 checkpoint，也不是拿不同评测口径的分数去宣称超过官方 45.8%。

---

## 0. 先背结论

### 30 秒版本

MatCurvs 负责把图表图片变成曲线轨迹、坐标、峰位和结构化数据。官方链路依赖 YOLO11x 检测和 Mask2Former-style 前景模型，但关键权重与训练数据缺失，直接跑不起来。项目做了四层工作：

1. 用 L0、L1、L2 把数据体系梳理清楚，严格按论文分组防泄漏。
2. 用 Plottracer、Axis/Legend 检测、双 OCR、foreground 模型、adaptive graph/KMeans、双 VLM 计数、图型专用修正和多级 fallback 搭一条可运行、可降级的替代链路。
3. 用失败分解驱动实验，保留负结果，不把不可靠改动硬上线。
4. 用严格冷缓存 Hold90 和真实 HTTP/SSE Test100 持续回归。

当前最新可引用结果：

- Hold90 v93（2026-12-20）：严格冷缓存，auto-K exact 55/90 = 61.11%，MAE 0.60；oracle-K 90/90，panel LR0.5/0.6/0.7 = 70.00% / 49.43% / 25.85%，curve-weighted = 71.43% / 52.71% / 30.54%，mean matched IoU = 0.562402。
- Hold90 v95（2026-12-21）：oracle-K only（`--no-auto-k`），cold cache。native panel LR0.5/0.6/0.7 = 69.72% / 49.57% / 24.52%，curve-weighted = 71.92% / 52.22% / 29.06%，mean IoU = 0.562073。range-aligned panel LR0.5/0.6/0.7 = 58.59% / 35.44% / 9.26%，curve-weighted = 59.11% / 37.44% / 9.85%，mean IoU = 0.507459。
- Hold90 P0/P1/P2 最终（2026-12-21）：与 v95 持平，无净回归，报告 `eval/agent_hybrid_hold90_20261217/p0p1p2_hold90_final_20261221.json`。
- Test100 v97（2026-12-20）：100/100 valid，0 errors，ok=66，degraded=34，curve_count_match=95/100，family_match=94/100，real_x_ready=98/100，verification=100/100，trajectory_cache_hits=0。Test100 没有像素轨迹 GT，因此不报 LR/IoU。
- 最新明确全量回归：仓库根目录 `755 passed, 5 warnings, 21 subtests passed`，`agent/tests` 为 `624 passed, 4 warnings`。548、563、533、708、727、738 都是更早快照。

### 2 分钟版本

按“问题、数据、模型、链路、评测”五段讲：

1. **问题**：官方权重缺失；Lite 自动 K 弱，100 图 project test exact K 只有 21%、MAE 1.73；foreground 只监督 union，不是 instance；图例 key 会污染轨迹；同色、堆叠、交叉曲线难分；OCR 经常只读 x 轴；长任务和超大 JSON 拖慢界面；当前 GPU 还有显存完整性故障。
2. **数据**：L0 是 137 万张子图和 65 万张 line chart 的元数据，用于统计和路由。L1 是 204 个 panel、455 条人工曲线、25,012 个点，其中 114 用于 train/val，90 条 leakage-clean hold 只评测。L2 是 3,817 个 panel、8,026 条曲线的摘要元数据，不直接混训。
3. **模型**：补 foreground 微调、embedding 候选、OCR、VLM 计数和图型分类。官方 foreground 只监督 union SoftIoU，项目微调用 BCE + Dice + SoftIoU，保留 official_iou 对照。Qwen2.5-VL / Qwen3-VL 只做计数和分类，不负责坐标和物理量。连接打分器是 8 维轻量 logistic 模型。
4. **链路**：图型检测 -> Axis/Legend/OCR -> K 选择 -> 轨迹提取 -> 多引擎融合 -> 图例与坐标绑定 -> 图型分析 -> 输出、artifact、trace、review。主路径失败按阶梯降级并显式标记。
5. **评测**：native 是历史主指标，range-aligned 只衡量公共图框内的结构一致性。v95 相对 v94 有净提升，但不是所有指标都超过 v93。Test100 只能看有效性、K、图型、真实 x 轴和复核状态，不能看 LR/IoU。

---

## 1. 官方链路 vs 当前链路

### 1.1 官方基线：模型、损失和缺口

| 组件 | 官方实现 | 训练配置与损失 | 关键限制 |
| --- | --- | --- | --- |
| Axis 检测 | YOLO11x | Ultralytics 标准检测损失：7.5 CIoU + 0.5 BCE 分类 + 1.5 DFL，100 epochs，batch 16 | 只找轴框，权重未公开 |
| Legend 检测 | YOLO11x | 同一套 YOLO 损失，500 epochs，batch 32 | 图例框仍需绑定和去污染 |
| Subfigure 检测 | YOLO11x | 同一套 YOLO 损失，200 epochs，batch 32 | 只定位子图 |
| 前景分割 | Mask2Former-style MiT-B3，hidden 256，12 queries，3 decoder layers | 只监督 union mask 的加权 soft binary IoU，real_weight=3.0，synthetic_weight=1.0 | 没有 BCE、Dice、Hungarian query 匹配、query identity 监督 |
| 曲线计数 | 论文用 Gemini API | 不是 MatCurvs 训练模型，没有 MatCurvs 训练损失 | 本地替代是 Qwen2.5-VL 零样本计数 + 贪心解码 |
| 曲线分离 | LAB-XY KMeans v4 | 无训练权重、无损失 | 同色、堆叠、交叉曲线容易分错 |

官方 foreground 损失写出来是：

```text
U = max_q sigmoid(mask_logits_q)
L_i = 1 - (sum(U * Y) + eps) / (sum(U + Y - U * Y) + eps)
L = sum(w_i * L_i) / sum(w_i)
```

它只要求 12 个 query 合起来覆盖全部曲线像素，不要求每个 query 对应一条独立曲线。因此 query audit 会看到 12 个 query 平均两两 IoU 约 0.9984，多个 query 学到同一片前景，而不是独立曲线。

官方训练细节：100 epochs、batch 2、输入 640、line width 3、real repeat 64、lr 1e-4、warmup 5、weight decay 0.05。官方 inference threshold 是 0.25，evaluator raster thickness 是 5，训练 line_width 是 3，三者不是一个数。

官方缺口：

- 完整 checkpoint 和 raw40k 数据未公开。
- 官方论文 45.8% 是论文设定下的参考值，和项目评测口径不同，不能直接排名。
- 官方只有独立 `run_chart.py`，没有 MCP、REST、队列、Trace、复核、artifact 和权限体系。

### 1.2 当前运行配置

| 配置 | 当前值 |
| --- | --- |
| `official_hybrid_enabled` | false |
| `use_lite_engine` | true |
| `use_plottracer` | true |
| `use_evidence_ranker` | false |
| `use_postprocess` | false |
| `separation_mode` | adaptive |
| `instance_router_enabled` | true |
| `foreground_checkpoint` | `training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt` |
| `foreground_threshold` | 0.3 |
| `foreground_spatial_weight` | 1.0 |
| `instance_router_checkpoint` | `training_runs/embedding_mix725_v2_1e/embedding_best.pt` |
| `instance_router_foreground_threshold` | 0.7 |
| `instance_router_score_margin` | 0.27 |
| `instance_router_min_precision` | 0.45 |
| `count_primary_model` | qwen2.5-vl-7b |
| `count_verifier_model` | qwen3-vl-4b |
| `count_policy` | interactive |
| `panel_classifier_model` | qwen3-vl-4b |
| `SEMANTIC_VERSION` | 42 |
| `CALIBRATION_VERSION` | 21 |

### 1.3 当前完整链路

```text
输入图片
  -> 图片存在性检查 + 图片 SHA 指纹
  -> 语义预判：图型、图例、OCR 刻度
  -> Rietveld 模板专项检测
  -> 曲线数 K 解析：显式 K / 缓存 / Qwen2.5-VL / Qwen3-VL / CV 信号 / consensus
  -> 轨迹缓存查询：key 含图片 SHA、K、checkpoint、提取配置、SEMANTIC_VERSION、CALIBRATION_VERSION、源码指纹
  -> 满足条件时先走 lite 快路径
  -> 否则主路径：
       Plottracer 自动轴
       -> Axis YOLO / plot-area rescue / remove-grid
       -> trained foreground（本地 MiT-B3 微调）
       -> adaptive graph / LAB-XY KMeans 实例分离
       -> 多引擎证据融合、候选去重、过滤后 K 回滚
       -> lite 兜底
       -> OpenCV 像素峰兜底
  -> OCR 与坐标标定：Paddle PP-OCRv5 主 + Rapid OCR 对比，严格 tick 门禁
  -> 图例、样品名、角色、颜色、线型、marker 绑定
  -> 端点恢复、瞬移段修复、端点轴线伪影裁剪
  -> 峰位、图型专用分析、科研契约
  -> JSON / CSV / XLSX / overlay
  -> ToolResultEnvelope + artifact + trace + review
```

核心原则：

- K 决定曲线身份，K 错了，后面聚类再漂亮也没有意义。
- 曲线提取先保结构和坐标，物理量必须过坐标空间门禁。
- 任何降级都保留 source、fallback、degraded、caveat、review_required。
- 没有真实坐标轴时，不生成绝对强度、积分面积、价态比例和容量结论。

---

## 2. 所有关键改动：为什么改、怎么改、收益和边界

下表按“问题 -> 改动 -> 原理 -> 收益/证据 -> 边界”整理。面试时挑 6 到 8 条最有代表性的讲，不要背全表。

### 2.1 运行时与产品化

| 改动 | 为什么改 | 怎么改 | 收益 | 边界 |
| --- | --- | --- | --- | --- |
| 独立 MatCurvs MCP 与任务运行时 | 官方只有脚本，没有异步、排队、鉴权、复核和下载 | `mcp_servers/matcurvs_tool.py` + FastAPI + SQLite job + 4 Worker + SSE + artifact + trace + review | 长任务可排队、可取消、可重试、可审计，浏览器不被大 JSON 卡死 | 当前是单机 SQLite，多机要换 PostgreSQL/Redis |
| 共享常驻服务与进程隔离 | 每个 Worker 重复加载 VLM/OCR/Plottracer 会打爆 24 GB 显存 | 7 个 MCP 常驻 loopback，`materials-literature` 和 `matcurvs` 在 auto 模式下不静默回退进程内，OCR/Plottracer 走 service queue slot | 避免重复加载和 OOM，冷启动和首查更稳 | 共享服务是单机资源门闸，不是分布式 GPU 调度 |
| 大结果压缩与 artifact | 曲线点集动辄几十 KB，直接写 job 结果会拖慢 SQLite 和 SSE | Worker 把 `pixel_points` / `real_points` / `x_real_y_pixel_points` 从 job 结果移走，完整数据进 content-addressed artifact | 实测 40 artifact 保存后的 job replay 从 59,567 字节降到 31,511 字节，约 -47.1% | 前端要看完整点集必须拉 artifact |
| 版本号进缓存键 | 规则改了但旧缓存继续命中会冒充新结果 | `SEMANTIC_VERSION=42`、`CALIBRATION_VERSION=21`、源码指纹、checkpoint、K 全部进 key | 旧缓存不会污染新规则 | 换版本后第一次冷跑会变慢 |
| GPU 完整性门禁 | 当前 RTX 3090 有 stuck-at-1，VLM 硬跑会污染 CUDA context | `vision_compat.py::probe_gpu_memory_integrity` 在加载前做 256 MiB H2D/D2H 0x00/0xFF 回环校验，失败则安全降级 | 不再用损坏显存拖垮其他工具 | 当前主机不能宣称完整 VLM 成功，必须在健康 GPU 上复验 |

### 2.2 曲线计数 K

| 改动 | 为什么改 | 怎么改 | 收益 | 边界 |
| --- | --- | --- | --- | --- |
| 双 VLM + CV 计数 | Lite 自动 K 很弱：100 图 project test exact K 21%、MAE 1.73 | Qwen2.5-VL-7B primary，Qwen3-VL-4B verifier/fallback，`count_chart_curves_cv` 提供图例、长跨度、颜色聚类独立信号，`count_chart_curves_consensus` 做保守共识 | 历史计数测试 Qwen2.5-VL exact K 96%/MAE 0.04，Qwen3-VL 94%/0.14；当前 Hold90 v93 端到端 auto-K exact 55/90=61.11%、MAE 0.60 | 计数测试 96% 不是端到端准确率，Hold90 自动 K 仍只有 61.11% |
| count_policy 分场景 | 不同任务对 K 的容错不同 | `interactive` 延迟优先，`lr` 用 verifier + CV audit，`exact` 双 VLM + CV 保守共识，`analysis` 在 exact 基础上加下游坐标门禁 | 交互快，分析和严格评测更稳 | 策略选择要在结果里写清，不能拿一个策略的数字套另一个策略 |
| 共识规则 | 两模型不一致时不能假装一致 | 一致则采用；lr 不一致优先 verifier；balanced 若 CV 高置信支持则用 CV，否则取较小 K；仍不一致则 degraded + review_required | 减少多计曲线，冲突可审计 | 不一致时不是“算出了真值”，而是明确需要复核 |
| 计数不替代轨迹 | K 只解决“有几条”，不解决“每条在哪” | K 进轨迹缓存 key，也进实例分离和门禁 | K 与轨迹解耦，便于单独评测 | 自动 K 错时，轨迹身份必然受影响，端到端指标要单独看 |

### 2.3 Foreground、实例分离与融合

| 改动 | 为什么改 | 怎么改 | 收益 | 边界 |
| --- | --- | --- | --- | --- |
| 官方权重缺失的本地 foreground | 官方 checkpoint 不公开，官方 hybrid 默认关闭 | 用公开 L1 数据和合成数据微调 MiT-B3，输出 union 前景；`official_hybrid_enabled=false` | 补上可运行的前景模型，checkpoint 在 `training_runs/l1_foreground_20261210/` | 不是官方权重，不能声称复现官方结果 |
| union 到 instance 的分离 | 官方前景只监督 union，12 个 query 平均两两 IoU 0.9984，不是独立曲线 | foreground 后接 adaptive graph 或 LAB-XY KMeans，再叠多引擎证据融合、候选去重、坐标空间统一 | foreground 组件 hold 从 26.67% 提到 30.74%，整条链路 v41 53.11% 到 v73 69.07% | 实例连续性、交叉和同色重合仍是最大瓶颈 |
| 多引擎证据融合与去重 | 单引擎在堆叠、同色、部分遮挡上各有失效 | 候选统一坐标，去重阈值 0.42，按证据质量、覆盖和一致性排序；过滤后 K 回滚，不让后处理改变请求 K | v50c 把 panel LR0.5 从 v49 的 58.39% 提到 64.81%，IoU 从 0.4942 提到 0.5360 | 融合不是越多越好，错误候选会互相放大 |
| 宽域连通域保护 | 真正的宽曲线被误当内嵌网络示意图整组删除 | `lite_engine.py::_is_non_curve_network_component` 增加尺度保护：连通域宽或高超过 ROI 50% 时不整组删除 | v70 修复宽曲线误删，panel LR0.5 68.24% -> 68.52%，IoU 0.54774 -> 0.55039 | 极端粘连仍可能误判 |
| 近临界完整性加分 | 完整轨迹在近等分融合中输给半覆盖基线 | `_evidence_candidate_score` 只对近并列候选加最多 0.004 的完整性加分，条件是 column_density、sample_support、color_consistency 在 0.85 到 0.95，vertical_activity 在 0.08 到 0.16 | v70 减少半覆盖候选误选 | 加分很窄，不解决严重遮挡 |
| 早退结构门死分支 | 之前先把 `lite_route_gate.enabled=False`，又用同一个值判断，门禁从未执行 | v73 修复早退门，让结构门真正生效 | 减少不该走 lite 的复杂图误早退，panel LR0.6 50.93%，IoU 0.556042 | 门禁阈值仍依赖经验，需要持续回归 |
| 实心/空心 marker 边界 | 实心 marker 或稀疏 EIS 曲线会绕过空心 marker 检查 | `_curve_is_hollow_marker` 只在 `sample_mode=hollow_markers` 且 `hollow_marker_evidence` 非空时返回真 | 避免把实心 marker 误当空心曲线，减少漏线 | 不是所有 marker 场景都已解决 |
| 稀疏曲线融合门 | `column_density` 单独否决会误伤虚线、间隔采样、稀疏真实曲线 | `_LITE_FUSION_REPLACEMENT_QUALITY_LIMITS` 移除 column_density 单独否决，保留 sample_support、xcov、color_consistency、gap | v73 改善稀疏曲线，panel LR 69.07% / 50.93% / 24.43% | LR0.7 仍低于 v66 的 24.98%，不能说所有阈值历史最好 |
| 独立 instance router 冲突升级 | Plottracer 几何门通过，但独立实例模型报曲线数 K 冲突，结果会直接交付错误 K | `_instance_router_requires_foreground_rescue()` 只在独立实例模型出现 K 冲突时，升级到 trained foreground；普通失败或低分不触发 | 修复 1 个 hold 面板回退，2/2 条曲线 LR0.5/0.6=1.0 | 这是昂贵重跑，只在明确 K 冲突时触发 |

### 2.4 轨迹追踪、端点与 P2 轻量模型

| 改动 | 为什么改 | 怎么改 | 收益 | 边界 |
| --- | --- | --- | --- | --- |
| 端点恢复 | 曲线到图框边缘或短遮挡处容易断，直接补到边界会造数 | `curve_tracking_utils.recover_curve_endpoints()` 只沿同色 mask 短距离扩展，遇竖直轴线、网格线和长缺口 barrier，无同色证据返回原轨迹 | 保留真实端点、避免跨线接错，写入 `endpoint_recovery` 审计 | 长遮挡、完全出界无法重建 |
| Hungarian 全局匹配 | 贪心最近邻在交叉处会换 ID 或生成第三条伪轨迹 | `_trace_mask_tracks()` 用带 unmatched dummy 的 Hungarian，速度预测下一位置，成本综合位置、速度、颜色和连接分数；交叉允许共享合并簇但保持各自速度；未匹配簇开 provisional track，再按跨度/点数/覆盖率过滤 | 交叉后不换 ID、不造第三条曲线，匹配全局最优 | 长时间重合/相切仍难，shared cluster 主要解决短交叉窗口 |
| 轻量连接打分器 | 纯规则连接分数在近临界场景不稳定 | `scripts/train_connection_scorer.py` 用 8 维几何/颜色特征训练 `LogisticRegression(class_weight=balanced, C=0.05)`，按论文 GroupKFold，权重裁剪 ±8，导出 `data/models/curve_connection_scorer_v1.json` | 61 个训练 panel、46 篇论文、6,547 正样本/1,458 负样本，Grouped-CV accuracy 0.8941、ROC-AUC 0.9179、AP 0.9707，默认规则 ROC-AUC 0.9118 | 模型缺失、JSON 非法、schema 不符、权重非有限时自动回退规则；不能替代更高层实例分割 |
| 轻量模型零 sklearn 运行时 | 运行时不想引入 sklearn 依赖 | 权重和 intercept 按原始特征尺度写入 JSON，运行时只做点积；`connection_model_used` 标记实际是否使用 | 部署轻、回退清楚 | 模型只在有足够特征时生效 |

### 2.5 PDF、panel 与坐标图框

| 改动 | 为什么改 | 怎么改 | 收益 | 边界 |
| --- | --- | --- | --- | --- |
| PDF 轴实例切分 | 复合图里示意图和内嵌小图会被合并成一个大 panel，外层容器框也会被误当坐标框 | `pdf_panel_geometry.py` 的 `axis_instance_graph_v1`：检测独立坐标框，排除容器框和贯穿网格子框，保留内嵌小图，左右/上下中点切分；`document_tool.py` 输出 `panel_segmentation` 诊断 | 真实 `page_0014_figure_5_render.png` 从混合大 panel 变成 6 个 panel，selected_frame_count=6，score_cutoff=0.7955 | 依赖可检测坐标框，无坐标框示意图应被门禁拒绝 |
| PDF 定量轴门禁 | 示意图没有数字刻度，强行抽曲线会产生假曲线和假 CSV | `extract_pdf_figure_curves()` 要求定量轴证据；无数值刻度输出 `status=not_chart`、`n_curves=0`，不生成 CSV/XLSX/overlay，原始候选存 `gate_raw_curves` | 示例论文 15 个 panel 中 12 个示意图被拦截，3 个真实定量 panel 保留 | 门禁过严会误拒特殊定量图，需要保留审计和回归 |
| 公共图框解析与 range-aligned | 不同图有边距、图例和裁剪差异，原图绝对位置和绘图区内部形状是两个问题 | `_frame_from_annotation()` 优先用人工 `x_axis_line` / `y_axis_line`，检查方向和长度，tick 只沿自身轴回退；评测把公共 plot frame 映射到 512×512，并分 `annotation_axis_frame` / `prediction_frame_fallback` / `image_fallback` 汇总 | v95 range LR0.5 58.59%，annotation frame 层 59.836%，预测图框回退层 55.977%，整图回退 0 | range-aligned 只衡量绘图区内部结构一致性，不等于物理坐标精度，native 仍是历史主指标 |
| 端点裁剪幂等 | `_normalize_curve_pixel_fields` 被调两次，非幂等导致曲线起点先裁 4 点再裁 4 点；burst 平滑阈值 0.28*span 会把真实阶梯当轴线残留 | 增加 `pixel_fields_normalized` 幂等标记，burst 阈值收紧到 0.08*span / 0.02*span，保留 `endpoint_artifacts_trimmed` 审计 | v95 相对 v94 native LR0.5 +1.20pp、LR0.6 +0.93pp，range LR0.5 +0.56pp，mean IoU +0.0039 | 这是通用规则，不是单图特判 |

### 2.6 OCR、坐标标定、图例和颜色

| 改动 | 为什么改 | 怎么改 | 收益 | 边界 |
| --- | --- | --- | --- | --- |
| 双 OCR 与严格 tick 门禁 | 单 OCR 容易把噪声当刻度，或只读出 x 轴 | Paddle PP-OCRv5 primary + Rapid OCR 对比，每轴至少 3 个单调数字 tick、confidence ≥ 0.60、禁 synthetic tick、线性和单调性合格；Plottracer 自动轴优先，Axis YOLO 归一化兜底，再走 plot-area rescue / remove-grid | v93 x 轴标定 90/90，v95 x 轴 90/90，y 轴从 18/90 提到 26/90 | y 轴仍有限，不能拿 x 轴成功包装成 y 轴全面解决 |
| Axis YOLO 像素索引修正 | 旧版会出现 (-1,-1) 像素索引异常 | 只修像素索引，不移动 real 坐标；GPU OOM 时同一 checkpoint 重试 CPU | 减少 Axis YOLO 失败时静默退到弱 plot-area 框 | CPU 重试更慢，需资源门闸 |
| 语义 y 刻度恢复 | OCR 漏掉个别 y 刻度数字 | 只在已有 OCR 框内恢复缺位数字，要求至少 3 个左侧整数刻度、单调、线性残差和置信度门禁通过 | y 轴标定改善，v95 26/90 | 不允许造刻度，y 轴完整标定仍低 |
| 曲线颜色判定 | 3×3 邻域汇总所有像素，黑包络与红/蓝组分重叠时会被染成彩色 | `_curve_color_class` 每个轨迹点只选最暗线芯像素，每点投票，按整条轨迹统计黑/灰、彩色或中位回退色 | 黑包络与彩色组分不再串色，`d7b12616` 为 blue/red/black，`8175bfa3` 为 red/blue/black | 极浅色、抗锯齿严重或印刷混色仍需人工 |
| OCR 标签瞬移段修复 | Plottracer 骨架从曲线跳到 OCR 标签再跳回，形成假尖峰 | `_teleport_jump_indices` / `_repair_curve_teleport_artifacts` / `_repair_curves_teleport_artifacts`：至少两次内部瞬移、中间段大多在 OCR 框内、明显偏离前后直线桥接、曲线基本单调且非 marker-only、删后仍有足够轨迹，才做线性桥接 | 修复总包络冲进文字区，审计写入 `teleport_repair` 和 `evidence_fusion.teleport_repairs` | 真实曲线穿过文字、只有一次陡峭折线不会触发，避免误修 |
| Legend mask 与图例角色 | 图例 key 被当曲线，菱形/星号物相符号被当样品名 | Legend YOLO mask 只用于 Plottracer raster 去污染；菱形/星形判为 phase legend；Raman 堆叠多行标签合并；XPS 按颜色族和近邻绑定 | 减少图例线进入曲线，样品名更稳 | 图例结构异常时仍需 review |
| XRD 参考卡排除 | `_bind_series_labels` 缺省 `image_width` 触发 TypeError，PDF#/JCPDS 参考卡参与图例颜色绑定，CSV 被参考卡命名 | 统一用 `canvas_width`；绑定前排除参考卡，只保留在 `xrd_reference_comparison.reference_cards` | 样例 `fb1e..._4.jpg` 输出 BCCR / Commercial FeO / BCCR@Fe，不再用参考卡命名 CSV | 参考卡和样品同色仍需人工核对 |
| XPS OCR 清洗与角色 | OCR 把 O lattice 粘成 Olattico，O active 粘成 Oactive；分峰、总包络、残差和背景都当样品曲线 | 只在化学态上下文清洗 `Olattico -> O lattice`、`Oactive -> O active`；survey 按颜色族+近邻绑定样品名；恢复拟合组分/总包络/基线角色；化学态只绑定唯一最近邻拟合组分峰 | 分峰角色清晰，避免峰高当峰面积，避免随机 OCR 行序配对 | 没有真实 y 轴、背景、峰形、灵敏度因子时，不做价态比例定论 |

### 2.7 图型分析与科研契约

| 改动 | 为什么改 | 怎么改 | 收益 | 边界 |
| --- | --- | --- | --- | --- |
| 八类分析器拆分 | 所有图共用一套模板会串指标，比如把 XPS 峰面积逻辑套到 XRD 或 Raman | `agent/analyzers/` 拆出 XRD、Raman、XPS、EIS、GCD、CV、UV-Vis、Micrograph，`chart_analyzer.py` 保留旧扁平字段并追加 `family_analysis` | 每类图输出自己的量、边界和拒绝条件，旧调用方兼容 | 不是自动科研结论，仍需原始谱图和专家判断 |
| 拒绝与 insufficient_input | 缺电流、质量、频率轴、比例尺时编数比报错更危险 | GCD 缺电流/质量/单位/支路返回 insufficient_input；EIS 缺频率轴拒绝 Randles-CPE；SEM 缺比例尺只给像素域或 null；XPS 峰高不等于面积；Raman 未解析峰明确用带最大值回退 | 结果可信、边界清楚 | 用户可能更想“给个数”，需要解释为什么不能给 |
| XPS 分峰拟合 | 只看峰高不能代表氧化态比例 | 背景 none/linear/Shirley-like/Tougaard/percentile，峰形 Gaussian/Lorentzian/pseudo-Voigt，多峰约束拟合，输出残差、R²、分段面积比 | 可以做有条件的半定量分析 | 仍是候选拟合，需要灵敏度因子和化学约束 |
| 本地 XRD 物相匹配 | 不能把本地小库没有候选项说成样品不存在 | `match_xrd_phases` 只用本地已审核 CIF 和人工批准上传，按位置残差和覆盖度排序，返回 provenance、残差和低 margin 提示；不自动查 Materials Project | 结果可追溯、可复核 | 本地库目前只有少量真 CIF，不足以做全球物相鉴定 |

### 2.8 审计、缓存与安全

| 改动 | 为什么改 | 怎么改 | 收益 | 边界 |
| --- | --- | --- | --- | --- |
| 单曲线审计字段 | 审计只在全局 `evidence_fusion`，看单条曲线时不知道是否修过 | `_summarize_curve_list` 透传 `teleport_repair`、`role_binding`、`color_class`、`curve_role_breakdown`、`tracking_assignment`、`endpoint_recovery` | 单条结果也能解释来源和修复 | 字段变多，前端要正确展示 |
| 缓存按 SHA 与配置 | 文件名相同但内容不同会复用错结果 | 缓存 key 用图片 SHA-256，不用文件名；包含 K、checkpoint、提取配置、语义/标定版本和源码指纹；命中后仍用当前代码重算语义、峰分析和契约 | 同图复跑可快，改规则不会吃旧缓存 | 冷启动仍然慢，缓存命中不是准确率 |
| Secret 脱敏与 retention | trace、错误、artifact metadata 可能带入凭据 | `secret_safety.py` 在持久化前脱敏；`retention.py` 默认 dry-run，保护科研资产，不跟随 symlink | 避免泄露和误删 | 仍建议轮换历史暴露过的 Materials Project key |
| GPU 安全门禁 | 显存损坏会静默污染权重和索引 | 256 MiB 回环探针，失败则 Qwen-VL 安全降级 | 不崩溃、不污染 CUDA context | 当前主机 VLM 不可用，健康 GPU 需复验 |

---

## 3. 数据体系：L0 / L1 / L2、QA 转换、合成数据与防泄漏

### 3.1 三层数据

| 层级 | 规模 | 来源和内容 | 不能做什么 | 用途 |
| --- | --- | --- | --- | --- |
| L0 | 1,375,165 个 subfigure、55,763 篇论文、657,428 张 line chart | 论文页面 200dpi -> YOLO11x subfigure -> Qwen-VL-Max chart_type + taxonomy | 没有完整原图、panel box、逐曲线 polyline | 统计、发现、路由、图表分类 |
| L1 | 204 个 panel、455 条人工曲线、25,012 个标注点 | 人工标注像素与真实坐标 | 数量小，不能单独撑大规模预训练 | 人工真值、foreground 训练、LR 评测 |
| L2 | 3,817 个 panel、8,026 条曲线、2,344 篇论文 | L0 line chart -> MatDeplot 自动抽取 -> multimodal LLM judge | 只有 curve summary，没有完整点序列、mask、axis ticks | 弱监督和伪标签研究，必须过门禁和隔离 |

L1 细节：114 个 calibration panel 用于 train/val，90 个 leakage-clean hold 只评测。435/455 条曲线严格 x 递增，449/455 至少 95% 递增。6 条非单调回环属于 EIS/CV 合法数据，不能默认强制排序。

L2 安全池：排除 project test、L1 hold、L1 val 的论文闭包后剩 3,525 个 panel、7,414 条 curve summary、2,224 篇论文。L2 与 project test 有重叠风险，不能直接混训练。

### 3.2 QA 怎么转换

不是让 LLM 看图猜答案，而是把 L2 的结构化 curve summary 转成可执行 question spec，例如 task、series、区间、单位，再由 QuestionPlanner 选择确定性计算。project test 有 385 个 deterministic QA。L2 reasoning QA 会继承 L2 自动抽取误差，不能当人工真值。

### 3.3 防泄漏规则

- 按论文或 article 分组，不按图片随机拆。
- 114 calibration 进 train/val，90 hold 只评测，project test 只做泛化测试。
- foreground 和 instance 使用 article-disjoint：94 train、20 val、89 hold，paper overlap 为 0。
- L2 必须 gate + paper-disjoint，生产训练默认禁用。centerline 训练遇到名字含 l2 的 manifest 直接拒绝。

### 3.4 合成数据与踩过的坑

- 合成输入来自 L1 polyline，归一化后按论文风格重新渲染。随机项包括 1 到 6 条曲线、同色、堆叠、混合、marker-only、线型、字体、label、grid、legend、DPI、JPEG、噪声、模糊、capture 遮挡和裁剪。
- 曾出现 full figure 坐标与推理 axes crop 不一致的负迁移。修复后图像、polyline、mask 同步变换。500 张审计 exact mask/ink support 98.1%，synthetic foreground ratio 0.0415，L1 real 0.0463。
- 数据版本：foreground_v1_1000 1,000 张。clean + capture pilot 4,100 张。foreground_v4_exact_5000_seed2026_v2 5,000 annotations、14,920 curves、557,989 points。corrected combined 7,800 annotations、23,192 curves、867,162 points、21,692 masks。mixed-source v5 793 charts、2,329 curves、725 usable shapes、99.85% ink support。
- RNG collision：旧 seed 混合 index 高位后取模，出现大量重复图。审计发现 1/100 unique images、2/100 unique shapes。修复为 `sha256(sample:index:seed)` 派生，collision 数据作废并保留负面审计证据。
- shape diversity：最初 203 个 L1 shape，后来扩到 733 个审核通过 unique shapes，重复率 0.95%。合成负责风格和遮挡多样性，L1 真实曲线是 appearance anchor。

### 3.5 COD 原始资产审计

- XRD `.pt` 是 1000×4500 float32 的已归一化强度矩阵，没有 2θ 轴/步长元数据，且有 9 条全零行。
- `crystallography_dict.json` 实际是 44,580 行俄英段落翻译 JSONL，不是纯术语表，也没有结构化晶胞/峰位字段。
- 两个文件目前只记录 HF 镜像来源名，本地没有上游许可证正文。训练、再分发和对外服务前仍需许可证审计。
- 原始资产不修改，不静默删除零行，不把文献翻译语料当成已审核物相库。

---

## 4. 模型训练：训练了什么、为什么这么训、训出来放哪

### 4.1 Foreground 模型

官方 recipe：Mask2Former-style MiT-B3，hidden 256，12 queries，3 decoder layers，100 epochs，batch 2，640，line width 3，real weight 3，synthetic weight 1，real repeat 64，lr 1e-4，warmup 5，wd 0.05，union Soft IoU，无 query-level identity 监督。

项目微调：

- 冻结 ImageNet MiT-B3 encoder，训练 FPN、decoder、query 和 mask head。
- image 640、batch 2、real repeats 8、lr 5e-5。
- AdamW，weight decay 0.05，warmup + cosine。
- 默认每 head 内部损失：`0.5 BCE + 0.3 Dice + 0.2 SoftIoU`。
- 默认总损失：`1.0 aux + 0.2 query + 0.05 objectness`。
- 保留 `--loss-mode official_iou` 复现纯 union SoftIoU。
- 增强包括 brightness、contrast、gamma、HSV、blur、noise、JPEG、水平翻转、小旋转缩放和 mask dilation。

为什么改：

- 真实 train 只有 94 个 panel，细线前景占比低，单一重叠损失在小数据上不稳定，容易过拟合。
- 冻结 encoder 控制训练成本，减少小数据过拟合。
- 加 BCE/Dice/SoftIoU 是为了同时约束像素分类、区域重叠和细线形状，不是把 loss 越多越好。
- 保留 official_iou 是为了做公平对照，不能只报新 loss 的收益。

训练坑：

- 曾在 epoch 2 后精度下降、recall 趋近 1.0、query 学成全前景。原因是前景稀疏、loss 偏置和 query 没学出区分度。后续停止长期 run，保留最佳 checkpoint。
- 当前生产权重：`training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt`。
- 当前 `foreground_threshold=0.3`。历史调过 0.4 和 spatial weight 1.0。官方 inference threshold 0.25、evaluator raster thickness 5、训练 line_width 3，三者不是一个数。
- Hold90 上当前 foreground：union IoU 0.517，precision 0.706，recall 0.661，88/90 K 正确。但 49/88 个正确 K 的 panel 的 LR0.5 仍然为 0，说明 union 前景只负责“有没有墨”，不负责“每条曲线是谁”，所以后面必须接实例分离。

### 4.2 VLM 计数与分类

- Qwen2.5-VL-7B 是零样本计数主模型，Qwen3-VL-4B 是 verifier/fallback，不训练 MatCurvs 损失。
- 24 GB 显存不能同时稳定放 Qwen3 文本 9 GB 和 Qwen2.5-VL 15.8 GB，所以做显存预检、按进程缓存、需要时 unload，显存不足返回 insufficient_vram 或安全降级。
- `count_chart_curves_consensus` 顺序调用两个模型，`unload_after=True`，一致才采用，不一致进入降级和 review。
- 历史计数测试：Lite 自动 K 21%/MAE 1.73，Qwen2.5-VL 96%/0.04，Qwen3-VL 94%/0.14。当前 Hold90 v93 端到端 auto-K 61.11%/MAE 0.60，不要把 96% 当端到端准确率。

### 4.3 轻量连接打分器

- 训练脚本：`scripts/train_connection_scorer.py`。
- 产物：`data/models/curve_connection_scorer_v1.json`。
- 数据只来自 `data/model_datasets/l1_instance_v2/train_manifest.json`，同时读取 hold manifest 和 `leakage_clean_hold.txt` 排除 hold/hold90/test/locked_hold，按论文 `paper_id` 做 GroupKFold。
- 8 个特征：bias、dy_norm、direction_mismatch、gap_norm、curvature_mismatch、color_delta_norm、width_delta_norm、overlap_fraction。
- 模型：`LogisticRegression(class_weight=balanced, C=0.05)`，权重裁剪到 ±8，原始特征尺度的权重和 intercept 写入 JSON。
- 训练与分组 CV：94 个输入 panel，61 个实际使用，46 篇论文，6,547 正样本，1,458 负样本，6,625 条源码图过渡。Grouped-CV accuracy 0.894066，ROC-AUC 0.917943，AP 0.970651，log-loss 0.322628。默认确定性 scorer ROC-AUC 0.911819。
- 运行时：`load_connection_model()` 加载，传入 `_trace_mask_tracks()`。模型缺失、JSON 非法、schema 不匹配、特征数不符、权重/截距非有限值，自动回退确定性规则，最终用 `connection_model_used` 标出是否实际使用。

### 4.4 负结果和未上线实验

- Hungarian query-instance 微调：query 两两 IoU 0.998 -> 0.966，hold instance LR0.5 12.22% -> 13.33%，未进生产。
- Centerline：E2b decoder+head F1 4.89%，门槛要求 F1 ≥ 30%、Chamfer ≤ 3px。高分辨率 decoder 内部 val F1 从 9.63% 提到 13.49%，Chamfer 仍 23.91 px，未过 gate。
- Embedding embedding_mix725_v2_1e：val LR0.5 40.17%，val purity 89.59%，hold89 LR0.49 34.19%，centerline F1 25.82%，只做 routed candidate。
- 全合成 warm-start、DeepLabV3+、L2 1706 A-grade instance、SAM2、FTimg SegFormer-B2、LineFormer、crossing repair、postprocess sweep 等，没有稳定收益或没过 gate。保留负结果，不包装成收益。
- v82 峰值连续性实验：v81 为 IoU 0.564482、panel LR 70.00/50.35/25.85，v82 为 IoU 0.562297、68.48/48.76/25.63，出现净回退，已撤销。说明堆叠峰、交叉和竖排标注上继续堆符号奖励不可靠。

---

## 5. 指标定义与计算

### 5.1 先分清楚指标

- **K**：一张 panel 里的曲线条数。
- **exact K**：预测条数刚好等于 GT 条数的比例。
- **前景 union IoU**：所有曲线合并成一张二值 mask 后的像素 IoU，不看身份，容易掩盖粘连。
- **曲线级 IoU**：每条 GT 和预测曲线分别栅格化为 5px 宽 polyline，再算 `IoU = 交集像素 / 并集像素`。
- **Hungarian 匹配**：GT 与预测曲线一对一匹配，使总 IoU 最大。
- **LR@t**：匹配 IoU 达到 t 的 GT 曲线数 / GT 曲线总数，t = 0.5、0.6、0.7。LR 是 Line Recall，不是学习率。
- **panel LR**：每个 panel 先算 LR，再对 panel 平均，缺失或报错按 0。
- **curve-weighted LR**：总命中曲线数 / 总 GT 曲线数。
- **mean matched IoU**：匹配后曲线的平均 IoU。
- **native**：保留原图绝对位置和边距，是历史主指标。
- **range-aligned**：把公共 plot frame 映射到 512×512，只衡量绘图区内部结构一致性，不等于物理坐标精度。

### 5.2 怎么用大白话解释 LR0.5 / LR0.6 / LR0.7

把一条预测曲线和一条人工 GT 曲线分别画成 5 像素宽的线，计算重叠像素占两者并集的比例，就是 IoU。IoU 0.5 表示重叠一半左右，0.6 更严，0.7 更严。LR0.5 就是“有多少比例的人工曲线，至少能找到一条 IoU 达到 0.5 的预测曲线”。Hungarian 保证一对一，不会一条预测匹配多条 GT。

所以：

- LR0.5 看“有没有大致画出来”。
- LR0.6 看“形状比较接近”。
- LR0.7 看“形状很接近”。
- mean matched IoU 看“匹配上的曲线平均有多像”，不直接等于任何一条阈值命中率。
- 这些指标都不是概率置信度，也不是物理量准确率。

### 5.3 不能混比的历史数字

- v45 及更早用 `--pixel-only`，v70 以后用完整坐标标定链路 `pixel_only=false`。LR 仍按像素轨迹算，但耗时不能直接横比。
- 历史 alternative hybrid 48.17% / 53.69% 使用 annotation-derived axes 和不同配置，不能直接排名。
- 官方论文 45.8% 与项目口径不同，不能直接比较。
- Test100 没有像素轨迹 GT，不能报 LR/IoU。
- v95 是 `--no-auto-k` 的 oracle-K，不能拿它当自动 K 结果。
- v95 不是所有指标都超过 v93：v93 的 panel LR0.5 70.00% 高于 v95 的 69.72%，v93 的 panel LR0.7 25.85% 高于 v95 的 24.52%。

---

## 6. 最新结果与性能对比

### 6.1 版本时间线

| 版本 | 关键变更 | panel LR0.5 | panel LR0.6 | panel LR0.7 | 平均 IoU |
| --- | --- | ---: | ---: | ---: | ---: |
| v41 | q=0.40 + 填充谱端点稳定性 | 53.11% | 37.56% | 16.19% | 0.4619 |
| v42 | 漏线、同色堆叠/相交拆分、原始连通域优先 | 56.63% | 40.15% | 22.94% | 0.4812 |
| v44 | 图框浅灰残影、陡坡尖峰保护 | 57.74% | 40.98% | 21.28% | 0.4859 |
| v45 | 最终合并/实例拆分参数收敛 | 57.74% | 40.70% | 22.94% | 0.4871 |
| v49 | 堆叠分隔线/边框修复 + overlay 可见性 | 58.39% | 40.70% | 22.94% | 0.4942 |
| v50c | 空心 marker 混尺度分组 + 多引擎证据融合 + 坐标统一 + 过滤后 K 回滚 + 去重 0.42 | 64.81% | 45.24% | 23.37% | 0.5360 |
| v66 | 组件/导出/融合门控收敛，连续质量惩罚收窄 | 68.24% | 48.56% | 24.98% | 0.54774 |
| v70 | 宽域组件保护 + 近临界完整性加分 | 68.52% | 49.30% | 23.87% | 0.55039 |
| v73 | 早退结构门修复 + 实心/空心 marker 边界 + 稀疏曲线融合门 | 69.07% | 50.93% | 24.43% | 0.55604 |
| v81/v92 | OCR 连续性与路由/清理修复，独立冷跑复现 | 70.00% | 50.35% | 25.85% | 0.56448 |
| v93 | v92 同一源码的自动 K + oracle-K 冷测收口 | 70.00% | 49.43% | 25.85% | 0.56240 |
| v95 | 端点裁剪幂等、阶梯阈值收紧、range-aligned 双口径 | 69.72% | 49.57% | 24.52% | 0.56207 |
| P0/P1/P2 | PDF 轴实例切分、端点恢复、Hungarian、连接打分器 | 69.72% | 49.57% | 24.52% | 0.56207 |

说明：v93 的 panel LR0.6 是 49.43%，v95 是 49.57%，不是简单的一条直线。表格只保留可追溯报告中的数字，不把不同 K 策略、坐标模式和数据集口径混在一起。

### 6.2 Hold90 v93：最新自动 K 与 oracle-K 分开看

报告：`eval/agent_hybrid_hold90_20261217/v93_hold90_final_20261220.json`。

条件：L1 hold90，90/90 有效，0 errors，203 条 GT 曲线，严格冷缓存，auto-K 和 oracle-K 分开，完整坐标链路 `pixel_only=false`。

Auto-K：

- exact 55/90 = 61.11%，MAE 0.60。
- preexisting cache panels 0，trajectory cache hits 0，90/90 隔离缓存校验通过。
- request_local_semantic_reuses=90，这是同一请求内复用，不是热缓存。

Oracle-K：

- exact 90/90 = 100%。
- panel LR0.5/0.6/0.7 = 70.00% / 49.43% / 25.85%。
- curve-weighted LR0.5/0.6/0.7 = 71.43% / 52.71% / 30.54%。
- mean matched IoU = 0.562402。
- x-axis calibrated 90/90，y-axis calibrated 18/90。
- x tick GT 61 个，x tick normalized error mean 0.006016、median 0.002546。
- legend binding 46/90，mean coverage 0.371481；无 legend GT 时 not_applicable。
- peaks 83/90 panel 输出，1080 个候选峰；无 numeric peak GT 时 not_applicable。
- 延迟 median 12.0065 秒，mean 14.6857 秒。

### 6.3 Hold90 v95：v94 到 v95 的净改进

报告：`eval/agent_hybrid_hold90_20261217/v95_hold90_merged_20261221.json`。

条件：90/90 有效，0 errors，203 条 GT，`--no-auto-k` 只用 oracle-K，严格冷缓存，4 个并行 shard，同时报 native 和 range-aligned。

| 指标 | v94 修复前 | v95 修复后 | 变化 |
| --- | ---: | ---: | ---: |
| native panel LR0.5 / 0.6 / 0.7 | 68.52% / 48.65% / 24.52% | 69.72% / 49.57% / 24.52% | +1.20 / +0.93 / 0 pp |
| native curve-weighted LR0.5 / 0.6 / 0.7 | 70.44% / 51.23% / 29.06% | 71.92% / 52.22% / 29.06% | +1.48 / +0.99 / 0 pp |
| native mean matched IoU | 0.5582 | 0.5621 | +0.0039 |
| range-aligned panel LR0.5 / 0.6 / 0.7 | 58.04% / 34.89% / 9.26% | 58.59% / 35.44% / 9.26% | +0.56 / +0.56 / 0 pp |
| range-aligned curve-weighted LR0.5 / 0.6 / 0.7 | 58.62% / 36.95% / 9.85% | 59.11% / 37.44% / 9.85% | +0.49 / +0.49 / 0 pp |
| range-aligned mean matched IoU | 0.5037 | 0.5075 | +0.0037 |

v95 的额外口径：

- x-axis calibrated 90/90，y-axis calibrated 26/90。
- legend binding 50/90，mean coverage 0.412407。
- 并行 shard 延迟 median 7.3145 秒、mean 11.2211 秒，受并发影响，不能和串行 v93 的延迟直接比较。
- range 分层：annotation_axis_frame 61 panel / 119 GT，LR0.5 59.836%。prediction_frame_fallback 29 panel / 84 GT，LR0.5 55.977%。image_fallback 0。

### 6.4 P0/P1/P2 最终验收

报告：`eval/agent_hybrid_hold90_20261217/p0p1p2_hold90_final_20261221.json`。

- 90/90 有效，0 errors，203 GT，oracle-K，每 panel 独立冷缓存，`pixel_trajectory_cache_hits=0`。
- native 和 range 指标与 v95 持平，无净回归。
- 第一轮唯一回退 panel 由“独立 instance router K 冲突升级 trained foreground”恢复。
- 新规则的真实收益主要是：PDF 6-panel 复合图正确切成 6 个 panel；端点恢复和交叉共享簇通过合成边界测试；连接打分器有独立分组 CV 指标。不能虚构为 Hold90 分数上涨。

### 6.5 Test100 v97

报告：`eval/matcurvs_test100_v97_20261220.json`。

- 100/100 valid，0 errors，ok=66，degraded=34。
- curve_count_match=95/100，family_match=94/100，real_x_ready=98/100，verification_present=100/100，verification_passed=100/100，verification_failed=0。
- trajectory_cache_hits=0，5 个 batch，最多 4 个并发，总耗时 602.576 秒，均 6.026 秒/图。
- tool latency median 0.737 秒，P90 5.573 秒。
- source 分布：matcurvs_lite 65，plottracer 30，matcurvs_trained_foreground 4，rietveld_semantic_hybrid 1。
- coordinate space：x_real_y_pixel 74，real 24，pixel 2。
- pixel_ground_truth=false，LR/IoU unavailable，problem samples=10。
- 不要声称 v97 比历史 v70 单调提升：v70 当时 curve_count_match 是 100/100，v97 在当前条件下是 95/100，要说明条件、GPU 故障和评测口径。

### 6.6 延迟与缓存

- 同图 Si 2p 历史端到端：首次 32.222 秒，缓存后 0.056 秒、0.054 秒。这是同图缓存命中，不代表所有冷图都这么快。
- 缓存 key 包含图片 SHA、K、checkpoint、提取配置、semantic_version、calibration_version、源码指纹。命中后仍用当前代码重算语义绑定、峰分析、契约和 overlay。
- 冷图仍主要受 VLM 计数、Plottracer、OCR 和 checkpoint 推理影响。

### 6.7 2026-12-21 next-layer：遮挡、相切、自动 K 与标签全局绑定

这一轮解决四类容易在面试图谱里复现的通用问题：

1. **长遮挡片段**：`merge_occluded_track_segments()` 只在前后片段外推一致、局部
   斜率兼容、且走廊内无第三轨迹时合并；缺口做线性桥接并完整记录
   `occlusion_bridges`，不把插值点伪装成原始像素观测。
2. **相切/交叉后换 ID**：`resolve_tangent_identity_switches()` 比较重叠窗口前后
   两条轨迹各自延续的误差；只有交换尾部明显更优且两尾确实分离时才修复，并写入
   `tangent_identity_repairs`。
3. **自动 K**：`arbitrate_curve_count_candidates()` 以不传 K 的独立 lite 像素轨迹
   为主证据；至少两个独立辅助来源（图例 OCR、颜色组、XPS 规则、结构容量）一致且
   分差足够时才允许覆盖。`auto_k_arbiter` 保留各来源计数、权重、裕量和是否需复核。
4. **图例标签**：从逐标签最近邻改为完整代价矩阵 + Hungarian 一对一分配；每条绑定
   保留代价裕量和第二候选，弱标签允许不绑定，避免两条标签占同一条曲线。

对应测试为 `test_curve_tracking_next_layer.py`；全量回归同步加入常驻隧道守护与
固定子域参数测试。必须说明：这些规则已有合成边界与审计契约验证，但尚无独立人工
GT 的“新自动 K / 标签 / IoU 提升”全量数字，不能把旧 v95 oracle-K 分数冒充新规则
收益。

---

## 7. 降级链路与状态语义

### 7.1 曲线提取阶梯

```text
1. 图片存在性检查
2. 语义预判：图型、图例、OCR 刻度
3. Rietveld 模板专项检测
4. K 解析：显式 / 缓存 / Qwen2.5-VL / Qwen3-VL / CV / consensus
5. 轨迹缓存查询
6. 满足条件先走 lite，成功且过 K 门禁则返回
7. Plottracer 自动轴提取
8. trained foreground 备用模型
9. lite 兜底
10. 如果语义预判明确不是 XRD，不强行走 XRD OpenCV 兜底，要求复核
    如果是 XRD 或无法判断，才降级到 analyze_xrd_image 像素峰
```

### 7.2 状态怎么理解

- `ok`：确定性结果可用。
- `degraded`：有可用结果，但缺坐标、走 fallback、曲线数不完全一致或标签绑定不完整，必须看 source、caveat、review_required。
- `needs_review`：有结果，但不能直接当高置信科研结论。
- `partial`：多 item 中部分成功。
- `error`：没有可用结果。
- `insufficient_input`：缺电流、质量、频率轴、比例尺等必要物理输入，拒绝编数。
- `not_trained` / `interface_only`：能力边界，不是计算结果。

降级不是失败，失败不是降级。把 degraded 当 exact，是最容易犯的错。

---

## 8. 代码位置和修改原因

| 路径 | 作用 | 关键改动或看什么 |
| --- | --- | --- |
| `mcp_servers/matcurvs_tool.py` | MatCurvs 总编排，约 1.86 万行 | 缓存、K、语义、OCR、标定、fallback、融合、峰分析、导出、审计。v50c/v70/v73/v93/v95 的主要修复处 |
| `matcurvs_patch/lite_engine.py` | 无权重 CPU 轻量曲线引擎 | 绘图区、颜色、连通域、同色拆分、图框残影、陡峰保护、宽域组件保护 |
| `matcurvs_patch/plottracer_adapter.py` | Plottracer 适配 | 自动轴、Axis YOLO、plot-area rescue、remove-grid、像素索引修正、GPU OOM -> CPU |
| `matcurvs_patch/foreground_engine.py` | 本地 MiT-B3 foreground 推理 | 官方权重缺失时的补位，union 前景 |
| `matcurvs_patch/curve_tracer.py` | adaptive graph / LAB-XY KMeans | 把 union 前景拆成实例 |
| `matcurvs_patch/curve_count_cv.py` | CV 计数信号 | 图例、长跨度、颜色聚类，给 VLM consensus 独立证据 |
| `matcurvs_patch/characterization_priors.py` | 表征规则先验 | XPS 轨道/角色、EIS 边界等 |
| `matcurvs_patch/vision_compat.py` | VLM 兼容和 GPU 探针 | placeholder 兼容、256 MiB 显存完整性门禁 |
| `matcurvs_patch/inference_runtime.py` | 推理稳定性 | 进程内推理锁、CUDA cache 驱逐、context 污染标记 |
| `mcp_servers/curve_tracking_utils.py` | 轨迹追踪工具 | 端点恢复、Hungarian 匹配、交叉共享簇、连接特征、JSON 模型加载 |
| `mcp_servers/pdf_panel_geometry.py` | PDF 图框/panel 切分 | `axis_instance_graph_v1`，排除容器框和网格子框，保留内嵌小图 |
| `mcp_servers/document_tool.py` | PDF/论文工作流 | `panel_segmentation` 诊断、`not_chart` 门禁、`gate_raw_curves` |
| `agent/analyzers/` | 八类图型分析器 | XRD/Raman/XPS/EIS/GCD/CV/UV-Vis/Micrograph，统一 `family_analysis` |
| `agent/chart_analyzer.py` | 图型路由和兼容层 | 保留旧扁平字段，追加 `family_analysis` |
| `agent/xps_analysis.py` | XPS 分峰与面积比 | 背景、峰形、约束拟合、残差 |
| `agent/electrochem_metrics.py` | EIS/GCD/CV 指标 | 频率、电流、质量、支路门禁 |
| `agent/micrograph_fibers.py` | 显微图纤维 | Frangi、Otsu、连通域、长度/宽度/方向 |
| `agent/xrd_phase_match.py` / `xrd_phase_db.py` | XRD 物相匹配 | 本地 CIF 库、残差排序、低 margin 复核 |
| `scripts/train_connection_scorer.py` | P2 连接打分器训练 | 防泄漏、GroupKFold、JSON 导出 |
| `data/models/curve_connection_scorer_v1.json` | 连接打分器权重 | 运行时零 sklearn 依赖，缺失自动回退 |
| `training_runs/l1_foreground_20261210/` | foreground checkpoint | 当前生产权重 |
| `eval/` | 评测报告 | v93、v95、P0/P1/P2、Test100 v97、历史版本和负结果 |
| `agent/tests/test_matcurvs_regressions.py` 等 | 回归测试 | 真实样本、契约、门禁、缓存、负结果 |
| `agent/tests/test_curve_tracking_p0_p1_p2.py` | P0/P1/P2 测试 | 14 个契约测试，覆盖切图、端点、交叉、模型回退、审计 |

---

## 9. 复现命令和单独跑测

### 9.1 基础环境

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python
```

### 9.2 GPU 与运行态

```bash
$PY scripts/check_gpu_memory_integrity.py --json
bash scripts/local_stack.sh status
curl -fsS http://127.0.0.1:8090/ready
$PY scripts/check_mcp_stack.py
```

### 9.3 Hold90 严格冷测

自动 K：

```bash
$PY scripts/evaluate_agent_hybrid_hold90.py --run-id v93_hold90_final --output eval/agent_hybrid_hold90_20261217/v93_hold90_final_20261220.json
```

oracle-K：

```bash
$PY scripts/evaluate_agent_hybrid_hold90.py --no-auto-k --run-id v95_hold90_merged --output eval/agent_hybrid_hold90_20261217/v95_hold90_merged_20261221.json
```

P0/P1/P2 最终：

```bash
$PY scripts/evaluate_agent_hybrid_hold90.py --no-auto-k --run-id p0p1p2_hold90_final --output eval/agent_hybrid_hold90_20261217/p0p1p2_hold90_final_20261221.json
```

历史 `pixel-only` 对照时加 `--pixel-only`，并明确说明它和完整坐标链路不可直接比较耗时。

### 9.4 Test100

```bash
$PY scripts/evaluate_matcurvs_test100.py \
  --base-url http://127.0.0.1:8090 \
  --user-id matcurvs-qa-test100 \
  --reuse-uploads \
  --run-id test100_v97_20261220 \
  --output eval/matcurvs_test100_v97_20261220.json
```

### 9.5 训练连接打分器

```bash
$PY scripts/train_connection_scorer.py
```

训练输出 JSON 到 `data/models/curve_connection_scorer_v1.json`，并打印 GroupKFold 指标。

### 9.6 单测

```bash
$PY -m pytest -q agent/tests/test_curve_tracking_p0_p1_p2.py
$PY -m pytest -q agent/tests
$PY -m pytest -q
```

### 9.7 真实图片 smoke

```bash
$PY scripts/agent_smoke_matrix.py --include-heavy \
  --tools extract_curves extract_curves_precision \
          count_chart_curves count_chart_curves_consensus \
          classify_chart_panel
```

当前故障 GPU 上，`extract_curves` 可以走确定性路径，4 个 Qwen-VL 工具会在加载前以 `gpu_memory_integrity_failed` 安全降级，不崩溃。完整 VLM `status=ok` 只能在健康 GPU 上重新验收。

---

## 10. 大白话面试问答

### Q1：为什么不直接用官方 MatCurvs？

官方只公开代码，没有完整 checkpoint 和 raw40k 数据，直接跑不起来。我们没有假装复现官方，而是把官方当做参考实现，用公开 L1 数据和合成数据微调本地 foreground，再搭 Plottracer、OCR、lite、OpenCV 和多引擎融合的可降级链路。官方 45.8% 和项目分数口径不同，不能直接排名。

### Q2：为什么不能直接让一个 VLM 把曲线全画出来？

VLM 擅长“看有几条、是什么图”，不擅长稳定输出逐像素坐标、物理刻度和可复现的数值。我们让 VLM 只做计数和分类，把坐标、峰位、物相和计算交给确定性工具。VLM 数错 K 会变成 counted K，但不会让它直接编物理量。

### Q3：为什么 foreground 只做 union，不直接做 instance？

官方 foreground 就是 union 监督，查询之间平均两两 IoU 0.9984，多个 query 学同一片前景。我们在小数据上先做 union 前景，再接 adaptive graph 或 KMeans 做实例分离，比强行做 query identity 更稳。Hungarian query 微调只把 LR0.5 从 12.22% 提到 13.33%，没过 gate，没上线。

### Q4：为什么 foreground loss 改成 BCE + Dice + SoftIoU？

真实 train 只有 94 个 panel，细线前景稀疏，单一 SoftIoU 在这么小的数据上容易不稳定和过拟合。BCE 管像素分类，Dice 管区域重叠，SoftIoU 管整体形状。我们保留 official_iou 模式做对照，不是凭感觉堆 loss。

### Q5：合成数据是不是造假？

合成数据不是当真实评测，而是增加风格、遮挡、线型和背景多样性，真实 L1 是 appearance anchor。所有评测 hold90 都是人工 GT，合成数据只进训练，不泄漏到 hold/test。最早还出现过 RNG collision 和坐标不同步的坑，修复后保留了审计和负结果。

### Q6：为什么计数要单独做，不顺便在提取里数？

K 错会导致实例分离全错。Lite 自动 K 只有 21% exact，Qwen2.5-VL 在历史计数测试做到 96%，所以我们把 K 单独成链，并加入 verifier、CV 信号和保守共识。当前 Hold90 端到端自动 K 是 61.11%，还不是 96%，不能混说。

### Q7：LR0.5 / LR0.6 / LR0.7 是什么？

把预测和 GT 曲线画成 5px 宽的线，算单曲线 IoU，再用 Hungarian 一对一匹配。LR0.5 是匹配 IoU 至少 0.5 的 GT 曲线比例，0.6 和 0.7 更严。它不是整图 IoU，也不是模型置信度。

### Q8：现在到底提升了多少？

从 v41 的 panel LR0.5 53.11%、IoU 0.4619，到 v93 的 70.00%、0.562402，v95 在修复后相对 v94 native LR0.5 +1.20pp、LR0.6 +0.93pp、mean IoU +0.0039。P0/P1/P2 在 Hold90 上和 v95 持平，没有回归，真实收益是 PDF panel 切分、端点恢复、交叉身份和独立 K 冲突防漏。不能只说“全面提升”，因为 v95 的 panel LR0.5 和 LR0.7 仍低于 v93。

### Q9：为什么 y 轴还是不行？

x 轴在 v93 和 v95 都是 90/90，y 轴只有 18/90 和 26/90。很多谱图 y 轴没有数字、只有任意单位或强度，OCR 无法可靠恢复。我们宁可输出 `x_real_y_pixel` 或 `pixel`，也不编造绝对强度、积分面积和容量。

### Q10：最大的剩余难点是什么？

自动 K、图例语义、峰位缺少 GT；y 轴标定；长遮挡端点；长时间重合/相切曲线；无坐标框示意图门禁；当前 RTX 3090 显存完整性故障。不是再堆几条规则就能解决的，需要更多带 GT 数据和更稳的实例分割/轨迹模型。

---

## 11. 注意事项和不能说错的话

1. 不要声称官方 checkpoint 已复现：`official_hybrid_enabled=false`。
2. 不要把 v95 说成自动 K 结果：v95 是 `--no-auto-k`。
3. 不要说 v95 在所有指标上超过 v93。
4. 不要把 Test100 的 curve_count_match 95/100 说成 LR 或 IoU。
5. 不要把 96% 的历史 Qwen 计数测试说成当前 Hold90 端到端准确率。
6. 不要把 `degraded` 当 exact，也不要把 `needs_review` 当失败。
7. 不要在当前 GPU 上宣称完整 VLM 成功。
8. 不要把 L2 自动抽取、合成数据、COD 原始资产当成人工真值或已审核物相库。
9. 不要把 PostgreSQL/Redis/MinIO/OIDC 迁移骨架说成已上线。
10. 不要把 `plan_defect_study` 说成当前可用工具，它在 2026-12-20 已撤回。

把这份文档和 `08_AGENT_FOLDER_AND_CALL_CHAIN_CN.md`、`mat_ai_agent_architecture.html` 一起看，就能把“系统链路”和“MatCurvs 为什么这样改”串成一套可讲、可复现、边界清楚的演示材料。
