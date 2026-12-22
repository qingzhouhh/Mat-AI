# P0 / P1 / P2 优化闭环记录（2026-12-20）

本轮目标是按正确性、材料语义、平台数据治理三个优先级收口 MatCurvs 与 Mat-AI 的现存问题。所有规则都要求通用、可审计、可回归；不使用文件名、样本 hash 或固定坐标做单样本特判。

## 1. 版本与边界

```text
mcp_servers/matcurvs_tool.py
SEMANTIC_VERSION    = 42
CALIBRATION_VERSION = 21
```

版本号变化会进入轨迹/语义缓存键，旧规则缓存不会冒充新结果。降级结果继续保留 `source / fallback / degraded / review_required / review_reasons`；没有真实坐标轴时，不生成物理结论。

## 2. P0：正确性与曲线连续性

### 2.1 曲线颜色采样不再被邻域彩线污染

旧逻辑会在每个轨迹点的 3×3 邻域里汇总所有像素，黑色总包络与红/蓝拟合组分重叠时，邻域中的彩色像素会把黑线误标为彩色。

现在 `_curve_color_class` 的规则是：

1. 每个轨迹点只选当前邻域中最暗的线芯像素；
2. 每个轨迹点贡献一次颜色投票；
3. 按整条轨迹统计黑/灰、彩色、回退中位色；
4. 保持保守判定，不把轻微抗锯齿色当成独立曲线色。

回归结果：

```text
d7b12616: curve 1=blue, curve 2=red, curve 3=black
8175bfa3: curve 1=red,  curve 2=blue, curve 3=black
166b0596: curve 1=red,  curve 2=green
```

### 2.2 OCR 标签“瞬移段”修复与审计

Plottracer 骨架可能从真实曲线跳到 OCR 标签或另一条曲线，再跳回来，形成看似尖峰、实际是文字污染的异常段。本轮新增：

```text
_teleport_jump_indices
_repair_curve_teleport_artifacts
_repair_curves_teleport_artifacts
```

修复只在同时满足以下条件时触发：

1. 一条曲线至少出现两次明显内部瞬移；
2. 被删除的中间段大部分位于 OCR 文本框内；
3. 该段明显偏离前后可见段之间的直线桥接；
4. 曲线整体基本单调，且不是 marker-only；
5. 删除异常段后仍保留足够轨迹，并只在中间缺失处做线性桥接。

真实曲线正常穿过文字标注、只有一次陡峭折线时不会命中。每次修复都写入审计字段 `teleport_repair`，并在 `evidence_fusion.teleport_repairs` 保留汇总。

`d7b12616` 冷缓存验证：

```text
status=ok
n_curves=3
coordinate_space=x_real_y_pixel
x_axis_calibrated=true, x=526–536 eV, x confidence=0.9299
colors=[blue, red, black]
labels=[拟合组分 1（O lattice）, 拟合组分 2（O active）, 总包络]

总包络修复:
  original_points      335
  repaired_points      370
  dropped_segments     2
  dropped_points       38 + 25 = 63
  bridged_gaps         2
  interpolated_points  98
  segment 1: text_overlap=1.0, bridge_deviation=123.766 px
  segment 3: text_overlap=1.0, bridge_deviation=108.182 px
```

overlay 目视确认：总包络连续，不再冲入 `O lattice / (53.6%) / O active` 标签区。

### 2.3 真实样本回归中的 P0 修复

- `bf6f2f3c..._3.jpg`：x/y 轴均完成真实标定，`coordinate_space=real`，1 条曲线；
- `fe99ac54...`：由旧版错误 2 条恢复为 1 条；
- `8175bfa3..._2.jpg`：保持 3 条曲线、x 轴 10–80；
- `166b0596..._4.jpg`：保持 2 条曲线、x 轴 392–412；
- `b880b52f..._1.jpg`：仍维持原有的 x 轴未标定降级，本轮没有因颜色/瞬移规则产生回归。

## 3. P1：XPS 语义与实验图可用性

### 3.1 XPS 化学态 OCR 清洗

新增通用清洗规则，修正高频 OCR 粘连：

```text
Olattico -> O lattice
Oactive  -> O active
```

仅处理符合化学态/晶格氧上下文的字符串，不修改普通材料名或任意英文单词。

### 3.2 Survey 多曲线样品名绑定

`_bind_xps_survey_sample_labels` 改为：

- 按曲线颜色族和近邻关系绑定同一颜色样品名；
- 过滤低置信 OCR 噪声和短碎片；
- 允许同一样品名旁的关键条件片段作为辅助信息；
- 单曲线 survey 保持保守，不强行绑定。

这样可以避免多曲线 XPS 中按 OCR 行序随机配对，也避免把 `MMn` 这类噪声当成样品名。

### 3.3 分峰角色、化学态提示与去重

- 从曲线几何和颜色恢复 `拟合组分 / 总包络 / 基线` 角色；
- 化学态 OCR 标签只匹配唯一最近邻的拟合组分峰，不重复赋给多条曲线；
- 总包络和拟合组分保持不同角色，不把峰高直接当作积分面积；
- 相关字段进入单曲线输出：`role_binding / color_class / curve_role_breakdown`。

### 3.4 曲线首尾轴线伪影清理

`_trim_curve_endpoint_artifacts` 只删除曲线首尾贴近图框/轴线、呈连续平直贴边的伪影段；真实边缘峰有连续高度变化，不会被截掉。测试覆盖“平直基线伪影应删”和“真实边缘峰应保留”两种边界。

## 4. P2：平台审计与文档一致性

### 4.1 审计字段进入单曲线 JSON

`_summarize_curve_list` 现在透传 `teleport_repair`。此前该信息只在全局 `evidence_fusion` 中可见，调用方看单条曲线时无法知道它是否经过修复。新增契约测试锁定：

```text
summarized[0]["teleport_repair"] == 原始修复审计
```

### 4.2 COD 原始资产审计

新增 [COD_RAW_ASSET_AUDIT_20261220.md](COD_RAW_ASSET_AUDIT_20261220.md)，并同步更新：

```text
data/datasets/cod/XRD_README.md
data/SOURCES.md
scripts/prepare_cod.py 的说明与生成 README 文本
```

核心结论：

- XRD `.pt` 是 `1000×4500 float32` 的已归一化强度矩阵，没有 2θ 轴/步长元数据，且有 9 条全零行；
- `crystallography_dict.json` 实际是 44,580 行俄英段落翻译 JSONL，不是纯术语表，也没有结构化晶胞/峰位字段；
- 两个文件目前只记录 HF 镜像来源名，本地没有上游许可证正文；训练、再分发和对外服务前仍需许可证审计；
- 原始资产不修改，不静默删除零行，不把文献翻译语料当成已审核物相库。

### 4.3 工具计数文档口径统一

当前唯一注册表 `deploy/mcp_registry.json` 实测：

```text
materials-literature  2
materials-property    3
materials-structure   3
materials-calc       13
materials-document   10
matcurvs              6
materials-eln         4
total                41  (7 MCP servers)
```

2026-12-20 后续撤回未成熟的空位/缺陷入口 `plan_defect_study` 后，当前口径为
`7 MCP servers / 41 tools`；`materials-calc` 保持 13 个工具。历史评测结果只保留
其当时数字，不拿来冒充当前配置。

## 5. 真实样本闭环结果

验证命令均使用 `MATCURVS_DISABLE_TRAJECTORY_CACHE=1` 与独立 `MATCURVS_CACHE_ROOT`；输出写入 `/tmp` 隔离目录，验证后清理，不污染项目 artifact。

| 样本 | 状态 | 坐标空间 | 曲线数 | x 轴范围 | 颜色 | 耗时 |
| --- | --- | --- | ---: | --- | --- | ---: |
| `d7b12616..._2.jpg` | ok | x_real_y_pixel | 3 | 526–536 eV | blue / red / black | 约 12 s |
| `8175bfa3..._2.jpg` | ok | x_real_y_pixel | 3 | 10–80 | red / blue / black | 3.12 s |
| `166b0596..._4.jpg` | ok | x_real_y_pixel | 2 | 392–412 | red / green | 11.75 s |
| `b880b52f..._1.jpg` | degraded | pixel | 1 | 未标定 | blue | 12.41 s |
| `fe99ac54..._1.jpg` | ok | x_real_y_pixel | 1 | 0–100 | black | 16.35 s |
| `bf6f2f3c..._3.jpg` | ok | real | 1 | 0–2500 | green | 1.67 s |

`b880b52f` 的 degraded 是既有边界：坐标轴 OCR/定位不足，旧输出同样为 degraded；保留为真实限制而不是强行编造 x 轴。

## 6. 测试与验收

```text
定向：test_matcurvs_p0_contracts.py + test_matcurvs_p1_contracts.py + 早退门禁用例
结果：118 passed

全量：/root/autodl-tmp/local-llama/venv/bin/python -m pytest -q agent/tests
结果：533 passed, 4 warnings, 0 failed（17.51 s）
```

4 条 warning 分别为 Starlette `anyio.abc.BlockingPortal` 弃用提示、SMACT 氧化态数据来源提示，以及两条 pymatgen CIF 坐标舍入提示，均不是本轮功能失败。

## 7. 仍存在的限制与下一步

1. `b880b52f` 类低质量轴图仍需人工/更强 OCR 或更强的轴线恢复，当前明确维持 degraded；
2. `x_real_y_pixel` 的 y 轴没有数字刻度时只能表示相对强度/pixel y，不能计算绝对强度、积分面积或价态比例；
3. 复杂多曲线图仍有极少数 OCR 框重叠、同色线交叉和 mark 点与线粘连场景，需持续用通用规则和真实回归扩充；
4. COD `.pt` 缺少 2θ 网格和许可证证据，尚不能直接作为 XRD 曲线训练/推理库；
5. 本轮完成的是功能/契约/真实样本闭环与完整单测，不把未重新跑的 Hold-90/Test100 数字写成新指标。

## 8. 2026-12-21：P0/P1/P2 续做与 Hold90 冷测收口

本轮继续按 **P0 正确性 → P1 身份连续性 → P2 轻量学习排序** 推进，所有规则都保持通用，不使用文件名、样本 hash 或固定坐标做单样本特判。

### 8.1 P0：PDF 复合图切分与端点恢复

#### PDF 轴实例切分

`mcp_servers/pdf_panel_geometry.py` 与 `mcp_servers/document_tool.py` 的切图入口继续使用 `axis_instance_graph_v1`：

1. 先检测独立坐标框，排除外层容器框和贯穿网格子框；
2. 把示意图内嵌的小图表作为独立坐标实例保留；
3. 对左右/上下 panel 使用中点切分；
4. `_segment_figure_panels(..., diagnostics_out=...)` 输出 `selected_source`、`axis_instance` 候选数量、YOLO 框数和 whitespace 框数；
5. figure manifest 新增 `panel_segmentation`，让调用方能看到实际切图路由和失败原因，不再只有最终 panel 数。

真实 PDF 样本 `data/papers/625af88855a624bf/figures/page_0014_figure_5_render.png` 验证结果：

```text
route: axis_instance_graph:6
panel_count: 6
axis_instance.method: axis_instance_graph_v1
candidate_frame_count: 12
selected_frame_count: 6
score_cutoff: 0.7955
axis_yolo_box_count: 2
whitespace_box_count: 2
```

输出不再把示意图和内嵌图表合并成一个大 panel，也不会把外层容器误当成曲线坐标框。

#### 曲线端点恢复

`curve_tracking_utils.recover_curve_endpoints()` 已接入 `_trace_mask_tracks()`：

- 只从当前轨迹端点向外寻找**同一颜色组 mask** 的短连续证据；
- 扩展距离有上限，不把曲线强行推到图框边界；
- 竖直轴线、网格线和明显长缺口作为 barrier，不允许跨线重新接错；
- 没有同色证据或曲线过短时返回原轨迹，不补造坐标；
- 每条 track 写入 `endpoint_recovery`，记录 `front/back` 的 `applied`、`recovered_px`、`confidence` 和 `reason`。

`tracking_assignment` 与 `endpoint_recovery` 现在也会通过 `_summarize_curve_list()` 进入最终曲线摘要，便于对单条输出做审计。

### 8.2 P1：全局匹配、交叉共享簇与独立模型冲突升级

#### Hungarian 全局轨迹匹配

`_trace_mask_tracks()` 已放弃贪心最近邻配对，改用带显式 unmatched dummy 的 Hungarian 分配：

1. 用轨迹当前速度和列间距预测下一位置；
2. 匹配成本综合位置误差、速度变化、颜色距离和 P2 连接分数；
3. 两条轨迹在交叉处命中同一合并簇时允许共享该簇，但各自保持交叉前速度，不生成第三条伪轨迹；
4. 两簇重新分开后按速度和全局匹配恢复身份，避免交叉后交换曲线 ID；
5. 黑/灰中性色曲线作为同一颜色组处理，不用 L 通道亮度差异误判成不同颜色；
6. 未匹配簇仍可开启 provisional track，后续由跨度、点数和覆盖率过滤噪声碎片。

每条轨迹写入：

```json
{
  "tracking_assignment": {
    "schema_version": "matcurvs/track-assignment/v1",
    "method": "hungarian_velocity_with_shared_crossing",
    "connection_model_used": true
  }
}
```

#### 独立 instance router 计数冲突升级

全量 Hold90 对差发现：89 个 panel 与旧版完全一致，只有 1 个 panel 因 Plottracer 几何质量门通过而停在 `plottracer`，但独立 instance router 同时报：

```text
RuntimeError: instance curve count mismatch: 1/2
```

该面板旧版走 `trained_foreground`，native LR0.5=1.0；新路径直接接收 Plottracer，LR0.5 降到 0.5。

新增通用规则 `_instance_router_requires_foreground_rescue()`：**仅当独立实例模型出现曲线数 K 冲突时**，才把 Plottracer 结果视为证据不足，升级到下一级 trained-foreground；普通实例路由失败、GPU 错误或分数未达阈值不会触发这条昂贵重跑。复跑该面板后恢复为 `trained_foreground`，2/2 条曲线、LR0.5/0.6=1.0，耗时 14.6 s（模型已热时）。

这不是按面板特判，而是“几何追踪通过 + 独立实例模型计数冲突 → 不直接交付”的通用一致性规则。

### 8.3 P2：轻量连接打分器训练与运行时接入

新增脚本：

```text
scripts/train_connection_scorer.py
```

产物：

```text
data/models/curve_connection_scorer_v1.json
```

训练数据只来自 `data/model_datasets/l1_instance_v2/train_manifest.json`，同时读取 hold manifest 和 `leakage_clean_hold.txt` 排除 `hold/hold90/test/locked_hold` 样本；按论文 `paper_id` 做 GroupKFold，避免同一论文泄漏到训练折和验证折。

特征共 8 个，均由轨迹几何/颜色关系直接计算：

```text
bias
dy_norm
direction_mismatch
gap_norm
curvature_mismatch
color_delta_norm
width_delta_norm
overlap_fraction
```

模型使用 `LogisticRegression(class_weight="balanced", C=0.05)`，权重裁剪到 ±8，并将原始特征尺度的权重与 intercept 写入 JSON；运行时不需要加载 sklearn。

训练与分组交叉验证结果：

| 项目 | 数值 |
| --- | ---: |
| 输入面板 | 94 |
| 实际使用面板 | 61 |
| 使用论文 | 46 |
| 正样本 | 6,547 |
| 负样本 | 1,458 |
| 源码图过渡 | 6,625 |
| Grouped-CV accuracy | 0.894066 |
| Grouped-CV ROC-AUC | 0.917943 |
| Grouped-CV AP | 0.970651 |
| Grouped-CV log-loss | 0.322628 |
| 默认确定性 scorer ROC-AUC | 0.911819 |

运行时由 `load_connection_model(cfg["curve_connection_scorer_model"])` 加载并传入 `_trace_mask_tracks()`。模型缺失、JSON 非法、schema 不匹配、特征数不符、权重/截距非有限值时，自动回退确定性权重；最终结果通过 `connection_model_used` 标出是否实际使用模型。

### 8.4 验证结果

#### 编译与测试

```bash
/root/autodl-tmp/local-llama/venv/bin/python -m py_compile \
  mcp_servers/curve_tracking_utils.py \
  mcp_servers/matcurvs_tool.py \
  mcp_servers/document_tool.py \
  mcp_servers/pdf_panel_geometry.py \
  scripts/train_connection_scorer.py

/root/autodl-tmp/local-llama/venv/bin/python -m pytest -q \
  agent/tests/test_curve_tracking_p0_p1_p2.py
# 14 passed

/root/autodl-tmp/local-llama/venv/bin/python -m pytest -q
# 708 passed, 5 warnings, 21 subtests passed
```

12 个 P0/P1/P2 核心测试加 2 个审计/升级测试，覆盖：双图轴切分、容器与网格排除、PDF 路由诊断、端点短恢复、轴线 barrier、无同色证据不扩展、交叉共享簇、交叉后不换 ID、未匹配簇处理、模型非法值回退、hold 泄漏排除、分组训练以及摘要审计透传。

#### Hold90 冷启动对比

评测使用隔离冷缓存：每个 panel 使用独立 `MATCURVS_CACHE_ROOT`，设置 `MATCURVS_DISABLE_TRAJECTORY_CACHE=1`，并加 `--no-auto-k` 聚焦 oracle-K 的曲线结构；`pixel_trajectory_cache_hits=0`，冷缓存隔离校验 90/90 通过。最终报告由三片完整冷测和修正面板隔离复跑合并生成。

| 指标 | 旧版 v95 | P0/P1/P2 收口 | 变化 |
| --- | ---: | ---: | ---: |
| valid / errors | 90 / 0 | 90 / 0 | 持平 |
| native LR0.5 (panel) | 69.72% | 69.72% | 0.00pp |
| native LR0.6 (panel) | 49.57% | 49.57% | 0.00pp |
| native LR0.7 (panel) | 24.52% | 24.52% | 0.00pp |
| native 曲线加权 0.5/0.6/0.7 | 71.92% / 52.22% / 29.06% | 71.92% / 52.22% / 29.06% | 0.00pp |
| native mean IoU | 0.5621 | 0.5621 | 持平 |
| range LR0.5 (panel) | 58.59% | 58.59% | 0.00pp |
| range LR0.6 (panel) | 35.44% | 35.44% | 0.00pp |
| range LR0.7 (panel) | 9.26% | 9.26% | 0.00pp |
| range 曲线加权 0.5/0.6/0.7 | 59.11% / 37.44% / 9.85% | 59.11% / 37.44% / 9.85% | 0.00pp |
| range mean IoU | 0.5075 | 0.5075 | 持平 |

结论：新增的 P0/P1/P2 规则在这套 90-panel oracle-K hold 集上没有造成净回归；第一轮唯一回退面板已由独立模型冲突升级规则恢复。Hold90 没有自动 K、图例标签和峰位真值，因此这些指标不计入本轮结论；P0/P1/P2 的结构收益主要由合成边界测试和交叉场景回归验证。

正式报告路径：

```text
eval/agent_hybrid_hold90_20261217/p0p1p2_hold90_final_20261221.json
```

### 8.5 仍存在的边界

1. 端点恢复只利用短的、可见的同色像素证据；长遮挡或完全出界部分仍不能重建；
2. 多轨迹长时间重合/相切仍是难点，当前 shared cluster 主要保证短交叉窗口不换 ID、不生成第三条曲线；
3. PDF panel 切分依赖可检测的坐标框；无坐标框的纯示意图应由定量门禁拒绝，而不是强行抽取；
4. P2 是轻量 pairwise logistic scorer，训练样本仍受 L1 已标注面板规模限制，不能替代更高层实例分割模型；
5. Hold90 当前缺少自动 K、图例语义和峰位 GT，因此不能据此声称端到端准确率提升。

### 8.6 2026-12-21 next-layer：遮挡桥接、相切身份、自动 K 与标签全局绑定

在既有 P0/P1/P2 基础上又固化四类通用规则：

1. `merge_occluded_track_segments()` 只合并几何连续、斜率兼容且走廊内没有竞争轨迹
   的同色片段；缺口点线性插值并写入 `occlusion_bridges`、`gap_px`、`residual_px`。
2. `resolve_tangent_identity_switches()` 在相切/交叉窗口后比较交换前后双侧线性外推
   代价，只有显著降错才交换尾部，并记录 `tangent_identity_repairs`。
3. `arbitrate_curve_count_candidates()` 以独立 lite 像素轨迹为主证据；至少两个独立
   辅助来源一致且裕量足够时才允许覆盖自动 K，返回 `auto_k_arbiter` 与
   `count_evidence`。
4. `assign_labels_to_curves()` 用带 unmatched dummy 的 Hungarian 做完整标签—曲线
   一对一匹配，输出 unmatched 集合、候选裕量，防止重复占用曲线。

对应定向测试在 `test_curve_tracking_next_layer.py` 与 `test_tunnel_daemon.py`；
本轮全量回归为 `727 passed, 5 warnings, 21 subtests passed`。这些规则尚无独立
人工 GT 的全量自动 K / 标签 / IoU 提升数字，不能拿旧 oracle-K 指标替代。

### 8.7 2026-12-21 后续审计：规则触发与基线判据

后续带埋点的 Hold90 全量冷测确认：当前 90 个 panel 没有进入
`_trace_mask_tracks()`，因此遮挡桥接、相切身份、端点恢复、连接评分和
Hungarian 分配在上述 203 条曲线上的触发数均为 0。自动 K arbiter 被调用
90 次但没有发生 override。本轮全量回归为 `738 passed, 5 warnings,
21 subtests passed`。完整基线、当前指标、拒绝晋升原因与复跑命令见
[MATCURVS_REGRESSION_GATE_AND_ABLATION_CN.md](MATCURVS_REGRESSION_GATE_AND_ABLATION_CN.md)。

