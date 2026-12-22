# MatCurvs 优化面试材料：数据、模型、链路与后处理

> 2026-12-14 历史运行基线：当时 Agent 接入 34 个工具、`resolve_material`、
> SSE 实时事件和 Mat-AI Studio。当前 2026-12-20 为 7 个 MCP Server / 41 个工具；
> Materials Project 已收敛为 `materials-property:8107` 的内部底层数据 Provider，
> 不再另开 8110 或暴露低层数据库 CRUD 工具。
> 当前状态请以 [04_AGENT_ARCHITECTURE_INTERVIEW_GUIDE.md](04_AGENT_ARCHITECTURE_INTERVIEW_GUIDE.md)
> 为准；以下历史实验数字保留原始实验边界。

配套文档：

- [Agent 与 MCP 工作流](02_AGENT_MCP_WORKFLOW.md)
- [框架代码与使用手册](03_FRAMEWORK_CODE_AND_USAGE.md)

本文既是一份项目 README，也是面试讲稿。目标不是把模块按目录念一遍，而是回答
四个问题：

1. 官方 MatCurvs 已经做了什么，实际使用时会卡在哪里？
2. 我们为什么选择 L0/L1/L2，而不是把所有数据混在一起训练？
3. 每一次模型和链路调整为什么做、结果是多少、为什么有些实验没有上线？
4. 当前结果哪些可以用于论文级数值计算，哪些只能算 degraded/fallback？

## 1. 一分钟项目介绍

MatCurvs 本质上是一个“科学图表转数值数据”的系统：

```text
论文/图片
-> 找图和 panel
-> 判断图表类型
-> 找坐标轴、图例和曲线数量
-> 分割曲线
-> 恢复每条曲线的轨迹
-> 用坐标轴刻度换算物理坐标
-> 输出 JSON/CSV/XLSX
```

官方链路很强，但公开资产并不足以在当前环境完整复现。我们的工作不是假装重训了
官方 checkpoint，而是：

```text
固定官方代码和评测协议
-> 用 L1 leakage-clean hold 做诊断
-> 找到计数、轴几何、实例分离、轨迹连续性和标定的独立瓶颈
-> 用 Plottracer、Axis YOLO、OCR、自适应轨迹和本地模型分别补位
-> 所有替代路径保留 source/status/fallback/caveat/confidence
```

最核心的结论是：

> VLM 可以判断“图里大概有几条线”，但不能直接给出可靠像素轨迹和物理坐标。
> Agent 必须调用确定性工具完成像素、坐标和材料计算，模型只负责规划和解释。

## 2. 官方链路与本项目边界

### 2.1 官方单图链路

```text
chart image
-> Axis YOLO11x
-> Legend YOLO11x
-> Mask2Former-style foreground
-> Qwen curve count
-> LAB-XY KMeans separation
-> per-curve skeleton/polyline
-> axis OCR + calibration
-> extraction.json + XLSX
```

### 2.2 官方 PDF 链路

```text
PDF
-> MinerU / document parsing
-> subfigure YOLO11x
-> Qwen-VL-Max panel classification
-> single-panel extraction
-> optional Qwen-VL-Max judge
```

### 2.3 当前环境的真实边界

公开仓库缺失两个关键 checkpoint：

```text
mask2foremer_q12_d3_h256_best.pt
subfigure_yolo11x_best.pt
```

同时，官方 `raw40k` 训练集的精确组成没有完整发布。因此：

- 官方代码可以作为 reference；
- 不能声称复现官方 foreground checkpoint；
- 不能把 Plottracer、Lite、本地训练模型的结果叫成“官方模型复现”；
- 本文所有替代链路都标记为 alternative hybrid 或 degraded/fallback。

论文给出的 foreground/LR0.5 reference 是 `45.8%`。我们当前替代混合链在固定
90-panel hold 上达到：

```text
panel-mean LR0.5:      48.17%
curve-weighted LR0.5:  53.69%
```

这两个数都高于 `45.8%`，但评测链包含 Plottracer/Axis rescue，不是同一个
checkpoint evaluator，所以面试时应说“替代混合链在固定 hold 协议下达到”，不能
说“超过官方模型”。

## 3. 官方链路的缺点、优化和受益

| 官方链路痛点 | 实际表现 | 本项目优化 | 已验证收益 | 使用边界 |
| --- | --- | --- | --- | --- |
| 自动 K 很弱 | Lite 自动计数 exact K 只有 21% | 引入 Qwen2.5-VL/Qwen3-VL 计数、保守共识和 CV 独立信号 | 100 图 exact K：21% 到 94%；hold 双 VLM 共识 85.56% | 计数正确不等于曲线实例正确 |
| 计数错会放大到整条链路 | K 错后聚类必然错 | 计数缓存、双模型、CV 仲裁、K 失败不默认 `K=4` | 自动 K 实际提取 LR0.5 47.89% | 自动 K 结果仍进入 review |
| 前景 union 不等于 instance | query union IoU 高，但大多数 query 是重复 mask | 自适应图/KMeans 轨迹、instance/embedding/centerline 实验、候选路由 | foreground-only 26.67%；Plottracer-first + adaptive 39.81% | 新 instance 模型只做 routed candidate，没有全局替换 |
| 缺少轴几何会直接跳过图 | L1 中有 29 张图因没有 annotation axis 被跳过 | Plottracer plot-area rescue、official Axis YOLO rescue、`--remove-grid` | 29/29 被恢复；hybrid 39.81% 到 41.33%，再做 raster correction 到 48.17% | rescue 若无数值刻度只能返回 normalized/pixel |
| 多色曲线依赖颜色 | 同色、堆叠、交叉会混线 | 图/轨迹连续性、中心线、候选路由 | adaptive graph 路径优于纯 KMeans | 交叉和同色仍是最难错误域 |
| raster 坐标原点错位 | Plottracer 使用 bottom-left，训练 mask 使用 top-left index | validation 上选择 `(-1,-1)` 像素索引修正 | validation 38.50% 到 45.75%，hold 继续有效 | real coordinate 不做平移 |
| OCR 只解决横轴不够 | x 可读不代表 y 可读 | 每轴独立 tick/单调性/残差/confidence 门禁 | validation x-real 20/20，有 y 刻度样本 3/3 | 没有 y 刻度的图不能报告物理 y |
| 图例会污染曲线轨迹 | legend key 被当成曲线 | Legend YOLO mask 只作用于 Plottracer raster | 7 个有图例 panel：34.52% 到 48.81%，无回归 | 本地 foreground mask 试验无收益，未开启 |
| 子图权重不可用 | 空白切分对复合图不稳 | caption + Axis YOLO panel routing、结构图 caption gate | Figure 8 检出 3/3 panel；结构图误判被拦截 | 不是官方 subfigure YOLO 复现 |
| PDF 解析没有唯一最优工具 | PyMuPDF 快，Docling bbox 多但慢，MinerU Markdown 强但无图片 bbox | 默认 PyMuPDF，Docling/MinerU 可选 | PyMuPDF 1.96s/PDF；Docling 91.76s；MinerU 28.83s | MinerU 不能当 panel detector |
| 官方后处理会改变 baseline | merge/filter 可能删除真实回环或真实坐标 | 官方基线默认关闭 postprocess；替代链显式记录 | baseline 可比，EIS/CV 回环不被误删 | 后处理不能静默用于论文 baselines |
| 长任务同步阻塞 | PDF 提取可达几十秒到数分钟 | 持久化 job + worker + heartbeat + cache | 同图 exact cache 约 1.5～2s | 首次仍受模型和 Plottracer 耗时影响 |
| 结果过大 | job 结果曾约 73KB，完整点集更大 | 分页轮询 `include_result=false`，点集放 artifact | 单图响应约 74KB 到 13KB | 完整数据仍在 CSV/XLSX/JSON |
| 标签类型混淆 | `◇/☆` 物相图例曾被当曲线名 | OCR bbox + 曲线垂直邻近绑定 + 物相图例分离 | XRD 图正确恢复 SnO2@TiO2/GNRs 等三条名称 | 低置信仍回退 `curve_n`，不猜 |
| 置信度不透明 | 只有坐标标定分，没有标签/峰分 | OCR、label binding、curve trace、peak detection 分层 | XRD 样例标签平均 0.7326，峰约 0.62～0.84 | 都是启发式分数，不是概率 |
| 语义升级仍命中旧缓存 | 新标签逻辑可能复用旧 trajectory | 语义版本进入 trajectory cache 指纹 | 旧错误标签自动失效；新缓存同图 1.75s | cache 只在同图、同 K、同配置下复用 |
| 图型指标串模板 | XRD 回答曾出现 Raman D/G | ChartAnalyzer + family-specific answer | XRD 只输出峰位/d-spacing/峰强说明 | 不能推断未观察机制 |

## 4. 数据选择：L0、L1、L2 各自解决什么问题

### 4.1 L0：大规模找图和分类目录

规模：

```text
1,375,165 subfigures
55,763 papers
56 JSON shards
657,428 line charts
```

生成方式：

```text
paper page 200dpi
-> YOLO11x subfigure detection
-> Qwen-VL-Max chart_type + taxonomy
```

L0 有两个分类维度：

- `chart_type`：图长什么样，如 line chart、bar、scatter；
- `taxonomy`：图表达什么，如 Performance、Structural Characterization、DFT。

它的价值是“发现和路由”，不是训练像素 mask：

- 没有原始图片和 panel box 的完整训练闭环；
- 不适合作为 foreground GT；
- 不能提供逐曲线 polyline。

### 4.2 L1：人工曲线真值

规模：

```text
204 panels
455 human curves
25,012 annotated points
114 calibration panels
90 leakage-clean hold panels
```

每条 curve 的基本结构：

```json
{
  "points": [
    {"pixel": [120.3, 240.8], "real": [53.2, 102.7]}
  ]
}
```

`pixel` 是左上角原点的图像坐标，`real` 是坐标轴换算后的值。

L1 的关键统计：

```text
435/455 curves pixel-x strictly increasing
449/455 at least 95% increasing
only 6 curves have obvious nonmonotonic loops
median points per curve: 41
mean: 54.97
range: 5 to 545
```

为什么不能强制按 x 排序：

- EIS、CV 和部分回环曲线天然非单调；
- 强制 x 排序会破坏物理顺序；
- 正确做法是使用人工 polyline 顺序，只有普通谱图才做 ordered-x 插值。

### 4.3 L2：MatDeplot 自动抽取加模型质检

规模：

```text
3,817 panels
8,026 curves
2,344 source papers
```

生成方式：

```text
L0 line charts
-> MatDeplot automatic extraction
-> multimodal LLM judge
-> keep accepted panels
```

它不是人工真值。当前 metadata 主要包含：

```text
curve_id, panel_id, label, n_points, x/y min/max
```

通常没有完整点序列，因此：

- 可以做曲线数量、QA 和泛化测试；
- 不能直接从 metadata 生成 foreground mask；
- 作为伪标签训练时必须使用 A/B/C gate；
- L2 Qwen reasoning 的 scaled 答案继承 L2 误差。

### 4.4 数据泄漏规则

固定规则：

```text
114 L1 calibration -> train/validation
90 L1 leakage-clean hold -> evaluation only
project test 100 -> final generalization only
```

按 article 分组，而不是按图片随机切分。原因是同一论文的绘图风格、字体、颜色和
曲线形态高度相似，随机拆图会把同一篇文章泄漏到训练和验证两侧。

当前 foreground/instance 的 article-disjoint split 为：

```text
94 train panels
20 validation panels
89/90 locked hold panels
train/val/hold paper overlap = 0
```

项目 test 100 与 L2 有重合，所以 L2 被明确排除出 production training。即使
剔除重合 paper closure，L2 仍只是模型生成标签，只能做 auxiliary research。

## 5. 数据生成：为什么不是普通图像增强

### 5.1 Synthetic 的输入不是随机噪声

生成器从 L1 人工 polyline 中提取真实曲线形状，对 panel 坐标做归一化，再重新
渲染成论文风格图表。它同时解决：

- 真实 L1 只有 114 张 calibration 图，数量少；
- 直接重复同一图片只会过拟合；
- 手工渲染可以同时保存精确 pixel polyline 和逐曲线 mask。

生成随机项包括：

```text
1-6 curves
same-color / stacked / mixed / marker-only styles
solid / dashed / dotted / dash-dot
fonts, labels, grid, legend location
DPI, canvas size, JPEG quality, noise, blur
```

`capture simulation` 还可以加入：

```text
perspective warp
random crop
text and arrow overlays
occluders
grayscale
blur/noise/JPEG degradation
```

几何变换同时作用于图像、polyline 和 mask，出界点会被删除。

### 5.2 使用 axes plot crop，而不是整张 figure

旧数据有一个真实负迁移问题：

```text
推理输入 = axes plot crop
旧 synthetic = full figure crop
```

这会让模型学到标题、刻度文字和页边距，与运行时分部不一致。新生成器默认输出
plot crop。修复后 500 张审计：

```text
exact mask / ink support: 98.1%
synthetic foreground ratio: 0.0415
L1 real foreground ratio: 0.0463
```

修复消除了数据格式负迁移，但 union foreground 目标本身已经饱和，没有自动带来
端到端大幅提升。

### 5.3 已生成的数据规模

代表性版本：

```text
foreground_v1_1000:
1,000 charts

expanded clean + capture pilot:
3,000 clean + 1,100 hard capture

foreground_v4_exact_5000_seed2026_v2:
5,000 annotations
14,920 curve instances
557,989 ordered points
all exact masks present

combined corrected synthetic:
7,800 annotations
23,192 curve instances
867,162 points
21,692 exact masks

mixed-source v5 clean:
793 charts
2,329 curves
725 usable source shapes
99.85% exact-mask ink support
```

### 5.4 RNG collision 修复

一次 mixed-source 生成实验出现文件名不同但图片字节完全相同。根因是 seed 混合
时 index 位于高位，随后取模把差异消掉。

错误数据审计：

```text
unique images: 1 / 100
unique shapes: 2 / 100
```

修复为：

```python
seed = int.from_bytes(
    hashlib.sha256(f"sample:{index}:{seed}".encode()).digest(),
    "big",
)
```

所有使用 collision 数据的实验都被作废，保留在磁盘上作为负面审计证据。这个案例
适合面试时说明“数据量不等于数据多样性”。

### 5.5 Source-shape diversity

合成数据最初主要由 203 个 L1 curve shapes 派生。继续重复会增加图片数，却不会
增加形态信息。通过 Mn PDF 的 A_union gated trajectories 扩到：

```text
733 audited training-eligible unique shapes
duplicate shape rate: 0.95%
```

原则：

- synthetic 只负责风格和遮挡多样性；
- 真实 L1 负责 paper appearance anchor；
- 在 source shape 不超过 2,000～5,000 前，不应盲目扩到 40k；
- A_union 是弱轨迹，不是人工 instance truth。

## 6. 模型选择与训练

### 6.1 Foreground 模型结构

替代模型与官方 schema 对齐：

```text
MiT-B3 encoder
-> FPN
-> hidden 256
-> 12 queries
-> 3 Transformer decoder layers
-> union foreground probability
```

官方公开 recipe：

```text
100 epochs
batch 2
image 640
line width 3
real weight 3.0
real repeat 64
lr 1e-4
warmup 5
weight decay 0.05
```

官方 loss 是 union Soft IoU。它没有 query-level identity 监督，所以 query 主要
学到 union foreground，而不是“query 1 对应曲线 1”。

### 6.2 本项目 foreground 训练

默认配置：

```text
frozen ImageNet MiT-B3 encoder
train FPN + decoder + query + mask head
image 640
batch 2
real repeats 8
lr 5e-5
AdamW weight decay 0.05
warmup + cosine decay
```

loss：

```text
0.5 * BCE + 0.3 * Dice + 0.2 * Soft-IoU
```

选择原因：

- 只有 94 real train panels；
- 细线前景占比很低，纯 BCE 容易偏向背景；
- Dice/IoU 对曲线覆盖更敏感；
- 冻结 encoder 控制过拟合和训练成本。

增强：

```text
brightness/contrast/gamma/HSV
blur/noise/JPEG
horizontal flip
small rotation and scale
mask dilation
```

### 6.3 曲线计数模型

100 project-test panels：

| 模型 | Exact K | MAE | VRAM | 适用 |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5-VL-7B | 96% | 0.04 | 15.79 GiB | 质量优先 |
| Qwen3-VL-4B | 94% | 0.14 | 8.32 GiB | 交互延迟/显存优先 |
| Lite auto K | 21% | 1.73 | 低 | 原弱基线 |

运行时：

```text
Qwen2.5 primary
-> Qwen3 verifier/fallback
-> CV legend/long-span/hue independent signal
-> conservative consensus or policy-specific K
```

低显存预检逻辑很重要：24GB GPU 同时加载 9GB 文本模型和 15.8GB 视觉模型会
OOM。交互模式预检失败后快速切 Qwen3，不做长时间静默 offload。

### 6.4 计数策略不是一套 K

| policy | 目标 | 行为 |
| --- | --- | --- |
| `interactive` | latency | Qwen3 优先，Qwen2.5 fallback |
| `lr` | 曲线召回 | Qwen3 + CV audit，LR0.5 49.19% |
| `exact` | exact K/clean export | 双 VLM + CV 保守 consensus |
| `analysis` | 后续计算 | 与 exact 计数相同，再加下游坐标门禁 |

全局 `K-1` 实验把 validation LR0.5 从 45.75% 降到 40.26%，因此被拒绝。

### 6.5 Instance / centerline / embedding 实验

主要事实：

```text
88/90 panels count correct
49/88 correct-count panels still LR0.5 = 0
```

说明瓶颈已经转到 instance assignment 和 trajectory continuity。

尝试过但未上线：

- Hungarian query-instance loss：query 差异增大，但 LR 提升有限；
- embedding head：冻结 mask feature 不足以区分 instance；
- 独立 embedding decoder：有候选价值，但还不能替换 Plottracer；
- 全分辨率 centerline head：model centerline F1 较好，集成到 tracer 后失败；
- crossing repair、gap/spike repair：在 hard subset 无稳定收益；
- SAM2 精修：第一次精修与曲线身份重叠不合格，被 validator 拒绝；
- L2 全量 A-grade 伪标签：instance LR 只到 21.67%，没过 promotion gate。

负结果不是“没做事”，而是证明下一步不能再靠简单加 head、加数据或调 loss。

### 6.6 当前最佳模型级 instance 候选

`embedding_mix725_v2_1e`：

```text
validation LR0.5: 40.17%
validation purity: 89.59%
locked hold89 LR0.5: 34.19%
centerline F1: 25.82%
```

相比旧 v2 hold `31.84%` 提升 `2.35pt`。但它只作为 routed candidate，因为当前
production 88/90 panels 仍主要走 Plottracer/Axis rescue。

## 7. 链路调整：从单模型到混合级联

### 7.1 目标 fallback 顺序与当前默认路径

完整实现保留以下顺序：

```text
0. official complete pipeline
   仅在官方 foreground/subfigure checkpoint 和依赖齐全时启用
1. official-first hybrid
   official axis/legend/separation/calibration
   + local foreground, foreground fraction 和结果质量门禁
2. Plottracer auto-axis
3. Axis YOLO normalized Plottracer
4. detected plot-area normalized + selective remove-grid
5. trained foreground + adaptive graph/KMeans
6. matcurvs_lite
7. OpenCV peak-only
```

当前 `config.json` 中 `official_hybrid_enabled=false`，因此默认运行路径从
Plottracer 开始。official hybrid 的代码和门禁已实现，但本地 foreground 在
官方 valid-region/TTA 契约下质量不稳定，不能作为默认生产路径。这个区分必须
在演示时说清楚。

顺序原则：

- 强路径优先；
- 每一步都做质量门禁；
- 失败原因不吞掉；
- fallback 成功仍标记 `degraded`；
- pixel/normalized 坐标不能冒充 real。

### 7.2 Curve count 之前的 panel 路由

```text
PDF caption
-> non-chart caption gate
-> page/Figure ranking
-> Axis YOLO/panel split
-> Qwen chart classification
-> only line/spectrum panels enter MatCurvs
```

结构图 gate 会拒绝：

```text
antisite structure
transport trajectory
migration pathway
schematic drawing
flow chart
top and side views
```

混合 caption 中如果有 `as a function of`、`curve`、`voltage profile`，仍可通过。

### 7.3 Axis + OCR

严格门禁：

```text
每轴至少 3 个单调数字 tick
confidence >= 0.60
不得使用 synthetic tick
线性拟合残差和单调性都合格
```

双 OCR：

```text
PaddleOCR PP-OCRv5 server primary
-> robust monotonic tick filter
-> RapidOCR comparison
-> choose stricter reliable mapping
```

validation20 结果：

```text
x-real: 20/20
有可见 y 刻度的 full-real: 3/3
normalized x MAE: 0.00265
```

坐标空间有四种：

```text
real              x/y 都是物理量
x_real_y_pixel    只有 x 可计算
pixel             只有像素
normalized        归一化绘图区
```

物理计算必须检查坐标状态，不能只检查“有曲线”。

### 7.4 语义、图例和置信度

最近补充的语义层：

- 保留 RapidOCR 原始分数和 bbox；
- 通过文字框与曲线中位 y 的垂直距离绑定曲线名；
- `◇/☆` 等右上图例归为 `phase_legend`，不参与曲线命名；
- `GNRs (002)` 归为峰注释；
- 公式下标和 OCR 标点做规范化；
- 绑定、曲线追踪、峰检测分别输出 confidence。

绑定分数：

```text
0.65 * OCR confidence
+ 0.35 * vertical proximity
```

低于 0.65 应进入复核；没有可靠候选时使用 `curve_n`。

峰检测分数：

```text
0.45
+ 0.45 * normalized prominence
+ 0.10 * curve trace confidence
```

这些都是启发式可靠性分数，不是概率。

## 8. 后处理与数值分析

### 8.1 曲线导出

每条 curve 保留：

```text
pixel_points
real_points
x_real_y_pixel_points
stats
confidence
coordinate_space
```

导出：

```text
extraction.json
curve_N.csv
curve_N.xlsx
overlay PNG
workflow_summary.json
PDF bundle ZIP
```

### 8.2 ChartAnalyzer

图型：

```text
XPS, Raman, XRD, EIS, CV, GCD, Cycling, UV-Vis
```

确定性指标：

```text
XRD: peak position, d-spacing, Scherrer
Raman: D/G, ID/IG
EIS: high-frequency intercept
GCD/CV: range, extrema
通用: y_at_x, peaks, FWHM, amplitude, argmax
```

QuestionPlanner 根据用户问题决定需要哪些计算，不让 LLM 自己算。

### 8.3 峰拟合

支持：

```text
Gaussian
Lorentzian
Pseudo-Voigt
```

输出 fitted center、FWHM、area、R²。Scherrer 优先使用 fitted FWHM，并记录
`fwhm_source`。低分辨率 JPEG 或采样不足时，FWHM 仍应标记不稳定。

### 8.4 Postprocess 的原则

- 官方 baseline 默认关闭 project postprocess；
- 不默认强制 x 单调，避免删除 EIS/CV 回环；
- merge 时保留 real coordinates；
- 识别官方 `pixel_points/real_points` schema；
- 低置信和像素坐标进入 review queue，不静默删除。

## 9. 性能与缓存

所有关键 cache 使用 image SHA-256：

```text
curve_count_cache.json
calibration_cache.json
semantic_cache.json
trajectory_cache/*.json
```

层次：

```text
首次: 计数 + Plottracer + 标定 + OCR + export
第二次: 命中 count/calibration/semantic
完全相同: trajectory cache
```

实测：

```text
Si 2p first: 46.3s
Si 2p repeat: 19.8-25.2s
exact cache: about 2s
Al 2p first: 43s
Al exact cache: 2.04s
复杂 XRD first: 38.5s
同图 semantic v10 cache smoke: 1.75s
```

semantic version 参与 trajectory fingerprint。修改标签/峰/后处理逻辑后必须 bump
`SEMANTIC_VERSION`，否则会返回历史错误标签。

## 10. 当前指标怎么讲才严谨

可以讲：

```text
100 project test:
Lite auto K exact 21% -> Qwen3 94%

90-panel fixed hold:
Lite oracle-K LR0.5 16.6%
Plottracer-first + Lite 37.4%
+ adaptive graph 39.81%
+ plot-area rescue 41.33%
+ Axis YOLO + raster index correction 48.17%
curve-weighted 53.69%

Qwen2.5 count exact 96%, MAE 0.04
Qwen3 count exact 94%, MAE 0.14

Paddle+Rapid calibration validation x-real 20/20
Legend mask 7-panel LR0.5 34.52% -> 48.81%
Ink-support router hold panel LR0.5 48.17% -> 49.28%
```

不要讲：

```text
“我们复现了官方 45.8% checkpoint”
“48.17% 说明我们的模型比官方强”
“L2 是人工像素真值”
“degraded 结果可以用于任意物理计算”
“自动 K 94% 等价于 94% 的曲线都正确”
```

## 11. 主要代码地图

| 功能 | 文件 |
| --- | --- |
| MatCurvs MCP 和 fallback | `mcp_servers/matcurvs_tool.py` |
| PDF page/figure/panel workflow | `mcp_servers/document_tool.py` |
| 曲线确定性计算 | `mcp_servers/materials_calc.py::analyze_curve_file` |
| 图型分析与 QuestionPlanner | `agent/chart_analyzer.py` |
| synthetic 生成 | `scripts/generate_matplot_synthetic.py` |
| foreground 训练 | `scripts/train_l1_foreground.py` |
| instance/centerline/embedding | `scripts/train_l1_instance.py`, `train_l1_centerline.py`, `train_l1_embedding.py` |
| dataset build | `scripts/build_instance_dataset.py` |
| parser benchmark | `scripts/benchmark_document_parsers.py` |
| count/calibration A/B | `scripts/evaluate_*.py` |
| upstream patch | `matcurvs_patch/` |
| 实验记录 | `docs/EXPERIMENTS.md` |

## 12. 复现入口

启动 Agent 和 MatCurvs MCP：

```bash
scripts/local_stack.sh restart
scripts/local_stack.sh status
```

单图 MCP smoke：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/mcp_client_demo.py
```

PDF chart demo：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/pdf_chart_workflow_demo.py \
  --pdf '<paper.pdf>' \
  --query 'XRD patterns' \
  --material-task peaks
```

合成数据：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/generate_matplot_synthetic.py \
  --output data/synthetic/example \
  --count 100 --seed 42
```

Foreground 训练：

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/train_l1_foreground.py \
  --output training_runs/example_foreground \
  --epochs 2 --batch-size 2 --image-size 640
```

## 13. 面试讲稿：两分钟版本

> 官方 MatCurvs 的完整链路依赖 foreground 和 subfigure checkpoint，但公开资产
> 无法完整复现。我没有把替代模型包装成官方结果，而是固定官方代码和 90-panel
> leakage-clean hold，先做失败分解。数据上区分 L0 路由、L1 人工逐曲线真值和
> L2 模型筛选数据；训练严格按论文分组，90 张 hold 只评测。实验发现 union
> foreground、instance separation、自动计数和 axis calibration 是四个独立
> 瓶颈：VLM 把计数从 21% 提到 94%，但 instance 仍会错；Plottracer-first 加
> adaptive fallback 使 LR0.5 从 16.6% 提到 39.8%，Axis YOLO rescue 和 raster
> 原点修正后达到 48.17%。模型实验里 Hungarian、centerline、embedding 和 L2
> 伪标签都做了严格 A/B，很多没有通过 promotion gate，我不会把负结果包装成
> 收益。最终系统保留 source、fallback、confidence 和坐标空间，只有 real 或
> 明确允许的 x-real 曲线才能进入材料计算。

## 14. 常见追问

### 为什么不直接把整张图交给 VLM？

VLM 擅长语义判断，不稳定输出逐像素轨迹；没有确定性坐标就无法做峰值、FWHM、
Scherrer 或 EIS 计算。

### 为什么计数提升后端到端仍不高？

计数只决定 K。曲线是否被正确分到 K 个 instance、轨迹是否连续、轴是否能标定，
都是独立误差源。

### 为什么不继续增加 synthetic？

source shape 多样性不足时，更多图片只是重复同一几何分布。必须先扩大真实来源
和 instance 标签。

### 为什么 L2 不进入 production？

L2 是 MatDeplot 加 LLM judge 的结果，且与 project test 有重合风险。它适合
auxiliary/pseudo-label research，不适合作为人工真值。

### 为什么 fallback 结果是 degraded？

fallback 改变了精度和适用域。即使图上看起来合理，也必须保留来源和 caveat，
避免用户误以为它是官方 checkpoint 输出。
