# MatCurvs 数据、训练和基线全解释

## 1. 先用一句话理解整个项目

MatCurvs 做的事情可以理解为：

```text
从论文里找图表
-> 判断是不是曲线图
-> 找到坐标轴
-> 找出图中哪些像素属于曲线
-> 判断有几条曲线并分开
-> 把曲线变成坐标点
-> 再用坐标轴刻度换算成真实数值
```

后面的 Agent 不直接“看图猜数值”，而是查询前面生成的曲线数据。

## 2. 什么叫前景模型

“前景”不是摄影里的主体，在这里指：

> 图表绘图区中属于数据曲线的像素。

对于一张曲线图：

```text
前景：
- 蓝线、红线、绿线等数据曲线

背景：
- 白底
- 坐标轴
- 网格线
- 刻度文字
- 标题
- 图例文字和样线
- 箭头、注释、虚线参考线
```

前景模型输入一张裁剪后的图表图像，输出一张与原图同样大小的概率图：

```text
每个像素是“数据曲线”的概率，范围 0~1
```

超过阈值的位置组成前景 mask。

前景模型不负责：

- 判断 Line_1、Line_2 是哪条图例；
- 把多条曲线拆开；
- 把像素变成真实坐标；
- 识别坐标轴文字。

它只回答：

```text
哪些像素像数据曲线？
```

后面还要通过 KMeans、骨架化和坐标标定才能得到最终数据。

## 3. `mask2foremer_q12_d3_h256_best.pt` 是什么

正确文件名是：

```text
mask2foremer_q12_d3_h256_best.pt
```

其中：

- `mask2foremer`：项目里的 Mask2Former 风格模型；
- `q12`：12 个 mask queries；
- `d3`：3 层 Transformer decoder；
- `h256`：hidden dimension 256；
- `best`：验证集最佳 checkpoint。

模型结构：

```text
图表
-> MiT-B3 encoder 提取多尺度特征
-> FPN 融合特征
-> 12 个 query 通过 Transformer decoder 交互
-> 每个 query 输出一张候选 mask
-> 取这些 query mask 的最大概率，形成 union foreground
```

12 个 query 可以理解为“最多准备 12 个候选曲线槽位”，但官方发布训练目标只监督
所有 query 的 union mask，没有监督“query 1 必须对应曲线 1”。

真正把多条曲线分开的仍然是后续 LAB-XY KMeans。

## 4. 官方前景模型是怎么训练的

官方训练配置：

```text
epochs = 100
batch_size = 2
image_size = 640
line_width = 3
max_instances = 14
real_weight = 3.0
real_repeat = 64
learning_rate = 1e-4
warmup_epochs = 5
weight_decay = 0.05
seed = 42
```

输入：

- 图表图像；
- synthetic 数据；
- real 数据；
- 曲线 annotation；
- axis 和 legend 模型用于真实图预处理。

训练时把每一条曲线的 polyline 栅格化成曲线 mask：

- 训练线宽 3px；
- 所有曲线合并成 union binary mask；
- 图像和 mask resize 到 640x640。

官方发布 loss：

```text
12 个 query 的 sigmoid 概率
-> 每个像素取最大概率，得到 union_probability
-> Soft IoU loss:
   1 - intersection / union
```

优点：

- 直接优化前景覆盖率；
- 对曲线只占少量像素的情况比纯交叉熵稳定。

局限：

- 没有 query-level 分类；
- 没有 Hungarian 实例匹配；
- 不显式学习曲线拓扑；
- 多条曲线最终主要靠 KMeans 分开。

checkpoint 选择：

```text
best_on = real
metric = real_binary_iou
```

验证时 mask 阈值使用 0.5；最终推理 pipeline 的 foreground threshold 是 0.25，
两者不同。

官方训练数据本身没有随仓库完整发布。配置名包含 `raw40k`，但不能仅凭名字断言
精确数据组成。可以确认的是：官方发布版不能 turnkey 重训同款 checkpoint。

## 5. 我们准备怎么训练替代前景模型

官方权重没有公开，因此我们训练“架构相同、数据不同”的替代版本。

数据：

- L1 calibration 114 图；
- 85 篇文章；
- 252 条人工曲线；
- 10,639 个标注点；
- 90 leakage-clean hold 完全不参与训练。

以文章为单位划分 train/validation，避免同篇文章泄漏。

训练改进：

```text
MiT-B3 encoder 使用 ImageNet 预训练
冻结 encoder
只训练 FPN、decoder、query 和 mask head
batch 2
640x640
20~30 epochs
```

loss：

```text
0.5 * BCE + 0.3 * (1-Dice) + 0.2 * (1-softIoU)
```

选择理由：

- 官方 checkpoint 不存在，全量训练容易过拟合；
- 114 张真实图数量少；
- 冻结 encoder 可快速稳定训练；
- Dice/IoU 对细曲线比纯 BCE 更合适。

增强：

- 颜色、灰度、背景、线宽；
- JPEG、噪声、模糊；
- 轻微旋转、翻转、缩放；
- 用人工 polyline 重渲染新图。

第一目标与实测：

```text
Plottracer-first + lite fallback LR0.5 = 37.4%
Plottracer-first + 自训练前景 KMeans fallback LR0.5 = 38.61%
Plottracer-first + 自适应轨迹 fallback LR0.5 = 39.81%
Plottracer-first + 缺轴 rescue/remove-grid fallback LR0.5 = 41.33%
Plottracer-first + Axis YOLO + raster index correction = 48.17% panel-mean
同一最终方案 curve-weighted LR0.5 = 53.69%
自训练前景单独使用 LR0.5 = 26.67%
```

第二目标与边界：

```text
论文 checkpoint reference = 45.8%
当前 alternative hybrid 在两个聚合口径都超过 45.8%，但仍不能宣称官方
checkpoint evaluator 复现；比较使用 oracle K
```

## 6. L0 是什么

### 大白话

L0 是“从海量论文里找图表并分类的目录”。

它不是完整图片数据集，而是一份大规模索引。

### 规模

```text
1,375,165 个 subfigure
55,763 篇论文
56 个 JSON 分片
657,428 个 line chart
```

### L0 JSON 是什么

JSON 是：

```json
"<article_sha>_<panel_sha>_<index>.jpg": {
  "file_path": "images/<panel_sha>_<index>.jpg",
  "file_name": "<panel_sha>_<index>.jpg",
  "parent_folder": "images",
  "chart_type": "line chart",
  "data_origin": {
    "first_level": "Experimental Data",
    "second_level": "Performance",
    "confidence": 0.95,
    "reasoning": "..."
  },
  "timestamp": "..."
}
```

### `chart_type` 是什么

它描述图的视觉形式：

- line chart
- scatter plot
- bar chart
- heatmap
- pie chart
- other

作用主要是筛选：后续只处理 line chart。

### taxonomy 是什么

taxonomy 是“图表内容属于哪类科学数据”的分类体系。

一级分类：

- Experimental Data
- Computational Data
- Schematics / Illustrations

二级分类示例：

- Performance
- Structural Characterization
- Microscopy
- Compositional Analysis
- DFT
- MD
- FEM
- Thermal
- Conceptual illustrations
- Process flow diagrams

所以：

```text
chart_type = 图长什么样
taxonomy = 图里的数据是什么意思
```

### L0 是怎么生成的

```text
论文每一页栅格化为 200dpi 图像
-> YOLO11x 检测各个 panel
-> Qwen-VL-Max thinking 分类
-> 输出 chart_type + taxonomy JSON
```

### L0 的关键限制

L0 本身不带原始图片，只有图片路径和 SHA 文件名。因此：

- L0 适合文献路由；
- 不能直接用 L0 JSON 训练前景分割；
- 也不能只靠 L0 训练 subfigure detector，因为没有检测框标注。

## 7. L1 是什么

### 大白话

L1 是“人工很认真画过答案的 204 张曲线图”。

人工不只是说“这里有3条线”，而是把每条曲线逐点描出来。

### 规模

```text
204 panel
455 条人工曲线
25,012 个标注点
90 leakage-clean hold
114 calibration
```

### 每条标注是什么

```json
"Line_1": {
  "points": [
    {
      "pixel": [120.3, 240.8],
      "real": [53.2, 102.7]
    }
  ]
}
```

`pixel`：

- 原图像素坐标；
- 左上角原点；
- y 向下。

`real`：

- 通过坐标轴刻度换算后的物理坐标。

### 有没有独立像素 mask

没有。全部 204 个 JSON 的 `lines` 只包含 `points` 和 `point_count`；
每个点只有 `pixel` 与 `real` 两组坐标。

因此：

- 有序 polyline 是原始人工标注；
- instance mask 只能由 polyline 栅格化得到；
- foreground mask 也只能由所有曲线 polyline 栅格化并合并得到；
- 当前 mask 不是人工逐像素描出的真实笔画宽度。

### Centerline、Instance 和 Embedding 标签怎么构造

Centerline 不需要先画 mask 再 skeletonize。应直接使用有序 polyline：

```text
ordered pixel points
-> 插值长线段
-> 画 1px centerline
-> Gaussian 扩展为 heatmap
```

这样可避免交叉点和 marker 造成 skeleton 多分支，也保留原始点顺序。

Instance mask 可以按每一条 polyline 单独栅格化，例如 3px 或 5px；
重叠区域必须显式标记为 ambiguity/ignore，而不是让后一条曲线覆盖前一条。

Embedding 只在栅格化后的 instance 前景像素上监督，背景和 overlap ignore
区域不参与 pull/push loss。

### L1 有序性统计

```text
455 条曲线
435 条 pixel-x 严格正向单调
449 条 pixel-x 至少 95% 正向单调
只有 6 条明显非单调/回环
每条曲线点数中位数 41，均值 54.97，最少 5，最多 545
```

绝大多数曲线可以直接使用 polyline 顺序作为轨迹顺序。6 条非单调曲线仍保留
原始顺序，不能强制按 x 排序。

少量曲线只有 5～10 个点，尖锐峰附近相邻点距离可能超过 150px。直接画稀疏
heatmap 会产生断开监督，因此长线段必须插值后再生 Gaussian heatmap。

### L1 用途

- 前景模型训练；
- 人工像素评测；
- LR0.5/0.6/0.7；
- Chamfer 和 DTW；
- 真实坐标误差；
- 49 panel rigorous reasoning 的 GT。

### 90/114 为什么这样分

论文要求 leakage-clean：

- 90 张的来源文章不能出现在 L0/L2 训练池；
- 90 张只用于最终评测；
- 114 张用于校准和训练。

不能从90张里挑阈值或训练，否则指标失真。

### 实测 L1

L1 hold 上：

```text
lite LR0.5 = 16.6%
Plottracer成功子集 LR0.5 = 46.3%
Plottracer-first + lite fallback = 37.4%
```

## 8. L2 是什么

### 大白话

L2 是“MatDeplot 已经提取出来、再由强模型质检通过的结果”。

它不是第二个人工逐点标注集。

### 规模

```text
3,817 panel
8,026 条曲线
2,344 篇来源文章
```

### L2 怎么来

```text
L0 中约657K line chart
-> MatDeplot 自动抽取
-> MLLM judge 检查曲线数、形状、范围、伪影
-> 只保留通过检查的3,817 panel
```

预筛选丢弃率约87.31%。

### L2 文件

```text
images/                  图像
metadata.jsonl           panel 级摘要
metadata_curves.jsonl    curve 级摘要
matcurvs_reasoning/      数值推理题
```

本地下载的 `metadata_curves.jsonl` 这条记录只有：

- curve_id
- panel_id
- label
- n_points
- x_min/x_max
- y_min/y_max

没有完整点序列。

因此：

- L2 可以直接做曲线数量统计；
- 可以用 reasoning Q-bank；
- 不能从当前 metadata 直接生成前景 mask；
- 不适合作为像素级监督 GT。

### L2 Reasoning

```text
mr_set_scaled.jsonl: 14,740题，GT来自L2
mr_set_rigorous.jsonl: 188题，GT来自L1人工
```

## 9. L0、L1、L2 的流转关系

```text
55,763 篇论文
    |
    v
L0：YOLO 切 panel + VLM 分类
    |
    +--> 文献规模路由
    |
    +--> 人工抽取 204 panel
             |
             v
            L1：人工逐曲线像素点 + 真实坐标
             |
             +--> 前景监督
             +--> 90 panel 最终评测
             +--> rigorous reasoning

L0 中约657K line chart
    |
    v
MatDeplot 自动抽取 + LLM judge
    |
    v
L2：3817 panel / 8026 curves
    |
    +--> scaled reasoning
    +--> Agent 泛化/伪标签
```

一句话：

```text
L0 是找图；
L1 是人工标准答案；
L2 是高置信模型输出。
```

## 10. 官方和本项目链路对比

### 官方完整链路

```text
PDF
-> MinerU
-> subfigure YOLO
-> Qwen-VL 分类
-> axis YOLO
-> legend YOLO
-> Mask2Former foreground
-> Gemini / Qwen2.5-VL count
-> KMeans separation
-> skeleton
-> PaddleOCR calibration
-> JSON/XLSX
-> optional judge
```

### 当前替代链路

```text
图表
-> Qwen3-VL 输出 K
-> lite_engine 或 Plottracer
-> 像素折线
-> 有轴信息时做标定
-> 无轴信息时明确标记 pixel-only
```

### 各基线具体做什么

| 基线 | 训练/来源 | 负责什么 |
| --- | --- | --- |
| Axis YOLO11x | 官方 fine-tune | 找图框和轴 |
| Legend YOLO11x | 官方 fine-tune | 找图例和干扰区域 |
| Subfigure YOLO11x | 官方 fine-tune | 从复合图找 panel |
| Mask2Former foreground | 官方训练 | 找曲线像素 |
| Gemini count | 托管模型 | 数曲线 |
| Qwen2.5-VL count | 官方本地计数条件 | 数曲线 |
| Qwen3-VL count | 我们新增 | 数曲线，94% |
| lite_engine | 我们新增 | 无权重像素 fallback |
| Plottracer | 开源工具 | 直接数字化折线 |

## 11. 为什么当前收益来自计数而不是前景

100张 test：

```text
lite 自动 K：21%
Qwen3 K：94%
Qwen3 K + lite 分离：76%
```

解释：

1. 数错曲线，后面一定分错；
2. Qwen3 把计数拉高后，最终还损失18个百分点；
3. 损失发生在 LAB-XY KMeans 和 component filtering；
4. 因此优化顺序应该是先计数、再分离、再前景。

不过 L1 LR 结果证明前景仍有明显提升空间：

```text
lite LR0.5 = 16.6%
Plottracer/hybrid = 37.4%
Plottracer + 自训练前景 + 自适应轨迹 fallback = 39.8%
自训练前景单独 = 26.7%
Axis YOLO rescue + raster index correction（panel-mean） = 48.17%
官方 checkpoint reference = 45.8%
```

因此最终路线需要同时解决 foreground 和 separation，而不是只换一个计数器。
自训练模型的价值在于接管 Plottracer 失败样本，而不是单独替代完整管线。

## 12. 官方数据角色与本项目实际使用的区别

### 官方角色

| 数据 | 生成方式 | 是否人工真值 | 官方主要用途 |
| --- | --- | --- | --- |
| L0 | 论文页面 200dpi → YOLO11x 子图检测 → Qwen-VL-Max 分类 | 否 | 子图路由、chart type/taxonomy 筛选 |
| L1 | 204 张图逐曲线人工像素 polyline + 坐标轴真实值 | 是 | 90 张 leakage-clean hold 上评测 LR0.5 |
| L2 | L0 line chart → MatDeplot 抽取 → 多模态 LLM judge | 否 | 大规模 real-coordinate 数据、QA 和下游评测 |

L2 不是 Google DePlot 的输出，也不是人工标注。它是 MatDeplot
（Mask2Former + 5D LAB-xy KMeans + axis calibration）的模型输出，再由
多模态 LLM 按曲线数量、形状、轴范围和 artifact 进行筛选。

### L2 Reasoning 的真实来源

```text
mr_set_rigorous.jsonl: 188 题，gt_source=L1_manual
mr_set_scaled.jsonl:  14,740 题，gt_source=L2_curated
```

因此 scaled QA 的答案继承 L2 抽取误差，不应视为人工 GT；
Rigorous QA 的答案来自 L1 人工曲线。

### 本项目实际训练用途

本项目没有 L0/L2 完整训练集和官方 foreground checkpoint，因此采用替代
训练，必须与官方训练分开记录：

```text
官方论文模型：
  完整 raw/synthetic/real 训练数据未随 checkpoint 完整发布

本项目替代 foreground：
  L1 calibration 114 panels
  → article-disjoint 94 train / 20 val
  → 94 real panels + 从这些 polyline 重渲染的 912 synthetic panels/epoch
  → 90-panel leakage-clean hold 只评测
```

L1 calibration 的 252 条曲线、10,639 个点参与替代训练；90-panel hold
包含 203 条曲线、14,373 个点，只用于最终评测。这里的“在 L1 上训练”
是因为官方 checkpoint 缺失，不代表官方 paper 用 L1 训练 checkpoint。

L0 和 L2 最初没有进入 foreground 训练。后续 L2 只做过小规模伪标签实验：
32 张中筛出 22 A / 10 B，其中 20 个 A 级训练样本加入 Centerline 后
没有提升，因此没有进入当前运行时。

