# MatCurvs 适配、优化和评测

本文说明 `matcurvs_patch/` 对上游改了什么、在线上链路里加了什么、效果如何，以及还有哪些问题。这里的“补丁”有两类：

1. 直接修改上游 MatCurvs 源码的 diff，在 `matcurvs_patch/upstream/`；
2. 项目新增的适配器、确定性规则、模型和运行保护，在 `matcurvs_patch/`。

公开仓库只保留线上会用到的模块和被调用的依赖。试过但没有进入线上链路的方案，只在本文记录结论，方便以后复现实验时参考。

## 0. 组件和模型文件

### 0.1 运行时组件

| 组件 | 是否在 Git 中 | 做什么 |
| --- | --- | --- |
| `matcurvs_repo/` | 否 | 上游 MatCurvs / MatDeplot 源码 checkout，当前固定提交 `ee46694`；可选安装 |
| `matcurvs_patch/` | 是 | 适配官方 stage/schema、确定性规则、接口保护、模型定义和两个上游 diff |
| `mcp_servers/matcurvs_tool.py` | 是 | 对外提供 6 个 MatCurvs MCP 工具，负责降级路由和 artifact 返回 |
| Agent Core / CLI / REST / Codex | 是 | 调用 MCP 工具并保存任务、Trace、结果与人工复核状态 |

调用关系：

```text
Agent Core / CLI / REST / Codex
  -> mcp_servers/matcurvs_tool.py
  -> matcurvs_patch（线上适配、规则、降级和检查）
  -> 可选 matcurvs_repo / Plottracer / OCR / 本地视觉模型
  -> ToolEnvelope + JSON/CSV/XLSX/overlay artifact
```

`matcurvs_repo` 不在时，工具仍可走 Plottracer、轻量引擎、OCR 和 OpenCV 路径，但会标明来源和降级原因，不会把结果写成官方 checkpoint 输出。完整安装与启动命令见 [操作与 Harness 接入指南](../../docs/OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

### 0.2 代码和模型的来源

| 文件 / 数据 | 来源与状态 | 本地怎么用 |
| --- | --- | --- |
| 上游 MatCurvs 代码 | MIT，固定提交 `ee46694` | 单独 `git clone`，不复制进本仓库 |
| 公开预训练模型 | Qwen3-14B、Qwen3-VL、Qwen2.5-VL、Qwen3-Embedding、BGE reranker | 按 `deploy/model_assets.manifest.json` 的仓库和版本下载 |
| 官方 foreground checkpoint | `mask2foremer_q12_d3_h256_best.pt` 上游 code-only 仓库没有提供 | 在 manifest 里登记为 `not_bundled`；当前用项目训练的替代 checkpoint，并标明降级 |
| 官方 subfigure checkpoint | `subfigure_yolo11x_best.pt` 上游 code-only 仓库没有提供 | 在 manifest 里登记为 `not_bundled`；当前用面板切分和绘图区规则替代 |
| Axis / Legend 与项目模型 | [qingzhouhh/Mat-AI-model · main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main) 页面根目录列出 | 下载到 `models/` 与 `data/models/`，通过 manifest 校验 |
| 训练数据、raw40k 与上游 base weights | 不在源码仓库中；上游 README 有数据集信息 | 使用者自行获取，并确认访问、许可和训练来源 |
| 训练与实验产物 | `training_runs/` 不进 Git | 只在本机训练或评测时使用 |

权重和数据集不放进源码 Git，因为体积大，而且分发许可和来源要单独管理。每个文件的输入输出、在线上链路里的作用和缺失时的降级行为见 [模型准备与校验](../../docs/MODEL_ASSETS_CN.md)。

### 0.3 模型目录与校验

路径以项目根目录为准：`models/` 可以指向外部权重盘，`training_runs/` 放实验 checkpoint，`data/models/` 放小型 JSON 模型。推理程序不需要放进 `models/`。

项目模型文件列在 [Mat-AI-model main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main)，推荐用仓库脚本按固定版本下载并放好：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile project_models --json
```

下载完成后校验路径、大小和已登记 SHA-256：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json
```

如果 `models/` 是指向外部权重盘的软链接，下载或校验时加 `--external-models-dir /path/to/real/models`。公开上游模型的仓库和版本由 manifest 固定；访问不了 `huggingface.co` 时，可以只对公开模型下载设置 `HF_ENDPOINT=https://hf-mirror.com`。模型缺失或校验失败时应显示 `missing`、`degraded`、`unavailable` 或 `not_trained`，不能编造结果。

## 1. 能复现什么，指标怎么看

当前配置是 `official_hybrid_enabled=false`，线上链路由“官方 stage/schema 适配 + 项目替代引擎 + 流程编排”组成。因此要区分下面几类结果：

| 目标 | 现在能否复现 | 前提 |
| --- | --- | --- |
| API、MCP、任务编排、降级与人工复核 | 能 | 安装依赖并准备配置；缺模型时显示 `degraded` / `unavailable` |
| 公开预训练模型推理 | 能（拿到模型时） | 按固定版本下载；网络不通时用可信镜像 |
| 项目模型推理 | 能（拿到对应模型文件时） | 从 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main) 下载并放到上面的路径，再用 manifest 校验 |
| 官方 MatCurvs checkpoint 精度 | 不能 | 需要官方 foreground/subfigure、Axis/Legend 授权权重和对应训练数据 |
| 图中可见的候选峰位、相对趋势和像素域曲线 | 能 | 保留 `coordinate_space`、`confidence`、`status` 和降级原因 |
| Rwp/GOF、相含量、价态面积比或绝对元素含量 | 不能（只有渲染图） | 需要原始谱、完整精修输出或额外实验条件 |

看指标时注意：

- `confidence`、质量分和 `valid` 是规则或模型的自检结果，不是统计正确率；
- `x_real_y_pixel` 只恢复了 x 轴的物理量，y 轴仍是像素或相对值；
- 不同数字来自不同数据集、K 策略、阶段和是否冷缓存，不能拼成一个总准确率；
- 官方参考值 `45.8%` 和项目 Hold90 的 `48.17%`、`49.28%` 算法不同，不能直接对比，也不能说超过了官方。

## 2. 上游源码修改

目前只有两个直接改上游 MatCurvs 源码的 patch。它们解决训练和 checkpoint 校验问题，不直接提高曲线提取精度。

| Patch | 文件与函数 | 遇到的问题 | 改了什么 | 验证结果 | 没解决什么 |
| --- | --- | --- | --- | --- | --- |
| `UP-001` | `training/foreground/train.py::_validate_checkpoint_metrics_payload` | `_row_to_csv_strings()` 的标准化结果被丢弃，保存后重新加载时浮点/NaN 行可能被误判为不一致 | 使用标准化后的 `current_row` 和 `history` 行进行比较 | 修补后的 `best.pt`、`last.pt` 可通过严格校验；可复现旧版误报 | 属于 checkpoint 校验问题，不提升曲线精度 |
| `UP-002` | `training/foreground/engine.py::train_one_epoch` | CUDA fp16 训练缺少 `GradScaler` 和梯度裁剪，warm-start 后可能产生 NaN | 增加 AMP scaler、梯度裁剪 `1.0` 和安全 step/update | 一轮训练 logits 有限；三轮 foreground IoU `0.5106`、F1 `0.6761` | 仅改善训练稳定性；官方风格混合链 LR@0.5 约 `10%`，未通过生产替换门槛 |

对应 diff：

```text
matcurvs_patch/upstream/trainer_metrics_history.patch
matcurvs_patch/upstream/trainer_amp_stability.patch
```

以后如果继续改上游 checkout，要保留独立 diff，并在本文记录条件、样本和回归结果。项目自己的规则继续放在 `matcurvs_patch/`，不混进上游补丁。

## 3. 线上链路实际用到的项目改动

### 3.1 总调用关系

```text
图像/PDF 面板
-> 绘图区与 Axis/Legend 定位（Axis YOLO、绘图区救援、局部 OCR）
-> K 选择（缓存、Qwen-VL、CV 图例/颜色信号）
-> 候选轨迹（Plottracer；必要时 foreground、adaptive graph、lightweight CV）
-> 坐标回映与 OCR 标定（PaddleOCR 优先、RapidOCR 对照）
-> 证据融合、图例绑定、物理单位检查和图型规则
-> 峰检测、可靠性/review、CSV/XLSX/JSON artifact
```

### 3.1.1 官方链路与当前生产链路对比

![MatCurvs 官方链路与当前 Mat-AI 生产链路对比](assets/matcurvs_official_vs_production.svg)

怎么看这张图：

- 上排从左到右：官方 MatCurvs / MatDeplot 的源码和单图处理流程，红色区域是源码里没有提供的 checkpoint、训练数据和线上能力。
- 下排从左到右：当前 Mat-AI 的五步线上流程，每步都标了“问题 → 做法 → 已有收益 → 限制”。
- 中间的虚线和标签：官方阶段到线上阶段的对应关系，以及替代引擎或检查点；缺文件时不会悄悄说成官方能力。
- 底部：复现状态、指标说明和对外表述的限制；图中的数字来自固定集合和阶段，不是对官方 `45.8%` 的复现，也不能说已经超过官方。

当前 `official_hybrid_enabled=false`，所以线上链路由“官方 stage/schema 适配 + 项目替代引擎 + 流程编排”组成；拿到授权 checkpoint 后，才能进一步开启并验证官方混合链。

主路径的原则是“能提取就提取，需要降级就如实标注”，不允许模型编造坐标或数值。

### 3.1.2 模型与处理流程

![MatCurvs 模型与处理流程](../../docs/assets/matcurvs_model_flow.svg)

图里蓝框是模型或外部服务，绿框是确定性规则，橙框是门禁与人工复核。整体分四步：

- 定位与识别：Axis YOLO / Legend YOLO 找绘图区和图例；Qwen2.5-VL-7B 或 Qwen3-VL-4B 做图型分类与曲线计数；PaddleOCR + RapidOCR 读刻度。
- 提取候选：Plottracer 做主轨迹追踪；Lite Engine 做无权重、无 GPU 时的确定性备用；前景分割模型输出墨迹 mask；Instance Router 只在有条件时决定是否替换基线。
- 修复与选优：Curve Connection Scorer v1 给断线连接打分；Evidence Fusion Ranker v3 用 35 维结构证据对多候选排序；CV 计数作为 VLM 计数的独立对照。
- 门禁与交付：坐标回映与标定、质量门禁、人工复核，最后输出 JSON/CSV/XLSX 和 overlay。

模型或 GPU 缺失时按“VLM → 缓存 / CV 计数”“官方权重 → Plottracer / Lite Engine”“无法确认 → needs_review”逐级降级，并保留坐标空间与降级原因。

### 3.2 `plottracer_adapter.py`

**针对的问题**

- 官方轨迹引擎输出的坐标系与 MatCurvs 的左上角像素坐标并不天然一致；
- 自动轴检测可能漏掉只有局部刻度的图框；
- 网格线会被当成曲线；
- 图像原点和 raster 半像素偏移会让整条轨迹发生系统性误差。

**实现**

- 调通常驻 Plottracer 服务，也支持单次 CLI/子进程调用；
- 把 bottom-left 坐标系正确转换为 raster 使用的 top-left 索引，并处理 1 px 中心偏移；
- Axis YOLO 在 Agent 中固定 CPU，避免小模型把 CUDA allocator 钉住；
- 自动轴失败时，按“官方 Axis YOLO -> 局部绘图区标定 -> OCR 刻度”顺序救援；
- 只在检测到成组室内网格线时启用 `--remove-grid`，避免误删全宽谱线；
- 保留 `requested_curve_count`、`recovered_curve_count`、`partial`、标定来源和失败信息。

**已证实收益**

- 修正 raster 原点后，验证集 LR@0.5 从 `38.50%` 提升到 `45.75%`；
- 绘图区救援恢复了原先跳过的 `29/29` 个面板；
- 在同一阶段对比中，Plottracer-first 混合链 LR@0.5 从 `39.81%` 提升到 `41.33%`；
- 这些被救援的结果仍标记为 pixel-only/normalized，未恢复真实轴前不能进入绝对物理计算。

**仍未解决**

- OCR 可能只读到 x 轴或部分刻度；
- y 轴多数仍为像素/相对值；
- 图例文字与曲线身份在低置信或重叠时仍可能未确认；
- Plottracer 长时间运行和重试仍需要服务级超时管理。

### 3.3 `lite_engine.py`

**定位**

无官方权重、无 GPU 时的确定性 CPU 备用引擎，也承担绘图区定位、颜色/连通域分析和若干结构救援规则。它不会替代官方权重，也不能用于宣称官方精度。

**实现内容**

- 自动定位绘图区、堆叠面板、内嵌图和图框；
- 用 LAB/HSV/灰度证据分离彩色曲线、黑色曲线、填充谱、散点和参考谱线；
- 去掉坐标轴、分隔线、图框残影、文字网络与图例污染；
- 处理同色堆叠曲线、平行窄线、离散 marker 链和部分遮挡；
- 按列取中心或骨架轨迹，并保留陡直 XRD 峰；
- 对曲线数量和候选做确定性评分，提供无模型 fallback。

**收益**

- 官方 checkpoint 缺失时，系统仍能完成像素域曲线提取、候选峰位和结构化导出；
- 没有 GPU 的机器也能验证 API、工具调用和基础工作流；
- 规则触发的失败、降级和复核原因都看得到，不会悄悄给出假的物理量。

**遗留问题**

- 文件约 7,000 行，规则之间耦合较深，维护和定位风险高；
- 同色多曲线、相切交叉、长时间遮挡和端点延伸仍是根本难点；
- 宽域保护、图框清理和填充谱判断依赖图像尺度与绘图风格，极端版式仍可能误判；
- 像素域规则不能替代轴标定和真实实验数据。

### 3.4 `curve_tracer.py`

**针对的问题**

单一 LAB/XY KMeans 很难拆开同色、相互靠近或在交叉处共享像素的轨迹。

**实现**

- 从前景概率构建连通域、骨架路径和逐列动态规划路径；
- `mutual_dp_traces` 联合分配两条轨迹，对共享像素和任意抢线增加惩罚；
- 优先保留 x 方向连续和陡峭峰形，不把普通交叉节点简单切成碎片。

**已验证收益**

- adaptive graph 独立路径在固定 Hold 上 LR@0.5 从 `26.67%` 提升到 `30.74%`；
- 接入混合链后，在该阶段达到 `39.81%`，后续 Plottracer-first 与绘图区救援版本达到 `41.33%`。

**限制**

- 这是训练无关的结构先验，不是实例分割模型；
- 两条曲线完全重合、多次交叉或共享长段时，图像本身可能缺少可判定身份的信息；
- 不会把候选直接写成物理坐标，仍受 K、ink support 和标定检查约束。

### 3.5 `curve_count_cv.py`

**针对的问题**

VLM 计数容易把散点 marker 或多个拟合组分重复计数，也可能漏掉细拟合线；仅靠 VLM 给 K 不稳定。

**实现**

- 独立统计图例 key 的行组、长跨度前景和色相聚类；
- 识别灰度填充谱与黑色单谱，清理分隔线和边缘轴；
- 输出 `count`、`confidence`、`basis` 和分项证据，作为 VLM 的独立对照与低置信 fallback。

**定位和限制**

- 它不能无条件覆盖高置信 VLM 结果；
- 对无图例、同色堆叠、密集文字污染和 marker-only 图仍有歧义；
- 在当前 Hold90 审计中，自动 K 仲裁器没有发生 override，因此不能把这些规则的独立收益归因到仲裁器。

### 3.6 坐标 OCR、标定和材料表征规则

`official_pipeline.py`、`plottracer_adapter.py` 与 `characterization_priors.py` 共同承担：

- PaddleOCR PP-OCRv5 主路径、RapidOCR 对照和严格刻度单调性/线性残差检查；
- x/y 轴置信度、log/linear 轴和外推范围残差；
- XPS 轨道名称解析、自旋轨道分裂方向、背景/拟合组分/总包络角色；
- EIS 曲线不能按普通 XRD 峰检测处理，负坐标要钳制或进入复核；
- 真实坐标与像素坐标的强制分离，低置信结果进入 review。

固定验证集中，双 OCR 选择器使 `x-real` 从 RapidOCR 的 `16/20`、Paddle 原始结果的 `17/20` 提升到 `20/20`；但这些只说明坐标轴恢复覆盖，不说明所有曲线实例都已正确分离。

### 3.7 `evidence_ranker.py` 与 `ink_router.py`

**目的**

融合多个引擎候选时，仅凭“是否压到墨迹”会把轴线、基线、跨峰桥接线或邻线误选为更好的结果。

**实现**

- 从图像和候选点序列计算固定的 35 维结构证据：墨迹解释率、文字/图例/边界污染、缺口和跳变、核心偏移、颜色一致性、垂直活动、平坦基线、marker 属性和来源先验等；
- 支持从 JSON 加载轻量线性模型；模型缺失时使用确定性回退；
- `ink_router` 用 `precision² × recall` 对实例候选与 baseline 做保守切换，且候选出错时保留 baseline。

**已验证收益**

- 在已记录的锁定 Hold 路由实验中，启用 guarded ink-support router 后：
  - panel LR@0.5：`48.17% -> 49.28%`；
  - curve-weighted LR@0.5：`53.69% -> 54.19%`；
- 该实验只发生了 1 次实例切换，说明收益来自严格筛选而不是普遍替换。

**限制**

- 这些数字只属于对应 checkpoint 和评测协议；
- 模型 JSON 缺失或空图时仍可能改为不应用；
- 候选结构相近时，轻量特征无法恢复图像中不存在的身份信息。

### 3.8 `inference_runtime.py` 与 `vision_compat.py`

**解决的工程问题**

- 同一进程并发执行 Axis YOLO、foreground、embedding 和 Qwen-VL 时，共享 CUDA context 可能触发 `misaligned address`；
- 多套模型同时常驻可能让新模型在装载中失败并污染 CUDA context；
- Qwen-VL 在特定 Transformers/PyTorch 组合下的 placeholder 计数会触发不稳定布尔索引；
- 损坏的 GPU 显存会静默改写权重和索引张量。

**实现**

- 进程级模型推理锁；
- 按 owner 注册/驱逐 CUDA 模型缓存，释放 Python 引用、GC 和 allocator cache；
- 记录 `device-side assert`、`misaligned address` 和 `illegal memory access`，污染后不再把该 context 当作健康；
- 在已加载的 Qwen-VL 内层模型实例上安装局部 placeholder 兼容方法，不修改全局 Transformers 类；
- 在 VLM 加载前做 256 MiB H2D/D2H `0x00/0xFF` 回环探针。

**收益与边界**

- 避免小模型长期占住显存和并发共享 context 导致的随机崩溃；
- 显存回环失败时提前降级，避免损坏结果继续传播；
- 当前故障节点的探针在加载约 12.8 GiB 后仍会失败，这是硬件/驱动完整性风险，软件锁不能修复坏显存。

### 3.9 `runtime_paths.py`

统一解析 `MATCURVS_REPO_DIR`、项目相对路径和候选 checkout，避免只有开发者机器的绝对路径才能导入官方模块。这提高了可移植性，但仓库里仍有研究脚本和评测文档保留开发机路径，迁移环境时要手动覆盖。

### 3.10 训练流程、数据生成和指标

本节说明模型怎么训练、训练数据怎么来、当前指标怎么读。有三类数字不能混在一起：

1. foreground 训练日志中的 IoU 是二值前景 mask IoU；
2. 曲线结构评测中的 LR@τ 是按匈牙利匹配后的轨迹命中率，另有 `mean_matched_iou`；
3. 完整的曲线数还要先经过自动 K，K 不对时不会进入 oracle-K 结构评测。

#### 3.10.1 Foreground checkpoint

生产候选文件：

```text
training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt
sha256: 747ce0d456024216c86c6795238d1244e009296f3aa82d8fa37d36c75dc6f354
```

训练入口是 `scripts/train_l1_foreground.py`，模型不是官方 MatCurvs checkpoint，字段明确记录 `official_checkpoint=false`：

| 配置 | 值 |
| --- | --- |
| 编码器 | `mit_b3`，ImageNet 初始化；默认冻结，只有加 `--unfreeze-encoder` 才解冻 |
| 解码器 | hidden dim `256`、`12` 个 query、`3` 层 decoder |
| 训练输入 | L1 人工标注 + 持久化合成图或内存合成重渲染；可选接入通过质量检查的伪标签 |
| 损失 | 每个 query / aux 头使用 `0.5 × BCE + 0.3 × Dice + 0.2 × IoU`，再组合 objectness 与头权重 |
| 优化 | AdamW（`weight_decay=0.05`）、warm-up 与余弦学习率、CUDA AMP `GradScaler`、梯度裁剪 `1.0` |
| 选模 | 先比较验证集 `val_oracle_lr05`，再比较二值前景 IoU；即 `current_score=(validation_lr05, metrics["iou"])`，不是 IoU 优先于 LR@0.5。保存 `best.pt` 与 `last.pt` |

本次保存的最佳 checkpoint 是第 2 轮：前景分割 IoU `0.50165`、precision `0.59048`、recall `0.76931`、F1 `0.66813`。这个 IoU 是前景二值 mask 与人工曲线栅格的重合度，不能解释为生产链路最终轨迹 IoU。

#### 3.10.2 训练数据生成方式

**人工 L1 标注数据。** `build_instance_dataset.py` 从 L1 标注裁出绘图区，将每条人工 polyline 以 `thickness=3` 栅格化为独立实例 mask，并另存 1 px 中心线。曲线像素重叠区写入 `overlap_ignore` / `instance_ignore.png`，避免把不可判定的重叠像素强行归给某一条曲线。前景训练使用所有曲线的并集 mask。

数据划分按论文 ID 隔离，不按同一论文的不同 panel 随机打散：

| 划分 | 面板 | 曲线 | 论文 |
| --- | ---: | ---: | ---: |
| train | 94 | 207 | 68 |
| validation | 20 | 45 | 17 |
| locked hold | 89 | 201 | 71 |

报告的 `paper_overlap` 为空。Curve 实例训练和最终检查使用这个按论文划分的集合；foreground 训练使用 L1 calibration 和独立验证论文，最终用 Hold90 统一报告。

**合成图表。** 本轮实例训练使用的持久化合成集为：

```text
data/synthetic/foreground_v5_mn733_mix793_seed20261217_v2
```

该集包含 `793` 张图和 `2329` 条曲线实例。生成时从真实或已验证曲线的形状池采样，再随机组合成每张含 1–6 条曲线的图表；形状池审计 `733` 个，可用 `725` 个（L1 `203` + Mn `522`）。这里的 `725` 是形状池数量，不是每张合成图都使用 725 个形状。按生成标注统计，样式分布为：`normal` 153 张、`mixed` 170 张、`same_color` 142 张、`markers` 162 张、`stacked` 166 张，合计 793 张。

训练前先固定随机种子与标注，再由 `train_l1_foreground.py` 做颜色 alpha/beta/gamma、色相/亮度、模糊、噪声、JPEG、翻转、±2° 旋转和 `0.94–1.06` 缩放。训练图、原图和 mask 均不进入 Git；外部模型资产只保存训练后的最终权重。

**Mn PDF 伪标签。** `mine_mn_pseudolabels.py` 先对指定 PDF 运行文档图表链，再逐条曲线计算 x 单调性、最小 x span 比例、最少点数、最大 y 跳变、突跳次数、路径长度比和图像墨迹命中率。当前通过条件为：`x_monotonic ≥ 0.80`、`min_span_ratio ≥ 0.15`、每条曲线至少 `10` 点、总点数至少 `20`、`max_y_jump_ratio ≤ 0.65`、突跳不超过 `3`、`max_path_ratio ≤ 6.0`、墨迹命中率至少 `0.55`。全部通过的标为 `A_union`，部分通过且墨迹率至少 `0.35` 的标为 `B`，其余为 `C`。`build_union_dataset.py` 只把 `A_union` 轨迹转为 `thickness=3` 的并集监督，并保留图像 SHA 去重和来源记录；B/C 不进入默认训练。

#### 3.10.3 Instance router checkpoint

生产候选文件与训练记录：

```text
training_runs/embedding_mix725_v2_1e/embedding_best.pt
sha256: 0bef8266b1f45b338915b298aa107b9b24b8e23e31b87e5dd9f4b760fe4a8dcd
```

该 checkpoint 从上一版 embedding 初始化，冻结编码器、训练独立 decoder；配置为 1 epoch、batch size `2`、输入 `640`、真实样本重复 `4` 次、学习率 `5e-6`。选模顺序为 `val_embedding_lr05 → instance_pixel_coverage → centerline_f1 → val_embedding_purity`。验证集记录 `val_embedding_lr05=40.17%`、实例像素覆盖率 `60.17%`、centerline F1 `24.38%`、foreground IoU `51.69%`。

在锁定 Hold 上，该 checkpoint 的独立 `lr05` 为 `34.19%`，相对上一版 `31.84%` 提升 `2.35` 个百分点，foreground IoU `49.32%`。训练记录标记 `production_promoted=false`，所以它不会全局替换 Plottracer，只作为 `ink_router` 的候选，由 `precision² × recall` 和 margin 决定是否切换；候选或评分出错时保留 baseline。

#### 3.10.4 两个轻量 JSON 模型

| 模型 | 训练与数据 | 论文级验证结果 | 生产用法 |
| --- | --- | --- | --- |
| `evidence_fusion_ranker_v3.json` | 35 维图像/轨迹结构特征，截取题目曲线与人工曲线的最大 foreground IoU 作为标签；L1 91 个面板、66 篇论文、417 个候选 | 5 折按 `paper_id` 分组：ridge(`strength=100`) 相比旧规则，matched IoU `0.5014→0.5208`，curve-weighted LR@0.5 `0.6324→0.6471`，LR@0.6 `0.3824→0.4118`，LR@0.7 `0.1275→0.1520` | 候选证据排序；缺失时回到确定性权重 |
| `curve_connection_scorer_v1.json` | L1 实例数据中的相邻点连接转移；61 个已用面板、46 篇论文、6625 个候选转移，过滤后 6547 正例/1458 负例；正则化线性模型，`C=0.05`、类别均衡 | 分组验证 accuracy `89.41%`、ROC-AUC `0.9179`、AP `0.9707` | 轨迹连接代价排序；缺失时使用默认连接成本 |

上述分组交叉验证结果用于模型选择，不是最终 Hold90 指标，也不能与生产 hold 的 LR@0.5 混成同一数字。

#### 3.10.5 Hold90 结构指标、对比和收益

`LR@τ` 的定义是：先按栅格曲线 IoU 做匈牙利匹配，再计算匹配 IoU 达到 `τ` 的 GT 曲线比例。`panel` 指标对每个面板等权，缺失或错误面板记 0；`curve-weighted` 按 GT 曲线数加权；`mean_matched_iou` 只统计成功匹配曲线。当前候选链路（v95 / `p0p1p2_hold90_final_20261221`）在 90 个面板、203 条 GT 曲线上评测，`oracle-K` 表示直接给出正确曲线数，用来隔离轨迹结构能力：

| 坐标方式 | panel LR@0.5 | panel LR@0.6 | panel LR@0.7 | curve-weighted LR@0.5 / 0.6 / 0.7 | mean matched IoU |
| --- | ---: | ---: | ---: | --- | ---: |
| native 原图像素 | `69.72%` | `49.57%` | `24.52%` | `71.92% / 52.22% / 29.06%` | `56.21%` |
| range-aligned 512×512 | `58.59%` | `35.44%` | `9.26%` | `59.11% / 37.44% / 9.85%` | `50.75%` |

`native` 保留原图绘图区和边距，是主要结构指标；`range-aligned` 把 GT 与预测共同映射到 512×512 图框，用于判断曲线形状与相对位置一致性，不代表真实物理坐标精度。当前记录的中位面板延迟约 `5.78 s`，平均约 `8.57 s`。

与之前锁定的 v92（同为 Hold90、原生像素、oracle-K）对比，当前候选还不能说全面晋升：

| 指标 | 锁定基线 v92 | 当前候选 v95 / p0p1p2 | 变化 |
| --- | ---: | ---: | ---: |
| panel LR@0.5 | `70.00%` | `69.72%` | `-0.28` 个百分点 |
| panel LR@0.6 | `50.35%` | `49.57%` | `-0.78` 个百分点 |
| panel LR@0.7 | `25.85%` | `24.52%` | `-1.33` 个百分点 |
| curve-weighted LR@0.5 | `71.43%` | `71.92%` | `+0.49` 个百分点 |
| curve-weighted LR@0.6 | `53.69%` | `52.22%` | `-1.48` 个百分点 |
| curve-weighted LR@0.7 | `30.54%` | `29.06%` | `-1.48` 个百分点 |
| mean matched IoU | `56.45%` | `56.21%` | `-0.24` 个百分点 |

自动 K 与 oracle-K 必须分列。`p0p1p2_hold90_final_20261221.json` 使用 `--no-auto-k`，不能拿它的 oracle-K 结果代替自动 K。可审计的冷启动自动 K 结果来自 `v93_hold90_final_20261220.json`：90 个面板中精确命中 `55/90 = 61.11%`，平均绝对误差 MAE `0.6000`，`preexisting_cache_panels=0`、`cold_cache_verified=true`，模式为 `automatic_curve_count_without_oracle_hint`。这组结果和 v95 oracle-K 是两次不同运行，不应拼成一个总的准确率。

阶段性收益按各自固定集合和协议记录如下，不把这些数字拼成一个“总准确率”：

| 改进 | 固定阶段结果 | 收益 |
| --- | --- | --- |
| raster 原点与半像素修正 | LR@0.5 `38.50% → 45.75%` | `+7.25` 个百分点 |
| 绘图区/Axis 救援 | 恢复此前跳过的 `29/29` 面板；hybrid LR@0.5 `39.81% → 41.33%` | 减少无结果面板并提高面板命中 |
| guarded ink-support router | panel LR@0.5 `48.17% → 49.28%`；curve-weighted `53.69% → 54.19%` | `+1.11` / `+0.49` 个百分点，仅触发 1 次实例切换 |
| 双 VLM 曲线计数 | 项目 Test 集 exact K `21% → 94%`，双模型约 `94%–96%` | 改善 K 选择；不代表实例轨迹精度 |

因此，当前候选在 curve-weighted LR@0.5 上提高了 `0.49` 个百分点，但 panel LR、LR@0.6/0.7 和 mean matched IoU 都比 v92 低，不能说“已经全面晋升”。它的价值在于可复现的结构与坐标评测、明确的降级标记和每个模块的收益记录；最终是否替换仍按事先定好的指标决定。审计来源为 `eval/agent_hybrid_hold90_20261217/v92_hold90_merged_20261219.json`、`v93_hold90_final_20261220.json` 和 `p0p1p2_hold90_final_20261221.json`，这些评测产物不随 Git 发布。

## 4. 试过但没进入线上链路的方案

下面这些实验供规则设计参考，但没有通过全量检查。
`centerline_tracer.py`、`crossing_repair.py`、`trajectory_repair.py` 已从公开
代码树移除；`postprocess.py`、`foreground_engine.py` 和 `precision_engine.py`
仍被运行时工具或依赖引用，所以保留代码，但继续受开关、质量检查和降级规则约束
约束。

| 模块 | 实验内容 | 结果或状态 |
| --- | --- | --- |
| `postprocess.py` | 碎片过滤、同段合并、置信度和回环保护 | 运行时仍引用其曲线读取和摘要辅助函数；结构性改写模式在 `config.example.json` 中为 `use_postprocess=false`，因为无条件过滤可能删除闭合曲线 |
| `crossing_repair.py`（不随仓库分发） | 在估计交叉处比较切线连续性并交换曲线尾段 | 固定 Hold 子集为负结果，未进入默认运行链 |
| `trajectory_repair.py`（不随仓库分发） | 缺口线性补点、median 平滑、轨迹质量评分 | 仅用于消融；无证据的线性补点可能制造假结构 |
| `centerline_tracer.py`（不随仓库分发） | 中心线路径和实例分配实验 | 多个验证方案未带来稳定 LR 收益，未晋升为生产路径 |
| `centerline_model.py`、`embedding_model.py` | 共享中心线和 embedding 网络定义 | 作为 `precision_engine` 的运行时依赖保留；不能把模型定义等同于已验证精度 |
| `foreground_engine.py`、`precision_engine.py` | 前景微调、seed hysteresis、embedding 候选和严格 CUDA 容量控制 | 被受保护的混合链或公开 precision 工具调用；必须遵守 K、墨迹、坐标和复核条件 |
| 陡直缺口补密 | 只在同色/同前景证据可连接时补点 | A/B 中 Mean IoU 和 LR@0.6 提升，但 LR@0.7 小幅下降，也没超过锁定的基线，所以默认关闭，只允许通过环境变量开启实验 |

## 5. 当前最有代表性的固定结果

这些数字来自不同阶段和不同测试方法，要连同前提一起看。

本节记录上游补丁和历史规则消融结果。统一治理数据集 `matcurvs_l1 / stage4-v1` 上的基线、候选模型和晋级门禁另见 [阶段四模型优化结果](../../docs/MODEL_OPTIMIZATION_STAGE4_CN.md)，两组结果的数据和评估口径不同，不合并成一个总准确率。

| 项目 | 结果 | 正确解读 |
| --- | --- | --- |
| 双 OCR 选择器 | x-real `20/20`，full-real `3/20` | 解决了多数 x 轴恢复，但不代表 y 轴完整 |
| Raster 坐标修正 | LR@0.5 `38.50% -> 45.75%` | 单模块固定验证集收益 |
| 绘图区救援 | 恢复 `29/29`，hybrid `39.81% -> 41.33%` | 收益来自恢复此前无法提取的面板 |
| VLM 曲线计数 | exact K `21% -> 94%`，双模型约 `94%–96%` | 项目 Test 集结果，不能代替实例轨迹质量 |
| Ink-support router | panel LR@0.5 `48.17% -> 49.28%`；curve-weighted `53.69% -> 54.19%` | 锁定 Hold、严格检查、只切换了少量样本 |
| Hold90 冷启动自动 K | exact K `55/90 = 61.11%`，MAE `0.6000`；`cold_cache_verified=true` | 与 oracle-K 分 Namespace 独立运行；不能和结构指标拼成一个准确率 |
| Hold90 当前候选 oracle-K 结构 | panel LR@0.5/0.6/0.7 = `69.72% / 49.57% / 24.52%`，curve-weighted = `71.92% / 52.22% / 29.06%`；mean IoU `56.21%` | 只有 curve-weighted LR@0.5 高于 v92；panel LR、LR@0.6/0.7 和 mean IoU 都下降，所以整体不晋升 |
| Test100 | `100/100` valid、0 errors、ok `66`、degraded `34`、K 匹配 `95/100`、图型 `94/100`、真实 x 轴 `98/100` | 能验证运行稳定性；该集合没有像素轨迹 GT，不能报 LR/IoU |
| 官方风格本地混合链 | 小样本 LR@0.5 约 `10%` | 远低于当前替代 hybrid，未替换生产链 |

## 6. 还没解决的问题

### P0：直接影响结果能不能信

1. **同色、相切、交叉和长遮挡没有彻底解决。** 一张图里有多处都说得通的连接方式时，光看像素无法唯一确定哪条线是哪条。
2. **自动 K 和图例绑定还不是 100%。** Test100 里仍有 5 张 K 不一致、6 张图型不一致；图例角色和曲线身份可能需要人工确认。
3. **真实坐标覆盖不完整。** 常见结果是 `x_real_y_pixel`，不能拿 y 像素值直接报绝对强度、积分面积或元素含量。
4. **当前 GPU 节点存在显存完整性故障。** 探针失败后必须保持 VLM 降级；换节点或修好驱动/硬件前，不能说完整视觉链路是稳定的。

### P1：影响维护和复现

1. `lite_engine.py` 和 `mcp_servers/matcurvs_tool.py` 太大，规则和路由混在一起；改一个结构规则容易引起意外回归。
2. 配置模板和代码里的默认值不完全一致，例如 `use_postprocess`、`instance_router_enabled` 和 `official_hybrid_enabled`。部署时应写明配置，不要依赖隐藏的默认值。
3. 一些研究脚本和文档里还留着开发机路径；干净环境部署时必须用配置或环境变量覆盖。
4. 部分实验规则在固定 Hold 上没有触发。审计结果里的 `0` 表示“没走到这条路由”或“没触发”，不能写成“验证有效”。
5. 缓存能明显缩短重复请求的时间。验收准确率和首次延迟必须用冷缓存；热缓存只能说明重复调用时的体验。

### P2：产品和研究能力范围

1. 官方 foreground/subfigure checkpoint、raw40k 数据和完整的官方复现仍然缺少。
2. 本地文献默认是静态快照，不是实时数据库；检索结果要区分本地证据、在线来源和模型通用知识。
3. 图谱解析只能给出图中看得见的信息。Rwp/GOF、相含量、价态面积比、绝对强度等需要原始数据、完整精修输出或额外实验条件。

## 7. 改动和回归的约定

1. 新的通用规则要写清触发条件、失败样例、扫描范围和关闭开关，不能按文件名或样本 hash 特判。
2. 只有主指标改善，且预先定好的核心指标没有下降时，才允许默认启用。
3. 实验规则用环境变量明确开启；缓存指纹要包含规则开关、版本、源码指纹、checkpoint 和配置。
4. 上游代码修改必须保留 diff 和故障复现；项目适配继续放在 `matcurvs_patch/`。
5. Test 集不用于调参；调参用 train/validation，最终只在锁定的 Hold 上做一次检查。
6. 任何模型或规则结果都要保留来源、坐标空间、置信度、降级或复核原因。

## 8. 快速检查命令

```bash
python -m pytest agent/tests/test_matcurvs_p0_contracts.py \
  agent/tests/test_plottracer_adapter.py \
  agent/tests/test_matcurvs_regressions.py \
  agent/tests/test_characterization_priors.py \
  agent/tests/test_evidence_ranker.py \
  agent/tests/test_p1_pipeline_contracts.py \
  agent/tests/test_vision_runtime_guards.py \
  agent/tests/test_gpu_memory_integrity.py -q

python scripts/check_gpu_memory_integrity.py --json
python scripts/check_agent_readiness.py
```

`scripts/check_gpu_memory_integrity.py` 只能说明当前启动周期和当前显存的读写检查结果；`/ready` 里模型文件存在，也不代表 GPU 可以安全推理。
