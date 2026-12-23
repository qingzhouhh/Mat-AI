# MatCurvs 项目补丁、优化、收益与遗留问题

本文说明 `matcurvs_patch/` 实际做了什么、哪些能力进入运行链、哪些只是实验、已有证据和仍未解决的问题。这里的“补丁”包括两部分：

1. 真正修改上游 MatCurvs 源码的 diff，存放在 `matcurvs_patch/upstream/`；
2. 项目新增的适配器、确定性算法、模型实验和运行保护，直接位于 `matcurvs_patch/`。

公开仓库只保留生产运行链路可达的模块，以及被公开 MCP 工具或受保护路由实际
调用的依赖。未进入生产链路的负结果模块不随仓库发布，只在本文和 README 中
保留实验结论，方便后续复现实验时重新评估。

## 0. 运行时的三层关系

```text
外部 matcurvs_repo/（不提交，固定上游提交）
        ↓ 被安全加入 import path
公开 matcurvs_patch/（生产适配、规则、模型定义与上游 diff）
        ↓
mcp_servers/matcurvs_tool.py（6 个 MCP 工具、降级链和 artifact）
        ↓
Agent Core 或 Codex MCP 客户端
```

`matcurvs_repo` 是上游源码 checkout，`matcurvs_patch` 是本项目的生产适配层，`mcp_servers/matcurvs_tool.py` 是对外工具接口。三者不是并列副本；删除外部源码时，轻量/降级链路仍应显式标记，而不能伪装成完整上游能力。完整准备命令和运行链路见 [操作与 Harness 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md#73-matcurvs-与-matcurvs_patch-如何一起工作)。

### 0.1 为什么 GitHub 仓库没有完整视觉资产

主仓库采用“源码、清单和验证规则进入 Git，权重与训练资产外置”的发布策略；这不是
漏传，而是由以下边界决定：

1. `models/`、`training_runs/`、`matcurvs_repo/` 和所有模型后缀均被 `.gitignore`
   排除，避免权重与数据集进入 Git 历史。
2. 公开上游 MatCurvs 仓库是 code-only，未提供论文使用的
   `mask2foremer_q12_d3_h256_best.pt`、`subfigure_yolo11x_best.pt` 与 raw40k 数据；
   两项官方 checkpoint 在 `deploy/model_assets.manifest.json` 的 `not_bundled` 中登记。
3. 第三方 checkpoint 与项目训练 checkpoint 的许可证、训练数据来源和再分发权限需要
   逐项确认；代码许可证不能自动覆盖权重。
4. 完整权重应通过版本化模型包发布，例如 `matcurvs-visual-assets-vX`，并附固定
   revision、`SHA256SUMS`、许可证、依赖版本和缺失时的降级说明。

因此，公开仓库可以复现生产适配层、确定性规则、Plottracer/OCR/轻量降级路径和评测
回归；不能独立提供完整官方视觉演示，也不能宣称复现官方 `45.8%`。取得授权模型包后，
将文件放入 `models/`，或在外部保存并通过 `config.json` / 环境变量指向实际位置即可。

## 1. 边界先说明

- 上游 MatCurvs 代码采用 MIT License，但论文使用的完整 checkpoint 和 raw40k 数据没有随 code-only 仓库公开。
- 当前 `official_hybrid_enabled=false`。项目实现的是“官方阶段适配 + 项目替代混合链路”，不是官方 checkpoint 的精确复现。
- 官方参考值 45.8% 与本项目 Hold90 的 `48.17%` 或 `49.28%` 评测集合、K 策略、坐标口径和 checkpoint 不同，不能直接用来宣称超过官方。
- `matcurvs_patch` 的收益都以固定数据、明确 K 策略、冷缓存和对应 checkpoint 为前提；历史数字不是准确率概率，也不能外推到任意论文图。

## 2. 对上游真正做的两个补丁

| 编号 | 文件与函数 | 修复问题 | 实现 | 已验证收益 | 局限 |
| --- | --- | --- | --- | --- | --- |
| `UP-001` | `training/foreground/train.py::_validate_checkpoint_metrics_payload` | 调用 `_row_to_csv_strings()` 后丢弃返回值，NaN/浮点指标在保存再加载后可能被误判为历史行不一致 | 接收标准化后的行，再比较 `current_row` 与最后一条 `history` | 修补后的 `best.pt` 和 `last.pt` 均可通过严格校验；可复现旧版误报 | 解决的是 checkpoint 契约，不提升曲线精度 |
| `UP-002` | `training/foreground/engine.py::train_one_epoch` | CUDA fp16 训练没有 `GradScaler` 和梯度裁剪，warm-start 后 objectness/mask logits 出现 NaN | 增加 AMP `GradScaler`、`clip_grad_norm_(..., 1.0)` 和安全 step/update | 一轮训练后 logits 有限；三轮 foreground IoU 0.5106、F1 0.6761 | 只是训练稳定性补丁；官方风格五图混合链 LR@0.5 仅到 10%，没有通过质量替换门槛 |

两个 diff 的实际内容在：

```text
matcurvs_patch/upstream/trainer_metrics_history.patch
matcurvs_patch/upstream/trainer_amp_stability.patch
```

以后任何直接改动上游 checkout 的行为，都应继续生成 patch 文件，并在 patch
文件头或本文中记录复现条件。项目专属逻辑不应伪装成上游修改。

## 3. 主运行链中实际生效的项目能力

### 3.1 总调用关系

```text
图像/PDF 面板
-> 绘图区与 Axis/Legend 定位（Axis YOLO、绘图区救援、局部 OCR）
-> K 选择（缓存、Qwen-VL、CV 图例/颜色信号）
-> 候选轨迹（Plottracer；必要时 foreground、adaptive graph、lightweight CV）
-> 坐标回映与 OCR 标定（PaddleOCR 优先、RapidOCR 对照）
-> 证据融合、图例绑定、物理单位门禁和图型规则
-> 峰检测、可靠性/review、CSV/XLSX/JSON artifact
```

### 3.1.1 官方链路与当前生产链路对比

![MatCurvs 官方链路与当前 Mat-AI 生产链路对比](assets/matcurvs_official_vs_production.svg)

读图顺序：

- 左栏：官方 MatCurvs / MatDeplot 的单图 CLI 主链，以及 code-only 发布和主链失败边界。
- 中栏：项目实际复用的 stage/schema、`matcurvs_patch` 生产适配层和 6 个 MCP 工具入口。
- 右栏：当前 Mat-AI 的 Agent/Worker/SSE、图像路由、多引擎救援、领域门禁和 Artifact 链路。
- 底部：6 类官方缺口的解决方式与已验证收益；图中数字是模块/阶段级证据，不是对官方 `45.8%` 的直接复现或超越声明。

当前配置为 `official_hybrid_enabled=false`，因此生产链定位是“官方 stage/schema 适配 + 项目替代引擎 + 生产编排”；取得授权 checkpoint 后，才可进一步开启并验证官方混合链。

主路径强调“尽力提取并诚实降级”，不是让 LLM 编造坐标或数值。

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
- 无 GPU 的机器也能验证 API、工具契约和基础科研工作流；
- 规则触发的失败、降级和复核原因可见，不会静默给出伪物理量。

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

**边界**

- 这是训练无关的结构先验，不是实例分割模型；
- 两条曲线完全重合、多次交叉或共享长段时，图像本身可能缺少可判定身份的信息；
- 不会把候选直接写入物理坐标，仍受 K、ink support 和标定门禁约束。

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
- 该实验只发生了 1 次实例切换，说明收益来自严格门禁而不是普遍替换。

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

统一解析 `MATCURVS_REPO_DIR`、项目相对路径和候选 checkout，避免只有开发者机器绝对路径才能导入官方模块。它改善可移植性，但仓库内仍有研究脚本和评测文档保留开发机默认路径，需要在迁移环境时显式覆盖。

## 4. 负结果与未进入生产链路的实验

以下结果作为规则设计依据保留，但没有通过全量晋级门禁。
`centerline_tracer.py`、`crossing_repair.py`、`trajectory_repair.py` 已从公开
代码树移除；`postprocess.py`、`foreground_engine.py` 和 `precision_engine.py`
仍被运行时工具或其依赖引用，因此保留代码，但继续受开关、质量门禁和降级规则
约束。

| 模块 | 实验内容 | 结果或状态 |
| --- | --- | --- |
| `postprocess.py` | 碎片过滤、同段合并、置信度和回环保护 | 运行时仍引用其曲线读取和摘要辅助函数；结构性改写模式在 `config.example.json` 中为 `use_postprocess=false`，因为无条件过滤可能删除闭合曲线 |
| `crossing_repair.py`（不随仓库分发） | 在估计交叉处比较切线连续性并交换曲线尾段 | 固定 Hold 子集为负结果，未进入默认运行链 |
| `trajectory_repair.py`（不随仓库分发） | 缺口线性补点、median 平滑、轨迹质量评分 | 仅用于消融；无证据的线性补点可能制造假结构 |
| `centerline_tracer.py`（不随仓库分发） | 中心线路径和实例分配实验 | 多个验证方案未带来稳定 LR 收益，未晋升为生产路径 |
| `centerline_model.py`、`embedding_model.py` | 共享中心线和 embedding 网络定义 | 作为 `precision_engine` 的运行时依赖保留；不能把模型定义等同于已验证精度 |
| `foreground_engine.py`、`precision_engine.py` | 前景微调、seed hysteresis、embedding 候选和严格 CUDA 容量控制 | 被受保护混合链或公开 precision 工具调用；必须遵守 K、墨迹、坐标和复核门禁 |
| 陡直缺口补密 | 只在同色/同前景证据可连接时补点 | A/B 中 Mean IoU 和 LR@0.6 提升，但 LR@0.7 小幅回退，且未超过锁定基线，因此默认关闭，仅允许环境变量显式实验 |

## 5. 当前最有代表性的固定结果

这些数字来自不同阶段和不同协议，必须连同口径阅读。

| 项目 | 结果 | 正确解读 |
| --- | --- | --- |
| 双 OCR 选择器 | x-real `20/20`，full-real `3/20` | 解决多数 x 轴恢复，不等于 y 轴完整 |
| Raster 坐标修正 | LR@0.5 `38.50% -> 45.75%` | 单模块固定验证集收益 |
| 绘图区救援 | 恢复 `29/29`，hybrid `39.81% -> 41.33%` | 收益来自恢复此前无法提取的面板 |
| VLM 曲线计数 | exact K `21% -> 94%`，双模型约 `94%–96%` | 项目 Test 集口径，不能代替实例轨迹质量 |
| Ink-support router | panel LR@0.5 `48.17% -> 49.28%`；curve-weighted `53.69% -> 54.19%` | 锁定 Hold、严格门禁、仅少量切换 |
| Hold90 当前自动 K | exact K `63/90 = 70.00%`，MAE `0.4333`；冷缓存审计通过 | 比历史自动 K 基线好，但仲裁器实际 0 次 override，不能单独归功于仲裁器 |
| Hold90 当前 oracle-K 结构 | panel LR@0.5/0.6/0.7 = `69.72% / 49.57% / 24.52%`；mean IoU `0.562073` | 仍低于锁定 v92 的 mean IoU `0.564482`，因此整体不晋升 |
| Test100 | `100/100` valid、0 errors、ok `66`、degraded `34`、K match `95/100`、family `94/100`、real-x `98/100` | 可验证运行健壮性；该集合没有像素轨迹 GT，不能报告 LR/IoU |
| 官方风格本地混合链 | 小样本 LR@0.5 约 `10%` | 远低于当前替代 hybrid，未替换生产链 |

## 6. 仍然存在的问题

### P0：直接影响科研结果可信度

1. **同色、相切、交叉和长遮挡没有彻底解决。** 图像中有多处几何上自洽的连接方式时，仅凭像素无法唯一确定曲线身份。
2. **自动 K 与图例绑定仍非 100%。** Test100 仍有 5 张 K 不一致、6 张图型不一致；图例角色和曲线身份可能需要人工确认。
3. **真实坐标覆盖不完整。** 常见结果是 `x_real_y_pixel`，不能从 y 像素值直接报告绝对强度、积分面积或元素含量。
4. **当前 GPU 节点存在显存完整性故障。** 探针失败后必须保持 VLM 降级；换节点或修复驱动/硬件前不能宣称完整视觉链路稳定。

### P1：影响可维护性和可复现性

1. `lite_engine.py` 和 `mcp_servers/matcurvs_tool.py` 过大，规则与路由耦合；修改一个结构规则容易触发意外回归。
2. 配置模板与代码内 fallback 默认值不完全一致，例如 `use_postprocess`、`instance_router_enabled` 和 `official_hybrid_enabled`。部署时应显式配置，不依赖隐式 fallback。
3. 若干研究脚本和文档仍含开发机默认路径；干净的部署环境必须通过配置或环境变量覆盖。
4. 部分实验规则在固定 Hold 上未触发。审计结果中的 `0` 是“没有进入该路由”或“没有触发”，不能写成“验证有效”。
5. 缓存会显著缩短重复请求时间。验收准确率和首次延迟必须使用严格冷缓存；热命中只能说明重复调用体验。

### P2：产品与研究能力边界

1. 官方 foreground/subfigure checkpoint、raw40k 数据和完整官方复现仍缺失。
2. 本地文献默认是静态快照，不是实时数据库；RAG 结果必须区分本地证据、在线来源和通用模型知识。
3. 图谱解析只能给出图中可见信息。Rwp/GOF、相含量、价态面积比、绝对强度等需要原始数据、完整精修输出或额外实验条件。

## 7. 变更和回归原则

1. 新的通用规则必须说明触发条件、失败样例、扫描范围和关闭开关，不能按文件名或样本 hash 特判。
2. 只有同时改善主指标且不让预先定义的核心指标回退，才允许默认启用。
3. 实验规则用环境变量显式开启；缓存指纹必须包含规则开关、版本、源码指纹、checkpoint 和配置。
4. 上游代码修改必须保留 diff 和故障复现；项目适配继续放在 `matcurvs_patch/`。
5. Test 集不用于调参；调参使用 train/validation，最终只在锁定 Hold 做一次门禁。
6. 任何模型或规则结果都必须保留来源、坐标空间、置信度、降级/复核原因。

## 8. 快速核对命令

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

`scripts/check_gpu_memory_integrity.py` 只能证明当前启动周期和当前显存的回环结果；`/ready` 中的模型文件存在也不等于 GPU 可安全推理。
