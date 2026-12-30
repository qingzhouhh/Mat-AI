# 模型、Checkpoint 与基线审计

审计快照：`f2dc0b7`  
机器可读清单：`deploy/model_assets.manifest.json`  
说明：本页记录仓库现状，不新增模型、不改权重、不改生产开关。

## 1. 资产总览

清单共登记 13 个资产，分为公开上游模型和项目模型两组。权重不进入 Git。当前验证结果：

- `chat`：1/1 通过；
- `full_demo`：11/11 通过；
- `project_models`：8/8 通过，全部完成 SHA256 校验；
- 可选 `rag` 模型不属于最小演示必需资产，是否可用取决于本地下载状态。

### 1.1 公开上游模型

| ID | 上游仓库 | 本地位置 | 作用 | Profile | 当前边界 |
| --- | --- | --- | --- | --- | --- |
| `chat-qwen3-14b-q4-k-m` | `Qwen/Qwen3-14B-GGUF` | `models/Qwen3-14B-Q4_K_M.gguf` | 文本 Agent、规划、开放问答 | `chat`、`full_demo` | 由 `llama-server` 运行；缺失时确定性工具可用，对话能力不可用 |
| `vision-qwen3-vl-4b` | `Qwen/Qwen3-VL-4B-Instruct` | `models/Qwen3-VL-4B-Instruct/` | 面板分类、曲线计数与视觉复核 | `full_demo` | 需要健康 GPU；缺失时视觉阶段降级 |
| `vision-qwen2-5-vl-7b` | `Qwen/Qwen2.5-VL-7B-Instruct` | `models/Qwen2.5-VL-7B-Instruct/` | 更高精度曲线计数和复核候选 | `full_demo` | 显存占用更高；失败时使用较轻模型或规则路径 |
| `rag-qwen3-embedding-0-6b` | `Qwen/Qwen3-Embedding-0.6B` | `models/Qwen3-Embedding-0.6B/` | 可选本地稠密检索 | `rag` | 缺失时回退 BM25 |
| `rag-bge-reranker-v2-m3` | `BAAI/bge-reranker-v2-m3` | `models/BAAI-bge-reranker-v2-m3/` | 可选检索重排 | `rag` | 缺失时保留 BM25 或嵌入排序 |

### 1.2 项目模型与适配权重

| ID | 资产 | 本地位置 | 作用 | 来源与状态 |
| --- | --- | --- | --- | --- |
| `matcurvs-axis-yolo` | `axisLine.pt` | `models/axisLine.pt` | 坐标轴和绘图区检测 | MatCurvs 上游权重适配，匹配上游 manifest；非本项目训练 |
| `matcurvs-legend-yolo` | `legend.pt` | `models/legend.pt` | 图例区域检测 | MatCurvs 上游权重适配，匹配上游 manifest；非本项目训练 |
| `project-foreground-hybrid` | `mask2foremer_l1_q12_d3_h256_best.pt` | `models/` 或 `training_runs/l1_foreground_20261210/` | 前景墨迹分割候选 | 本项目训练；只在 guarded hybrid 分支使用 |
| `project-instance-router` | `instance_router_best.pt` / `embedding_best.pt` | `models/` 或 `training_runs/embedding_mix725_v2_1e/` | 曲线实例和中心线候选 | 本项目训练，`production_promoted=false`；由 `ink_router` 受控选择 |
| `evidence-fusion-ranker-v3` | `evidence_fusion_ranker_v3.json` | `data/models/evidence_fusion_ranker_v3.json` | 35 维候选证据线性排序 | 本项目训练；当前 `use_evidence_ranker=false` |
| `curve-connection-scorer-v1` | `curve_connection_scorer_v1.json` | `data/models/curve_connection_scorer_v1.json` | 8 维相邻轨迹连接评分 | 本项目训练；缺失时回退确定性连接代价 |
| `band-gap-rf-model` | `band_gap_rf.pkl` | `models/band_gap_rf.pkl` | 成分特征预测带隙 | 本项目训练，近似预测，不作为 Materials Project 真值 |
| `band-gap-rf-metadata` | `band_gap_meta.json` | `models/band_gap_meta.json` | 带隙模型单位、来源与验证信息 | 必须与模型成对加载 |

## 2. 固定摘要与版本

以下 SHA256 已由 `scripts/verify_model_assets.py --verify-hash` 校验。

| 资产 | 字节数 | SHA256 |
| --- | ---: | --- |
| `Qwen3-14B-Q4_K_M.gguf` | 9,001,752,960 | `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0` |
| `axisLine.pt` | 114,394,713 | `cfec499d888fdf28f4475b2f2a040fc6a3275d2b0c34fabee6d9ebe816512569` |
| `legend.pt` | 114,417,241 | `9e1bbdfcabeff45a0faa19eb276b97a96d9ba3f96b0f561eae48832df0403310` |
| Foreground checkpoint | 301,236,691 | `747ce0d456024216c86c6795238d1244e009296f3aa82d8fa37d36c75dc6f354` |
| Instance/Embedding checkpoint | 238,237,843 | `0bef8266b1f45b338915b298aa107b9b24b8e23e31b87e5dd9f4b760fe4a8dcd` |
| Evidence fusion ranker v3 | 6,232 | `d0e8a70483e4460b360d7518004fb1c21e668c17280f9de8a28e27a56b3b3b4b` |
| Curve connection scorer v1 | 1,832 | `10b466793fab6aed7de82b294e6e663890a97f817e0be570bf621df6f57d5184` |
| `band_gap_rf.pkl` | 25,112,002 | `f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e` |
| `band_gap_meta.json` | 388 | `fe6f824454d8ab33941cb87e75f6accede96f29f238bf08c5a8bd49284a2c907` |

两个 Qwen-VL 目录和两个 RAG 目录在 manifest 中固定了上游 revision，但当前清单没有记录目录内逐文件 SHA256；目录存在性通过，不能据此声称每个 tensor 文件都和固定 revision 完全一致。

## 3. 已有可核对指标

不同任务的指标不可横向比较。前景 mask IoU、曲线轨迹 LR、曲线计数 MAE 和带隙回归 R² 分开阅读。

### 3.1 Foreground

训练记录：`training_runs/l1_foreground_20261210/`  
选定 checkpoint：epoch 2，SHA256 见第 2 节。

| 指标 | 数值 |
| --- | ---: |
| IoU | 0.5016507336 |
| Precision | 0.5904756781 |
| Recall | 0.7693083294 |
| F1 | 0.6681323724 |

`split.json` 记录 seed 42、94 个训练面板和 20 个验证面板，并引用被排除的 Hold90。该指标是**二值前景 mask 指标**，不是端到端曲线 LR，也不代表已完整替代官方 MatCurvs。

### 3.2 Instance / Embedding / Centerline

训练记录：`training_runs/embedding_mix725_v2_1e/run_manifest.json`  
训练数据：`l1_instance_v3_overlap_ignore` 的 train/val，加上 `mix793_v2` 合成数据。  
训练参数：1 epoch、batch size 2、image size 640、学习率 `5e-6`、encoder frozen、independent decoder、validation threshold 0.7。

| 数据口径 | LR@0.5 | Purity | Coverage | Centerline F1 | Centerline Chamfer | Foreground IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.4016667 | 0.8959280 | 0.6016824 | 0.2437817 | 3.2543 px | 0.5168535 |
| Locked hold（89 面板） | 0.3419476 | 0.8788456 | 0.5424479 | 0.2582497 | 7.1761 px | 0.4932109 |

Hold 上 LR@0.5 相对记录中的上一版 `0.3184` 提升 `2.35` 个百分点。但 checkpoint 仍标记为 `routed_candidate`、`production_promoted=false`，不能全局替换 Plottracer。

### 3.3 Ink-support 路由

清单：`training_runs/ink_support_router_mix725_v2.manifest.json`  
该路由对实例候选做墨迹覆盖检查，失败或低于阈值时保留基线。清单记录 `decision=runtime_enabled`、`production_promoted=true`，与“实例 checkpoint 本身未全局晋级”是两个层次。

| 数据口径 | 基线 Panel LR@0.5 | Router Panel LR@0.5 | 基线 Curve-weighted LR@0.5 | Router Curve-weighted LR@0.5 | 切换数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 0.4575 | 0.5075 | 0.4667 | 0.4889 | 未记录 |
| Locked hold | 0.4817 | 0.4928 | 0.5369 | 0.5419 | 1 |

另有一个 guarded instance router 记录为 `benchmark_only`、`production_promoted=false`，不得与该 runtime-enabled 路由混写。

### 3.4 Evidence fusion ranker v3

模型：Ridge，`strength=100`，35 维图像与轨迹证据特征。  
数据：91 个面板、66 篇论文、417 个候选；5 折按 `paper_id` 分组交叉验证。

| 指标 | 旧规则 | Ridge `strength=100` |
| --- | ---: | ---: |
| Mean matched IoU | 0.501425 | 0.520836 |
| Curve-weighted LR@0.5 | 0.632353 | 0.647059 |
| Curve-weighted LR@0.6 | 0.382353 | 0.411765 |
| Curve-weighted LR@0.7 | 0.127451 | 0.151961 |

这是分组交叉验证结果，不是独立 Holdout。当前配置 `use_evidence_ranker=false`，运行时应使用确定性融合规则。

### 3.5 Curve connection scorer v1

模型：正则化线性分类器，`C=0.05`，类别均衡，8 维特征；数据记录为 61 个已用面板、46 篇论文。

| 验证口径 | Accuracy | ROC-AUC | Average Precision | Log loss |
| --- | ---: | ---: | ---: | ---: |
| 默认连接评分 | 0.675828 | 0.911819 | 0.971870 | 0.905755 |
| Grouped CV | 0.894066 | 0.917943 | 0.970651 | 0.322628 |

结果用于连接代价排序，不能直接当作端到端曲线结构指标。

### 3.6 Band-gap Random Forest

训练脚本：`scripts/train_bandgap.py`  
模型参数：200 棵树、`max_depth=12`、`min_samples_leaf=2`、`random_state=42`。  
数据：Materials Project 带隙数据，成分特征输入，训练样本数记录为 13,658。

| 指标 | 数值 |
| --- | ---: |
| Test R² | 0.6151 |
| Test MAE | 0.7307 eV |

该模型是本地近似预测。查询材料真实性质时应优先使用 Materials Project 数据和明确来源。

## 4. 锁定 MatCurvs Hold90 基线

私有内部清单：90 个面板、203 条 GT 曲线，manifest SHA256：

```text
6d17ebb724cc471aaf1f5753dbf3b2fc8c1097bf908d26d8253c17612e7193af
```

该数据不随公开仓库分发，因此下列数字是内部版本 Gate，不是外部安装后的默认可复现指标。

### 4.1 锁定回归基线 v92

条件：Oracle-K、Native 像素坐标、冷缓存。

| 指标 | 数值 |
| --- | ---: |
| Panel LR@0.5 / 0.6 / 0.7 | 70.00% / 50.35% / 25.85% |
| Curve-weighted LR@0.5 / 0.6 / 0.7 | 71.43% / 53.69% / 30.54% |
| Mean matched IoU | 56.45% |
| Median / Mean panel latency | 7.0625 s / 8.9910 s |

### 4.2 锁定 Auto-K 基线 v93

| 指标 | 数值 |
| --- | ---: |
| Exact-K rate | 61.11%（55/90） |
| Mean absolute count error | 0.60 |

v93 同时记录 x 轴标定率 90/90；有 x tick GT 的 61 个面板，归一化刻度误差均值为 0.006016；图例没有人工 GT，因此只能报告覆盖率和置信度，不能报告绑定准确率。

### 4.3 后续候选 p0p1p2

该候选 `promoted=false`，不能写成锁定基线。Native Oracle-K 指标低于锁定 v92：

| 指标 | p0p1p2 Native | 说明 |
| --- | ---: | --- |
| Panel LR@0.5 / 0.6 / 0.7 | 69.72% / 49.57% / 24.52% | 低于 v92 |
| Curve-weighted LR@0.5 / 0.6 / 0.7 | 71.92% / 52.22% / 29.06% | 不得与 Native/Panel 混写 |
| Mean matched IoU | 56.21% | 低于 v92 |

该报告还单独记录 Range-aligned 指标：Panel LR@0.5/0.6/0.7 为 `58.59% / 35.44% / 9.26%`，Mean matched IoU 为 `50.75%`。Range-aligned 只用于检查固定范围后的相对形状一致性，不能代替 Native。

## 5. 当前生产与实验状态

| 能力 | 当前状态 | 判定依据 |
| --- | --- | --- |
| 文本模型问答 | 生产能力，需模型在线 | `chat` profile、`llama-server` 探针 |
| 确定性工具 | 生产能力，不依赖 GPU | MCP 工具和规则路径 |
| Lite 引擎 | 默认生产路径 | `use_lite_engine=true` |
| Plottracer | 默认生产辅助路径 | `use_plottracer=true`，缺失时降级 |
| Foreground checkpoint | 受控候选 | guarded hybrid，不能宣称官方完整模型 |
| Instance checkpoint | 受控候选 | `production_promoted=false`，由 runtime-enabled ink router 选择 |
| Evidence ranker v3 | 实验/可选资产 | 配置 `use_evidence_ranker=false` |
| Evidence fusion 确定性规则 | 默认启用 | `DEFAULT_CFG.use_evidence_fusion=true`，配置未覆盖 |
| Connection scorer | 规则可开关 | 连接评分路径使用，失败回退默认代价 |
| 官方 MatCurvs hybrid | 关闭 | `official_hybrid_enabled=false` |
| Axis / Legend YOLO | 生产辅助模型 | CPU 推理；缺失时几何/OCR 回退 |
| Band-gap RF | 近似预测能力 | `predict_property`，不替代 Materials Project |

## 6. 独立运行组件

| 组件 | 本地位置约定 | 作用 | 当前审计结论 |
| --- | --- | --- | --- |
| `llama-server` 或 Ollama | 系统可执行文件 | 文本模型服务 | 不在 `models/`；需由部署准备 |
| PaddleOCR 环境 | `.venv-paddle/` 或部署指定环境 | OCR 模型 `PP-OCRv5_server_det` / `PP-OCRv5_server_rec` | 不在模型 manifest 中；服务 socket 可按部署配置 |
| Plottracer 环境 | `.venv-plottracer/` 或部署二进制 | 曲线追踪与 Axis 辅助 | 独立常驻服务；缺失时降级 |
| RapidOCR 环境 | `.venv-plottracer/` 或部署指定 Python | 轻量 OCR 回退 | 进程/配置存在性需部署检查 |
| MinerU / Docling | 可选 PDF 后端 | 版面感知 PDF 提取 | 不属于演示最小闭环 |

## 7. 无法仅凭仓库完全复现的历史结果

| 结果 | 已有证据 | 缺失项 | 结论 |
| --- | --- | --- | --- |
| Foreground 最佳 epoch 指标 | 权重 SHA、`metrics.csv`、`split.json` | 该 run 没有 `run_manifest.json`；完整命令行、训练代码 commit 和源数据版本未固定 | 可核对历史数字，不能仅靠仓库精确重跑同一训练 |
| Instance / Centerline 与 ink router | `run_manifest.json`、checkpoint SHA、router manifest、指标 | 训练代码 commit 未写入；部分数据目录不进入 Git | 在当前节点可追踪，公开仓库不能完整重跑 |
| Evidence ranker v3 | 线性权重、特征数、GroupKFold 结果、`train_candidates.json` | 无训练脚本和统一 dataset report；仅 CV，无独立 Holdout | 结果不能当作端到端验收数字 |
| Connection scorer v1 | 权重、元数据、分组验证结果 | 无训练脚本和统一 dataset report；训练 manifold 引用本地绝对路径 | 可运行并核对权重，不能仅凭仓库重训 |
| Axis / Legend | manifest、SHA、上游来源说明 | 本项目无训练参数和独立评测报告 | 只能证明权重匹配与资产存在 |
| Band-gap RF | 训练脚本、训练/测试 parquet、meta 与权重 SHA | 未记录训练 commit；无第二独立外部测试集 | 可用脚本复现训练流程，但测试集不是外部 Holdout |
| Hold90 v92 / v93 / p0p1p2 | 报告、锁定协议、manifest SHA | 私有数据和原始标注不公开 | 外部无法复现这些具体数值 |

推理设备和时延同样没有按统一口径覆盖全部模型。当前能确认 Axis/Legend 固定在 CPU 推理、Embedding/Centerline 支持 CPU/GPU 回退，且 Hold90 v92 记录了冷缓存面板时延中位数与均值；其余独立模型缺少“设备、冷/热缓存、加载耗时、P50/P95 推理时延”的成对记录，因此不能跨模型比较速度。这项缺口由统一 Model Runtime 在阶段 1/6 补齐。

## 8. 配置与发布风险

1. 当前 `models/` 是外部目录符号链接；部署时必须保证目标目录存在且可读。
2. 当前运行时配置使用机器路径，示例配置使用相对路径。不要把运行配置直接提交。
3. Qwen-VL 和 RAG 目录缺少目录级哈希验证；后续模型资产脚本应记录递归文件清单与总哈希。
4. 模型许可证字段中，多项为 `UNVERIFIED`；公开再分发前必须核对体重许可，不能只依据上游代码许可证。
5. 当前没有统一 Model Registry 在一次调用中同时返回模型 ID、权重 SHA、设备、加载耗时和降级原因，这是阶段 1/6 的主要改造点。
