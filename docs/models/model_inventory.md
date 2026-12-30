# Mat-AI 模型与 Checkpoint 清单

本文是阶段一的模型登记表。机器可读的下载来源、路径、大小和摘要以 [`deploy/model_assets.manifest.json`](../../deploy/model_assets.manifest.json) 为准；权重、训练集和实验 checkpoint 不进入 Git。

## 1. 公开上游模型

| ID | 模型 | 本地位置 | 作用 | 缺失时 |
| --- | --- | --- | --- | --- |
| `chat-qwen3-14b-q4-k-m` | Qwen3-14B Q4_K_M | `models/Qwen3-14B-Q4_K_M.gguf` | 文本 Agent、规划与开放问答 | 对话不可用，确定性工具继续工作 |
| `vision-qwen3-vl-4b` | Qwen3-VL-4B-Instruct | `models/Qwen3-VL-4B-Instruct/` | 面板分类、曲线计数与视觉复核 | 视觉阶段降级 |
| `vision-qwen2-5-vl-7b` | Qwen2.5-VL-7B-Instruct | `models/Qwen2.5-VL-7B-Instruct/` | 更高精度曲线计数与复核候选 | 使用较轻视觉模型或规则路径 |
| `rag-qwen3-embedding-0-6b` | Qwen3-Embedding-0.6B | `models/Qwen3-Embedding-0.6B/` | 可选本地文献 dense 检索 | 回退 `bm25_only` |
| `rag-bge-reranker-v2-m3` | BGE reranker v2-m3 | `models/BAAI-bge-reranker-v2-m3/` | 可选文献重排 | 保留 BM25 或嵌入排序结果 |

来源仓库和 revision 固定在上面的 manifest 中。

## 2. 项目模型与训练 checkpoint

| 模型或资产 | 本地位置 | 训练任务 | 当前定位 | 已知指标与边界 |
| --- | --- | --- | --- | --- |
| Axis detector | `models/axisLine.pt` | 坐标轴与绘图区检测 | 项目推理资产 | 用于轴线和图框候选，不直接给出物理刻度 |
| Legend detector | `models/legend.pt` | 图例区域检测 | 项目推理资产 | 检测区域后仍需 OCR 与曲线颜色/顺序绑定 |
| Foreground checkpoint | `models/mask2foremer_l1_q12_d3_h256_best.pt` | 曲线墨迹前景分割 | 项目训练的替代 checkpoint，受保护地进入混合路径 | 选模记录：二值前景 IoU `0.50165`、F1 `0.66813`；不是端到端曲线 LR/IoU |
| Instance router checkpoint | `models/instance_router_best.pt` | 实例候选与路由评分 | 候选，不全局替换 Plottracer | 独立 Hold 曲线级 LR@0.5 `34.19%`；`production_promoted=false` |
| Evidence fusion ranker v3 | `data/models/evidence_fusion_ranker_v3.json` | 候选曲线证据排序 | 生产规则权重，缺失时回退确定性排序 | 论文分组交叉验证，不能当作 Hold90 端到端指标 |
| Curve connection scorer v1 | `data/models/curve_connection_scorer_v1.json` | 相邻轨迹连接评分 | 生产连接代价辅助，缺失时回退默认权重 | 分组验证 accuracy `89.41%`、ROC-AUC `0.9179`、AP `0.9707` |
| Band-gap Random Forest | `models/band_gap_rf.pkl` | 成分配方特征到带隙回归 | 本地近似预测 | 测试集 R² `0.6151`、MAE `0.7307 eV`；不替代 Materials Project 真值 |
| Band-gap metadata | `models/band_gap_meta.json` | 记录来源、特征和单位 | 与 RF 模型成对加载 | 缺失时模型视为不完整 |

指标必须连同数据来源、切分方式和任务口径阅读。前景 mask IoU、分组交叉验证准确率、Hold90 曲线 LR 和材料性质 MAE 不能横向比较。

## 3. 独立运行组件

| 组件 | 运行位置 | 用途 | 缺失时 |
| --- | --- | --- | --- |
| `llama-server` 或 Ollama | 系统环境，不放 `models/` | 运行本地文本模型 | 开放问答不可用 |
| PaddleOCR 环境 | `.venv-paddle/` | 坐标轴和文本 OCR | 坐标与标签解析降级 |
| Plottracer 环境 | `.venv-plottracer/` | 曲线提取常驻服务 | 进入轻量、OpenCV 或复核路径 |
| MinerU / Docling 等 PDF 后端 | 独立环境 | 复杂 PDF 解析 | PDF 可能为 `partial` |

## 4. 实验 checkpoint 登记要求

每个进入生产候选的训练产物至少记录：

```text
model_id
checkpoint_path
checkpoint_sha256
training_script
training_data_manifest
split_policy
loss_and_selector
validation_metrics
holdout_metrics
production_promoted
fallback_behavior
```

完整训练数据和实验 checkpoint 保留在本地或外部模型仓库，不提交到 Git。

