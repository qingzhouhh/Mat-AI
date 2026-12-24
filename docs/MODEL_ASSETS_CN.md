# 模型资产准备与校验

Mat-AI 的 Git 仓库只保存源码、配置模板、资产清单、依赖清单和校验工具。模型权重、训练数据、用户文件和运行数据库不会随源码提供。

需要准备的资产分为两类：

1. **模型权重**：包括 **公开上游模型** 和 **项目模型**。公开上游模型的来源和 revision 固定在 [`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json)；项目模型统一放在 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main)，页面根目录直接列出全部文件。
2. **独立运行组件**：`llama-server`/Ollama、PaddleOCR、Plottracer、PDF 解析后端等，不是模型权重，不放在 `models/` 中，应按部署指南分别安装。

仓库脚本使用以下 profile：

| profile | 下载内容 |
| --- | --- |
| `chat` | Qwen3-14B 文本模型 |
| `project_models` | 8 个项目模型 |
| `full_demo` | 文本模型、两个视觉模型和 8 个项目模型 |
| `rag` | 可选的 embedding 与 reranker 模型 |
| `all` | 清单中的全部模型 |

## 1. 模型权重

### 1.1 公开上游模型

| 模型 | 上游仓库 | 本地位置 | 作用 | 输入 → 输出 | 缺失时 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-14B Q4_K_M | [Qwen/Qwen3-14B-GGUF](https://huggingface.co/Qwen/Qwen3-14B-GGUF) | `models/Qwen3-14B-Q4_K_M.gguf` | Agent 规划、材料问答、答案组织 | 问题、上下文和工具证据 → 计划或自然语言答案 | 开放问答不可用；确定性工具继续工作 |
| Qwen3-VL-4B-Instruct | [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `models/Qwen3-VL-4B-Instruct/` | 面板分类、曲线计数复核和视觉一致性判断 | 图谱或面板图像 + 提示 → 类别、计数候选或说明 | 对应 VLM 阶段降级 |
| Qwen2.5-VL-7B-Instruct | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | `models/Qwen2.5-VL-7B-Instruct/` | 曲线计数主模型和 PDF 曲线工作流输入 | 曲线图或面板图像 + 提示 → 曲线数候选 | 回退缓存、传统视觉或复核状态 |
| Qwen3-Embedding-0.6B | [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | `models/Qwen3-Embedding-0.6B/` | 本地文献 dense embedding 与语义召回 | 文本 → 向量 | 检索显式回退为 `bm25_only` |
| BGE reranker v2-m3 | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `models/BAAI-bge-reranker-v2-m3/` | 候选文献片段重排 | 查询 + 候选片段 → 排序分数 | 保留基础检索结果并标记降级 |

`deploy/model_assets.manifest.json` 为每个公开模型记录了固定 revision。安装命令行客户端后，按清单选择版本下载，例如：

```bash
python -m pip install -r deploy/requirements-model-download.txt
mkdir -p models

# 文本模型；精确 revision 以 manifest 为准
hf download Qwen/Qwen3-14B-GGUF Qwen3-14B-Q4_K_M.gguf \
  --revision 530227a7d994db8eca5ab5ced2fb692b614357fd \
  --local-dir models

# 视觉模型目录
hf download Qwen/Qwen3-VL-4B-Instruct \
  --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
  --local-dir models/Qwen3-VL-4B-Instruct
```

推荐使用仓库脚本按清单固定 revision 下载：

```bash
"$MATERIAL_AGENT_PYTHON" -m pip install -r deploy/requirements-model-download.txt
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py --profile chat --json
```

需要完整文本和视觉能力时使用 `--profile full_demo`；也可在命令末尾加 `--dry-run` 查看下载计划。

### 1.2 项目模型

统一页面：

```text
https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main
```

推荐使用仓库脚本一次完成固定 revision 下载和本地放置：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/download_model_assets.py \
  --profile project_models --json
```

也可以直接打开 [Mat-AI-model 页面根目录](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main) 手动下载，再按下表放置。页面根目录列出以下 8 个文件。

| 页面文件 | 本地位置 | 任务 | 输入 → 输出 | 生产链路作用 | 缺失或失败时 |
| --- | --- | --- | --- | --- | --- |
| `axisLine.pt` | `models/axisLine.pt` | 坐标轴与绘图区检测 | 图谱图像 → 坐标轴/绘图区候选框、类别、置信度 | 为 OCR 裁切、坐标标定与绘图区隔离提供候选框；检测框本身不是刻度值 | 回退整图 OCR、局部绘图区探测和规则定位 |
| `legend.pt` | `models/legend.pt` | 图例区域检测 | 图谱图像 → 图例框与置信度 | 裁出图例区域交给 OCR，再与曲线颜色或顺序绑定 | 图例绑定保持未确认并进入复核 |
| `mask2foremer_l1_q12_d3_h256_best.pt` | `models/mask2foremer_l1_q12_d3_h256_best.pt` | 曲线墨迹前景分割 | 绘图区 RGB 图像 → 像素级前景概率或二值 mask | 为前景候选、遮挡救援和轨迹分离提供墨迹区域；不直接输出峰位或物相 | 回退 Plottracer、轻量引擎、OCR/OpenCV |
| `instance_router_best.pt` | `models/instance_router_best.pt` | 实例可分离性判断与候选路由 | 绘图区图像 + 候选曲线数 K → 实例候选与路由置信信息 | 在启用时与 Plottracer/基线候选比较墨迹支持度、K 一致性和 score margin | 保留基线候选并记录降级原因 |
| `evidence_fusion_ranker_v3.json` | `data/models/evidence_fusion_ranker_v3.json` | 候选轨迹证据融合排序 | 覆盖、跨度、间隙、图例冲突等特征 → 0–1 质量分 | 对多个候选轨迹做确定性排序；不生成新轨迹 | 使用内置确定性规则权重 |
| `curve_connection_scorer_v1.json` | `data/models/curve_connection_scorer_v1.json` | 轨迹连接评分 | 相邻端点/轨迹的颜色、间隙、方向、曲率、宽度和重叠特征 → 0–1 连接分 | 辅助重合、遮挡、交叉和相切区域的轨迹连接 | 使用内置默认连接权重并保留复核提示 |
| `band_gap_rf.pkl` | `models/band_gap_rf.pkl` | 基于成分特征的带隙近似预测 | 化学式解析出的 11 维成分特征 → 带隙预测值 | `predict_property` 的本地快速预测；不替代 Materials Project 真值 | 返回 `model_missing` 或 `not_trained` |
| `band_gap_meta.json` | `models/band_gap_meta.json` | 带隙模型元数据 | 模型版本、特征、数据来源、指标和单位说明 → 解释信息 | 与随机森林模型成对加载，并写入结果来源 | 带隙模型视为不完整 |

#### 1.2.1 网页下载

1. 打开 [qingzhouhh/Mat-AI-model · main](https://huggingface.co/qingzhouhh/Mat-AI-model/tree/main)。
2. 在根目录选择所需文件并下载。
3. 按上表放入 `models/` 或 `data/models/`。

如果只需要部分能力，可以只下载对应文件。缺失资产必须保留为未就绪或降级状态。

## 2. 独立运行组件

| 组件 | 本地位置 | 用途 | 缺失时 |
| --- | --- | --- | --- |
| `llama-server` 或 Ollama | 系统安装目录；不放入 `models/` | 运行文本对话模型 | 开放问答不可用，确定性工具和文件分析仍可使用 |
| `.venv-paddle/` | 仓库根目录 | PaddleOCR 和 PP-OCRv5 坐标轴 OCR 服务 | 坐标轴 OCR 与部分视觉解析降级 |
| `.venv-plottracer/` | 仓库根目录 | Plottracer + RapidOCR 常驻服务 | 曲线提取进入轻量/OpenCV 或复核路径 |
| MinerU/Docling 等 PDF 后端 | 独立安装环境 | 复杂 PDF 版式、表格和 Figure 解析 | PDF 结果可能为 `partial` |

安装步骤和启动命令见 [操作与 Harness 接入指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## 3. 目录与配置

默认配置使用项目相对路径：

```text
models/Qwen3-14B-Q4_K_M.gguf
models/Qwen3-VL-4B-Instruct/
models/Qwen2.5-VL-7B-Instruct/
models/axisLine.pt
models/legend.pt
models/mask2foremer_l1_q12_d3_h256_best.pt
models/instance_router_best.pt
models/band_gap_rf.pkl
models/band_gap_meta.json
data/models/evidence_fusion_ranker_v3.json
data/models/curve_connection_scorer_v1.json
```

`config.json` 由 `config.example.json` 复制，不应提交到 Git。若 `models/` 是指向外部权重盘的符号链接，`hf download --local-dir` 应直接指向真实权重目录；仓库内校验和下载脚本可追加 `--external-models-dir /path/to/real/models`。

## 4. 校验

```bash
# 文本模型
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py --profile chat --json

# 完整视觉与曲线模型
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile full_demo --verify-hash --json

# 可选 RAG 模型；缺失时允许返回报告
"$MATERIAL_AGENT_PYTHON" scripts/verify_model_assets.py \
  --profile rag --allow-missing --json
```

`ok=true` 表示清单中的路径、大小或已登记摘要通过，不代表 GPU 显存健康、模型精度或上游许可证允许任意再分发。GPU 显存还需单独检查：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/check_gpu_memory_integrity.py --json
```

## 5. 资产边界

- 不把模型权重、训练数据或实验 checkpoint 提交到 Git。
- 不从渲染图反推 Rwp/GOF、相含量、绝对强度或元素含量；这些指标需要原始谱表、精修输出或额外实验条件。
- GPU 进程存在不等于 GPU 显存健康；完整性检查失败时应降级或更换节点。
- 第三方模型、数据集和论文资源保留各自许可与引用要求，详见 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。
- 机器可读的唯一资产清单位于 [`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json)。
