# 模型资产与发布说明

Mat-AI 的 Git 仓库只保存模型加载代码、配置模板、资产清单和校验工具。模型权重、
训练归档、私有数据、运行数据库和用户上传文件都不进入 Git。

## 1. 资产分级

| 类型 | 示例 | 发布方式 | 缺失时的行为 |
| --- | --- | --- | --- |
| 公开预训练模型 | Qwen3-14B GGUF、Qwen3-VL、Qwen2.5-VL、Qwen3-Embedding、BGE reranker | 从 Hugging Face 下载；发布包应固定 revision 并登记 SHA-256 | 对应能力标记 `unavailable` 或 `degraded` |
| 上游 MatCurvs 权重 | Axis YOLO、Legend YOLO | 确认上游来源、许可证和再分发条款后放 Release/Hugging Face/对象存储 | 使用明确标注的备用路径，不冒充官方精度 |
| 项目训练 checkpoint | foreground hybrid、instance router | 私有对象存储或版本化模型包，并附 SHA-256 和训练来源 | 对应视觉阶段降级 |
| 小型线性规则模型 | evidence ranker、connection scorer | GitHub Release 或独立模型包；许可证清晰后再决定是否进入源码目录 | 使用确定性回退规则 |
| RAG 可选模型 | Qwen3-Embedding-0.6B、BGE reranker | 独立下载；索引由使用者构建 | 显式回退为 BM25 |

模型权重不要使用 `git add -f` 加入主仓库。大文件建议放 Hugging Face 或对象存储；
小型清单、示例和校验脚本可以留在 Git。

### 1.1 安装位置速查

以下路径都相对项目根目录：

| 能力 | 安装位置 | 说明 |
| --- | --- | --- |
| 文本对话（`llama-server`） | `models/Qwen3-14B-Q4_K_M.gguf` | `llama-server` 本身单独安装，不放 `models/` |
| 文本对话（Ollama） | Ollama 管理的模型库 | `ollama pull qwen3:14b`，不在仓库 `models/` |
| 视觉 VLM | `models/Qwen3-VL-4B-Instruct/`、`models/Qwen2.5-VL-7B-Instruct/` | Hugging Face 目录形式 |
| PaddleOCR | 环境 `.venv-paddle/`；模型缓存 `data/cache/paddlex/` | PP-OCRv5 `server_det`、`server_rec` 由 PaddleOCR 加载 |
| Plottracer/RapidOCR | 环境 `.venv-plottracer/` | CLI 为 `.venv-plottracer/bin/plottracer`，服务解释器为 `.venv-plottracer/bin/python` |
| Axis / Legend | `models/axisLine.pt` 或 `models/axis_yolo11_best.pt`；`models/legend.pt` 或 `models/legend_yolo11_best.pt` | 应与 `config.json` 路径一致 |
| 项目 foreground / instance | `models/mask2foremer_l1_q12_d3_h256_best.pt`、`models/instance_router_best.pt`；也接受 `training_runs/` 原始路径 | 项目替代 checkpoint；需授权模型包 |
| 小型线性模型 | `data/models/evidence_fusion_ranker_v3.json`、`data/models/curve_connection_scorer_v1.json` | 可选；缺失时用确定性默认权重 |
| RAG | `models/Qwen3-Embedding-0.6B/`、`models/BAAI-bge-reranker-v2-m3/` | 可选；缺失时使用 BM25 |

当前 manifest 中部分公开模型的 `revision` 仍为 `unrecorded-local-snapshot`，且未登记全部
文件大小与 SHA-256。因此当前仓库可复现代码、接口、工具契约和显式降级行为，但不能
承诺不同时间下载的模型权重产生完全相同的推理结果。达到 bit-exact 复现需要先补齐固定
revision、SHA-256 和模型包发布记录。

## 2. 资产清单

唯一清单：

```text
deploy/model_assets.manifest.json
```

清单记录逻辑 ID、用途、候选相对路径、已知大小、SHA-256、许可证状态、所属
profile、推荐发布方式以及缺失时的降级行为。当前 profile 为 `chat`、
`full_demo` 和 `rag`；它们是资产分组，不是准确率档位。

## 3. 本地校验

```bash
# 检查完整演示资产
python scripts/verify_model_assets.py --profile full_demo --json

# 同时校验已记录的单文件 SHA-256
python scripts/verify_model_assets.py --profile full_demo --verify-hash --json

# 可选 RAG 资产；缺失时允许返回报告
python scripts/verify_model_assets.py --profile rag --allow-missing --json
```

`ok=true` 只说明清单中声明的路径、大小和可用摘要通过，不证明 GPU 显存健康、
许可证已经允许再分发，也不证明推理精度。

脚本退出码：

- `0`：资产满足检查，或使用 `--allow-missing` 且所有待检资产均为 `missing`；
- `2`：存在缺失、大小不符、哈希不符或目录级哈希不可计算。

使用 `--allow-missing` 时退出码可被故意处理为 `0`，但 JSON 中的 `ok` 仍为 `false`、`summary` 仍记录 `missing`；这表示“可选能力未安装且已接受降级”，不是“资产已就绪”。

`--profile chat` 检查清单中声明的本地 GGUF 资产；使用 Ollama 时应以模型服务的 `/api/tags`
和 `/ready` 为准。`--profile full_demo` 检查完整视觉演示所需的本地模型包。

## 4. 配置与加载

`config.json` 是部署机本机配置，不提交 Git。公开模板 `config.example.json`
使用项目相对路径，例如：

```text
models/Qwen3-14B-Q4_K_M.gguf
models/Qwen3-VL-4B-Instruct/
models/Qwen2.5-VL-7B-Instruct/
models/axisLine.pt
models/legend.pt
models/mask2foremer_l1_q12_d3_h256_best.pt
models/instance_router_best.pt
training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt  # 可选回退路径
training_runs/embedding_mix725_v2_1e/embedding_best.pt                  # 可选回退路径
data/models/evidence_fusion_ranker_v3.json
data/models/curve_connection_scorer_v1.json
```

OCR 与 Plottracer 使用隔离环境，不走 `models/`：

```text
.venv-paddle/bin/python             PaddleOCR 服务与离线回退
data/cache/paddlex/                 PP-OCRv5 模型缓存
.venv-plottracer/bin/python         Plottracer 常驻服务
.venv-plottracer/bin/plottracer     可选命令行回退
```

加载流程应保持以下顺序：

```text
读取 config.json
-> 解析项目相对路径或环境变量覆盖
-> 按 manifest 检查存在性、大小和可选 SHA-256
-> 检查 Python/CUDA/GPU 完整性
-> 标记 ready / degraded / unavailable
-> 请求时懒加载，并显式释放过期模型
```

## 5. 发布包要求

独立模型包至少包含：

- 上游仓库或训练运行标识、固定 revision；
- 实际文件及 `SHA256SUMS`；
- 许可证和模型卡；
- 训练数据来源及再分发权限说明；
- 与本项目使用的 Transformers/PyTorch/CUDA 版本要求；
- 缺失、损坏和 GPU 不可用时的降级说明。

项目源码的 Apache-2.0 许可证不会自动覆盖第三方预训练权重、训练图片、论文数据或
受限 checkpoint。对外发布前必须逐项确认。

## 6. MatCurvs 完整视觉资产为何不随 Git 发布

`matcurvs_patch/` 是本项目的生产适配与规则层；外部 `matcurvs_repo/` 是可选上游源码；
`mcp_servers/matcurvs_tool.py` 是对外工具入口。主仓库不包含论文使用的完整视觉权重：

1. 上游公开仓库是 code-only，未提供 `mask2foremer_q12_d3_h256_best.pt`、
   `subfigure_yolo11x_best.pt` 和 raw40k 数据；
2. 第三方权重与项目训练 checkpoint 的许可证、训练谱系和再分发权限需要逐项确认；
3. 权重体积大，应使用版本化模型包、Hugging Face Release 或对象存储，而不是 Git；
4. 缺少权重时必须走已登记的 Plottracer/轻量/OCR/OpenCV 降级路径，并标明
   `degraded` 或 `review_required`，不能冒充官方 checkpoint 结果。

推荐的完整视觉发布物是一个独立的 `matcurvs-visual-assets-vX` 模型包，包含
`deploy/model_assets.manifest.json` 所需的路径、固定 revision、`SHA256SUMS`、
许可证、依赖版本和降级说明。使用者取得授权模型包后放入 `models/`，再由
`config.json` 指向实际路径；主 Git 仓库保持轻量和可审计。
