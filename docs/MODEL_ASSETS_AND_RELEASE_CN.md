# 模型资产与发布说明

Mat-AI 的 Git 仓库只保存模型加载代码、配置模板、资产清单和校验工具。模型权重、
训练归档、私有数据、运行数据库和用户上传文件都不进入 Git。

## 1. 资产分级

| 类型 | 示例 | 发布方式 | 缺失时的行为 |
| --- | --- | --- | --- |
| 公开预训练模型 | Qwen3-14B GGUF、Qwen3-VL、Qwen2.5-VL、Qwen3-Embedding、BGE reranker | 从 Hugging Face 按固定 revision 下载 | 对应能力标记 `unavailable` 或 `degraded` |
| 上游 MatCurvs 权重 | Axis YOLO、Legend YOLO | 确认上游来源、许可证和再分发条款后放 Release/Hugging Face/对象存储 | 使用明确标注的备用路径，不冒充官方精度 |
| 项目训练 checkpoint | foreground hybrid、instance router | 私有对象存储或版本化模型包，并附 SHA-256 和训练来源 | 对应视觉阶段降级 |
| 小型线性规则模型 | evidence ranker、connection scorer | GitHub Release 或独立模型包；许可证清晰后再决定是否进入源码目录 | 使用确定性回退规则 |
| RAG 可选模型 | Qwen3-Embedding-0.6B、BGE reranker | 独立下载；索引由使用者构建 | 显式回退为 BM25 |

模型权重不要使用 `git add -f` 加入主仓库。大文件建议放 Hugging Face 或对象存储；
小型清单、示例和校验脚本可以留在 Git。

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

## 4. 配置与加载

`config.json` 是部署机本机配置，不提交 Git。公开模板 `config.example.json`
使用项目相对路径，例如：

```text
models/Qwen3-VL-4B-Instruct
models/axisLine.pt
models/legend.pt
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
