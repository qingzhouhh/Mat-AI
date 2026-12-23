# 模型资产与发布说明

Mat-AI 的 Git 仓库只保存模型加载代码、配置模板、资产清单和校验工具。模型权重、
训练归档、私有数据、运行数据库和用户文件都不进入 Git；`.venv/`、`.venv-paddle/`、
`.venv-plottracer/` 等虚拟环境也不会被提交，必须在部署机按操作指南创建。

## 1. 资产分级

| 类型 | 示例 | 发布方式 | 缺失时的行为 |
| --- | --- | --- | --- |
| 公开预训练模型 | Qwen3-14B GGUF、Qwen3-VL、Qwen2.5-VL、Qwen3-Embedding、BGE reranker | 从 Hugging Face 按清单固定 commit revision 下载；单文件另核 SHA-256 | 对应能力标记 `unavailable` 或 `degraded` |
| 上游 MatCurvs 权重 | Axis YOLO、Legend YOLO | 先进入私有 v2 模型包；许可证和训练谱系为 `UNVERIFIED`，确认前不得公开 | 使用明确标注的备用路径，不冒充官方精度 |
| 项目训练 checkpoint | foreground hybrid、instance router | 先进入私有 Hugging Face 模型包，附 SHA-256 和训练来源；许可确认后再决定是否公开 | 对应视觉阶段降级 |
| 小型线性规则模型 | evidence ranker、connection scorer | 随项目模型包版本化发布；缺失时使用确定性规则 | 使用确定性回退规则 |
| 项目属性模型 | band-gap Random Forest 与元数据 | 随私有模型包版本化发布；元数据记录数据源、R² 与 MAE | `predict_property` 返回 `model_missing`，Materials Project 查询仍可用 |
| RAG 可选模型 | Qwen3-Embedding-0.6B、BGE reranker | 独立下载；索引由使用者构建 | 显式回退为 BM25 |

模型权重不要使用 `git add -f` 加入主仓库。大文件建议放 Hugging Face 或对象存储；
小型清单、示例和校验脚本可以留在 Git。

### 1.1 发布策略：不是所有模型都打进同一个包

模型按“是否能从可信上游按版本取得”和“是否有明确再分发权限”分级，而不是简单地把
`models/` 全量打包：

1. **公开上游模型不重复打包。** Qwen3-14B GGUF、Qwen3-VL、Qwen2.5-VL、
   Qwen3-Embedding 和 BGE reranker 已固定 commit revision，部署端按 manifest 下载。
   它们体积大、上游会独立发布版本，重复塞入项目包会增加存储与校验成本，也容易混淆
   上游许可证和项目自有资产的边界。
2. **项目训练资产和受限的 Axis/Legend 进入私有压缩包。** foreground hybrid、
   instance router、evidence ranker v3、curve connection scorer v1、band-gap 模型及元数据，
   加上无法从可信官方端点稳定取得的 Axis/Legend，共 8 个文件，打包为
   `bundle/Mat-AI-model-assets-v2.tar.gz`，并同时发布 `SHA256SUMS`、模型卡、许可与来源说明
   和 `RELEASE_MANIFEST.json`。
3. **私有包不等于公开许可。** Axis/Legend 与其他 `UNVERIFIED` 资产只允许在私有仓库流转；
   官方 MatCurvs foreground/subfigure checkpoint 未在上游 code-only 仓库提供，仍登记在
   `not_bundled` 中，不能声称已经取得官方完整权重。
4. **数据与实验过程不进入模型包。** 训练图、人工标注、合成图、mask、评测缓存和
   `training_runs/` 中的中间 checkpoint 均不属于发布包。需要完整离线部署时，可以把公开
   上游模型另行镜像到组织自己的对象存储或私有 Hugging Face 仓库；它们仍应保持独立来源和
   固定 revision，不与项目模型包混为一个无来源的大压缩包。

### 1.2 安装位置速查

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
| 本地带隙预测 | `models/band_gap_rf.pkl`、`models/band_gap_meta.json` | `predict_property` 必需；预测仅基于成分特征 |
| RAG | `models/Qwen3-Embedding-0.6B/`、`models/BAAI-bge-reranker-v2-m3/` | 可选；缺失时使用 BM25 |

manifest 已固定 5 个公开上游模型的 Hugging Face commit revision，并登记 Qwen3-14B
Q4_K_M 的大小与 SHA-256。目录型模型由固定 revision 和 Hugging Face 提交内容保证一致性；
公开上游模型的 Hugging Face 链接、任务、输入输出、生产链路作用、对应 Skill 和工具映射统一见
[README 第 7.3 节](../README.md#73-模型与外部服务总表)。项目训练 checkpoint、小型模型、
Axis/Legend 和 band-gap 模型由同一私有 v2 模型包提供。达到权重级 bit-exact 复现仍需在
部署配置中写入私有模型包的不可变提交号，并保留 `SHA256SUMS`。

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

### 3.1 下载模型资产

下载器读取同一份 manifest，区分公开上游仓库与项目模型包：

```bash
# 可选的轻量依赖，不影响最小 API 环境
python -m pip install -r deploy/requirements-model-download.txt

# 只打印计划和固定 revision，不写文件、不下载
python scripts/download_model_assets.py --profile full_demo --dry-run --json

# models/ 指向外部权重盘时，显式指定真实存储目录
MODEL_STORE="$(dirname "$(readlink -f models/Qwen3-14B-Q4_K_M.gguf)")"
python scripts/download_model_assets.py \
  --profile full_demo \
  --external-models-dir "$MODEL_STORE" \
  --dry-run --json

# 下载文本对话模型
python scripts/download_model_assets.py --profile chat --json

# 下载完整演示资产；release revision 使用已核验的私有模型包提交号
python scripts/download_model_assets.py \
  --profile full_demo \
  --release-repo qingzhouhh/Mat-AI-model \
  --release-revision <verified-commit> \
  --allow-missing --json

# 推荐：直接安装本地 tar.gz 项目模型包；解压、路径检查和成员 SHA-256 由下载器完成
python scripts/download_model_assets.py \
  --profile full_demo \
  --local-release-archive /path/to/Mat-AI-model-assets-v2.tar.gz \
  --allow-missing --verify-hash --json

# 仅在人工展开并逐个核对过 manifest 的私有发布目录中使用
python scripts/download_model_assets.py \
  --profile full_demo \
  --local-release-dir /path/to/release-package \
  --allow-missing --verify-hash --json
```

安全与完整性规则：

- 所有目标路径必须是项目根目录内的相对路径；绝对路径、`..` 和解析后指向根目录外的符号链接都会被拒绝。
- 如果部署有意把 `models/` 指向外部权重盘，使用 `--external-models-dir` 映射 `models/` 下的资产；映射目录之外仍会被拒绝。
- 下载内容先进入临时目录，确认大小与已登记 SHA-256 通过后才替换最终路径；失败时保留原文件。
- 已存在且校验通过的资产默认跳过；只有确认需要替换损坏文件时才使用 `--force`。
- `--dry-run` 只校验清单、profile 和来源，不访问网络，也不创建目录。
- `unrecorded-local-snapshot` 不会被当成有效 revision；公开上游和私有模型包都必须使用明确版本。
- `--allow-missing` 只接受没有批准下载端点的 `missing_source` 或 `unavailable`，不会掩盖哈希错误、路径错误或下载失败。
- `--local-release-archive` 与远端项目包相同，只接受普通文件；绝对路径、`..`、重复 member、符号链接、硬链接和设备文件都会被拒绝。
- 项目模型包在远端只下载一次；先核对 `SHA256SUMS` 中的压缩包摘要，再解压并逐个核对 manifest 的大小与 SHA-256，全部通过后才安装。

公开上游模型可匿名按固定 revision 下载。若当前网络无法访问 `huggingface.co`，可把
`HF_ENDPOINT=https://hf-mirror.com` 仅用于公开模型下载；私有项目包应优先使用本地
`--local-release-archive`，或在能够访问官方端点的环境中通过 `hf auth login` 下载。
`--local-release-dir` 保留给已人工展开的私有发布目录；它不是 v2 压缩包的默认安装方式。
本地 tar.gz 只替代 8 个私有包成员的远端下载；如果同一个 profile 里的公开上游模型尚未
安装，下载器仍会按 manifest 从 Hugging Face 获取。完全离线部署时，应先预置公开模型及缓存，
或使用只包含项目资产的清单执行本地安装。
AXIS/Legend 已纳入私有 v2 包，但在许可确认前不能公开分发；不要把访问令牌写入 manifest、
`config.json`、命令历史或仓库文件。

### 3.2 批量上传项目模型包

`scripts/upload_model_assets.py` 默认只生成计划；只有显式传入 `--execute` 才会上传到
Hugging Face，并要求目标仓库保持私有；已存在的公开仓库会被阻断。默认选择
`release_package.included_source_kinds` 中的私有包资产，不上传 Qwen/BGE 上游模型、实验
runs 或数据集；`include_unverified_upstream_weights=true` 只允许 Axis/Legend 进入私有包，
不会改变其许可证状态：

当前分为三类处理：

1. 能从 Hugging Face 上游按固定 revision 获取的公开模型，不重复上传；部署端直接下载上游。
2. 项目自有资产、band-gap 模型/元数据与 Axis/Legend 共 8 个成员打包为一个确定性
   `tar.gz`，一次 commit 上传到私有模型仓库。
3. Axis/Legend 的许可证与再分发权仍为 `UNVERIFIED`；私有仓库默认不可公开，必须在许可确认后另行决定。

```bash
# 只做本地校验与计划
python scripts/upload_model_assets.py --dry-run --json

# 上传前登录并检查身份；不要在命令中写脱敏 token
hf auth login
hf auth whoami

# 将 8 个私有包成员和发布元信息作为一个 commit 上传到私有仓库
python scripts/upload_model_assets.py --execute --json

# 不上传，仅在本地生成相同的压缩包用于离线验收
python scripts/upload_model_assets.py \
  --bundle-output bundle/Mat-AI-model-assets-v2.tar.gz \
  --json
```

如果源文件只位于 `models/` 外部权重盘，预演和上传命令都补充
`--external-models-dir "$MODEL_STORE"`；`training_runs/` 中的 manifest 回退路径仍按项目根目录解析。

脚本在提交前核对每个资产的路径、大小和 manifest 中登记的 SHA-256，再生成
`bundle/Mat-AI-model-assets-v2.tar.gz`。压缩包使用固定 gzip/tar 时间、uid/gid 和权限，
同一组输入得到相同摘要。提交同时包含 `README.md`、`MODEL_CARD.md`、
`LICENSE_AND_PROVENANCE.md`、`RELEASE_MANIFEST.json` 与 `SHA256SUMS`。它不会自动把
仓库改为公开；许可证和训练谱系未确认前应保持私有。

如果压缩包已经下载到本机、需要通过网页手动上传到 Hugging Face 私有仓库，或需要手动
安装到另一台服务器，按[模型包手动上传与安装说明](MODEL_PACKAGE_MANUAL_UPLOAD_AND_INSTALL_CN.md)
操作。该文档列出 8 个文件的任务、输入输出、生产链路作用、SHA-256 和网页上传路径要求。

### 3.3 Hugging Face 登录与网络排查

`hf auth login --token hf_R**** --add-to-git-credential` 失败时，先区分三类问题：

1. **token 是脱敏占位符**：`hf_R****` 不能登录。使用浏览器交互登录，或从 Hugging Face
   页面获取真实 token 后通过安全环境变量传入；不要粘贴到 issue、日志、README 或 Git。
2. **官方域名不可达**：`huggingface.co` 超时或拒绝连接时，`hf auth whoami` 与上传都会
   失败。可在有直连或可信代理/VPN 的机器上执行上传；仅能访问 `hf-mirror.com` 时只做
   公开模型下载，不向镜像发送 token，也不要把上传端点设为镜像。上传脚本会拒绝
   `HF_ENDPOINT` 指向非官方域名的 `--execute`。
3. **`--add-to-git-credential` 不是登录条件**：它只把凭据交给 Git credential helper；
   使用 Hugging Face API、`hf upload` 或本项目脚本时不需要加。登录后直接运行
   `hf auth whoami` 验证即可。

本地自检与远端登录分开执行：先运行 `scripts/upload_model_assets.py --dry-run --json`
确认资产、大小和哈希，再在网络可用的环境执行 `--execute`。不要把真实 token 当作参数
写进脚本、shell 历史或文档。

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
models/band_gap_rf.pkl
models/band_gap_meta.json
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

### 5.1 项目模型包

项目模型包仓库为：

```text
qingzhouhh/Mat-AI-model
```

模型仓库根目录保存压缩包和发布元信息：

```text
bundle/Mat-AI-model-assets-v2.tar.gz
README.md
MODEL_CARD.md
LICENSE_AND_PROVENANCE.md
RELEASE_MANIFEST.json
SHA256SUMS
```

压缩包内按部署目录保存 8 个私有资产：

```text
models/axisLine.pt
models/legend.pt
models/mask2foremer_l1_q12_d3_h256_best.pt
models/instance_router_best.pt
data/models/evidence_fusion_ranker_v3.json
data/models/curve_connection_scorer_v1.json
models/band_gap_rf.pkl
models/band_gap_meta.json
```

公开上游 Qwen/BGE 模型仍从各自上游仓库按 manifest 中的 revision 下载；该私有包不包含
它们。Axis/Legend 被纳入私有包便于完整部署，但许可证和再分发条款仍未核验；官方 MatCurvs
`mask2foremer_q12_d3_h256_best.pt` 与 `subfigure_yolo11x_best.pt` 仍未由上游源码提供，
登记在 `not_bundled` 中。
`RELEASE_MANIFEST.json` 记录压缩包内每个 member 的路径、大小和 SHA-256；`SHA256SUMS`
记录压缩包和仓库元信息的摘要，部署端通过下载器完成两层校验。

项目模型包位于 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model) 的 `bundle/Mat-AI-model-assets-v2.tar.gz`。仓库中有包不等于部署验收完成，使用前仍应在干净部署机按固定 commit 下载、校验并加载。当前本地验收值：

| 项目 | 值 |
| --- | --- |
| 压缩包 | `bundle/Mat-AI-model-assets-v2.tar.gz` |
| 大小 | `718,249,792` bytes（约 `685.0 MiB`） |
| 压缩包 SHA-256 | `8d9f7d7942eaf596920ebde8da61a3413fedc7e8337548459455acfc8f6e4413` |
| 成员数 | `8` |

压缩包成员与 manifest 核对结果：

| 成员路径 | 大小（bytes） | SHA-256 |
| --- | ---: | --- |
| `models/axisLine.pt` | `114,394,713` | `cfec499d888fdf28f4475b2f2a040fc6a3275d2b0c34fabee6d9ebe816512569` |
| `models/legend.pt` | `114,417,241` | `9e1bbdfcabeff45a0faa19eb276b97a96d9ba3f96b0f561eae48832df0403310` |
| `models/mask2foremer_l1_q12_d3_h256_best.pt` | `301,236,691` | `747ce0d456024216c86c6795238d1244e009296f3aa82d8fa37d36c75dc6f354` |
| `models/instance_router_best.pt` | `238,237,843` | `0bef8266b1f45b338915b298aa107b9b24b8e23e31b87e5dd9f4b760fe4a8dcd` |
| `data/models/evidence_fusion_ranker_v3.json` | `6,232` | `d0e8a70483e4460b360d7518004fb1c21e668c17280f9de8a28e27a56b3b3b4b` |
| `data/models/curve_connection_scorer_v1.json` | `1,832` | `10b466793fab6aed7de82b294e6e663890a97f817e0be570bf621df6f57d5184` |
| `models/band_gap_rf.pkl` | `25,112,002` | `f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e` |
| `models/band_gap_meta.json` | `388` | `fe6f824454d8ab33941cb87e75f6accede96f29f238bf08c5a8bd49284a2c907` |

验证命令：

```bash
sha256sum bundle/Mat-AI-model-assets-v2.tar.gz
tar -tzvf bundle/Mat-AI-model-assets-v2.tar.gz
python scripts/download_model_assets.py \
  --profile full_demo \
  --local-release-archive bundle/Mat-AI-model-assets-v2.tar.gz \
  --allow-missing --verify-hash --json
```

`bundle/` 已列入 `.gitignore`，压缩包不进入源码 Git。这里的摘要只证明本地构建物与 manifest
一致；远端仓库中的文件还应在干净部署机重新下载并完成加载测试后，才能标记为已发布验收通过。

### 5.2 私有发布与公开前检查

1. 在本机运行 `python scripts/upload_model_assets.py --dry-run --json`，确认只选中私有包的 8 个成员及哈希。
2. 在可访问 Hugging Face 官方端点的环境中执行 `hf auth login` 和 `hf auth whoami`，确认模型仓库 `qingzhouhh/Mat-AI-model`。
3. 执行 `python scripts/upload_model_assets.py --execute --json`；脚本以单个 commit 上传 `bundle/Mat-AI-model-assets-v2.tar.gz`、模型卡、来源说明、发布清单和 `SHA256SUMS`。
4. 从私有仓库拉取到一台干净的测试部署机，执行 `sha256sum -c SHA256SUMS`，再用 `download_model_assets.py --release-revision <commit>` 下载一次压缩包，验证解压、成员摘要、模型加载和检索/图谱推理。
5. 确认 `MODEL_CARD.md` 和 `LICENSE_AND_PROVENANCE.md` 中列出的骨干许可证、训练数据谱系和再分发要求。
6. 将已核验的不可变提交号写入部署配置；此后才可由仓库所有者手动调整可见性。

下载器不会自动把私有仓库改为公开。完成许可确认并记录不可变 revision 后，公开仓库中的
README 应明确标注模型包版本、适用依赖和降级行为。

## 6. MatCurvs 完整视觉资产为何不随 Git 发布

`matcurvs_patch/` 是本项目的生产适配与规则层；外部 `matcurvs_repo/` 是可选上游源码；
`mcp_servers/matcurvs_tool.py` 是对外工具入口。主仓库不包含论文使用的完整视觉权重：

1. 上游公开仓库是 code-only，未随源码提供 `mask2foremer_q12_d3_h256_best.pt`、
   `subfigure_yolo11x_best.pt`、Axis/Legend 权重及训练数据；raw40k/训练数据需从上游数据集页获取并确认访问与许可；
2. 第三方权重与项目训练 checkpoint 的许可证、训练谱系和再分发权限需要逐项确认；
3. 权重体积大，应使用版本化模型包、Hugging Face Release 或对象存储，而不是 Git；
4. 缺少权重时必须走已登记的 Plottracer/轻量/OCR/OpenCV 降级路径，并标明
   `degraded` 或 `review_required`，不能冒充官方 checkpoint 结果。

项目私有资产与 Axis/Legend 使用 `Mat-AI-model-assets-v2` 私有模型包；许可证确认前不得
把该包改为公开仓库。所有模型包都应包含 `SHA256SUMS`、固定 revision、许可证、依赖版本
和降级说明。使用者通过下载器或放入手工授权目录完成安装，再由 `config.json` 指向实际
路径；主 Git 仓库保持轻量和可审计。
