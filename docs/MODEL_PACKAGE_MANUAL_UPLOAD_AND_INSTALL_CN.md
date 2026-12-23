# Mat-AI v2 模型包：用途、手动上传与安装说明

本文面向已经拿到模型压缩包的部署者或维护者，说明三件事：

1. 压缩包里的 8 个文件分别做什么、处在生产链路的哪一步。
2. 如何手动上传到私有 Hugging Face 模型仓库。
3. 如何安装到 Mat-AI 服务器并验证加载结果。

> **不要上传到 Mat-AI 源码 Git 仓库，也不要直接设为公开仓库。** 压缩包约 685 MiB，且其中多个资产的许可证、训练谱系和再分发权限仍为 `UNVERIFIED`。源码仓库只保存代码、配置和校验脚本；权重应保存在私有模型仓库、私有对象存储或受控服务器目录。

## 1. 包的基本信息

用户下载的文件可能叫 `mat-ai-models-v2.tar.gz`；项目里的规范文件名是：

```text
Mat-AI-model-assets-v2.tar.gz
```

两者只要压缩包内容与 SHA-256 一致，就是同一个模型包；**手工上传到 Hugging Face 或安装前，建议重命名为规范名，并保持 `bundle/` 目录结构**。

| 项目 | 规范值 |
| --- | --- |
| 规范路径 | `bundle/Mat-AI-model-assets-v2.tar.gz` |
| 压缩包大小 | `718,249,792` bytes（约 `685.0 MiB`） |
| 解压后 8 个文件合计 | `793,406,942` bytes |
| 压缩包 SHA-256 | `8d9f7d7942eaf596920ebde8da61a3413fedc7e8337548459455acfc8f6e4413` |
| 成员数量 | 8 个普通文件，没有目录链接或符号链接 |
| 不包含 | Qwen/BGE 公开模型、训练数据、训练 runs、`.venv` |

## 2. 8 个文件分别做什么

这 8 个文件不是彼此孤立的“模型名字”，而是图谱曲线链路和材料带隙链路中的不同阶段。

| 文件 | 大小（bytes） | 任务 | 输入 → 输出 | 生产链路中的作用 | 缺失或失败时 |
| --- | ---: | --- | --- | --- | --- |
| `models/axisLine.pt` | `114,394,713` | 坐标轴与绘图区检测（Axis YOLO） | 图谱图像 → 坐标轴/绘图区候选框、类别、置信度 | 为 OCR 裁切、坐标轴标定和绘图区隔离提供候选框；框本身不是刻度值 | 回退整图 OCR、局部绘图区探测和规则定位；坐标标定降级或要求复核 |
| `models/legend.pt` | `114,417,241` | 图例区域检测（Legend YOLO） | 图谱图像 → 图例框、置信度 | 裁出图例区域交给 OCR，再把标签与曲线颜色或顺序绑定 | 图例绑定保持未确认（`legend binding unconfirmed`），结果进入复核 |
| `models/mask2foremer_l1_q12_d3_h256_best.pt` | `301,236,691` | 曲线墨迹前景分割（Foreground hybrid） | 归一化绘图区 RGB 图像 → 像素级前景概率/二值 mask | 为受保护的 hybrid/L1 曲线候选、墨迹分离和遮挡缺失区域救援提供前景；不直接输出峰位或物相 | 回退 Plottracer、lite、传统视觉或 OCR/OpenCV；保留 `source` 和降级原因 |
| `models/instance_router_best.pt` | `238,237,843` | 实例可分离性判断与候选路由（Instance router） | 绘图区图像 + 候选曲线数 K + 前景阈值 → query 前景概率、归一化像素 embedding、K 个候选 polyline、置信/元数据 | 在配置启用时生成实例候选，与 Plottracer/基线候选按 ink support、K 一致性和 margin 比较；不能绕过质量门禁 | 保留基线候选；写入路由结果和降级原因，继续走后备链 |
| `data/models/evidence_fusion_ranker_v3.json` | `6,232` | 候选轨迹证据融合排序（Evidence fusion ranker v3） | 覆盖、跨度、文字/图例冲突、间隙、墨迹解释率等候选特征 → 0～1 质量分和排序 | 仅在 `use_evidence_ranker=true` 时对多个候选轨迹做确定性加权排序；它不生成新轨迹 | 使用内置确定性规则权重；不会因为该文件缺失停止曲线提取 |
| `data/models/curve_connection_scorer_v1.json` | `1,832` | 轨迹连接评分（Curve connection scorer v1） | 相邻候选端点/轨迹的颜色、间隙、方向、曲率、宽度和重叠特征 → 0～1 连接分数 | 为跨列、遮挡、交叉和相切区域的轨迹连接提供概率，辅助曲线分配；不等于独立曲线数 | 使用内置默认连接权重；仍保留不确定性和复核提示 |
| `models/band_gap_rf.pkl` | `25,112,002` | 本地带隙近似预测（Band-gap Random Forest） | 化学式解析出的 11 维成分统计特征 → 带隙预测值 | `predict_property_tool` 的快速本地预测；不替代 Materials Project 真值，也不代表材料可合成 | 返回 `not_trained` 或 `model_missing`；Materials Project 查询仍可用 |
| `models/band_gap_meta.json` | `388` | 带隙模型元数据 | 模型版本、训练来源、指标和单位说明 → 预测结果的解释信息 | 与 `band_gap_rf.pkl` 成对加载，用于报告模型来源、误差和能力边界 | 带隙模型视为不完整，不输出无元数据的“精确预测” |

#### 生产链路位置

```text
图谱图片
  -> Axis YOLO / Legend YOLO + PaddleOCR
  -> Foreground hybrid 前景分割
  -> Instance router / Plottracer 轨迹候选
  -> Evidence fusion ranker / Curve connection scorer 候选排序与连接
  -> 曲线点集、候选峰位、质量分、降级原因和人工复核提示

化学式
  -> Band-gap Random Forest + band_gap_meta.json
  -> 本地带隙近似值与误差边界
```

图谱模型输出的是候选框、像素 mask、轨迹和评分，不会替代 OCR 刻度、坐标标定、峰检测或物相鉴定，也不会绕过 `status`、`source`、`fallback`、`coordinate_space` 和 `review_required` 结果契约。

## 3. 完整性校验

在安装或上传前，先核对压缩包本身和 8 个成员。压缩包文件名可以不同，但成员路径必须与下表一致。

```bash
sha256sum /path/to/mat-ai-models-v2.tar.gz
tar -tzvf /path/to/mat-ai-models-v2.tar.gz
```

规范 v2 包的 8 个成员及 SHA-256：

```text
cfec499d888fdf28f4475b2f2a040fc6a3275d2b0c34fabee6d9ebe816512569  models/axisLine.pt
9e1bbdfcabeff45a0faa19eb276b97a96d9ba3f96b0f561eae48832df0403310  models/legend.pt
747ce0d456024216c86c6795238d1244e009296f3aa82d8fa37d36c75dc6f354  models/mask2foremer_l1_q12_d3_h256_best.pt
0bef8266b1f45b338915b298aa107b9b24b8e23e31b87e5dd9f4b760fe4a8dcd  models/instance_router_best.pt
d0e8a70483e4460b360d7518004fb1c21e668c17280f9de8a28e27a56b3b3b4b  data/models/evidence_fusion_ranker_v3.json
10b466793fab6aed7de82b294e6e663890a97f817e0be570bf621df6f57d5184  data/models/curve_connection_scorer_v1.json
f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e  models/band_gap_rf.pkl
fe6f824454d8ab33941cb87e75f6accede96f29f238bf08c5a8bd49284a2c907  models/band_gap_meta.json
```

如果压缩包 SHA-256 不同，但 8 个成员逐一校验一致，说明只是重新打包方式不同；安装前仍需确认来源。若成员哈希不一致，应重新下载，不要继续上传或安装。

## 4. 场景一：安装到 Mat-AI 服务器

如果目标只是“把这 8 个文件放到当前 Agent 服务器上”，不需要手动解压和逐个复制，使用仓库下载器可以从本地压缩包安装并完成路径、成员和 SHA-256 校验。

### 4.1 确认 Python 解释器

在项目根目录执行：

```bash
PY="${MATERIAL_AGENT_PYTHON:-$PWD/.venv/bin/python}"
test -x "$PY" || {
  echo "未找到可用 Python；请先创建 .venv，或执行 export MATERIAL_AGENT_PYTHON=/path/to/python"
  exit 1
}
```

当前服务器如果使用独立环境，可以这样指定：

```bash
export MATERIAL_AGENT_PYTHON=/path/to/python
PY="$MATERIAL_AGENT_PYTHON"
```

### 4.2 安装本地压缩包

```bash
cd /path/to/Mat-AI

"$PY" scripts/download_model_assets.py \
  --profile full_demo \
  --local-release-archive /path/to/mat-ai-models-v2.tar.gz \
  --allow-missing --verify-hash --json
```

如果 `models/` 是指向外部磁盘或共享目录的软链接，追加实际目录：

```bash
MODEL_STORE="$(dirname "$(readlink -f models/Qwen3-14B-Q4_K_M.gguf)")"

"$PY" scripts/download_model_assets.py \
  --profile full_demo \
  --local-release-archive /path/to/mat-ai-models-v2.tar.gz \
  --external-models-dir "$MODEL_STORE" \
  --allow-missing --verify-hash --json
```

该命令处理的是本地 8 个私有成员。若 `full_demo` 中还有未安装的 Qwen/BGE 公开模型，下载器仍会按 manifest 从 Hugging Face 下载；完全离线部署时应提前准备这些公开模型，或使用只包含私有资产的清单。

### 4.3 验证并重启服务

```bash
"$PY" scripts/verify_model_assets.py \
  --profile full_demo --allow-missing --json

./scripts/local_stack.sh restart dual
./scripts/share_studio.sh status
```

`verify_model_assets.py` 中的 `missing` 表示该资产尚未安装，不等于脚本异常。重新启动后，`/ready` 和页面能力卡片应能反映视觉、OCR 和曲线链路实际状态；缺少某个模型时，系统仍会按第 2 节的后备路径降级，不会伪造可用。

## 5. 场景二：手动上传到 Hugging Face 私有模型仓库

### 5.1 为什么不用 GitHub 普通仓库上传

- 压缩包约 `685 MiB`，超过 GitHub 普通仓库的使用边界；
- 源码仓库不应该保存二进制权重；
- 多个模型的许可证和训练来源仍待确认；
- Hugging Face 模型仓库适合存放权重、模型卡和校验文件。

推荐的目标仓库：

```text
<你的 Hugging Face 账号或组织>/Mat-AI-model
```

项目模型仓库是 [qingzhouhh/Mat-AI-model](https://huggingface.co/qingzhouhh/Mat-AI-model)。新仓库创建时选择 **Model**；在许可证与训练谱系核验完成前选择 **Private**。

### 5.2 在本地准备最小上传目录

手动网页上传不需要改压缩包内容，但需要保持仓库内路径：

```bash
mkdir -p /tmp/mat-ai-model-upload/bundle
cp /path/to/mat-ai-models-v2.tar.gz \
  /tmp/mat-ai-model-upload/bundle/Mat-AI-model-assets-v2.tar.gz

cd /tmp/mat-ai-model-upload
sha256sum bundle/Mat-AI-model-assets-v2.tar.gz > SHA256SUMS
cat SHA256SUMS
```

对于规范 v2 包，`SHA256SUMS` 应包含：

```text
8d9f7d7942eaf596920ebde8da61a3413fedc7e8337548459455acfc8f6e4413  bundle/Mat-AI-model-assets-v2.tar.gz
```

推荐同时保留以下发布说明文件（如果本地已有）：

```text
README.md
MODEL_CARD.md
LICENSE_AND_PROVENANCE.md
RELEASE_MANIFEST.json
```

其中 `bundle/Mat-AI-model-assets-v2.tar.gz` 和 `SHA256SUMS` 是远端下载器校验所需的最小集合；其余文件用于记录许可证、训练来源和发布边界。不要为了上传而修改 `SHA256SUMS` 中的路径或摘要。

### 5.3 网页手动上传步骤

1. 登录 Hugging Face，点击 **New → Model**。
2. Repository name 填 `Mat-AI-model`，选择目标账号或组织。
3. 在许可证与训练谱系核验完成前，Visibility 选择 **Private**，然后创建。
4. 进入仓库页面，点击 **Add file → Upload files**。
5. 上传 `bundle/` 目录，确保仓库中的路径是 `bundle/Mat-AI-model-assets-v2.tar.gz`。
6. 上传根目录的 `SHA256SUMS`；如有发布说明文件，也放到仓库根目录。
7. 填写简洁 commit message，例如 `Add verified Mat-AI model assets v2`，提交。
8. 在仓库的 **Commits** 页面复制本次 commit SHA。生产部署应使用固定 commit SHA，不要只写 `main` 分支名。

网页上传只负责存包；不要点击任何 “Make public” 或修改公开可见性，直到许可证和再分发范围全部确认。

### 5.4 从私有仓库下载并验证

在能够访问官方 `huggingface.co` 的部署机执行：

```bash
hf auth login
hf auth whoami

"$PY" scripts/download_model_assets.py \
  --profile full_demo \
  --release-repo <owner>/Mat-AI-model \
  --release-revision <commit-sha> \
  --allow-missing --json
```

私有模型仓库必须使用官方 Hugging Face 端点登录；`HF_ENDPOINT=https://hf-mirror.com` 只用于公开模型下载，不用于私有模型上传或私有包登录。

也可以使用项目脚本自动生成完整发布元信息并上传：

```bash
"$PY" scripts/upload_model_assets.py --dry-run --json
"$PY" scripts/upload_model_assets.py --execute --json
```

脚本会在提交前核对 8 个成员的路径、大小和 SHA-256，并生成 `SHA256SUMS`、模型卡和发布清单；它不会把公开 Qwen/BGE 权重混入私有包，也不会自动把仓库改为公开。

## 6. 许可证和运维边界

- `models/axisLine.pt`、`models/legend.pt`、两个项目 checkpoint、两个 JSON 评分模型和 band-gap 模型当前都应按私有资产处理；`UNVERIFIED` 不是“可公开”的同义词。
- `models/band_gap_rf.pkl` 与 `models/band_gap_meta.json` 必须成对安装和校验。
- 手动解压时不要改变压缩包内成员路径；路径变化会导致 manifest 校验失败。
- `models/` 指向外部磁盘时，安装和上传预演都要提供 `--external-models-dir`，不要把外部软链接误判为仓库内普通目录。
- 只安装部分模型时，系统会按真实缺失项降级；不要通过改名、复制或伪造文件让 `verify_model_assets.py` 误判为可用。
- 模型包不包含 `.venv`、PaddleOCR/Plottracer 隔离环境、训练数据或 Qwen/BGE 公开模型，这些需要按部署指南分别准备。

## 7. 常见错误

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `.../.venv/bin/python: No such file or directory` | clone 后还没有 `.venv`，或当前机器使用外部环境 | 新版 `share_studio.sh` / `local_stack.sh` 会自动寻找可用解释器；仍失败时执行 `export MATERIAL_AGENT_PYTHON=/path/to/python` |
| `invalid_path` | `models/` 是外部软链接，但没有指定外部目录 | 追加 `--external-models-dir "$(dirname "$(readlink -f models/Qwen3-14B-Q4_K_M.gguf)")"` |
| `model bundle archive does not exist` | 压缩包路径写错或文件名不一致 | 确认路径；上传时使用规范名 `Mat-AI-model-assets-v2.tar.gz` |
| `SHA-256 mismatch` | 文件下载不完整、版本不一致或被修改 | 重新下载并重新核对第 3 节的 SHA-256，不要继续安装 |
| `mineru_not_installed` / `docling_not_installed` | PDF 解析隔离环境未安装 | 按部署指南安装对应环境，或在工具结果中保留 `partial` / 降级信息 |
| 上传后下载器仍找不到包 | 仓库内路径不是 `bundle/Mat-AI-model-assets-v2.tar.gz`，或缺少 `SHA256SUMS` | 检查仓库文件路径和 `SHA256SUMS` 内容，不要只上传一个改了路径的压缩包 |
| 页面显示曲线/视觉能力 `degraded` | 模型、OCR、Plottracer 或 GPU 完整性检查未通过 | 运行 `verify_model_assets.py` 和启动日志检查；按实际缺失项补齐，不要把降级结果当作完整视觉结果 |

## 8. 一页操作顺序

```text
拿到压缩包
  -> sha256sum 核对压缩包和 8 个成员
  -> 仅当前服务器安装：--local-release-archive
  -> 给其他机器使用：上传到私有 Hugging Face Model 仓库
  -> 上传时保留 bundle/Mat-AI-model-assets-v2.tar.gz + SHA256SUMS
  -> 从仓库固定 commit 下载，重新校验成员 SHA-256
  -> 重启 Mat-AI，检查 /ready 与最终结果的 source/status/review_required
```

权威资产路径、许可证状态和发布来源仍以 [`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json) 与 [`MODEL_ASSETS_AND_RELEASE_CN.md`](MODEL_ASSETS_AND_RELEASE_CN.md) 为准。
