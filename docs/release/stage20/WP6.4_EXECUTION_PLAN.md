# Stage 20 WP6.4 执行计划：运行环境复现方案

- 计划状态：`planned_not_started`。
- 前置依据：WP6.1–WP6.3 与 WP6 收口审查。
- 目标：把“当前机器能运行”提升为“从固定输入可以重复创建并验证同一运行环境”。
- 发布结论：WP6.4 完成后仍保持 `release_ready=false`；模型许可和资产绑定由 WP6.5 关闭，正式发布由 WP7 判断。

## 1. 范围

WP6.4 只处理运行时依赖与独立组件复现，不处理模型许可证批准、资产再分发或正式 Release Manifest。

主要关闭以下阻断：

- `WP6-BLK-011`：依赖锁文件缺失、requirements 未精确固定。
- `WP6-BLK-012`：Python 解释器位于项目外、项目本地虚拟环境缺失。
- `WP6-BLK-013`：运行时直接导入或隐式依赖未声明。
- `WP6-BLK-014`：MatDeplot/MatCurvs 源码依赖未固定且外部 checkout 有未提交改动。
- `WP6-BLK-015`：PaddleOCR、Plottracer、MatCurvs 外部运行组件不可重建。
- `WP6-BLK-016`：llama-server 外部二进制不可重建。
- 复验 WP6.2 中的 GPU 显存完整性警告；不能沿用未在本阶段检查的结论。

## 2. 输入

- [WP6.2 运行时依赖审计](RUNTIME_DEPENDENCY_AUDIT.md)
- [runtime_dependency_inventory.json](runtime_dependency_inventory.json)
- [WP6 收口审查](WP6_FINAL_AUDIT.md)
- [wp6_release_blocker_matrix.json](wp6_model_dependencies/wp6_release_blocker_matrix.json)
- `deploy/requirements-core.txt`
- `deploy/requirements-api.txt`
- `deploy/requirements-vision.txt`
- `deploy/requirements-agent.txt`
- `deploy/requirements-model-download.txt`
- `deploy/requirements-dev.txt`
- `config.example.json` 与运行组件版本探针结果
- 当前独立组件的版本、提交和构建记录：llama-server、PaddleOCR、Plottracer、MatCurvs/MatDeplot

## 3. 计划输出

执行 WP6.4 时生成以下候选环境制品，不覆盖 WP6.1–WP6.3 历史报告：

1. `docs/release/stage20/ENVIRONMENT_REPRODUCIBILITY.md`：面向使用者的环境搭建、组件边界、失败处理和复验说明。
2. `docs/release/stage20/wp6_model_dependencies/wp6_4_environment_reproducibility.json`：环境复现验收结果。
3. 一个锁定依赖集合，至少覆盖：
   - 核心 Agent 与 API/MCP 环境；
   - 视觉与模型服务环境；
   - PaddleOCR 独立环境；
   - Plottracer 独立环境；
   - llama-server 构建来源、版本和制品摘要。
4. 一个外部组件锁定清单，记录每个组件的版本、来源、提交、包版本、权重摘要或容器镜像摘要。
5. 干净环境重建记录：两次独立创建的环境清单和对比结果。

锁文件可采用项目已有的 `uv.lock`、带哈希的 `requirements.lock.txt` 或容器镜像摘要方案；执行时选择一种作为权威来源，不并列维护多套互相矛盾的环境说明。

## 4. 执行步骤

### 4.1 固定目标组合

明确并记录支持的组合：

- 操作系统与 glibc 基线：当前审计为 Ubuntu 22.04.4、x86_64、glibc 2.35。
- 主 Python：当前为 CPython 3.12.4；执行时固定具体补丁版本。
- PyTorch/CUDA：当前为 `torch 2.5.1+cu124`、CUDA 12.4、RTX 3090 驱动 595.71.05；CUDA 只作为可选加速能力，必须同时声明 CPU 回退边界。
- PaddleOCR 环境：当前观察为 Python 3.12.4、paddleocr 3.8.0、paddlepaddle 3.2.1、numpy 2.3.5。
- Plottracer 环境：当前观察为 Python 3.14.10、plottracer 0.2.0、onnxruntime 1.32.0、opencv-python 5.1.0.95、rapidocr 3.9.2。
- llama-server：当前观察为 build 13150、commit `0bc838c75`。

若某个当前版本无法获得可复现发行包，必须在 WP6.4 报告中改为经过验证的固定版本，不得继续写“当前机器可用”代替可复现版本。

### 4.2 补齐并锁定依赖声明

逐项处理 WP6.2 发现：

- `anyio`：明确由本项目直接约束，还是由 FastAPI/MCP 的固定传递依赖唯一确定。
- `starlette`：同上，避免仅因 FastAPI 当前安装而偶然可用。
- `jsonschema`、`polars`、`ultralytics`：加入对应环境的直接 requirements。
- `accelerate`：在视觉/RAG 模型适配环境中显式声明，不再只依赖 Transformers 运行时提示。
- 所有基础运行时依赖和传递依赖写入锁文件，包含目标平台的精确版本与可用哈希。
- requirements 可以保留用途分组，但发布环境必须从锁文件或固定镜像摘要创建。

### 4.3 建立项目受控运行环境

执行时选择以下一种权威方案：

- 项目内虚拟环境：主环境使用 `.venv`，PaddleOCR 和 Plottracer 使用各自独立目录；目录本身不提交 Git，只提交创建规则与锁文件。
- 容器镜像：每个环境形成不可变镜像摘要，容器启动参数和挂载边界写入文档。

无论采用哪种方案，必须做到：

- 环境和解释器不再依赖当前用户目录下的未登记绝对路径；
- 启动脚本只接受批准的 Python/组件定位器；
- 未配置外部组件时明确返回 `unavailable` 或降级，不读取随机系统环境；
- 不在仓库提交权重、缓存或密钥。

### 4.4 固定 MatCurvs/MatDeplot 与独立组件

- MatCurvs/MatDeplot 只引用一个干净、可归档的提交；记录提交 SHA、源码归档 SHA-256 和安装方式。
- 当前外部 checkout 记录到提交 `ee46694a364c769cc604b2dfaf0858319d91dee0`，但存在 4 个未提交文件。执行时必须确认这 4 个改动的归属：进入受控提交，或在复现链中明确剔除。
- PaddleOCR 与 Plottracer 记录组件版本、Python 版本、依赖锁和必要权重摘要。
- llama-server 记录源码提交、构建参数、编译器与 CUDA 构建选项、二进制 SHA-256；如使用预编译包，则记录来源和制品摘要。
- 组件权重只记录指纹和位置边界，不在 WP6.4 下载或重分发。

### 4.5 干净环境重建与验证

在候选临时目录或受控容器中执行两次独立重建：

1. 按锁文件或镜像摘要重建各环境。
2. 导出解释器、包版本、运行组件版本、源码提交和制品摘要。
3. 比较两次环境清单，要求差异为零。
4. 运行运行时导入扫描，要求所有基础运行时直接导入均有声明。
5. 在不修改生产服务的前提下执行相关单元测试与组件就绪检查。
6. 在获得 GPU 使用授权后执行显存完整性探针；记录原始 JSON。若只交付 CPU profile，必须在报告中明确 GPU 未验证，不得声称 GPU ready。

## 5. 验收标准

WP6.4 只有在以下条件全部满足时才能标记完成：

- 核心、视觉、PaddleOCR、Plottracer 和 llama-server 均有固定版本、来源和复验方法。
- 基础运行时存在锁文件或固定镜像摘要；基础依赖未精确固定数为 0。
- `all_base_runtime_imports_declared=true`，运行时直接导入未声明项为 0。
- `accelerate` 不再以隐式依赖身份出现在基础运行说明中。
- 主 Python 和独立组件可以从项目内环境或固定镜像启动，不依赖未登记的本地绝对路径。
- MatCurvs/MatDeplot 使用干净固定提交；外部 checkout 脏文件为 0，或已形成受控提交。
- 两次独立重建的环境清单完全一致。
- GPU 探针通过，或者 CPU-only 交付被明确声明且不会伪造 GPU 结论。
- 相关测试、安全检查、`git diff --check` 全部通过。
- 不修改生产模型、权重、正式 Manifest、数据或服务；`release_ready` 仍为 `false`。

建议机器可读结果至少包含：

```json
{
  "wp6_4_complete": true,
  "environment_reproducibility_ready": true,
  "dependency_lock_present": true,
  "undeclared_runtime_import_count": 0,
  "external_component_pin_count": 4,
  "clean_rebuild_match": true,
  "gpu_profile": "verified_or_explicit_cpu_only",
  "release_ready": false
}
```

## 6. 风险

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| CUDA、PyTorch wheel 与 GPU 驱动组合不匹配 | 视觉与文本模型接口不能稳定运行 | 固定目标平台矩阵；CPU 与 GPU profile 分开验收 |
| Plottracer 与主环境 Python 版本不同 | 不能合并成单一虚拟环境 | 保持独立环境或容器，并由统一启动检查记录版本 |
| PaddleOCR/PaddleX 缓存随运行自动下载 | 环境看似可复现但权重发生变化 | 锁定组件版本和缓存摘要；下载与发布边界分开 |
| 外部 MatCurvs checkout 有脏文件 | 生产结果依赖未记录修改 | 对比 4 个脏文件，形成受控提交或剔除分支 |
| 大型依赖和 CUDA 包下载失败 | 干净环境无法重建 | 使用内部镜像、哈希缓存或明确记录网络前置条件 |
| GPU 硬件或显存完整性异常 | GPU profile 验收失败 | 保留原始探针失败证据；转为 CPU 或更换硬件，不能忽略 |

## 7. 停止条件

出现以下任一情况立即停止并提交缺口报告，不进入 WP6.5：

- 某个关键依赖或外部组件无法固定到可获取、可验证的版本。
- MatCurvs/MatDeplot 的必要修改无法归属到受控提交，且不能证明生产链路不依赖它。
- 需要修改正式 Manifest、模型权重或生产服务才能完成环境复现。
- 需要下载受许可限制的模型或数据集，而许可条件尚未确认。
- GPU 探针再次出现显存完整性错误，且任务要求 GPU profile。
- 干净环境重建结果与当前环境存在无法解释的依赖或行为差异。

## 8. 边界

WP6.4 不批准模型许可，不创建正式 Release Manifest，不运行 Holdout，不训练模型，不修改 MatCurvs Train/Validation/Holdout，不进入 WP7。完成后暂停，提交环境清单、重建证据和未关闭项供人工审核。
