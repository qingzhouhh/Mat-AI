# Stage 20 WP6 收口审查：模型资产与运行时依赖

- 收口状态：`wp6_closeout_complete_release_blocked`。
- 收口结论：`ok=true`，`wp6_closeout_complete=true`，`release_ready=false`。
- 核心 Agent 平台：`conditionally_available`，仍需完成运行环境复现才能形成可重复交付。
- 条件性模型能力：5 个发布 profile 全部阻断，当前可用发布 profile 为 0。
- 本轮只读审计，未修改模型、权重、Manifest、配置、数据、服务或数据库，未执行训练、下载或 Holdout。

## 1. 结论摘要

WP6.1、WP6.2、WP6.3 均已完成各自审计或治理计划，所有数据与状态一致，但 WP6 没有解除正式发布阻断：

- Manifest 登记 13 个模型资产，其中 11 个存在、2 个可选 RAG 模型缺失；11 个现有资产均完成内容指纹。
- 7 个资产通过仓库级符号链接指向项目外目录，2 个 checkpoint 使用回退路径，2 个目录型视觉模型缺少 Manifest 批准摘要。
- 3 个 PaddleOCR 运行缓存权重有指纹但未登记到统一 Manifest，2 个官方 MatCurvs 权重未随仓库提供。
- 许可矩阵覆盖 18 个对象，已批准许可数为 0；许可证未知的资产均未标记为 `ready`。
- 当前依赖环境可运行但不可精确复现：33 条依赖声明仅 1 条精确固定，没有锁文件，5 个运行时直接导入包和 1 个隐式依赖未声明。
- 51 项原始阻断已完整映射为 16 个责任项；全部阻断正式发布，其中 7 项阻断可复现的核心 Agent 平台交付。

## 2. 阶段证据一致性

### 2.1 WP6.1–WP6.3 状态

| 阶段 | 状态 | 主要结果 | 验收 |
| --- | --- | --- | --- |
| WP6.1 模型资产审计 | `wp6_1_model_asset_audit_complete` | 13 个 Manifest 资产、22 项能力、2 个缺失模型、2 个未随仓库提供权重、3 个 OCR 缓存 | `ok=true`，`failed_checks=[]` |
| WP6.2 运行时依赖审计 | `wp6_2_runtime_dependency_audit_complete_reproducibility_blocked` | 33 条依赖声明、无锁文件、5 个未声明导入、4 个独立运行组件 | `ok=true`，`failed_checks=[]` |
| WP6.3 资产治理 | `wp6_3_governance_plan_complete_release_blocked` | 18 个许可对象、0 个批准、5 个 profile 全部阻断 | `ok=true`，`failed_checks=[]` |

相关报告：

- [WP6.1 模型资产审计](MODEL_ASSET_AUDIT.md)
- [WP6.2 运行时依赖审计](RUNTIME_DEPENDENCY_AUDIT.md)
- [WP6.3 模型资产治理](MODEL_ASSET_GOVERNANCE.md)

### 2.2 数量与状态核对

| 指标 | WP6.1 / 清单 | WP6.2 / 清单 | WP6.3 / 准入 | 收口结论 |
| --- | ---: | ---: | ---: | --- |
| Manifest 资产 | 13 | — | 13 | 一致 |
| 现有 Manifest 资产 | 11 | — | 11 | 一致 |
| 缺失 Manifest 资产 | 2 | — | 2 | 一致 |
| 内容指纹 | 11 | — | — | 与现有资产数一致 |
| 外部符号链接 | 7 | — | 7 | 一致 |
| 回退路径 | 2 | — | 2 | 一致 |
| 项目相对路径 | 2 | — | 2 | 一致 |
| 未随仓库提供资产 | 2 | — | 2 | 一致 |
| PaddleOCR 运行缓存 | 3 | — | 3 | 一致 |
| 许可审查对象 | 13 | — | 18（13 Manifest + 2 未提供 + 3 缓存） | 一致 |
| 已批准许可 | 0 | — | 0 | 一致 |
| 发布 profile | — | — | 5 | 一致 |
| 已准入 profile | — | — | 0 | 一致 |
| 依赖声明 | — | 33 | — | 精确固定 1、未固定 32 |
| 依赖锁文件 | — | 0 | — | 与不可复现结论一致 |
| 运行时未声明导入 | — | 5 | — | 另有 1 个隐式依赖 |
| 独立运行组件 | — | 4 | — | llama-server、PaddleOCR、Plottracer、MatCurvs 源码 |

所有 `release_ready` 均为 `false`。治理矩阵和准入策略把 `release_ready` 放在 `policy`/`summary` 下，验收 JSON 使用顶层字段；这是字段位置差异，不是状态冲突。

### 2.3 表述歧义核对

WP6.1 的结论中有“另有 3 个 PaddleOCR 运行时缓存权重，已登记权重 3 个”。这里的“已登记”指写入了 WP6 审计清单，不代表写入 `deploy/model_assets.manifest.json`。WP6.1 JSON 中 3 个缓存资产的 `registered=false`，WP6.3 也明确判为“未登记到统一 Manifest”。两者没有数量或事实冲突，发布解读应以“未登记到 Manifest、许可待审”为准。

### 2.4 制品完整性

- `wp6_acceptance.json` 内 6 个非自身制品的路径和 SHA-256 全部匹配。
- `wp6_3_acceptance.json` 内 5 个非自身制品的路径和 SHA-256 全部匹配。
- WP6 一致性检查共核对 35 个断言，包括数量、许可状态、profile 状态、51 项原始阻断并集和制品摘要，全部通过。
- `docs/README.md` 与 `scripts/README.md` 已建立 WP6.1–WP6.3、收口审查和后续计划的入口。

机器可读验收见 [wp6_final_acceptance.json](wp6_model_dependencies/wp6_final_acceptance.json)。

## 3. 发布能力分类

分类定义：

- `ready`：证据完整且满足当前准入条件。
- `conditionally_available`：当前环境具备实现或历史证据，但必须先满足明确条件才能交付。
- `blocked`：当前不得作为发布能力启用；这不等于本机历史上从未运行成功。
- `optional_missing`：能力明确可选，但所需模型或数据当前缺失。
- `not_assessed`：证据不足，无法判断。

本次 22 项能力分类结果：`ready=0`、`conditionally_available=2`、`blocked=16`、`optional_missing=4`、`not_assessed=0`。WP6.1 已为 22 项能力给出明确证据，不存在只能归入 `not_assessed` 的条目；模型本轮是否重新推理是另一项验证边界，不能用来替代发布准入判断。

### 3.1 核心 Agent 平台能力

核心 Agent 平台定义为不依赖对话、视觉、RAG 或官方 MatCurvs 权重的 API/CLI/MCP、确定性材料解析、数据查询、PDF/曲线图分析、证据与降级路径。当前结论是 `conditionally_available`，不是 `ready`，因为环境与外部组件尚未精确固定。

| 能力 | 实现 | 分类 | 当前条件 |
| --- | --- | --- | --- |
| `crystal-structure` | 确定性 pymatgen 解析 | `conditionally_available` | 需完成 WP6.4 依赖锁定，并在干净环境复验结构与运行探针 |
| `pdf-and-chart-deterministic-tools` | 确定性 PDF/图表工具与独立 OCR、曲线服务 | `conditionally_available` | 需固定 PaddleOCR、Plottracer、MatCurvs/MatDeplot，登记并审核 3 个 OCR 缓存权重 |

### 3.2 条件性模型能力

| 能力 ID | 类型 | 分类 | 依据 |
| --- | --- | --- | --- |
| `chat-qwen3-14b-q4-k-m` | 文本 Agent/规划 | `blocked` | 外部符号链接、许可未批准；P0 |
| `vision-qwen3-vl-4b` | 视觉分类/复核 | `blocked` | 外部符号链接、目录摘要缺失、许可未批准 |
| `vision-qwen2-5-vl-7b` | 曲线计数/复核 | `blocked` | 外部符号链接、目录摘要缺失、许可未批准 |
| `matcurvs-axis-yolo` | 坐标轴检测 | `blocked` | 外部符号链接、许可未批准 |
| `matcurvs-legend-yolo` | 图例检测 | `blocked` | 外部符号链接、许可未批准 |
| `project-foreground-hybrid` | 前景分割 | `blocked` | 回退路径、许可与训练数据谱系未批准 |
| `project-instance-router` | 实例路由 | `blocked` | 回退路径、许可与训练数据谱系未批准 |
| `evidence-fusion-ranker-v3` | 证据融合排序 | `blocked` | 许可与训练数据来源未批准 |
| `curve-connection-scorer-v1` | 轨迹连接评分 | `blocked` | 许可与训练数据来源未批准 |
| `band-gap-rf-model` | 带隙预测 | `blocked` | 外部符号链接、数据集与再分发条款未批准 |
| `band-gap-rf-metadata` | 模型元数据 | `blocked` | 与 band-gap 模型共用路径及许可决定 |
| `official-matcurvs-foreground` | 官方背景权重 | `blocked` | 权重未随仓库提供，官方复现口径未授权 |
| `official-matcurvs-subfigure` | 官方子图检测权重 | `blocked` | 权重未随仓库提供，官方复现口径未授权 |
| `paddleocr-pp-lcnet-x1-0-textline-ori` | OCR 文本行方向缓存 | `blocked` | 未登记到 Manifest、许可未记录 |
| `paddleocr-pp-ocrv5-server-det` | OCR 检测缓存 | `blocked` | 未登记到 Manifest、许可未记录 |
| `paddleocr-pp-ocrv5-server-rec` | OCR 识别缓存 | `blocked` | 未登记到 Manifest、许可未记录 |
| `rag-qwen3-embedding-0-6b` | 本地文献向量检索 | `optional_missing` | 可选模型缺失，基础检索可回退 |
| `rag-bge-reranker-v2-m3` | 本地文献重排 | `optional_missing` | 可选模型缺失，基础检索可回退 |
| `mlip` | 机器学习势接口 | `optional_missing` | 只有接口契约，没有 live MLIP 权重；不属于当前交付目标 |
| `active-learning` | 不确定性/主动学习队列 | `optional_missing` | 只有接口契约，没有 live 数据集 |

5 个发布 profile 的结论全部为阻断：`chat`、`full_demo`、`project_models`、`rag`、`official_matcurvs_reproduction`。其中 `rag` 和 `official_matcurvs_reproduction` 可通过明确排除出当前发布范围来停止阻断；任何排除都必须写入发布声明，不能默认为已支持。

`axis_ocr_runtime` 是 3 个 OCR 缓存权重的运行范围标签，不是 Manifest 的 5 个发布 profile 之一；它仍按资产级阻断处理。

## 4. 阻断责任矩阵

51 项原始 blocker 已完整映射到 16 个责任项，明细见 [wp6_release_blocker_matrix.json](wp6_model_dependencies/wp6_release_blocker_matrix.json)。责任分布如下：

| 责任类别 | 数量 | 代表问题 |
| --- | ---: | --- |
| 技术 | 3 | 无锁文件、未声明导入、MatDeplot 源码未固定 |
| 许可 | 4 | 公开模型许可、项目模型与数据谱系、官方权重、OCR 缓存许可 |
| 基础设施 | 6 | 外部符号链接、回退路径、缺失 RAG、运行环境、OCR/曲线组件、llama-server |
| 发布治理 | 3 | 目录模型批准摘要、OCR 缓存未登记、Manifest 与历史推理证据未绑定 |

最高优先级问题：

1. `WP6-BLK-001`：7 个模型经外部符号链接解析，其中包含 P0 的 Qwen3-14B。
2. `WP6-BLK-004`：5 个公开上游模型的许可证据尚未批准。
3. `WP6-BLK-011`：依赖无锁文件，32/33 条声明未精确固定。
4. `WP6-BLK-012`：主 Python 解释器在项目外，项目本地虚拟环境缺失。

所有 16 项均阻断正式发布；`WP6-BLK-008`、`WP6-BLK-009`、`WP6-BLK-011` 至 `WP6-BLK-015` 共 7 项阻断可复现的核心 Agent 平台交付。其余 9 项主要阻断条件性模型 profile。

## 5. 证据边界与警告

- WP6 没有重新运行模型推理；现有 `implemented_real_with_historical_inference` 只证明历史证据存在，不等于当前发布绑定通过。
- WP6 没有重新执行 GPU 显存完整性探针，不能把历史探针结果当作本轮复验。
- `nvcc` 不在 PATH 中；PyTorch 自带 CUDA 运行库可用，不等于完整 CUDA 工具链已配置。
- WP6 没有执行下载、安装、训练、Holdout、服务启停或 Git 写操作。
- `wp6_final_acceptance.json` 记录本轮测试、安全检查和报告摘要；任何后续修改 WP6 输入报告都会使当前摘要失效，需要重新收口。

## 6. 后续执行顺序

1. [WP6.4 运行环境复现方案](WP6.4_EXECUTION_PLAN.md)：先关闭依赖锁定、项目运行环境、MatCurvs/MatDeplot 与独立组件固定问题。
2. [WP6.5 发布资产绑定预检](WP6.5_EXECUTION_PLAN.md)：在运行环境可复现后，绑定资产路径、摘要、许可、NOTICE、profile 和历史推理证据。
3. WP6.4 与 WP6.5 完成后重跑 WP6.1–WP6.3 和收口审查；正式 Release Manifest 与最终发布结论由 WP7 处理。

本轮在 WP6 收口完成后暂停，不启动 WP7。
