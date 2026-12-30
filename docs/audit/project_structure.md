# 项目结构审计

审计快照：`f2dc0b7`  
审计日期：2026-12-24  
范围：仅记录仓库现状，不修改业务代码、模型配置、数据或运行状态。

## 1. 总体入口

系统有三条调用路径，最终使用同一套工具与结果契约。

| 路径 | 入口 | 主要链路 | 适用场景 |
| --- | --- | --- | --- |
| 网页 / REST | `agent/api.py` | FastAPI -> Job Store -> Worker -> Agent Core -> MCP 工具 | Studio、Chat、批处理、任务查询和 Artifact 下载 |
| CLI / Python | `scripts/demo_cli.py`、`agent/core.py` | `MaterialsAgent` -> Tool Registry -> MCP 工具 | 单机调试、脚本调用和回归 |
| MCP / Codex | `scripts/run_mcp_http.py`、`deploy/mcp_registry.json` | 7 个 MCP Server / 41 个工具 | 外部 Agent 直接调用确定性能力 |

`local` 与 `public` API 共用 `agent.api:app`、业务路由和错误协议。两个 profile 的差异集中在启动参数、鉴权环境变量和 Worker 连接方式，不应复制业务实现。

## 2. 目录与文件规模

| 目录 | 文件数 | 当前职责 | 主要关注点 |
| --- | ---: | --- | --- |
| `agent/` | 128 | API、Worker、Agent Core、路由、工具契约、存储、分析与 60 个测试文件 | Core 与 Worker 职责偏多 |
| `mcp_servers/` | 12 | 7 个 MCP Server 及曲线辅助模块 | `matcurvs_tool.py`、`document_tool.py` 较大 |
| `matcurvs_patch/` | 22 | MatCurvs 模型、规则、追踪、排序、校准与适配 | 已有模块化基础，但入口仍集中 |
| `scripts/` | 54 | 启动、运维、数据构建、训练、评测和安全检查 | 在线运维与离线研发脚本混在同一目录 |
| `deploy/` | 16 | Dockerfile、Compose、依赖清单、MCP 注册表、模型资产清单 | 部署与资产契约入口 |
| `docs/` | 21 | 使用、架构、模型、可靠性和评估文档 | 部分实验说明需要与审计口径统一 |
| `web/` | 9 | Studio、Chat、Demo、工具实验室和前端脚本 | 统一由 `agent/api.py` 提供 |
| `examples/` | 6 | 公开轻量样例与校验值 | 可随仓库分发 |
| `configs/` | 2 | 统一评估协议与锁定基线 | 阶段 0 已冻结 |

`data/`、`models/`、`training_runs/`、`eval/`、`blobs/` 和 `outputs/` 属于本地数据或实验资产，不进入 Git。当前部署中的 `models/` 是外部模型目录的符号链接，不是可移植仓库内容。

## 3. 在线服务与端口

`scripts/local_stack.sh` 支持 `local`、`api` 和 `dual` 三种模式。`dual` 同时提供本机无鉴权入口与公开鉴权入口，共用同一业务进程代码。

| 服务 | 端口或接口 | 当前职责 |
| --- | --- | --- |
| `agent-api` / `agent-api-public` | 8090 / 8091 | Job API、SSE、上传、Review、Artifact、页面和健康检查 |
| `agent-worker-cpu` | 后台进程 | CPU 任务、工具执行、数据任务 |
| `agent-worker-model` | 后台进程 | 文本模型任务 |
| `agent-worker-vision` | 后台进程 | OCR、PDF 与视觉任务 |
| `agent-worker-gpu` | 后台进程 | GPU 推理和曲线提取 |
| `ocr-paddle` | `data/runtime/ocr-paddle.sock` | 常驻 PaddleOCR 服务 |
| `plottracer` | `data/runtime/plottracer.sock` | 常驻曲线追踪服务 |
| `materials-calc` MCP | 8103 | 13 个结构、计算、图像和曲线文件工具 |
| `materials-document` MCP | 8104 | 10 个 PDF、Figure 和工作流工具 |
| `matcurvs` MCP | 8105 | 6 个曲线提取、计数和分类工具 |
| `materials-literature` MCP | 8106 | 2 个本地与在线文献工具 |
| `materials-property` MCP | 8107 | 3 个材料性质与筛选工具 |
| `materials-structure` MCP | 8108 | 3 个组成解析、物相解析和可行性工具 |
| `materials-eln` MCP | 8109 | 4 个实验记录和审批工具 |
| `llama-server` | 8080 | OpenAI 兼容的本地文本模型端点 |

## 4. REST 与任务接口

`agent/api.py` 提供以下接口组：

- 健康与诊断：`/health`、`/ready`、`/metrics`、`/v1/diagnostics/readiness`。
- 对话与批量：`/v1/chat`、`/v1/chat/batch`、`/v1/papers/process`、`/v1/papers/batch`。
- 工具调用：`/v1/tools/run`、`/v1/mcp/registry`。
- 任务管理：`/v1/jobs`、`/v1/jobs/{job_id}`、`/v1/jobs/{job_id}/events`、取消接口。
- 文件与产物：上传、Artifact 注册、列表和下载。
- 人工审核：Review 列表、读取、批准/拒绝、CIF 审核。
- 实验治理：Trace、CIF 库和实验记录入口。

`agent/job_store.py` 定义了任务资源类型、策略、重试次数、超时和过期回收。`agent/worker.py` 通过 `HANDLERS` 注册实际处理函数。

## 5. Agent 与工具层

| 模块 | 职责 |
| --- | --- |
| `agent/core.py` | 请求理解、规划、工具调用、证据组织、最终回答、缓存与 Trace |
| `agent/request_router.py` | 不打开附件、不调用模型的保守资源预路由 |
| `agent/tool_registry.py` | 从 MCP 注册表懒加载工具和调用策略 |
| `agent/tool_contracts.py` | 统一成功、降级、错误、fallback 与输入输出摘要 |
| `agent/trace_store.py` | 工具尝试和结果 Trace |
| `agent/review_store.py` | 人工复核条目与决定 |
| `agent/artifacts.py` | 本地 Artifact 存储和路径安全检查 |
| `agent/research_readiness.py` | 科研可用性分级与边界提示 |
| `agent/analyzers/` | Raman、XRD、XPS、EIS、GCD/CV、UV-Vis、显微图分析 |

7 个 MCP Server 由 `deploy/mcp_registry.json` 声明，总计 41 个工具。运行时工具名、中文说明和样例参数也以该文件为准。

## 6. MatCurvs 入口

`mcp_servers/matcurvs_tool.py` 对外暴露 6 个工具：

| 工具 | 用途 |
| --- | --- |
| `extract_curves` | 提取曲线、峰位、坐标、可靠性与导出文件 |
| `extract_curves_precision` | 指定曲线数的高精度候选提取 |
| `count_chart_curves` | 单视觉模型估计曲线数 |
| `count_chart_curves_consensus` | 双视觉模型计数与分歧处理 |
| `count_chart_curves_cv` | 图例、长跨度和颜色聚类的确定性计数信号 |
| `classify_chart_panel` | 图型与面板分类 |

MatCurvs 内部已有独立的运行时、前景、精度、追踪、路由、排序和官方管线适配模块，详见 [MatCurvs 函数清单](matcurvs_function_inventory.md)。

## 7. 模型、配置与运行资产

- `deploy/model_assets.manifest.json` 登记 13 个资产，分为 `chat`、`full_demo`、`project_models`、`rag` 四类 profile。
- `config.example.json` 使用相对路径，供新部署复制和修改。
- 当前 `config.json` 使用机器相关绝对路径，并由运行服务读取；它不进入 Git。
- `mcp_servers/matcurvs_tool.py` 的 `DEFAULT_CFG` 保存运行时隐藏默认值。配置文件中未显式列出的选项会继承这些默认值。
- `scripts/verify_model_assets.py` 可校验路径、大小与 SHA256；`scripts/download_model_assets.py` 按固定来源和 revision 下载。
- PaddleOCR、Plottracer 和 `llama-server` 是独立运行组件，不放在 `models/` 中。

## 8. 存储与产物

| 目录或文件 | 内容 | Git 状态 |
| --- | --- | --- |
| `data/jobs/` | 任务 SQLite 数据库 | 忽略 |
| `data/artifacts/`、`data/outputs/`、`data/matcurvs_outputs/` | 任务产物、导出图和曲线文件 | 忽略 |
| `data/reviews/` | 人工审核 SQLite 数据库 | 忽略 |
| `data/eln/` | ELN SQLite 数据库 | 忽略 |
| `data/runtime/` | PID、socket、运行状态和临时凭据 | 忽略 |
| `data/model_datasets/`、`data/synthetic/`、`data/pseudo_labels/` | 训练、验证与实验数据 | 忽略 |
| `training_runs/`、`eval/`、`blobs/` | 实验 checkpoint、指标和评估输出 | 忽略 |
| `examples/sample_data/` | 公共轻量样例和 SHA256 | 跟踪 |

## 9. 验证入口

| 命令 | 检查内容 |
| --- | --- |
| `python -m pytest -q agent/tests` | Agent、API、工具、回归和内容契约 |
| `python scripts/check_api_consistency.py --summary` | local/public API 源码、配置、OpenAPI 与资源一致性 |
| `python scripts/check_mcp_stack.py --host 127.0.0.1` | MCP Server 启动与 41 工具注册 |
| `python scripts/verify_model_assets.py --profile full_demo --verify-hash --json` | 模型路径、大小和哈希 |
| `python scripts/release_security_check.py` | 发布文件安全门禁 |
| `python scripts/scan_secrets.py ... --fail-on-findings` | 文本密钥和凭据扫描 |
| `python scripts/validate_evaluation_report.py --input report.json --json` | 统一评估报告结构 |

## 10. 本阶段确认的边界

1. 现有系统已经是可运行的“API / Worker / Agent / MCP / MatCurvs”多层架构，不需要推倒重写。
2. 主要工程风险集中在超大模块、Worker 与训练职责混杂、配置默认值不透明以及 MatCurvs 反向依赖 Agent 运行时。
3. 当前可以对结构做行为不变的拆分，但模型指标和数据治理必须保留独立评估口径。
4. 后续任何拆分都应先保留现有 MCP 工具名、参数、结果状态、artifact 与兼容导入路径。
