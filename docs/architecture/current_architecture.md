# Mat-AI 当前系统架构与代码现状

本文记录阶段一完成时的真实仓库结构，不描述未来目标架构。后续重构应先更新本文，再修改代码。

## 1. 三条调用路径

```text
Studio / Chat / REST
  -> agent.api:app
  -> SQLite Job Store + cpu/model/vision/gpu Worker
  -> Agent Core + Request Router + Tool Registry
  -> 7 个 MCP Server / 44 个工具
  -> Trace、Provenance、Review、Artifact

CLI / Python
  -> scripts/demo_cli.py 或 MaterialsAgent
  -> 同一套 Agent Core、工具注册和结果字段
  -> 不经过 API、Job Store 和 Worker

Codex / MCP 客户端
  -> Streamable HTTP 或 stdio
  -> 7 个 MCP Server / 44 个工具
  -> 由外部客户端规划任务，不经过 Mat-AI Agent Core
```

本地和公开 API 共用 `agent/api.py`、`agent/runtime_contract.py`、业务路由、请求模型和错误协议，入口差异只在启动参数和鉴权边界。

## 2. 现有模块

| 区域 | 主要文件 | 当前职责 | 状态 |
| --- | --- | --- | --- |
| API 与任务 | `agent/api.py`、`agent/job_store.py`、`agent/worker.py`、`agent/agent_service.py` | 上传、鉴权、SSE、任务队列、幂等、重试、取消和 Worker 执行 | 已有 |
| Agent Core | `agent/core.py`、`agent/planning/`、`agent/execution/`、`agent/verification/`、`agent/routing/`、`agent/orchestration/` | `core.py` 保留兼容入口和领域回答；规划、校验、执行、证据验证已拆为独立组件 | 阶段五已拆分控制面，领域回答仍可继续迁移 |
| 路由契约 | `agent/request_router.py`、`agent/tool_registry.py`、`agent/tool_contracts.py` | 保守资源路由、工具注册、Schema 和参数校验 | 已有 |
| 结果治理 | `agent/trace_store.py`、`agent/review_store.py`、`agent/artifacts.py` | Trace、人工复核、文件产物和来源记录 | 已有 |
| MCP 工具 | `mcp_servers/`、`deploy/mcp_registry.json` | 7 个 MCP Server、44 个工具 | 已有 |
| MatCurvs 适配 | `matcurvs_patch/`、`mcp_servers/matcurvs_tool.py` | 上游适配、确定性规则、模型路由、坐标与曲线提取 | 已有 |
| 科研模型 | `deploy/model_assets.manifest.json`、`models/` | 文本、视觉、OCR、排序、实例和材料性质模型 | 外部资产，按清单加载 |
| 训练与评测 | `scripts/train_*.py`、`scripts/evaluate_*.py` | 训练、消融、Hold90 评测和失败分析 | 已有但不统一 |
| 网页入口 | `web/` | Studio、Chat、工具实验室和资产下载 | 已有 |

`agent/core.py` 仍承担确定性附件路由和领域回答组织，但阶段五已将结构化规划、计划校验、工具执行、超时/重试、证据分类和 Trace 链拆出。拆分过程中保持旧函数名、返回结构和外部 API 不变，说明见 [阶段五文档](../STAGE5_AGENT_CORE_CN.md)。

## 3. MatCurvs 现有组成

`matcurvs_patch/` 已经拆出若干职责，不是从零开始：

| 模块 | 职责 |
| --- | --- |
| `inference_runtime.py`、`runtime_paths.py` | 模型存在性、设备选择和运行时路径 |
| `foreground_engine.py`、`precision_engine.py` | 前景候选与精度优先路径 |
| `ink_router.py`、`curve_count_cv.py` | 墨迹路由与曲线数量估计 |
| `curve_tracer.py`、`official_pipeline.py`、`lite_engine.py` | 轨迹提取、上游适配和规则路径 |
| `evidence_ranker.py`、`characterization_priors.py` | 候选排序和图型先验 |
| `embedding_model.py`、`centerline_model.py` | 实例与中心线模型结构 |

后续 MatCurvs 重构只需要补 facade、统一输入输出和按职责迁移，不应重新实现这些能力。

## 4. 当前已知缺口

1. **评估口径分散**：历史报告包含不同模式、坐标空间和数据清单。阶段一已通过 `configs/evaluation/` 固定报告协议与锁定基线。
2. **私有评估集不可公开分发**：内部 Hold90 用于版本 Gate，不能作为外部安装后的默认可复现数据；公开 Mini-Holdout 尚未建立。
3. **训练数据与评测清单不是同一份资产**：L1 instance 数据清单和 Hold90 锁定评测清单必须分别标识，不能互相替代。
4. **模型登记分散在 manifest 和实验文档中**：阶段一新增模型清单，但实验 checkpoint 的自动登记与 SHA256 扫描仍需后续补齐。
5. **Agent 与 MatCurvs 仍有大模块**：阶段五已拆出 Agent 控制面；确定性附件路由、领域回答和 MatCurvs 剩余长模块仍应在不改行为的前提下继续迁移。
6. **GPU 显存完整性是节点前置条件**：运行视觉模型前必须单独执行内存完整性探针；进程启动或模型加载成功不能证明显存正常。

## 5. 不是当前建设内容

- 多 Agent 协作。
- Agent 内部训练调度平台。
- 分布式训练平台。
- 自动架构搜索。
- 独立知识图谱或大规模数据湖。

模型训练仍使用独立脚本、配置和实验记录，不进入在线 Agent 生命周期。

