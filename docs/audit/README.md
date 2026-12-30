# 项目审计索引

本目录记录阶段 0 的项目现状和冻结基线。它用于回答三个问题：系统目前有什么、哪些能力已进入生产、哪些结果可以复现。

## 先看结论

| 文档 | 内容 |
| --- | --- |
| [阶段 0 验收报告](stage0_acceptance_report.md) | 验收结论、能力分层、冻结指标和第一轮重构兼容接口 |
| [已知问题与阶段处理清单](known_issues.md) | 主要工程和模型问题、优先级及后续处理阶段 |

## 结构与代码

| 文档 | 内容 |
| --- | --- |
| [项目结构审计](project_structure.md) | 入口、目录、端口、API、Agent、工具和存储 |
| [模块依赖](module_dependency.md) | 包依赖、反向依赖、跨领域调用和重构边界 |
| [大文件与函数](large_files.md) | 重点大文件、行数、函数规模和拆分约束 |
| [Agent 函数职责](agent_function_inventory.md) | 请求路由、规划、执行、证据、回答和 Worker 任务分类 |
| [MatCurvs 函数清单](matcurvs_function_inventory.md) | 模型加载、曲线提取、校准、排序、降级和 6 个 MCP 契约 |
| [MatCurvs 依赖图](matcurvs_dependency_graph.md) | 主链路、模型推理路径、反向依赖和阶段 1 边界 |

## 模型与数据

| 文档 | 内容 |
| --- | --- |
| [模型、Checkpoint 与基线](model_inventory.md) | 模型来源、SHA256、生产状态、已有指标和不可复现项 |
| [数据集与标注资产](data_inventory.md) | 数据集规模、Holdout 关系、合成/伪标签和治理缺口 |

## 配套协议

- [统一评估协议](../evaluation/evaluation_protocol.md)
- [阶段一盘点与基线冻结报告](../evaluation/stage1_baseline_report.md)
- [模型与运行组件](../MODEL_ASSETS_CN.md)

