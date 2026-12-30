# 阶段一盘点与基线冻结报告

完成日期：2026-12-24

代码盘点基线：`f2dc0b7`。本报告只登记现状和口径，不改变模型推理行为。

## 1. 已完成事项

- 建立当前系统模块清单：[当前架构与代码现状](../architecture/current_architecture.md)。
- 建立模型和 checkpoint 清单：[模型与 Checkpoint 清单](../models/model_inventory.md)。
- 建立统一评估口径：[统一评估协议](evaluation_protocol.md)。
- 固定协议和 MatCurvs 锁定基线：`configs/evaluation/`。
- 增加报告校验入口：`scripts/validate_evaluation_report.py`。
- 确认模型资产清单包含 13 项，其中项目模型 8 项；权重均不进入 Git。

## 2. 数据集清单核对

当前本地可见的三类清单必须区分：

| 名称 | 面板 | 曲线 | 论文 | 用途 |
| --- | ---: | ---: | ---: | --- |
| `l1_instance_v3_overlap_ignore` train | 94 | 207 | 68 | 实例模型训练 |
| `l1_instance_v3_overlap_ignore` validation | 20 | 45 | 17 | 选模和阈值调整 |
| `l1_instance_v3_overlap_ignore` hold | 89 | 201 | 71 | 内部实例数据检查 |
| MatCurvs Hold90 locked evaluation | 90 | 203 | 未在协议中登记 | 内部版本验收 |

`l1_instance_v3_overlap_ignore` 的论文重叠检查均为空，分组隔离门通过。Hold90 锁定清单包含 90 个面板，实例数据 `l1_instance_v3_overlap_ignore` 的 hold 包含 89 个有效面板；两者有 89 个面板 ID 重合，实例 hold 的 89 个 ID 全部来自 Hold90。两份文件的 SHA256 不同，是因为它们是同一来源经过不同构建和过滤后的产物，并不代表两个独立评测集。实例 hold 不能作为第二个独立 Holdout 使用；Train/Validation 与 Hold90 的面板 ID 重合数均为 0。

历史 `l1_instance_v1` 的 hold 为 88 个面板、199 条曲线；它只用于追溯，不再作为新版本的主要验收数据。

## 3. 强制区分的基线数字

阶段一确认存在两类容易被混写的数字：

1. **锁定回归基线 v92**：Native Oracle-K panel LR 为 `70.00% / 50.35% / 25.85%`，用于版本是否回退的 Gate。
2. **后续参考候选 p0p1p2**：Native Oracle-K panel LR 为 `69.72% / 49.57% / 24.52%`，低于锁定基线，尚未晋级。

Auto-K 使用锁定的 v93 值：Exact-K `61.11%`、MAE `0.60`。后续任何状态展示都不应把候选指标写成锁定基线。

## 4. 阶段一验收结果

| 检查项 | 结果 |
| --- | --- |
| 现有模块和职责有仓库内清单 | 通过 |
| 公开模型和项目模型有来源、路径、用途和回退 | 通过 |
| 模型权重不提交到 Git | 通过 |
| Train / Validation / Holdout 角色明确 | 通过 |
| 分组隔离和论文重叠检查有记录 | 通过 |
| Oracle-K / Auto-K 分开 | 通过 |
| Native / Range-aligned 分开 | 通过 |
| Cold / Warm cache 分开 | 通过 |
| 锁定基线和后续候选分开 | 通过 |
| 评估报告有可执行校验器 | 通过 |

## 5. 仍未解决的边界

- 内部 Hold90 不随仓库公开，外部复现需要单独建立公开 Mini-Holdout。
- 实验 checkpoint 的自动扫描和统一登记尚未接入 CI；当前先以 manifest 和人工清单管理。
- GPU 显存完整性不是模型资产检查的一部分，运行视觉模型前仍需执行 GPU 探针。
- 分模型评估脚本尚未全部统一成同一命令行接口；阶段四实现各模型评估时统一使用本报告协议。

