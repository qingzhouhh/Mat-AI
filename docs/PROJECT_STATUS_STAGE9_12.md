# Stage 8–12 项目现状审计

审计日期：2026-12-27；Stage 12 更新：2026-12-28  
代码版本：`f2dc0b7`（工作区有未提交修改）  
范围：Stage 8–12、MatCurvs 七类模块、已有模型和评估入口。

机器可读结果：[project_status_audit.json](../data/reports/stage0_9_12/project_status_audit.json)。

## 1. 结论

`mat-ai-change-codex-s8-s12-new.md` 的总体方向合理，但必须按当前仓库实际情况执行：

- Stage 9–12 不是从零建设，已有代码、契约测试和验收脚本应继续复用。
- Stage 8 仍有 3 项门禁未关闭，当前 `release_ready=false`。
- Stage 9 已有外部数据登记、许可审查和 Starrydata2 隔离 staging，但尚无完整统一的正式数据查询服务。
- Stage 10 只有 4/8 个任务具有完整锁定 Holdout 覆盖。
- Stage 11 的单 Agent 主链路已接入任务级执行与验收；默认离线环境下 30 条固定任务中 14 条真实执行、16 条受控阻断，Figure 到曲线工作流仍保留降级边界。
- Stage 12 已完成七类端到端任务验收：7/7 按边界通过，本机 API、隔离契约和 7 条 Trace 均通过；MLIP 仍缺真实权重，整体保持 `release_ready=false`。

本次审计没有重新执行 Holdout、训练模型、修改生产配置、覆盖既有验收报告或提交 Git。

## 2. Stage 8–12 状态

| 阶段 | 当前状态 | 已确认 | 仍未关闭 |
| --- | --- | --- | --- |
| Stage 8 | `needs_review`；`release_ready=false` | 真实多页 PDF、11 项模型资产验证、HTTP、Trace/故障注入 | 正式 Release Manifest 与干净工作区、Evidence Fusion 真实 Holdout、可执行回滚验证 |
| Stage 9 | `requires_live_dataset` | 外部源 registry、54 项本地资产、许可审计、Schema 映射 | 正式外部数据查询入口与完整许可确认 |
| Stage 9.2.2 | `verified`；`release_ready=false` | Starrydata2 BatteryMaterials 隔离 staging：1,690 篇论文、14,089 个样品、32,594 条曲线 | 未进入正式训练集或统一查询服务；284 条少于 2 个点的曲线需复核 |
| Stage 10 | `requires_live_dataset` | 基线冻结、8 个项目模型哈希、21 份报告校验、实验与晋级记录 | 仅 4/8 个任务有完整锁定 Holdout 覆盖；Embedding Centerline 为 `needs_review`；Evidence Fusion、Legend Binding、OCR 缺真实数据 |
| Stage 11 | `partially_executed_with_boundaries`；`release_ready=false` | 确定性路由、Planning、Executor、Verifier、Trace；30 条固定任务已执行，14 条真实执行（12 条 verified、2 条 needs_review） | 16 条因缺附件、在线权限、API Key 或输入字段受控阻断；`paper_figures_to_curves` 仍为 degraded |
| Stage 12 | `verified_with_boundaries`；`release_ready=false` | 七类端到端任务 7/7 按边界通过（4 verified、2 needs_review、1 degraded）；本机 API 与隔离契约通过；7/7 Trace 完整；11 个保护文件未变化 | MLIP 无真实权重；主动学习无真实候选队列；外部数据未获生产暴露授权；正式 Release Manifest、干净工作区和 Stage 8 门禁仍未关闭 |

## 3. 数据口径

Stage 4 全量 L1 治理数据的真实划分为：

| 项目 | 数量 |
| --- | ---: |
| 样品 | 204 |
| 曲线 | 455 |
| 论文/分组 | 157 |
| Train | 91 个样品 / 198 条曲线 |
| Validation | 23 个样品 / 54 条曲线 |
| Locked Holdout | 90 个样品 / 203 条曲线 |

内部 Hold90 固定评测清单为 90 个面板、203 条曲线，清单 SHA256 为
`6d17ebb724cc471aaf1f5753dbf3b2fc8c1097bf908d26d8253c17612e7193af`。
它与全量 L1 的 91/23/90 划分不是同一口径，且不随公开仓库分发。

## 4. MatCurvs 实现与评估入口

| 模块 | 主要实现 | 当前评估入口 | 现状 |
| --- | --- | --- | --- |
| 面板与绘图区 | `matcurvs_patch/lite_engine.py`、`curve_count_cv.py` | 当前锁定报告无独立面板检测指标 | 代码存在，指标 `unavailable` |
| 坐标轴与图例 | `lite_engine.py`、`plottracer_adapter.py`、`official_pipeline.py` | `scripts/evaluate_axis_calibration.py` | 坐标可评估；图例缺人工 GT，只能报告覆盖率 |
| 前景 | `foreground_engine.py`、`model_optimization/foreground.py` | `scripts/evaluate_foreground.py` | 可评估 mask IoU/F1；不能替代完整曲线结构指标 |
| 实例分离 | `precision_engine.py`、`embedding_model.py`、`ink_router.py` | `scripts/evaluate_embedding_centerline.py` | 可评估；当前候选均未晋级，生产保留基线 |
| 轨迹恢复 | `curve_tracer.py`、`curve_tracking_utils.py` | `scripts/evaluate_curve_tracking.py`、`scripts/evaluate_agent_hybrid_hold90.py` | 可评估连接和完整曲线结构 |
| 坐标标定 | `lite_engine.py`、`characterization_priors.py` | `scripts/evaluate_axis_calibration.py` | x 轴刻度误差可评估；y 物理坐标覆盖不足 |
| 质量与导出 | `postprocess.py`、`mcp_servers/matcurvs_tool.py` | `scripts/validate_evaluation_report.py` | 契约和 artifact 存在；科学正确性不能仅由导出一致性证明 |

## 5. 已锁定 MatCurvs 基线

| 口径 | 指标 | 当前锁定值 |
| --- | --- | ---: |
| Oracle-K Native | Panel LR@0.5 / 0.6 / 0.7 | `70.00% / 50.35% / 25.85%` |
| Oracle-K Native | Curve-weighted LR@0.5 / 0.6 / 0.7 | `71.43% / 53.69% / 30.54%` |
| Oracle-K Native | Mean matched IoU | `56.45%` |
| Auto-K | Exact-K rate | `61.11%` |
| Auto-K | Mean absolute count error | `0.60` |

`p0p1p2` 候选的 Native Oracle-K Panel LR@0.5 为 `69.72%`，低于锁定基线，
`promoted=false`，不能写成新基线。

## 6. 主要风险

1. Stage 8 缺正式 Release Manifest，且工作区未清理，不能把工程测试通过解释为可发布。
2. Evidence Fusion 缺治理绑定的真实 Holdout，候选不能晋级。
3. Auto-K 的主要错误是多数曲线，27/90 个面板过计数；这会直接降低下游曲线结构结果。
4. Plottracer 路径的 Panel LR@0.5 低于 Lite 路径，但两者输入难度可能不同，不能直接作因果判断。
5. 图例、峰位和面板检测缺 GT，不能报告准确率。
6. Materials Project、JARVIS 和论文图片的许可与再分发边界不能从“本地有文件”推导。
7. Stage 12 端到端链路已按边界验收，但 MLIP 只有接口、没有真实权重；契约测试不代表能量、力或结构优化能力已验证。

## 7. 推荐顺序

1. 在 Train/Validation 和分组交叉验证上完成 MatCurvs 第 2 轮瓶颈实验，不拿 Holdout 调参。
2. 复用现有 Materials Project 工具和数据治理模块，补齐统一查询 façade；不要平行创建第二套服务。
3. 为 Stage 10 缺失的 Evidence Fusion、Legend Binding、OCR 建立真实标注覆盖。
4. 为 Stage 11 的 16 条受控阻断任务提供授权附件、在线权限或人工确认后重跑；固定评估集不修改，blocked 不计入已验证。
5. 正式 Release Manifest、干净发布候选和回滚验证完成前，Stage 8 与整体 `release_ready` 保持 `false`。

