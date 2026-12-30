# MatCurvs 全链路实现审计

审计日期：2026-12-27  
证据来源：当前代码、`eval/agent_hybrid_hold90_20261217/` 和 `data/model_optimization_pilot/`。

## 1. 主链路

```text
图片输入
→ 图型与语义预判
→ 绘图区/面板识别
→ 坐标轴、图例和 OCR
→ 曲线数量判定 Auto-K/Oracle-K
→ 前景与实例候选
→ 多候选证据融合/路由
→ 轨迹连接与恢复
→ 坐标标定与结果质量门禁
→ 峰检测/语义解释
→ CSV/XLSX/JSON/overlay 导出
```

高层控制流位于 `matcurvs_patch/pipeline/extraction_pipeline.py`，MCP 入口位于
`mcp_servers/matcurvs_tool.py`。模型和算法仍以确定性回退、Plottracer、Lite、
Foreground、Embedding/Centerline 等候选共同组成。

## 2. 模块与评估能力

| 模块 | 实现 | 可验证指标 | 当前不可验证或限制 |
| --- | --- | --- | --- |
| 面板/绘图区 | `lite_engine.py`、`curve_count_cv.py` | 现有 Hold90 报告主要是已裁切面板，不提供面板检测准确率 | 多面板定位、裁切 IoU 需单独标注集 |
| 坐标轴/图例 | `lite_engine.py`、`plottracer_adapter.py` | x/y 轴检测、绘图框 IoU、刻度 F1、坐标映射误差 | 图例缺人工标签 GT，只能报告绑定覆盖率和置信度 |
| 前景 | `foreground_engine.py` | mask IoU、precision、recall、F1 | mask 指标不能替代曲线 LR |
| 实例/中心线 | `precision_engine.py`、`embedding_model.py`、`ink_router.py` | embedding LR、centerline F1、matched IoU | 当前候选均未晋级；少量激活不足以证明端到端收益 |
| 轨迹恢复 | `curve_tracer.py`、`curve_tracking_utils.py` | 连接分类 AUC/AP、false merge/split、曲线 LR/IoU | 需要按遮挡、交叉、相切、长曲线分组看成败 |
| 坐标标定 | `lite_engine.py`、`characterization_priors.py` | 刻度误差、标定率、映射残差 | y 轴物理坐标 GT 覆盖低；不能把像素 LR 当物理值误差 |
| 质量与导出 | `postprocess.py`、`matcurvs_tool.py` | 状态、坐标空间、warning、review、artifact | 导出结构正确不等于科学结论正确 |

## 3. 评估入口

| 入口 | 用途 |
| --- | --- |
| `scripts/evaluate_agent_hybrid_hold90.py` | Auto-K/Oracle-K 完整 `extract_curves` 链路，分离冷缓存和坐标口径 |
| `scripts/evaluate_foreground.py` | Foreground mask 指标与困难子集 |
| `scripts/evaluate_embedding_centerline.py` | Embedding 与中心线实例指标 |
| `scripts/evaluate_curve_tracking.py` | 轨迹连接和曲线结构 |
| `scripts/evaluate_curve_count.py` | Auto-K exact rate 和 MAE |
| `scripts/evaluate_axis_calibration.py` | 轴、刻度、绘图框和坐标映射 |
| `scripts/evaluate_evidence_fusion.py` | 证据融合可用性与候选比较 |
| `scripts/run_matcurvs_rule_ablation.py` | 单规则开关消融 |
| `scripts/validate_evaluation_report.py` | 报告 Schema、数据锁定和指标范围校验 |

现有入口已经覆盖曲线计数、前景、实例、轨迹、坐标和完整像素链路；还没有把
“面板检测、图例准确率、峰位准确率和最终物理坐标逐点误差”统一做成可计算指标，
原因是缺少对应 GT。必须先补标注，不能用伪标签或模型输出替代真值。

## 4. 当前锁定结果

| 任务 | 条件 | 当前结果 | 结论 |
| --- | --- | --- | --- |
| 完整链路 | Oracle-K Native 冷缓存 | Panel LR@0.5 `70.00%`、mean IoU `56.45%` | 版本回归基线 |
| 完整链路 | Auto-K 冷缓存 | Exact-K `61.11%`、MAE `0.60` | 自动计数单独验收 |
| Foreground | Hold90 mask | IoU `44.07%`、F1 `61.18%` | 受保护基线，候选未晋级 |
| Embedding/Centerline | 候选比较 | embedding LR 增益不足且困难子集退化 | 保留基线 |
| Curve Tracking | 连接候选比较 | false merge 退化触发门禁 | 保留基线 |
| Curve Count | 候选比较 | exact rate 下降 | 保留基线 |

## 5. 当前主要问题

1. 自动曲线数过计数是完整链路的首要瓶颈：Auto-K 55/90 精确，27 个面板过计数，8 个欠计数。
2. 曲线数错误会传播到匹配和轨迹评分：Auto-K 错计数面板的 Panel LR@0.5 为 33.43%，精确计数面板为 77.76%。
3. Plottracer 路径在锁定结果中低于 Lite 路径，但输入分布可能不同；下一步必须在相同 Validation 面板上配对比较。
4. Instance Router 在 Hold90 中只实际选中 1 个面板且记录为 error，不能据此判断路由器收益。
5. Evidence Fusion 在 37/90 个面板上实际应用，必须通过同路径规则消融判断其因果收益。
6. `curve_quality_passed` 与结果好坏呈反相关，当前不能当作统计置信概率或直接用于晋级。
7. 图例、峰位、面板检测和物理坐标终值缺 GT，相关指标必须保持 `unavailable`。

## 6. 下一步边界

第 2 轮实验只在 Train、Validation 和分组交叉验证中选方案。Holdout 只接收最终候选做正式 Gate，
不得用于阈值、规则开关、路由条件或伪标签策略选择。

