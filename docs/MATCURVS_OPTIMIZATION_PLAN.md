# MatCurvs 第 2 轮优化计划

制定日期：2026-12-27  
依据：[全链路审计](MATCURVS_FULL_PIPELINE_AUDIT.md) 与 [误差传播分析](MATCURVS_ERROR_PROPAGATION.md)

## 1. 目标

提高从原始图表图片到最终曲线数据的完整链路质量，并保留延迟、资源占用和回退边界。
本轮不以单个模块指标上涨代替端到端收益，不把伪标签当作人工真值，不用 Holdout 调参。

## 2. 优化顺序

### P0：降低 Auto-K 过计数

依据：错计数面板占 35/90，其中过计数 27 个；过计数面板中 17/27 的 Panel LR@0.5 为 0。

先在 Train/Validation 上做：

1. 按图例数、颜色连通域、长跨度候选、前景候选和语义计数拆分 27 类过计数来源。
2. 对现有候选增加统一的“候选证据不足时降为 1 条或进入复核”策略实验。
3. 比较纯规则、轻量分类器和现有模型校准，不增加无证据的大模型。
4. 同时报告 Exact-K、MAE、过计数率、Panel LR@0.5、Mean IoU、P50/P95 延迟和降级率。

候选晋级门槛：Validation 上 Exact-K 和 MAE 不退化，错计数相关端到端指标改善，复杂子集无明显回归。

### P1：配对分析 Lite 与 Plottracer

依据：Oracle-K 下 Lite 为 82.93%，Plottracer 为 57.58%，但输入分布未控制。

实验方式：

1. 在同一组 Validation 面板上分别强制走 Lite 与 Plottracer，并锁定相同坐标空间和缓存条件。
2. 按零匹配、部分匹配、全匹配、断线、交叉、颜色重叠和长曲线分组。
3. 找出路由、前景、轨迹或证据仲裁中的共性失效条件。
4. 不根据文件名、材料名或单个样本建立路由特判。

### P2：完成 Instance Router 覆盖

当前 Hold90 只触发 1 次且为 error，无法判断收益。下一步先扩充受控 Validation 调用覆盖，
再比较同路径开/关结果。没有足够样本前，不晋级 checkpoint 或新路由规则。

### P3：验证 Evidence Fusion 净收益

当前在 37/90 个面板应用。需要在相同 Validation 路径上做开/关消融，并要求：

- 记录实际触发与改变候选的面板数；
- 不使用同源模型输出冒充独立证据；
- 同时比较 Panel LR、Curve-weighted LR、Mean IoU、延迟和回退率；
- 只提升局部理想面板、整体无增益的方案不晋级。

### P4：补齐质量门禁语义

现有 `curve_quality_passed` 与结果好坏呈反相关，先分析其构成项和校准数据。在验证前，
不把它作为统计置信概率，也不据此批量放行或否决曲线。

## 3. 端到端验收指标

每次实验至少报告：

| 类别 | 指标 |
| --- | --- |
| 曲线计数 | Auto-K exact rate、MAE、over/under rate |
| 曲线结构 | Panel LR@0.5/0.6/0.7、Curve-weighted LR、Mean matched IoU |
| 轨迹 | false merge、false split、连接 AUC/AP |
| 坐标 | x/y 标定率、刻度与映射残差 |
| 运行 | 冷/热缓存 P50/P95、峰值显存、错误率、fallback/review 率 |
| 边界 | 无法验证指标、样本覆盖、缺 GT 项 |

主指标不允许把 Native 与 Range-aligned、Oracle-K 与 Auto-K、Validation 与 Holdout、
mask IoU 与曲线 LR 合并成单一“准确率”。

## 4. 数据与版本规则

1. Train 用于训练，Validation 和分组交叉验证用于选择规则、阈值和模型。
2. 锁定 Holdout 只在新候选冻结后使用一次，不参与日常调参。
3. 每个候选保存代码版本、模型哈希、数据版本、配置、命令、报告和回归结果。
4. 伪标签、合成数据和人工标注必须分字段记录，不能合并成同一 `human` 标签。
5. 不修改已有 Train/Validation/Holdout 和 Hold90 manifest。

## 5. 本轮暂停点

第 0–1 轮已完成现状审计和误差传播汇总。下一步进入第 2 轮时，应先建立 Validation
实验批次并运行 P0/P1 的只读或可回滚实验；完成后再报告实际增益，不预先宣称优化成功。

