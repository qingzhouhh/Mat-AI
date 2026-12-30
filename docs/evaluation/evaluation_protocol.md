# Mat-AI 统一评估协议

本协议用于比较模型、规则和完整链路。机器可读配置是 [`configs/evaluation/protocol.v1.json`](../../configs/evaluation/protocol.v1.json)，锁定基线是 [`configs/evaluation/baselines/matcurvs_hold90_v1.json`](../../configs/evaluation/baselines/matcurvs_hold90_v1.json)。

## 1. 数据角色

| 数据角色 | 用途 | 约束 |
| --- | --- | --- |
| Train | 参数训练 | 不得包含 Validation 或 Holdout 论文、基础图或增强版本 |
| Validation | 选模、阈值和规则选择 | 可按 `paper_id` 做分组交叉验证 |
| Holdout | 版本验收 | 锁定后不得用于调参、选阈值或伪标签筛选 |
| Diagnostic | 失败分析和回归定位 | 结果不能代替 Holdout 验收 |

分组单位同时使用 `paper_id` 和 `base_id`。同一论文的面板、同一基图的不同裁剪、旋转、缩放和噪声增强必须落在同一侧。

内部 L1 数据清单与 Hold90 锁定评测清单不能互换。两者来自同一批源面板时，经过不同过滤形成的派生 split 不构成独立 Holdout。当前 `l1_instance_v3_overlap_ignore` 的 hold 为 89 个有效面板，其中 89 个全部落在 90 面板的 Hold90 中；它只能用于实例任务构建检查和回溯，不能用作第二份独立验收集。每次报告必须写出数据集 ID、版本和 manifest SHA256。

## 2. 必须分开的口径

- **Oracle-K 与 Auto-K**：Oracle-K 直接提供真实曲线数，用于判断轨迹提取能力；Auto-K 使用系统预测的曲线数，用于判断完整自动链路。
- **Native 与 Range-aligned**：Native 保留原图绘图区和像素位置，是主要轨迹指标；Range-aligned 映射到固定范围，只用于检查相对形状一致性，不能代替物理坐标精度。
- **Panel-weighted 与 Curve-weighted**：前者每个面板等权，失败面板计 0；后者按真实曲线数加权，必须同时报告。
- **Cold cache 与 Warm cache**：冷缓存使用独立空命名空间；热缓存测试重复调用。延迟和命中不得混在一起。
- **Validation 与 Holdout**：分组交叉验证用于选模，Holdout 用于版本 Gate，两者不合并成“最新准确率”。

## 3. 核心指标

### 曲线结构

`LR@τ` 按栅格曲线 IoU 做匈牙利匹配，再计算匹配 IoU 达到阈值的 GT 曲线比例。统一报告：

- `panel_lr05`、`panel_lr06`、`panel_lr07`；
- `curve_weighted_lr05`、`curve_weighted_lr06`、`curve_weighted_lr07`；
- `mean_matched_iou`。

### 曲线数量

- `exact_k_rate`：预测曲线数等于真实曲线数的面板比例；
- `mean_abs_error`：曲线数绝对误差均值。

### 前景分割

- `iou`、`precision`、`recall`、`f1`。

前景 mask IoU 表示墨迹 mask 重合度，不是端到端曲线 LR，也不能代替曲线结构指标。

### 坐标、图例和连接

- 坐标：x 轴标定率、归一化刻度误差均值和均值/中位数；
- 图例：绑定覆盖率与有 GT 时的绑定准确率；无 GT 时状态必须写 `not_applicable`；
- 连接：分类 accuracy、ROC-AUC 和 average precision，仅用于连接候选排序，不直接当作端到端收益。

### 运行性能

报告冷缓存和热缓存的 P50/P95 延迟、GPU 完整性状态、降级率、复核率、abstain 率；有 GPU 任务时另记峰值显存。

## 4. 报告格式与校验

所有评估报告遵循 `materials-agent/evaluation-report/v1`。顶层包含：

```text
schema_version
evaluation_id
dataset
settings
tasks
performance
provenance
```

Holdout 报告必须满足：

```text
dataset.locked = true
dataset.tuning_allowed = false
dataset.manifest_sha256 = 64 位小写 SHA256
```

校验命令：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/validate_evaluation_report.py \
  --input path/to/evaluation_report.json --json
```

校验器检查字段、有限数值、指标范围、Holdout 锁定状态和 provenance。校验通过不代表结果正确，只表示报告符合统一口径。

## 5. 已锁定 MatCurvs Hold90 基线

内部 Hold90 包含 90 个面板、203 条 GT 曲线，清单 SHA256 为：

```text
6d17ebb724cc471aaf1f5753dbf3b2fc8c1097bf908d26d8253c17612e7193af
```

该数据集不随公开仓库分发，因此这些指标是内部版本 Gate，不是外部安装后的默认可复现指标。

锁定回归基线（v92，Oracle-K、Native、冷缓存）：

| 指标 | 基线 |
| --- | ---: |
| Panel LR@0.5 / 0.6 / 0.7 | `70.00% / 50.35% / 25.85%` |
| Curve-weighted LR@0.5 / 0.6 / 0.7 | `71.43% / 53.69% / 30.54%` |
| Mean matched IoU | `56.45%` |

锁定 Auto-K 基线（v93）：

| 指标 | 基线 |
| --- | ---: |
| Exact-K rate | `61.11%` |
| Mean absolute count error | `0.60` |

后续 p0p1p2 候选的 Native Oracle-K panel LR 为 `69.72% / 49.57% / 24.52%`，低于锁定回归基线，因此只登记为参考候选，`promoted=false`。不能把这组候选值写成锁定基线。

## 6. 版本 Gate

1. 候选和锁定基线必须在相同数据集版本、模式、坐标空间、缩放方式和缓存条件下运行。
2. Holdout 不参与训练、阈值选择或规则开关选择。
3. 规则消融必须比较“同一代码路径仅关闭/启用该规则”的结果。
4. 主指标提升必须同时满足：关键失败桶不回退、延迟不回退到无法接受、降级和复核行为可解释。
5. 模型或规则没有超过锁定基线时保留旧版本，不因单项验证指标提升而晋级。
6. 外部公开复现应使用独立的公开 Mini-Holdout；在此之前，只能声明“系统可运行”，不能宣称复现私有 Hold90 数值。

