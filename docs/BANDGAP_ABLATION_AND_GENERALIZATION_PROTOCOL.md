# BandGap 消融与泛化预注册协议

本文档定义 WP10.11 的 BandGap 模型比较协议。当前状态为 `blocked`：本协议只完成实验前准备，不代表训练授权、候选晋级或科学验证通过。

## 当前门禁

WP10.8–WP10.10 已确认以下前置条件尚未关闭：

- 训练数据许可仍为 `review_required` / `pending_review`。
- 19 条标签处于人工审核队列。
- 142 条样本含不支持元素，3 条 He/Ne/Ar 样本缺少可用电负性，训练处置规则未冻结。
- 内部 70/15/15 与 5 折化学体系切分可复现，但不是独立 Holdout。
- 历史测试集与训练集共享 1,025 个化学体系，不能作为独立泛化证据。
- 没有经授权的独立 BandGap 评测集。
- verified structure pairing 为 0，结构感知模型不可训练。
- 当前冻结环境缺少 `xgboost`、`lightgbm` 和 `torch_geometric`。
- `training_authorized=false`，未获得候选拟合或超参数比较授权。

因此当前决策固定为 `retain_baseline`，继续保留权重 SHA-256 为 `f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e` 的冻结 Random Forest。

## 比较原则

1. 基线、候选和指标分母必须使用同一数据版本与同一分组定义。
2. 内部验证用于配置选择；化学体系分组测试只允许在选择冻结后做一次诊断。
3. 历史测试集只保留作历史诊断，不用于调参，也不能改名为 Holdout。
4. 不在未获授权时执行训练、超参数搜索、依赖安装或模型晋级。
5. 不逐项穷举参数网格；每个模型族最多做少量、有明确假设的单变量消融。
6. 多变量组合只能来自单变量阶段筛选出的有限候选，不能对测试结果事后调参。
7. 预测成功不等于科学有效性；不生成未经校准的置信区间。

## 候选模型

当前只登记以下候选，均不执行训练：

| candidate_id | 模型族 | 特征模式 | 当前状态 |
| --- | --- | --- | --- |
| `existing_bandgap_random_forest` | Random Forest | composition-only | 冻结基线；评测受独立数据与许可阻断 |
| `composition_random_forest_retrain` | Random Forest | composition-only | 训练阻断；本地依赖可用 |
| `composition_xgboost` | XGBoost | composition-only | 训练阻断；缺 `xgboost` |
| `composition_lightgbm` | LightGBM | composition-only | 训练阻断；缺 `lightgbm` |
| `crystal_graph_cnn` | CGCNN | structure-aware | 训练阻断；缺可信结构配对和 `torch_geometric` |
| `crystal_graph_megnet` | MEGNet | structure-aware | 训练阻断；缺可信结构配对和 `torch_geometric` |

冻结基线在获得可信独立评测前不得替换。候选只有在数据、环境、授权和独立验收门禁全部关闭后，才有资格进入候选注册表。

## 消融设计

单变量阶段计划包括：

- `A1`：治理后的元素资格掩码和缺失特征处置方式。
- `A2`：Random Forest `max_depth` 从 12 到 18，其他参数固定。
- `A3`：Random Forest `n_estimators` 从 200 到 400，其他参数固定。
- `A4`：越界标签和同化学式冲突标签的审核后目标域契约。
- `A5`：成分特征与可信结构感知特征的对比。

组合实验只在单变量阶段完成并经授权审核后启动，最多保留少量有依据的组合，不做全排列搜索。

## 泛化设计

主要评估轴：

- 未见化学体系。
- 未见精确化学式。
- 元素覆盖和拒答/弃权行为。
- 目标带隙区间和材料类别分层。
- 跨论文分组：当前数据没有受治理的 `paper_group_id`，标记为 `not_applicable`，不得虚构分组。
- 跨来源迁移：JARVIS OptB88vdW 与现有未固定方法标签不可直接混用。
- 独立外部泛化：必须使用单独授权、来源隔离并冻结的评测集。

评估指标包括 MAE、RMSE、R²、中位绝对误差、P90 绝对误差、偏置、分层误差、最差材料类别退化、延迟、内存、非有限输出率和 Guard 拒绝率。

## 建议门槛

以下门槛仅作为待批准提案，不能视为已冻结或已通过：

- 主指标 MAE 相对同协议基线改善至少 0.02 eV。
- 化学体系分组 bootstrap 的 95% 区间下界大于 0。
- R² 相对基线下降不超过 0.005。
- 最差材料类别 MAE 退化不超过 0.05 eV。
- 有限预测率 100%，Guard 拒绝行为无回归。
- 相对基线 P95 延迟和峰值内存均不超过 2.0 倍。
- 独立评测的最终接收门槛必须在访问任何独立数据前另行冻结。

## 停止点

WP10.11 的执行状态为 `blocked`、`ablation_executed=false`、`generalization_verified=false`、`candidate_promoted=false`。继续执行前必须完成数据许可与标签审核、明确元素特征处置、建立合法独立评测集、取得必要隔离依赖，并获得明确的训练与消融授权。
