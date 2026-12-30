# WP10.8 BandGap 模型优化审计报告

生成时间：`2026-12-29T18:07:01+00:00`。本阶段只读审计现有 BandGap 数据、模型与候选方案，使用已有测试集做诊断复评；不训练新模型、不改权重、不启动服务、不下载依赖或数据，也不执行 Git 写操作。

## 结论

- 现有模型是成分特征 Random Forest；训练/测试样本数为 `13658` / `3415`，测试诊断指标为 R² `0.6151`、MAE `0.7307 eV`、RMSE `1.0080 eV`，与模型元数据一致：`true`。
- 现有切分不是化学体系隔离切分：测试集有 `1185` / `3415` 条样本所在的化学体系也出现在训练集；另有 `1` 个完全相同的化学式跨集合出现。
- 模型没有晶体结构特征；本地 MP Summary 虽有 `163211` 条结构和 `154373` 条有限带隙，但现有切分的数字 legacy `mpid` 无法与本地 `mp-*` 标识精确关联，公式匹配又有 `3774` 个歧义化学式。
- 数据许可仍为 `review_required`，模型资产许可为 `UNVERIFIED`；本阶段不训练新模型。
- 候选模型矩阵没有执行公平训练比较；XGBoost、LightGBM 与 PyTorch Geometric 依赖未安装，CGCNN/MEGNet 还缺少可靠结构关联。
- 决定：`defer_training_until_data_governance_and_group_split_ready`。`model_improvement_verified=false`、`model_promotion_allowed=false`、`release_ready=false`、`wp10_9_started=false`。

## 数据谱系与许可

| 项目 | 训练集 | 测试集 |
|---|---:|---:|
| 展开样本 | 13658 | 3415 |
| 原始行 | 1366 | 342 |
| 唯一 mpid | 13658 | 3415 |
| 唯一化学式 | 13656 | 3415 |
| 化学体系数 | 10798 | 3172 |
| 带隙范围 (eV) | 0.00–11.73 | 0.00–17.64 |

- Prompt 声明范围与真实标签不一致：训练/测试分别有 `10` / `5` 个目标超出声明的 `[0, 8]`。
- 不支持的模型元素：训练 `116` 条、测试 `26` 条；涉及 `Ac, Np, Pa, Pu`。这些元素会参与元素数/总原子数，却不参与统计量计算，现有特征管线没有显式拒绝。
- 数据来源标签：`data/datasets/bandgap_train.parquet (Materials Project via HF-Mirror)`；Manifest 训练数据为 `vinven7/materials-bandgap-prediction`，但没有固定数据集 revision。
- 本地 train/test 许可记录均为 `review_required`，Materials Project 训练权限为 `pending_review`，模型许可为 `UNVERIFIED`。本轮只读诊断不改变这些状态。

## 训练/测试泄漏与分组评测

| 键 | 共享唯一键 | 测试集受影响行 | 占测试集 |
|---|---:|---:|---:|
| mpid | 0 | 0 | 0.0000 |
| exact_formula | 1 | 1 | 0.0003 |
| reduced_formula | 1 | 1 | 0.0003 |
| chemical_system | 1025 | 1185 | 0.3470 |
| element_set | 1025 | 1185 | 0.3470 |

- 完全重复化学式样例：`CsHg5Cl11` 在训练集为 `2.84 eV`，在测试集为 `2.7 eV`；两个不同旧 `mpid` 不能仅按化学式当成同一材料。
- 训练集有 `2` 组重复化学式，组内最大目标差异 `0.28 eV`；测试集没有重复化学式。
- 已为训练集生成 `5` 折 `chemical_system` 分组方案，折间不共享化学体系；本轮不据此训练，因为数据许可和训练授权未满足。
- 测试集化学体系很稀疏：共 `3172` 个体系，达到最小样本数 `5` 的只有 `1` 个，覆盖 `0.0015` 的测试行；不能据此声称宏观化学体系平均误差。

## 冻结 Random Forest 只读诊断

| 集合/分组 | N | R² | MAE (eV) | RMSE (eV) | Bias (eV) |
|---|---:|---:|---:|---:|---:|
| 训练集（诊断） | 13658 | 0.7429 | 0.5991 | 0.8246 | 0.0020 |
| 已有测试集（诊断） | 3415 | 0.6151 | 0.7307 | 1.0080 | -0.0082 |
| 测试：训练中已出现化学体系 | 1185 | 0.6146 | 0.7461 | 0.9915 | -0.0188 |
| 测试：训练中未出现化学体系 | 2230 | 0.6147 | 0.7225 | 1.0167 | -0.0026 |
| 测试：元素均受支持 | 3389 | 0.6269 | 0.7233 | 0.9920 | -0.0169 |
| 测试：含不支持的 Ac/Np/Pa/Pu | 26 | -1.3786 | 1.6960 | 2.2772 | 1.1193 |

目标区间和材料类别的完整分组指标见 `WP10_8_GROUP_METRICS.jsonl`。模型没有校准的样本级置信区间；这里的分组误差是旧测试集诊断，不是新的独立 Holdout。

## Composition-only 与 Structure-aware

- 现有特征只有 `11` 维元素统计量，没有晶格、原子坐标、配位或图结构信息。
- 本地 MP Summary（版本 `2026.09.28`）有 `163211` 条结构和 `154373` 条有限带隙；但本地索引的 `163211` 个材料 ID 全部为 `mp-*`，现有切分 `17073` 个唯一 mpid 中 `17073` 个为数字 legacy id，精确交集为 `0`。
- 即使允许按化学式做弱匹配，`17070` 个化学式中有 `16964` 个能找到 MP 记录，但 `3774` 个对应多个 MP 材料，最大 `325` 个候选，不能证明是同一种晶型或同一结构。
- JARVIS 已审查的 DFT-3D 数据有 `75993` 条，结构字段完整，OptB88vdW 带隙均有限；但它是独立结构和 OptB88vdW 目标，不能直接与现有来源/泛函未固定的切分拼接，也没有已验证的 legacy `mpid` 映射。
- 因此本轮不训练 CGCNN 或 MEGNet；结构感知训练需要先建立可审计的结构-标签配对数据集，而不是只换模型架构。

## 候选模型可行性

| 候选 | 特征 | 缺失依赖 | 状态 | 阻断原因 |
|---|---|---|---|---|
| `existing_bandgap_random_forest` | composition_only | — | available_frozen_baseline | 无；仅作冻结基线审计 |
| `composition_random_forest_retrain` | composition_only | — | blocked | license_review_required, existing_split_not_chemical_system_group_isolated, training_not_authorized |
| `composition_xgboost` | composition_only | xgboost | blocked | missing_dependency:xgboost, license_review_required, existing_split_not_chemical_system_group_isolated, training_not_authorized |
| `composition_lightgbm` | composition_only | lightgbm | blocked | missing_dependency:lightgbm, license_review_required, existing_split_not_chemical_system_group_isolated, training_not_authorized |
| `crystal_graph_cnn` | structure_aware | torch_geometric | blocked | missing_dependency:torch_geometric, license_review_required, existing_split_not_chemical_system_group_isolated, no_reliable_structure_join, training_not_authorized |
| `crystal_graph_megnet` | structure_aware | torch_geometric | blocked | missing_dependency:torch_geometric, license_review_required, existing_split_not_chemical_system_group_isolated, no_reliable_structure_join, training_not_authorized |

## 是否训练新模型

决定为 `defer_training_until_data_governance_and_group_split_ready`，本轮 `new_model_trained=false`、`candidate_model_comparison_executed=false`。理由：

- `local_train_test_license_review_required`
- `materials_project_training_permission_pending_review`
- `trained_model_license_unverified`
- `existing_test_split_has_chemical_system_overlap`
- `exact_formula_overlap_present`
- `no_reliable_structure_join_for_existing_split`
- `candidate_comparison_dependencies_not_installed`
- `declared_target_range_conflict`
- `unsupported_element_features_present`
- `training_authorization_not_granted`

解除训练门禁至少需要：

- 确认本地 train/test 与 Materials Project/HF-Mirror 的训练和再分发权限，并记录准确的数据集 revision 与目标计算口径。
- 冻结新的数据 Manifest，并按化学体系划分；不得有精确化学式、约化化学式或化学体系重叠，也不得在缺少已验证映射时使用 legacy 数字 mpid。
- 处理目标域冲突：Prompt 声明范围、高于范围的异常记录、同化学式多晶型处理，以及 Ac/Np/Pa/Pu 等不支持元素。
- 若训练结构感知模型，先从有许可的结构来源建立可复核的结构-标签配对表，记录结构哈希和 DFT 泛函语义。
- 取得明确训练授权后，只在批准隔离环境中安装缺失依赖；继续保留现有生产 RF，不得覆盖。
- 晋级前同时检查总体指标、化学体系分组指标、校准与弃权规则，并冻结独立评测协议。

## 边界

- 本报告中的指标只描述现有冻结 RF 在已有切分上的行为，不是新的独立 Holdout，也不证明科学准确率。
- 未修改模型权重、训练/测试 parquet、生产配置、数据库或 MatCurvs Holdout。
- 未安装依赖、未下载数据或模型、未启动服务、未执行 Git 写操作。
- 本阶段不自动进入 WP10.9，不创建正式 Release Manifest，不将 `release_ready` 设为 true。
