# WP10.9.5 BandGap Training Readiness Audit

生成时间：`2026-12-29T19:23:40+00:00`。

## 最终判断

- `training_readiness_state = training_blocked`
- `structure_model_state = structure_model_blocked`
- 不允许自动进入下一阶段模型实验；本审计不是训练授权。

## 关键回答

1. RF 是否仍可作为历史基线：是。冻结权重与数据复现出 R² `0.6151`、MAE `0.7307 eV`，但只能作为有泄漏的历史诊断基线。
2. 成分模型是否可训练：否。许可未批、15 个标签越界、142 条不支持元素行、3 条缺失电负性稀有气体行、无独立测试集、无训练授权。
3. 结构模型是否可训练：否。verified structure pairing 为 0，legacy mpid 与 `mp-*` 无精确交集，不能仅凭化学式配对。
4. 数据许可是否明确：否，仍为 review_required / pending_review / UNVERIFIED。
5. 化学体系切分是否可靠：内部 70/15/15 与 5 折 CV 重叠为 0，可作为内部设计；但小体系多，不是独立 Holdout。
6. 结构配对是否可信：否；多结构歧义化学式 `3774` 个，verified 配对 `0` 个。
7. 需要人工审核：许可与训练授权、全部越界/冲突标签、元素缺失策略、结构身份映射、独立评测集。
8. 是否允许进入下一阶段模型实验：否。先关闭阻断项，再单独申请训练授权。

## 门禁

| Gate | 状态 | 说明 |
|---|---|---|
| `data_license_explicitly_approved` | `requires_human_review` | 本地 BandGap train/test 许可均为 review_required，Materials Project 训练权限仍为 pending_review，模型资产许可为 UNVERIFIED。 |
| `label_domain_matches_prompt_contract` | `failed` | Prompt 声明 [0, 8] eV，但已有 15 个标签超过 8 eV；原文件不被裁剪或删除。 |
| `label_anomalies_have_human_disposition` | `requires_human_review` | 审核队列包含 19 条 needs_review 记录，包含越界标签和 4 条同化学式目标冲突记录。 |
| `element_support_contract_is_explicit` | `passed` | 已建立 118 元素支持 Schema，并显式区分 supported、unsupported、missing、not_applicable；治理模式对缺失电负性 fail-closed。 |
| `historical_training_rows_all_fit_governed_feature_contract` | `failed` | 现有数据有 142 条含不支持元素、3 条含缺失电负性的 He/Ne/Ar；旧特征会静默忽略不支持元素并对 He/Ne/Ar 电负性使用 2.0 代替。全部稀有气体行（含 Kr/Xe）共 69 条，均保留在审计范围内。 |
| `chemical_system_group_split_is_reproducible` | `passed` | 仅使用现有训练集生成 70/15/15 分组切分和 5 折分组 CV；化学体系、精确化学式和 legacy mpid 跨槽重叠均为 0。 |
| `independent_evaluation_split_exists` | `blocked` | 旧测试集与训练集共享 1025 个化学体系，且有 1185 条历史测试样本落在训练已出现体系中；它不能改名为 Holdout，本阶段也没有访问或创建新的外部独立测试集。 |
| `structure_label_pairing_is_verified` | `blocked` | legacy 数字 mpid 与本地 mp-* 精确交集为 0，公式弱匹配有 3774 个多结构歧义化学式，verified_structure_match 数量为 0。 |
| `jarvis_labels_are_calculation_compatible` | `blocked` | JARVIS 有 75993 条 OptB88vdW 记录，现有标签计算方法未记录；只能独立记录，不能直接并入。 |
| `training_data_provenance_and_method_are_fixed` | `failed` | 训练数据 revision 未固定，原切分生成过程未记录，标签生成函数和计算泛函未记录。 |
| `explicit_model_training_authorization_exists` | `blocked` | 当前任务明确禁止训练和修改模型；尚无覆盖新训练实验的独立授权。 |

## 阻断项

| Blocker | 状态 | 严重度 | 关闭条件 |
|---|---|---|---|
| `wp10_9_b01_data_license_review` | `requires_human_review` | `critical` | 数据所有者给出明确、带证据和适用范围的许可结论。 |
| `wp10_9_b02_prompt_target_domain_conflict` | `requires_human_review` | `high` | 审核全部越界标签并冻结一致的 Prompt/标签契约；不得静默裁剪。 |
| `wp10_9_b03_duplicate_formula_target_conflict` | `requires_human_review` | `medium` | 决定如何保留多晶型差异或记录为独立样本，禁止无证据去重。 |
| `wp10_9_b04_unsupported_element_rows` | `open` | `high` | 所有训练行均被支持或显式拒绝，并形成可复现的 eligibility mask。 |
| `wp10_9_b05_noble_gas_silent_en_default` | `open` | `high` | 移除静默默认值，采用显式缺失指示、弃权或经授权的替代规范并完成测试。 |
| `wp10_9_b06_legacy_structure_id_mismatch` | `blocked` | `critical` | 逐条完成唯一、可追溯、哈希绑定的结构-标签配对。 |
| `wp10_9_b07_formula_only_ambiguity` | `blocked` | `high` | 歧义化学式全部通过可信 ID 或结构级证据消歧，否则保持未配对。 |
| `wp10_9_b08_calculation_method_mismatch` | `blocked` | `critical` | 固定兼容的目标计算方法或分别建立互不混合的 Benchmark。 |
| `wp10_9_b09_no_independent_holdout` | `blocked` | `critical` | 冻结新的独立评测 Manifest 和访问控制；旧测试集只能保留为历史诊断。 |
| `wp10_9_b10_unfixed_provenance_revision` | `open` | `high` | 从原始来源到当前 parquet 的完整可复核链条及版本号被固定。 |
| `wp10_9_b11_training_authorization_missing` | `blocked` | `critical` | 所有数据门禁关闭后，由授权人单独批准训练实验。 |

## 最终边界

- 未训练或微调模型，未修改 RF 权重、生产服务、配置、数据库或 Holdout。
- 未下载数据或依赖，未启停服务，未执行 Git 写操作，未创建正式 Release Manifest。
- `wp10_9_audit_complete=true` 仅表示审计完成，不表示训练门禁已通过。
