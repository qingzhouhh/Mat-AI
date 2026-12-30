# WP10 消融审计报告

生成时间：`2026-12-30T00:44:32+00:00`

## 结论

- 消融计划状态：`prepared_not_authorized`。
- 实际执行：`False`。
- 单变量消融、组合实验及候选比较均未执行，因此没有任何可用于 G9 验收的候选指标。

## 单变量消融

| ID | 变量 | 状态 | 主要阻断 |
| --- | --- | --- | --- |
| `A1_element_eligibility_mask` | governed element eligibility and missing-feature disposition | `blocked` | `wp10_9_b04_unsupported_element_rows`, `wp10_9_b05_noble_gas_silent_en_default` |
| `A2_rf_max_depth` | RandomForestRegressor.max_depth | `blocked` | `wp10_9_b11_training_authorization_missing` |
| `A3_rf_estimators` | RandomForestRegressor.n_estimators | `blocked` | `wp10_9_b11_training_authorization_missing` |
| `A4_target_domain_contract` | label target-domain disposition | `blocked` | `wp10_9_b02_prompt_target_domain_conflict`, `wp10_9_b03_duplicate_formula_target_conflict` |
| `A5_feature_mode` | composition-only versus structure-aware input | `blocked` | `wp10_9_b06_legacy_structure_id_mismatch`, `wp10_9_b07_formula_only_ambiguity`, `wp10_11_missing_candidate_dependencies` |

## 组合实验

组合实验只在单变量消融完成并获得授权后允许；当前全部保持 `not_run`。

- `M1_governed_rf_candidate`：`not_run`，组件 A1_element_eligibility_mask, A4_target_domain_contract。
- `M2_governed_boosted_tree`：`not_run`，组件 A1_element_eligibility_mask, A4_target_domain_contract, model_family_comparison。

## 禁止解释

- 不得将预注册计划写成已完成的消融结果。
- 不得以旧测试集冒充候选选择集或独立验收集。
- 不得事后降低门槛来补偿缺失证据。
