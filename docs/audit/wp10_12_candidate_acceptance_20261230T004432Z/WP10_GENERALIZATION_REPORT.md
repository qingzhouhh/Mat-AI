# WP10 泛化审计报告

生成时间：`2026-12-30T00:44:32+00:00`

## 结论

- 计划状态：`prepared_not_authorized`。
- 泛化验证：`False`。
- 没有候选完成独立评测或跨论文验证，不能声明任何候选泛化通过。

## 评估轴

| 轴 | 状态 | 证据等级/限制 |
| --- | --- | --- |
| `G1_unseen_chemical_systems` | `blocked` | `internal_development_only_not_holdout` |
| `G2_unseen_formula_groups` | `blocked` | `internal_development_only_not_holdout` |
| `G3_element_and_composition_coverage` | `blocked` | `governance_and_abstention_only` |
| `G4_target_and_material_category_strata` | `blocked` | `diagnostic_after_label_contract_closure` |
| `G5_cross_paper_generalization` | `not_applicable` | `not_applicable_do_not_fabricate_group_ids` |
| `G6_cross_source_method_transfer` | `blocked` | `blocked_no_direct_label_mixing` |
| `G7_independent_external_generalization` | `blocked` | `required_for_candidate_acceptance` |

## 独立评测与外部方法

- 当前没有授权的独立 BandGap 评测集，内部 70/15/15 切分不能称为 Holdout。
- 当前数据没有受治理的 `paper_group_id`，跨论文泛化保持阻断，不虚构分组。
- JARVIS OptB88vdW 与现有标签方法不一致，保持独立数据域，不直接混入标签或评测。
- 旧测试集只可作为历史诊断，不用于调参、候选选择或 G9 晋级。
