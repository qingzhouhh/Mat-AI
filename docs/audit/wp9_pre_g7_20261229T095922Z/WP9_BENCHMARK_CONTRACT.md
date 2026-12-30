# WP9.3–WP9.5 科学指标契约

契约版本：`1.0.0`；阈值状态：`proposed_pending_g7`。

## MatCurvs 指标

- **panel_detection**：`precision`, `recall`, `f1`, `iou`
- **curve_count**：`exact_k_rate`, `mean_abs_error`, `overcount_rate`, `undercount_rate`
- **curve_instance**：`instance_precision`, `instance_recall`, `instance_f1`, `matched_iou`, `false_merge_rate`, `false_split_rate`
- **curve_tracking**：`lr_at_0_5`, `mean_matched_iou`, `continuity`, `break_rate`
- **axis_calibration**：`axis_detection_f1`, `tick_f1`, `calibration_success_rate`, `coordinate_mae`, `coordinate_rmse`
- **legend_binding**：`binding_accuracy`, `unsupported_binding_rate`, `abstention_rate`, `human_review_rate`
- **numeric_recovery**：`pointwise_mae`, `normalized_coordinate_error`, `p95_error`, `missing_point_rate`

## 其他材料工具

- **structure**：`formula_parse_accuracy`, `crystal_parse_success_rate`, `composition_constraint_accuracy`, `lattice_coordinate_consistency`
- **materials_property**：`numerical_error`, `unit_accuracy`, `source_consistency`, `method_consistency`, `out_of_domain_detection`
- **eis_gcd**：`feature_point_error`, `metric_relative_error`, `unit_and_boundary_accuracy`, `human_reference_agreement`
- **literature_rag**：`evidence_recall`, `retrieval_precision`, `citation_accuracy`, `unsupported_claim_rate`, `contradiction_detection`
- **llm_vlm_extraction**：`entity_accuracy`, `experimental_condition_accuracy`, `numeric_unit_accuracy`, `factual_answer_accuracy`, `citation_accuracy`, `uncertainty_expression_quality`, `abstention_accuracy`

## 统一聚合规则

- `missing_data_is_null_not_zero = true`
- `report_macro_and_micro_where_defined = true`
- `do_not_mix_split_roles = true`
- `do_not_mix_oracle_k_and_auto_k = true`
- `do_not_mix_pixel_and_physical_coordinates = true`
- `do_not_report_model_self_confidence_as_accuracy = true`

所有阈值仍标记为 `proposed_pending_g7`。在 G7 人工确认前，不启动正式评测。
