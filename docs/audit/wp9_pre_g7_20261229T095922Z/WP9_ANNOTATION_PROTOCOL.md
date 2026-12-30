# WP9.1 人工标注与仲裁规范

规范版本：`1.0.0`；真值来源：`human_manual`。

## 1. 标注状态

`accepted`, `rejected`, `request_changes`, `abstain`, `needs_review`

证据不足时必须允许 `abstain`，不得强迫标注者猜出确定值。

## 2. 标注对象

- **figure**：figure_id, bbox_pixels, caption_text, page_index, abstain_reason
- **panel**：panel_id, bbox_pixels, plot_box_pixels, chart_type, readable, abstain_reason
- **curve_count**：count, count_status, visible_but_unreadable_count, abstain_reason
- **curve_instance**：curve_id, source_label, mask_polygon_or_rle, pixel_bbox, occluded_segments, annotation_confidence
- **curve_trajectory**：curve_id, ordered_centerline_points, break_flags, crossing_relationships
- **legend_binding**：curve_id, legend_entry_id, binding_basis, binding_status
- **axis_type**：axis_id, name, scale, orientation, unit
- **tick**：axis_id, pixel_position, ocr_text, numeric_value, tick_status
- **coordinate_calibration**：axis_id, mapping_coefficients_or_points, residual_pixels, calibration_status
- **numeric_recovery**：curve_id, ordered_x_values, ordered_y_values, x_unit, y_unit, coordinate_space, missing_point_flags

## 3. 独立标注与仲裁

- Accepted 记录至少需要 2 名独立标注者。
- 两名标注者不得看到对方结果；不一致时进入第三方仲裁。
- 原始标注和修订历史必须保留，不能静默覆盖。
- 仲裁触发条件：`curve_count_differs`、`curve_identity_or_crossing_topology_differs`、`axis_type_scale_or_calibration_differs`、`panel_readability_differs`、`numeric_recovery_differs_beyond_approved_tolerance`、`either_annotator_requests_changes`

## 4. 禁止事项

- `model_prediction_as_human_ground_truth`
- `pseudo_label_as_human_ground_truth`
- `single_annotator_accepted_as_holdout_truth`
- `silent_correction_of_original_annotation`
- `cross_split_paper_leakage`
