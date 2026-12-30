# Legend Binding 真实论文标注与人工复核计划

本计划只定义后续数据治理规则，不创建标签、不训练模型，也不改变现有数据拆分。

## 当前事实

- 治理数据 `stage4-v1` 共 204 个样本，legend 标签数为 0。
- 冻结 WP9 合成集可以验证框内颜色/线型证据和弃权逻辑，但不能替代真实论文人工真值。
- 本轮即使产出合成域候选关联，也一律保留 `needs_review`，不输出材料相、元素或样品身份结论。

## 标注对象与字段

每条记录至少包含：`annotation_id`、`sample_id`、`paper_group_id`、`source_image_sha256`、`legend_entry_id`、`curve_id`、`panel_id`、`legend_box_pixels`、`swatch_box_pixels`、`curve_instance_mask_sha256`、`binding_status`、`binding_basis`、`evidence_types`、`abstain_reason`、`annotator_id` 和 `annotated_at`。

颜色只能作为证据之一。要把记录标为 `accepted`，至少还需要图例文字、线型、标记符、明确 panel 对应关系或人工目视复核中的一种非颜色证据。只有颜色相似的记录最多标记为 `needs_review`。

## 双人标注与隔离

- 两名标注员独立完成同一批图例条目，不得互相查看结果。
- 两人不一致时由第三方仲裁，保留原始记录和修订链。
- 按 `paper_group_id` 隔离 Train、Validation 与 Holdout，防止同一论文的近似图跨集合泄漏。
- Holdout 在完成标注、复核、去重和权限记录后锁定；锁定后只允许一次受控评估。
- 每条记录必须绑定论文、PDF、页、Figure、Panel 和图像 SHA-256，并具有可核验的图片使用权限。

## 进入准确率评估的条件

只有同时满足双人标注、冲突仲裁、paper-group 隔离、Holdout 锁定、图片授权和哈希绑定后，才可以计算真实论文上的 `binding_accuracy`、`unsupported_binding_rate`、`abstention_rate` 和 `human_review_rate`。任何模型候选、伪标签或合成映射都不能填入人工真值字段。
