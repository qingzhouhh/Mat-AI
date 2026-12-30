# WP9.2 独立 Gold Dataset 规范

- 当前状态：`blocked_not_materialized`
- `materialized = false`
- 该文件定义未来数据集的准入规则；当前没有创建样本、标注或伪造 Gold 数据。

## 1. 逻辑目录

- `manifest` → `manifest.json`
- `source_registry` → `source_registry.json`
- `images` → `images/`
- `annotations` → `annotations/`
- `reviews` → `reviews/`
- `evidence` → `evidence/`
- `splits` → `splits/`
- `reports` → `reports/`

## 2. 独立性与真值要求

- 每张图片必须有来源、DOI/Paper ID、PDF/图片 SHA-256 和可追溯的图片使用权证据。
- 论文组必须同时与 MatCurvs 既有 Train/Validation/Holdout 和 Round 2 隔离。
- 只接受 `human_manual` 人工真值；伪标签、模型预测和 Starrydata2 数值曲线不能替代图像级真值。
- 至少两名独立人工标注，存在争议时由第三方仲裁。

## 3. 划分与封存

- 按 `paper_doi_or_paper_id` 分组。
- 建议比例：`{"holdout": 0.25, "train": 0.6, "val": 0.15}`。
- 划分一旦冻结不得修改；Holdout 在正式评测前封存，且不得用于调参。

## 4. 当前阻断

- no authorized paper-image source registry with per-record rights evidence
- no completed independent double-human annotation and arbitration
- no sealed holdout custodian approval
- G7 metrics, thresholds and formal evaluation authorization have not been approved

## 5. 物化前置条件

- `authorized_source_image_rights`
- `approved_source_registry`
- `human_annotation_resourcing`
- `two_person_annotation_and_arbitration`
- `sealed_holdout_custodian`
- `approved_metrics_and_thresholds_at_g7`
- `separate_execution_authorization`
