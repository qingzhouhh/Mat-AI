# Stage 20 WP6.6.4：数据授权与科研证据边界审计

生成时间：`2026-12-29T05:31:32+00:00`

## 结论

- 三个外部来源均复用现有 External Dataset Registry 和 WP5 访问矩阵，没有新建第二套登记体系。
- Materials Project、JARVIS、Starrydata2 的生产访问和外部暴露均未获授权，继续 fail-closed。
- 46 个本地 raw 文件已完成存在性、大小和 SHA-256 核对；46/46 与 Stage 9.2.3 目录一致。
- MatCurvs L1 的 204 条样本、204 条人工标注、划分布局和锁定 Holdout 已核对；Holdout 未解锁、未执行。
- MatCurvs L2 在现有治理目录中不存在，报告标记为 `not_built`，未构造替代记录。
- 独立授权的人工真值 Holdout 仍缺失；本阶段只形成建设方案，没有生成或运行新 Holdout。
- `release_ready=false`；WP6.6.4 审计完成不等于数据生产授权或正式发布通过。

## 外部数据源

| 数据源 | 官方入口 | 审查状态 | 下载/训练/评估/商用/再分发 | 生产访问 |
|---|---|---|---|---|
| Materials Project | https://api.materialsproject.org/ | pending_review | download=allowed_with_conditions; training=pending_review; evaluation=pending_review; commercial=pending_review; redistribution=pending_review | blocked |
| JARVIS-DFT 3D | https://github.com/usnistgov/jarvis | reviewed | download=allowed_with_conditions; training=allowed_with_conditions; evaluation=allowed_with_conditions; commercial=allowed_with_conditions; redistribution=allowed_with_conditions | blocked |
| Starrydata2 | https://github.com/starrydata/starrydata_datasets | partially_reviewed | download=allowed_with_conditions; training=allowed_with_conditions; evaluation=allowed_with_conditions; commercial=allowed_with_conditions; redistribution=allowed_with_conditions | blocked |

## 本地数据核对

- raw 文件：46 / 46 个，总大小 9,455,285,065 bytes。
- SHA-256 核对：46 个，缺失 0，大小不符 0，哈希不符 0。
- Materials Project summary：163211 条，唯一 `material_id` 163211；JARVIS-DFT 3D：75993 条；Starrydata2 BatteryMaterials staging：curves 32594、papers 1690、samples 14089。

## MatCurvs L1 治理事实

- dataset version：`stage4-v1`；license status：`{'access_controlled': 204}`。
- 样本 204，曲线 455，论文 157，label_origin=`{'human_manual': 204}`。
- 划分样本数：`{'holdout': 90, 'train': 91, 'val': 23}`；分组数：`{'holdout': 72, 'train': 65, 'val': 20}`；group key=`paper_id`。
- `holdout_locked=True`，`publication_eligible=False`；现有 Holdout 未解锁、未运行。
- 精确重复组 0，近重复组 1；策略为 `retain_and_review`。

## 权限与生产审批

- 权限矩阵主体数：5；已批准生产来源数：0；外部暴露允许数：0。
- `service_exposure_allowed=true` 等布尔值不能替代包含审批人、时间、范围和证据编号的审批对象。
- 三个外部来源及 MatCurvs L1 的 internal_production 与 external_exposure 均为 blocked。

## 关键科研边界

- `computed_vs_experimental`：Materials Project and JARVIS computed values remain distinct from Starrydata2 experimental values; source, method and conditions must be preserved.
- `numeric_curves_are_not_image_ground_truth`：Starrydata2 CSV points do not establish pixel-level image ground truth, masks, trajectory labels or axis-crop annotations.
- `pseudo_labels_are_not_human_ground_truth`：Rule-generated or model-generated labels cannot be reported as human_manual ground truth.
- `image_rights_are_separate`：Dataset CSV license conclusions do not extend automatically to original paper images or standalone annotations.
- `audit_is_not_authorization`：A license review or local audit result does not constitute training approval, production approval or external exposure approval.

## 独立人工真值 Holdout 方案状态

- 状态：`design_only_not_materialized`；方案完整：`True`。
- 已覆盖合法来源与图像授权、PDF/页面/Panel 映射、坐标轴与单位、双人标注与仲裁、去重、paper-group 隔离、锁定与访问控制、未来验收条件和停止条件。
- 仍不具备立即建设条件：缺少逐篇图像授权、标注资源审批、Holdout custodian 和单独执行授权。
- Starrydata2 数值曲线不当作图像级人工真值；伪标签不当作 `human_manual`。

## 科学验证缺口

- `independent_human_holdout_missing`（open）：Independent image-level scientific validation cannot be claimed.
- `existing_l1_holdout_not_independent_external_validation`（open）：The existing locked Holdout cannot close the independent-holdout release blocker.
- `numeric_curves_not_image_ground_truth`（codified_boundary）：Starrydata2 cannot substitute for image-level MatCurvs ground truth.
- `computed_vs_experimental_not_interchangeable`（codified_boundary）：Cross-source comparisons require method, structure, unit and experimental-condition alignment.
- `model_inference_not_scientific_accuracy`（open）：Successful model load and output contracts do not prove scientific accuracy.
- `unit_and_duplicate_quality_pending`（pending_review）：Affected fields and samples require explicit unit resolution or review before downstream quantitative use.

## 阻断项结论

- `WP6_5-BLK-005`：项目模型与训练数据谱系仍缺少再分发授权，保持 `requires_authorization`。
- `WP6_5-BLK-014`：独立授权人工真值 Holdout 仍缺失，保持 `external_dependency`。
- `WP6_5-BLK-017`：三个数据源生产授权仍缺失，保持 `requires_authorization`。
- `WP6_5-BLK-018`：第三方 NOTICE/署名包尚未形成，保持 `blocked`。

## 验收与边界

- 验收状态：`audit_complete_with_external_blockers`，`ok=True`。
- 未执行下载、训练、权限升级、Holdout 修改或执行、正式 Release Manifest 创建、Git 提交。
- 报告和 JSON 制品 SHA-256 见 `wp6_6_4_acceptance.json`；本报告未覆盖历史验收文件。

## 交付物

| 文件 | SHA-256 |
|---|---|
| `docs/release/stage20/WP6_6_4_DATA_GOVERNANCE_REPORT.md` | `not embedded (self digest is in acceptance)` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_4_data_rights_audit.json` | `f4e7a1a777934f064dcfe813e24535759a0068da0a034915e3cc3dad25ca9def` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_4_human_gt_holdout_plan.json` | `a6423621757f0b25881d5ab56ab405b1afe09c5446701e9b382b774658aefa08` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_4_permission_matrix.json` | `e33b1d5afb9e879d59f367868e745a931c1640711dc351f25c726687cf6d8ef0` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_4_production_exposure_approvals.json` | `f2f0853a1c9faec36b00e439a54fc0b402243f7461985a57e5b67a48bddb3424` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_4_scientific_validation_gap.json` | `8b87f76c0f78074f07015a9be5b28928b3e5368c635ffbe71afddd11be5e69b2` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_4_source_inventory.json` | `3ddf2073492725661847ddd8d05236e6b083e4bcb6b041b746d715f725e71537` |
