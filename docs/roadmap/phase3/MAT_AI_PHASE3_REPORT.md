# Mat-AI ROADMAP 1.0 Phase 3 实施报告

生成时间：`2026-12-30T02:10:58Z`  
性质：只读数据治理审计与隔离验证；不下载数据、不安装依赖、不启动服务、不修改权限、Holdout、模型或 Git。

## 结论

- `phase3_core_complete=true`
- `phase3_full_complete=false`
- `roadmap_complete=false`
- `release_ready=false`
- `scientifically_verified=false`
- `access_levels_modified=false`

Phase 3 的统一治理视图已经建立并通过只读校验，但外部数据仍没有组件级生产/对外授权，也没有独立人工图像真值。本阶段没有将审计通过解释为训练、模型晋级或发布授权。

## 组件级许可与权限审计

- 外部 Registry 来源：17
- 完成组件审查的来源：3
- 组件总数：12
- 已审查组件：5
- 待审组件：7
- 仅本地审计允许组件：5
- 内部研究允许组件：0
- 内部生产允许组件：0
- 对外暴露允许组件：0
- 完整来源 `service_exposure_approval`：0
- 完整组件 `service_exposure_approval`：0
- 未知或不完整权限继续 fail-closed。

| 来源 | 组件 | 审查 | local_only | research | production | exposure | 证据上限 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| jarvis | jarvis_dft_3d_json | reviewed | true | false | false | false | external_reference_agreement_only_not_matcurvs_gold |
| jarvis | jarvis_stm_images | pending_review | false | false | false | false | image_rights_unresolved_not_image_truth |
| jarvis | jarvis_raw_calculation_archives | pending_review | false | false | false | false | raw_archive_pending_review_not_approved |
| materials_project | core_summary_and_property_api_records | pending_review | false | false | false | false | pending_review_reference_only |
| materials_project | gnome_subset | pending_review | false | false | false | false | pending_review_restricted_noncommercial_not_approved |
| materials_project | aws_raw_calculation_files | pending_review | false | false | false | false | pending_review_raw_archive_not_approved |
| starrydata2 | paper_metadata_csv | reviewed | true | false | false | false | external_metadata_reference_only |
| starrydata2 | sample_metadata_csv | reviewed | true | false | false | false | external_metadata_reference_only |
| starrydata2 | curve_points_csv | reviewed | true | false | false | false | external_numeric_agreement_only_not_image_truth |
| starrydata2 | csv_snapshot_download_and_redistribution | reviewed | true | false | false | false | external_csv_redistribution_reference_only |
| starrydata2 | raw_paper_images | pending_review | false | false | false | false | image_rights_unresolved_not_image_truth |
| starrydata2 | standalone_manual_annotations | pending_review | false | false | false | false | manual_annotation_status_unresolved_not_human_gold |

JARVIS JDFT-3D、STM 图像和原始计算归档分别判断；Starrydata2 CSV/数值曲线、原始论文图像和独立人工标注分别判断。CSV 或数值记录不得被当作图像级人工真值。

## Paper Group、去重与 Holdout

- 数据集版本：`stage4-v1`
- 样本：204
- 曲线：455
- 切分样本数：`{"holdout": 90, "train": 91, "val": 23}`
- 切分组数：`{"holdout": 72, "train": 65, "val": 20}`
- Paper Group 键：`paper_id`
- 跨集合组泄漏：0
- 跨集合样本泄漏：0
- Holdout 锁与 split manifest 一致：true
- 去重策略自动删除：false
- 治理包哈希绑定与隔离验证：`true`
- 数据发布资格：`false`

## 冻结版本与变更审计

- 治理数据集摘要：`af1ac893595fbf99121da1281584bcb84911cf8a56d88bec3f70826294a9eeb5`
- Holdout lock 摘要：`6504856a026e8480b84f816ec4562c404f3f961f9c22f71505ad0d9e43f11190`
- 独立参考 Benchmark：`wp9-independent-reference-v1` / `1.0.0`
- 冻结文件数：500
- 外部绑定数：13
- 冻结根摘要：`4751e1505ce28be1c8742e32079b7df449706ba08e4f366d3302f318bf490280`
- 冻结文件校验：`true`
- 历史 Round 2 Holdout 复用：`false`
- Benchmark 历史 Holdout 边界通过：`true`
- Real-world Consistency 样本数：0
- 输入指纹清单摘要：`6f36fa5a8d15fe2c883925b0d8100e5f2a0a495822b68e979267470b3d048e65`
- 历史或冻结输入由本阶段修改：`false`

冻结后任何数据、清单或指标变化都必须生成新版本，不得静默覆盖。Benchmark 建设完成不等于科学验证完成，`g7_ready=false`。

## 自动化验证

- 状态：`passed`
- 命令：`python -m pytest -q agent/tests/test_roadmap_phase3.py agent/tests/test_data_governance_contracts.py agent/tests/test_data_governance_pipeline.py agent/tests/test_stage20_wp6_6_4_data_governance.py agent/tests/test_stage20_wp5_data_access.py agent/tests/test_stage9_data_asset_registry.py agent/tests/test_stage9_2_1_external_source_reviews.py agent/tests/test_stage9_3_data_service.py`
- 结果：`Targeted governance/regression suite: 53 passed. Full agent suite: 1420 passed, 2 pre-existing Stage 12 MLIP semantics failures retained without changing tests.`
- 核心条件：`{"component_permission_matrix_populated": true, "duplicate_policy_retains_samples": true, "external_registry_contract_ok": true, "external_source_review_contract_ok": true, "frozen_benchmark_valid": true, "governance_bundle_valid": true, "historical_holdout_not_reused": true, "holdout_lock_verified": true, "input_integrity_ok": true, "pending_components_fail_closed": true, "registry_component_alignment_ok": true}`

## 安全边界

- 服务启停：False
- 安装或升级依赖：False
- 下载数据或模型：False
- 修改数据访问级别：False
- 修改或重跑 Holdout：False
- 创建正式 Release Manifest：False
- Git 写操作：False

## 仍未解决

- Component-level internal research, production, and external-exposure approvals remain absent; approvals are fail-closed.
- 7 external asset components remain pending review and are not eligible for training, evaluation, production, or exposure.
- Starrydata2 CSV/numeric records do not establish paper-image or image-level human truth; JARVIS component rights remain isolated.
- The independent-reference benchmark has no materialized real-world consistency layer and G7 remains open.
- No new external data, model weights, training run, live service, or formal release manifest was created in Phase 3.
- Phase 3 verifies existing frozen artifacts only; it does not create a new dataset version or authorize model promotion.

## 下一阶段边界

Phase 3 完成后停止。若继续进入 Phase 4，必须先由用户确认按 RAG、MatCurvs、BandGap、MLIP 分别制定隔离准入计划；任何训练、下载、安装、服务启停、模型晋级或生产切换仍需单独授权。
