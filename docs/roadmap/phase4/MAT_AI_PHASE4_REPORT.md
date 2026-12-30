# MAT-AI ROADMAP 1.0 Phase 4：模型独立准入报告

生成时间：`2026-12-30T02:44:54Z`

## 结论

- Phase 4 审计核心完成：`true`。
- Phase 4 全量模型准入完成：`false`。
- 原因：四类模型均尚未同时通过数据、科学、许可、候选和生产门禁。
- 发布就绪：`false`；生产晋级：`false`。
- 整个 ROADMAP 1.0 未完成：`roadmap_complete=false`。

本阶段复用既有 `ModelRegistry` 和 `model_admission` 契约，没有创建第二套模型 Registry 或 Store。运行验证、权重存在、依赖可用、科学有效、候选接受和生产批准始终分层记录。

## 四类模型独立准入总表

| 模型族 | 当前状态 | 资产数 | 数据 | 运行 | 依赖 | 科学 | 许可 | 候选 | 生产 |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| RAG | runtime_binding_verified | 2 | 阻断 | 通过 | 通过 | 阻断 | 阻断 | 阻断 | 阻断 |
| MatCurvs | runtime_binding_verified | 6 | 阻断 | 通过 | 通过 | 阻断 | 阻断 | 阻断 | 阻断 |
| BandGap | runtime_binding_verified | 2 | 阻断 | 通过 | 通过 | 阻断 | 阻断 | 阻断 | 阻断 |
| MLIP | not_registered | 1 | 阻断 | 阻断 | 阻断 | 阻断 | 阻断 | 阻断 | 阻断 |

## 分族事实

- **RAG**：`runtime_binding_verified`；资产 2 个；阻断原因：`data:human_relevance_gold_missing, data:relevance_status:pending_human_review, scientific:scientific_validation_not_complete, scientific:human_relevance_gold_missing, scientific:controlled_reference_is_not_human_gold_accuracy, license:explicit_release_license_approval_missing, candidate:candidate_retrieval_gate_failed, candidate:offline_candidate_not_accepted`。
- **MatCurvs**：`runtime_binding_verified`；资产 6 个；阻断原因：`data:formal_human_gold_not_materialized, data:independent_real_world_image_truth_missing, data:one_shot_round2_holdout_already_consumed, data:new_independent_holdout_missing, scientific:scientific_validation_not_complete, scientific:g7_not_ready, scientific:formal_human_gold_missing, license:model_weight_license_not_approved`。
- **BandGap**：`runtime_binding_verified`；资产 2 个；阻断原因：`data:training_license_review_required, data:pending_label_review, data:element_feature_training_disposition_missing, data:independent_evaluation_split_missing, data:verified_structure_pairing_count_zero, data:candidate_runtime_dependencies_missing, data:explicit_training_and_ablation_authorization_missing, scientific:historical_rf_metrics_are_not_independent_generalization`。
- **MLIP**：`not_registered`；资产 1 个；阻断原因：`registration:manifest_not_registered, weight_integrity:manifest_not_registered, weight_integrity:upstream_source_and_revision_not_verified, weight_integrity:file_digest_does_not_establish_registered_model_integrity, runtime:manifest_not_registered, runtime:model_not_loaded, runtime:inference_not_executed, dependency:mace_torch_dependency_missing`。

### RAG

- 隔离审计索引门禁：`true`。
- 真实模型运行和权重哈希有历史实测证据，但当前没有人工 Relevance Gold；候选未接受。
- Controlled Reference 结果不得标记为人工检索准确率。

### MatCurvs

- 六项运行资产有实际推理证据，但独立图像级人工真值与正式科学评测仍缺失。
- 一次性 Round 2 Holdout 已执行且候选未通过 MAE 增幅门禁，决定保持基线，不得重跑。

### BandGap

- 历史 RF 可运行且历史指标可复现，但旧测试集存在化学体系重叠，不能作为独立泛化证明。
- 当前 `training_authorized=false`、`accepted_candidate_count=0`；结构配对 verified 数量为 0。

### MLIP

- `mace-mp-0b3-medium.model` 文件存在，但未登记、未加载、未推理，缺少 MACE 依赖、来源/许可和隔离运行授权。
- 文件 SHA-256 与历史审计记录一致不等于运行或科学验证通过。

## 权重指纹核验

本轮实际执行权重哈希核验：`true`。

- Phase 4 模型资产：11（已登记 10，未登记观测 1）。
- 通过文件摘要核验的已登记资产：10。
- 核验范围：RAG 主权重 `model.safetensors`、MatCurvs 已登记 checkpoint、BandGap RF 与 metadata；MLIP 仅比对历史审计摘要，不视为已登记资产完整性通过。

| 资产 | Manifest 登记 | 完整性门禁 | 本轮观测 SHA-256 | 期望 SHA-256 |
| --- | --- | --- | --- | --- |
| `rag-qwen3-embedding-0-6b` | yes | verified | `0437e45c94563b09…` | `0437e45c94563b09…` |
| `rag-bge-reranker-v2-m3` | yes | verified | `d9e3e081faff1eef…` | `d9e3e081faff1eef…` |
| `matcurvs-axis-yolo` | yes | verified | `cfec499d888fdf28…` | `cfec499d888fdf28…` |
| `matcurvs-legend-yolo` | yes | verified | `9e1bbdfcabeff45a…` | `9e1bbdfcabeff45a…` |
| `project-foreground-hybrid` | yes | verified | `747ce0d456024216…` | `747ce0d456024216…` |
| `project-instance-router` | yes | verified | `0bef8266b1f45b33…` | `0bef8266b1f45b33…` |
| `evidence-fusion-ranker-v3` | yes | verified | `d0e8a70483e4460b…` | `d0e8a70483e4460b…` |
| `curve-connection-scorer-v1` | yes | verified | `10b466793fab6aed…` | `10b466793fab6aed…` |
| `band-gap-rf-model` | yes | verified | `f00bc69ca7f26104…` | `f00bc69ca7f26104…` |
| `band-gap-rf-metadata` | yes | verified | `fe6f824454d8ab33…` | `fe6f824454d8ab33…` |
| `mlip-mace-mp-0b3-medium` | no | blocked | `2f2be696351ac9e9…` | `2f2be696351ac9e9…` |

哈希核验只证明当前文件与绑定摘要一致，不证明模型运行、科学正确或生产获准。

## 未关闭门禁

- `rag` / `data`：human_relevance_gold_missing, relevance_status:pending_human_review
- `rag` / `scientific`：scientific_validation_not_complete, human_relevance_gold_missing, controlled_reference_is_not_human_gold_accuracy
- `rag` / `license`：explicit_release_license_approval_missing
- `rag` / `candidate`：candidate_retrieval_gate_failed, offline_candidate_not_accepted, baseline_retained
- `rag` / `production`：production_promotion_not_allowed, production_approval_missing
- `matcurvs` / `data`：formal_human_gold_not_materialized, independent_real_world_image_truth_missing, one_shot_round2_holdout_already_consumed, new_independent_holdout_missing
- `matcurvs` / `scientific`：scientific_validation_not_complete, g7_not_ready, formal_human_gold_missing
- `matcurvs` / `license`：model_weight_license_not_approved
- `matcurvs` / `candidate`：formal_holdout_gate_failed, mean_abs_error_reduction_below_0.02, baseline_retained
- `matcurvs` / `production`：candidate_not_accepted, production_approval_missing, production_default_unchanged
- `bandgap` / `data`：training_license_review_required, pending_label_review, element_feature_training_disposition_missing, independent_evaluation_split_missing, verified_structure_pairing_count_zero, candidate_runtime_dependencies_missing
- `bandgap` / `scientific`：historical_rf_metrics_are_not_independent_generalization, independent_evaluation_split_missing, generalization_not_verified, scientific_validation_complete_false
- `bandgap` / `license`：training_license_not_approved, model_asset_license_unverified
- `bandgap` / `training_authorization`：explicit_training_authorization_missing
- `bandgap` / `candidate`：accepted_candidate_count_zero, decision_retain_baseline, candidate_promoted_false
- `bandgap` / `production`：candidate_not_accepted, production_approval_missing
- `mlip` / `registration`：manifest_not_registered
- `mlip` / `weight_integrity`：manifest_not_registered, upstream_source_and_revision_not_verified, file_digest_does_not_establish_registered_model_integrity
- `mlip` / `runtime`：manifest_not_registered, model_not_loaded, inference_not_executed
- `mlip` / `dependency`：mace_torch_dependency_missing, isolated_runtime_authorization_pending
- `mlip` / `data`：scientific_verification_not_completed, energy_forces_stress_and_finite_difference_reference_missing
- `mlip` / `scientific`：scientific_verified_false, energy_forces_stress_and_finite_difference_not_verified, upstream_source_and_revision_pending
- `mlip` / `license`：license_evidence_pending
- `mlip` / `candidate`：not_registered_in_model_assets_manifest, mace_torch_dependency_missing, upstream_source_and_revision_pending, license_evidence_pending, isolated_runtime_authorization_pending
- `mlip` / `production`：production_not_enabled, production_approval_missing

## 自动化验证

- 状态：`passed_with_known_preexisting_failures`。
- 命令：`python -m pytest -q agent/tests/test_roadmap_phase4.py ... (targeted 117-test model-admission regression suite); python -m pytest -q agent/tests (full suite)`。
- 结果：`Targeted/regression suite: 117 passed. Full agent suite: 1432 passed, 2 pre-existing Stage 12 MLIP semantic failures retained without changing expectations. compileall, Phase0-Phase4 --check, release_security_check, secret scan and git diff --check passed.`。
- 核心条件：`{"dependency_verified_for_rag_matcurvs_bandgap_only": true, "four_model_families_present": true, "input_evidence_loaded_without_errors": true, "input_files_unchanged_during_build": true, "no_family_passes_data_scientific_candidate_or_production_gates": true, "no_family_promotion_allowed": true, "no_second_model_registry_created": true, "one_unregistered_mlip_asset_accounted_without_registration": true, "registered_asset_weight_hashes_verified_for_this_audit": true, "runtime_verified_for_rag_matcurvs_bandgap_only": true, "ten_registered_family_assets_accounted": true, "unified_model_registry_reused": true}`。

## 安全边界

- 启停服务：False。
- 安装或升级依赖：False。
- 下载数据或模型：False。
- 训练或调参：False。
- 修改模型权重或 Manifest：False。
- 修改生产配置、数据库或服务：False。
- 操作 MatCurvs Holdout：False。
- 创建正式 Release Manifest：False。
- Git 写操作：False。
- 进入 Phase 5 或生产部署：False。

## 下一阶段边界

Phase 4 完成后停止。四类模型均未获得生产晋级；不得自动进入 Phase 5、WP11、正式 Release Manifest、服务启停或生产部署。后续若需补人工 Relevance Gold、MatCurvs 独立图像级真值、BandGap 许可/标签审核/独立评测、MLIP 依赖与隔离运行授权，必须分别申请授权并保留原始证据。
