# WP10.0 优化优先级

生成时间：`2026-12-29T11:06:13+00:00`  
这些优先级来自本轮读取的历史证据，不来自提前训练后的反向解释。

## 总表

| 优先级 | 事项 | 决定 | 建议动作 |
| --- | --- | --- | --- |
| P0 | baseline_and_reproducibility_freeze | freeze_effective_baseline_before_any_training | In WP10.1, freeze source revision, effective command/config, dataset digest, checkpoint SHA-256, inference/post-processing settings, seed, and environment. Do not treat the 71 legacy directories as equally reproducible. |
| P1 | curve_tracking_false_merge | optimize_guard_metric_before_promotion | Improve same-curve versus different-curve decision separation, especially hard pairs near intersections and dense clusters; retain the existing false-merge guard. Select only on Train/Validation or a newly authorized reference split. |
| P1 | governed_labels_for_missing_tasks | acquire_data_before_model_work | Build governed annotations for Evidence Fusion, Legend Binding, and OCR, with sample/image/annotation hashes and paper-group isolation. Keep deterministic fallbacks until labels and review are complete. |
| P1 | bandgap_governance_before_optimization | verify_license_and_independent_split_first | Resolve source/license and create an independent, versioned evaluation split or external reference before optimizing the model. Then assess composition features, structural descriptors, calibration, and domain coverage separately. |
| P2 | foreground_precision_and_hard_subsets | candidate_search_after_baseline_freeze | Target the precision/recall trade-off and crossing/long-curve guards. Use controlled synthetic additions only with a fixed scenario sampler and source weighting, while checking thin-line recall and background false positives. |
| P2 | embedding_centerline_crossing_regression | defer_until_foreground_and_lineage_baseline | Improve pixel embedding separation at overlaps and crossing regions, and validate centerline output with an independent loader/evaluation contract before changing the production router. |
| P2 | axis_tick_and_coordinate_coverage | build_independent_diagnostic_set_first | Expand reviewed tick annotations and evaluate axis geometry, tick detection, and mapping separately on a fresh non-tuning split. |
| P3 | curve_count_regression_candidate | keep_deterministic_baseline | Keep the deterministic baseline. Only revisit Ridge/Auto-K after adding features that separate dense panels, and optimize exact-K and calibration rather than within-1 alone. |
| P4 | mlip | blocked_not_in_current_wp10_delivery | Keep the interface fail-closed. Revisit only after dependency, manifest, source/license, and isolated validation authorization are supplied. |

## 逐项依据

### P0 — baseline_and_reproducibility_freeze

  - 71 legacy run directories, 12 with run_manifest.json
  - 10 training-config/documentation findings
  - 2 project model primary paths require fallback resolution

- 建议：In WP10.1, freeze source revision, effective command/config, dataset digest, checkpoint SHA-256, inference/post-processing settings, seed, and environment. Do not treat the 71 legacy directories as equally reproducible.
- 禁止/边界：Stop if an effective parameter or weight cannot be traced; do not infer a missing historical value.

### P1 — curve_tracking_false_merge

  - curve_lr05 0.6411111111111112 -> 0.9435185185185184
  - false_merge_rate 0.018990299823633157 -> 0.07185185185185185
  - false_split_rate 0.8320370370370369 -> 0.12388888888888887

- 建议：Improve same-curve versus different-curve decision separation, especially hard pairs near intersections and dense clusters; retain the existing false-merge guard. Select only on Train/Validation or a newly authorized reference split.
- 禁止/边界：Do not tune on the Stage 4 Holdout used by the historical candidates and do not promote on LR@0.5 alone.

### P1 — governed_labels_for_missing_tasks

  - Stage 10 task status: needs_review=1, requires_live_dataset=3, verified=4
  - governed legend labels=0, ocr labels=0
  - Evidence Fusion candidates fail governance binding and lack Holdout candidates

- 建议：Build governed annotations for Evidence Fusion, Legend Binding, and OCR, with sample/image/annotation hashes and paper-group isolation. Keep deterministic fallbacks until labels and review are complete.
- 禁止/边界：Do not synthesize labels from model predictions and call them ground truth.

### P1 — bandgap_governance_before_optimization

  - train/test expanded counts=13658/3415
  - license_status=review_required
  - split_overlap={'mpid_count': 0, 'formula_count': 1}
  - metrics={'r2': 0.61513030545548, 'mae': 0.7307091133620377, 'rmse': 1.008040293531342, 'median_absolute_error': 0.535220681251237, 'p90_absolute_error': 1.6234077422854811, 'bias': -0.008207502974972497, 'n_samples': 3415}

- 建议：Resolve source/license and create an independent, versioned evaluation split or external reference before optimizing the model. Then assess composition features, structural descriptors, calibration, and domain coverage separately.
- 禁止/边界：Do not report R²=0.615 as sample-level confidence or optimize on the current test file.

### P2 — foreground_precision_and_hard_subsets

  - baseline IoU=0.4407436943479808, candidate_v2 IoU=0.4534929013121438, candidate_v3 IoU=0.4528522241864234
  - candidate_v2 thin_line_recall=0.7622963332191631, candidate_v3 thin_line_recall=0.8176719551890553
  - candidate_v2 background_false_positive=0.02321182805141015, candidate_v3=0.03163053884156507

- 建议：Target the precision/recall trade-off and crossing/long-curve guards. Use controlled synthetic additions only with a fixed scenario sampler and source weighting, while checking thin-line recall and background false positives.
- 禁止/边界：Do not add synthetic data merely to raise aggregate IoU; v3 raised recall but worsened background false positives.

### P2 — embedding_centerline_crossing_regression

  - baseline embedding_lr05=0.3353703703703703, candidate_v2=0.31
  - mean_matched_iou 0.35724880427190914 -> 0.3513253319229774
  - candidate_v2 regressed on crossing, crowded, and long-curve subsets

- 建议：Improve pixel embedding separation at overlaps and crossing regions, and validate centerline output with an independent loader/evaluation contract before changing the production router.
- 禁止/边界：Do not interpret clustering on one Holdout as a general instance-separation gain.

### P2 — axis_tick_and_coordinate_coverage

  - Stage 4 axis report is diagnostic after coordinate-issue debugging
  - Tick truth coverage is partial, especially on the y axis; valid y calibration evidence is sparse

- 建议：Expand reviewed tick annotations and evaluate axis geometry, tick detection, and mapping separately on a fresh non-tuning split.
- 禁止/边界：Do not use the diagnostic holdout as a formal promotion set.

### P3 — curve_count_regression_candidate

  - deterministic exact_k_rate=0.5, candidate=0.36666666666666664
  - deterministic MAE=0.7666666666666667, candidate=0.8222222222222222
  - deterministic ECE=0.22292555555555554, candidate=0.3040693793988918

- 建议：Keep the deterministic baseline. Only revisit Ridge/Auto-K after adding features that separate dense panels, and optimize exact-K and calibration rather than within-1 alone.
- 禁止/边界：Do not promote a model whose Exact-K and ECE regress.

### P4 — mlip

  - weight exists=True
  - status=blocked
  - blocked_reasons=['not_registered_in_model_assets_manifest', 'mace_torch_dependency_missing', 'upstream_source_and_revision_pending', 'license_evidence_pending', 'isolated_runtime_authorization_pending']

- 建议：Keep the interface fail-closed. Revisit only after dependency, manifest, source/license, and isolated validation authorization are supplied.
- 禁止/边界：Do not treat weight presence or ZIP validity as model execution or scientific validation.


## 接下来必须遵守的顺序

1. 先完成 WP10.1，冻结真正可复现的 Baseline、有效配置、数据/权重指纹、推理与后处理参数。
2. 再按 WP10.2 审阅上述优先级；不要把所有任务一起训练。
3. 新候选只使用允许的 Train/Validation 选择参数，并使用新的独立评测层做最终判断。
4. 没有外部授权、独立参考或人工证据时，保持 deterministic baseline、`needs_review`、`blocked` 状态。
5. WP10.0 到此停止；不自动启动 WP10.1，不宣布任何模型晋级或发布就绪。
