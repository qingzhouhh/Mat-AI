# WP10.0 历史模型审计

生成时间：`2026-12-29T11:06:13+00:00`  
审计状态：只读，未训练模型，未执行推理，未修改权重或数据。

## 结论

1. 历史记录中已有 6 项正式候选晋级判断，结论全部为 `retain_baseline`，没有任何候选被记录为生产晋级。
2. 本轮只读了 Stage 4–Stage 10 的现有报告、训练记录和权重指纹，没有把历史测试指标重新包装成当前实测或科学验证结果。
3. Stage 10 的任务覆盖目前为：needs_review 1、requires_live_dataset 3、verified 4；当前不具备据此启动 WP10 正式晋级或发布的条件。
4. 正式平台 Release Manifest 未创建，`release_ready=false`，WP10.1 尚未开始；仓库已有的候选模型分发清单不会被当作正式平台发布。

## 历史训练与运行目录

| 项目 | 数量 |
| --- | --- |
| training_runs 目录 | 71 |
| 含 run_manifest.json | 12 |
| 含 metrics.csv | 58 |
| 含 progress.json | 27 |
| 含 split.json | 28 |
| 含权重或模型 JSON | 59 |
| data/model_optimization_pilot 候选运行 | 7 |

早期运行目录缺少完整独立配置的情况较多，不能把目录存在等同于可复现训练。

7 个候选运行中，`dataset_usage_snapshot` 存在 `7` 个，摘要复核一致 `7` 个；合成使用快照存在 `1` 个，摘要复核一致 `1` 个。

| 候选运行 | Epochs | 学习率 | 数据使用快照 | 合成快照 | 模型 SHA-256 前缀 |
| --- | --- | --- | --- | --- | --- |
| curve_count_governed_candidate_v1 | — | — | 88ecdf144801 (匹配) | — | d30ce13cb00b |
| embedding_governed_candidate_v1 | 2 | 5e-6 | c81d66f5fba0 (匹配) | — | 3e840205c855 |
| embedding_governed_candidate_v2 | 3 | 5e-6 | c81d66f5fba0 (匹配) | — | fc2bf486858f |
| foreground_governed_candidate_v1 | 2 | 未传（脚本默认 5e-05） | e47c3a3f4fc9 (匹配) | — | b58c8bedc811 |
| foreground_governed_candidate_v2_official_iou | 2 | 未传（脚本默认 5e-05） | e47c3a3f4fc9 (匹配) | — | 7ab929116c63 |
| foreground_governed_candidate_v3_synth2000 | 2 | 未传（脚本默认 5e-05） | e47c3a3f4fc9 (匹配) | 2000 张 / 匹配 | 0fb79b2f9358 |
| tracking_governed_candidate_v1 | — | — | 6a201b5dea13 (匹配) | — | 5876b6f1bbda |

## 各任务历史结果

### Foreground

| 版本 | IoU | Precision | Recall | F1 | Thin-line Recall | Background FP |
| --- | --- | --- | --- | --- | --- | --- |
| 基线 | 0.4407 | 0.5274 | 0.7285 | 0.6118 | 0.7763 | 0.0277 |
| 候选 v1 | 0.4293 | 0.5720 | 0.6324 | 0.6007 | 0.7160 | 0.0201 |
| 候选 v2 | 0.4535 | 0.5618 | 0.7017 | 0.6240 | 0.7623 | 0.0232 |
| 候选 v3 | 0.4529 | 0.5145 | 0.7907 | 0.6234 | 0.8177 | 0.0316 |

候选 v2 的 IoU 提升约 1.27 个百分点，候选 v3 提升约 1.21 个百分点，均低于 2 个百分点门禁；v3 的召回与细线召回更高，但背景误报也更高。三项均未晋级。

### Embedding / Centerline

| 版本 | Embedding LR@0.5 | LR@0.6 | LR@0.7 | Matched IoU | Centerline F1 |
| --- | --- | --- | --- | --- | --- |
| 基线 | 33.54% | 18.56% | 5.28% | 0.3572 | 0.2523 |
| 候选 v2 | 31.00% | 18.09% | 5.00% | 0.3513 | 0.2616 |

候选 v2 的 `embedding_lr05` 和匹配 IoU 均下降，交叉、密集、长曲线子集也没有通过门禁。

### Curve Tracking

| 版本 | LR@0.5 | False Merge | False Split | Matched IoU | Pair ROC AUC |
| --- | --- | --- | --- | --- | --- |
| 基线 | 64.11% | 1.90% | 83.20% | 0.6248 | 0.8547 |
| 候选 v1 | 94.35% | 7.19% | 12.39% | 0.9415 | 0.9634 |

候选显著提高了曲线召回和连续性，但把不同曲线错误合并的比率从基线大幅抬高；门禁因此保留了生产基线。

### Curve Count

| 版本 | Exact-K | Within-1 | MAE | ECE |
| --- | --- | --- | --- | --- |
| 确定性基线 | 50.00% | 77.78% | 0.76667 | 0.2229 |
| Ridge 候选 | 36.67% | 86.67% | 0.82222 | 0.3041 |

Ridge 候选虽然提高了 Within-1，但 Exact-K、MAE 和 ECE 均变差，确定性基线仍是更稳妥的默认路径。

### Axis / Coordinate Calibration

| 字段 | 值 |
| --- | --- |
| Axis Detection F1 | 1.0000 |
| Plot Box IoU | 0.9965 |
| Tick Detection F1 | 0.8732 |
| Strict Tick F1 | 0.6269 |
| Tick truth coverage | 60.66% |
| x calibrated rate | 98.36% |
| y calibrated rate | 100.00% |
| x normalized error mean | 0.01181 |
| y normalized error mean | 0.08549 |

该报告已参与过坐标问题定位，按 Stage 4 报告只能作为诊断结果，不能再作为正式晋级证据。刻度真值覆盖也不完整，尤其 y 轴证据较少。

### Evidence Fusion

当前状态为不可评估。主要阻断：`Evidence Fusion candidate data is not governance-bound for independent Holdout evaluation; production keeps the deterministic evidence rules. Blocking findings: candidate_governance_binding_missing_or_mismatch, candidate_panel_hash_binding_missing_or_mismatch, candidate_sample_id_missing_or_mismatch, governed_panels_unaccounted, holdout_candidates_missing`。生产路径继续使用确定性 Evidence 规则，不能用缺失候选或空指标补齐。

## 历史晋级判断

| 任务 | 结论 | 进入生产 | 原因数 | 证据 |
| --- | --- | --- | --- | --- |
| curve_count | retain_baseline | 否 | 2 | data/model_optimization_pilot/curve_count_promotion_v1_holdout.json |
| embedding_centerline | retain_baseline | 否 | 5 | data/model_optimization_pilot/embedding_promotion_v1_v2_holdout.json |
| foreground | retain_baseline | 否 | 5 | data/model_optimization_pilot/foreground_promotion_v1_bce_dice_iou.json |
| foreground | retain_baseline | 否 | 1 | data/model_optimization_pilot/foreground_promotion_v1_official_iou.json |
| foreground | retain_baseline | 否 | 1 | data/model_optimization_pilot/foreground_promotion_v1_v3_synth2000.json |
| curve_tracking | retain_baseline | 否 | 1 | data/model_optimization_pilot/tracking_promotion_v1_holdout.json |

## Stage 10 任务状态

| 任务 | 状态 |
| --- | --- |
| axis_calibration | verified |
| curve_count | verified |
| curve_tracking | verified |
| embedding_centerline | needs_review |
| evidence_fusion | requires_live_dataset |
| foreground | verified |
| legend_binding | requires_live_dataset |
| ocr | requires_live_dataset |

## 项目模型资产

| 资产 | 当前解析路径 | SHA-256 | 许可标记 |
| --- | --- | --- | --- |
| matcurvs-axis-yolo | models/axisLine.pt | 匹配 | UNVERIFIED |
| matcurvs-legend-yolo | models/legend.pt | 匹配 | UNVERIFIED |
| project-foreground-hybrid | training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt（主路径缺失，已用回退） | 匹配 | UNVERIFIED |
| project-instance-router | training_runs/embedding_mix725_v2_1e/embedding_best.pt（主路径缺失，已用回退） | 匹配 | UNVERIFIED |
| evidence-fusion-ranker-v3 | data/models/evidence_fusion_ranker_v3.json | 匹配 | UNVERIFIED |
| curve-connection-scorer-v1 | data/models/curve_connection_scorer_v1.json | 匹配 | UNVERIFIED |
| band-gap-rf-model | models/band_gap_rf.pkl | 匹配 | UNVERIFIED |
| band-gap-rf-metadata | models/band_gap_meta.json | 匹配 | UNVERIFIED |

这些项目模型统一带有 `UNVERIFIED` 许可标记，因此即使文件指纹匹配，也不能据此宣称许可或正式发布已通过。主路径缺失但回退路径可解析的资产已在表中标出。

## 候选模型资产分发清单

发现 1 份候选模型资产分发清单。它是模型文件打包与可见性记录，不是正式平台 Release Manifest，也不代表许可审批通过。

| 候选模型分发清单 | Release ID | 初始可见性 | 哈希匹配文件 | 正式平台清单 |
| --- | --- | --- | --- | --- |
| dist/Mat-AI-model-assets-v1/RELEASE_MANIFEST.json | Mat-AI-model-assets-v1 | private | 4/4 | 否 |

## BandGap 与 MLIP 历史状态

- BandGap：模型、元数据和历史测试文件存在；R²=`0.6151`，MAE=`0.7307` eV。数据许可仍为 `review_required`，现有测试文件不是新建 Holdout，且模型只使用成分特征。
- MLIP：权重存在=True，历史状态=`blocked`，科学验证=False。MACE 依赖、Manifest 登记、来源/许可和隔离运行授权仍未闭合，不能因权重存在而视为可运行或已验证。

## 本轮未做的事

- 没有训练或微调任何模型。
- 没有加载权重做推理，也没有重新计算历史指标。
- 没有修改 MatCurvs Train、Validation、Holdout 或 WP9.2 Benchmark。
- 没有启动、停止或重启服务。
- 没有执行 Git add、commit、push、merge、tag。
