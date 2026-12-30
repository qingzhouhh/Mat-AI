# WP10.1 Candidate Baseline 冻结

生成时间：`2026-12-29T11:43:55+00:00`  
冻结内容摘要：`916d5f3f9a94e3377bc7101e087675d763442415539e472ce51d3753f146bb87`

## 结论

本轮完成了 **Scoped Candidate Baseline** 的冻结：数据版本、模型权重、评估脚本、指标契约、随机种子和运行环境都已绑定 SHA-256，并提供只读漂移校验入口。它不是正式的 Human Gold Baseline，也不代表 G7、科学准确性或发布门禁通过。

- `candidate_baseline_frozen=true`
- `human_gold_evaluation_complete=false`
- `g7_ready=false`
- `scientific_validation_complete=false`
- `release_ready=false`
- 历史 Round 2 Holdout 未复用；Stage 4 历史 Holdout 也只保留作历史证据，不用于 WP10 新评估。

## 数据与参考基准

### MatCurvs 治理数据

- 版本：`stage4-v1`；样本 204，曲线 455。
- Dataset digest：`af1ac893595fbf99121da1281584bcb84911cf8a56d88bec3f70826294a9eeb5`。
- 划分：`{'holdout': 90, 'train': 91, 'val': 23}`；Holdout 已锁定，但只作历史记录，禁止用于 WP10 调参或晋级。
- 治理校验：`ok=true`，错误 0，警告 0。

### 合成训练数据

- 样本 12000，曲线 44723，生成器 `synthetic-chart-generator-v2`，种子 `42`。
- Dataset digest：`5b213ec4fe3c4df61b743997247ec0382b3783b399a2ccca94e2876581121d8d`。
- 该数据集只作为优化训练材料，不作为 WP10 评估真值；WP10 评估应使用 WP9.2 的分层参考基准。

### WP9.2 Independent Reference Benchmark

冻结指纹：`5fc3298f35faa46aaa2c5bbd8b645e2e8ce3be2187fb8243a14b8dfd2a8b06e2`；冻结根摘要：`4751e1505ce28be1c8742e32079b7df449706ba08e4f366d3302f318bf490280`。

| 层 | 已物化 | 状态 | 允许的主张上限 |
| --- | --- | --- | --- |
| Synthetic Ground Truth | `True` | `frozen_candidate_benchmark` | `accuracy_within_generated_domain` |
| External Reference | `True` | `partially_materialized_numeric_agreement_only` | `agreement_only` |
| Real-world Consistency | `False` | `blocked_not_materialized` | `consistency_or_heuristic_only_without_independent_numeric_reference` |
| Human Gold | `False` | `blocked_pending_double_human_annotation_and_rights` | `not_applicable` |

## Baseline 组件

| 任务 | 状态 | 实际资产/入口 | SHA-256 前缀 |
| --- | --- | --- | --- |
| `foreground` | `resolved_candidate_baseline` | `training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt` | `747ce0d45602` |
| `embedding_centerline` | `resolved_candidate_baseline` | `training_runs/embedding_mix725_v2_1e/embedding_best.pt` | `0bef8266b1f4` |
| `curve_tracking` | `resolved_candidate_baseline_oracle_k_isolated` | `data/models/curve_connection_scorer_v1.json` | `10b466793fab` |
| `curve_count` | `resolved_deterministic_candidate_baseline` | `deterministic_component_with_model_dependencies` | `—` |
| `axis_calibration` | `resolved_candidate_baseline_diagnostic_history` | `models/axisLine.pt` | `cfec499d888f` |
| `legend_detector` | `asset_frozen_no_standalone_baseline_evaluation` | `models/legend.pt` | `9e1bbdfcabef` |
| `evidence_fusion` | `inactive_deterministic_fallback` | `data/models/evidence_fusion_ranker_v3.json` | `d0e8a70483e4` |

主路径回退：`project-foreground-hybrid` 使用 `training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt`、`project-instance-router` 使用 `training_runs/embedding_mix725_v2_1e/embedding_best.pt`。主路径缺失和回退均保留在 JSON 中，不会被伪装成主路径已经存在。

- `foreground`：`image_size=640`，`inference_head=fused`，阈值 `0.5`，历史评估设备为 CUDA，CPU profile 可降级。
- `embedding_centerline`：`oracle_k`，前景阈值 `0.25`，KMeans `n_init=5, random_state=42`，Hungarian 匹配。
- `curve_tracking`：`oracle_k` 隔离评估，annotation fragments 作为输入，不是端到端自动链路。
- `curve_count`：确定性 `curve_count_cv`，`auto_k`，abstention threshold `0.0`，依赖 axis 和 legend 权重。
- `axis_calibration`：CPU + PaddleOCR persistent socket，历史结果只作诊断，因为 tick truth coverage 不完整。
- `legend_detector`：权重已纳入冻结，但当前没有独立 legend 标签基准，不宣称准确率。
- `evidence_fusion`：不启用；因治理绑定和 Holdout candidates 缺失，继续使用确定性规则回退。

## 指标与随机种子

- 新评估的指标契约使用 `configs/scientific_validation/reference_benchmark_metrics.v1.json`；统一报告协议仍遵循 `configs/evaluation/protocol.v1.json`。
- Synthetic 结果只能写成生成器域内 accuracy；External Reference 只能写成 Agreement；不得将二者写成 Human Gold Accuracy。
- Baseline seeds：`{"axis_calibration": [0], "curve_count": [0], "curve_tracking": [0], "embedding_centerline": [0], "foreground": [0]}`。
- KMeans `random_state=42`；治理 split seed `42`；合成训练生成种子 `42`；WP9 Synthetic root seed `20261229`。
- 种子冻结不等于逐比特可复现；GPU 非确定性和主机调度仍需后续实际重复运行验证。

## 运行环境绑定

| Profile | Python | Lock SHA-256 前缀 | 已保存的重建证据 |
| --- | --- | --- | --- |
| `agent_cpu` | Python `3.12.4` | `201d6ed636ad` | `verified_clean_rebuild` |
| `agent_cu124` | Python `3.12.4` | `2d4f0d14fba8` | `verified_clean_rebuild` |
| `paddleocr` | Python `3.12.4` | `5af6889742eb` | `verified_clean_rebuild` |
| `plottracer` | Python `3.14.10` | `a6f1087d0df2` | `verified_clean_rebuild` |

四套 profile 的锁文件哈希与 WP6.6.2 干净重建记录已重新核对。本轮没有重新创建环境、安装依赖或启动服务；`live_environment_reprobe_performed=false`。

## 校验结果

- 必选制品全部存在：`true`
- 活跃模型资产已解析并核对哈希：`true`
- 治理数据校验通过：`true`
- 合成训练数据校验通过：`true`
- WP9.2 基准完整冻结：`true`
- 环境证据绑定通过：`true`

### 错误

- 无

### 警告与边界

- `actual_repeated_inference_not_executed_in_wp10_1`
- `embedding_centerline_primary_path_missing_using_manifest_fallback:project-instance-router`
- `evidence_fusion_inactive_deterministic_fallback`
- `foreground_primary_path_missing_using_manifest_fallback:project-foreground-hybrid`
- `human_gold_not_materialized_candidate_freeze_only`
- `legend_binding_baseline_not_evaluated`
- `model_asset_license_not_verified:curve-connection-scorer-v1`
- `model_asset_license_not_verified:evidence-fusion-ranker-v3`
- `model_asset_license_not_verified:matcurvs-axis-yolo`
- `model_asset_license_not_verified:matcurvs-legend-yolo`
- `model_asset_license_not_verified:project-foreground-hybrid`
- `model_asset_license_not_verified:project-instance-router`
- `real_world_consistency_not_materialized`

## 停止条件

WP10.1 完成后停止。下一步 WP10.2 只能基于 WP9 错误分析和本冻结清单，在单独授权后开展；不得据此自动开始训练、模型晋级、正式 Release Manifest 或生产部署。
