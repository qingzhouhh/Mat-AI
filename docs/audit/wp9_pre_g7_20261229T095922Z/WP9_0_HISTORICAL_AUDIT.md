# WP9.0 历史结果与模型评测审计

- 生成时间：`2026-12-29T09:59:22+00:00`
- Git HEAD：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`；branch：`main`；dirty：`True`
- 审计状态：`verified_historical_audit`
- 本审计只读取历史证据，没有重新训练、加载模型或运行 Holdout。

## 1. 历史 Holdout 边界

- `historical_holdout_consumed_for_round2 = true`
- `holdout_reuse_allowed = false`
- Round 2 状态：`completed`；结论：`retain_baseline`
- Gate 报告摘要匹配：`true`
- 该 Holdout 只能用于历史错误分析和回归背景，不能用于新参数选择、新候选晋级或独立科学验证。

## 2. Stage 4–10 数据与训练资产

- 数据集：`matcurvs_l1` / `stage4-v1` / `public-l1-204`
- 样本 204，曲线 455；label_origin=`{'human_manual': 204}`；publication_eligible=`False`
- Split 样本数：{"holdout": 90, "train": 91, "val": 23}
- Split 曲线数：{"holdout": 203, "train": 198, "val": 54}
- Holdout locked=`True`；锁定样本 90，论文组 72。
- 训练/评测脚本 21 个，训练/评测配置 14 个。
- 模型实验登记 6 条；可解析 training_run 7 个。

## 3. 权重与运行入口

- Manifest 资产 13 个；已做内容哈希验证 8 个；通过外部 runtime binding 解析 2 个；哈希不一致 0 个。
- 超过 512 MiB 的单个文件本轮只核对存在性和大小，不重复读取多 GB 内容；这不等于科学验证。

| Asset | Status | Project path | Hash state | License |
| --- | --- | --- | --- | --- |
| chat-qwen3-14b-q4-k-m | present_unverified | models/Qwen3-14B-Q4_K_M.gguf | skipped_large_file | UNVERIFIED |
| vision-qwen3-vl-4b | present_directory_unverified | models/Qwen3-VL-4B-Instruct | directory_inventory_only | Apache-2.0 |
| vision-qwen2-5-vl-7b | present_directory_unverified | models/Qwen2.5-VL-7B-Instruct | directory_inventory_only | Apache-2.0 |
| rag-qwen3-embedding-0-6b | runtime_bound_outside_project | external/none | not_checked | Apache-2.0 |
| rag-bge-reranker-v2-m3 | runtime_bound_outside_project | external/none | not_checked | Apache-2.0 |
| matcurvs-axis-yolo | verified | models/axisLine.pt | verified | UNVERIFIED |
| matcurvs-legend-yolo | verified | models/legend.pt | verified | UNVERIFIED |
| project-foreground-hybrid | verified | training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt | verified | UNVERIFIED |
| project-instance-router | verified | training_runs/embedding_mix725_v2_1e/embedding_best.pt | verified | UNVERIFIED |
| evidence-fusion-ranker-v3 | verified | data/models/evidence_fusion_ranker_v3.json | verified | UNVERIFIED |
| curve-connection-scorer-v1 | verified | data/models/curve_connection_scorer_v1.json | verified | UNVERIFIED |
| band-gap-rf-model | verified | models/band_gap_rf.pkl | verified | UNVERIFIED |
| band-gap-rf-metadata | verified | models/band_gap_meta.json | verified | UNVERIFIED |

## 4. 历史评测与错误传播证据

- Stage 10 最终状态：`requires_live_dataset`；release_ready=`False`。
- 已有统一协议报告 21 份，无效报告 0 份。
- 历史 Auto-K：Exact-K=`0.6111111111111112`，MAE=`0.6`，Panel LR@0.5=`0.6051851851851852`。
- 历史 Oracle-K：Panel LR@0.5=`0.7`，Mean matched IoU=`0.5644822376465753`。
- 以上数字只用于历史错误定位；当前 WP9 没有重新运行模型或 Holdout。

## 5. 审计检查

- `dataset_manifest_present` = `true`
- `dataset_manifest_hashes_match` = `true`
- `dataset_split_counts_match` = `true`
- `historical_holdout_locked` = `true`
- `holdout_lock_matches_split` = `true`
- `round2_execution_evidence_verified` = `true`
- `project_model_hash_mismatches_zero` = `true`
- `training_code_present` = `true`
- `training_configs_present` = `true`
- `stage10_audit_present` = `true`

## 6. 限制

- 模型文件存在或哈希一致不等于科学准确率已验证。
- 该审计不加载模型、不启动服务、不执行训练，也不重新运行历史 Holdout。
- 历史 Holdout 结果只能用于错误分析和回归背景，不能作为新候选的独立证明。
