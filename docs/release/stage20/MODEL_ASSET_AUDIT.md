# Stage 20 WP6.1：模型资产审计

- 审计状态：`wp6_1_model_asset_audit_complete`。
- 审计时间：`2026-12-28T10:31:28+00:00`。
- 发布就绪：`false`。
- 内容指纹已计算：`true`。
- 本轮未下载、未训练、未修改模型权重、配置或生产服务。

## 结论

部署清单登记 13 个资产，其中 11 个已在当前工作区解析，2 个可选 RAG 模型缺失。当前解析资产中包含 9 个单文件资产和 2 个目录型模型。现有登记资产的内容指纹完成数为 11/11；另有 3 个 PaddleOCR 运行时缓存权重，已登记权重 3 个。

审计完成不等于发布通过。当前模型许可均未完成正式核验，7 个资产通过仓库内 `models` 符号链接解析到项目外路径，目录型模型在部署清单中未声明摘要，两种官方 MatCurvs 权重未随公开仓库提供。

## 能力分类

| 能力 | 实现类别 | 状态 | 边界 |
| --- | --- | --- | --- |
| Chat and planning LLM | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Curve counting, panel classification, and visual verification | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Higher-quality curve counting and visual verification | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Dense semantic embedding for local literature retrieval | `optional_missing_model` | `optional_missing_with_fallback` | Optional RAG asset; BM25/base retrieval remains available. |
| Cross-encoder reranking for local literature retrieval | `optional_missing_model` | `optional_missing_with_fallback` | Optional RAG asset; BM25/base retrieval remains available. |
| Axis and plot-box detector | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Legend detector | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Foreground segmentation candidate for the guarded hybrid path | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Instance candidate checkpoint for the ink-support router | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Small linear evidence-ranking model | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Small linear trajectory-connection scorer | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Composition-feature Random Forest band-gap regressor | `real_model` | `implemented_real_with_historical_inference` | Real weight file; historical inference is separate from release authorization. |
| Metadata and validation metrics for the band-gap random forest | `metadata_artifact` | `verified_metadata_json` | Metadata only; not an inference model. |
| Original official foreground checkpoint referenced by the paper | `not_bundled_asset` | `not_bundled` | Cannot be claimed as reproduced from the public source tree. |
| Original official subfigure detector referenced by the paper | `not_bundled_asset` | `not_bundled` | Cannot be claimed as reproduced from the public source tree. |
| PaddleOCR coordinate-axis OCR service model cache | `external_component_cached_model` | `fingerprinted_unregistered_runtime_cache` | Runtime cache asset outside deploy/model_assets.manifest.json; inference not re-run in WP6. |
| PaddleOCR coordinate-axis OCR service model cache | `external_component_cached_model` | `fingerprinted_unregistered_runtime_cache` | Runtime cache asset outside deploy/model_assets.manifest.json; inference not re-run in WP6. |
| PaddleOCR coordinate-axis OCR service model cache | `external_component_cached_model` | `fingerprinted_unregistered_runtime_cache` | Runtime cache asset outside deploy/model_assets.manifest.json; inference not re-run in WP6. |
| Crystal structure parsing and geometry checks | `deterministic_algorithm` | `implemented_deterministic` | Uses deterministic pymatgen parsing; not a learned structure generator. |
| Machine-learned interatomic potential service | `interface_only` | `requires_live_model` | No live MLIP weight; must not fabricate energy, force or stress values. |
| Uncertainty/OOD review queue | `interface_only` | `requires_live_dataset` | Empty production queue returns requires_live_dataset and never writes into training data. |
| PDF parsing, OCR orchestration and deterministic chart tools | `deterministic_algorithm_and_external_component` | `implemented_with_external_components` | Deterministic paths remain available when chat/vision models are unavailable; external component versions are separately audited in WP6.2. |

## 部署清单资产

| Model ID | 类型 | 存在 | 代码/版本 | 解析范围 | 内容指纹 | 推理证据 | 许可 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `chat-qwen3-14b-q4-k-m` | `public_upstream_model` | 是 | `530227a7d994db8eca5ab5ce…` | `external` | `file_sha256` `500a8806e85ee9c8…` | verified；expected_digest_matches_current_asset_not_rehashed_in_report | `UNVERIFIED`（未核验） |
| `vision-qwen3-vl-4b` | `public_upstream_model` | 是 | `ebb281ec70b05090aa6165b0…` | `external` | `directory_tree_sha256` `0af633891c0493ac…` | verified；historical_path_evidence_only | `Apache-2.0`（未核验） |
| `vision-qwen2-5-vl-7b` | `public_upstream_model` | 是 | `cc594898137f460bfe9f0759…` | `external` | `directory_tree_sha256` `e4849f88043a8f15…` | verified；historical_path_evidence_only | `Apache-2.0`（未核验） |
| `rag-qwen3-embedding-0-6b` | `public_upstream_model` | 否 | `97b0c614be4d77ee51c0cef4…` | `missing` | 未计算/缺失 | 无 | `Apache-2.0`（未核验） |
| `rag-bge-reranker-v2-m3` | `public_upstream_model` | 否 | `953dc6f6f85a1b2dbfca4c34…` | `missing` | 未计算/缺失 | 无 | `Apache-2.0`（未核验） |
| `matcurvs-axis-yolo` | `project_adapted_upstream_checkpoint` | 是 | `sha256:cfec499d888fdf28f…` | `external` | `file_sha256` `cfec499d888fdf28…` | verified；expected_digest_matches_current_asset_not_rehashed_in_report | `UNVERIFIED`（未核验） |
| `matcurvs-legend-yolo` | `project_adapted_upstream_checkpoint` | 是 | `sha256:9e1bbdfcabeff45a0…` | `external` | `file_sha256` `9e1bbdfcabeff45a…` | verified；expected_digest_matches_current_asset_not_rehashed_in_report | `UNVERIFIED`（未核验） |
| `project-foreground-hybrid` | `project_trained_checkpoint` | 是 | `sha256:747ce0d456024216c…` | `project` | `file_sha256` `747ce0d456024216…` | verified；reported_content_digest_matches_current_asset | `UNVERIFIED`（未核验） |
| `project-instance-router` | `project_trained_checkpoint` | 是 | `sha256:0bef8266b1f45b338…` | `project` | `file_sha256` `0bef8266b1f45b33…` | verified；reported_content_digest_matches_current_asset | `UNVERIFIED`（未核验） |
| `evidence-fusion-ranker-v3` | `project_trained_json_model` | 是 | `sha256:d0e8a70483e4460b3…` | `project` | `file_sha256` `d0e8a70483e4460b…` | verified；expected_digest_matches_current_asset_not_rehashed_in_report | `UNVERIFIED`（未核验） |
| `curve-connection-scorer-v1` | `project_trained_json_model` | 是 | `sha256:10b466793fab6aed7…` | `project` | `file_sha256` `10b466793fab6aed…` | verified；reported_content_digest_matches_current_asset | `UNVERIFIED`（未核验） |
| `band-gap-rf-model` | `project_trained_artifact` | 是 | `sha256:f00bc69ca7f26104d…` | `external` | `file_sha256` `f00bc69ca7f26104…` | verified；reported_content_digest_matches_current_asset | `UNVERIFIED`（未核验） |
| `band-gap-rf-metadata` | `model_metadata_artifact` | 是 | `sha256:fe6f824454d8ab339…` | `external` | `file_sha256` `fe6f824454d8ab33…` | verified；expected_digest_matches_current_asset_not_rehashed_in_report | `UNVERIFIED`（未核验） |

## 权重指纹

单文件模型按文件内容计算 SHA-256；目录模型按路径排序后，对每个文件的相对路径、字节数和文件 SHA-256 再计算 `directory_tree_sha256`。仓库原先的目录摘要只包含文件名和大小，不满足权重内容完整性要求。

| Model ID | 范围 | 字节数 | SHA-256 | 与清单一致 |
| --- | --- | --- | --- | --- |
| `chat-qwen3-14b-q4-k-m` | `file_sha256` | 8.38 GiB | `500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0` | 是 |
| `vision-qwen3-vl-4b` | `directory_tree_sha256` | 8.46 GiB | `0af633891c0493ace43f7524b677be393bcfc60b843a34cdfc26a012b835cfaa` | 未确定 |
| `vision-qwen2-5-vl-7b` | `directory_tree_sha256` | 15.46 GiB | `e4849f88043a8f1573585a84bf21a46a2f66ff52701f07ed85525e0580ea4f7b` | 未确定 |
| `matcurvs-axis-yolo` | `file_sha256` | 109.10 MiB | `cfec499d888fdf28f4475b2f2a040fc6a3275d2b0c34fabee6d9ebe816512569` | 是 |
| `matcurvs-legend-yolo` | `file_sha256` | 109.12 MiB | `9e1bbdfcabeff45a0faa19eb276b97a96d9ba3f96b0f561eae48832df0403310` | 是 |
| `project-foreground-hybrid` | `file_sha256` | 287.28 MiB | `747ce0d456024216c86c6795238d1244e009296f3aa82d8fa37d36c75dc6f354` | 是 |
| `project-instance-router` | `file_sha256` | 227.20 MiB | `0bef8266b1f45b338915b298aa107b9b24b8e23e31b87e5dd9f4b760fe4a8dcd` | 是 |
| `evidence-fusion-ranker-v3` | `file_sha256` | 6.09 KiB | `d0e8a70483e4460b360d7518004fb1c21e668c17280f9de8a28e27a56b3b3b4b` | 是 |
| `curve-connection-scorer-v1` | `file_sha256` | 1.79 KiB | `10b466793fab6aed7de82b294e6e663890a97f817e0be570bf621df6f57d5184` | 是 |
| `band-gap-rf-model` | `file_sha256` | 23.95 MiB | `f00bc69ca7f26104d7d58b7481daffd9057a00ffcf8356043b8560a07516ec5e` | 是 |
| `band-gap-rf-metadata` | `file_sha256` | 388.00 B | `fe6f824454d8ab33941cb87e75f6accede96f29f238bf08c5a8bd49284a2c907` | 是 |

## 运行时缓存权重

| Model ID | 权重文件 | 字节数 | SHA-256 | 登记状态 |
| --- | --- | --- | --- | --- |
| `paddleocr-pp-lcnet-x1-0-textline-ori` | `data/cache/paddlex/official_models/PP-LCNet_x1_0_textline_ori/inference.pdiparams` | 6.43 MiB | `0de2bcf996cf553e2b848dd7b1769dafffc6917b1ccdf55c1d8efe7909fbf743` | 未纳入部署清单 |
| `paddleocr-pp-ocrv5-server-det` | `data/cache/paddlex/official_models/PP-OCRv5_server_det/inference.pdiparams` | 83.86 MiB | `183146fe9d9910352f68482f623bcbbb9fa7b9e8fa1463b9ad288cef00524d2d` | 未纳入部署清单 |
| `paddleocr-pp-ocrv5-server-rec` | `data/cache/paddlex/official_models/PP-OCRv5_server_rec/inference.pdiparams` | 80.48 MiB | `63853f062a5f4089befc16f565a68277618e0da5cb45468b49d11079de0ada77` | 未纳入部署清单 |

## 缺失与未随仓库提供的资产

| Model ID | 状态 | 原因 |
| --- | --- | --- |
| `rag-qwen3-embedding-0-6b` | `missing` | `all_declared_paths_missing` |
| `rag-bge-reranker-v2-m3` | `missing` | `all_declared_paths_missing` |
| `official-matcurvs-foreground` | `not_bundled` | Not included in the public MatCurvs code repository; do not claim official reproduction without a licensed copy. |
| `official-matcurvs-subfigure` | `not_bundled` | Not included in the public MatCurvs code repository; the current route uses caption and axis-box heuristics instead. |

## 真实模型、确定性算法与接口边界

- BandGap 使用真实 `band_gap_rf.pkl` 权重；独立测试集 3,415 条，R²=0.6151303，MAE=0.7307091 eV，未提供校准不确定度，训练数据许可仍待复核。
- 晶体结构解析由 pymatgen 确定性完成，不是学习式结构生成模型。
- MLIP 当前为 `requires_live_model`，没有真实权重，不返回能量、力或应力数值。
- 主动学习复核队列当前为 `requires_live_dataset`，空队列不会写入训练集。
- MatCurvs Axis、Legend、Foreground、Instance Router、Evidence Fusion 和 Curve Connection 均存在真实权重或参数文件，并保留历史推理证据；这些证据尚未绑定到正式 Release Manifest。
- 两个官方 MatCurvs 权重未随公开仓库提供，不能宣称官方完整复现。
- 两个 RAG 模型属于可选能力；缺失时检索回退到基础路径并保留降级原因。

## 阻断项

- `chat-qwen3-14b-q4-k-m:resolved_outside_project_root`
- `chat-qwen3-14b-q4-k-m:license_review_required`
- `vision-qwen3-vl-4b:resolved_outside_project_root`
- `vision-qwen3-vl-4b:manifest_directory_sha256_missing`
- `vision-qwen3-vl-4b:license_review_required`
- `vision-qwen2-5-vl-7b:resolved_outside_project_root`
- `vision-qwen2-5-vl-7b:manifest_directory_sha256_missing`
- `vision-qwen2-5-vl-7b:license_review_required`
- `rag-qwen3-embedding-0-6b:missing`
- `rag-qwen3-embedding-0-6b:license_review_required`
- `rag-bge-reranker-v2-m3:missing`
- `rag-bge-reranker-v2-m3:license_review_required`
- `matcurvs-axis-yolo:resolved_outside_project_root`
- `matcurvs-axis-yolo:license_review_required`
- `matcurvs-legend-yolo:resolved_outside_project_root`
- `matcurvs-legend-yolo:license_review_required`
- `project-foreground-hybrid:fallback_path_used`
- `project-foreground-hybrid:license_review_required`
- `project-instance-router:fallback_path_used`
- `project-instance-router:license_review_required`
- `evidence-fusion-ranker-v3:license_review_required`
- `curve-connection-scorer-v1:license_review_required`
- `band-gap-rf-model:resolved_outside_project_root`
- `band-gap-rf-model:license_review_required`
- `band-gap-rf-metadata:resolved_outside_project_root`
- `band-gap-rf-metadata:license_review_required`
- `official-matcurvs-foreground:not_bundled_in_public_repository`
- `official-matcurvs-subfigure:not_bundled_in_public_repository`
- `paddleocr-pp-lcnet-x1-0-textline-ori:runtime_cache_asset_not_registered_in_manifest`
- `paddleocr-pp-lcnet-x1-0-textline-ori:license_not_recorded_for_runtime_cache_asset`
- `paddleocr-pp-ocrv5-server-det:runtime_cache_asset_not_registered_in_manifest`
- `paddleocr-pp-ocrv5-server-det:license_not_recorded_for_runtime_cache_asset`
- `paddleocr-pp-ocrv5-server-rec:runtime_cache_asset_not_registered_in_manifest`
- `paddleocr-pp-ocrv5-server-rec:license_not_recorded_for_runtime_cache_asset`
- `stage20:model_asset_manifest_release_incompatible`
- `stage20:model_inference_evidence_not_release_bound`

## 复现

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_audit.py --overwrite --json
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage20_wp6_model_dependencies.py
```

机器可读清单：`docs/release/stage20/model_asset_inventory.json`。
