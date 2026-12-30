# Stage 20 WP6.3：模型资产路径、许可与发布准入方案

- 方案状态：`wp6_3_governance_plan_complete_release_blocked`。
- 方案完整性：`true`。
- 发布就绪：`false`。
- 本轮只生成治理方案和准入审计，不移动、复制、下载、训练或修改任何资产。

## 结论

当前已解析 13 个 Manifest 资产，但模型存在、内容指纹匹配和具备发布许可不是同一件事。其中 7 个资产经外部符号链接解析，2 个资产使用回退路径，2 个 RAG 资产缺失；另有 2 个官方 MatCurvs 权重未随仓库提供，3 个 PaddleOCR 缓存权重未登记。

许可矩阵共覆盖 18 个对象，已批准许可数为 0。当前 5 个发布声明 profile 全部阻断，发布准入对象数为 0。

## 路径治理

### 外部符号链接资产

| 资产 | Profile | 当前解析 | 目标定位方式 | 关闭条件 |
| --- | --- | --- | --- | --- |
| `chat-qwen3-14b-q4-k-m` | `chat`, `full_demo` | `models/Qwen3-14B-Q4_K_M.gguf` → 项目外；symlink `models, models/Qwen3-14B-Q4_K_M.gguf` | `approved_deployment_model_store` | 解析后的定位器位于批准的部署模型根内；项目路径组件不再指向未管理位置；批准摘要与当前内容指纹一致 |
| `vision-qwen3-vl-4b` | `full_demo` | `models/Qwen3-VL-4B-Instruct` → 项目外；symlink `models, models/Qwen3-VL-4B-Instruct` | `approved_deployment_model_store` | 解析后的定位器位于批准的部署模型根内；项目路径组件不再指向未管理位置；批准摘要与当前内容指纹一致 |
| `vision-qwen2-5-vl-7b` | `full_demo` | `models/Qwen2.5-VL-7B-Instruct` → 项目外；symlink `models, models/Qwen2.5-VL-7B-Instruct` | `approved_deployment_model_store` | 解析后的定位器位于批准的部署模型根内；项目路径组件不再指向未管理位置；批准摘要与当前内容指纹一致 |
| `matcurvs-axis-yolo` | `full_demo`, `project_models` | `models/axisLine.pt` → 项目外；symlink `models, models/axisLine.pt` | `approved_deployment_model_store` | 解析后的定位器位于批准的部署模型根内；项目路径组件不再指向未管理位置；批准摘要与当前内容指纹一致 |
| `matcurvs-legend-yolo` | `full_demo`, `project_models` | `models/legend.pt` → 项目外；symlink `models, models/legend.pt` | `approved_deployment_model_store` | 解析后的定位器位于批准的部署模型根内；项目路径组件不再指向未管理位置；批准摘要与当前内容指纹一致 |
| `band-gap-rf-model` | `full_demo`, `project_models` | `models/band_gap_rf.pkl` → 项目外；symlink `models, models/band_gap_rf.pkl` | `approved_deployment_model_store` | 解析后的定位器位于批准的部署模型根内；项目路径组件不再指向未管理位置；批准摘要与当前内容指纹一致 |
| `band-gap-rf-metadata` | `full_demo`, `project_models` | `models/band_gap_meta.json` → 项目外；symlink `models, models/band_gap_meta.json` | `approved_deployment_model_store` | 解析后的定位器位于批准的部署模型根内；项目路径组件不再指向未管理位置；批准摘要与当前内容指纹一致 |

### 回退路径资产

| 资产 | 首个声明路径存在 | 当前解析路径 | 风险 | 关闭条件 |
| --- | --- | --- | --- | --- |
| `project-foreground-hybrid` | 否 | `training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt` | first_declared_path_missing, fallback_path_selected | 首个声明路径存在并指向选中的资产；Manifest 路径与运行时路径一致；批准摘要与当前内容指纹一致 |
| `project-instance-router` | 否 | `training_runs/embedding_mix725_v2_1e/embedding_best.pt` | first_declared_path_missing, fallback_path_selected | 首个声明路径存在并指向选中的资产；Manifest 路径与运行时路径一致；批准摘要与当前内容指纹一致 |

### 项目相对路径与缺失路径

- `evidence-fusion-ranker-v3`：路径契约已满足，当前路径 `data/models/evidence_fusion_ranker_v3.json`；仍因许可证据未批准而阻断。
- `curve-connection-scorer-v1`：路径契约已满足，当前路径 `data/models/curve_connection_scorer_v1.json`；仍因许可证据未批准而阻断。
- `rag-qwen3-embedding-0-6b`：缺失；不得创建占位权重或虚构摘要。若要声明 `rag`，必须安装固定 revision 并完成指纹与许可审查，否则明确标记该 profile 不可用。
- `rag-bge-reranker-v2-m3`：缺失；不得创建占位权重或虚构摘要。若要声明 `rag`，必须安装固定 revision 并完成指纹与许可审查，否则明确标记该 profile 不可用。

## 许可审查矩阵

| 对象 | 类别 | 存在状态 | 声明许可 | 审查状态 | 发布决定 | 优先级 |
| --- | --- | --- | --- | --- | --- | --- |
| `chat-qwen3-14b-q4-k-m` | `public_upstream_model` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P0` |
| `vision-qwen3-vl-4b` | `public_upstream_model` | `present` | `Apache-2.0` | `pending_review` | `blocked` | `P1` |
| `vision-qwen2-5-vl-7b` | `public_upstream_model` | `present` | `Apache-2.0` | `pending_review` | `blocked` | `P1` |
| `rag-qwen3-embedding-0-6b` | `public_upstream_model` | `missing` | `Apache-2.0` | `pending_review_missing_asset` | `blocked` | `P2` |
| `rag-bge-reranker-v2-m3` | `public_upstream_model` | `missing` | `Apache-2.0` | `pending_review_missing_asset` | `blocked` | `P2` |
| `matcurvs-axis-yolo` | `project_adapted_upstream_checkpoint` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P1` |
| `matcurvs-legend-yolo` | `project_adapted_upstream_checkpoint` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P1` |
| `project-foreground-hybrid` | `project_trained_checkpoint` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P1` |
| `project-instance-router` | `project_trained_checkpoint` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P1` |
| `evidence-fusion-ranker-v3` | `project_trained_json_model` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P1` |
| `curve-connection-scorer-v1` | `project_trained_json_model` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P1` |
| `band-gap-rf-model` | `project_trained_artifact` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P1` |
| `band-gap-rf-metadata` | `model_metadata_artifact` | `present` | `UNVERIFIED` | `pending_review` | `blocked` | `P1` |
| `official-matcurvs-foreground` | `not_bundled_asset` | `not_bundled` | `未记录` | `pending_source_and_license` | `not_admitted` | `scope_conditional` |
| `official-matcurvs-subfigure` | `not_bundled_asset` | `not_bundled` | `未记录` | `pending_source_and_license` | `not_admitted` | `scope_conditional` |
| `paddleocr-pp-lcnet-x1-0-textline-ori` | `external_component_cached_model` | `runtime_cache` | `未记录` | `pending_review_unregistered_cache` | `blocked` | `P1` |
| `paddleocr-pp-ocrv5-server-det` | `external_component_cached_model` | `runtime_cache` | `未记录` | `pending_review_unregistered_cache` | `blocked` | `P1` |
| `paddleocr-pp-ocrv5-server-rec` | `external_component_cached_model` | `runtime_cache` | `未记录` | `pending_review_unregistered_cache` | `blocked` | `P1` |

主要审查规则：

- Manifest 中的 SPDX 声明只是线索，不能自动视为许可批准。
- 源码许可证不自动覆盖模型权重、训练数据或 PaddleOCR 缓存权重。
- 公开上游模型按固定 revision 保存模型卡、许可证、商业使用和再分发条款以及署名要求。
- 项目训练模型同时审查预训练 backbone、训练数据、合成数据和 checkpoint 再分发条款。
- 官方 MatCurvs 权重未随仓库提供时，不得声明已复现官方权重；当前项目训练权重和启发式链路必须与官方复现口径分开。

## 发布准入

| Profile | 要求资产 | 存在 | 缺失 | 路径未闭合 | 摘要门禁失败 | 许可未批准 | 当前决定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `chat` | 1 | 1 | 0 | 1 | 0 | 1 | `blocked_path_and_license` |
| `full_demo` | 11 | 11 | 0 | 9 | 2 | 11 | `blocked_path_and_license` |
| `project_models` | 8 | 8 | 0 | 6 | 0 | 8 | `blocked_path_and_license` |
| `rag` | 2 | 0 | 2 | 2 | 2 | 2 | `blocked_missing_asset_and_license` |
| `official_matcurvs_reproduction` | 2 | 0 | 2 | 2 | 2 | 2 | `blocked_not_bundled_and_license` |

准入门禁：

- `asset_present`：所需资产在选中的定位器上存在。
- `path_contract_satisfied`：定位器解析到批准的部署模型根内，或属于直接存在的项目相对资产；不得使用未管理符号链接或回退别名。
- `approved_digest_verified`：当前内容指纹与批准的参考摘要一致；只观测到目录哈希但没有批准值时，不通过本门禁。
- `license_evidence_approved`：已针对固定上游 revision 或训练数据谱系审核许可、商业使用和再分发证据。
- `attribution_notice_ready`：所需署名与 NOTICE 材料已经准备并随发布附带。
- `manifest_registered`：资产及批准摘要已经登记到审核后的 Manifest。

规则：

- 文件存在或历史上推理成功，不等于通过发布准入。
- 指向未管理外部根的仓库符号链接只允许用于本地诊断，不得用于发布声明。
- 回退路径不是 Manifest 的规范路径；发布前必须确定唯一权威路径。
- 缺失的可选 profile 不得伪造；未安装并审核资产时，必须明确声明该 profile 不可用。
- 官方 MatCurvs 复现声明必须使用已授权且匹配声明摘要的官方制品；当前项目训练 checkpoint 和启发式链路不能替代该声明。
- 源码许可证不自动覆盖模型权重、训练数据或运行时缓存权重。
- 每个被声明的 profile 必须让全部所需资产通过全部准入门禁，否则 `release_ready` 保持 `false`。

## 关闭顺序

1. 固定发布声明范围：确认需要 `chat`、`full_demo`、`project_models`、`rag` 还是 `official_matcurvs_reproduction`，不允许用未声明 profile 代替。
2. 统一路径：为 7 个外部符号链接资产建立批准的部署模型根；为 2 个回退路径资产选择唯一规范路径；为两个目录模型补充批准的目录树摘要。
3. 完成许可审查：按资产类别补齐 upstream revision、训练数据 lineage、商业使用、再分发、署名和 NOTICE 证据；未批准前状态保持 `pending_review`。
4. 处理可选和范围资产：RAG 两个模型若不在范围内则显式标记 `rag=unavailable`；官方 MatCurvs 两个权重保持范围外，除非取得授权并匹配摘要。
5. 登记运行时缓存：把 3 个 PaddleOCR 缓存权重及其摘要、来源和许可纳入统一清单。
6. 重跑 WP6.1、WP6.2 和 WP6.3；只有所有声明 profile 的所有门禁通过，才允许 WP7 将发布状态改为可审核。

## 当前阻断项

- `approved_digest_verified`：9 个对象未通过。
- `asset_present`：4 个对象未通过。
- `attribution_notice_ready`：18 个对象未通过。
- `license_evidence_approved`：18 个对象未通过。
- `manifest_registered`：5 个对象未通过。
- `path_contract_satisfied`：16 个对象未通过。

## 机器可读文件

- `docs/release/stage20/model_asset_governance_matrix.json`
- `docs/release/stage20/wp6_model_dependencies/wp6_3_path_governance.json`
- `docs/release/stage20/wp6_model_dependencies/wp6_3_license_review_matrix.json`
- `docs/release/stage20/wp6_model_dependencies/wp6_3_release_admission_policy.json`
- `docs/release/stage20/wp6_model_dependencies/wp6_3_acceptance.json`

## 复现与验证

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_asset_governance.py --overwrite --json
"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage20_wp6_asset_governance.py
```

## 边界

本报告是资产治理和准入方案，不替代权利人许可审查，也不代表模型权重已经完成发布授权。模型权重、Manifest、配置、数据、服务均未修改；`release_ready` 保持 `false`。
