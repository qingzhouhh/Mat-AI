# Stage 20 WP6.6：最终收口复验（只读）

- 生成时间：`2026-12-29T00:48:46+00:00`
- 状态：`wp6_6_closeout_complete_release_blocked`；`ok=true`；`wp6_6_closeout_complete=true`。
- 发布状态：`release_ready=false`；`release_manifest=false`；未进入 WP7。
- 审计范围：核对 WP6.1–WP6.5 的状态、数量、许可、profile、阻断项、自摘要和制品 SHA-256；不重新计算模型权重，不创建环境，不下载依赖或数据，不运行训练或 Holdout。

## 1. 当前结论

本轮共执行 `24` 项收口检查，失败 `0` 项。这一结果只说明 WP6 证据链内部一致，不等于正式发布通过。

- 统一资产：`108` 项；已核验指纹 `104` 项；缺失 `4` 项。
- 模型资产：`18` 项；存在 `14` 项；缺失 `4` 项。
- 发布许可：整体审查对象 `29` 项；模型审查对象 `18` 项；已批准发布 `0` 项。
- 发布 profile：`5` 个；准入 `0` 个；阻断 `3` 个；排除 `2` 个。
- 发布阻断：`18` 项；阻断正式发布 `16` 项；强制保留项 `7` 项。

## 2. 各阶段状态

| 阶段 | 范围 | 状态 | 报告 / 完成值 | release_ready |
| --- | --- | --- | --- | --- |
| `WP6.1` | 模型资产审计 | `wp6_1_model_asset_audit_complete` | `docs/release/stage20/wp6_model_dependencies/wp6_1_model_asset_audit.json` / `True` | `False` |
| `WP6.2` | 运行时依赖审计 | `wp6_2_runtime_dependency_audit_complete_reproducibility_blocked` | `docs/release/stage20/wp6_model_dependencies/wp6_2_runtime_dependency_audit.json` / `True` | `False` |
| `WP6.3` | 模型资产治理 | `wp6_3_governance_plan_complete_release_blocked` | `docs/release/stage20/wp6_model_dependencies/wp6_3_acceptance.json` / `True` | `False` |
| `WP6.4.5` | 运行环境可复现性最终审计 | `partially_verified` | `docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json` / `True` | `False` |
| `WP6.5` | 发布资产治理与候选完整性审计 | `blocked` | `docs/release/stage20/wp6_model_dependencies/wp6_5_acceptance.json` / `True` | `False` |

说明：WP6.4.5 的 `ok=false` 和 `partially_verified` 来自已知的 `sse-starlette` 版本差异；WP6.6 保留该阻断，不把它改写成通过。WP6.5 的 `ok=true` 表示资产治理审计完成，发布状态仍为 `blocked`。

## 3. 跨阶段一致性

| 检查 | 结果 |
| --- | --- |
| `acceptance_manifest_hashes_aligned` | `true` |
| `artifact_references_valid` | `true` |
| `authoritative_inputs_present` | `true` |
| `json_inputs_parseable` | `true` |
| `mandatory_blockers_preserved` | `true` |
| `output_paths_disjoint_from_inputs` | `true` |
| `read_only_boundaries_preserved` | `true` |
| `release_flags_fail_closed` | `true` |
| `stage_checks_passed` | `true` |
| `stage_completion_flags_consistent` | `true` |
| `wp6_1_to_wp6_3_asset_counts_consistent` | `true` |
| `wp6_3_detail_summaries_consistent` | `true` |
| `wp6_3_to_wp6_5_model_set_consistent` | `true` |
| `wp6_4_5_technical_evidence_consistent` | `true` |
| `wp6_5_blocker_counts_consistent` | `true` |
| `wp6_5_candidate_binding_consistent` | `true` |
| `wp6_5_component_digests_valid` | `true` |
| `wp6_5_cross_digests_consistent` | `true` |
| `wp6_5_inventory_counts_consistent` | `true` |
| `wp6_5_license_matrix_fail_closed` | `true` |
| `wp6_5_model_bindings_consistent` | `true` |
| `wp6_5_profile_summary_consistent` | `true` |
| `wp6_5_profiles_trace_wp6_3_decisions` | `true` |
| `wp6_5_summary_consistent` | `true` |

关键口径：WP6.1 的 13 个登记模型与 WP6.3 路径表逐个一致；WP6.3 的 18 个许可对象与 WP6.5 的 18 个模型资产集合一致；WP6.5 的模型、许可、profile、阻断矩阵和候选绑定之间没有计数漂移。

## 4. Profile 与核心阻断

| Profile | 先前决定 | 本轮范围决定 | 准入 | 阻断 | 排除 |
| --- | --- | --- | --- | --- | --- |
| `chat` | `blocked_path_and_license` | `blocked` | `false` | `true` | `false` |
| `full_demo` | `blocked_path_and_license` | `blocked` | `false` | `true` | `false` |
| `project_models` | `blocked_path_and_license` | `blocked` | `false` | `true` | `false` |
| `rag` | `blocked_missing_asset_and_license` | `excluded_unavailable` | `false` | `false` | `true` |
| `official_matcurvs_reproduction` | `blocked_not_bundled_and_license` | `excluded_out_of_scope` | `false` | `false` | `true` |

强制保留的既有阻断：

| ID | 状态 | 标题 |
| --- | --- | --- |
| `sse_starlette_version_mismatch` | `blocked` | Agent CUDA 环境的 sse-starlette 版本与锁文件不一致 |
| `clean_rebuild_not_verified` | `blocked` | 干净环境重建尚未验证 |
| `gpu_integrity_not_verified` | `blocked` | GPU 完整性尚未复验 |
| `independent_human_holdout_missing` | `missing` | 没有独立且已授权的人工真值 Holdout |
| `formal_release_manifest_missing` | `blocked` | 缺少正式发布 Manifest |
| `verified_rollback_missing` | `blocked` | 缺少经过验证的真实回滚 |
| `data_production_authorization_incomplete` | `requires_authorization` | Materials Project、JARVIS 与 Starrydata2 的生产使用授权尚未完成 |

## 5. 证据与制品

- 权威输入文件：`34` 个。
- 阶段引用的 SHA-256 条目：`40` 条，覆盖 `25` 个唯一文件；通过 `40` 条，失败 `0` 条。
- WP6.5 组件自摘要：全部 `7` 项通过交叉核对。
- 历史文件：`WP6.1–WP6.3` 的旧收口报告保持原样，不作为当前 6.6 结论；旧报告中对后续索引文件的过期摘要仅作为历史漂移记录。
- 历史过期引用数：`3`（不影响当前证据链核验）。

## 6. 下一步

1. 在受控环境中处理 `sse-starlette` 版本差异并完成干净环境重建。
2. 补齐许可证据、第三方声明、项目模型训练谱系和数据生产授权。
3. 完成独立授权 Holdout、真实回滚和 GPU 完整性复验后，再由 WP7 创建正式 Release Manifest。

本轮在 WP6.6 收口完成后暂停，不进入 WP7。
