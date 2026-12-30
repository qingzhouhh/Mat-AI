# Stage 20 WP6.5：发布资产绑定预检

- 状态：`blocked`；`release_ready=false`；不是正式 Release Manifest。
- 统一资产审计：`108` 项；模型绑定：`18` 项。
- 发布阻断：`18` 项；强制保留项：`7` 项。

## Profile 预检结果

| Profile | 结果 | 剩余门禁 |
| --- | --- | --- |
| `chat` | `blocked` | attribution_notice_ready、license_evidence_approved、path_contract_satisfied |
| `full_demo` | `blocked` | approved_digest_verified、attribution_notice_ready、license_evidence_approved、path_contract_satisfied |
| `project_models` | `blocked` | attribution_notice_ready、license_evidence_approved、path_contract_satisfied |
| `rag` | `excluded_unavailable` | approved_digest_verified、asset_present、attribution_notice_ready、license_evidence_approved、path_contract_satisfied |
| `official_matcurvs_reproduction` | `excluded_out_of_scope` | approved_digest_verified、asset_present、attribution_notice_ready、license_evidence_approved、manifest_registered、path_contract_satisfied |

## 主要输出

- 完整中文审计：[WP6_5_ASSET_GOVERNANCE_AUDIT.md](WP6_5_ASSET_GOVERNANCE_AUDIT.md)
- 统一清单：`wp6_model_dependencies/wp6_5_unified_asset_inventory.json`
- 模型与运行绑定：`wp6_model_dependencies/wp6_5_model_runtime_binding.json`
- 许可与权限矩阵：`wp6_model_dependencies/wp6_5_license_permission_matrix.json`
- 历史证据绑定：`wp6_model_dependencies/wp6_5_historical_evidence_binding.json`
- 阻断矩阵：`wp6_model_dependencies/wp6_5_release_blocker_matrix.json`
- 候选完整性审计：`wp6_model_dependencies/wp6_5_release_candidate_audit.json`

制品摘要清单：`wp6_5_artifact_manifest.json`。

所有 profile 均未准入；本轮不创建正式 Release Manifest，不进入 WP7。
