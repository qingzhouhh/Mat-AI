# WP7.1 Release Candidate 资产冻结

## 结论

已生成非正式本地候选清单。该文件用于把源码、锁文件、模型、数据、服务、验证证据和回滚前提绑定到一个候选摘要，不代表正式发布。

- Candidate ID：`rc-20261229T065704Z-f2dc0b77d924`
- Candidate Digest：`c5b86dc58f18a01192347a187b6ba29e5f7257e1a4dfc792c81adef8c5ef8952`
- Git Commit：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`
- 工作区干净：否
- 资产总数：73
- 已验证文件指纹：0
- 候选阻断项：10
- `official=false`：是
- `release_manifest=false`：是
- `release_ready=false`：是
- Manifest SHA-256：`fac7a3761ea46f45c0324541ab0a17db76c82012df447e3d2497b67c2ee04073`

## 资产类型

| 类型 | 数量 |
| --- | ---: |
| `data` | 4 |
| `data_manifest` | 6 |
| `dataset_control` | 1 |
| `dependency_manifest` | 10 |
| `governance_manifest` | 2 |
| `model` | 13 |
| `rollback_reference` | 1 |
| `runtime` | 2 |
| `runtime_configuration` | 1 |
| `service` | 9 |
| `source_snapshot` | 1 |
| `verification_evidence` | 23 |

## 当前候选阻断

- `candidate_working_tree_dirty`
- `required_asset_missing`
- `required_asset_digest_not_verified`
- `model_authorization_pending_review`
- `dependency_authorization_not_assessed`
- `material_data_not_authorized_for_release`
- `service_runtime_binding_not_probed`
- `release_gates_not_candidate_bound`
- `formal_release_manifest_missing`
- `actual_rollback_not_verified`

## 校验与边界

- Schema/哈希校验：是
- 校验文件数：612
- 候选清单位于 `docs/release/stage20/wp7/`，不覆盖旧 WP2 清单。
- 未创建 `data/release_manifest.json`。
- 未修改模型权重、数据权限、服务配置、MatCurvs Holdout 或 Git 历史。

证据：[docs/release/stage20/wp7/wp7_release_candidate_manifest.json](docs/release/stage20/wp7/wp7_release_candidate_manifest.json)
