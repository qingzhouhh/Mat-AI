# Stage 20 WP6.6.5：发布阻断项最终复核

生成时间：`2026-12-29T05:40:12+00:00`

## 结论

- WP6.6.0–WP6.6.4 已完成证据汇总，18 项阻断均已映射。
- 3 项在 WP6.6 中验证解除：WP6_5-BLK-010, WP6_5-BLK-012, WP6_5-BLK-013。
- 仍有 15 项阻断；其中正式发布阻断 13 项，核心 Agent 阻断 1 项。
- 7 个强制保留门禁中，2 个已验证解除，5 个仍未通过。
- 当前 `release_ready=false`，未创建正式 Release Manifest，未进入 WP7。

## 已验证解除

| 阻断项 | 证据 | 结果 |
|---|---|---|
| `WP6_5-BLK-010` | WP6.6.3 模型指纹、真实推理与 Trace 记录 | `verified_resolved` |
| `WP6_5-BLK-012` | WP6.6.2 四个 profile 从空环境重建 | `verified_resolved` |
| `WP6_5-BLK-013` | WP6.6.3 GPU/CUDA/模型推理与稳定性验收 | `verified_resolved` |

环境与推理结论：

- 四 profile 干净重建：`True`。
- GPU 完整性复验：`True`。
- WP6.6.4 数据治理审计完成：`True`；但批准生产来源数 `0`。

## 18 项阻断状态

| 阻断项 | 当前状态 | 是否解决 | 原属正式发布阻断 | 责任工作包 |
|---|---|---|---|---|
| `WP6_5-BLK-001` | `open` | no | yes | `release_governance_special` |
| `WP6_5-BLK-002` | `open` | no | yes | `release_governance_special` |
| `WP6_5-BLK-003` | `external_dependency` | no | yes | `release_governance_special` |
| `WP6_5-BLK-004` | `external_dependency` | no | yes | `release_governance_special` |
| `WP6_5-BLK-005` | `external_dependency` | no | yes | `WP6.6.4` |
| `WP6_5-BLK-006` | `deferred` | no | no | `WP6.6.5` |
| `WP6_5-BLK-007` | `deferred` | no | no | `WP6.6.5` |
| `WP6_5-BLK-008` | `open` | no | yes | `release_governance_special` |
| `WP6_5-BLK-009` | `external_dependency` | no | yes | `release_governance_special` |
| `WP6_5-BLK-010` | `verified_resolved` | yes | yes | `WP6.6.3` |
| `WP6_5-BLK-011` | `open` | no | yes | `WP6.6.1` |
| `WP6_5-BLK-012` | `verified_resolved` | yes | yes | `WP6.6.2` |
| `WP6_5-BLK-013` | `verified_resolved` | yes | yes | `WP6.6.3` |
| `WP6_5-BLK-014` | `external_dependency` | no | yes | `WP6.6.4` |
| `WP6_5-BLK-015` | `open` | no | yes | `subsequent_release_stage` |
| `WP6_5-BLK-016` | `open` | no | yes | `release_governance_special` |
| `WP6_5-BLK-017` | `external_dependency` | no | yes | `WP6.6.4` |
| `WP6_5-BLK-018` | `open` | no | yes | `release_governance_special` |

## 7 个强制保留门禁

| 组 | 门禁 | 映射阻断项 | 当前状态 | 已解除 |
|---|---|---|---|---|
| 1 | `sse_starlette_version_mismatch` | `WP6_5-BLK-011` | `open` | no |
| 2 | `clean_rebuild_not_verified` | `WP6_5-BLK-012` | `verified_resolved` | yes |
| 3 | `gpu_integrity_not_verified` | `WP6_5-BLK-013` | `verified_resolved` | yes |
| 4 | `independent_human_holdout_missing` | `WP6_5-BLK-014` | `external_dependency` | no |
| 5 | `formal_release_manifest_missing` | `WP6_5-BLK-015` | `open` | no |
| 5 | `verified_rollback_missing` | `WP6_5-BLK-016` | `open` | no |
| 6 | `data_production_authorization_incomplete` | `WP6_5-BLK-017` | `external_dependency` | no |

仍需保留的主要门禁：

- 共享 Agent CUDA 运行服务尚未切换到干净重建的依赖闭包，`sse-starlette` 环境偏差仍在。
- 独立授权的人工真值 Holdout 尚未建立；现有 MatCurvs Holdout 未解锁、未执行。
- 三个外部数据源未取得生产使用授权；MatCurvs L1 仍为 `access_controlled`。
- 正式 Release Manifest 和真实隔离回滚验证仍缺失。
- 模型、PaddleOCR、第三方组件的许可与 NOTICE 包未完整批准。

## Profile 准入

- profile 总数 5；准入 0；阻断 3；排除 2；决策变化 0。

| Profile | 决策 | 剩余门禁 |
|---|---|---|
| `chat` | `blocked` | `attribution_notice_ready, license_evidence_approved, path_contract_satisfied` |
| `full_demo` | `blocked` | `approved_digest_verified, attribution_notice_ready, license_evidence_approved, path_contract_satisfied` |
| `project_models` | `blocked` | `attribution_notice_ready, license_evidence_approved, path_contract_satisfied` |
| `rag` | `excluded_unavailable` | `approved_digest_verified, asset_present, attribution_notice_ready, license_evidence_approved, path_contract_satisfied` |
| `official_matcurvs_reproduction` | `excluded_out_of_scope` | `approved_digest_verified, asset_present, attribution_notice_ready, license_evidence_approved, manifest_registered, path_contract_satisfied` |

## 证据完整性

- 证据文件 41/41 存在；缺失 0。
- 已记录摘要核对通过 22 项，不一致 0 项。
- 历史 WP6.1–WP6.5、旧 WP6.6 closeout、候选快照和阶段报告均未覆盖。

## 发布判断

- WP6.6 审计完成不等于正式发布通过。
- 当前核心 Agent 平台仍有 1 项核心阻断：共享环境依赖偏差未切换；其余阻断主要影响正式发布、数据生产暴露、第三方许可和独立科学验证。
- 下一步必须由人工确认是否修复隔离环境切换、补充许可/NOTICE、完成数据生产审批并建立独立人工 Holdout；WP6.6.5 不自动进入 WP7。

## 边界

- 未修改模型、权重、数据、权限、Holdout、环境、生产配置或数据库。
- 未下载模型或数据，未训练模型，未执行 Holdout，未创建 Release Manifest，未执行 Git 操作。

## 交付物

| 文件 | SHA-256 |
|---|---|
| `docs/release/stage20/wp6_model_dependencies/wp6_6_5_blocker_matrix.json` | `889f5de570074b6ed96713775678d64ed0b638cf00b0d55568dc7b496faec04d` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_5_evidence_index.json` | `a45405a3d505d9ccbfcb20c65115830c2771e323163b2ab21ad76bf230cc613e` |
| `docs/release/stage20/WP6_6_5_FINAL_REPORT.md` | `not embedded (self digest is in acceptance)` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_5_profile_admission.json` | `2770a4159e9ee4c2dc4a283b4cf3f39bd80f1975ccc5d4a69297ec0d2b7f18e5` |
