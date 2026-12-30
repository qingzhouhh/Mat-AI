# Stage 20 WP0：全项目只读基线审计

生成时间：`2026-12-28T07:42:52+00:00`

本报告只记录 WP0 审计结果，不创建正式 Release Manifest，不修改既有验收报告、业务实现、模型、数据或服务。

## 1. 结论

- 审计状态：`wp0_audit_complete`
- WP0 完成：`true`
- 发布就绪：`false`
- 当前 HEAD：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`（与方案基线一致：`true`）
- 工作树干净：`false`
- 工作树状态项：`200`，逐文件变更状态项：`328`，未跟踪文件：`282`
- Stage 8 未关闭门禁：`3/3`
- Stage 19 正式发布绑定通过门禁：`0/12`
- 正式 Release Manifest：`0`

结论是审计已完成，但发布条件未满足。当前不能把 Stage 14-19 的本地行为验收或 Stage 19 的审计完成状态解释为正式发布通过。

## 2. 当前 Git 基线

| 项目 | 结果 |
| --- | --- |
| 分支 | `main` |
| HEAD | `f2dc0b77d924e49d132d635d701bba7d9723b3c2` |
| HEAD 与方案基线一致 | `True` |
| 暂存变更 | `0` |
| 未暂存变更 | `46` |
| 未跟踪状态项 | `154` |
| 逐文件变更状态项 | `328` |
| 跟踪文件总数 | `274` |
| 未跟踪文件总数 | `282` |
| 删除项 | `0` |
| 冲突项 | `0` |
| `git diff --check` | `True` |

完整状态项和文件摘要见 `stage20_file_inventory.json`。

## 3. Stage 14-19 实现与证据清单

| 阶段 | 状态 | 检查 | 验收报告 | 验收脚本 | 独立文档 | 文档索引 | 脚本索引 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stage 14 | `verified_with_access_boundary` | 9/9 | 有 | 有 | 无 | 无 | 无 |
| Stage 15 | `structural_verified_science_pending` | 6/6 | 有 | 有 | 无 | 无 | 无 |
| Stage 16 | `contract_and_local_audit_verified_science_pending` | 12/12 | 有 | 有 | 无 | 无 | 无 |
| Stage 17 | `read_only_governance_audit_verified_science_pending` | 15/15 | 有 | 有 | 无 | 无 | 无 |
| Stage 18 | `verified_with_explicit_boundaries` | 8/8 | 有 | 有 | 有 | 有 | 有 |
| Stage 19 | `audit_complete_release_blocked` | 8/8 | 有 | 有 | 有 | 有 | 有 |

Stage 14-19 验收报告中 `ok=true` 的比例为 `6/6`，且全部保持 `release_ready=false`。Stage 14-17 缺少与 Stage 18/19 同等级的独立说明文档，且未出现在 `docs/README.md` 与 `scripts/README.md` 的对应索引中；这是文档可发现性缺口，不应通过补写状态字段掩盖。

## 4. Stage 8 三项遗留门禁

| 门禁 | 当前状态 | 阻断原因 | 关闭条件 / 负责 WP |
| --- | --- | --- | --- |
| `current_release_audit` | `needs_review` | official_release_manifest_missing, working_tree_dirty | 建立可审查的发布候选源码、模型、数据、配置和依赖绑定，并重跑与候选一致的验收（WP3） |
| `evidence_fusion_live_holdout` | `requires_live_dataset` | No governance-bound independent Holdout is available for the Evidence Fusion candidate; production keeps the baseline. | 提供与训练隔离、带治理绑定和人工真值的独立 Evidence Fusion Holdout 证据（WP3） |
| `rollback_validation` | `needs_review` | official_release_manifest_missing | 具备当前版本和上一稳定版本后，在隔离环境完成切换、恢复和健康检查；生产回滚另行审批（WP4） |

Stage 8 的 `current_release_audit` 报告记录的变更数可能落后于当前工作树；`evidence_fusion_live_holdout` 没有治理绑定的独立真实 Holdout；`rollback_validation` 只有 `plan_only` 结果。三项门禁均不能由 Stage 18 或Stage 19 的本地行为结果替代。

## 5. Stage 19 十二项发布门禁

| # | 门禁 | 状态 | release_bound | 当前绑定通过 | 主要证据路径 |
| ---: | --- | --- | --- | --- | --- |
| 1 | `code_checks` | `needs_review` | `false` | `false` | `data/reports/stage19/stage19_release_gate_audit.json` |
| 2 | `unit_tests` | `needs_review` | `false` | `false` | `agent/tests` |
| 3 | `mcp_contract_tests` | `needs_review` | `false` | `false` | `deploy/mcp_registry.json`<br>`data/reports/stage7/stage7_acceptance.json` |
| 4 | `agent_e2e_tests` | `local_verified_unbound` | `false` | `false` | `data/reports/stage18/stage18_acceptance.json` |
| 5 | `model_loading` | `partial_local_evidence` | `false` | `false` | `deploy/model_assets.manifest.json`<br>`data/reports/stage8/live_model_acceptance.json` |
| 6 | `real_model_inference` | `local_verified_unbound` | `false` | `false` | `data/reports/stage8/live_model_acceptance.json` |
| 7 | `data_source_and_permissions` | `blocked_for_release` | `false` | `false` | `configs/data_governance/external_sources.v1.json`<br>`data/reports/stage14/stage14_acceptance.json` |
| 8 | `trace` | `local_verified_unbound` | `false` | `false` | `data/reports/stage18/stage18_trace_audit.json`<br>`data/reports/stage8/trace_and_fault_injection.json` |
| 9 | `fault_injection` | `local_verified_unbound` | `false` | `false` | `data/reports/stage8/trace_and_fault_injection.json` |
| 10 | `security_scan` | `scanned_current_worktree_unbound` | `false` | `false` | `scripts/release_security_check.py`<br>`data/reports/stage19/stage19_acceptance.json` |
| 11 | `release_manifest` | `blocked` | `false` | `false` | — |
| 12 | `rollback_verification` | `blocked` | `false` | `false` | `data/reports/stage8/rollback_validation.json`<br>`data/reports/stage19/stage19_rollback_readiness.json` |

当前正式发布绑定通过数为 `0`，发布阻断门禁数为 `12`。12 项门禁均有状态和证据来源，但证据完整性不等于发布通过。

Stage 19 的 `ok=true` 只表示审计完成；WP0 重新按“状态必须是 `verified_release_bound` 且 `release_bound=true`”检查，没有将本地行为证据、测试夹具或未绑定当前候选的旧报告折算为发布通过。

## 6. 缺失的发布资产与阻断

| 资产 | 状态 | 原因 | 负责 WP |
| --- | --- | --- | --- |
| `release_candidate_asset_binding` | `missing` | 尚无非正式 Release Candidate 资产清单 | `WP2` |
| `formal_release_manifest` | `not_created_by_design` | 正式 Release Manifest 数量为 0；须审批后才能创建 | `WP2/WP7` |
| `previous_stable_release` | `missing` | 没有可用于真实回滚验证的上一稳定版本 | `WP4` |
| `isolated_real_rollback_evidence` | `missing` | Stage 19 只有临时 Git 夹具计划验证，actual_rollback_verified=false | `WP4` |
| `evidence_fusion_independent_holdout` | `requires_live_dataset` | 没有治理绑定且与训练隔离的 Evidence Fusion Holdout | `WP3` |
| `external_data_production_authorization` | `requires_authorization` | MP、JARVIS、Starrydata2 目前仅允许本地审计用途 | `WP5` |
| `release_bound_test_aggregate` | `missing` | 现有测试结果属于未提交工作树，未绑定到候选摘要 | `WP3` |
| `portable_model_asset_manifest` | `needs_review` | Stage 19 记录了模型清单兼容性和项目根目录外符号链接问题 | `WP6` |
| `production_rollback_authorization` | `requires_authorization` | 生产回滚未获授权，生产状态不得修改 | `WP4/WP7` |
| `scientific_accuracy_acceptance` | `needs_review` | 本地行为验收不等同于领域科学准确率验证 | `WP7` |

## 7. 方案合理性与实施边界

Stage 20 的分步思路合理：先做只读审计，再建立候选绑定，最后再判断发布就绪。需要保留三项现实约束：

- WP0 不修改既有业务文件；审计入口、测试和报告是本次新增的审计产物。
- 没有独立 Evidence Fusion Holdout 时，Gate B 只能维持阻断，不能把 MatCurvs 锁定 Holdout 或伪标签当作真值。
- 没有上一稳定版本时，WP4 不能把临时 Git 夹具当作真实回滚；先记录阻断，待隔离环境和建议版本就绪后再验证。

因此，Stage 20 完成后仍应保持 `release_ready=false`，直到正式门禁全部满足并取得人工发布审批。

## 8. 建议的 WP1-WP7 执行顺序

| 顺序 | WP | 工作内容 | 前置条件 | 预期产物 |
| ---: | --- | --- | --- | --- |
| 1 | WP1 | Git 变更归属与版本管理审计 | WP0 审计已确认 | 把全部未提交变更按 Stage 14-19、Shared、Other 分类并标记敏感资产 |
| 2 | WP2 | Release Candidate 资产绑定 | WP1 分类完成 | 非正式候选清单、源码/模型/数据/依赖/服务指纹和证据引用；不生成正式 Manifest |
| 3 | WP3 | Stage 8 三项遗留门禁关闭评估 | WP2 完成；真实独立 Holdout 另行提供 | Gate A 绑定评估；Gate B/C 在缺少证据时保持明确阻断 |
| 4 | WP4 | 隔离环境真实回滚验证 | WP2 完成且存在上一稳定版本；隔离环境与回滚窗口获批 | 可复核的切换、恢复和健康检查记录；当前因缺少上一稳定版本预期为阻断 |
| 5 | WP5 | 外部材料数据生产访问权限审计 | 复用现有许可与 Registry 证据 | 外部数据访问矩阵；未确认项保持关闭 |
| 6 | WP6 | 模型资产与依赖完整性审计 | WP2 提供候选清单 | 真实模型、确定性算法、缺失模型与运行依赖分别登记 |
| 7 | WP7 | 最终发布就绪评估 | WP1-WP6 证据已归档 | 最终 readiness 报告、阻断登记和人工审批请求；预期 release_ready=false |

## 9. 复现与边界

复现命令：

```bash
PY="${MATERIAL_AGENT_PYTHON:-python}"
"$PY" scripts/run_stage20_wp0_audit.py --overwrite --json
"$PY" -m pytest -q agent/tests/test_stage20_wp0_baseline_audit.py
```

审计输出仅写入 `docs/release/stage20/`。本次不执行 Git 写操作，不修改 Stage 8-19历史报告，不修改 MatCurvs Train/Validation/Holdout，不训练模型、不下载数据、不启动或停止生产服务，不创建正式 Release Manifest。

本报告的结论是：WP0 审计完成，发布未就绪；下一步应先按 WP1 建立完整变更归属，再进行 WP2 候选资产绑定。
