# MAT-AI ROADMAP 1.0 Phase 5：平台与发布离线预检报告

生成时间：`2026-12-30T09:08:03Z`

## 结论

- Phase 5 离线预检完成：`true`。
- Phase 5 全量完成：`false`。当前只执行了只读服务存在性探针；没有发现运行中服务，因此未执行 API/Worker/MCP/Workbench 协议验收，也未执行隔离部署或真实回滚。
- 实时服务已验证：`false`；隔离部署已验证：`false`；真实回滚已验证：`false`。
- 只读服务存在性探针已执行：`true`；发现运行服务：`false`；HTTP/MCP 协议请求已执行：`false`。
- 正式 Release Manifest 已创建：`false`；发布就绪：`false`；生产晋级/WP11：`false` / `false`。
- 整个 ROADMAP 1.0 未完成：`roadmap_complete=false`。

本报告绑定现有证据并检查离线门禁；仅执行本地进程、监听端口和内核 socket 存在性快照，不启动、停止、重启或调用服务，也不修改生产、模型、数据或环境。

## 发布前置矩阵

| 门禁 | 状态 | 通过 | 主要阻断原因 |
| --- | --- | --- | --- |
| `source_baseline_integrity` | offline_tested | yes | — |
| `mcp_and_workbench_contract` | contract_verified | yes | — |
| `historical_clean_rebuild` | offline_tested | yes | — |
| `historical_gpu_bounded_inference` | offline_tested | yes | — |
| `live_service_acceptance` | requires_live_service | no | no_running_service_detected, local_stack_not_started, api_health_and_ready_not_verified |
| `isolated_deployment_rehearsal` | requires_isolated_deployment_authorization | no | isolated_deployment_not_authorized_or_executed, historical_clean_rebuild_is_not_current_deployment, formal_release_manifest_missing |
| `real_rollback_verification` | requires_real_rollback_authorization | no | real_rollback_not_executed, rollback_preflight:candidate_workspace_dirty, rollback_preflight:formal_release_manifest_missing |
| `g7_scientific_validation` | external_dependency | no | g7_ready_false, g7:real-world per-image rights are not verified, g7:human Gold dataset remains unmaterialized |
| `g9_candidate_acceptance` | blocked | no | g9_candidate_acceptance_failed, g9_accepted_candidate_count:0, g9:training_license_review_required |
| `data_production_authorization` | external_dependency | no | production_data_authorization_missing, service_exposure_approval_missing, data_access_remains_local_only |
| `model_family_release_admission` | blocked | no | no_model_family_production_approved, production_approved_family_count:0, production_promotion_allowed_false |
| `release_candidate_binding` | blocked | no | candidate_blocker:candidate_working_tree_dirty, candidate_blocker:required_asset_missing, candidate_blocker:required_asset_digest_not_verified |
| `formal_release_manifest` | blocked | no | open_release_gate:live_service_acceptance, open_release_gate:isolated_deployment_rehearsal, open_release_gate:real_rollback_verification |

通过项仅表示来源可读、MCP/Workbench 静态契约一致或历史证据可复核。`offline_tested` 和 `contract_verified` 都不会被提升为 live、部署、回滚、科学或生产验证。

## 基线核对

- WP6.6.5 发布阻断：18 项，未关闭 15 项；其中正式发布阻断 13 项，核心 Agent 阻断 1 项。
- 强制保留门禁：7 项，未关闭 5 项。
- WP8 未关闭行动：15 项。
- 发布 profile：5 个，准入 0、阻断 3、排除 2。
- 模型族：4 类，生产批准 0 类。
- G7、G9 和外部数据生产授权均未关闭；Stage 8 开放门禁保持 `current_release_audit, evidence_fusion_live_holdout, rollback_validation`。

## 环境、GPU 与科学证据边界

- WP6.6.2 四个 profile 的干净重建证据为历史实测，可作为离线输入；本轮未重新创建环境，也不等于当前隔离部署通过。
- WP6.6.3 的历史 GPU 完整性与有界模型推理证据可用，但 `scientific_accuracy_independently_verified=false`，且本轮未复跑 GPU 探针。
- WP9.2 仅形成分层 Independent Reference Benchmark；`g7_ready=false`，Synthetic/Agreement/Consistency 不能替代 Human Gold Accuracy。
- WP10.12 保留 BandGap 历史 RF 基线；`g9_candidate_acceptance_passed=false`、`candidate_promoted=false`、`wp11_release_candidate_allowed=false`。

## 服务与 Workbench 静态契约

- MCP 注册表：7 个 Server、44 个工具，与既有 7/44 基线一致。
- Compose 静态拓扑包含 13 个服务；只读解析不代表服务正在运行。
- Workbench 只读路由静态契约：`true`；真实浏览器/API 链路：`live_verified=false`。
- 只读服务存在性探针：`true`；发现运行服务：`false`；协议级 live 探测：`false`。
- 探针状态：`blocked_no_running_service`。未发现匹配服务进程、预期服务监听端口或内核注册的 OCR/Plottracer socket；残留文件或静态清单不会被当作运行服务。

### MCP Server 清单

- `materials-literature`：端口 `8106`，`/mcp`，工具 2 个，`live_verified=false`。
- `materials-property`：端口 `8107`，`/mcp`，工具 6 个，`live_verified=false`。
- `materials-structure`：端口 `8108`，`/mcp`，工具 3 个，`live_verified=false`。
- `materials-calc`：端口 `8103`，`/mcp`，工具 13 个，`live_verified=false`。
- `materials-document`：端口 `8104`，`/mcp`，工具 10 个，`live_verified=false`。
- `matcurvs`：端口 `8105`，`/mcp`，工具 6 个，`live_verified=false`。
- `materials-eln`：端口 `8109`，`/mcp`，工具 4 个，`live_verified=false`。

## 隔离部署与回滚前置条件

- 回滚执行状态：`blocked`；`executed=false`；`actual_rollback_verified=false`。
- 回滚前置条件满足：`false`；生产状态已修改：`false`。
- 当前阻断包括：`candidate_workspace_dirty, formal_release_manifest_missing, previous_stable_release_missing, formal_release_manifest_invalid, previous_stable_release_invalid, v2_workspace_missing, v1_workspace_missing`。
- 缺少正式 Release Manifest、真实上一稳定版本、隔离 V1/V2 制品和单独的真实回滚授权；回滚方案与就绪审计不能代替执行证据。

## 待授权操作

| 授权项 | 范围 | 已完成 |
| --- | --- | --- |
| `AUTH-PHASE5-LIVE` | 对当前已运行服务执行只读live验收；如服务未运行或需要重启，则另行申请启停授权 | no |
| `AUTH-PHASE5-ISOLATED-DEPLOY` | 在独立路径、端口和数据目录进行隔离部署与环境重审 | no |
| `AUTH-PHASE5-ROLLBACK` | 使用真实上一稳定版本与当前候选在隔离环境执行部署和真实回滚 | no |
| `AUTH-PHASE5-MANIFEST` | 仅在G7、G9与全部强制发布门禁关闭后创建正式Release Manifest | no |

本轮未记录任何新授权，也未执行上表操作。如需启动或重启当前服务、在当前运行环境探测端口/进程、下载安装依赖、创建隔离部署或执行真实回滚，必须按具体范围再次申请。

## 未关闭阻断行动

| Blocker | 状态 | 优先级 | 责任工作包 | 标题 |
| --- | --- | --- | --- | --- |
| `WP6_5-BLK-001` | open | P0 | release_governance_special | 模型资产仍通过仓库级符号链接指向未管理外部目录 |
| `WP6_5-BLK-002` | open | P1 | release_governance_special | 两个项目 checkpoint 仍依赖回退路径 |
| `WP6_5-BLK-003` | external_dependency | P1 | release_governance_special | 目录型视觉模型的批准摘要尚未写入 Manifest |
| `WP6_5-BLK-004` | external_dependency | P0 | release_governance_special | 公开上游模型许可与商业/再分发条件未形成批准记录 |
| `WP6_5-BLK-005` | external_dependency | P1 | WP6.6.4 | 项目模型、checkpoint 与训练数据谱系尚未取得再分发授权 |
| `WP6_5-BLK-006` | deferred | P2 | WP6.6.5 | 可选 RAG 模型缺失，rag profile 不能声明可用 |
| `WP6_5-BLK-007` | deferred | P2 | WP6.6.5 | 官方 MatCurvs 权重未提供，官方复现口径已排除 |
| `WP6_5-BLK-008` | open | P1 | release_governance_special | 三个 PaddleOCR 运行缓存权重尚未登记到统一模型 Manifest |
| `WP6_5-BLK-009` | external_dependency | P1 | release_governance_special | PaddleOCR 运行缓存权重缺少独立许可与署名证据 |
| `WP6_5-BLK-011` | open | P0 | WP6.6.1 | Agent CUDA 环境的 sse-starlette 版本与锁文件不一致 |
| `WP6_5-BLK-014` | external_dependency | P1 | WP6.6.4 | 没有独立、已授权的人工真值 Holdout |
| `WP6_5-BLK-015` | open | P0 | subsequent_release_stage | 正式 Release Manifest 尚未创建 |
| `WP6_5-BLK-016` | open | P0 | release_governance_special | 缺少经过验证的真实回滚 |
| `WP6_5-BLK-017` | external_dependency | P0 | WP6.6.4 | Materials Project、JARVIS 与 Starrydata2 的生产使用授权尚未完成 |
| `WP6_5-BLK-018` | open | P1 | release_governance_special | 第三方许可证与 NOTICE/署名材料尚未形成完整发布包 |

## 自动化验证

- 状态：`not_run_at_build`。
- 命令：``。
- 结果：``。
- 核心条件：`{"all_gate_statuses_in_contract": true, "historical_offline_gates_complete": true, "input_evidence_loaded_without_errors": true, "input_files_unchanged_during_build": true, "live_deployment_and_rollback_remain_unverified": true, "live_presence_probe_is_recorded_without_overclaim": true, "mcp_contract_baseline_preserved": true, "model_families_remain_unpromoted": true, "profile_admission_remains_fail_closed": true, "release_and_promotion_remain_blocked": true, "release_manifest_not_created_or_allowed": true, "required_gate_set_exact": true, "seven_mandatory_gates_preserved": true, "wp6_blocker_baseline_preserved": true}`。

## 安全边界

- 启停或重启服务：False。
- 执行只读服务存在性探针：True。
- 执行API/Worker/MCP/Workbench协议级实时探测：False。
- 创建隔离部署或修改当前环境：False。
- 执行真实回滚：False。
- 创建正式Release Manifest：False。
- 安装或升级依赖：False。
- 下载模型或数据：False。
- 训练、微调或修改模型权重：False。
- 修改生产配置、数据库或业务数据：False。
- 修改或重跑MatCurvs Holdout：False。
- Git写操作：False。
- 进入WP9、WP10、WP11或正式部署：False。

## 下一阶段边界

Phase 5 离线预检完成后停止。任何真实 live 验收、隔离部署、环境重审、真实回滚、正式 Release Manifest 或生产晋级都必须另行授权；不得把本报告中的 `offline_tested` 或 `contract_verified` 改写成 `live_verified`、`scientifically_verified` 或 `release_ready=true`。
