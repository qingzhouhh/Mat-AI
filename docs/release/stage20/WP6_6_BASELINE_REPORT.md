# Stage 20 WP6.6.0：阻断项分解与执行基线

- 生成时间：`2026-12-29T01:25:13+00:00`
- 状态：`wp6_6_0_baseline_complete`；`ok=true`；`wp6_6_0_baseline_complete=true`。
- 发布状态：`release_ready=false`；`formal_release_manifest_created=false`；未进入 WP6.6.1 或 WP7。
- 审计范围：只读提取 WP6.5 的 18 项阻断，核对数量与来源，映射责任工作包、授权要求和验收条件。
- 历史 `WP6_6_FINAL_CLOSEOUT` 系列文件仅作为历史记录保留，不作为本轮 WP6.6.0–WP6.6.5 的完成证据。

## 1. 基线统计

- 阻断总数：`18`，ID 唯一：`true`。
- 正式发布阻断：`16`。
- 核心 Agent 阻断：`2`。
- 强制保留阻断：`7`。
- 原始状态分布：`{"blocked": 10, "missing": 3, "requires_authorization": 5}`。
- 规范化执行状态：`{"deferred": 2, "external_dependency": 6, "open": 10}`。
- 来源文件：`27`；来源缺失阻断：`0`。

## 2. 来源一致性

- 计数观测一致：`true`。
- 差异数：`0`。
- 原始阻断记录保留：`true`；每条映射保留完整 `source_blocker`。

| 来源 | `summary.blocker_count` | 状态 |
| --- | ---: | --- |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_acceptance.json` | 18 | `consistent` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_release_blocker_matrix.json` | 18 | `consistent` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_asset_binding_preflight.json` | 18 | `consistent` |
| `docs/release/stage20/wp6_model_dependencies/wp6_5_release_candidate_audit.json` | 18 | `consistent` |
| `docs/release/stage20/wp6_model_dependencies/wp6_6_acceptance.json` | 18 | `consistent` |

## 3. 18 项阻断映射

| 阻断 ID | 原始状态 | 规范化状态 | 风险 | 责任工作包 | 强制 | 摘要 |
| --- | --- | --- | --- | --- | :---: | --- |
| `WP6_5-BLK-001` | `blocked` | `open` | `high` | `release_governance_special` | 否 | 模型资产仍通过仓库级符号链接指向未管理外部目录 |
| `WP6_5-BLK-002` | `blocked` | `open` | `high` | `release_governance_special` | 否 | 两个项目 checkpoint 仍依赖回退路径 |
| `WP6_5-BLK-003` | `requires_authorization` | `open` | `medium` | `release_governance_special` | 否 | 目录型视觉模型的批准摘要尚未写入 Manifest |
| `WP6_5-BLK-004` | `requires_authorization` | `external_dependency` | `critical` | `release_governance_special` | 否 | 公开上游模型许可与商业/再分发条件未形成批准记录 |
| `WP6_5-BLK-005` | `requires_authorization` | `external_dependency` | `high` | `WP6.6.4` | 否 | 项目模型、checkpoint 与训练数据谱系尚未取得再分发授权 |
| `WP6_5-BLK-006` | `missing` | `deferred` | `low` | `WP6.6.5` | 否 | 可选 RAG 模型缺失，rag profile 不能声明可用 |
| `WP6_5-BLK-007` | `missing` | `deferred` | `medium` | `WP6.6.5` | 否 | 官方 MatCurvs 权重未提供，官方复现口径已排除 |
| `WP6_5-BLK-008` | `blocked` | `open` | `high` | `release_governance_special` | 否 | 三个 PaddleOCR 运行缓存权重尚未登记到统一模型 Manifest |
| `WP6_5-BLK-009` | `requires_authorization` | `external_dependency` | `high` | `release_governance_special` | 否 | PaddleOCR 运行缓存权重缺少独立许可与署名证据 |
| `WP6_5-BLK-010` | `blocked` | `open` | `high` | `WP6.6.3` | 否 | 模型 Manifest 与历史推理证据尚未形成 release-bound 记录 |
| `WP6_5-BLK-011` | `blocked` | `open` | `critical` | `WP6.6.1` | 是 | Agent CUDA 环境的 sse-starlette 版本与锁文件不一致 |
| `WP6_5-BLK-012` | `blocked` | `open` | `high` | `WP6.6.2` | 是 | 干净环境重建尚未验证 |
| `WP6_5-BLK-013` | `blocked` | `open` | `high` | `WP6.6.3` | 是 | GPU 完整性尚未复验 |
| `WP6_5-BLK-014` | `missing` | `external_dependency` | `high` | `WP6.6.4` | 是 | 没有独立、已授权的人工真值 Holdout |
| `WP6_5-BLK-015` | `blocked` | `open` | `critical` | `subsequent_release_stage` | 是 | 正式 Release Manifest 尚未创建 |
| `WP6_5-BLK-016` | `blocked` | `open` | `critical` | `release_governance_special` | 是 | 缺少经过验证的真实回滚 |
| `WP6_5-BLK-017` | `requires_authorization` | `external_dependency` | `critical` | `WP6.6.4` | 是 | Materials Project、JARVIS 与 Starrydata2 的生产使用授权尚未完成 |
| `WP6_5-BLK-018` | `blocked` | `external_dependency` | `high` | `release_governance_special` | 否 | 第三方许可证与 NOTICE/署名材料尚未形成完整发布包 |

## 4. 七项强制保留阻断

| 强制 ID | 对应阻断 | 状态 | 责任工作包 | 来源 |
| --- | --- | --- | --- | --- |
| `sse_starlette_version_mismatch` | `WP6_5-BLK-011` | `blocked` | `WP6.6.1` | `docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json` |
| `clean_rebuild_not_verified` | `WP6_5-BLK-012` | `blocked` | `WP6.6.2` | `docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json` |
| `gpu_integrity_not_verified` | `WP6_5-BLK-013` | `blocked` | `WP6.6.3` | `docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json` |
| `independent_human_holdout_missing` | `WP6_5-BLK-014` | `missing` | `WP6.6.4` | `data/reports/stage8/stage8_acceptance.json` |
| `formal_release_manifest_missing` | `WP6_5-BLK-015` | `blocked` | `subsequent_release_stage` | `docs/release/stage20/release_candidate_inventory.json` |
| `verified_rollback_missing` | `WP6_5-BLK-016` | `blocked` | `release_governance_special` | `docs/release/stage20/wp4_rollback/wp4_execution_result.json` |
| `data_production_authorization_incomplete` | `WP6_5-BLK-017` | `requires_authorization` | `WP6.6.4` | `docs/release/stage20/data_source_access_matrix.json` |

## 5. 工作包责任与授权

| 工作包 | 名称 | 主责阻断数 | 关联阻断数 | 授权边界 |
| --- | --- | ---: | ---: | --- |
| `WP6.6.1` | Agent CUDA 环境偏差治理 | 1 | 3 | 默认只读；修改共享环境或创建隔离验证环境前必须获得明确授权。 |
| `WP6.6.2` | 干净环境重建验收 | 1 | 4 | 不得覆盖现有环境；创建临时环境或下载锁文件依赖前必须获得明确授权。 |
| `WP6.6.3` | GPU 完整性与模型推理验收 | 2 | 4 | GPU 完整性复验和实际模型推理必须获得单独授权，不得影响现有服务。 |
| `WP6.6.4` | 数据授权与科学验证阻断治理 | 3 | 4 | 不得提高数据访问级别，不得运行或修改现有 MatCurvs Holdout，审计报告不能代替正式授权。 |
| `WP6.6.5` | 阶段汇总与发布阻断复核 | 2 | 16 | 不得创建正式 Release Manifest，不得进入 WP7。 |
| `release_governance_special` | 发布治理专项 | 8 | 4 | 涉及部署路径、模型清单、第三方分发或回滚的变更均需获得相应授权。 |
| `subsequent_release_stage` | 后续发布阶段 | 1 | 4 | WP6.6 不创建正式 Release Manifest，不进入 WP7。 |

## 6. 验收与授权要点

### WP6_5-BLK-001：模型资产仍通过仓库级符号链接指向未管理外部目录

- 责任工作包：`release_governance_special`；授权：需要授权。
- 根因状态：`confirmed`；外部依赖：`false`。
- 验收：7 个受影响模型全部位于批准的部署模型根，发布声明不依赖仓库级外部符号链接。
- 验收：Manifest、配置和运行时定位器解析到同一个唯一规范路径。
- 验收：迁移后重新计算的大小和 SHA-256 与登记的批准摘要一致。
- 验收：路径解析探针和发布预检通过，且不触发回退路径。

### WP6_5-BLK-002：两个项目 checkpoint 仍依赖回退路径

- 责任工作包：`release_governance_special`；授权：需要授权。
- 根因状态：`confirmed`；外部依赖：`false`。
- 验收：两个 checkpoint 均只有一个规范路径，运行时不再触发回退路径。
- 验收：路径解析日志证明首路径和实际加载路径一致。
- 验收：Manifest 登记的大小与 SHA-256 和实际文件一致。

### WP6_5-BLK-003：目录型视觉模型的批准摘要尚未写入 Manifest

- 责任工作包：`release_governance_special`；授权：需要授权。
- 根因状态：`confirmed_missing_evidence`；外部依赖：`false`。
- 验收：目录遍历规则明确文件包含、排除和符号链接处理方式，并有人工审核记录。
- 验收：两个视觉模型在固定 revision 上生成唯一的目录树 SHA-256。
- 验收：Manifest 记录目录树摘要、摘要规则版本和固定 revision。
- 验收：独立重新计算目录树摘要得到相同结果。

### WP6_5-BLK-004：公开上游模型许可与商业/再分发条件未形成批准记录

- 责任工作包：`release_governance_special`；授权：需要授权。
- 根因状态：`confirmed_missing_evidence`；外部依赖：`true`。
- 验收：5 个公开上游模型均有固定 revision 的许可证据和来源 URL。
- 验收：商业使用、再分发、训练、署名和 NOTICE 要求逐项记录批准结论。
- 验收：批准结论绑定到模型 revision 和资产 SHA-256；条款不允许时保持 fail-closed。

### WP6_5-BLK-005：项目模型、checkpoint 与训练数据谱系尚未取得再分发授权

- 责任工作包：`WP6.6.4`；授权：需要授权。
- 根因状态：`confirmed_missing_evidence`；外部依赖：`true`。
- 验收：8 个受影响模型和 checkpoint 均有 backbone、训练/合成数据及权重许可谱系。
- 验收：训练数据来源、生成方式和授权边界可追溯到具体版本或记录。
- 验收：再分发决定明确；权利链不完整或未获批的资产不得标为可发布。

### WP6_5-BLK-006：可选 RAG 模型缺失，rag profile 不能声明可用

- 责任工作包：`WP6.6.5`；授权：启用前需要授权。
- 根因状态：`confirmed`；外部依赖：`true`。
- 验收：若维持排除，profile 准入结果必须明确记录 rag 为 excluded_unavailable，且不宣称可用。
- 验收：若后续启用，两个模型均有固定 revision、SHA-256、许可证据和真实加载探针。

### WP6_5-BLK-007：官方 MatCurvs 权重未提供，官方复现口径已排除

- 责任工作包：`WP6.6.5`；授权：启用前需要授权。
- 根因状态：`confirmed`；外部依赖：`true`。
- 验收：若维持排除，official_matcurvs_reproduction 不得被声明为可用。
- 验收：若取得官方权重，必须提供授权、固定摘要和真实加载验证结果。

### WP6_5-BLK-008：三个 PaddleOCR 运行缓存权重尚未登记到统一模型 Manifest

- 责任工作包：`release_governance_special`；授权：不需要外部授权。
- 根因状态：`confirmed`；外部依赖：`false`。
- 验收：3 个 PaddleOCR 权重在统一 Manifest 中均有唯一 asset_id、路径、版本和 SHA-256。
- 验收：配置中的运行缓存路径与 Manifest 批准路径一致。
- 验收：独立重算 3 个权重和配置摘要均一致。

### WP6_5-BLK-009：PaddleOCR 运行缓存权重缺少独立许可与署名证据

- 责任工作包：`release_governance_special`；授权：需要授权。
- 根因状态：`confirmed_missing_evidence`；外部依赖：`true`。
- 验收：3 个权重和配置都有适用的许可证原文或固定版本证据。
- 验收：商业使用、再分发、署名和 NOTICE 要求形成明确批准结论。
- 验收：许可证据与权重 SHA-256 绑定；未批准的权重保持不可发布。

### WP6_5-BLK-010：模型 Manifest 与历史推理证据尚未形成 release-bound 记录

- 责任工作包：`WP6.6.3`；授权：需要授权。
- 根因状态：`confirmed`；外部依赖：`false`。
- 验收：发布候选实际使用的每个现有模型都有与当前文件一致的 SHA-256 和配置摘要。
- 验收：每项受控推理记录命令、输入、输出结构、输出摘要、Trace ID、模型摘要和环境锁摘要。
- 验收：缺失或明确排除的模型单独记录，不伪造推理通过。
- 验收：推理失败时输出显式降级原因，不把历史推理结果当作当前发布绑定证据。

### WP6_5-BLK-011：Agent CUDA 环境的 sse-starlette 版本与锁文件不一致

- 责任工作包：`WP6.6.1`；授权：需要授权。
- 根因状态：`confirmed`；外部依赖：`false`。
- 验收：pip show、发行版路径和 sys.path 证明 sse-starlette 来自预期环境，而非 system-site-packages 遮蔽。
- 验收：隔离环境中 sse-starlette 精确为 3.0.2，依赖闭包与 Agent CUDA 锁文件一致。
- 验收：FastAPI、Starlette、AnyIO 兼容性探针和 SSE 接口契约测试通过。
- 验收：API 与 Agent 回归测试通过；修复方案可重复执行并包含回滚步骤。
- 验收：未获授权时原 Agent CUDA 环境保持不变，且不得宣称偏差已修复。

### WP6_5-BLK-012：干净环境重建尚未验证

- 责任工作包：`WP6.6.2`；授权：需要授权。
- 根因状态：`confirmed`；外部依赖：`true`。
- 验收：四个 profile 分别记录 lock_integrity、dependency_resolution、hash_verification、clean_install、import_test、runtime_smoke_test、environment_isolation。
- 验收：在空隔离环境中按锁文件安装并使用 --require-hashes，且不依赖现有系统的项目包。
- 验收：Agent API/MCP/工具、PaddleOCR 和 Plottracer 的关键入口通过运行冒烟。
- 验收：未覆盖现有环境；只有四个 profile 均真实重建通过时，才允许 clean_rebuild_verified=true。

### WP6_5-BLK-013：GPU 完整性尚未复验

- 责任工作包：`WP6.6.3`；授权：需要授权。
- 根因状态：`confirmed`；外部依赖：`false`。
- 验收：重新记录当前 GPU 型号/数量、驱动、CUDA Runtime、PyTorch CUDA 版本、可用性、显存和占用进程。
- 验收：CUDA tensor 创建、CPU/GPU 传输、矩阵运算、同步、CPU/GPU 误差比较和多轮一致性通过。
- 验收：至少一个允许运行的模型完成权重哈希、配置、实际加载、固定输入推理、输出结构和 Trace ID 验证。
- 验收：有界重复推理记录成功率、延迟、显存变化和 CUDA 错误，未发现持续显存增长或服务影响。
- 验收：全部强制检查通过后才允许 gpu_integrity_verified=true；异常时保留显式降级。

### WP6_5-BLK-014：没有独立、已授权的人工真值 Holdout

- 责任工作包：`WP6.6.4`；授权：需要授权。
- 根因状态：`confirmed_missing_evidence`；外部依赖：`true`。
- 验收：WP6.6.4 方案覆盖数据来源与合法使用范围、PDF/Figure/Panel 映射、标注规范和坐标轴/单位/校准。
- 验收：方案明确多标注一致性、冲突仲裁、去重、Paper-group 隔离、Train/Val/Holdout 划分和锁定访问控制。
- 验收：明确 Starrydata2 数值曲线不能直接替代图像级人工真值，伪标签和模型预测不能标为人工真值。
- 验收：现有 MatCurvs Holdout 保持锁定且未被修改或重跑；实际 Holdout 构建/评估需独立授权。

### WP6_5-BLK-015：正式 Release Manifest 尚未创建

- 责任工作包：`subsequent_release_stage`；授权：需要授权。
- 根因状态：`confirmed`；外部依赖：`false`。
- 验收：全部强制阻断均已 verified_resolved 或获得正式例外批准。
- 验收：正式 Release Manifest 绑定实际资产、版本、SHA-256 和环境证据并通过完整性校验。
- 验收：未满足门禁时不得创建正式 Manifest 或用空壳文件绕过门禁。

### WP6_5-BLK-016：缺少经过验证的真实回滚

- 责任工作包：`release_governance_special`；授权：需要授权。
- 根因状态：`confirmed`；外部依赖：`true`。
- 验收：存在真实上一版本发布制品，并验证其资产指纹。
- 验收：在隔离环境中完成部署、回滚、恢复和服务冒烟，记录命令、日志和最终指纹。
- 验收：只有真实回滚执行记录通过时才允许 verified_rollback=true；方案不能代替验证。

### WP6_5-BLK-017：Materials Project、JARVIS 与 Starrydata2 的生产使用授权尚未完成

- 责任工作包：`WP6.6.4`；授权：需要授权。
- 根因状态：`confirmed_missing_evidence`；外部依赖：`true`。
- 验收：Materials Project、JARVIS、Starrydata2 均有官方来源、版本和许可证/使用条款证据。
- 验收：JARVIS 子资源和 Starrydata2 图片/标注权利分开记录，不把单一许可自动扩展到所有组件。
- 验收：生产权限与训练、评估、再分发、外部暴露权限分开判断；证据不足保持 pending_review/unknown。
- 验收：未取得完整 service_exposure_approval 前保持 local_only，且不以配置布尔值代替授权。

### WP6_5-BLK-018：第三方许可证与 NOTICE/署名材料尚未形成完整发布包

- 责任工作包：`release_governance_special`；授权：需要授权。
- 根因状态：`confirmed_missing_evidence`；外部依赖：`true`。
- 验收：固定版本清单覆盖 MatCurvs、PaddleOCR、Plottracer、RapidOCR、llama-server 及其动态库依赖。
- 验收：每个组件包含许可证原文、版权/NOTICE、再分发条件和必要的源码/再链接说明。
- 验收：第三方声明包计算 SHA-256 并绑定到发布制品；未经审核的许可证不得标为已满足。

## 7. 校验结果

- 校验通过：`true`；失败项：`0`。
- `blocker_count_is_18`：`true`
- `blocker_ids_unique`：`true`
- `formal_release_blocking_count_is_16`：`true`
- `core_agent_blocking_count_is_2`：`true`
- `mandatory_blocker_count_is_7`：`true`
- `mandatory_ids_complete`：`true`
- `mandatory_blockers_preserved`：`true`
- `mapping_specs_exact_cover`：`true`
- `all_blocker_source_refs_exist`：`true`
- `source_blocker_count_consistent`：`true`
- `all_blockers_have_owner_work_package`：`true`
- `all_blockers_have_acceptance_criteria`：`true`
- `original_blocker_records_preserved`：`true`
- `authorization_requirements_complete`：`true`
- `normalized_status_values_valid`：`true`
- `no_blockers_resolved_in_baseline`：`true`
- `historical_closeout_preserved`：`true`
- `output_paths_disjoint_from_inputs`：`true`
- `read_only_boundaries_preserved`：`true`

## 8. 未解决项与下一阶段边界

- 当前未解决阻断：`18`；WP6.6.0 未关闭任何阻断。
- 下一步仅等待人工确认 WP6.6.0 基线；不得自动进入 WP6.6.1。
- WP6.6.1 默认只读；修改共享 Agent CUDA 环境或创建隔离环境前必须取得明确授权。
- 本阶段未修改环境、模型、数据、Holdout、生产配置或服务，未创建 Release Manifest，未执行 Git 操作。
