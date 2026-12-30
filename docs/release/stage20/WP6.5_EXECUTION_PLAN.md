# Stage 20 WP6.5 执行计划：发布资产绑定预检

- 计划状态：`executed_blocked`；执行结果见 [发布资产治理与候选完整性审计](WP6_5_ASSET_GOVERNANCE_AUDIT.md) 与 [发布资产绑定预检](WP6_5_ASSET_BINDING_PREFLIGHT.md)。
- 前置条件：WP6.4 已确认核心运行环境可复现，外部组件与依赖具有固定版本或镜像摘要。
- 目标：在不创建正式 Release Manifest 的前提下，把每个候选模型资产的路径、摘要、许可、署名、profile 和历史推理证据绑定成可审核记录。
- 发布结论：WP6.5 是发布预检，不授予正式发布权限；完成后仍由 WP7 决定是否能创建正式 Release Manifest。

## 1. 范围

WP6.5 处理 WP6-BLK-001 至 WP6-BLK-010：

- 7 个外部符号链接固定资产的规范路径；
- 2 个回退路径 checkpoint 的规范路径；
- 2 个目录型视觉模型的批准目录树摘要；
- 18 个资产/缓存/未提供对象的许可、商业使用、再分发和 NOTICE 审查；
- 2 个缺失 RAG 模型的“安装或明确排除”决定；
- 2 个官方 MatCurvs 权重的“授权使用或移出范围”决定；
- 3 个 PaddleOCR 运行缓存权重的统一登记；
- 历史模型推理证据与资产摘要、运行环境锁的绑定；
- 5 个声明 profile 的准入结果和明确排除项。

WP6.5 不处理运行依赖锁定（由 WP6.4 负责），不修改权重内容，不训练模型，不运行 Holdout。

## 2. 输入

- [WP6 收口审查](WP6_FINAL_AUDIT.md)
- [wp6_release_blocker_matrix.json](wp6_model_dependencies/wp6_release_blocker_matrix.json)
- [WP6.1 模型资产审计](MODEL_ASSET_AUDIT.md)
- [model_asset_inventory.json](model_asset_inventory.json)
- [WP6.3 模型资产治理](MODEL_ASSET_GOVERNANCE.md)
- [wp6_3_path_governance.json](wp6_model_dependencies/wp6_3_path_governance.json)
- [wp6_3_license_review_matrix.json](wp6_model_dependencies/wp6_3_license_review_matrix.json)
- [wp6_3_release_admission_policy.json](wp6_model_dependencies/wp6_3_release_admission_policy.json)
- `deploy/model_assets.manifest.json`
- WP6.4 产出的环境锁、组件固定记录和干净重建报告
- 上游模型卡、许可证快照、数据集条款、训练谱系和权利人授权记录
- 可归因到固定资产摘要的推理证据

## 3. 计划输出

执行 WP6.5 时生成：

1. `docs/release/stage20/WP6_5_ASSET_BINDING_PREFLIGHT.md`：人工可读的绑定表、许可决定、排除项和残余阻断。
2. `docs/release/stage20/wp6_model_dependencies/wp6_5_asset_binding_preflight.json`：机器可读预检结果。
3. `docs/release/stage20/wp6_model_dependencies/wp6_5_profile_admission_delta.json`：5 个 profile 从 WP6.3 到预检后的逐门禁变化。
4. `docs/release/stage20/wp6_model_dependencies/wp6_5_release_candidate_binding.json`：供 WP7 使用的候选绑定输入；不是正式 Release Manifest。
5. 如存在建议的 Manifest 修改，只输出“建议差异”，不直接覆盖 `deploy/model_assets.manifest.json`。

每条资产绑定至少包含：

- `asset_id`
- `asset_class`
- `profile`
- `canonical_locator`
- `resolved_path_scope`
- `content_sha256` 或 `directory_tree_sha256`
- `upstream_revision` 或 `training_run`
- `license_decision`
- `commercial_use_decision`
- `redistribution_decision`
- `attribution_notice`
- `manifest_registered`
- `inference_evidence_binding`
- `final_claim`: `allowed`、`excluded_unavailable` 或 `blocked`

## 4. 执行步骤

### 4.1 固定发布范围

先明确本轮发布需要哪些 profile：

- `chat`
- `full_demo`
- `project_models`
- `rag`
- `official_matcurvs_reproduction`

每个 profile 必须被标记为“纳入发布声明”或“明确排除”。`axis_ocr_runtime` 不是 Manifest 发布 profile，但 3 个 OCR 缓存权重仍需逐项登记和审查。

### 4.2 统一资产路径

- 为 7 个外部符号链接资产建立批准的部署模型根，禁止仓库级符号链接指向未管理目录。
- 为 `project-foreground-hybrid` 和 `project-instance-router` 选择唯一规范路径，消除回退别名。
- 为两个目录型视觉模型固定目录遍历与哈希规则，把批准摘要绑定到上游 revision。
- 检查 Manifest、运行时配置、启动脚本和发布定位器使用同一路径。

路径变更不得直接覆盖生产配置；先生成候选差异并计算修改前后摘要。

### 4.3 完成许可与数据谱系审查

逐个处理 18 个对象：

- 公开上游模型：固定 revision 的模型卡与许可证快照，明确商业使用、再分发、衍生作品、署名和 NOTICE。
- 项目适配 checkpoint：分别审查上游源码、独立权重许可、适配产物再分发权。
- 项目训练 checkpoint 与小型模型：保留 backbone、训练/合成数据、数据许可和 checkpoint 再分发链。
- band-gap 模型：审查训练数据集条款、引用义务和模型再分发权。
- PaddleOCR 缓存权重：按固定 PaddleOCR/PaddleX 版本审查权重许可，不能从源码许可证直接推导。
- 官方 MatCurvs 权重：取得授权制品并匹配声明摘要，或把官方复现明确移出范围。

任何证据不足项保持 `pending_review`，不得写成“默认允许”。

### 4.4 处理缺失与范围外资产

- `rag-qwen3-embedding-0-6b` 与 `rag-bge-reranker-v2-m3`：安装固定 revision 并完成审查，或记录 `rag=unavailable`。
- `official-matcurvs-foreground` 与 `official-matcurvs-subfigure`：取得授权并匹配摘要，或记录 `official_matcurvs_reproduction=out_of_scope`。
- 不能生成占位权重、伪造摘要，也不能把项目训练 checkpoint 写成官方权重。

### 4.5 绑定推理证据

历史模型推理证据必须同时绑定：

- 资产 ID 与当前内容摘要；
- 固定运行环境锁或镜像摘要（来自 WP6.4）；
- 模型适配器、输入 schema、输出 schema 和预处理版本；
- 推理时间、命令、输入样本标识和输出摘要；
- 降级条件与已知限制。

只有资产摘要、环境摘要和证据互相匹配时，推理证据才可标记为 `release_bound`。WP6.5 不重新执行大规模推理；若必须复跑，只允许批准的小型探针并记录范围。

### 4.6 模拟 profile 准入

对每个 profile 逐项检查六个门禁：

1. `asset_present`
2. `path_contract_satisfied`
3. `approved_digest_verified`
4. `license_evidence_approved`
5. `attribution_notice_ready`
6. `manifest_registered`

结果只能是：

- `admitted`：纳入范围的资产全部通过六项门禁；
- `excluded`：profile 不在本次声明范围，或缺失的可选 profile 已明确标记不可用；
- `blocked`：存在未关闭门禁，并且没有明确排除。

不允许把“文件存在”“历史推理成功”或“许可证待审”当作 `admitted`。

## 5. 验收标准

WP6.5 只有在以下条件全部满足时才能标记完成：

- 18 个审查对象都有明确的本轮决定：`allowed`、`excluded_unavailable` 或 `blocked`；不存在未分类对象。
- 纳入发布的资产全部使用唯一规范路径；外部符号链接和回退路径数为 0。
- 纳入发布的每项资产都有批准的单个文件摘要或目录树摘要。
- 纳入发布的每项资产都有固定上游 revision 或训练谱系、许可决定、商业使用决定、再分发决定和署名/NOTICE。
- 3 个 PaddleOCR 缓存权重已写入统一清单并完成许可审查。
- 3 个 OCR 缓存和任何纳入范围资产的推理证据均与资产摘要、WP6.4 环境锁绑定。
- 5 个 profile 均为 `admitted` 或 `excluded`；不能存在未处理阻断。
- 未批准许可的资产生成结果中 `release_eligible` 必须为 0 或 false。
- 候选绑定 JSON 明确 `release_manifest=false`，不创建正式 Release Manifest。
- 重跑 WP6.1–WP6.3 后数量、状态和摘要一致，相关测试、安全检查及 `git diff --check` 通过。
- `release_ready` 仍由 WP7 判断；禁止为了通过预检而改写状态字段。

## 6. 风险

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 上游模型许可证或再分发条件不明确 | 模型不能进入正式发布 | 标记 `pending_review` 或排除该 profile，不能推断许可 |
| 项目训练 checkpoint 的训练数据谱系缺证据 | 无法证明可再分发 | 回溯训练清单和合成数据来源；证据不足保持阻断 |
| 外部符号链接迁移后 Manifest 与运行时路径不一致 | 加载错误或加载到未批准资产 | 路径表和运行时定位器联合校验 |
| 目录树摘要受无关缓存文件影响 | 摘要频繁变化 | 固定文件集合、排序和忽略规则并版本化 |
| 历史推理证据与当前权重不匹配 | 不能用旧结果证明当前资产 | 按资产摘要与环境锁重新绑定；必要时批准范围内复验 |
| RAG/官方权重被默认认为可用 | 产生虚假能力声明 | 明确记录 unavailable/out_of_scope，并验证输出文案 |
| 预检结果被误当作正式发布 | 绕过 WP7 门禁 | 输出固定 `release_manifest=false`，不修改正式 Manifest |

## 7. 停止条件

出现以下任一情况立即停止并提交缺口：

- 许可证、商业使用、再分发或权重授权证据不足。
- 无法得到唯一规范路径或批准摘要。
- 官方 MatCurvs 权重缺少授权且发布范围仍要求官方复现声明。
- WP6.4 尚未完成，无法把推理证据绑定到固定环境。
- 需要改写正式 Manifest、模型权重或生产服务才能完成预检。
- 资产在摘要计算后发生变化，且变化无法归因。
- 需要大规模下载、重新训练或运行 Holdout。

## 8. 边界

WP6.5 不批准法律权利，不创建正式 Release Manifest，不修改生产模型、配置、数据或服务，不运行 Holdout，不执行 Git commit、push、merge 或 tag。完成后暂停，提交资产绑定表、profile 准入差异和残余阻断，等待人工审核后再决定是否进入 WP7。
