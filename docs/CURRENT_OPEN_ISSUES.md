# Mat-AI 当前未关闭问题清单

快照日期：2026-12-31（UTC）
适用范围：本地 Studio、Agent、MCP、离线模型评估与数据治理  
文档职责：本页汇总当前仍需关注的问题和真实边界，不替代历史审计。`docs/audit/` 下的冻结审计与历史快照保持只读。

## 1. 先看结论

- 本地 Studio 和 7 个 MCP Server / 44 个工具可以运行；最近 Studio 功能样例覆盖 9/9 入口。
- 最近 12 域实测报告中的 Job → Artifact 关联、非法化学式尾随字符、明显语料外检索三项已经关闭。
- Dense 索引已完成治理级校验和默认路径切换；构建与运行时继续检查有限性、维度、零向量、Metadata 和 Chunk ID 一致性，异常索引会明确降级到 BM25。
- Tool Lab 的写工具确认门槛已同时在 API 和 Worker 生效；未显式确认的请求不会进入工具实现，`/v1/jobs` 直接提交也不能绕过。
- 当前最主要的功能缺口是曲线自动坐标校准，尤其是 Y 轴与复杂/小尺寸图表；系统目前会如实返回 `degraded` 或 `needs_review`。
- 当前主要阻断来自许可、独立评测、人工审核和训练授权，不属于普通软件缺陷，不能用改阈值或补默认值绕过。

## 2. 最近已关闭

| ID | 问题 | 当前处理 | 复核证据 |
| --- | --- | --- | --- |
| `FIX-01` | Worker 注册的 Artifact 无法通过 `/v1/artifacts?job_id=...` 关联查询 | Worker 强制写入当前 `job_id`，并拒绝调用方伪造其他 Job | `agent/worker.py`、`agent/tests/test_artifact_job_filter.py`，定向测试通过 |
| `FIX-02` | `LiFePO4@` 等非法尾随字符被静默忽略 | 化学式解析改为严格校验，非法字符返回 `invalid_formula` | `mcp_servers/structure.py` 只读调用复核 |
| `FIX-03` | 明显语料外查询仍返回无关文献 | 增加实体校验与“词面覆盖 + Reranker”保守拒答；命中时返回 `needs_review` / `out_of_corpus` | `mcp_servers/literature.py`、`agent/tests/test_literature_retrieval.py`，定向测试通过 |
| `FIX-04` | Tool Lab 的 `document_json` 上传字段未解析 | Worker 增加上传字段解析，修复后实时调用命中文献片段 | 最近 Studio 功能样例报告与回归测试 |
| `FIX-05` | Dense 索引可被直接加载，非有限向量、零向量、维度或 Chunk 对应错误没有运行时门禁 | 构建和加载统一校验；异常抛出稳定原因码，文献检索明确降级到 BM25；索引文件替换会使语义组件缓存失效；缓存键纳入索引文件身份 | `agent/semantic_retrieval.py`、`mcp_servers/literature.py`、`agent/tests/test_wp10_7_rag_retrieval.py`、`agent/tests/test_wp8_fault_injection.py` |
| `FIX-06` | `/v1/tools/run` 可直接调用 ELN 等受确认保护的写工具 | API 对未确认请求返回 `409 confirmation_required` 且不创建 Job；Worker 二次检查，确认前不调用工具函数；Studio 工具实验室增加显式确认框 | `agent/api.py`、`agent/worker.py`、`web/studio.html`、`agent/tests/test_worker_contracts.py`、`agent/tests/test_tool_contracts.py` |
| `FIX-07` | 默认 Dense 索引含 3,797 条非有限向量，且与当前 BM25 Chunk 映射不一致 | 健康隔离索引通过治理级校验后原子切换为默认索引，原损坏目录完整保留；在线复验达到 `hybrid_full` | [Dense 索引恢复记录](audit/wp10_7_dense_index_recovery_20261231T022410Z/DENSE_INDEX_RECOVERY.md)、Job `job_490e4236d6de42dfa15d` |

## 3. 当前未关闭

| ID | 状态 | 优先级 | 问题 | 当前边界或下一步 |
| --- | --- | --- | --- | --- |
| `UX-01` | open | P1 | Research Workbench 把“结果摘要省略完整 `items`”标成 `aggregation.complete=false`，前端提示可能被理解为证据丢失 | 拆分“摘要截断”和“证据分区不可用”；当前 Artifact、事件和结果均可正常读取 |
| `CUR-01` | restricted | P1 | 自动坐标校准在小型合成图和复杂真实图中仍可能失败；Y 轴可信数值刻度稀缺，log/非均匀刻度未覆盖 | 保持像素坐标和 `needs_review`，补充独立 Y 轴、非均匀与 log 轴基准后再提升能力 |
| `RAG-01` | blocked | P1 | 没有独立人工 Relevance Gold，检索候选只能作为 Controlled Reference | 审核 `WP10_7_2_ANNOTATION_QUEUE.json`；完成人工审核前不报告真实 Recall/NDCG 或晋级生产 |
| `RAG-02` | pending_review | P2 | 明显语料外查询已有保守拒答，但一般 OOD 阈值尚未校准 | 使用独立审核集校准 False Accept/False Reject；不得用历史 12 条标题派生查询调阈值 |
| `BG-01` | restricted | P1 | 历史成分级 BandGap RF 仍可预测，但训练和结构路线均未就绪 | 仅允许支持元素、完整特征、通过 Guard 的成分输入；训练许可、19 条标签审核、独立评测和结构配对仍未关闭 |
| `MLIP-01` | blocked | P1 | MACE 权重存在，但运行依赖、隔离环境和来源/许可未闭合 | 获得依赖、环境与外部授权后做隔离推理及物理一致性验证；权重存在不等于服务可用 |
| `DATA-01` | blocked | P1 | Materials Project、JARVIS、Starrydata2 只允许隔离 `local_audit` | 生产访问、训练和再分发需要组件级许可和人工批准；不得静默开放 |
| `PDF-01` | restricted | P2 | 没有独立表格抽取工具，复杂复合 Figure 的 Panel 分割/分类仍可能降级 | 先记录失败类型和人工复核入口；新增表格/复杂 Panel 能力前不宣称为完整 PDF 解析 |
| `VER-01` | pending_human | P2 | 当前环境没有 Chromium/Playwright，Studio 新布局只完成服务端与静态行为验证 | 需要在实际浏览器中做一次桌面和窄屏视觉检查；自动化验证不等于像素级 UI 验收 |
| `REL-01` | blocked | P0 | 正式发布仍为 `release_ready=false`；缺正式 Release Manifest、真实回滚验收、部分模型许可和环境偏差项 | 按 `WP6.6.5` 阻断矩阵逐项关闭；本清单不构成发布或生产切换授权 |
| `PERF-01` | deferred | P3 | 本地规划器仍静态携带 44 工具目录，每次规划约 4.9k 固定输入 tokens | 当前本地模式不产生云端账单，暂不紧迫；出现明显首字延迟或工具扩展到 80–100 个时再做 Meta-Tool 动态发现 |
| `MEM-01` | partial | P2 | SQLite/FTS5 Memory Service、默认关闭的 Worker 上下文集成和受鉴权 opt-in REST 管理入口（状态、候选、审核队列/决策、只读召回预览）已通过专项测试；仍无 Studio Memory 页面、Memory MCP 端点、完整 REST CRUD/历史接口、自动候选提取、统一 Review Store 映射、多用户项目 ACL 和源版本差异检测 | 按 [Agent Memory 架构与 Opt-in 集成初版](AGENT_MEMORY_ARCHITECTURE.md) 继续补齐 Studio/MCP、修订替代撤销历史、Review/Trace 正式联动、ACL 与回退演练；在完整接入前不得宣称生产长期记忆 |
| `CAP-01` | planned | P2 | 阶段 0 的 19 项能力矩阵是历史快照，尚无持续更新的 current capability registry | 从工具注册表、就绪检查、测试和审计报告生成多维状态与 `evidence_refs`，再替换分散的手工统计 |
| `GOV-01` | open | P2 | 阶段 0 与 Phase 5 冻结验收包直接记录 `docs/ARCHITECTURE.md`、`agent/api.py` 等活文件 SHA-256；正常更新文档或 API 会让 4 项历史包检查报 `source digest mismatch` | 保留历史快照，不改写其哈希或测试预期；后续隔离“历史冻结副本”与“当前 live 复验”，或经单独授权生成版本化新证据 |

## 4. BandGap 当前可用性

结论：**可以在明确边界内使用，但不是结构模型，也没有训练或正式发布授权。**

- 可用入口：`predict_property(formula="...", target="band_gap")`。
- 可用条件：化学式可严格解析、元素在 85 个支持元素范围内、11 维成分特征完整、模型权重 SHA-256 匹配。
- 典型结果：2026-12-30 只读实测 `SiO2` 返回 `prediction_available`、`5.362 eV`，同时附带 `composition_only_no_structure_features`、`historical_rf_baseline_only`、`independent_validation_absent` 等警告。
- 拒绝行为：`Ac2O3` 返回 `unsupported_input` 且不调用模型；`HeNe` 返回 `missing_feature`，不会把缺失电负性静默填为默认值。
- 不支持：CIF/晶格/坐标输入、形成能、体积、力、应力；模型不是 DFT 或实验真值。
- 证据与限制详见 [BandGap RF 适用范围](BANDGAP_RF_APPLICABILITY.md)、[WP10.10 最终报告](audit/wp10_10_bandgap_dual_route_20261230T001131Z/WP10_10_FINAL_REPORT.md) 和 [WP10.12 候选验收](audit/wp10_12_candidate_acceptance_20261230T004432Z/WP10_MODEL_OPTIMIZATION_REPORT.md)。

## 5. 任务验证清单在哪里

- [可直接验证的题目](DEMO_VALIDATION_CASES.md)：当前最直接的本地验收题库，共 28 条，包含 19 条工具用例、5 条 Studio 对话用例和 4 条能力边界用例。
- [Studio 与命令行演示手册](STUDIO_AND_CLI_DEMO_GUIDE.md)：把十个 Studio 入口、任务流程图、对话样例、研究工作台、工具实验室及对应 CLI/REST 操作放在同一份演示流程中。
- [机器可读题库](demo_validation_cases.json)：供脚本和回归测试读取，包含输入、预期字段和边界说明。
- [WP8 演示指南](WP8_DEMO_GUIDE.md) 与 [演示指南](DEMO_GUIDE.md)：面向论文、曲线、跨源数据和实验辅助等端到端工作流。
- [Stage 11 单 Agent 科研任务](STAGE11_AGENT_WORKFLOW.md)：固定任务工作流、受控阻断和验收口径。
- [最新 12 域实测报告](audit/wp_live_service_12_domains_20261230T035658Z/WP_LIVE_SERVICE_12_DOMAINS_REPORT.md)：历史现场实测记录，判读时结合本页“最近已关闭”部分。
- [Studio 功能样例报告](audit/studio_ui_and_feature_samples_20261230/FEATURE_SAMPLE_REPORT.md)：当前各 Studio 入口的实际样例与结果。

此前对话中的 `TC-001` 至 `TC-011` 原题没有单独落盘；现有 `demo_validation_cases.json` 是面向当前工具契约和真实入口整理出的可执行题库。

## 6. 历史与专题清单

- [阶段 0 已知问题](audit/known_issues.md)：2026-12-24 的历史快照，保留用于审计，不代表当前仍全部未关闭。
- [阶段 0 能力矩阵](roadmap/phase0/MAT_AI_CAPABILITY_MATRIX.json)：19 项能力的历史机器可读快照；不是实时能力总账。
- [WP7 已知限制](KNOWN_LIMITATIONS.md)：正式发布阻断与科学证据边界快照。
- [技术债与阻断](roadmap/phase0/MAT_AI_TECH_DEBT.md)：`TD-01` 至 `TD-16` 的治理层技术债。
- [WP10.2 模型优化优先级](audit/wp10_2_optimization_priority_20261229T122322Z/WP10_2_OPTIMIZATION_PRIORITY.md)：MatCurvs 模型能力优化排序。
- [WP10.6 轴校准数据缺口](audit/wp10_6_axis_calibration_v2_20261230T080433Z/AXIS_CALIBRATION_DATA_GAPS.md)。
- [WP10.7 RAG 数据缺口](audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_2_DATA_GAPS.md)。
- [WP10.9 BandGap 训练就绪报告](audit/wp10_9_bandgap_data_governance_20261229T192324Z/WP10_9_5_TRAINING_READINESS_REPORT.md)。

## 7. 维护规则

1. 新问题必须写明可复核证据、当前状态和关闭条件。
2. 修复后先保留历史审计，再在本页标记关闭并引用测试或实时证据。
3. `degraded`、`needs_review`、`blocked` 不得为了“清单变绿”而改成成功。
4. 清理记录完成不等于科学准确性、训练授权、生产切换或正式发布通过。
