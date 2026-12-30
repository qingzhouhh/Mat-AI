# Mat-AI ROADMAP 1.0 Phase 2 工作流产品化报告

生成时间：`2026-12-30T01:51:33Z`  
性质：离线产品化与隔离测试；未启动服务、未安装依赖、未下载数据或模型、未训练、未修改生产配置、数据库、Holdout 或 Git。

## 结论

- `phase2_core_complete=true`
- `phase2_full_complete=false`
- `roadmap_complete=false`
- `live_service_verified=false`
- `scientifically_verified=false`
- `release_ready=false`

Phase 2 已把四条现有工作流模板统一到同一产品结果信封，并接入 Registry 预检、Verifier、Quality Contract、Trace、Artifact 引用清单和 Review 交接单。没有新建第二套 Job、Trace、Artifact 或 Review 状态库。

## 统一工作流契约

- 产品化工作流模板：4
- 通过现有 PlanValidator 的计划：4/4
- 历史 D01–D04 映射：4
- 统一输出 Schema：`mat-ai/research-workflow-product/v1`
- Registry 逻辑引用预检：`unified_registry.validate_logical_graph`
- Registry 权限边界：预检只校验逻辑身份与父链，不把引用校验当作访问、生产或对外授权
- 质量问题状态：复用 `agent.quality_contract`
- Trace：复用 `TraceBundleBuilder`
- Artifact：仅建立引用清单，不复制、不把路径存在当作哈希验证
- Review：只生成交接单，不创建或审批 Review 记录

## D01–D04 对齐

| 路线 | 产品化适配方式 | 边界 |
| --- | --- | --- |
| D01 论文研究 | `paper_to_knowledge` | 配方草稿与抽取结果仍需人工复核 |
| D02 图谱曲线 | `paper_figures_to_curves` | MatCurvs 仍为 Partial，像素坐标不得冒充真值 |
| D03 多源材料研究 | `multi_source_evidence_qa`，关联 `material_structure_xrd` | 外部数据仍以 local_audit 为限 |
| D04 实验辅助 | 采用现有 `ResearchTaskRunner` 结果的 D04 adapter | 不重复实现电化学/ELN，不自动写入生产 ELN |

## 本轮工程实现

1. 新增 `WorkflowProductizer`，可执行或只读采纳已有工作流结果，不重新执行历史任务。
2. 输入 Registry 逻辑引用先做父链、唯一性、代理标签冒充人工真值等检查；失败时在工具调用前 fail-closed。
3. 输出统一携带 `stage_results`、`verification`、`quality`、`artifact_manifest`、`trace` 和 `review_handoff`。
4. 产品化结果强制保持 `live_service_verified=false`、`scientifically_verified=false`、`production_approved=false`。
5. Artifact 和 Review 只做引用与交接，不改变既有权威存储。

## 自动化验证

- 状态：`passed`
- 命令：`python -m pytest -q agent/tests/test_roadmap_phase1.py agent/tests/test_roadmap_phase2.py agent/tests/test_stage5_orchestration.py agent/tests/test_stage11_workflows.py agent/tests/test_stage11_research_task_execution.py agent/tests/test_stage15_paper_experimental_graph.py agent/tests/test_stage16_materials_alignment.py agent/tests/test_stage18_agent_e2e.py agent/tests/test_artifact_job_filter.py agent/tests/test_review_revision.py agent/tests/test_wp8_quality_contract.py agent/tests/test_wp8_review_api.py agent/tests/test_wp8_trace_api.py agent/tests/test_wp9_scientific_validation.py`
- 结果：`100 passed, 1 warning in 6.16s; full suite: 1412 passed, 2 pre-existing Stage 12 MLIP semantic failures preserved`

## 仍未完成

- 本阶段未新增真实实验数据或合法论文图像；这是一项数据授权与采集工作，不能用测试夹具替代。
- D04 继续通过 ResearchTaskRunner 适配，不是 WorkflowExecutor 的第五个模板。
- MatCurvs 仍缺少独立图像级真值，保持 Partial。
- 没有 live API、Worker、MCP HTTP 或 Workbench 端到端验证。
- Artifact 哈希本轮未由产品化层重新计算；产品化层只保留引用。
- 没有科学准确性验证、模型晋级或发布授权。

## 下一阶段边界

下一阶段是 Phase 3 数据与知识治理：组件级许可、Paper Group 隔离、版本和变更审计。未知权限继续 fail-closed，不得自动进入训练、发布或生产部署。
