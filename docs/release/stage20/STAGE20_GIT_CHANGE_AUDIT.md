# Stage 20 WP1：Git 变更归属与版本管理审计

生成时间：`2026-12-28T08:12:07.013330+00:00`。本报告只读审计当前工作树，不执行暂存、提交、推送、合并、删除或正式发布清单创建。

## 结论

- 审计时工作树：333 项（修改 46、未跟踪 287、已暂存 0、冲突 0）。
- 纳入清单：333 项，其中 2 项是本轮将要生成的 WP1 报告。
- 当前 HEAD：`f2dc0b77d924e49d132d635d701bba7d9723b3c2`；工作树干净：`false`；`diff --check` 通过：`true`。
- 敏感扫描：0 个凭据型命中；本地绝对路径/内部标签命中见下文，均未输出具体值。
- `release_ready` 保持 `false`。WP1 完成只表示变更边界可审查，不代表正式发布通过。

## 变更分类

| 分类 | 文件数 | 阶段范围 | 主要内容 |
| --- | ---: | --- | --- |
| Stage 14 | 9 | Stage 9 + Stage 14 | 材料数据服务、统一查询工具与 MCP 注册 |
| Stage 15 | 6 | Stage 15 | 论文解析、Figure/Panel 与实验数据图 |
| Stage 16 | 5 | Stage 16 | 跨库实体对齐、单位比较与科学边界 |
| Stage 17 | 129 | Stage 4-17 | MatCurvs 优化、数据治理、伪标签与候选冻结 |
| Stage 18 | 39 | Stage 5-18 | Agent 规划、执行、Task、Trace、人工修订与端到端验收 |
| Stage 19 | 9 | Stage 19 | 发布门禁、发布清单、回滚和模型扩展审计 |
| Shared | 117 | Stage 0-12 / 20 | 公共基础设施、前置阶段组件、文档和审计工具 |
| Other | 19 | internal / legacy | 内部计划、临时脚本、历史采集脚本或待人工判断的产物 |

逐文件归属、分类依据、测试、验收证据、SHA-256 和敏感标记见 `stage20_git_change_inventory.json`。

## 关键检查

### 未纳入版本控制的重要代码

清单中有 208 个未跟踪的运行或测试代码文件。它们不能因为“文件存在”就视为已发布；需要随对应阶段边界一起审查后提交。

- `agent/execution/__init__.py`
- `agent/execution/retry_policy.py`
- `agent/execution/timeout_policy.py`
- `agent/execution/tool_executor.py`
- `agent/materials_data_route.py`
- `agent/orchestration/__init__.py`
- `agent/orchestration/runtime.py`
- `agent/paper_experiment_graph.py`
- `agent/paper_stage15_acceptance.py`
- `agent/planning/__init__.py`
- `agent/planning/contracts.py`
- `agent/planning/plan_validator.py`
- `agent/planning/planner.py`
- `agent/planning/references.py`
- `agent/routing/__init__.py`
- `agent/routing/planner_router.py`
- `agent/spectrum_templates.py`
- `agent/stage18_acceptance.py`
- `agent/tests/test_axis_calibration_governance.py`
- `agent/tests/test_curve_count_governance.py`

### 验收报告引用完整性

扫描 Stage 14–19 报告中的 46 个静态文件引用，物理缺失 15 个；其中非预期缺失 14 个，按当前发布状态预期不存在 1 个。

| 来源报告 | 缺失引用 | 可能存在的实际文件 |
| --- | --- | --- |
| `data/reports/stage14/stage14_adapter_inventory.json` | `data/external/raw/jarvis/energy_20261225/jdft_3d-12-12-2022.json` | `data/external/raw/jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip` | 缺失 |
| `data/reports/stage14/stage14_adapter_inventory.json` | `data/external/raw/materials_project/expanded_20261225/summary/summary.json` | `data/external/raw/materials_project/expanded_20261225/summary/summary.jsonl` | 缺失 |
| `data/reports/stage14/stage14_adapter_inventory.json` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_curves.csv` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_curves.csv.gz` | 缺失 |
| `data/reports/stage14/stage14_adapter_inventory.json` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_papers.csv` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_papers.csv.gz` | 缺失 |
| `data/reports/stage14/stage14_adapter_inventory.json` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_samples.csv` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_samples.csv.gz` | 缺失 |
| `data/reports/stage17/stage17_badcase_report.json` | `data/reports/matcurvs_round2/baseline_val_v1/round2_val_samples.json` | `data/reports/matcurvs_round2/baseline_val_v1/round2_val_samples.jsonl` | 缺失 |
| `data/reports/stage17/stage17_badcase_report.json` | `data/reports/matcurvs_round2/integrated_span_filter_val_v3/round2_val_samples.json` | `data/reports/matcurvs_round2/integrated_span_filter_val_v3/round2_val_samples.jsonl` | 缺失 |
| `data/reports/stage17/stage17_holdout_freeze_audit.json` | `data/reports/matcurvs_round2/baseline_train_v1/round2_train_samples.json` | `data/reports/matcurvs_round2/baseline_train_v1/round2_train_samples.jsonl` | 缺失 |
| `data/reports/stage17/stage17_holdout_freeze_audit.json` | `data/reports/matcurvs_round2/baseline_val_v1/round2_val_samples.json` | `data/reports/matcurvs_round2/baseline_val_v1/round2_val_samples.jsonl` | 缺失 |
| `data/reports/stage17/stage17_holdout_freeze_audit.json` | `data/reports/matcurvs_round2/integrated_span_filter_train_v3/round2_train_samples.json` | `data/reports/matcurvs_round2/integrated_span_filter_train_v3/round2_train_samples.jsonl` | 缺失 |
| `data/reports/stage17/stage17_holdout_freeze_audit.json` | `data/reports/matcurvs_round2/integrated_span_filter_val_v3/round2_val_samples.json` | `data/reports/matcurvs_round2/integrated_span_filter_val_v3/round2_val_samples.jsonl` | 缺失 |
| `data/reports/stage17/stage17_starrydata2_candidate_evaluation_set.json` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_curves.csv` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_curves.csv.gz` | 缺失 |
| `data/reports/stage17/stage17_starrydata2_candidate_evaluation_set.json` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_papers.csv` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_papers.csv.gz` | 缺失 |
| `data/reports/stage17/stage17_starrydata2_candidate_evaluation_set.json` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_samples.csv` | `data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials/BatteryMaterials_samples.csv.gz` | 缺失 |
| `data/reports/stage19/stage19_acceptance.json` | `data/release_manifest.json` | `-` | 预期缺失（正式发布尚未创建） |

### 文档引用完整性

扫描文档中的 483 个静态文件引用（已排除 12 个命令输出目标），发现 13 个非输出引用不存在。

| 来源文档 | 缺失引用 | 可能存在的实际文件 | 行号 |
| --- | --- | --- | ---: |
| `docs/MODEL_OPTIMIZATION_STAGE4_CN.md` | `data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.samples.json` | `data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.samples.jsonl` | 159 |
| `docs/MODEL_OPTIMIZATION_STAGE4_CN.md` | `data/model_optimization_pilot/axis_geometry_holdout_v1.samples.json` | `data/model_optimization_pilot/axis_geometry_holdout_v1.samples.jsonl` | 164 |
| `docs/PSEUDO_LABEL_WORKFLOW_CN.md` | `examples/pseudo_labels/train_candidates.json` | `examples/pseudo_labels/train_candidates.jsonl` | 210 |
| `docs/PSEUDO_LABEL_WORKFLOW_CN.md` | `examples/pseudo_labels/validation_candidates.json` | `examples/pseudo_labels/validation_candidates.jsonl` | 200 |
| `docs/PSEUDO_LABEL_WORKFLOW_CN.md` | `examples/pseudo_labels/validation_truth.json` | `examples/pseudo_labels/validation_truth.jsonl` | 201 |
| `docs/RELIABILITY_RETRY_AND_TRANSPORT_CN.md` | `scripts/run_chart.py` | `-` | 219 |
| `docs/STAGE7_END_TO_END_RELEASE_CN.md` | `data/governance/manifest.json` | `-` | 91 |
| `docs/STAGE7_END_TO_END_RELEASE_CN.md` | `data/reports/stage7_release_acceptance.json` | `-` | 92 |
| `docs/STAGE9_DATA_SERVICE.md` | `data/external/raw/materials_project/expanded_20261225/summary/summary.json` | `data/external/raw/materials_project/expanded_20261225/summary/summary.jsonl` | 70 |
| `scripts/README.md` | `data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.samples.json` | `data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.samples.jsonl` | 287 |
| `scripts/README.md` | `examples/pseudo_labels/train_candidates.json` | `examples/pseudo_labels/train_candidates.jsonl` | 261 |
| `scripts/README.md` | `examples/pseudo_labels/validation_candidates.json` | `examples/pseudo_labels/validation_candidates.jsonl` | 252 |
| `scripts/README.md` | `examples/pseudo_labels/validation_truth.json` | `examples/pseudo_labels/validation_truth.jsonl` | 253 |

### 报告与测试资产版本状态

Stage 14–19 验收目录现有 33 个文件，但在 Git 中跟踪的数量为 0。这些报告位于被 `.gitignore` 忽略的 `data/` 下，重新克隆后不会自动得到。

| 阶段 | 运行入口 | 测试 | 验收报告 |
| --- | --- | --- | --- |
| Stage 14 | 是（`untracked`） | 是（`untracked`） | 是（`ignored`） |
| Stage 15 | 是（`untracked`） | 是（`untracked`） | 是（`ignored`） |
| Stage 16 | 是（`untracked`） | 是（`untracked`） | 是（`ignored`） |
| Stage 17 | 是（`untracked`） | 是（`untracked`） | 是（`ignored`） |
| Stage 18 | 是（`untracked`） | 是（`untracked`） | 是（`ignored`） |
| Stage 19 | 是（`untracked`） | 是（`untracked`） | 是（`ignored`） |

### 模型、数据与敏感配置

- Git 已跟踪模型权重（扩展名或 `models/`）：0 个。
- Git 已跟踪 `data/`、`outputs/`、`training_runs/` 等运行数据路径：0 个。
- 工作树变更中的二进制模型/数据文件：0 个。
- 凭据扫描命中：0 个；具体值未输出。
- 本地绝对路径引用：5 个文件；内部演示标签：1 个文件。
- 外部本地模型目录 `models` 为符号链接：`true`；未递归读取外部模型内容。

| 文件 | 类型 | 行号 |
| --- | --- | --- |
| `agent/tests/test_stage0_stage1_matcurvs_audit.py` | 本地绝对路径 | 100 |
| `agent/workflows/acceptance.py` | 内部演示标签 | 223 |
| `docs/STAGE11_AGENT_WORKFLOW.md` | 本地绝对路径 | 63 |
| `docs/STAGE12_E2E_ACCEPTANCE.md` | 本地绝对路径 | 93 |
| `docs/STAGE18_AGENT_E2E_ACCEPTANCE.md` | 本地绝对路径 | 51 |
| `scripts/download_mp_expanded.py` | 本地绝对路径 | 54 |

### 文档与实现索引

发现 6 项文档/脚本索引缺口。

| 阶段/对象 | 独立说明文档 | 文档索引 | 脚本索引 |
| --- | --- | --- | --- |
| Stage 14 | 否 | 否 | 否 |
| Stage 15 | 否 | 否 | 否 |
| Stage 16 | 否 | 否 | 否 |
| Stage 17 | 否 | 否 | 否 |
| Stage 18 | 是 | 是 | 是 |
| Stage 19 | 是 | 是 | 是 |
| Stage 20 WP0 | 是 | 否 | 否 |

## 建议的审查分组（未执行提交）

| 分组 | 数量 | 人工复核项 | 建议动作 |
| --- | ---: | ---: | --- |
| `stage14_materials_data_integration` | 9 | 0 | `review_as_one_stage_boundary` |
| `stage15_paper_experiment_graph` | 6 | 0 | `review_as_one_stage_boundary` |
| `stage16_cross_source_alignment` | 5 | 0 | `review_as_one_stage_boundary` |
| `stage17_matcurvs_governance` | 129 | 0 | `review_as_one_stage_boundary` |
| `stage18_agent_e2e` | 39 | 2 | `review_as_one_stage_boundary` |
| `stage19_release_and_rollback` | 9 | 0 | `review_as_one_stage_boundary` |
| `shared_platform_and_docs` | 117 | 31 | `review_as_one_stage_boundary` |
| `internal_review_only` | 19 | 19 | `hold_out_until_manual_review` |

`internal_review_only` 包含内部计划和临时检查脚本，不随阶段提交自动带入。其余分组也应先核对本报告列出的缺口，再逐组暂存和审查。

## 边界

- 未执行 `git add`、`commit`、`push`、`merge`、`reset`、`checkout` 或 `clean`。
- 未删除任何未跟踪文件。
- 未修改 Stage 8–19 历史报告、生产模型、数据库或 MatCurvs Train/Validation/Holdout。
- 未创建正式 Release Manifest。
- 本轮只生成 WP1 审计实现、专项测试和本目录下的两份报告；完成后应暂停等待人工确认。
