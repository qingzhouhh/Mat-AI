# `scripts/` 说明

`scripts/` 里是启动、检查、模型校验、建索引、数据准备和安全检查脚本。平时不需要全部运行，按场景选择即可。

下面命令中的 `python` 指已安装项目依赖的解释器；按 README 创建 `.venv` 后，也可统一写成 `"$MATERIAL_AGENT_PYTHON"`。

## 1. 日常启动与调用

| 脚本 | 作用 | 常用命令 |
| --- | --- | --- |
| `local_stack.sh` | 启停 API、Worker、7 个 MCP Server、OCR、Plottracer 和 `llama-server` 监督器，并汇总运行诊断 | `./scripts/local_stack.sh start local`、`status`、`check-http`、`diagnose`、`stop` |
| `llama_server_manager.py` | 解析模型配置、检查健康状态、启动 `llama-server` 并在异常退出后有限次重启 | `python scripts/llama_server_manager.py inspect --json`；通常由 `local_stack.sh` 调用 |
| `runtime_diagnostic_report.py` | 汇总 API、模型、Worker、GPU、MCP、隧道、Job、队列与最近工具指标 | `python scripts/runtime_diagnostic_report.py --json` |
| `lib_runtime_python.sh` | 供启动脚本读取 Python 路径，不直接运行 | 由 `local_stack.sh` 和 `share_studio.sh` 使用 |
| `demo_cli.py` | 命令行调用完整 Agent，支持文本、图片和 PDF | `python scripts/demo_cli.py --help` |
| `demo_memory.py` | 运行 Agent Memory 初版演示：SQLite/FTS5、准入、项目隔离、冲突替代、撤销、默认关闭的 Worker 上下文装载和 Memory 侧审核队列 | `python scripts/demo_memory.py --json` |
| `generate_codex_mcp_config.py` | 生成项目级 `.codex/config.toml` | `python scripts/generate_codex_mcp_config.py --host 127.0.0.1 --no-auth --output .codex/config.toml` |
| `init_api_key.py` | 为 `api`/`dual` 模式生成本地 API Key | `python scripts/init_api_key.py` |
| `run_api.py` | 用 `local` 或 `public` 配置启动 HTTP 服务；两种入口共用同一应用和启动流程 | 通常由 `local_stack.sh` 调用 |
| `run_mcp_http.py` | 启动单个 MCP Streamable HTTP 服务 | 通常由 `local_stack.sh` 调用 |
| `run_public_api.py` | `run_api.py --profile public` 的兼容包装，保留已有部署命令 | 新部署优先使用 `run_api.py` 或 `local_stack.sh` |
| `check_api_consistency.py` | 检查本地和公开入口的源码、配置、OpenAPI、网页资源和错误格式是否一致 | `python scripts/check_api_consistency.py --summary` |
| `share_studio.sh` / `tunnelmole_daemon.py` | 创建和回收临时公网地址 | `./scripts/share_studio.sh share`；临时域名会变化 |

## 2. 模型与验收

| 脚本 | 作用 | 示例 |
| --- | --- | --- |
| `verify_model_assets.py` | 按 manifest 检查路径、大小和 SHA-256 | `python scripts/verify_model_assets.py --profile full_demo --verify-hash --json` |
| `download_model_assets.py` | 按 manifest 固定版本下载公开上游模型或项目模型，支持 `chat`、`project_models`、`full_demo`、`rag`、`all` | `python scripts/download_model_assets.py --profile project_models --json` |
| `self_test.py` | 克隆后可运行的快速检查；默认允许模型缺失，并检查降级结果 | `python scripts/self_test.py` |
| `check_mcp_stack.py` | 初始化 7 个 MCP Server 并确认 44 个工具 | `python scripts/check_mcp_stack.py --host 127.0.0.1` |
| `check_agent_readiness.py` | 完整环境检查；缺少索引、RAG、视觉模型或模型服务时列出缺失项 | `python scripts/check_agent_readiness.py` |
| `verify_single_host_runtime.py` | 检查单机 REST、Worker、重试、注册表和失败回退 | `python scripts/verify_single_host_runtime.py` |
| `validate_evaluation_report.py` | 按统一协议检查评估报告的字段、指标范围、Holdout 锁定状态和 provenance | `python scripts/validate_evaluation_report.py --input report.json --json` |
| `build_roadmap_phase0_baseline.py` | 生成并校验 ROADMAP 1.0 Phase 0 只读统一基线包 | `python scripts/build_roadmap_phase0_baseline.py --check` |
| `build_roadmap_phase1.py` | 生成并校验 Phase 1 模型准入、统一实体/权限契约、单编排边界与 Trace 证据包 | `python scripts/build_roadmap_phase1.py --check` |
| `build_roadmap_phase2.py` | 生成并校验 Phase 2 工作流产品化契约、D01–D04 映射和离线验收包 | `python scripts/build_roadmap_phase2.py --check` |
| `build_roadmap_phase3.py` | 生成并校验 Phase 3 组件级许可矩阵、Paper Group 切分/Holdout 锁和冻结版本变更审计包 | `python scripts/build_roadmap_phase3.py --check` |
| `build_roadmap_phase4.py` | 生成并校验 Phase 4 RAG、MatCurvs、BandGap、MLIP 独立准入矩阵、权重指纹与发布阻断状态 | `python scripts/build_roadmap_phase4.py --check` |
| `build_roadmap_phase5.py` | 生成并校验 Phase 5 离线发布预检矩阵、待授权 live/部署/回滚边界与发布门禁状态 | `python scripts/build_roadmap_phase5.py --check` |
| `run_roadmap_phase5_live_probe.py` | 只读检查 Phase 5 服务进程、预期端口和 OCR/Plottracer socket 活跃状态；不启动或重启服务 | `python scripts/run_roadmap_phase5_live_probe.py` |
| `run_roadmap_phase5_live_acceptance.py` | 对已运行的本地栈执行严格只读 live 验收：API、7 个 MCP Server、Worker 运行态、Workbench 协议与两个 Unix socket；不创建 Job | `python scripts/run_roadmap_phase5_live_acceptance.py` |
| `run_roadmap_phase5_isolated_worker.py` | 只用临时 Job DB、临时结果和日志目录执行真实 Worker `debug.echo` 链路；不调用常驻 Worker、不写业务数据库 | `python scripts/run_roadmap_phase5_isolated_worker.py --check-only` |
| `run_stage7_acceptance.py` | 一次执行工具契约、核心流程、15 类场景、模型回归、Trace、性能和发布自检 | `python scripts/run_stage7_acceptance.py --no-hardware-probes --output data/reports/stage7.json` |
| `run_stage11_task_acceptance.py` | 执行固定 30 条科研任务，记录真实执行、受控阻断、Verifier、Trace 和边界 | `"$PY" scripts/run_stage11_task_acceptance.py --json` |
| `run_stage12_e2e_acceptance.py` | 执行七类材料端到端任务，检查服务健康、数据与模型溯源、Trace、降级和发布清单 | `"$PY" scripts/run_stage12_e2e_acceptance.py --require-all-tasks --json` |
| `run_stage18_acceptance.py` | 验证七条真实 Agent/MCP 链路、任务恢复、人工修订、Trace 和模型调用关联 | `"$PY" scripts/run_stage18_acceptance.py --overwrite --json` |
| `run_stage19_acceptance.py` | 审计 12 项发布门禁、正式清单缺口、回滚计划和模型扩展接口 | `"$PY" scripts/run_stage19_acceptance.py --overwrite --json` |
| `build_release_manifest.py` | 从 Git Commit、配置、模型、数据、评估和依赖生成发布清单 | `python scripts/build_release_manifest.py --release-id v1.0.0 --output releases/v1.0.0.json` |
| `verify_release_manifest.py` | 校验发布清单摘要、文件哈希、Git Commit 和回滚目标 | `python scripts/verify_release_manifest.py --input releases/v1.0.0.json --verify-files --check-git --json` |
| `plan_rollback_release.py` | 只读校验发布清单并输出分步回滚命令，不自动执行切换 | `python scripts/plan_rollback_release.py --manifest releases/v1.0.0.json --mode dual` |
| `mcp_client_demo.py` | MCP 客户端连接示例 | `python scripts/mcp_client_demo.py --help` |
| `mcp_reliability_demo.py` | 验证 MCP 失败与恢复场景 | `python scripts/mcp_reliability_demo.py --help` |

## 3. GPU 完整性

```text
check_gpu_memory_integrity.py
check_gpu_full_vram.py
```

前者做轻量读写回环检查，后者可指定容量、分块和轮次做完整显存探测。两者只能说明当前节点在当前条件下的读写结果；失败时应停止 GPU 视觉服务、使用 CPU 降级或更换节点。

## 4. 常驻 OCR 与 Plottracer

```text
ocr_calibration_service.py
calibrate_axis_ocr.py
rapid_ocr_json.py
plottracer_service.py
```

这些脚本由 `local_stack.sh` 管理，避免每个请求重复启动 Python 和加载模型。缺少隔离环境或服务 socket 时，相关视觉能力会标记为降级。

## 5. 本地文献与索引

```text
pdf_to_text.py
extract_knowledge.py
build_index.py
build_semantic_index.py
prepare_local_papers.py
```

保留页码和引用关系的推荐链路：

```bash
python scripts/pdf_to_text.py
python scripts/extract_knowledge.py --rule-only
python scripts/build_index.py
python scripts/build_semantic_index.py   # 已安装并配置 embedding 模型时执行
```

`prepare_local_papers.py` 是“PDF 直接转 Markdown 全文”的轻量入口，不生成问答条目；同一批 PDF 不得同时经该入口与上面的三阶段链路写入同一索引。

## 6. 数据准备、评测与训练

以下脚本用于构建评测集、训练候选模型或核对回归结果，普通使用不需要运行：

```text
build_data_governance_dataset.py
validate_data_governance_manifest.py
query_data_license.py
data_generation/generate_charts.py
calibrate_pseudo_label_policy.py
build_pseudo_label_version.py
review_pseudo_labels.py
validate_pseudo_label_version.py
rollback_pseudo_label_version.py
analyze_extraction_failures.py
build_document_batch_manifest.py
ingest_document_batch.py
mine_mn_pseudolabels.py
build_instance_dataset.py
build_instance_review_queue.py
build_union_dataset.py
evaluate_instance_checkpoint.py
train_instance_aux.py
train_l1_foreground.py
train_l1_embedding.py
train_candidate_router.py
train_bandgap.py
select_training_data.py
evaluate_foreground.py
evaluate_embedding_centerline.py
evaluate_curve_tracking.py
evaluate_curve_count.py
evaluate_axis_calibration.py
evaluate_evidence_fusion.py
assess_model_promotion.py
register_model_experiment.py
evaluate_agent_hybrid_hold90.py
run_matcurvs_rule_ablation.py
run_matcurvs_round2_baseline.py
evaluate_matcurvs_round2_span_filter.py
freeze_matcurvs_round2_candidate.py
run_matcurvs_round2_holdout_gate.py
run_stage9_2_3_external_audit.py
run_stage9_3_acceptance.py
run_stage10_material_acceptance.py
build_wp9_reference_benchmark.py
evaluate_reference_benchmark.py
run_wp9_2_reference_and_connection_audit.py
```

数据集治理入口：

```bash
"$PY" scripts/build_data_governance_dataset.py \
  --data-root /path/to/matcurvs_l1 \
  --hold-file /path/to/matcurvs_l1/leakage_clean_hold.txt \
  --output data/governance/matcurvs_l1_v1 --json

"$PY" scripts/validate_data_governance_manifest.py \
  --output-dir data/governance/matcurvs_l1_v1 --json

"$PY" scripts/query_data_license.py --source matcurvs_l1 --json

"$PY" scripts/data_generation/generate_charts.py \
  --output data/synthetic/charts_12k --count 12000 --seed 42 \
  --shard-size 1000 --workers 0 --dry-run
```

构建脚本只读取原图与原始标注，在同目录生成统一 Manifest、规范化标注、分组切分、Holdout 锁、重复报告和数据集摘要。校验脚本会重新核对文件哈希、来源、版本、图像质量、分组隔离和 Holdout 锁定。完整字段与边界见 [数据治理与数据集规范](../docs/DATA_GOVERNANCE_CN.md)。

MatCurvs 第 2 轮受控评估入口：

```bash
"$PY" scripts/run_matcurvs_round2_baseline.py \
  --split validation \
  --output-dir data/reports/matcurvs_round2/baseline_val_v1 \
  --run-id round2_val_baseline_v1 --resume

"$PY" scripts/run_matcurvs_round2_baseline.py \
  --split validation \
  --output-dir data/reports/matcurvs_round2/integrated_span_filter_val_v3 \
  --run-id integrated_span_filter_val_v3 \
  --experimental-rule short_span_curve_filter --resume

"$PY" scripts/evaluate_matcurvs_round2_span_filter.py \
  --train-baseline-dir data/reports/matcurvs_round2/baseline_train_v1 \
  --val-baseline-dir data/reports/matcurvs_round2/baseline_val_v1 \
  --candidate-threshold 0.45 \
  --output data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/round2_span_filter_report.json
```

基线脚本只接受 Train 与 Validation，拒绝 Holdout。省略 `--experimental-rule` 时运行原行为；加上该参数才会在当前进程中开启实验规则。候选评估脚本读取已完成的隔离基线，不修改生产配置。

候选只在 Train/Validation 上选定后才能冻结，并使用一次性正式 Holdout 门禁：

```bash
"$PY" scripts/freeze_matcurvs_round2_candidate.py --json

"$PY" scripts/run_matcurvs_round2_holdout_gate.py \
  --candidate-freeze data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/candidate_freeze.json \
  --json
```

冻结脚本绑定源码、配置、模型、数据集和既有 Train/Validation 报告，并拒绝覆盖已有冻结文件。门禁先验证绑定，再为一次正式执行写入台账，随后分别运行基线与候选。已有台账或门禁结果时必须停止，不得删除、覆盖或重跑；门禁未通过时保留基线并维持规则默认关闭。规则原理、完整结果、停止条件和边界见 [MatCurvs 第 2 轮受控实验](../docs/MATCURVS_ROUND2_EXPERIMENT_CN.md)。

外部材料数据审计入口：

```bash
"$PY" scripts/run_stage9_2_3_external_audit.py --json
```

该脚本只读本地 `data/external/raw`，重新核对 Materials Project、JARVIS 和既有 Starrydata2 staging 的文件摘要、数量、主键与 Schema，并生成独立的阶段 9.2.3 报告和 Registry 快照。它不会下载数据、修改原始文件、启动训练或改变 MatCurvs 数据划分。

Stage 9.3 本地数据查询层验收：

```bash
"$PY" scripts/run_stage9_3_acceptance.py --json
```

该脚本在显式 `local_audit` 模式下验证 Materials Project、JARVIS 和 Starrydata2 的只读查询、单位、结构、曲线关联、Provenance 与访问边界；同时确认默认 `production` 模式仍按 Registry 拒绝暴露。脚本不会把查询层注册为 MCP 或公开 API，输出 `service_ready=false`、`training_ready=false`、`release_ready=false`。实现和使用方式见 [Stage 9 材料数据统一查询层](../docs/STAGE9_DATA_SERVICE.md)。

Stage 10 材料模型能力验收：

```bash
"$PY" scripts/run_stage10_material_acceptance.py --json
```

该脚本复评现有 BandGap 模型、调用服务探针，并在临时目录隔离复训后比较预测向量。它不会覆盖 `models/`、修改 MatCurvs 数据划分或创建 Release Manifest；报告保持 `stage10_fully_complete=false`、`release_ready=false`。只检查冻结模型时可加 `--skip-reproducible-training`。训练隔离候选模型时使用 `scripts/train_bandgap.py --output-dir /path/to/candidate`，不要用默认输出目录验证候选。详细说明见 [Stage 10 材料模型能力服务](../docs/STAGE10_MODEL_SERVICE.md)。

Stage 11 任务级验收：

```bash
"$PY" scripts/run_stage11_task_acceptance.py --json
```

该脚本按固定 `configs/evaluation/research_tasks.v1.json` 执行 30 条任务，并新增 `data/reports/stage11/stage11_research_task_execution.json` 与同名 `.md` 报告。默认离线、不写生产 ELN，也不修改或覆盖既有 Stage 11 报告。缺附件、缺 API 或需要人工确认的任务记录为 `blocked_*`，不计入已验证数量；整体保持 `release_ready=false`。详细说明见 [Stage 11 单 Agent 科研任务工作流](../docs/STAGE11_AGENT_WORKFLOW.md)。

Stage 12 端到端验收：

```bash
"$PY" scripts/run_stage12_e2e_acceptance.py \
  --output-dir data/reports/stage12/e2e_candidate_run \
  --api-base-url http://127.0.0.1:8090 \
  --require-all-tasks --json
```

该脚本执行单材料结构与性质、MP/JARVIS 交叉查询、Starrydata2 曲线查询、计算与实验比较、BandGap 预测、证据不足与冲突、数据源降级七类任务。默认不覆盖已有报告，不下载数据、不训练模型、不修改生产服务；`--require-all-tasks` 只检查 7/7 任务按边界通过，整体仍为 `release_ready=false`。说明见 [Stage 12 端到端材料 AI 验收](../docs/STAGE12_E2E_ACCEPTANCE.md)。

Stage 18 Agent 端到端验收：

```bash
"$PY" scripts/run_stage18_acceptance.py --overwrite --json
```

该脚本使用真实本地输入验证七条 Agent/MCP 链路，并在临时数据库中检查任务恢复和人工修订。验收通过仍保持 `release_ready=false`，不把行为验证当作科学准确率或正式发布证明。说明见 [Stage 18：Agent 端到端验收](../docs/STAGE18_AGENT_E2E_ACCEPTANCE.md)。

Stage 19 发布与回滚审计：

```bash
"$PY" scripts/run_stage19_acceptance.py --overwrite --json
```

该脚本只读审计 12 项发布门禁、Stage 8 未关闭项、模型扩展接口和发布清单状态，并只在临时 Git 仓库中验证回滚计划生成。它不创建正式 Release Manifest、不执行真实回滚，也不修改项目 Git 历史；输出保持 `release_ready=false`、`actual_rollback_verified=false`。说明见 [Stage 19：发布门禁、回滚与模型扩展审计](../docs/STAGE19_RELEASE_GATE_AND_ROLLBACK.md)。

Stage 20 WP4 隔离回滚：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp4_isolation.py \
  --isolation-root /tmp/mat-ai-wp4-isolated --json

"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp4_execution.py \
  --isolation-manifest data/runtime/wp4/isolation_manifest.json --json

"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp4_evidence_closure.py \
  --execution-report docs/release/stage20/wp4_rollback/wp4_execution_evidence.json \
  --isolation-manifest data/runtime/wp4/isolation_manifest.json --run-wp3 --json
```

三个脚本依次完成隔离预检/准备、V2→V1 回滚执行和证据复核。缺少干净的 Git 版本、正式 Release Manifest 或上一稳定版本时按设计阻断，不启动服务，也不把测试夹具当作真实回滚。当前实现、目录边界和验收结果见 [Stage 20 WP4：隔离环境回滚操作](../docs/release/stage20/wp4_rollback/WP4_OPERATIONS_CN.md)。

Stage 20 WP5 外部材料数据访问审计：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp5_audit.py --overwrite --json
```

该脚本只读复用共享 External Dataset Registry、Stage 9.2 许可审查记录以及 Stage 9.3、14、19 证据，检查 Materials Project、JARVIS、Starrydata2 的许可范围、组件级权利、生产访问门禁、MCP 暴露面和运行模式。它生成 WP5.1 源权利审计、WP5.2 生产门禁审计、WP5.3 验收、四级访问矩阵和 Markdown 报告，共 5 个文件。当前三个来源仅允许隔离本地审计，生产服务和外部暴露均为 0 个；WP5 审计完成不代表正式发布通过，`release_ready` 始终为 `false`。详见 [Stage 20 WP5：外部材料数据生产访问审计](../docs/release/stage20/DATA_PRODUCTION_ACCESS_AUDIT.md)。

Stage 20 WP6 模型资产与依赖审计：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_audit.py --overwrite --json
```

该脚本只读完成 WP6.1 和 WP6.2，不下载、不训练、不加载权重到生产服务，也不修改配置、模型或数据库。WP6.1 核对 `deploy/model_assets.manifest.json` 中的 13 个资产，计算现有单文件和目录树 SHA-256，区分真实模型、元数据、确定性算法、仅接口能力、缺失资产和外部缓存权重；WP6.2 记录 Python、PyTorch/CUDA、GPU、requirements、运行时直接导入、MatCurvs 外部源码，以及 llama-server、PaddleOCR、Plottracer 的独立环境。脚本生成 7 个审计文件；重复运行不会覆盖已有结果，需要显式传入 `--overwrite`。`--skip-content-hash` 只用于秒级检查目录，不读取大权重，不能作为正式指纹验收。

当前审计完成且无失败检查，但 `release_ready=false`：2 个可选 RAG 模型缺失，7 个已解析资产经过符号链接指向项目外路径，模型许可均待核验，依赖没有锁文件，33 条声明中仅 1 条精确锁定，另有 5 个运行时直接导入包和 `accelerate` 隐式依赖未声明。详见 [Stage 20 WP6.1：模型资产审计](../docs/release/stage20/MODEL_ASSET_AUDIT.md) 与 [Stage 20 WP6.2：运行时依赖审计](../docs/release/stage20/RUNTIME_DEPENDENCY_AUDIT.md)。

Stage 20 WP6.3 模型资产治理：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_asset_governance.py --overwrite --json
```

该脚本只读复用 WP6.1、WP6.2 审计结果，生成路径治理、许可审查矩阵、profile 发布准入策略和验收报告，共 6 个文件。它不移动、复制、下载或修改模型资产，也不修改 Manifest、配置、数据或服务。当前 5 个 profile 全部阻断，18 个许可审查对象均未批准，`release_ready` 保持 `false`。详见 [Stage 20 WP6.3：模型资产治理](../docs/release/stage20/MODEL_ASSET_GOVERNANCE.md)。

早期 WP6.1–WP6.3 收口审查保留为历史快照，见 [Stage 20 WP6 收口审查](../docs/release/stage20/WP6_FINAL_AUDIT.md)；WP6.4、WP6.5 完成后由下面的 WP6.6 脚本统一复验。

Stage 20 WP6.4 受控环境与干净重建：

```bash
# 检查目标平台、依赖声明和锁文件，结果写到运行目录
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_environment.py \
  --no-probe \
  --output-dir data/runtime/wp6_env_recheck \
  --markdown-path data/runtime/wp6_env_recheck/ENVIRONMENT_REPRODUCIBILITY.md \
  --overwrite --json

# 检查外部组件版本、源码提交与构建摘要，结果写到运行目录
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_components.py \
  --output-dir data/runtime/wp6_component_recheck \
  --markdown-path data/runtime/wp6_component_recheck/COMPONENT_SOURCE_PINNING.md \
  --overwrite --json

# 只看两次干净重建计划，不创建环境
MATERIAL_AGENT_PYTHON312=/path/to/python3.12.4 \
MATERIAL_AGENT_PYTHON314=/path/to/python3.14.10 \
  "$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_clean_rebuild.py \
  --profile all-cpu --rounds 2 --json

# 实际创建两次临时环境并比较清单；完成后自动删除临时环境
MATERIAL_AGENT_PYTHON312=/path/to/python3.12.4 \
MATERIAL_AGENT_PYTHON314=/path/to/python3.14.10 \
  "$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_clean_rebuild.py \
  --profile all-cpu --rounds 2 --execute \
  --output-dir data/runtime/wp6_clean_rebuild_recheck \
  --markdown-path data/runtime/wp6_clean_rebuild_recheck/CLEAN_REBUILD_VERIFICATION.md \
  --overwrite --json

# 只读盘点现有环境、锁文件、运行资产与两轮清单；不安装、不重建
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_readonly_audit.py \
  --agent-python "$MATERIAL_AGENT_AUDIT_PYTHON" \
  --paddle-python "$PADDLE_OCR_PYTHON" \
  --plottracer-python "$PLOTTRACER_PYTHON" \
  --matcurvs-repo "$MATCURVS_REPO" \
  --llama-source "$LLAMA_SOURCE" \
  --llama-binary "$LLAMA_SERVER_BIN" \
  --llama-build-dir "$LLAMA_BUILD_DIR" \
  --paddle-cache "$PADDLE_CACHE_HOME" \
  --plottracer-source "$PLOTTRACER_SOURCE" \
  --python312 /path/to/python3.12.4 \
  --python314 /path/to/python3.14.10 \
  --overwrite --json
```

`bootstrap_runtime_env.py` 是这些流程使用的受控安装器，按锁文件创建项目内的 `.venv`、`.venv-paddle` 和 `.venv-plottracer`，支持 `--dry-run` 和 `--verify-only`。`run_stage20_wp6_readonly_audit.py` 只检查现成环境和已固定资产，不创建环境、不安装依赖、不执行 GPU 推理。当前四份锁文件共 359 个包条目、407 个 SHA-256 哈希；三套现成环境、四项外部组件、bootstrap dry-run 和两轮快照均通过，但 Agent CUDA 的 `sse-starlette` 为 `3.7.1`，与锁定值 `3.0.2` 不一致，因此状态为 `partially_verified`，`clean_rebuild_verified=false`、`wp6_4_complete=false`、`release_ready=false`。详见 [运行环境可复现性最终审计](../docs/release/stage20/WP6_4_5_ENVIRONMENT_AUDIT.md)。[干净环境重建验证](../docs/release/stage20/CLEAN_REBUILD_VERIFICATION.md) 保留为历史 CPU-only 归档。

Stage 20 WP6.5 发布资产治理：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_release_governance.py \
  --agent-python "$MATERIAL_AGENT_AUDIT_PYTHON" \
  --paddle-python "$PADDLE_OCR_PYTHON" \
  --plottracer-python "$PLOTTRACER_PYTHON" \
  --matcurvs-repo "$MATCURVS_REPO" \
  --llama-source "$LLAMA_SOURCE" \
  --llama-binary "$LLAMA_SERVER_BIN" \
  --llama-build-dir "$LLAMA_BUILD_DIR" \
  --paddle-cache "$PADDLE_CACHE_HOME" \
  --plottracer-source "$PLOTTRACER_SOURCE" \
  --overwrite --json
```

该脚本只读盘点代码、模型权重、MatCurvs、PaddleOCR 缓存、Plottracer/RapidOCR、llama-server 二进制与共享库、Python 依赖锁、数据源、配置、脚本和必要文档，并生成 11 份 JSON 与 2 份 Markdown，共 13 份制品。重复运行默认拒绝覆盖，需显式传入 `--overwrite`；它不安装依赖、不下载资产、不训练模型、不运行 Holdout、不修改生产配置，也不创建正式 Release Manifest。

当前审计完成且无失败检查，但发布状态仍为 `blocked`：108 项资产中 18 项为模型，14 项存在、4 项缺失；18 项发布阻断保留了 6 类共 7 个强制项；5 个 profile 中 0 个准入、3 个阻断、2 个排除。`release_ready=false`、`release_manifest=false`。详见 [发布资产治理审计](../docs/release/stage20/WP6_5_ASSET_GOVERNANCE_AUDIT.md) 与 [发布资产绑定预检](../docs/release/stage20/WP6_5_ASSET_BINDING_PREFLIGHT.md)。

Stage 20 WP6.6 最终收口复验：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_final_closeout.py --overwrite --json
```

该脚本只读汇总 WP6.1–WP6.5 的验收 JSON、制品清单、自摘要和阻断矩阵，生成最终收口 JSON、验收 JSON、制品清单和中文报告，共 4 个文件。它检查阶段状态、跨阶段资产集合与计数、许可及 profile 决定、WP6.5 七个组件的自摘要和交叉摘要、40 条制品引用指纹、WP6.2 到 WP6.4.5 的时间顺序变化，以及 6 类共 7 个强制保留阻断。当前收口为 `ok=true`、`wp6_6_closeout_complete=true`，但 `release_ready=false`、`release_manifest=false`；不进入 WP7，不改写 WP6.1–WP6.5 历史报告。详见 [WP6.6 最终收口复验](../docs/release/stage20/WP6_6_FINAL_CLOSEOUT.md)。

Stage 20 WP6.6.1 Agent CUDA 环境偏差治理（只读审计）：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_6_1_environment.py \
  --agent-python "$MATERIAL_AGENT_AUDIT_PYTHON" \
  --overwrite --json
```

该脚本只读检查现有 Agent CUDA 解释器的虚拟环境配置、`sys.path`、锁文件与已安装包、重点框架兼容性、运行服务解释器匹配情况和项目 SSE 用法，并生成 4 个 JSON 和 1 个 Markdown 报告。它不创建或修改虚拟环境、不安装依赖、不下载模型和数据、不停止或重启服务；重复运行默认拒绝覆盖，需显式传入 `--overwrite`。当前确认锁文件要求的 `sse-starlette==3.0.2` 与实际生效的 `3.7.1` 不一致，`pip check` 失败，`WP6_5-BLK-011` 保持 `open`；审计完成不代表修复完成，`release_ready=false`。详见 [WP6.6.1 环境偏差审计](../docs/release/stage20/WP6_6_1_ENVIRONMENT_REPORT.md)。

Stage 20 WP6.6.2 四 profile 干净环境重建验收：

```bash
# 从空临时环境依次重建 agent_cpu、agent_cu124、paddleocr 和 plottracer
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_6_2_rebuild.py \
  --python312 /path/to/python3.12.4 \
  --python314 /path/to/python3.14.10 --json

# 工作区盘不足以同时容纳 wheel 缓冲和虚拟环境时，可把 pip 临时缓冲放到独立临时存储
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_6_2_rebuild.py \
  --python312 /path/to/python3.12.4 \
  --python314 /path/to/python3.14.10 \
  --bootstrap-temp-root /dev/shm --json
```

该脚本只在项目内临时目录创建虚拟环境，按四份锁文件使用 `--require-hashes` 与 `--no-build-isolation` 重建，核对包版本、包闭包、隔离性、导入和运行冒烟，完成后删除临时环境与下载缓冲。`--bootstrap-temp-root` 只承载 pip 下载/构建缓冲，不改变虚拟环境位置、锁文件或哈希验收。当前四个 profile 均为 `verified`，`clean_rebuild_verified=true`、`WP6_5-BLK-012=verified_resolved`；共享环境的 `WP6_5-BLK-011` 仍未解决，`release_ready=false`。该脚本完成 WP6.6.2 后不会自动启动后续阶段。详见 [WP6.6.2 四 profile 干净环境重建验收](../docs/release/stage20/WP6_6_2_REBUILD_REPORT.md)。

Stage 20 WP6.6.3 GPU 与模型实际推理验收：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_6_3_inference.py --root . --json
```

该脚本在短生命周期子进程中执行有界 GPU/CUDA 张量检查、模型加载与推理探针，重算登记模型资产指纹，并通过现有 Unix socket 验证 PaddleOCR 和 Plottracer；不训练、不下载、不修改权重、不重启服务、不执行 Holdout。当前 `gpu_integrity_verified=true`，GPU 10 项强制检查通过，10 个模型完成真实推理并通过输出契约，2 个可选 RAG 模型缺失；所有这些模型的独立科学准确性仍未验证，`WP6_5-BLK-010` 和 `WP6_5-BLK-013` 为 `verified_resolved`，其余许可证和发布阻断继续保留，`release_ready=false`。详见 [WP6.6.3 GPU 与模型推理验收](../docs/release/stage20/WP6_6_3_GPU_AND_MODEL_INFERENCE_REPORT.md)。

Stage 20 WP6.6.4 数据授权与科研证据边界审计：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_6_4_data_governance.py --root . --json
```

该脚本只读复用 External Dataset Registry、Stage 9.2.3 数据审计、WP5 访问矩阵和 MatCurvs L1 治理清单。它核对 46 个 raw 文件的 SHA-256 和 MatCurvs L1 的 204 份人工标注、划分及锁定 Holdout，生成来源清单、权利审计、权限矩阵、人工真值 Holdout 方案、科学验证缺口、生产审批清单、验收 JSON 和中文报告。当前 46/46 文件校验通过，MatCurvs L2 按 `not_built` 记录；三个外部来源和 L1 均未批准生产访问，未创建或运行新 Holdout，`release_ready=false`。重复运行默认拒绝覆盖，需显式传入 `--overwrite`。详见 [WP6.6.4 数据治理报告](../docs/release/stage20/WP6_6_4_DATA_GOVERNANCE_REPORT.md)。

Stage 20 WP6.6.5 发布阻断项最终复核：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp6_6_5_final_review.py --root . --json
```

该脚本汇总 WP6.6.0–WP6.6.4 证据，复核 18 项阻断、7 个强制保留门禁、5 个 profile 准入和全部制品摘要，生成阻断矩阵、profile 准入、证据索引、验收 JSON 和最终报告。当前 18 项阻断全部映射，010、012、013 为 `verified_resolved`，其余 15 项仍未解决；7 个强制门禁中 2 个解除、5 个保留；profile 为 0 准入、3 阻断、2 排除；41 个证据文件存在，22 个已绑定摘要一致。`wp6_6_audit_complete=true`，但 `release_ready=false`，不创建正式 Release Manifest、不进入 WP7。重复运行默认拒绝覆盖，需显式传入 `--overwrite`。详见 [WP6.6.5 最终复核报告](../docs/release/stage20/WP6_6_5_FINAL_REPORT.md)。

Stage 20 WP7 最终发布就绪评估：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp7_release_evaluation.py \
  --root . --json
```

该脚本生成非正式候选清单，重新绑定 Stage 8 三项门禁，运行 11 项真实本地探针和 12 项核心能力验收，汇总四类演示，并执行完整测试、编译、安全扫描、Secret 扫描、`git diff --check` 和独立 MCP stdio 演示。当前产出 7 个 MCP Server / 44 个工具、四类演示 4/4 就绪、15 项 WP6 阻断仍未关闭；最终判定为 `demo_ready_with_restrictions`，同时保持 `official=false`、`release_manifest=false`、`release_ready=false`。它不会启动生产服务、下载模型或数据、执行训练或 Holdout、修改 MatCurvs 数据或创建正式 Release Manifest。重复运行默认拒绝覆盖，复核时请传入新的 `--output-dir`。详见 [WP7 最终报告](../docs/release/stage20/wp7/WP7_FINAL_RELEASE_READINESS_REPORT.md)。

Stage 20 WP8.0 发布收口基线：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp8_release_closure.py \
  --root . --json
```

该脚本核对 WP7 的 16 个产物 SHA-256、候选绑定和 WP6.6.5 的 18 项阻断计数，把 15 项未关闭阻断整理为带关闭条件、证据要求和授权边界的 WP8 行动清单。它不会关闭阻断、修改环境或生产状态，也不会创建正式 Release Manifest；当前输出 `baseline_verified_release_blocked`、`release_ready=false`。重复运行默认拒绝覆盖，复核时请传入新的 `--output-dir`。详见 [WP8.0 发布收口基线](../docs/release/stage20/wp8/WP8.0_RELEASE_CLOSURE_BASELINE.md)。

WP8.1.3–WP8.6 本地批次验收：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp8_batch_acceptance.py
```

该脚本使用现有环境执行真实本地探针、隔离临时数据库和完整回归，生成 WP8.1–WP8.6 报告、D01–D04 证据、RAG 真实推理记录、MLIP 阻塞说明、12 类故障注入结果及 SHA-256 清单。它不启动服务、不安装依赖、不下载模型、不访问 Holdout、不修改生产数据，也不执行 Git 操作；输出目录已存在时会拒绝覆盖。当前批次状态为 `wp8_batch_completed=true`、`wp8_complete=false`、`release_ready=false`，详见 [WP8 最终验收](../docs/audit/wp8_batch_acceptance_20261229T094341Z/WP8_FINAL_ACCEPTANCE_REPORT.md)。

WP9 G7 前历史审计与科学验证规范：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp9_pre_g7_audit.py
```

该脚本只读核对 Stage 4–10 数据、训练配置、模型权重和 Serving 路径，并生成 WP9.0–WP9.7 的标注规范、Gold Dataset 规范、指标契约、错误传播报告和 Agent 质量 Schema。它保持历史 Holdout 已消耗且禁止复用，不物化 Gold、不运行正式评测、不启动服务、不修改环境或模型。当前状态为 `verified_historical_audit`、`gold_dataset_materialized=false`、`g7_ready=false`、`scientifically_verified=false`、`release_ready=false`；重复运行会拒绝覆盖已有审计目录。详见 [WP9 G7 前科学质量验证](../docs/audit/wp9_pre_g7_20261229T095922Z/WP9_SCIENTIFIC_VALIDATION_REPORT.md)。

WP9.2 Independent Reference Benchmark：

```bash
# 构建并冻结三层参考基准；只在需要重建时加 --overwrite
"$MATERIAL_AGENT_PYTHON" scripts/build_wp9_reference_benchmark.py --json

# 对已冻结基准评估预测；缺省不会拿缺失预测或 abstain 充当正确答案
"$MATERIAL_AGENT_PYTHON" scripts/evaluate_reference_benchmark.py \
  --layer all --json

# 一次完成基准、连接层只读审计和 G8.0 Git 审计
"$MATERIAL_AGENT_PYTHON" scripts/run_wp9_2_reference_and_connection_audit.py --rebuild
```

当前基准包含 45 个生成器真值样本、15 个场景和 48 条许可范围内的外部数值参考；Synthetic 仅支持生成器域内 accuracy，External 仅支持 Agreement，真实论文一致性层因缺少逐图授权保持未物化。脚本不启动共享服务、不下载数据、不执行 Git 写操作，也不自动通过 G7。详见 [WP9.2 实施报告](../docs/audit/wp9_2_reference_benchmark_20261229T103059Z/WP9_2_IMPLEMENTATION_REPORT.md)。

WP10.0 历史模型、训练配置与数据血缘只读审计：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_0_model_history_audit.py --json
```

该脚本核对 Stage 4–10 的训练脚本、配置、权重、日志、历史指标和数据血缘，并生成模型历史、训练配置、数据血缘、优化优先级四份报告及机器可读清单。它不训练模型、不加载权重做推理、不修改环境、数据或 Holdout、不启动服务，也不执行 Git 写操作；输出目录已存在时会拒绝覆盖。当前状态为 `wp10_0_audit_complete=true`、`wp10_1_started=false`、`release_ready=false`，详见 [WP10.0 历史模型审计](../docs/audit/wp10_0_model_history_audit_20261229T110610Z/WP10_0_MODEL_HISTORY_AUDIT.md)。

WP10.1 Candidate Baseline 冻结与漂移校验：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_1_baseline_freeze.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_1_baseline_freeze.py \
  --verify \
  --audit-dir docs/audit/wp10_1_baseline_freeze_20261229T114328Z \
  --json
```

冻结脚本只读核对数据、模型权重、主路径回退、评估实现、指标契约、随机种子和四套环境锁文件，并生成新的时间戳报告；`--verify` 只检查既有冻结是否漂移。它不训练模型、不执行推理、不下载或安装依赖、不修改 Holdout、不启动服务，也不执行 Git 写操作。当前状态为 `candidate_baseline_frozen=true`、`wp10_1_baseline_freeze_complete=true`、`g7_ready=false`、`release_ready=false`，详见 [WP10.1 Candidate Baseline 冻结](../docs/audit/wp10_1_baseline_freeze_20261229T114328Z/WP10_1_BASELINE_FREEZE.md)。

WP10.2 优化优先级与证据绑定校验：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_2_optimization_priority.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_2_optimization_priority.py \
  --verify \
  --audit-dir docs/audit/wp10_2_optimization_priority_20261229T122322Z \
  --json
```

该脚本只读核对 WP10.1 冻结摘要、WP9 错误传播、Stage 4 任务报告、治理数据标签和 WP9.2 基准，按“下游影响、瓶颈严重度、上游杠杆、证据强度、数据就绪度”五维生成规划排序，并给每项附上硬门禁、副作用、阻断项和下一步。它不训练模型、不执行推理、不修改权重/数据/Holdout、不启动服务、不下载或安装依赖，也不执行 Git 写操作；`--verify` 只检查既有排序和证据绑定是否漂移。当前状态为 `wp10_2_optimization_priority_complete=true`、`wp10_3_started=false`、`g7_ready=false`、`release_ready=false`，详见 [WP10.2 优化优先级](../docs/audit/wp10_2_optimization_priority_20261229T122322Z/WP10_2_OPTIMIZATION_PRIORITY.md)。

WP10.3 实例分离受控实验与副作用门禁：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_3_instance_separation.py \
  --device cuda --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_3_instance_separation.py \
  --verify \
  --audit-dir docs/audit/wp10_3_instance_separation_20261229T130045Z \
  --json
```

该脚本在治理 Validation 上复用冻结基线 checkpoint，只替换实例分离后处理；同时报告 Instance F1、LR@0.5、Matched IoU、False Merge、False Split、连续性、硬子集和端到端延迟。候选必须同时通过聚合指标、正负样本拓扑副作用和延迟门禁，随后只在冻结 WP9 合成 Test 上做方向复核。它不训练或修改权重、不复用历史 Stage 4 Holdout、不启动服务、不下载或安装依赖，也不执行 Git 写操作。当前结果将 `masked_smooth_sigma3_0` 保留为待人工复核暂时候选，但 `model_promotion_allowed=false`、`wp10_4_started=false`、`release_ready=false`，详见 [WP10.3 实例分离报告](../docs/audit/wp10_3_instance_separation_20261229T130045Z/WP10_3_INSTANCE_SEPARATION_REPORT.md)。

WP10.4 Curve Count 与 Tracking 受控实验：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_4_curve_count_tracking.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_4_curve_count_tracking.py \
  --verify \
  --audit-dir docs/audit/wp10_4_curve_count_tracking_20261229T135846Z \
  --json
```

该脚本在治理 Validation 和冻结合成 Test 上检查曲线计数与轨迹连接后处理。只有显式标记为功能性折线图的输入才启用颜色簇救援或几何阈值恢复；XPS、XRD、Raman、EIS、GCD、异常图型与未知图型回退冻结基线。曲线计数同时约束 Exact-K、MAE、ECE、覆盖率及过/欠预测方向；追踪同时约束 LR@0.5/0.6/0.7、Matched IoU、False Merge、False Split、连续性和硬子集，False Merge 不允许上升。本轮不训练或改权重、不复用历史 Holdout、不启动服务、不下载或安装依赖，也不执行 Git 写操作。当前 `bounded_color_rescue` 和 `guarded_threshold_040` 仅为待人工复核暂时候选，`model_promotion_allowed=false`、`wp10_5_started=false`、`release_ready=false`，详见 [WP10.4 报告](../docs/audit/wp10_4_curve_count_tracking_20261229T135846Z/WP10_4_CURVE_COUNT_TRACKING_REPORT.md)。

WP10.5 Legend Binding 数据治理与合成域受控验证：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_5_legend_binding.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_5_legend_binding.py \
  --verify \
  --audit-dir docs/audit/wp10_5_legend_binding_20261229T141136Z \
  --json
```

该脚本先确认治理数据中的真实图例标签数量，再在冻结 WP9 合成 Validation/Test 上验证“给定图例 swatch 框和曲线实例后的颜色、线型证据与绑定评分”。受控候选只在同一 panel 内匹配；颜色歧义、线型冲突、图型未启用、swatch/曲线不可读时弃权。由于输入框与曲线实例来自生成器，且治理数据没有真实图例标签，本轮不报告图例定位、OCR、标记符或真实论文准确率；所有高分结果仍保留 `needs_review`。脚本不训练、不改权重、不复用历史 Holdout、不启动服务、不下载或安装依赖，也不执行 Git 写操作。当前 `guarded_multi_evidence_v1` 仅为合成域待人工复核候选，`model_promotion_allowed=false`、`wp10_6_started=false`、`release_ready=false`，详见 [WP10.5 报告](../docs/audit/wp10_5_legend_binding_20261229T141136Z/WP10_5_LEGEND_BINDING_REPORT.md)。

WP10.6 Axis Calibration 归档审计与受控映射回放：

```bash
# 默认使用当前活动 v2 契约并创建新的版本化审计目录
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_6_axis_calibration.py --json

# 显式指定版本化冻结契约
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_6_axis_calibration.py \
  --config configs/model_optimization/axis_calibration_v2.json \
  --json

# 复验当前 v2 冻结审计
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_6_axis_calibration.py \
  --verify \
  --audit-dir docs/audit/wp10_6_axis_calibration_v2_20261230T080433Z \
  --json
```

当前活动冻结为 `axis_calibration_v2.json`：它保留 v1 配置、历史 v1 审计和旧 SHA-256 绑定作为不可变历史，并把 `scripts/calibrate_axis_ocr.py` 当前版本重新冻结为 v2。v1 审计在当前工作树上再次执行 source 校验时，对旧脚本 SHA 报差异属于预期，因为旧源版本已被 v2 新版本取代；历史文件本身未被覆盖。

该脚本只读审计治理 Validation 的归档轴校准结果，并把冻结 WP9 Validation/Test 的 GT tick 值和像素送入线性/对数映射逻辑。受控候选 `guarded_axis_mapping_v1` 会拒绝冲突重复像素、占位刻度、越界刻度、两点 scale 歧义、低覆盖、非线性残差和声明的 scale 冲突；只有 `verified` 才允许 `mapping_ready=true`。治理 Y 轴只有 1/22 个可信数值刻度轴，且没有“已校准且有真值”的 Y 轴；冻结 WP9 Validation/Test 全部是均匀线性轴，因此 log 与非均匀刻度只由明确标注的 17 个确定性控制用例验证。脚本不执行 live OCR、不训练或改权重、不复用历史 Holdout、不启动服务、不下载或安装依赖，也不执行 Git 写操作；结果不构成真实论文轴校准准确率或科学验证通过，`model_promotion_allowed=false`、`wp10_7_started=false`、`release_ready=false`，详见 [WP10.6 v2 报告](../docs/audit/wp10_6_axis_calibration_v2_20261230T080433Z/WP10_6_AXIS_CALIBRATION_REPORT.md) 与 [版本继承说明](../docs/audit/wp10_6_axis_calibration_v2_20261230T080433Z/VERSION_LINEAGE.md)。

WP10.7 RAG Retrieval 索引治理与受控对照：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_7_rag_retrieval.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_7_rag_retrieval.py \
  --verify \
  --audit-dir docs/audit/wp10_7_rag_retrieval_20261229T151408Z \
  --json
```

该脚本先核对 Qwen3-Embedding-0.6B 与 BGE Reranker v2-m3 的 Manifest 绑定和权重指纹，再审计 BM25/Dense 索引的 chunk 集合、来源、维度、非有限向量和重复文本。原索引不合格时，只在当前审计目录用既有模型重建评估副本，原生产索引保持只读；本轮原索引有 3,797 条非有限向量、1,178 条来源错位并缺 5 条，隔离重建后的 14,877 条向量全部有限且与模型对齐。脚本随后在 12 条标题派生受控查询上比较 14 组 BM25、Dense、融合、Reranker 长度/Top-N 和去重配置，并检查元数据过滤、缺失模型降级、引用篡改和候选门禁。该参考不是独立人工 Relevance Gold，`Unsupported Claim Rate` 因未生成 claim 保持不可评估；候选因 Recall@5 比基线下降而未入选。脚本不启动服务、不训练、不改权重、不复用 Holdout、不下载或安装依赖，也不执行 Git 写操作；`model_promotion_allowed=false`、`wp10_8_started=false`、`release_ready=false`，详见 [WP10.7 报告](../docs/audit/wp10_7_rag_retrieval_20261229T151408Z/WP10_7_RAG_RETRIEVAL_REPORT.md)。

WP10.7.1–WP10.7.5 RAG 离线候选全链路：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_7_1_5_rag.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_7_1_5_rag.py \
  --verify \
  --audit-dir docs/audit/wp10_7_1_5_rag_20261229T183643Z \
  --json
```

该脚本在隔离目录重建绑定稳定 Chunk ID、内容哈希、来源、语料版本和 Embedding 模型权重 SHA-256 的 Dense 索引，并检查缺失/重复 ID、NaN/Inf、零向量、维度、来源错位、抽样 cosine 和构建中断标记。随后生成最多 100 条、按 Paper Group 隔离的待人工审核 Relevance 查询队列，在历史 12 条 Controlled Reference 上比较 BM25/Dense/Hybrid、RRF/Weighted、权重、Top-K、Reranker、去重和元数据过滤配置，并执行 Evidence Sufficiency、拒答边界、Claim-Evidence Mapping、Trace、性能与离线回退检查。本轮隔离副本 14,877/14,877 条全部对齐，抽样最小 cosine 为 0.999706；查询队列实际 99 条且全部 `pending`，没有人工 Relevance Gold；`c50` 候选因 Recall@5/10 与 NDCG@5 非退化门禁未通过而保留 `c30` 基线。脚本不修改生产索引、默认配置、模型权重、数据库或 Holdout，不启动服务、不下载、不安装依赖、不执行 Git 写操作；`production_promotion_allowed=false`、`release_ready=false`，详见 [WP10.7.1–5 验收报告](../docs/audit/wp10_7_1_5_rag_20261229T183643Z/WP10_7_5_RAG_CANDIDATE_ACCEPTANCE.md)。

WP10.8 BandGap 模型审计与优化可行性判断：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_8_bandgap.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_8_bandgap.py \
  --verify \
  --audit-dir docs/audit/wp10_8_bandgap_optimization_20261229T180701Z \
  --json
```

该脚本只读核对 BandGap train/test、冻结 Random Forest、模型 Manifest、许可记录、MP Summary 结构索引和已审查 JARVIS 数据。它复现旧测试集 R² 0.6151、MAE 0.7307 eV，同时确认现有切分存在 1,025 个共享化学体系、1 个完全重复化学式、15 个超出 Prompt 声明范围的标签和 142 条含不支持元素的样本；结构感知训练被 legacy `mpid` 与 `mp-*` 命名空间不一致及公式匹配歧义阻断，XGBoost、LightGBM、PyTorch Geometric 又未安装。因此本脚本只形成训练裁决，不训练或覆盖模型，不安装依赖、不下载数据、不启动服务、不复用 Holdout，也不执行 Git 写操作；`model_promotion_allowed=false`、`release_ready=false`、`wp10_9_started=false`，详见 [WP10.8 报告](../docs/audit/wp10_8_bandgap_optimization_20261229T180701Z/WP10_8_BANDGAP_REPORT.md)。

WP10.9 BandGap 数据治理、化学体系切分与结构关联准备：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_9_bandgap_governance.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_9_bandgap_governance.py \
  --verify \
  --audit-dir docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z \
  --json
```

该脚本按 WP10.9.0–WP10.9.5 顺序只读完成六段审计并生成 26 份制品：复现冻结 RF 的历史指标；保留原标签并生成 19 条 `needs_review` 队列；建立 118 元素 `supported/unsupported/missing/not_applicable` Schema 与 fail-closed 特征；仅在训练集内部生成 70/15/15 化学体系分组切分和 5 折分组 CV；逐条审计 legacy `mpid`、本地 MP `mp-*`、多结构化学式与 JARVIS；最后计算训练门禁。当前主切分与 CV 跨槽重叠均为 0，但许可未批准、15 个标签超过 Prompt 的 8 eV 上限、142 条含不支持元素、3 条 He/Ne/Ar 电负性缺失、verified structure pairing 为 0，JARVIS 75,993 条 OptB88vdW 记录保持独立且不可混入，因此最终为 `training_blocked`。脚本不训练模型、不修改 RF 权重、不下载数据或依赖、不启停服务、不触碰 Holdout、不执行 Git 写操作，`release_ready=false`；详见 [WP10.9 Training Readiness Audit](../docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z/WP10_9_5_TRAINING_READINESS_REPORT.md)。

WP10.10 BandGap 成分 RF 调用治理与结构模型数据准备：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_10_bandgap_dual_route.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_10_bandgap_dual_route.py \
  --verify \
  --audit-dir docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z \
  --json
```

该脚本不改动冻结 RF 或旧 11 维特征实现：路线 A 增加独立输入 Guard，检查严格化学式、118 元素支持表、He/Ne/Ar 电负性缺失、11 维特征、条件上下文、模型文件和权重 SHA-256，并验证拒绝时推理调用次数为 0；Agent/MCP 继续使用原 7 Servers / 44 Tools 基线。路线 B 从 WP10.9 冻结候选与本地 MP 摘要重新计算嵌入结构摘要/坐标指纹和方法矩阵，17,073 条样本中 `candidate=13,190`、`ambiguous=3,777`、`unmatched=106`、`verified=0`，JARVIS 75,993 条 OptB88vdW 记录保持独立。当前正式结构训练候选为 0，独立评测集仍 `blocked`，不训练、不下载、不修改模型、不启停服务、不触碰 Holdout、不执行 Git 写操作；`training_authorized=false`、`release_ready=false`。详见 [WP10.10 最终报告](../docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z/WP10_10_FINAL_REPORT.md)。

WP10.11 BandGap 消融与泛化预注册/准入审计：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_11_bandgap_ablation_generalization.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_11_bandgap_ablation_generalization.py \
  --verify \
  --audit-dir docs/audit/wp10_11_bandgap_ablation_generalization_20261230T003649Z \
  --json
```

该脚本只生成非穷举消融计划、泛化协议、候选登记和准入阻断审计，不训练或调参、不修改 RF 权重、不安装依赖、不下载数据、不启停服务、不触碰 Holdout、不执行 Git 写操作。当前候选依赖探测为 `numpy/sklearn/torch` 可用，`xgboost/lightgbm/torch_geometric` 不可用；许可、19 条标签审核、独立评测、结构配对和训练授权仍未关闭，因此 `ablation_executed=false`、`generalization_verified=false`、`candidate_promoted=false`、`decision=retain_baseline`、`release_ready=false`。详见 [WP10.11 最终报告](../docs/audit/wp10_11_bandgap_ablation_generalization_20261230T003649Z/WP10_11_FINAL_REPORT.md) 与 [BandGap 消融与泛化协议](../docs/BANDGAP_ABLATION_AND_GENERALIZATION_PROTOCOL.md)。

WP10.12 BandGap 候选验收审计：

```bash
"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_12_bandgap_candidate_acceptance.py --json

"$MATERIAL_AGENT_PYTHON" scripts/run_wp10_12_bandgap_candidate_acceptance.py \
  --verify \
  --audit-dir docs/audit/wp10_12_candidate_acceptance_20261230T004432Z \
  --json
```

该脚本只读校验 WP10.8–WP10.11 证据并生成规定的五类 WP10 候选验收产物：模型优化报告、实验登记、消融报告、泛化报告和候选验收 JSON。它对 5 个新增候选逐项检查 G9 十项门禁；缺失训练、独立评测、许可、结构配对、资源数据、回滚和人工批准时保持阻断，因此当前 `decision=retain_baseline`、`g9_candidate_acceptance_passed=false`、`candidate_promoted=false`、`wp11_release_candidate_allowed=false`、`release_ready=false`。脚本不训练、不推理、不安装依赖、不下载数据、不修改模型权重、不启停服务、不触碰 Holdout、不执行 Git 写操作。详见 [WP10.12 模型优化报告](../docs/audit/wp10_12_candidate_acceptance_20261230T004432Z/WP10_MODEL_OPTIMIZATION_REPORT.md) 与 [BandGap 候选验收策略](../docs/BANDGAP_CANDIDATE_ACCEPTANCE_POLICY.md)。

伪标签流程入口：

```bash
"$PY" scripts/calibrate_pseudo_label_policy.py \
  --candidates examples/pseudo_labels/validation_candidates.jsonl \
  --truth examples/pseudo_labels/validation_truth.jsonl \
  --base-policy configs/pseudolabels/pilot_policy.json \
  --holdout examples/pseudo_labels/holdout_lock.json \
  --output-policy data/pseudo_labels_pilot/calibrated_policy.json \
  --report data/pseudo_labels_pilot/calibration_report.json --json

"$PY" scripts/build_pseudo_label_version.py \
  --root data/pseudo_labels_pilot/registry \
  --candidates examples/pseudo_labels/train_candidates.jsonl \
  --policy data/pseudo_labels_pilot/calibrated_policy.json \
  --holdout examples/pseudo_labels/holdout_lock.json --json

"$PY" scripts/review_pseudo_labels.py \
  --root data/pseudo_labels_pilot/registry \
  --version pseudo_pilot_v1 \
  --review examples/pseudo_labels/review_events.json --json

"$PY" scripts/validate_pseudo_label_version.py \
  --root data/pseudo_labels_pilot/registry --version pseudo_pilot_v1 --json

"$PY" scripts/rollback_pseudo_label_version.py \
  --root data/pseudo_labels_pilot/registry \
  --version pseudo_pilot_v1 --reason "restore reviewed version" --json
```

校准脚本只读取 Validation 候选和真值；构建脚本要求非空 Holdout 锁，并生成不可变版本、A/B/C 队列和审核入口。回滚前会校验目标版本，切换后再次校验激活状态。规则与目录结构见 [伪标签、仲裁与人工审核流程](../docs/PSEUDO_LABEL_WORKFLOW_CN.md)，可运行样例见 [伪标签样例](../examples/pseudo_labels/README.md)。

阶段四模型评估入口：

```bash
# Holdout 评估示例
"$PY" scripts/evaluate_axis_calibration.py \
  --dataset-dir data/governance/matcurvs_l1_stage4_v1 --split holdout --warm-repeat \
  --output data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.json \
  --samples-output data/model_optimization_pilot/axis_calibration_baseline_holdout_v1.samples.jsonl --json

# Evidence Fusion 治理审计
"$PY" scripts/evaluate_evidence_fusion.py \
  --dataset-dir data/governance/matcurvs_l1_stage4_v1 \
  --candidates data/model_datasets/evidence_fusion_v3/train_candidates.json \
  --output data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json --json

# 晋级判断与实验登记
"$PY" scripts/assess_model_promotion.py --help
"$PY" scripts/register_model_experiment.py --help
```

这些脚本依赖本地数据和 checkpoint，这些目录不随 Git 提供。评估报告统一遵循 [统一评估协议](../docs/evaluation/evaluation_protocol.md)；阶段四结果见 [模型优化结果](../docs/MODEL_OPTIMIZATION_STAGE4_CN.md)，指标和模块说明见 [MatCurvs 模块说明](../matcurvs_patch/README.md) 和 [适配、优化与评测](../matcurvs_patch/docs/PATCH_AND_OPTIMIZATION_CN.md)。

## 7. 安全检查与维护

```bash
python scripts/release_security_check.py
python scripts/scan_secrets.py README.md AGENTS.md SKILLS.md CONTRIBUTING.md CHANGELOG.md \
  agent mcp_servers matcurvs_patch materials_data_service model_services scripts deploy docs web \
  --exclude 'agent/tests/*' --fail-on-findings
python scripts/maintenance_cleanup.py --dry-run
```

`maintenance_cleanup.py` 应先运行 dry-run，确认待清理范围后再执行。
