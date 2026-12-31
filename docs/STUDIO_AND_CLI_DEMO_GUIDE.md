# Mat-AI Studio 与命令行统一演示手册

本文把浏览器 Studio、研究工作台、工具实验室以及命令行/REST 演示收敛到一条可重复的流程。演示目标不是“每页都能点开”，而是让人看清：入口如何调用同一套 Agent 与工具、结果如何保留来源和状态，以及哪些结论当前不能给出。

## 1. 演示前的边界

先说明五条边界，再开始操作：

1. **工程执行成功不等于科学验证成功。** Job 的 `succeeded`、`prediction_available`、工具 `status=ok` 都只表示对应步骤完成，不代表结论已获独立科学验证。
2. **本地不等于实时。** 内置文献是本地静态快照，不联网、不代表“最新进展”。
3. **Materials Project 是计算汇总数据。** 不是实验测量、合成配方或相纯度保证。
4. **不夸大专业工具。** XRD 模拟是理想计算谱，物相匹配只给候选；Rietveld 图模板解析不执行 Rwp 或相含量定量精修；缺少校准的曲线只能保留像素/归一化坐标并标记降级。
5. **Agent Memory 是默认关闭的 opt-in 初版。** `agent/memory/` 已实现并测试 SQLite/FTS5 来源约束、准入、隔离、冲突、替代、撤销和有界 Context Pack；Worker 可通过显式开关装载 `context_only` 上下文，REST 对话可传可选 `project_id`，并提供受现有鉴权保护、按当前 `user_id` 隔离的 `/v1/memory/*` 管理入口。Studio 尚无 Memory 页面，也没有 Memory MCP、完整 REST CRUD/历史接口或统一 Review Store 映射，不要把 `TaskContext`、Job、Trace 或历史聊天记录展示成生产长期记忆。边界和配置见 [Agent Memory 架构与 Opt-in 集成初版](AGENT_MEMORY_ARCHITECTURE.md)。

当前服务入口：

- Studio：`http://127.0.0.1:8090/studio`
- 就绪检查：`GET http://127.0.0.1:8090/ready`
- OpenAPI：`http://127.0.0.1:8090/docs`
- 工具注册表：`http://127.0.0.1:8090/demo/tools`

这里的十个入口是 Studio 页面功能。MCP 的 `stdio` 是工具服务与外部 Harness 的进程传输方式，不是 Studio 的十个网页入口。

如果服务已经启动，可先只读检查：

```bash
curl -sS http://127.0.0.1:8090/ready
```

本手册不要求切换生产配置，也不授权修改模型、数据库或 Holdout。

## 2. Studio 十个入口的演示清单

建议按下列顺序演示：先用确定性结果展示可信链路，再看任务和证据，最后演示模型/视觉与边界。

### 2.1 对话 · Chat

打开“对话”，首页的“快捷任务”已与快捷指令合并为统一入口：共有 33 项，按 9 个任务域切换。对话题点击后只把目标填入输入框，不会自动发送；需要文件的题目会明确标注“需上传”，须先上传 PDF 或图片。曲线与电化学题不会伪装成对话附件：点击后直接进入“曲线计算”页，并预选对应任务。

当前任务域与演示口径如下：

| 任务域 | 包含能力 | 必须保留的边界 |
| --- | --- | --- |
| 材料查询 | MP 单材料档案、化学式与摩尔质量、显式氧化态校验、化学计量可行性 | 化学计量与规则筛查不等于结构鉴定、热力学稳定或实验可合成 |
| 晶体结构 | fcc 晶胞构建、材料身份与本地物相候选、CIF 能力边界 | `build_crystal` 只构建常见晶型；Studio 不把后端 CIF 解析冒充用户上传入口 |
| XRD 分析 | α-石英与金刚石 Si 理想谱、NaCl 候选物相筛选 | 理想计算谱不是实测谱；候选用排序，不宣布最终物相 |
| 图谱识别 | 图表类型与 Panel、Raman D/G、显微图颗粒、XRD 图像峰位 | 低置信或未标定必须保留降级原因，不伪造 `2θ`、`cm⁻¹` 或物理尺寸 |
| 曲线与电化学 | 峰位、主峰 FWHM、Raman `I_D/I_G`、EIS 高频截距 | 点击后进入曲线计算页；物理计算要求真实坐标，缺少元数据时明确拒绝 |
| 文献检索 | Rietveld 指标、机器学习研究进展、证据不足拒答 | 只查本地静态快照，不宣称实时最新；无命中时说明证据缺口 |
| 论文与 PDF | XRD 曲线提取、Rietveld 图模板、论文综合解析、实验配方草稿 | 保留 Figure/Panel/页码与降级信息；不把图模板解析说成精修，不自动写入 ELN |
| 模型预测 | BandGap 正常预测、不支持元素拒绝、缺失特征审核、未训练目标边界 | 区分模型推理成功与科学验证成功；不静默补零，不用带隙模型替代其他目标 |
| 实验与计算 | DFT/MD 参数模板、ELN 只读检索、实验配方校验 | 模板不是实际计算；只做只读查询或契约校验，不修改数据库 |

建议首先演示“LiFePO4 化学式与摩尔质量”或“α-石英 XRD 模拟”，因为数值确定且容易和工具结果核对。

### 2.2 研究工作台 · Research Workbench

研究工作台是**只读聚合视图**，本身不创建任务、不重跑工具，也不修改审核记录。演示前先在对话、工具实验室或批量页完成一个任务，再刷新任务列表。

演示步骤：

1. 在对话中发送“计算 LiFePO4 的摩尔质量、元素组成和质量分数”，等到任务完成。
2. 进入“研究工作台”，刷新并打开最新 Job。
3. 依次查看 `Job`、`Result`、`Events`、`Artifacts`、`Trace` 和 `Reviews`。
4. 对产生的 Artifact 执行详情或下载，并对照 SHA-256。

讲解重点：

- Job 展示状态、尝试次数、时间和取消/重试信息；
- Result 是有界摘要，完整结果通过 `GET /v1/jobs/{job_id}/result` 查看；
- Artifact 只显示与该 Job 显式关联的产物，不按文件名猜；
- Trace 显示调用链、重试、降级和错误；
- Review 显示待审核项、决定和不可变修订；
- “聚合未完整”若是 `result_summary_truncated`，表示摘要被截断，不等于 Job 或 Artifact 丢失。

对应的 REST 只读检查：

```bash
BASE=http://127.0.0.1:8090
USER_ID=web-chat-user
JOB_ID=<上一步返回的 job_id>

curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID"
curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID/result"
curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID/workbench"
curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/artifacts?job_id=$JOB_ID"
```

事件可读取 SSE 流；需要保留进度时使用 `GET /v1/jobs/{job_id}/events`。核对下载链接时，Artifact 的准确接口是 `GET /v1/artifacts/{artifact_id}/download`。

### 2.2.1 任务流程 · Standard Task Workflows

“任务流程”是只读的标准流程目录，展示 `agent/workflows/catalog.py` 中 10 类标准任务以及 Studio 批处理封装流程的输入、必需/可选步骤、核验门禁、异常出口和预期产物。它说明“这类任务标准上怎么走”，不表示某个 Job 已经实际执行。

演示时依次切换：

1. `文献检索`：确认 `search_literature` 后进入来源和引用核验；
2. `PDF 解析`：确认必需解析步骤与 Figure/配方可选步骤；
3. `XRD 分析`：确认理想谱计算和候选物相比较，并保留“不是最终物相鉴定”的边界；
4. `实验记录`：确认校验、显式持久化和审批步骤分离；
5. `批量文件`：确认逐文件状态、批次汇总、训练清单和 ZIP 下载包，不让总 Job 成功掩盖单项降级。

随后进入“研究工作台”选择真实 Job，对比标准流程与运行实例图的区别。

### 2.3 MP 材料库 · Materials Project

该区域有“筛选发现”和“材料档案”两类任务：

- **筛选发现**：用元素、带隙、e_hull 等条件筛选，并展示筛选条件和来源；
- **材料档案**：按精确 `mp-*` ID 或化学式查询结构记录与计算属性。

可直接点击页面中的档案示例，例如 `mp-1020122`、`SiO2` 或 `LiFePO4`。演示时说明精确 ID 不替换成同式材料；化学式查询会列出精确化学式记录，不能把第一条直接当成实验样品。

### 2.4 批量文件 · Batch files

选择一批 PDF、图片或 ZIP。仅当整批全部是 PDF 时使用论文批量模式；混合批次走通用批处理。

演示建议：

1. 选择 1 个本地 PDF，先选 `summary`，确认能生成逐文件状态和摘要。
2. 再用 `full` 演示论文摘要、Figure 目录、曲线与配方草稿的组合输出；耗时和占用会更高。
3. 展示 `batch_summary.json`、`training_manifest.jsonl` 和统一下载包。
4. 如果有失败文件，保留失败状态和原因，不用其他文件的结果填补。

注意：配方草稿只供人工审核，不会自动写入 ELN；图表曲线未校准或图例未绑定时保持降级。

### 2.5 图谱分析 · Image analysis

上传 `examples/sample_data/02_xrd_pattern.png` 或 `examples/sample_data/01_micrograph.png`，先选“自动判断”或指定 XRD/普通曲线。

演示重点：

- 图型识别、Panel 和曲线数量只是模型/启发式结果，不是人工 Gold；
- 曲线数量与坐标可靠性要同时展示；
- 小图或坐标不可辨认时进入降级/复核，不伪造物理坐标；
- 批量图片同样生成逐文件状态和统一下载包。

如果只演示一个点，建议用 `02_xrd_pattern.png` 展示“图型候选 + 曲线提取 + 坐标降级原因”的完整状态链。

### 2.6 XRD 模拟 · XRD

演示两组输入：

1. `SiO2` 的 α-石英理想 Cu Kα 谱，`2θ≤60°`。预期约 12 个峰，前四峰约 20.88°、26.66°、36.58°、39.50°。
2. 观测峰 `[31.7, 45.45, 56.47, 66.24, 75.3]`，候选化学式 `NaCl`。预期 rock-salt NaCl 排首位，并明确 `final_identification=false`。

演示话术应明确：“这是计算谱或候选排序，不是未知样品的最终物相鉴定。”

### 2.7 文献检索 · Literature

使用查询：

```text
XRD Rietveld 差谱 Rwp
```

演示重点：

- 返回本地静态快照中的命中片段和来源；
- 当前没有人工 Relevance Gold，不报告“真实检索准确率”；
- 显示混合检索/重排状态及降级情况；
- 明确 `freshness_verified=false`，不能称为实时联网检索。

### 2.8 曲线计算 · Curve calculator

使用仓库公开样例，先上传 CSV，再选用对应任务：

| 文件 | 任务 | 预期结果 | 边界 |
| --- | --- | --- | --- |
| `examples/sample_data/08_calibrated_peak_curve.csv` | `summary` | 49 点，x 约 18–42，y 约 0.05–1.0 | 合成曲线 |
| 同上 | `peaks` | 主峰约 26.5，次峰约 35.0 | 不是材料鉴定 |
| 同上 | `fwhm_main_peak` | 主峰约在 26.5，FWHM≈1.41291 | CSV 未声明物理轴单位 |
| 同上 | `y_at_x`，`x_query=26.5` | 线性插值结果约 1.0 | 只验证确定性插值 |
| `examples/sample_data/09_raman_id_ig_demo.csv` | `raman_id_ig_ratio` | 按显式 D/G 区间和 `ratio_mode=height` 返回比值；当前样例约 0.6891 | 未扣背景，不代表真实样品质量结论 |

Raman 和 XRD 是不同分析任务；`analyze_curve_file` 没有名为 `xrd` 的 `task`，不要直接把图型名当作任务名。

### 2.9 工具实验室 · Tool Lab

工具实验室用来展示“同一工具契约，脱离自然语言后仍可直接验证”。从注册表选择工具并填入示例参数，提交后同样进入异步 Job。

建议按以下顺序：

1. `parse_composition`：`{"formula":"LiFePO4"}`，核对摩尔质量、元素和质量分数。
2. `build_crystal`：`fcc Cu, a=3.61 Å`，核对原子数和晶胞参数。
3. `predict_xrd_peaks`：`alpha-quartz SiO2`，核对峰位与“理想谱”限制。
4. `match_xrd_phases`：用上面的 NaCl 观测峰，核对候选排序和 `final_identification=false`。
5. `predict_property`：`{"formula":"SiO2","target":"band_gap"}`，核对预测值、模型字段和警告。
6. `analyze_curve_file`：分别用 `summary` 和 `fwhm_main_peak` 演示确定性指标。

BandGap 还可演示两个拒绝分支：

- `Ac2O3`：`unsupported_input`，`model_invoked=false`；
- `HeNe`：`missing_feature`，`review_required=true`，`model_invoked=false`。

正常 `SiO2` BandGap 当前约 5.362 eV，但必须同时显示 `composition_only_no_structure_features`、`historical_rf_baseline_only`、`independent_validation_absent` 等警告，`scientific_validity_verified=false`。它不是 CIF 结构模型，也不是 DFT 替代品。

三个受共享 Registry 策略保护的数据源工具可能返回 `materials data access blocked by the shared registry policy`。这是明确 fail-closed，不是待演示的功能故障。

## 3. 命令行 / CLI 演示

`scripts/demo_cli.py` 在**当前 Python 进程内**创建 `MaterialsAgent`，复用同一套路由、工具注册表和结果字段。它不经过 FastAPI、SQLite Job Store 或 Worker，因此不会生成 API Job、SSE 事件或工作台待审核队列。

注意：CLI 启动时会检查对话模型 provider 是否就绪。即使问题走确定性工具，provider 未就绪也会在启动阶段退出。

### 3.1 单次演示

在仓库根目录、使用项目运行环境执行：

```bash
python scripts/demo_cli.py \
  --question "计算 LiFePO4 的摩尔质量、元素组成和质量分数。" \
  --answer-mode deterministic \
  --json
```

可查看答案、工具证据、验证状态和 Trace：

```bash
python scripts/demo_cli.py \
  --question "模拟 α-石英 SiO2 的 Cu Kα XRD（2θ≤60°），列出前四个峰位。" \
  --answer-mode deterministic \
  --show-trace
```

### 3.2 附件演示

```bash
python scripts/demo_cli.py \
  --question "分析这份图谱，提取曲线、峰值和可靠性。" \
  --image examples/sample_data/02_xrd_pattern.png \
  --answer-mode deterministic \
  --json
```

`--attachment`、`--image` 和 `--pdf` 最终都把本地路径作为附件信息交给同一次 Agent 运行，路径会解析为绝对路径。文件必须能被当前进程读取。这条命令不经过 `/v1/uploads`，也不登记 API Artifact。

### 3.3 交互式演示

```bash
python scripts/demo_cli.py --answer-mode auto
```

输入问题回车运行；输入 `quit`、`exit` 或 `q` 退出。需要持久化 Job、Trace/Artifact 工作台、SSE、取消恢复或人工复核时，改用 Studio 或 REST。

### 3.4 Memory 初版与 opt-in 集成演示

`scripts/demo_memory.py` 与 `demo_cli.py` 不同：它不调用对话模型、工具注册表或 Agent，而是在隔离 SQLite 数据库上演示 Memory Service、上下文注入、候选审核和降级边界。默认在临时目录创建数据库，结束后清理。

```bash
python scripts/demo_memory.py
python scripts/demo_memory.py --json
```

脚本固定演示 6 个场景：

1. 用户确认的项目规则在新会话中召回，且不会出现在其他项目；
2. 两条文献带隙值冲突时双方保留为 `contested`，显式 `supersede` 后才选定其一；
3. 无来源的模型总结不能准入为 `accepted`；
4. 撤销后不再召回，但保留撤销事件；
5. 相同候选重复提交时合并来源，不重复创建记忆；候选可通过审核列表查看但不会进入召回。
6. 默认关闭时不创建数据库；显式启用后候选须先审核，召回项以 `context_only` 插入当前问题之前，且不进入 Evidence。

如需观察持久化文件，可显式指定一个**新的隔离路径**：

```bash
python scripts/demo_memory.py \
  --db /tmp/mat-ai-memory-demo.sqlite3 --json
```

不要把这个参数指向 Job Store、ELN、RAG 索引或生产数据库。Memory Store 会拒绝含非 Memory 表的已有 SQLite 数据库，并拒绝 `:memory:` 路径；这是隔离保护，不是待修复错误。

当前演示能证明：记忆条目可追溯、冲突不会静默合并、撤销有审计、候选审核门禁有效、默认关闭不创建数据库、召回项明确标记 `used_as=context_only` 且 `requires_evidence_recheck=true`，以及 Memory 不进入工具 Evidence。它不能证明 Studio 对话已具备已上线的长期记忆，也不代表已提供 Studio Memory 页面或持久化 Trace 模块。受限 REST 管理入口的现场演示见下一节。

### 3.5 Memory REST 管理入口（opt-in）

仅在显式设置 `MATERIAL_AGENT_MEMORY_ENABLED=1`，并把 `MATERIAL_AGENT_MEMORY_DB_PATH` 指向一个**专用于演示的新隔离文件**后，以下接口才可用；不要指向 Job、Review、ELN、RAG 或生产数据库。默认关闭时，状态接口返回 `disabled`，管理接口返回 `409 memory_disabled`，且不会创建数据库。

本地模式可在请求中带 `X-User-Id`；公开模式必须使用实际 API Key 鉴权。服务端始终以认证得到的用户作为 owner，请求体不能伪造 `user_id` 或 `actor`。下面示例假设已经启用 opt-in Memory：

```bash
# 1. 查看运行时状态（不返回数据库绝对路径）
curl -s http://127.0.0.1:8090/v1/memory/status \
  -H "X-User-Id: demo-user"

# 2. 显式提交候选；新条目只能是 candidate，不会自动召回
curl -s http://127.0.0.1:8090/v1/memory/candidates \
  -H "X-User-Id: demo-user" \
  -H "Content-Type: application/json" \
  -d '{
    "memory_type":"procedural",
    "content":"LLZO 项目统一采用实验测定的晶格参数。",
    "scope":"project",
    "project_id":"project-llzo",
    "subject":"LLZO",
    "predicate":"lattice_parameter_source",
    "object":"experimental_only",
    "sources":[{"source_type":"user_confirmed","source_id":"user-confirm-001"}],
    "admission_basis":"user_confirmed"
  }'

# 3. 查看 Memory 侧待审核队列；这一步和 recall 都不会创建数据库
curl -s 'http://127.0.0.1:8090/v1/memory/review-queue?project_id=project-llzo' \
  -H "X-User-Id: demo-user"

# 4. 用上一步返回的 memory.memory_id 做显式审核
curl -s http://127.0.0.1:8090/v1/memory/candidates/MEMORY_ID/decision \
  -H "X-User-Id: demo-user" \
  -H "Content-Type: application/json" \
  -d '{"decision":"accepted","reason":"用户明确确认的项目规则"}'

# 5. 只读预览召回；结果标记 context_only，且 memory_is_evidence=false
curl -s 'http://127.0.0.1:8090/v1/memory/recall?query=LLZO&project_id=project-llzo' \
  -H "X-User-Id: demo-user"
```

验收演示时应同时确认：审核前召回为空；接受无来源候选被 `409 source_required` 拒绝；其他用户或其他项目不可见；响应不含数据库路径；召回不是工具 Evidence，科学数值仍需回到权威来源核验。

## 4. REST / Job 演示

REST 路径用于展示完整任务生命周期。下面的 `X-User-Id` 适用于本地身份隔离；公开模式必须按实际鉴权配置调用，不能把本地请求头当作生产鉴权。

### 4.1 提交对话并读取结果

```bash
BASE=http://127.0.0.1:8090
USER_ID=demo-user

curl -sS -X POST "$BASE/v1/chat" \
  -H 'Content-Type: application/json' \
  -H "X-User-Id: $USER_ID" \
  -d '{"message":"计算 LiFePO4 的摩尔质量和元素组成","session_id":"demo-session","answer_mode":"deterministic"}'
```

如果服务端已显式启用 opt-in Memory，可在同一请求体加入受支持的 `project_id`（例如 `"project-llzo"`）；未提供时 Worker 不会猜测项目，只允许用户级和当前会话级 Memory。

响应中的 `job.job_id` 是任务标识；保存该值后再检查：

```bash
JOB_ID=<响应中的 job.job_id>

curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID"
curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID/result"
curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/jobs/$JOB_ID/workbench"
```

### 4.2 上传文件后提交工具

```bash
curl -sS -X POST "$BASE/v1/uploads" \
  -H "X-User-Id: $USER_ID" \
  -F 'file=@examples/sample_data/08_calibrated_peak_curve.csv'

curl -sS -X POST "$BASE/v1/tools/run" \
  -H 'Content-Type: application/json' \
  -H "X-User-Id: $USER_ID" \
  -d '{"tool_name":"analyze_curve_file","arguments":{"curve_file":"<上传响应中的 path>","task":"summary"},"session_id":"demo-session"}'
```

上传响应中的 `path` 是当前用户上传范围内的相对路径，不要改写成服务器绝对路径。工具的完整结果保存在 Job 的 `result_json` 中；需要查看大数组时读取 `GET /v1/jobs/{job_id}/result`。

### 4.3 Artifact

```bash
curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/artifacts?job_id=$JOB_ID"
curl -sS -H "X-User-Id: $USER_ID" "$BASE/v1/artifacts/<artifact_id>"
curl -sS -H "X-User-Id: $USER_ID" -o artifact.bin "$BASE/v1/artifacts/<artifact_id>/download"
```

只能下载当前用户有权访问且与 Job 关联的产物。路径穿越、外部 URL 和越权访问应被拒绝。

## 5. 演示结束时要显示的检查项

每次演示至少让观众确认：

- 使用的入口是 Studio、CLI、REST 还是 MCP，避免把不同执行路径混成同一事实；
- 调用了哪个工具、输入是什么、输出了什么；
- 模型版本、数据来源、单位、坐标空间和降级原因是否清楚；
- Job/工具成功是否被正确解释为执行状态，而非科学正确率；
- 证据不足、元素不支持、特征缺失、条件冲突或语料外时，系统是否拒绝、降级或进入 `needs_review`；
- 重要结果是否有 Trace、Artifact 和来源，而不是只展示一段自然语言。
- 若演示 Memory，明确说明它默认关闭、需要隔离数据库和显式开关；REST 只覆盖部分管理动作，召回只是上下文，不是科学证据，且 Studio 尚无独立 Memory 页面。

## 6. 常见问题与降级处理

| 现象 | 检查与处理 | 解释边界 |
| --- | --- | --- |
| `8090` 不可达 | 查看 `./scripts/local_stack.sh status` 与 `data/logs/`，不要临时修改生产配置 | 先区分服务未启动与接口返回错误 |
| 公开入口返回 `401` | 使用有效 API Key；不要将 Key 输出到日志或屏幕 | 这是公开 profile 的鉴权门禁，不是接口丢失 |
| 对话模型不可用 | 改用工具实验室或命令行中的确定性工具 | 模型不可用不影响确定性链路，也不能伪造结果 |
| 图谱分析为 `degraded` | 查看 `coordinate_space`、`warnings` 与降级原因；必要时改用已校准 CSV | 降级是质量合同的一部分，不隐藏原始限制 |
| Memory 返回 `disabled` | 检查显式开关和独立数据库路径 | 默认关闭，只读接口不得静默建库 |
| 外部数据工具被策略阻断 | 保留阻断信息，改用本地公开样本或获准数据 | 共享 Registry 采用 fail-closed 访问策略 |
| 工具返回 `needs_review` | 在工作台或审核接口查看原因与修正记录 | 执行成功不等于科学验证通过 |

## 7. 样例和验收证据

- [可直接验证的题目与预期结果](DEMO_VALIDATION_CASES.md)
- [机器可读题库](demo_validation_cases.json)
- [公开样例数据](../examples/sample_data/README.md)
- [研究演示说明（D01–D04）](WP8_DEMO_GUIDE.md)
- [研究工作台使用说明](WP8_RESEARCH_WORKBENCH_GUIDE.md)
- [Studio 功能样例报告](audit/studio_ui_and_feature_samples_20261230/FEATURE_SAMPLE_REPORT.md)
- [最新 12 域本地实测报告](audit/wp_live_service_12_domains_20261230T035658Z/WP_LIVE_SERVICE_12_DOMAINS_REPORT.md)
- [Agent Memory 架构与 Opt-in 集成初版](AGENT_MEMORY_ARCHITECTURE.md)
- [当前开放问题清单](CURRENT_OPEN_ISSUES.md)

这些样例只能证明入口、契约和本地执行链路在相应时刻可用，不构成独立科学验证、模型晋级或生产发布授权。
