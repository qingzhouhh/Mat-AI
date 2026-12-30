# Mat-AI 演示准备与现场操作手册

本文面向现场演示，不替代功能验收报告。目标是用一条可重复的流程，让观众看清四件事：Mat-AI 如何理解任务、如何调用确定性工具和模型、如何保留证据与状态、以及在证据不足时如何拒绝或降级。

当前演示环境按 `dual + Agent Memory + Tunnelmole` 准备：

- 本地 Studio：`http://127.0.0.1:8090/studio`
- 公开鉴权入口：`http://127.0.0.1:8091`
- 公网隧道：由 Tunnelmole 转发到 `8091`，不要把免费隧道 URL 写死到幻灯片
- Memory：独立 SQLite 文件 `data/memory/agent_memory.sqlite3`，只在当前显式启用的进程环境中生效
- 服务模式：`dual`，`8090` 本地无认证，`8091` 公开入口强制鉴权

演示的第一原则是：**说清楚系统做到了什么，也明确它没有证明什么**。Job 的 `succeeded`、工具返回 `status=ok`、模型返回预测值，都只代表对应执行步骤完成，不代表科学结论已被独立验证。

## 1. 开场先立住的五个结论

建议用下面五句话作为演示主线，后面每一步都对应其中一条：

1. **单 Agent 编排，不是多 Agent 聊天。** Agent 负责规划、路由、状态、Trace 和结果组织；确定性计算交给 MCP 工具。
2. **确定性优先。** 化学式解析、XRD 峰位、曲线 FWHM 等问题优先调用可复核工具，不依赖语言模型心算。
3. **结果必须带证据边界。** 输出保留工具名、输入、来源、单位、Trace、降级原因和复核状态。
4. **失败要显式暴露。** 不支持元素、缺失特征、坐标无法校准、语料不足时，应返回拒绝、`degraded`、`needs_review` 或 `blocked`，不能包装成确定结论。
5. **Memory 是上下文，不是证据库。** Memory 记住用户和项目之前确认过什么，但召回结果永远是 `context_only`，科学事实仍需回到权威来源核验。

现场不要使用以下表述：

- 不要说“系统自动得出科学真值”；应说“系统给出可追溯候选/计算结果，并标出验证边界”。
- 不要说“内置文献是最新实时检索”；应说“本地静态知识快照，`freshness_verified=false`”。
- 不要说“BandGap 支持 CIF 结构预测”；当前是成分级历史 RF 基线，不支持结构输入。
- 不要说“Memory 已经替代数据库/知识库”；Memory 只辅助会话和项目连续性，不替代 ELN、材料数据库、文献或 Trace。
- 不要把演示中出现的 `degraded` 说成故障丢面子；它恰好是质量门禁在工作的证据。

## 2. 演示前 15 分钟检查

### 2.1 打开终端并进入仓库

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
```

确认服务栈：

```bash
./scripts/local_stack.sh status
```

期望看到：

- `deployment-mode dual`
- `agent-api`、`agent-api-public`、四个 Worker、llama-server、OCR、Plottracer 和 7 个 MCP Server 均为 `running`
- `agent-readiness ready`
- `public-api-readiness ready`
- `api-consistency aligned`
- `agent-gpu-integrity passed`

确认两个 HTTP 入口：

```bash
curl -fsS http://127.0.0.1:8090/ready
curl -fsS http://127.0.0.1:8091/ready
```

确认 Memory 状态：

```bash
curl -fsS http://127.0.0.1:8090/v1/memory/status \
  -H 'X-User-Id: demo-presenter'
```

期望看到 `enabled=true`、`status=available`、`memory_is_evidence=false`。如果返回 `disabled`，说明当前进程没有加载 Memory 开关；可按下面的方式带独立数据库路径重启：

```bash
MATERIAL_AGENT_MEMORY_ENABLED=1 \
MATERIAL_AGENT_MEMORY_DB_PATH="$PWD/data/memory/agent_memory.sqlite3" \
./scripts/local_stack.sh restart dual
```

重启后再次检查服务和 Memory 状态。

确认 Tunnelmole：

```bash
./scripts/share_studio.sh status
```

期望看到 `status=running` 和 `port=8091`。如果未启动：

```bash
./scripts/share_studio.sh share --base-only
```

这里使用 `--base-only` 是为了不在终端输出访问令牌。公开 Studio 的带令牌一键链接只应在投屏前由你自己在本地生成，不能把令牌展示给观众或写入截图、幻灯片和日志。

### 2.2 准备好演示文件

提前把下面三个文件放在容易找到的位置：

- `examples/sample_data/08_calibrated_peak_curve.csv`：曲线确定性分析
- `examples/sample_data/09_raman_id_ig_demo.csv`：Raman D/G 比值，可选
- `examples/sample_data/02_xrd_pattern.png`：图谱识别与降级边界

如果还要演示批量 PDF 和 Artifact 下载，请提前准备一份你有权分享的短 PDF。没有 PDF 时，不要强行展示 Artifact 区；普通对话任务没有 Artifact 是正常行为。

### 2.3 提前打开浏览器

投屏前先打开：

1. 本地 Studio：`http://127.0.0.1:8090/studio`
2. 公开 Studio：通过 Tunnelmole 的 `/studio` 地址，并在投屏前完成鉴权
3. 可选：`http://127.0.0.1:8090/docs`，用于展示接口契约

不要在投屏状态打开 `data/runtime/security.env`，也不要在终端执行会打印 API Key 的命令。

## 3. 推荐演示时间线

标准版建议 25–30 分钟：

| 时间 | 演示内容 | 屏幕 | 观众应看到 | 背后原理 |
| --- | --- | --- | --- | --- |
| 0–3 分钟 | 开场与边界 | 幻灯片/Studio 首页 | 系统定位、可信边界 | 工程成功与科学有效分离 |
| 3–8 分钟 | `LiFePO4` 确定性计算 + 研究工作台 | 对话、研究工作台 | 数值、元素、Job、Trace | 路由 + MCP 工具 + Worker + 证据链 |
| 8–13 分钟 | α-石英 XRD + NaCl 候选筛选 | XRD 页或工具实验室 | 峰位、候选排序、`final_identification=false` | Bragg 定律、理想谱、候选排序不等于鉴定 |
| 13–17 分钟 | 曲线确定性计算 + 图谱降级 | 曲线计算、图谱分析 | FWHM/峰位；不可校准时的 `degraded` | 数值算法与视觉启发式的质量门禁 |
| 17–21 分钟 | 本地文献检索 | 文献检索 | 命中片段、来源、混合检索状态 | BM25 + Dense + RRF + Reranker |
| 21–24 分钟 | BandGap Guard | 工具实验室 | 正常预测、`unsupported_input`、`missing_feature` | 支持和缺失特征的 fail-closed |
| 24–28 分钟 | Memory 受限 REST 演示 | 终端 + 浏览器 | 候选、审核、隔离、只读召回 | 上下文记忆与科研证据分层 |
| 28–30 分钟 | 双通道、Trace 与总结 | Studio/Terminal | `8090`/`8091`、`aligned`、Trace | 本地体验与公开鉴权隔离 |

如果只有 10 分钟：保留 `LiFePO4 + 工作台`、`XRD`、`BandGap 拒绝分支` 和最后的双通道说明。

## 4. 详细操作与原理

### 4.1 开场与系统定位

#### 操作

打开本地 Studio，停在自由对话首页，不要立刻输入。先用一分钟介绍：

> Mat-AI 是一个材料科研 Agent 工作台。它把自然语言任务转成可检查的任务流程，再调用确定性材料工具、数据库和模型；所有关键步骤保留 Job、Trace、Artifact、来源和质量状态。它不是让语言模型直接猜答案，也不是多 Agent 群聊。

#### 原理

系统链路是：

```text
Studio/REST/CLI
  -> FastAPI 入口与身份识别
  -> Job Store
  -> Worker 按资源类型隔离执行
  -> Single Agent Orchestrator
  -> Tool Router / MCP Tool / 模型服务
  -> Verifier 与质量合同
  -> Result / Trace / Artifact / Review
  -> Studio 与 Interface 聚合展示
```

这条链路把“用户请求”和“科学证据”分成可审计的层次。演示时始终告诉观众当前看的是执行状态、工具结果、来源证据还是人工审核状态。

---

### 4.2 确定性计算与研究工作台

#### 操作

1. 点击首页“化学式与摩尔质量”快捷任务，或直接发送：

   ```text
   计算 LiFePO4 的摩尔质量、元素组成和质量分数。
   ```

2. 等待对话返回结果。
3. 点击左侧 **研究工作台**，点击“刷新任务”。
4. 打开刚创建的 Job，依次查看：
   - Job 状态和输入摘要
   - Result 摘要
   - Events
   - Artifacts（若该任务没有产物，明确说“此任务无 Artifact”）
   - Trace
   - Reviews

#### 预期结果

- `LiFePO4` 摩尔质量约为 `157.755 g/mol`
- 元素原子数为 `Li 1 / Fe 1 / P 1 / O 4`
- 返回 Li、Fe、P、O 的元素质量分数
- 工作台能按同一 `job_id` 聚合状态、结果和 Trace
- Job 状态成功只代表计算流程完成，不代表“结构已鉴定”

#### 背后的原理

- **Intent Router** 识别这是可确定的化学计量问题。
- Agent 选择 `parse_composition`，通过 MCP 工具契约调用，而不是让 LLM 自行乘加原子量。
- **Job/Worker 异步隔离** 把请求落入任务队列，Worker 按 `cpu/model/vision/gpu` 资源类型执行，便于恢复和审计。
- **Evidence/Trace** 记录输入、调用的工具、结果字段和状态，不把自然语言回答本身当作唯一证据。
- **Quality Contract** 区分执行完成、结果可用和科学验证。摩尔质量是确定性计算，但“化学式能解析”不等于“物相/晶体结构已确认”。

#### 讲解话术

> 这里最有价值的不是“算出了 157.755”，而是这个数字能从工具、输入、Job 和 Trace 回查。语言模型负责组织和解释，确定性计算交给工具。

#### 失败兜底

如果对话页返回较慢，打开工具实验室，直接搜索 `parse_composition`，填入：

```json
{"formula":"LiFePO4"}
```

点击“运行工具”，再回研究工作台刷新。这样仍然能展示同一条 Job 与 Trace 链路。

---

### 4.3 XRD 理想谱与物相候选

#### 操作

打开 **XRD 模拟**，分两次输入。

第一组：理想计算谱。

- 化学式：`SiO2`
- 物相：α-石英
- 辐射源：Cu Kα
- 范围：`2θ ≤ 60°`

第二组：观测峰候选筛选。

- 观测峰：

  ```text
  31.7, 45.45, 56.47, 66.24, 75.3
  ```

- 候选化学式：`NaCl`

#### 预期结果

- α-石英 SiO₂ 理想 Cu Kα 粉末谱约 12 个峰
- 前四个峰约为 `20.88°、26.66°、36.58°、39.50°`
- NaCl 候选中 `rock-salt NaCl` 排首位
- 应出现 `final_identification=false` 或等价提示，明确它只是候选排序
- 结果应保留输入、来源、计算约束和质量状态

#### 背后的原理

- XRD 峰位来自晶胞参数、晶面和 Bragg 关系 `2d sinθ = nλ`。这里的模拟是基于结构的理想运动学粉末谱，不包含真实仪器展宽、背景、择优取向和样品缺陷。
- 物相匹配是对观测峰与参考峰进行覆盖和排序，属于候选假设生成；真实样品还可能存在杂相、偏移、应变和多相叠加。
- 因此系统可以给出“最可能是哪个候选”，不能仅凭几个峰宣布最终物相，更不能替代 Rietveld 精修和人工判断。

#### 讲解话术

> 这一步同时演示两种科学诚实：理想谱可以确定地算出来，但物相鉴定只能先给候选；越接近真实实验，越需要说明哪些信息没有被证明。

---

### 4.4 曲线计算与图谱分析的降级边界

#### 操作

先打开 **曲线计算**，上传：

```text
examples/sample_data/08_calibrated_peak_curve.csv
```

依次执行以下任务中的两项即可：

- `summary`
- `peaks`
- `fwhm_main_peak`

预期看到：

- `summary`：49 个点，x 约 `18–42`，y 约 `0.05–1.0`
- `peaks`：主峰约 `26.5`，次峰约 `35.0`
- `fwhm_main_peak`：峰位约 `26.5`，FWHM 约 `1.41291`

然后打开 **图谱分析**，上传：

```text
examples/sample_data/02_xrd_pattern.png
```

执行自动判断或曲线提取。该样例可能按设计返回 `degraded`，例如坐标轴无法可靠校准，或曲线计数置信度不足。

#### 背后的原理

- 曲线 CSV 是确定性数值分析：读取点列、排序、找峰、计算半高宽和插值，结果可复现。
- 图谱分析同时涉及图像识别、曲线追踪和坐标轴校准；它们是不同的可信层级。模型或启发式可以估计“像几条曲线”，但没有可靠坐标时不能伪造 `°`、`cm⁻¹` 等物理单位。
- 质量合同会把能力不足表达成 `degraded`、`needs_review` 和原因码，而不是把像素坐标包装成物理结论。这是演示“可信 AI”比“看起来聪明”更重要的地方。

#### 讲解话术

> 我们可以从图中看到趋势，但系统不会假装看到了不存在的坐标刻度。数值计算、图像启发式、物理校准和人工复核是分开的。

#### 失败兜底

如果现场没有上传入口或浏览器剪贴板受限，直接打开工具实验室，先上传文件，再运行 `analyze_curve_file`。不要在无文件时只填示例路径。

---

### 4.5 文献检索与来源追溯

#### 操作

打开 **文献检索**，查询：

```text
XRD Rietveld 差谱 Rwp
```

或直接使用对话卡片：

```text
检索 Agent 服务器内置文献，解释 XRD Rietveld 精修中的 Difference 差谱和 Rwp 分别代表什么。
```

#### 预期结果

- 返回本地静态知识快照中的命中片段和来源
- 可见 BM25、Dense、Reranker 的混合检索状态
- 当前本地语料规模为 14,877 个检索块
- 明确 `freshness_verified=false` 或等价的静态快照边界

#### 背后的原理

- **BM25** 负责词面匹配，适合精确术语、化学式、缩写和材料名。
- **Dense Retrieval** 负责语义相近但表达不同的查询；两者通过 RRF/融合得到候选，再由 **BGE Reranker** 重新排序。
- 检索命中不是“事实为真”的证明。系统把命中片段、来源和检索路径保留下来，让用户能回看原文。
- 当前没有独立人工 Relevance Gold，因此只能展示可追溯检索和受控参考结果，不能宣称“真实检索准确率”或“已达到生产级 RAG”。

#### 讲解话术

> 这里的可信度不是一句“模型觉得相关”，而是“用了什么检索路径、命中了哪段本地材料、来源在哪里”。同时，本地静态快照不等于实时最新文献。

---

### 4.6 BandGap 输入 Guard：可用与不可用都要讲清楚

#### 操作

打开 **工具实验室**，选择 `predict_property`，做三次演示：

1. 正常输入：

   ```json
   {"formula":"SiO2","target":"band_gap"}
   ```

2. 不支持元素输入：

   ```json
   {"formula":"Ac2O3","target":"band_gap"}
   ```

3. 缺失特征输入：

   ```json
   {"formula":"HeNe","target":"band_gap"}
   ```

#### 预期结果

- `SiO2`：返回约 `5.362 eV`，状态为 `prediction_available`，并带有历史成分基线警告
- `Ac2O3`：返回 `unsupported_input`，`model_invoked=false`
- `HeNe`：返回 `missing_feature`、`review_required=true`、`model_invoked=false`
- 所有结果都应带模型标识、特征 schema、输入指纹和证据字段

#### 背后的原理

- 当前 BandGap 模型是 **11 维成分特征的历史 RF 基线**，不是结构感知模型，不能读取 CIF 晶格和原子坐标。
- 元素支持 Schema 当前覆盖 118 个元素中的 85 个；支持元素也不代表所有组合都具备良好泛化。
- `He/Ne/Ar` 电负性缺失时，系统不能静默填 0；缺失特征和元素不支持都必须 fail-closed，且不得调用模型。
- `model_invoked=false` 是证明 Guard 生效的关键证据：拒绝发生在模型调用之前。
- `prediction_available` 只表示可用预测，不表示 DFT 真值或科学验证完成；不要把 `confidence` 当作科学正确率。

#### 讲解话术

> 这是我们最希望展示的治理能力之一：模型不是“有输入就算”，而是先检查是否在适用范围内。不能支持的输入，系统明确拒绝，而不是删掉元素后继续猜。

---

### 4.7 Agent Memory：候选、审核、隔离和只读召回

Memory 当前是 opt-in 初版，演示入口是受限 REST，不是 Studio 独立 Memory 页面，也不是 MCP Tool。建议用独立演示身份 `demo-presenter`，避免和其他任务混在一起。

#### 操作

先查看状态和确认数据库可用：

```bash
BASE=http://127.0.0.1:8090
MUSER=demo-presenter
PROJECT=project-llzo-demo

curl -sS "$BASE/v1/memory/status" \
  -H "X-User-Id: $MUSER"
```

第一步，确认审核前没有可召回记忆：

```bash
curl -sS "$BASE/v1/memory/recall?query=LLZO&project_id=$PROJECT" \
  -H "X-User-Id: $MUSER"
```

第二步，提交一个候选记忆：

```bash
curl -sS -X POST "$BASE/v1/memory/candidates" \
  -H "X-User-Id: $MUSER" \
  -H 'Content-Type: application/json' \
  -d '{
    "memory_type":"procedural",
    "scope":"project",
    "project_id":"project-llzo-demo",
    "subject":"LLZO",
    "predicate":"lattice_parameter_source",
    "object":"experimental_only",
    "content":"演示项目统一采用实验测定的晶格参数，不使用未经验证的模型预测值。",
    "sources":[{"source_type":"user_confirmed","source_id":"demo-confirm-001"}],
    "admission_basis":"user_confirmed"
  }'
```

记录返回中的 `memory.memory_id`。新条目只能是 `candidate`，不会自动进入召回。

第三步，查看 Memory 侧待审核队列：

```bash
curl -sS "$BASE/v1/memory/review-queue?project_id=$PROJECT" \
  -H "X-User-Id: $MUSER"
```

第四步，用返回的 `memory_id` 显式接受候选：

```bash
curl -sS -X POST \
  "$BASE/v1/memory/candidates/<MEMORY_ID>/decision" \
  -H "X-User-Id: $MUSER" \
  -H 'Content-Type: application/json' \
  -d '{"decision":"accepted","reason":"用户明确确认的项目规则"}'
```

第五步，只读预览召回：

```bash
curl -sS "$BASE/v1/memory/recall?query=LLZO&project_id=$PROJECT" \
  -H "X-User-Id: $MUSER"
```

期望结果：

- 审核前召回为空
- 候选提交后状态为 `candidate`
- 接受后可召回一项
- 返回项标记 `used_as=context_only`、`requires_evidence_recheck=true`
- 顶层或响应标记 `memory_is_evidence=false`
- 换一个 `project_id` 召回应为空，说明项目范围隔离

#### 背后的原理

- **Memory Scope** 保存的是用户/项目/会话上下文，不是新的科研真值库。
- **Candidate → Review → Accepted** 生命周期把“模型提取或用户输入”与“被允许用于上下文”分开；没有来源的候选不能被接受。
- **Owner 隔离** 来自认证身份，`8090` 本地模式用 `X-User-Id` 模拟本地身份，`8091` 公开模式必须使用 API Key；请求体不能伪造 `user_id` 或 `actor`。
- **召回边界** 只召回未过期的 `accepted/contested` 项，并把它们作为上下文插入，不进入工具 Evidence 列表。Memory 数据库不可用时应降级，不得编造记忆或回退到其他数据库。

#### 讲解话术

> 记忆系统不是把聊天记录全塞进向量库。它先记住项目规则，经过显式审核后才允许作为上下文；即使被召回，也仍然要重新核验科学证据。

#### 可选 CLI 演示

不希望通过终端接口演示时，可以运行隔离演示脚本：

```bash
python scripts/demo_memory.py --json
```

该脚本固定演示 6 个场景：项目规则隔离召回、冲突保留与显式替代、无来源候选被拒绝、撤销审计、去重和默认关闭不建库。它使用临时数据库，适合做可重复的确定性展示；如果要展示真实 REST 状态，仍用上面的 `/v1/memory/*` 命令。

---

### 4.8 双通道、鉴权与 Tunnelmole

#### 操作

在终端查看：

```bash
./scripts/local_stack.sh status
./scripts/share_studio.sh status
curl -fsS http://127.0.0.1:8090/version
```

投屏时展示：

- 本地入口 `127.0.0.1:8090/studio`
- 公开入口通过 Tunnelmole 地址访问 Studio
- `api-consistency aligned`
- 公开入口端口为 `8091`

带令牌的一键链接不要现场打印到共享屏幕；如果要从头生成，提前在本地终端运行 `./scripts/share_studio.sh share`，打开浏览器并确认页面可用后再投屏。

#### 背后的原理

- `dual` 模式让同一台机器同时运行两个受控入口：`8090` 本地无认证，面向工作站；`8091` 公开 profile，强制 API Key。
- Tunnelmole 只转发 `8091`，不把无认证的 `8090` 暴露到公网。公开请求先经过认证中间件，身份由凭证决定；业务路由和 Worker 复用同一套执行逻辑。
- 双实例会校验运行时契约、配置和 OpenAPI 指纹，避免一个入口更新而另一个入口仍运行旧代码。
- Token 通过浏览器本地访问引导机制使用，不把真实 Key 写进仓库、提示词或公开日志。

#### 讲解话术

> 本地体验和公开访问不是两套业务代码，而是同一套 Agent 核心的两个运行 profile。我们把鉴权放在入口边界，把科学证据和任务状态放在同一条可追溯链路里。

---

### 4.9 收尾：用一条证据链结束演示

演示结束前回到研究工作台，选中一个已完成的 Job，展示：

1. 输入与任务状态；
2. 工具/模型执行结果；
3. 单位、来源、质量状态和降级原因；
4. Trace 与 Artifact/Review（如果有）；
5. 明确哪些内容仍需权威来源或人工审核。

建议收尾话术：

> 今天展示的不是一个只会生成文字的聊天框，而是一条可追踪的科研工作链：任务被拆解、确定性工具执行、模型只在需要时参与、结果保留来源和边界、异常能够被拒绝或进入复核。平台仍处于受控演示和候选阶段，科学许可、独立评测和生产发布还没有被这场景演示替代。

## 5. 时间压缩与扩展版本

### 10 分钟极简版

1. 开场五条边界（1 分钟）
2. `LiFePO4` 对话 + 研究工作台（3 分钟）
3. α-石英 XRD + NaCl 候选（3 分钟）
4. BandGap 的 `Ac2O3`/`HeNe` 拒绝分支（2 分钟）
5. 双通道与 Trace 收尾（1 分钟）

### 40–45 分钟扩展版

在标准版后追加：

- MP 材料库：查询 `SiO2` 多晶型并说明计算数据边界
- 批量文件：上传一份短 PDF，展示批处理状态和 Artifact 下载
- 工具实验室：`build_crystal` 的 fcc Cu、`validate_charge` 的 `LiCoO2`、`validate_units` 的单位维度检查
- CLI：`scripts/demo_cli.py --show-trace` 与 Studio/REST 的同源对照
- 故障注入：上传坐标不可辨认图，展示 `degraded`、`needs_review` 和原因码

## 6. 故障与追问处理

| 现场情况 | 立即处理 | 讲解方式 |
| --- | --- | --- |
| `8090` 不可达 | 查看 `local_stack.sh status` 和 `data/logs/`，不要临时改配置 | 明确是服务状态问题，先恢复再演示 |
| `8091` 返回 401 | 检查是否使用正确 API Key；不要在屏幕输出 Key | 这是公开 profile 的鉴权门禁，不是接口丢失 |
| Tunnelmole 未运行或 URL 变化 | 执行 `./scripts/share_studio.sh status`；必要时 `share --base-only` | 免费隧道地址动态分配，演示不依赖写死 URL |
| 对话模型不可用 | 切到工具实验室的确定性工具 | 展示“确定性优先”；模型不可用不应伪造计算结果 |
| 图谱分析返回 `degraded` | 解释缺少可靠坐标/置信度，继续用 CSV 展示确定性计算 | 降级是质量合同，不是隐瞒结果 |
| Memory 返回 `disabled` | 按 2.1 用显式环境变量重启 `dual` | 默认关闭是安全边界，不允许静默建库 |
| Memory 数据库缺失 | 提交显式候选可初始化；先检查路径隔离 | 只读接口不会偷偷建库，路径必须独立 |
| 外部数据工具被策略阻断 | 展示阻断原因，改用本地公开样本 | 共享 Registry 的访问策略是 fail-closed |
| 需要 Artifact 但当前任务没有 | 说明该任务正常无产物，改用批量文件任务 | 不把“无产物”误报为产物丢失 |

常见追问：

- **“为什么会调用不同工具？”** Agent 先路由，再由工具注册表匹配契约；同一任务尽量使用确定性工具。
- **“为什么不直接让大模型回答？”** 模型负责理解和解释，精确计算、结构、检索和状态应由工具/数据库提供，才能回查和回归测试。
- **“怎么防幻觉？”** 用工具证据、来源、质量合同、输入 Guard、降级和人工复核共同约束；不能承诺“零错误”，而是让不确定性可见。
- **“Memory 是向量数据库吗？”** 初版是 SQLite + FTS5 的结构/关键词检索，向量检索暂缓，先验证范围隔离、来源和审核价值。
- **“BandGap 能从 CIF 预测吗？”** 当前不支持；它是成分级历史 RF 基线，输入 Guard 会拒绝不支持元素和缺失特征。
- **“有没有独立人工 Gold？”** RAG 当前没有独立人工 Relevance Gold；历史 12 条标题派生查询保持 Controlled Reference，不冒充人工 Gold。
- **“什么时候能正式发布？”** 当前仍是受控演示/候选状态，不把本次演示当成生产切换或训练授权。

## 7. 演示幻灯片提纲

可以直接复制成 8 页幻灯片：

1. **标题页**：Mat-AI，面向材料科研的可追溯智能工作台。
2. **问题**：文献、结构、图谱和模型结果分散，用户难以判断来源、适用范围和证据强弱。
3. **架构**：Single Agent Orchestrator + MCP Tools + Models + Data & Knowledge + Trace/Review/Artifact。
4. **执行原则**：确定性优先、证据可追溯、逻辑/模型解耦、失败 fail-closed。
5. **现场演示**：`LiFePO4` 确定性计算 → 研究工作台 → XRD 候选 → BandGap 拒绝分支。
6. **科学边界**：执行成功 ≠ 科学验证；词面/语义检索 ≠ 科学真值；候选 ≠ 最终鉴定。
7. **Agent Memory**：项目上下文可延续，但 `context_only`、非 Evidence、候选需审核、用户/项目隔离。
8. **当前阶段与下一步**：受控演示可用；独立评测、数据许可、人工审核和生产发布仍需单独门禁。

每页只放一个主结论。现场细节放在讲稿和终端操作中，不要把大量 JSON 塞进幻灯片。

## 8. 演示完成后的留档

如果需要留下演示证据，记录以下字段即可，不要保存 API Key：

- 演示日期、服务模式、`source_fingerprint`（来自 `/version`）
- 每个演示任务的关键输入、工具名、`job_id`、`trace_id`
- 关键结果字段和 `quality_status`、`degraded_reason`、`needs_review`
- 如果演示了文件，保存上传文件名、Artifact ID 和 SHA-256
- 如果演示了 Memory，保存 `memory_id`、项目范围、审核状态和召回状态；不保存密钥
- 现场服务是否出现降级、如何恢复、是否影响演示结论

关联文档：

- [Studio 与命令行统一演示手册](STUDIO_AND_CLI_DEMO_GUIDE.md)
- [可直接验证的题目与预期结果](DEMO_VALIDATION_CASES.md)
- [Agent Memory 架构与 Opt-in 集成初版](AGENT_MEMORY_ARCHITECTURE.md)
- [研究工作台使用说明](WP8_RESEARCH_WORKBENCH_GUIDE.md)
- [当前未关闭问题清单](CURRENT_OPEN_ISSUES.md)
- [BandGap RF 适用范围](BANDGAP_RF_APPLICABILITY.md)
