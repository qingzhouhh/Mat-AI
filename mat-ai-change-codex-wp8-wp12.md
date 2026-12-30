# Mat-AI：WP8–WP12 完整 Codex 执行计划

**文档版本：** 2.0  
**日期：** 2026-12-29  
**项目：** Mat-AI  
**仓库：** `github.com/qingzhouhh/Mat-AI`  
**目标：** 建设具备材料研究工作流、科学验证、模型计算、证据追踪和人工审核能力的材料科学 Agent 平台。

**总体路线：**

- WP8：Research Agent 产品化与工作台建设
- WP9：科学质量验证与独立 Gold Dataset
- WP10：底层算法、数据和模型的针对性优化
- WP11：工程化、模型资产治理与 Release Candidate
- WP12：生产部署、灰度验证和正式发布

---

# 第一部分：项目现状与执行基线

## 1. 当前项目状态

以下为截至 2026-12-29 已提供的阶段报告和本机模型资产信息。Codex 开始执行时必须重新读取仓库和运行环境，不能将本文中的历史状态直接当成实时状态。

| 阶段 | 状态 | 说明 |
|---|---|---|
| Stage 2–7 | 已完成历史验收 | 数据治理、伪标签、模型服务、工具验收 |
| Stage 14–19 | 已完成历史验收 | 数据源、文献、跨源审计、Agent E2E、发布门禁 |
| WP6.6 | 审计完成 | 环境、GPU、模型资产和数据权限审计 |
| WP7 | 已完成 | demo_ready_with_restrictions |
| WP8.0 | 已完成 | 产品基线审计 |
| WP8.1 | 未开始 | 等待 G0 人工批准 |
| WP9 | 未开始 | 科学验证 |
| WP10 | 未开始 | 第二轮优化 |
| WP11 | 未开始 | Release Candidate |
| WP12 | 未开始 | 生产发布 |

当前状态：

```text
demo_ready_with_restrictions = true
release_ready = false
formal_release_manifest = absent
actual_rollback_verified = false
clean_rebuild_verified = false
gpu_integrity_reverified = false
scientific_accuracy_independently_verified = false
```

不得把历史报告中的验收状态等同于本轮重新验证结果。

## 2. 当前模型资产的准确状态

### 2.1 RAG：Qwen3-Embedding-0.6B

实际文件位置：

```text
/root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B/
```

已知信息：

```text
model.safetensors ≈ 1.19 GB
config.json 已指向实际目录
```

现有语义索引：

```text
data/semantic_index_qwen3_0.6b/
  embeddings.npy
  metadata.json
```

索引信息：

```text
segments = 14872
embedding_dimension = 1024
```

索引 metadata 记录的模型路径也是上述实际目录。

当前配置：

```text
embedding_model = /root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B
use_dense = true
```

状态判断：

```text
model_file_present = true
config_path_resolved = true
semantic_index_present = true
historical_manifest_path_check = optional_missing
current_live_inference_verified = not_reverified
```

不得再将该模型简单描述为“未下载”。

### 2.2 RAG：BGE Reranker v2-m3

实际文件位置：

```text
/root/autodl-tmp/local-llama/models/BAAI-bge-reranker-v2-m3/
```

已知信息：

```text
model.safetensors ≈ 2.27 GB
config.json 已指向实际目录
```

当前配置：

```text
reranker_model = /root/autodl-tmp/local-llama/models/BAAI-bge-reranker-v2-m3
use_reranker = true
```

状态判断：

```text
model_file_present = true
config_path_resolved = true
historical_manifest_path_check = optional_missing
current_live_inference_verified = not_reverified
```

### 2.3 RAG 路径不一致问题

现有 Manifest 规定：

```text
models/Qwen3-Embedding-0.6B
models/BAAI-bge-reranker-v2-m3
```

项目中的 `models` 是软链接，当前指向：

```text
/root/for_SICCAS/local-llama/models
```

该目录不包含上述两个模型。

实际模型位于：

```text
/root/autodl-tmp/local-llama/models
```

所以历史审计出现了：

```text
Manifest path check = optional_missing
```

但这不代表实际权重不存在。

WP8 必须解决：

- Manifest 与真实文件路径不一致。
- `models` 软链接指向与配置不一致。
- `config.json` 使用绝对路径。
- 模型 Registry 与 Serving 路径是否一致。
- 模型下载、校验和、运行时加载是否采用统一资产身份。

不得为了让 Manifest 通过而直接复制多 GB 权重或随意修改软链接。

应先制定统一的模型路径和资产引用规范，再决定采用软链接、配置映射还是 Registry 路径解析。

### 2.4 MLIP：MACE-MP-0b3 Medium

原始状态：

```text
MLIP 权重缺失
MLIPService = requires_live_model
```

本轮已下载：

```text
models/mlip/mace-mp-0b3-medium.model
```

文件大小：

```text
79,472,952 bytes
约 75.79 MiB
```

SHA256：

```text
2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012
```

当前状态：

```text
weight_downloaded = true
hash_recorded = true
hash_verified_against_trusted_source = pending
registry_registered = pending
runtime_loaded = pending
energy_inference_verified = pending
force_inference_verified = pending
stress_inference_verified = pending
scientific_accuracy_verified = false
production_enabled = false
```

注意：权重下载成功不代表 MLIP 能力已经接入。

另外，用户提供的 SHA256 输出命令路径末尾出现 `.mode`，需要 Codex 核对实际 `.model` 文件是否与上述哈希对应，不能只复制历史输出。

### 2.5 BandGap Random Forest

当前已知：

```text
model = Random Forest Regressor
model_file = models/band_gap_rf.pkl
metadata = models/band_gap_meta.json
training_script = scripts/train_bandgap.py
service = mcp_servers/property.py
```

历史独立测试指标：

```text
test_samples = 3415
R2 = 0.6151
MAE = 0.7307 eV
RMSE = 1.0080 eV
```

模型主要使用组成特征，不包含完整晶体结构、温度、缺陷及实验条件。

定位：

```text
approximate_property_prediction
coarse_screening
not_high_accuracy_electronic_structure_calculation
```

不得删除该能力，也不得把它宣传为高精度带隙计算工具。

### 2.6 其他模型

当前历史资产审计：

- Qwen3-14B：真实加载和固定输入推理曾通过。
- Qwen3-VL-4B：真实加载和固定输入推理曾通过。
- Qwen2.5-VL-7B：真实加载和固定输入推理曾通过。
- Qwen3 Embedding：实际文件存在，待重新复验。
- BGE Reranker：实际文件存在，待重新复验。
- MACE-MP-0b3：权重已下载，待接入验证。
- MLIP 其他模型：未确认有本地权重。
- BandGap RF：已有模型和服务，作为近似性质预测工具。
- MatCurvs：存在多个模型和历史实验结果，但没有候选通过正式晋级门槛。

所有模型必须区分：

```text
defined
downloaded
hash_verified
registered
loaded
inference_verified
contract_verified
scientific_accuracy_verified
production_enabled
```

禁止使用一个 `available=true` 替代这些状态。

---

# 第二部分：系统总体架构

## 3. 保持单 Agent Orchestrator

不引入 Multi-Agent。

```text
User
 |
 v
Research Agent
 |
 +-- Intent Understanding
 |
 +-- Task Planning
 |
 +-- Tool Routing
 |
 +-- MCP / Skills
 |
 +-- Result Verification
 |
 +-- Evidence Arbitration
 |
 +-- Human Review Routing
 |
 +-- Response Composition
 |
 +-- Trace / State / Artifact
 |
 v
Research Services
 |
 +-- Literature Service
 +-- Materials Database Service
 +-- Structure Service
 +-- Property Prediction Service
 +-- MLIP Service
 +-- Curve Digitization Service
 +-- Experiment Analysis Service
 +-- Knowledge Retrieval Service
 |
 v
Model / Data / Compute
```

Agent 的职责：

1. 理解研究任务。
2. 分解任务步骤。
3. 选择工具和模型。
4. 管理工具调用。
5. 检查结果质量和证据。
6. 判断是否继续、重试、降级或请求人工审核。
7. 保存 Trace、Job、Artifact 和 Review。
8. 向用户返回可追溯结果。

Agent 不负责：

- 直接替代底层科学计算。
- 通过 LLM 猜测错误的材料数值。
- 自行训练底层模型。
- 绕过数据授权。
- 把不确定结果包装成确定结论。

## 4. 工具与模型职责边界

| 能力 | 负责模块 |
|---|---|
| 文献检索 | Literature / Retriever |
| 语义向量化 | Embedding |
| 候选片段重排序 | Reranker |
| 材料数据库查询 | MP / JARVIS / Starrydata2 |
| 晶体结构解析 | Structure |
| 带隙近似预测 | BandGap Property Service |
| 原子间势预测 | MLIP Service |
| 曲线图像提取 | MatCurvs |
| EIS/GCD 计算 | Electrochem Metrics |
| 质量核验 | Evaluator / Verifier |
| 任务规划与协调 | Research Agent |
| 人工修订 | Review / Revision |
| 过程追踪 | Trace / Job / Artifact |

## 5. 数据层原则

必须区分：

1. Raw Data
2. Structured Database
3. Knowledge / Evidence
4. Training Dataset
5. Evaluation Benchmark

数据源定位：

| 数据源 | 主要用途 |
|---|---|
| Materials Project | 计算材料数据库 |
| JARVIS | NIST 计算材料数据和分析资源 |
| Starrydata2 | 实验文献、样品和曲线数据 |
| MatCurvs L1 | 受控曲线训练和评测数据 |
| 新 Gold Dataset | 独立人工科学评测数据 |

MP/JARVIS 的计算数据和 Starrydata2 的实验数据不能未经方法、单位和条件对齐直接混合比较。

数据访问权限：

```text
local_only
internal_research
internal_production
external_exposure
```

未知许可默认 fail-closed。

当前历史审计状态：

```text
MP = local_only
JARVIS = local_only
Starrydata2 = local_only
production_approvals = 0
```

---

# 第三部分：WP8——Research Agent 产品化

## 6. WP8 总目标

将已有算法、模型和材料研究工具组织成可使用、可追踪、可审查的 Research Agent。

目标状态：

```text
demo_ready_with_restrictions
```

WP8 不负责证明所有底层模型的科学准确性，也不负责正式生产发布。

## 7. WP8.0：Baseline Audit

状态：已完成。

已有交付：

```text
WP8_0_BASELINE_AUDIT.md
WP8_CAPABILITY_MAP.md
WP8_DEMO_FLOW_MAP.md
WP8_GAP_ANALYSIS.md
WP8_EXECUTION_PLAN.md
WP8_0_ACCEPTANCE.json
```

历史基线：

- 12 项核心能力。
- 11 项 implemented_real。
- 1 项 partially_implemented，即 MatCurvs。
- 7 个 MCP Server。
- 44 个 MCP Tool。
- 4 类 Demo 工作流可在限制条件下使用。
- 尚未形成正式 Release Manifest。

WP8.0 不重复执行已消耗的 MatCurvs Round 2 Holdout。

## 8. WP8.1：Agent Runtime 与 Research Workbench

### WP8.1.0：Runtime / API / Model Path 审计

这是 G0 批准后建议首先执行的任务。

只读审计：

1. Python 运行环境。
2. Agent 依赖锁文件。
3. FastAPI 入口。
4. `/ready` 和 `/version`。
5. Agent API 启动脚本。
6. Worker 和 MCP Server。
7. 端口与进程关系。
8. 当前配置文件。
9. 模型路径解析。
10. Registry 与 Serving。
11. RAG 模型真实文件位置。
12. MLIP 权重实际位置。
13. 当前环境和 GPU 状态。

重点输出：

```text
WP8_1_0_RUNTIME_API_AUDIT.md
WP8_1_0_MODEL_PATH_AUDIT.md
WP8_1_0_ENVIRONMENT_MAP.md
WP8_1_0_IMPLEMENTATION_PLAN.md
WP8_1_0_ACCEPTANCE.json
```

验收：

- 说明 Agent API 不可用的真实原因。
- 找到运行入口和依赖环境。
- 找到 RAG 两个模型的实际路径。
- 明确 Manifest、软链接和 config 的冲突。
- 找到 MLIP 权重并核对 SHA256。
- 不修改环境、配置和模型文件。
- 不启动、停止或重启服务。

完成后停止。

### WP8.1.1：统一 Research Workbench

在现有 `/studio` 基础上扩展。

统一显示：

- Research Task
- Job
- Artifact
- Trace
- Review
- Model Status
- Data Source Status
- System Status

工作台应能够展示一个研究任务从提交到完成的完整过程。

### WP8.1.2：Job 管理

建议接口：

```http
GET /v1/jobs/{job_id}/workbench
```

要求：

- 只读聚合查询。
- 不改变现有 Job 生命周期。
- 保持旧接口兼容。
- Job、Trace、Artifact 使用稳定 ID。
- 支持超时后查询最终状态。
- 任务失败和降级状态可见。

### WP8.1.3：Artifact 管理

要求：

- 按 Job 关联产物。
- 按类型查询。
- 支持 `job_id` 过滤。
- 记录来源、版本、时间。
- 不覆盖历史产物。

### WP8.1.4：Trace 管理

Trace 应记录：

- 用户任务。
- Agent 计划。
- 工具调用。
- 工具参数摘要。
- 模型版本。
- 数据版本。
- 输入输出摘要。
- 耗时。
- 重试次数。
- 降级原因。
- 质量核验结果。

敏感字段不得无控制地写入日志。

### WP8.1.5：Review / Revision

复用现有机制：

- Review Queue。
- 人工 Accept / Reject / Request Changes / Abstain。
- Revision 不可变。
- 原始结果保留。
- 人工修订和自动结果能够区分。
- 每次修订有操作者和时间记录。

## 9. WP8.2：RAG 模型路径统一与真实验证

本阶段不下载 Embedding 或 Reranker。

### WP8.2.1：模型资产路径统一

目标：

让以下位置引用同一模型资产：

```text
config.json
deploy/model_assets.manifest.json
models/ symlink
model_registry
model_runtime
model_serving
semantic_index metadata
```

建议使用统一资产 ID：

```text
rag-qwen3-embedding-0-6b
rag-bge-reranker-v2-m3
```

要求：

1. 不重复存储权重。
2. 不删除现有模型。
3. 不直接覆盖用户配置。
4. 不随意更改软链接。
5. 路径解析优先使用明确的配置和 Registry。
6. 允许不同机器使用不同绝对路径。
7. 相对路径、绝对路径和软链接必须有确定的解析规则。
8. Manifest 的完整性校验应支持外部存储路径。

如果采用软链接，必须验证解析后的真实路径、权限和目标稳定性。

### WP8.2.2：Embedding 验收

真实加载 Qwen3-Embedding-0.6B。

检查：

- 模型目录完整性。
- SHA256。
- 模型 revision。
- GPU 加载。
- 固定输入。
- 输出维度。
- 向量归一化约定。
- Batch 推理。
- 显存占用。
- 推理耗时。

对已有 14,872 个片段的索引：

- 检查 metadata。
- 检查向量维度 1024。
- 检查模型路径和 revision。
- 抽样查询。
- 检查检索结果。
- 不默认重建索引。

如果索引与模型不匹配，先报告，不自动重建。

### WP8.2.3：Reranker 验收

真实加载 BGE Reranker v2-m3。

检查：

- 模型目录。
- SHA256。
- revision。
- query-passage 输入。
- 排序分数。
- Batch 推理。
- GPU/CPU 兼容。
- 显存和耗时。

### WP8.2.4：RAG E2E

验证：

```text
Query
 |
 v
BM25
 |
 +---- Dense Retrieval (Embedding)
 |
 v
Candidate Merge
 |
 v
Reranker
 |
 v
Evidence Selection
 |
 v
Agent Answer
```

至少比较：

- BM25 only。
- Dense only。
- BM25 + Dense。
- BM25 + Dense + Reranker。

指标：

- Recall@K。
- MRR。
- NDCG@K。
- Evidence Hit Rate。
- 引用准确率。
- 错误证据率。
- P95 Latency。

缺失模型时必须正确降级，不能伪装成完整 RAG。

## 10. WP8.3：四类真实研究工作流

### D01：Paper Research

真实 PDF → 文献解析 → Figure → Panel → Evidence → Research Report。

验收：

- 论文来源可追溯。
- Figure、Panel 关联正确。
- 结论引用可定位。
- 证据不足明确标注。

### D02：Curve Digitization

真实图表 → Panel → Axis → Legend → Curve → Numeric Data → Export。

验收：

- 曲线数量有质量报告。
- Axis 校准可追溯。
- Legend 不确定时返回 `legend_binding_unconfirmed`。
- 数值导出与原图关联。
- 不把图像提取结果自动当成科学真值。

### D03：Multi-source Materials Research

MP + JARVIS + Starrydata2。

验收：

- 计算值和实验值分开。
- 保留计算方法。
- 保留单位。
- 保留实验条件。
- 保留数据来源。
- 未授权的数据不得生产暴露。

### D04：Experiment Assistance

真实实验数据 → EIS/GCD → Metrics → Review → Revision → ELN。

验收：

- 真实数据有来源。
- 指标有计算方法和单位。
- 结果可以追溯。
- 人工修订保留历史版本。

## 11. WP8.4：MLIP 接入准备与验证

MLIP 是材料计算的独立能力模块，不是 Agent 自身能力。

### WP8.4.1：MACE 资产登记

登记：

```text
model_id = mlip-mace-mp-0b3-medium
model_file = models/mlip/mace-mp-0b3-medium.model
```

记录：

- 上游仓库。
- 发布版本。
- 下载地址。
- 文件大小。
- SHA256。
- 许可证。
- 模型格式。
- 适用元素。
- 计算理论级别。
- 依赖版本。

必须将本地 SHA256 与可信上游发布信息核对。

### WP8.4.2：运行时兼容性

检查：

- MACE 版本。
- PyTorch 版本。
- ASE 版本。
- CUDA 兼容性。
- GPU 架构。
- 模型加载方式。
- 模型格式兼容性。

先在隔离环境测试。

不得直接升级共享 Agent 环境。

### WP8.4.3：固定结构推理

选择具有明确来源和组成的测试结构。

先验证：

- 模型是否能加载。
- 原子结构是否能解析。
- 元素是否受支持。
- Energy 是否返回。
- Forces 维度是否正确。
- Stress 是否返回。
- 单位是否明确。
- 数值是否有限。
- 结果是否可重复。

### WP8.4.4：物理一致性

检查：

- 力与能量梯度的一致性。
- 应力张量维度和约定。
- 原子排列变化。
- 晶胞变化。
- 周期性边界。
- 结构旋转和平移。
- 数值稳定性。

不得将接口返回成功等同于物理正确。

### WP8.4.5：MLIP 服务接口

建议接口：

```text
predict_energy(structure)
predict_forces(structure)
predict_stress(structure)
relax_structure(structure)
```

要求：

- 明确输入结构。
- 明确元素支持范围。
- 明确单位。
- 明确模型版本。
- 明确计算失败原因。
- 记录 Trace。
- 资源限制可配置。
- 超出适用范围时拒绝或降级。

完成后 MLIP 只能标记为研究用途，除非科学验证另行通过。

## 12. WP8.5：Agent Quality Contract

Agent 不直接判断复杂科学计算的物理正确性，而是读取工具提供的质量结果。

建议统一状态：

```text
verified
degraded
needs_review
failed
```

建议统一质量字段：

```json
{
  "status": "verified",
  "confidence": null,
  "warnings": [],
  "evidence_refs": [],
  "model_id": null,
  "model_version": null,
  "data_version": null,
  "trace_id": null,
  "review_required": false
}
```

以上为接口设计示例，实际字段必须与现有工具契约兼容。

Agent 决策：

| 状态 | Agent 行为 |
|---|---|
| verified | 可以继续下游任务 |
| degraded | 返回结果并说明限制 |
| needs_review | 创建人工 Review |
| failed | 停止该工具链并说明失败 |

重试策略：

- 网络瞬时错误：允许有限次数重试。
- 参数错误：不盲目重试。
- 科学证据不足：不靠重复调用 LLM 解决。
- 模型权重缺失：不能假装成功。
- 单位或结构不一致：先处理输入问题。
- Review 未完成：不能把待审结果标为最终结论。

## 13. WP8.6：综合 Demo 验收

四类 Demo 完成真实 E2E。

故障测试至少包括：

1. PDF 解析失败。
2. MCP 超时。
3. Embedding 加载失败。
4. Reranker 加载失败。
5. Dense 检索为空。
6. 模型推理异常。
7. 数据源无权限。
8. Axis 校准失败。
9. Legend 未确认。
10. Review 未完成。
11. Artifact 不可读取。
12. Worker 中断。

输出：

```text
WP8_FINAL_ACCEPTANCE_REPORT.md
WP8_DEMO_EVIDENCE_INDEX.md
WP8_FAULT_INJECTION_REPORT.md
WP8_MODEL_INTEGRATION_REPORT.md
WP8_ACCEPTANCE.json
```

完成后停止，等待 WP9 授权。

---

# 第四部分：WP9——科学质量验证

## 14. WP9 总目标

WP9 解决：

- 什么是正确的科学结果？
- 怎样建立可信真值？
- 怎样验证工具输出？
- 怎样评估 Agent 最终回答？
- 哪些错误会影响最终科学结论？

WP9 不负责大规模训练模型。

## 15. WP9.0：历史结果和模型评测审计

必须重新梳理：

- Stage4–Stage10 训练代码。
- 训练配置。
- 权重。
- 数据来源。
- Train/Val/Test。
- 历史 Holdout。
- 指标定义。
- 评测脚本。
- 实际模型 Serving 路径。

### MatCurvs 历史边界

Round 2 Holdout 已经消耗。

必须登记：

```text
historical_holdout_consumed_for_round2 = true
holdout_reuse_allowed = false
```

不得：

- 重新调参。
- 重跑 Round 2。
- 训练新模型时使用该 Holdout。
- 将历史 Holdout 指标作为新一轮候选晋级证明。

历史结果仅用于报告和错误分析。

## 16. WP9.1：标注规范

建立人工标注和仲裁规范。

MatCurvs 需要覆盖：

- Figure。
- Panel。
- Curve Count。
- Curve Instance。
- Curve Trajectory。
- Legend Binding。
- Axis Type。
- Tick。
- Coordinate Calibration。
- Numeric Recovery。

标注状态：

```text
accepted
rejected
request_changes
abstain
needs_review
```

必须允许人工 abstain。

不能强制标注者在证据不足时生成确定标签。

## 17. WP9.2：新建独立 Gold Dataset

建立新的独立人工 Gold Dataset。

要求：

1. 数据来源明确。
2. 使用权限明确。
3. 原始图像保留。
4. Paper Group 隔离。
5. 去重。
6. 人工标注。
7. 双人或独立复核。
8. 争议仲裁。
9. 版本固定。
10. 测试集封存。

建议逻辑目录：

```text
datasets/gold/
  manifest.json
  source_registry.json
  images/
  annotations/
  reviews/
  evidence/
  splits/
  reports/
```

实施前检查仓库现有结构，不能直接覆盖已有数据。

Train/Validation/Test 必须按论文或其他独立来源实体分组，避免同论文图表泄漏。

## 18. WP9.3：MatCurvs 子任务评测

### Panel Detection

- Precision
- Recall
- F1
- IoU

### Curve Count

- Exact-K
- MAE
- Overcount
- Undercount

### Curve Instance

- Instance Precision
- Instance Recall
- Instance F1
- Matched IoU
- False Merge
- False Split

### Curve Tracking

- LR@0.5
- Mean Matched IoU
- Continuity
- Break Rate

### Axis Calibration

- Axis Detection F1
- Tick F1
- Calibration Success Rate
- Coordinate MAE
- Coordinate RMSE

### Legend Binding

- Binding Accuracy
- Unsupported Binding Rate
- Abstention Rate
- Human Review Rate

### Numeric Recovery

- Point-wise MAE
- Normalized Coordinate Error
- P95 Error
- Missing Point Rate

所有指标必须提前定义计算方式。

## 19. WP9.4：其他材料工具科学评测

不应只验证 MatCurvs。

### Structure

- 化学式解析准确率。
- 晶体结构解析成功率。
- 组成约束检查。
- 晶胞和坐标一致性。

### Materials Property

- 数值误差。
- 单位正确率。
- 数据来源一致性。
- 计算方法一致性。
- 适用范围外推。

### EIS/GCD

- 峰位或特征点误差。
- 面积、容量、阻抗等指标误差。
- 单位和计算边界。
- 人工标注对照。

### Literature / RAG

- Evidence Recall。
- Retrieval Precision。
- Citation Accuracy。
- Unsupported Claim Rate。
- Contradiction Detection。

### LLM/VLM

- 实体抽取。
- 实验条件抽取。
- 数值和单位抽取。
- 文献事实回答。
- 证据引用。
- 不确定性表达。
- 拒答准确性。

## 20. WP9.5：错误传播分析

建立完整错误链：

```text
PDF
 |
 v
Figure Detection
 |
 v
Panel Detection
 |
 v
Axis / Legend
 |
 v
Curve Instance
 |
 v
Trajectory
 |
 v
Coordinate Calibration
 |
 v
Numeric Recovery
 |
 v
Scientific Interpretation
```

逐类分析：

1. 哪一层首次引入错误。
2. 哪一层放大错误。
3. 哪些错误可以用后处理修复。
4. 哪些错误必须人工审核。
5. 哪些错误需要补充数据或模型训练。
6. 哪些错误属于输入质量问题。
7. 哪些错误属于科学证据不足。

交付：

```text
WP9_ERROR_PROPAGATION_REPORT.md
```

这份报告为 WP10 的优化优先级提供依据。

## 21. WP9.6：Agent Quality Contract Specification

将科学质量标准转化为 Agent 可以执行的工具契约。

交付：

```text
WP9_AGENT_QUALITY_CONTRACT_SPEC.md
WP9_TOOL_QUALITY_SCHEMA.json
```

定义：

- 工具质量字段。
- verified 判定。
- degraded 判定。
- needs_review 判定。
- failed 判定。
- 重试边界。
- 降级边界。
- 人工审核触发条件。
- Trace 记录要求。

WP9.6 不直接重写 Agent。

它负责提供可实施的质量规范，后续由 WP8 的相应实施阶段接入。

## 22. WP9.7：端到端科学有效性

建立：

End-to-End Scientifically Valid Result Rate。

曲线类任务中，一条曲线只有满足：

1. 实例提取正确。
2. 曲线身份无混淆。
3. 曲线数量和关系正确。
4. Legend 有充分证据或明确 abstain。
5. Axis 校准有效。
6. 数值误差在预先定义的容差内。
7. 结果可以追溯。

才计入完整科学有效率。

其他任务采用对应的科学有效性定义，不能用单一曲线指标代表整个材料 Agent。

交付：

```text
WP9_SCIENTIFIC_VALIDATION_REPORT.md
WP9_GOLD_DATASET_SPEC.md
WP9_GOLD_DATASET_MANIFEST.json
WP9_BENCHMARK_REPORT.md
WP9_ERROR_PROPAGATION_REPORT.md
WP9_AGENT_QUALITY_CONTRACT_SPEC.md
WP9_ACCEPTANCE.json
```

完成后停止，等待 WP10 授权。

---

# 第五部分：WP10——底层模型、算法和数据优化

## 23. WP10 总目标

WP10 不是重新训练所有模型。

它的任务是：

1. 找到影响科学结果的主要问题。
2. 判断规则、后处理或模型训练哪个更合适。
3. 使用 WP9 Gold Dataset 进行公平比较。
4. 优化模型和算法。
5. 通过独立评测后注册 Candidate。

成功不等于所有指标都提升。

如果没有候选通过门槛，应保留 Baseline。

## 24. WP10.0：历史模型审计

检查：

- Stage4–Stage10 训练脚本。
- 模型配置。
- 权重。
- 损失函数。
- 优化器。
- 学习率。
- 数据增强。
- 数据版本。
- 后处理。
- 推理代码。
- 训练日志。
- 历史指标。

输出：

```text
WP10_0_MODEL_HISTORY_AUDIT.md
WP10_0_TRAINING_CONFIG_AUDIT.md
WP10_0_DATA_LINEAGE_AUDIT.md
WP10_0_OPTIMIZATION_PRIORITY.md
```

不得先训练再寻找优化理由。

## 25. WP10.1：Baseline 冻结

基于新 Gold Dataset 固定：

- 数据版本。
- 模型版本。
- 权重 SHA256。
- 推理参数。
- 后处理参数。
- 指标计算方式。
- 随机种子。
- 运行环境。

先确保 Baseline 可以重复运行。

历史 Round 2 Holdout 不参与。

## 26. WP10.2：优化优先级

依据 WP9 错误分析确定优先级。

MatCurvs 当前重点：

1. Instance Separation。
2. False Merge。
3. False Split。
4. Curve Count。
5. Trajectory Continuity。
6. Legend Binding。
7. Axis Calibration。
8. Numeric Recovery。

不要仅依据某个单项指标选择优化方向。

## 27. WP10.3：MatCurvs Instance Separation

候选方案：

- Instance Embedding。
- Centerline。
- Boundary Separation。
- Geometry Constraints。
- Graph-based Association。
- Local Refinement。
- Hungarian Matching。
- 现有分割模型的后处理改进。

评价：

- Instance F1。
- False Merge。
- False Split。
- Matched IoU。
- Continuity。
- 推理延迟。

必须关注副作用。

历史 Curve Tracking 候选虽然提升过 LR@0.5，但 False Merge 恶化，不能晋级。

## 28. WP10.4：Curve Count 与 Tracking

优化：

- 曲线数量边界。
- 短碎片过滤。
- 短轨迹保护。
- 曲线交叉。
- 多曲线关联。
- 轨迹连续性。

不同图表类型必须有类型保护。

不能把 EIS、GCD、XPS 的几何规则无条件共享。

## 29. WP10.5：Legend Binding

优化：

- Legend 检测。
- 颜色、线型、标记符识别。
- 曲线与图例关联。
- 证据评分。
- Abstention。
- 人工审核。

不能仅根据颜色相似度自动给出确定材料属性。

## 30. WP10.6：Axis Calibration

优化：

- OCR。
- Tick Detection。
- Axis Type。
- 线性和对数轴。
- 非均匀刻度。
- 坐标映射。
- 校准异常检测。

校准不可靠必须拒绝确定映射。

## 31. WP10.7：RAG 检索优化

RAG 两个模型已经存在，不把重新下载作为优化任务。

基于 WP8 已完成的真实加载和 WP9 检索 Gold Dataset，优化：

- Dense Retrieval。
- BM25/Dense 融合。
- Candidate Top-K。
- Reranker 输入长度。
- Reranker Top-N。
- 文献切块。
- 元数据过滤。
- Evidence Deduplication。
- Citation Binding。

评价：

- Recall@K。
- MRR。
- NDCG。
- Evidence Hit Rate。
- Citation Accuracy。
- Unsupported Claim Rate。
- P95 Latency。

不能只看模型打分高低。

## 32. WP10.8：BandGap 模型优化

先确认现有模型的完整训练和测试数据谱系。

现有模型：

```text
Random Forest
formula/composition features
MAE = 0.7307 eV
RMSE = 1.0080 eV
R2 = 0.6151
```

当前用途：

- 大批量初筛。
- 粗略候选排序。
- 性质预测工具演示。
- 带隙范围的初步过滤。

不适合：

- 精确区分非常接近的带隙。
- 代替 DFT。
- 代替实验测量。
- 预测缺陷、温度和晶型效应。
- 对训练分布外材料给出无条件确定结果。

优化顺序：

1. 核查数据来源和许可。
2. 检查训练测试泄漏。
3. 建立化学体系分组评测。
4. 检查不同材料类别的误差。
5. 对比 composition-only 和 structure-aware 特征。
6. 评估 XGBoost、Random Forest、CGCNN、MEGNet 等合理候选。
7. 根据实际收益决定是否训练新模型。

不得默认复杂模型一定优于现有 RF。

如果现有数据不支持结构感知模型训练，应明确列为数据缺口。

## 33. WP10.9：MLIP 验证与优化

以 MACE-MP-0b3 Medium 为第一个候选。

任务：

1. 资产 SHA256 校验。
2. 上游版本和许可证确认。
3. 隔离环境安装。
4. 固定结构加载。
5. Energy 推理。
6. Forces 推理。
7. Stress 推理。
8. 梯度一致性。
9. 结构弛豫测试。
10. 元素覆盖测试。
11. 独立材料体系评测。

重点区分：

- 能加载。
- 能推理。
- 物理一致。
- 对目标材料体系准确。

这四个状态不能合并。

如果 MACE-MP-0b3 在目标陶瓷或电池材料体系上误差较大，应考虑专用数据微调或其他势模型，而不是盲目增加通用模型数量。

## 34. WP10.10：针对性训练与数据补充

只有 WP10.2 明确指出模型训练是必要手段时才执行。

可考虑：

- 人工 Gold 数据。
- Hard Negative。
- Badcase Mining。
- 数据增强。
- 类别均衡。
- Loss Function 优化。
- Frozen Backbone。
- LoRA。
- Full Fine-tuning。
- 模型蒸馏。

严格区分：

- 人工真值。
- 伪标签。
- 合成数据。
- 外部数据。

L2 伪标签不能作为人工真值。

所有外部数据必须先审核许可。

## 35. WP10.11：消融与泛化

每个 Candidate 必须与 Baseline 比较。

至少包括：

- 单变量消融。
- 多变量组合。
- 跨论文泛化。
- 跨材料体系泛化。
- 错误案例分析。
- 运行效率。
- 资源占用。

不能只报告最佳一次结果。

## 36. WP10.12：Candidate Acceptance

晋级条件：

1. 科学指标达到预定义门槛。
2. 没有不可接受的副作用。
3. 独立数据集验证通过。
4. 跨论文泛化通过。
5. 数据和模型许可明确。
6. 权重和配置可追溯。
7. 推理接口兼容。
8. 资源消耗满足要求。
9. 有回滚方案。
10. 人工审核通过。

候选只能进入 Candidate Registry。

不自动替换生产 Baseline。

如果未通过：

```text
decision = retain_baseline
candidate_promoted = false
```

交付：

```text
WP10_MODEL_OPTIMIZATION_REPORT.md
WP10_EXPERIMENT_REGISTRY.json
WP10_ABLATION_REPORT.md
WP10_GENERALIZATION_REPORT.md
WP10_CANDIDATE_ACCEPTANCE.json
```

---

# 第六部分：WP11——工程化与 Release Candidate

## 37. WP11 总目标

将经过验证的产品、模型、数据和服务组合为可复现、可审计的 Release Candidate。

WP11 不代表生产发布。

## 38. WP11.0：完整工程基线审计

检查：

- Git 状态。
- 用户修改。
- 依赖锁文件。
- Python 环境。
- GPU。
- 模型资产。
- 数据文件。
- Manifest。
- 许可证。
- MCP。
- Agent。
- Worker。
- Job。
- Trace。
- Artifact。
- Review。
- Rollback。

不覆盖用户已有修改。

## 39. WP11.1：环境可复现

目标：

- 隔离环境。
- 锁文件准确。
- 安装可重复。
- CPU/GPU 兼容。
- 服务启动入口明确。
- 运行探针通过。

不能直接修改共享环境。

## 40. WP11.2：模型资产完整性

为每个模型建立统一登记：

```text
model_id
model_name
source
revision
path
size
sha256
license
runtime
device
input_schema
output_schema
inference_verified
scientific_accuracy_verified
```

必须包括：

- Qwen3-Embedding。
- BGE Reranker。
- Qwen3-14B。
- Qwen3-VL。
- Qwen2.5-VL。
- MACE-MP-0b3。
- BandGap RF。
- MatCurvs 模型。

所有权重必须可追溯。

## 41. WP11.3：数据资产治理

每份数据必须具有：

- 数据来源。
- 版本。
- 权限。
- License。
- SHA256。
- 使用范围。
- 训练用途。
- 评测用途。
- 是否允许外部暴露。

MP/JARVIS/Starrydata2 当前历史状态为 local_only。

没有正式审批不得生产暴露。

## 42. WP11.4：完整服务 E2E

验证：

- Agent API。
- Worker。
- MCP。
- Model Serving。
- Job。
- Trace。
- Artifact。
- Review。
- Revision。
- Data Service。

要求：

所有关键调用可追踪到对应版本。

## 43. WP11.5：Rollback

区分：

```text
rollback_plan_created
rollback_implementation_complete
rollback_test_passed
actual_rollback_verified
```

只有真实执行回滚并验证后，才能标记：

```text
actual_rollback_verified = true
```

不得仅凭脚本存在宣称回滚完成。

## 44. WP11.6：Release Candidate

生成候选发布材料：

```text
release_candidate/
  manifest/
  models/
  data/
  configs/
  environment/
  tests/
  evidence/
  rollback/
  reports/
```

实际路径应遵守仓库现有结构。

正式 Release Manifest 需要独立审批。

交付：

```text
WP11_ENGINEERING_ACCEPTANCE_REPORT.md
WP11_MODEL_ASSET_REPORT.md
WP11_DATA_GOVERNANCE_REPORT.md
WP11_ENVIRONMENT_REPRODUCIBILITY_REPORT.md
WP11_ROLLBACK_REPORT.md
WP11_RELEASE_CANDIDATE_REPORT.md
WP11_ACCEPTANCE.json
```

---

# 第七部分：WP12——生产发布

## 45. WP12 总目标

只有所有科学、工程、权限和安全门禁通过后，才能进入生产。

## 46. WP12.0：发布审批

必须满足：

```text
scientific_accuracy_independently_verified = true
data_governance_approved = true
model_integrity_verified = true
environment_reproducibility_verified = true
service_e2e_verified = true
traceability_verified = true
actual_rollback_verified = true
release_manifest_approved = true
```

还必须核验：

- 第三方 License。
- NOTICE。
- 数据生产授权。
- 模型使用授权。
- 服务安全。
- 资源容量。
- 监控与告警。

任一关键条件不满足，停止发布。

## 47. WP12.1：Staging

在隔离环境部署。

不影响生产服务。

验证：

- 安装。
- 启动。
- 真实工具调用。
- 模型加载。
- 数据访问。
- E2E。
- 监控。

## 48. WP12.2：Shadow

新版本与旧版本并行。

新版本不直接影响正式用户结果。

对比：

- 科学输出。
- 错误率。
- 延迟。
- 降级率。
- 资源使用。
- Review 率。

## 49. WP12.3：Canary

小流量放量必须有独立审批。

监控异常后停止放量。

## 50. WP12.4：Monitoring

监控：

- API Availability。
- P50/P95 Latency。
- Tool Failure Rate。
- Model Load Failure。
- Retrieval Quality。
- Scientific Quality。
- Review Rate。
- Degraded Rate。
- GPU Memory。
- Data Access Failure。

## 51. WP12.5：正式发布与回滚

只有通过最终人工审批，才允许：

- 创建正式 Release Manifest。
- 发布模型和服务。
- 切换生产默认版本。
- 扩大流量。

必须有实际可执行的回滚路径。

---

# 第八部分：阶段依赖和审批门禁

## 52. 阶段依赖

```text
WP8.0 Completed
       |
       v
G0 Human Approval
       |
       v
WP8.1 Runtime / API / Workbench
       |
       v
WP8.2 RAG Path + Inference Verification
       |
       v
WP8.3 Four Research Workflows
       |
       v
WP8.4 MLIP Integration
       |
       v
WP8.5 Agent Quality Contract
       |
       v
WP8.6 Demo Acceptance
       |
       v
WP9 Scientific Validation
       |
       v
New Independent Gold Dataset
       |
       v
WP10 Targeted Optimization
       |
       v
Candidate Acceptance
       |
       v
WP11 Engineering / Release Candidate
       |
       v
WP12 Staging / Shadow / Canary
       |
       v
Human Production Approval
```

说明：

- WP8.4 的 MLIP 可以作为独立研究能力提前实施，但不能阻塞不依赖 MLIP 的核心 Agent Demo。
- WP8.5 的质量契约可以先基于已有工具逐步接入，WP9 完成后再根据科学标准完善。
- WP9 和 WP10 的科学验证、优化不能被 WP8 Demo 完成所替代。
- WP10 不要求所有模型都训练。
- WP11 不要求所有可选模型都进入生产。
- WP12 不自动继承任何之前的审批。

## 53. 审批门禁

| 门禁 | 内容 | 允许范围 |
|---|---|---|
| G0 | WP8.0 完成确认 | 开始 WP8.1.0 |
| G1 | Runtime/API 审计确认 | 批准有限环境恢复或开发 |
| G2 | Workbench 方案确认 | 开始工作台实施 |
| G3 | RAG 路径方案确认 | 批准有限配置修正 |
| G4 | 四类工作流方案确认 | 批准真实 Demo 开发 |
| G5 | MLIP 接入方案确认 | 批准隔离环境验证 |
| G6 | WP8 Demo 验收 | 开始 WP9 |
| G7 | Gold Dataset 和评测方案 | 开始正式评测 |
| G8 | WP9 科学验证 | 开始 WP10 |
| G9 | WP10 Candidate 验收 | 开始 WP11 |
| G10 | Release Candidate 验收 | 开始 WP12 |
| G11 | 正式生产审批 | 批准生产发布 |

每个门禁都需要人工确认。

---

# 第九部分：Codex 通用执行规范

## 54. 每阶段执行流程

### Step 1：Preflight

先读取：

- AGENTS.md。
- 当前阶段计划。
- 相关源代码。
- 相关测试。
- 历史报告。
- 模型 Manifest。
- 数据清单。

检查：

- Git 状态。
- 已有用户修改。
- 文件路径。
- 当前环境。
- 运行进程。

### Step 2：Read-only Audit

先确认真实状态。

不得仅根据 README 或旧报告推断。

对于模型资产必须同时检查：

- Manifest 路径。
- 实际文件。
- 软链接。
- Config。
- Registry。
- Runtime。
- Serving。

### Step 3：Implementation Plan

列出：

- 本阶段目标。
- 非目标。
- 影响文件。
- 接口变化。
- 数据变化。
- 依赖变化。
- 风险。
- 测试。
- 回滚。

### Step 4：Scoped Implementation

只实现批准范围。

不得顺手重构无关模块。

不得覆盖用户已有修改。

### Step 5：Verification

根据阶段执行：

- Unit Tests。
- Integration Tests。
- Contract Tests。
- E2E Tests。
- Static Checks。
- Compile Checks。
- Security Checks。
- Model Load Tests。
- Fixed Input Inference。
- Scientific Benchmark。

没有执行的测试必须明确标记。

### Step 6：Evidence

输出：

- 阶段报告。
- 验收 JSON。
- 测试日志。
- 文件清单。
- 模型哈希。
- 数据版本。
- 运行配置。
- 已知问题。

### Step 7：Stop Gate

完成后停止。

最终输出：

```text
stage_status
implementation_status
test_status
acceptance_status
known_issues
remaining_blockers
files_changed
git_status
next_stage
approval_required
```

不得自动进入下一阶段。

---

# 第十部分：全局禁止事项

未经明确、独立授权，Codex 禁止：

1. Git commit。
2. Git push。
3. Git merge。
4. Git rebase。
5. Git reset。
6. Git checkout。
7. Git clean。
8. Git stash。
9. Git tag。
10. 创建正式 Release Manifest。
11. 修改生产服务。
12. 重启生产服务。
13. 修改生产配置。
14. 修改正在使用的共享 Python 环境。
15. 替换生产模型权重。
16. 修改生产数据。
17. 修改数据访问权限。
18. 将未经授权的数据用于训练。
19. 将未经授权的数据外部暴露。
20. 修改或解锁 MatCurvs 历史 Holdout。
21. 重跑已消耗的 Round 2 Holdout。
22. 未经批准将 Candidate 替换为 Production Baseline。

特别规定：

- 下载 MLIP 权重已经完成，不代表授权修改模型 Registry 或生产服务。
- RAG 权重已经存在，不代表授权修改配置和软链接。
- “继续”“可以继续”“开始下一阶段”不等于以上操作授权。
- 任何可能影响现有用户数据和工作环境的动作必须单独审批。

---

# 第十一部分：当前执行顺序

## 55. 当前推荐执行路径

当前状态：

```text
WP8.0 = completed
WP8.1 = not_started
G0 = pending_human_approval
```

因此先不进入实施。

G0 批准后：

**第一项：WP8.1.0 Runtime / API / Model Path 只读审计。**

审计完成后：

**第二项：WP8.1.1 Workbench 设计和实施方案。**

然后依次处理：

1. Agent API 和运行环境。
2. Job / Artifact / Trace / Review 工作台。
3. RAG 路径统一。
4. RAG 真实加载和检索评测。
5. 四类真实研究工作流。
6. MLIP 隔离接入。
7. Agent Quality Contract。
8. WP8 Demo 验收。
9. WP9 Gold Dataset。
10. WP10 针对性优化。
11. WP11 Release Candidate。
12. WP12 正式发布。

其中 MLIP 验证可以单独排期，不需要为了它推迟文献检索、曲线提取、材料数据库查询等核心 Agent 工作流。

---

# 第十二部分：项目最终成功标准

Mat-AI 最终应具备：

1. 能理解材料研究任务。
2. 能分解研究任务。
3. 能调用文献和材料数据库。
4. 能执行材料结构和性质分析。
5. 能进行曲线提取和实验数据分析。
6. 能调用 RAG、LLM、VLM 和 MLIP 等模型服务。
7. 能检查工具输出质量。
8. 能识别科学不确定性。
9. 能触发人工审核和修订。
10. 能追踪任务、工具、模型、数据和证据。
11. 能复现模型和数据版本。
12. 能管理数据与模型许可。
13. 能安全降级和回滚。
14. 能通过独立科学验证。
15. 能在获得正式审批后安全发布。

最终状态必须分别验证：

```text
functional_correctness = verified
scientific_accuracy = independently_verified
data_governance = approved
model_integrity = verified
environment_reproducibility = verified
service_e2e = verified
traceability = verified
rollback = actual_verified
release_manifest = approved
production_release = human_approved
```

**最终原则：**

功能实现不等于科学正确。

模型下载不等于模型可用。

模型可用不等于科学准确。

科学准确不等于工程可发布。

工程可发布不等于获得生产授权。

Agent 能调用工具不等于 Agent 能保证工具的科学结果正确。

Mat-AI 的目标是建立一套能够执行研究任务、管理证据、识别不确定性、调用专业工具并接受科学审核的材料科学研究平台。
