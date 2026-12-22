# PDF 配方/工艺参数抽取与 ELN 输入规范

更新日期：2026-12-15

## 1. 是否需要专门的材料模型

第一阶段**不需要先训练一个专有材料模型**。原因是论文中的配方抽取有三类不同
风险，混在一个端到端模型里反而难审计：

1. **文本定位**：实验部分在 PDF 哪一页、哪一句；
2. **语义归一化**：`2.0 g Li2CO3`、`80 °C`、`4 h`、`air` 应该放进哪个字段；
3. **材料合法性**：化学式是否可解析、温度/时长/比例是否物理合理、证据在哪里。

当前实现采用“规则优先 + 确定性校验 + 人工审核”：

```text
PyMuPDF 页面文本
-> 实验/合成章节定位
-> 句子与工艺子句切分
-> 规则抽取（前驱体、溶剂、步骤、温度、时长、气氛）
-> pymatgen 化学式校验
-> 页码级 evidence 绑定
-> draft（必须人工审核）
-> 自动生成 ELN preview（不直接写入）
-> 人工确认后显式调用 record_experiment
```

这条路径不需要 GPU，速度快、可追溯，适合先把数据结构和审核闭环做稳。
如果后续要覆盖更复杂的论文（多栏排版、表格、Supplementary Information、
跨句指代），可以增加本地 Qwen 作为**可选结构化补全器**，但必须满足：

- 只输出 JSON Schema 规定的字段；
- 每个字段绑定 `evidence_ref` 和页码；
- 不能覆盖规则抽取出的原文证据；
- 输出仍是 `draft`，不能跳过人工审核直接写 ELN；
- 单位、化学式、数值范围仍由确定性校验器复核。

所以“专有材料模型”不是当前阻塞点。真正优先的是：文档解析、证据定位、
Schema、审核 UI 和纠错数据积累。后续用人工修正后的 draft 再训练/微调模型才
有干净的数据基础。

## 2. 工具入口

MCP 工具名：

```text
extract_pdf_recipe
```

输入：

```json
{
  "pdf_path": "data/uploads/web-chat-user/paper.pdf",
  "max_pages": 20,
  "output_dir": "outputs/recipe_demo",
  "project_id": "proj_demo",
  "sample_id": "sample_demo",
  "include_eln_preview": true
}
```

输出顶层字段：

```text
schema_version = materials-agent/recipe-draft/v1
status = draft | error
review_required = true
source
sample
recipe
process
evidence
confidence
warnings
extractor
eln_record_preview      # include_eln_preview=true 时提供
```

该工具**不会自动写 ELN**。它返回的是草稿和待提交 preview。

## 3. Draft Schema

### 3.1 `source`

```json
{
  "file": "/abs/path/paper.pdf",
  "sha256": "完整 SHA-256",
  "pages": 8,
  "title": "PDF metadata title 或首页标题",
  "author": "metadata author 或 null"
}
```

### 3.2 `sample`

```json
{
  "name": "Synthesis of LiCoO2",
  "formula": "LiCoO2",
  "formula_candidates": [{"formula": "LiCoO2", "count": 2}],
  "confidence": 0.6
}
```

规则：

- 优先从标题和“X was synthesized/prepared”句式找目标产物；
- 前驱体化学式不会再混入 `formula_candidates`；
- 目标产物即使出现在带质量数值的句子里，也不会被当作前驱体。

### 3.3 `recipe`

```json
{
  "precursors": [
    {"name": "Li2CO3", "amount": 2.0, "unit": "g", "evidence_ref": "ev_001"},
    {"name": "Co3O4", "amount": 1.0, "unit": "g", "evidence_ref": "ev_001"}
  ],
  "solvent": "ethanol",
  "solvents": ["ethanol"],
  "solvent_details": [
    {"name": "ethanol", "raw_name": "ethanol", "amount": 20.0, "unit": "mL", "evidence_ref": "ev_001"}
  ],
  "mixing_method": "ball_milling",
  "mixing_methods": ["ball_milling"]
}
```

规则：

- 溶剂和“带体积数值的 solvent”归入 `solvents/solvent_details`，不冒充前驱体；
- `precursors` 只保留有明确质量/摩尔量的原料；
- `evidence_ref` 指向页码级原文证据，不复制整篇 PDF。

### 3.4 `process.steps`

```json
{
  "step": 3,
  "operation": "annealing",
  "temperature_c": 800.0,
  "temperature_range_c": null,
  "duration_min": 300.0,
  "atmosphere": "air",
  "raw_clause": "annealed at 800 °C for 5 h in air.",
  "evidence_ref": "ev_002"
}
```

当前支持的典型操作包括：`ball_milling`、`milling`、`calcination`、`annealing`、
`sintering`、`freeze_drying`、`drying`、`hydrothermal`、`heating`、`stirring`、
`washing`、`centrifugation`、`evaporation`、`sonication`、`dispersion`、
`cooling`、`pressing`、`coating`、`mixing`、`dissolution`、`aging`。

温度/时长只在当前工艺子句内解析，避免从下一条步骤串值。支持区间温度、
`h/min/s` 统一换算成分钟，以及常用气氛名。

### 3.5 `evidence` 和 `confidence`

每条 evidence 至少包含：

```json
{
  "evidence_id": "ev_001",
  "kind": "precursor|solvent|process",
  "page": 3,
  "section": "Experimental section",
  "text": "原始句子（截断到 1200 字）",
  "source_sha256": "..."
}
```

`confidence.overall` 是保守启发式，不用于替代人工审核；`confidence` 低时要看
`warnings`，例如“未定位到实验段落”“未识别到带数量的前驱体”。

## 4. ELN 输入到底要什么

当前 ELN 由 `mcp_servers/eln.py::record_experiment` 接收一个 `record` 对象，
落库到 SQLite（单机演示）或 PostgreSQL（生产目标）。最小必填字段：

```text
project_id
sample_id
title
```

完整输入契约：

```json
{
  "project_id": "proj_demo",
  "project_title": "可选的 project 标题",
  "project_metadata": {},
  "sample_id": "sample_demo",
  "sample_metadata": {},
  "experiment_id": "可选的实验 ID；不传自动生成 exp_...",
  "title": "Synthesis of LiCoO2",
  "status": "planned|running|completed|failed|cancelled",
  "formula": "LiCoO2",
  "recipe": {
    "precursors": [],
    "solvent": null,
    "solvents": [],
    "solvent_details": [],
    "mixing_method": null,
    "mixing_methods": []
  },
  "process": {
    "steps": []
  },
  "result": {},
  "evidence": [],
  "operator": null,
  "parent_experiment_id": null,
  "measurements": [
    {
      "measurement_id": "可选的 meas_...",
      "kind": "XRD",
      "data": {},
      "artifact_path": "可选本地文件路径"
    }
  ],
  "idempotency_key": "可选，重放保护"
}
```

`draft_to_eln_record()` 自动生成的 preview 结构为：

```text
project_id
sample_id
title
status = planned
formula
recipe
process
result = {
  source_recipe_draft: {
    schema_version, source, confidence, warnings
  },
  review_required: true
}
evidence
operator
parent_experiment_id = null
measurements = []
idempotency_key = null
```

实际提交示例：

```bash
curl -sS http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-user' \
  -d '{
    "tool_name": "record_experiment",
    "arguments": {
      "record": {
        "project_id": "proj_demo",
        "sample_id": "sample_demo",
        "title": "Synthesis of LiCoO2",
        "status": "planned",
        "formula": "LiCoO2",
        "recipe": {"precursors": []},
        "process": {"steps": []},
        "result": {"review_required": true},
        "evidence": [],
        "measurements": [],
        "idempotency_key": "recipe-demo-001"
      }
    }
  }' | /root/autodl-tmp/local-llama/venv/bin/python -m json.tool
```

幂等语义：

- 相同 `idempotency_key` + 相同请求内容：返回已有 `experiment_id`，不重复写入；
- 相同 key + 不同内容：返回 `idempotency_conflict`；
- 写入前不会自动审批；需要显式 `record_approval`。

## 5. 提交前的确定性校验

`validate_recipe_record` 同时接受两种形态：

1. 旧的扁平抽取结构：`formula / components / temperature_c / duration_min`；
2. `extract_pdf_recipe` 生成的 `eln_record_preview` 嵌套结构。

它会检查：

- 化学式是否可被 `pymatgen.Composition` 解析；
- 组分是否对象、是否缺名称、数值是否非负；
- `fraction/percentage` 总和是否在 1.0 ± 0.02；
- 温度是否在 `[-273.15, 4000] °C`；
- 每个工艺步骤的时长是否为正数；
- 是否有来源证据与来源文档。

返回 `result.valid=true` 只代表结构合法，**不代表实验可复现**。例如配比是否
符合目标产物、是否需要补偿挥发、气氛和升温速率是否正确，仍需实验人员审核。

## 6. 当前边界与下一步

当前规则抽取适用于清晰、可复制文本的英文/部分中文实验段落。以下情况会降级
或需要改进：

- 扫描版 PDF：需要先接 OCR，当前 PyMuPDF 文本为空时不会凭空抽取；
- 双栏/脚注/表格混排：句子切分可能把相邻列拼在一起；
- 更复杂的句式、跨句指代、补充材料引用：规则覆盖不足；
- 水热釜填充率、升温速率、球料比、pH、纯度、供应商等字段尚未进入 v1 schema。

建议演进顺序：

1. 先积累人工审核后的 draft + 修改记录，作为训练/评测数据；
2. 增加 PDF 布局解析器/OCR 与表格抽取；
3. 用本地 Qwen 做 JSON Schema 补全和字段建议，但保留 evidence 与规则复核；
4. 最后再考虑针对材料合成语言的专用抽取模型，用来提高召回率而非替代审核。
