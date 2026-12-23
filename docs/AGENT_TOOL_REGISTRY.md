# Agent Tool Registry and Integration

> 读者定位：本文件说明 7 个 MCP Server、41 个工具的注册表结构、调用入口与认证边界。
> 参数的权威来源是 [`deploy/mcp_registry.json`](../deploy/mcp_registry.json)；其中
> `display_name` 和 `description_zh` 会显示在浏览器“工具实验室”中。部署和 Codex 接入步骤见
> [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)。

## Registry

Single source of truth:

```text
deploy/mcp_registry.json
```

It records:

- MCP server name and module;
- HTTP port and path;
- Agent-callable tool name;
- original MCP tool name where different;
- category and read-only status;
- planner-facing description.
- live input/output JSON Schema through the runtime registry endpoint;
- timeout, Max Try, retry outcome, idempotency and write safety policy.

Current totals:

```text
servers: 7
tools:   41
```

The natural-language Agent now loads callable tools from this registry:

```python
from agent.tool_registry import register_all
register_all(agent)
```

API discovery:

```text
GET /v1/mcp/registry
GET /v1/traces/{trace_id}
```

所有工具统一返回严格的 `ToolResultEnvelope`；字段、策略和 Trace 见
[工具契约与追踪](TOOL_CONTRACTS_AND_TRACING.md)。

## Tool routing

### PDF chart path

```text
PDF
-> document parsing
-> BM25 page search
-> caption/figure binding
-> panel split
-> chart classification
-> MatCurvs extraction
-> Plottracer/Axis/instance/ink router
-> Paddle/Rapid OCR calibration
-> analyze_curve_file
-> artifacts and review queue
```

PDF 配方/工艺另走确定性草稿链路：

```text
PDF experimental text
-> extract_pdf_recipe (PyMuPDF + rules + pymatgen)
-> page-level evidence + draft
-> human review
-> eln_record_preview
-> explicit record_experiment
```

整篇论文的摘要、Figure 目录、曲线和配方统一入口：

```text
process_paper
-> PyMuPDF/Docling 正文解析
-> 规则摘要 + 章节
-> Figure 目录与可选曲线提取
-> 配方草稿与 ELN preview
-> paper.json / paper.md / paper_bundle.zip
```

### Image path

```text
image
-> detect_image_type
   -> curve request: extract_curves
   -> XRD/spectrum: analyze_xrd_image
   -> micrograph: analyze_image
```

### Literature path

```text
query
-> BM25 candidates
-> Qwen3-Embedding dense candidates
-> reciprocal-rank fusion
-> BGE reranker
-> metadata enrichment (title/authors/year/journal/page/section)
-> query-entity grounding
-> evidence or explicit entity_not_in_local_corpus
-> direct evidence answer / planner only when needed
```

实体校验覆盖人名、团队、机构、化学式、材料名、引号实体和谱图标签。缺失实体
不会再被语义近邻片段“顶替”；已有可用文献证据或明确缺失结论会直接结束，不会
再次调用 planner 后产生 `skip` trace。`materials-literature` 和 `matcurvs` 是
共享常驻 MCP 服务，`auto` 模式下不会静默回退到 worker 进程重复加载重模型。

本地检索与在线检索分开：

```text
search_literature -> local BM25 + dense + RRF + BGE rerank
search_online_literature -> OpenAlex / Crossref / arXiv / Europe PMC (explicit only)
```

Qwen3-14B is the text planner/answer model. It does not replace visual tools.

### Chemistry path

```text
formula
-> resolve_material
-> parse_composition / analyze_structure
-> optional check_composition_feasibility (SMACT rule screen)
-> optional validate_units / validate_charge / validate_recipe_record
-> property prediction
-> ELN persistence and approval
```

## Interfaces

### REST

Long or auditable work:

```text
POST /v1/chat
POST /v1/chat/batch
POST /v1/papers/process
POST /v1/papers/batch
POST /v1/tools/run
POST /v1/jobs
GET  /v1/jobs/{job_id}
GET  /v1/jobs/{job_id}/events
GET  /v1/jobs/{job_id}/result
GET  /v1/artifacts/{artifact_id}
GET  /v1/mcp/registry
GET  /v1/reviews
GET  /v1/xrd/phases
GET  /v1/cif/library
POST /v1/cif/upload
POST /v1/cif/{phase_id}/review
```

### MCP

Agent clients:

```text
stdio MCP for local Codex
Streamable HTTP MCP for private deployment
```

Remote Codex template:

```text
deploy/codex.mcp.remote.toml
```

Generate for a host:

```bash
python scripts/generate_codex_mcp_config.py \
  --host materials.example.com \
  --output .codex/config.toml
```

Set:

```bash
export MATERIAL_AGENT_MCP_TOKEN='shared-api-token'
```

The MCP servers must use the same token through
`MATERIAL_AGENT_API_KEY` or `MATERIAL_AGENT_API_KEYS_JSON`.

## Private deployment

Recommended boundary:

```text
browser/application
-> HTTPS REST API
-> private workers
-> MCP/model services on private network
```

Do not expose unauthenticated MCP. Use:

- API key or OIDC;
- TLS reverse proxy;
- VPN/Tailscale for internal users;
- per-user quotas;
- file-submission and artifact limits.

## Frontend chat

The natural-language page is:

```text
GET /chat
```

It calls:

```text
POST /v1/chat
-> queued agent.chat job
-> model worker
-> MaterialsAgent planning/tool execution
-> answer + evidence + trace_id
```

The page supports text, an optional image/PDF attachment and a bounded conversation
history. PDF, MatCurvs and model work stay asynchronous:

```text
POST /v1/chat {"message": "...", "attachment_path": "...", ...}
```

Async means the request returns a `job_id`; the browser subscribes to
`/v1/jobs/{job_id}/events` over SSE for real progress events instead of holding
one HTTP connection open for minutes.

## Verified examples

```text
NaCl formula query -> analyze_structure + literature
LiFePO4 charge-neutrality query -> check_composition_feasibility (SMACT 4.0.2; conservative pymatgen_sp candidates first, complete counts separate from returned candidates)
Li2O3 non-neutral composition -> check_composition_feasibility -> rule fail, not "does not exist"
Explicit oxidation states -> validate_charge
Figure 8 PDF -> 3 panels, real coordinates and y_at_x
Literature query -> BM25 30 + dense 30 -> RRF 20 -> BGE rerank
Missing team query -> filtered semantic neighbours + entity_not_in_local_corpus
Known author query -> metadata author grounding + reference-only hit filtered
PDF recipe query -> extract_pdf_recipe -> human review -> record_experiment
CIF submission -> pending_review -> approve -> predict_xrd_peaks
Freshness query -> search_online_literature (explicit online sources only)
```
