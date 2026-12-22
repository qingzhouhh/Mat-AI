# Local Agent Testing and Tool Matrix

This document is the current local acceptance guide for the Mat-AI Agent.
It reflects the 2026-12-20 runtime with:

```text
LLM: Qwen3-14B-Q4_K_M.gguf through llama-server
RAG: BM25 + Qwen3-Embedding-0.6B + RRF + BGE reranker
MCP: 7 servers / 41 tools
Transport: in-process, MCP stdio or Streamable HTTP
UI updates: SSE, no job-status polling
```

## 1. Environment

```bash
cd /root/autodl-tmp/mat-ai/projects/material-agent
export PY=/root/autodl-tmp/local-llama/venv/bin/python
```

Start or restart:

```bash
bash scripts/local_stack.sh restart
bash scripts/local_stack.sh status
```

Readiness:

```bash
$PY scripts/verify_single_host_runtime.py
curl -s http://127.0.0.1:8090/ready | $PY -m json.tool
```

Expected:

```text
ready=true
7 MCP servers
41 typed tools
worker_cpu / worker_model / worker_vision / worker_gpu alive
shared literature/MatCurvs/OCR/Plottracer services ready
```

## 2. Agent CLI

One-shot question:

```bash
$PY scripts/demo_cli.py \
  --question "NaCl是什么" \
  --answer-mode auto \
  --json
```

Force deterministic mode:

```bash
$PY scripts/demo_cli.py \
  --question "NaCL的组成和价态" \
  --answer-mode deterministic \
  --show-trace
```

SMACT 成分可行性筛查（明确问电荷/价态，或化学式出现明显非中性时触发）：

```bash
$PY scripts/demo_cli.py \
  --question "LiFePO4 的组成电荷中性吗" \
  --answer-mode deterministic \
  --json \
  --show-trace

$PY scripts/demo_cli.py \
  --question "Li2O3是什么材料" \
  --answer-mode auto \
  --show-trace
```

预期：`LiFePO4` 返回 SMACT 规则筛查通过，并报告完整候选数 10、本次返回数
（默认最多 8）及保守 `pymatgen_sp` 来源；`Li2O3` 返回未找到电荷中性价态组合，
同时保留“不等于材料一定不存在”和“不代表热力学稳定/可合成”的边界说明。
小数计量比和掺杂组成同样受支持，例如
`LiMn0.5Fe0.375Mg0.125BO3 的电荷中性吗` 会完整送入 SMACT，不会被截成 `LiMn0`。
若显式指定 `oxidation_states_set=wiki`，结果会标记 `low_trust` 并强制
`review_required=true`；若仅在 `icsd24` 回退集合中找到候选，`feasible` 为
`null` 并保留回退来源。

Image:

```bash
$PY scripts/demo_cli.py \
  --question "分析这个Rietveld图" \
  --image data/uploads/web-chat-user/upload_f9de40fd365a47ba83c45c8e9c6a84c3.jpg \
  --answer-mode auto
```

Image plus on-demand RAG:

```bash
$PY scripts/demo_cli.py \
  --question "结合知识库解释差谱和Rwp" \
  --image data/uploads/web-chat-user/upload_f9de40fd365a47ba83c45c8e9c6a84c3.jpg \
  --answer-mode knowledge
```

PDF:

```bash
$PY scripts/demo_cli.py \
  --question "概述这篇PDF并提取图表曲线" \
  --pdf data/uploads/web-chat-user/upload_e03610721d7d4a06a855ef3e13703487.pdf
```

Interactive:

```bash
$PY scripts/demo_cli.py --answer-mode auto --show-trace
```

## 3. REST + SSE

Submit:

```bash
curl -sS http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: web-chat-user' \
  -d '{
    "message": "NaCl是什么",
    "answer_mode": "auto",
    "session_id": "local-test"
  }' | $PY -m json.tool
```

Stream:

```bash
curl -N \
  -H 'X-User-Id: web-chat-user' \
  'http://127.0.0.1:8090/v1/jobs/JOB_ID/events'
```

Expected event sequence:

```text
status
result
done
```

Cancel:

```bash
curl -sS -X POST \
  -H 'X-User-Id: web-chat-user' \
  http://127.0.0.1:8090/v1/jobs/JOB_ID/cancel
```

## 4. MCP calls

Stdio MCP demonstration:

```bash
$PY scripts/mcp_client_demo.py
```

Runtime tool registry:

```bash
curl -sS \
  -H 'X-User-Id: web-chat-user' \
  http://127.0.0.1:8090/v1/mcp/registry \
  | $PY -m json.tool
```

Generic Tool Lab execution:

```bash
curl -sS http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: web-chat-user' \
  -d '{
    "tool_name": "resolve_material",
    "arguments": {
      "query": "氯化钠",
      "max_candidates": 3
    },
    "session_id": "tool-test"
  }'
```

Then stream the returned job through `/v1/jobs/{job_id}/events`.

## 4.1 CIF 审核与配方/在线文献快速验收

CIF 上传先进入待审核，只有批准后才进入默认 XRD：

```bash
curl -sS -X POST \
  -H 'X-User-Id: local-user' \
  -F 'file=@LiCoO2.cif' \
  -F 'source=COD' \
  -F 'license=CC0-1.0' \
  http://127.0.0.1:8090/v1/cif/upload

curl -sS -H 'X-User-Id: local-user' \
  http://127.0.0.1:8090/v1/cif/library

curl -sS -X POST \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-admin' \
  -d '{"decision":"accept","notes":"已核对来源和许可"}' \
  http://127.0.0.1:8090/v1/cif/PHASE_ID/review
```

配方抽取（不会自动写 ELN）：

```bash
$PY scripts/demo_cli.py \
  --question "从实验部分抽取配方和工艺，不要直接写入ELN" \
  --pdf data/uploads/web-chat-user/upload_e03610721d7d4a06a855ef3e13703487.pdf \
  --answer-mode auto --show-trace
```

在线文献只在明确需要时调用：

```bash
curl -sS http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: local-user' \
  -d '{
    "tool_name": "search_online_literature",
    "arguments": {
      "query": "LiCoO2 high voltage cathode",
      "top_k": 3,
      "since_year": 2023
    }
  }'
```

详细契约见 `MATERIALS_ANALYSIS_CONTRACT.md`、`CIF_LIBRARY_AND_OFFLINE_SOURCES.md`、
`RECIPE_EXTRACTION_ELN.md` 和 `ONLINE_LITERATURE_SOURCES.md`。

## 4.2 实体校验、降级原因和并发验收

缺失实体必须返回空结果和明确原因，不能把语义近邻归因给查询对象：

```bash
curl -sS -X POST http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: p0-verify-a' \
  -d '{
    "tool_name": "search_literature",
    "arguments": {"query": "刘建军课题组做什么的", "top_k": 3}
  }'
```

验收字段：

```text
meta.retrieval_mode = hybrid_full 或 bm25_only（以实际资源为准）
meta.entity_grounding.action = entity_not_in_local_corpus
meta.entity_grounding.missing_entities = ["刘建军课题组"]
result.results = []
```

已知作者应被文档元数据 grounding，参考文献里的同名作者不能冒充当前论文作者：

```bash
curl -sS -X POST http://127.0.0.1:8090/v1/tools/run \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: p0-verify-b' \
  -d '{
    "tool_name": "search_literature",
    "arguments": {"query": "孙炳恒是做什么材料的", "top_k": 3}
  }'
```

预期命中 `a488...` 和 `9132...`，并过滤只出现在参考文献中的 `902...`。

交互 Chat 的直接结束验收（应为 `search_literature -> finish`，不含 `skip`）：

```bash
curl -sS -X POST http://127.0.0.1:8090/v1/chat \
  -H 'Content-Type: application/json' \
  -H 'X-User-Id: p0-chat-live-verify' \
  -d '{"message":"刘建军课题组做什么的","answer_mode":"auto"}'
```

文献入口无缓存压测：

```bash
$PY scripts/studio_entry_loadtest.py \
  --entry literature --levels 1,2 --cache-bust
```

报告自动写入 `data/reports/studio_entry_loadtest_<UTC>.json`，包含
`job_s / queue_s / run_s`、`tool_statuses`、`degradation_reasons`、
`entity_grounding` 和 `cache_flags`。

## 5. Automated smoke matrix

All tools have a documented smoke case:

```bash
$PY scripts/agent_smoke_matrix.py
```

Current quick result:

```text
registry_tools: 41
cases: 41
passed: 23
failed: 0
skipped: 18
```

Skipped tools are heavy or write operations. Run selected heavy tools:

Network tools (Materials Project) are skipped by default. In-process smoke
scripts need the runtime key exported; it is never printed:

```bash
set -a
source data/runtime/security.env
set +a

$PY scripts/agent_smoke_matrix.py \
  --include-network \
  --tools discover_materials compare_materials
```

```bash
$PY scripts/agent_smoke_matrix.py \
  --include-heavy \
  --tools extract_curves extract_curves_precision \
          count_chart_curves count_chart_curves_consensus \
          classify_chart_panel
```

Current result:

```text
passed: 5
failed: 0
```

Online literature uses the network and is intentionally skipped in the default
offline smoke run. Verify it explicitly (a partial provider failure is reported
as `degraded`, not `error`):

```bash
$PY scripts/agent_smoke_matrix.py --include-heavy \
  --tools search_online_literature \
  --output eval/local_agent_online_smoke.json
```

Run write tools only in a disposable environment:

```bash
$PY scripts/agent_smoke_matrix.py --include-writes \
  --tools record_experiment get_experiment record_approval
```

Reports:

```text
eval/local_agent_smoke_report.json
eval/local_agent_image_heavy_smoke.json
```

## 6. Tool matrix

### Literature, composition and properties

| Tool | Example input | Main output |
| --- | --- | --- |
| `search_literature` | `{"query":"NaCl 岩盐结构","top_k":2}` | ranked chunks, source, BM25/dense/rerank scores |
| `search_online_literature` | `{"query":"LiCoO2 high voltage 2024","top_k":5,"since_year":2022}` | explicit open-source results, per-provider status, DOI/title dedup |
| `predict_property` | `{"formula":"SiO2","target":"band_gap"}` | model value, unit, R², caveat |
| `parse_composition` | `{"formula":"NaCL"}` | canonical formula, fractions, molar mass |
| `resolve_material` | `{"query":"氯化钠"}` | aliases, composition, charge check, exact phase candidates |
| `analyze_structure` | `{"formula":"LiCoO2"}` | pymatgen composition and fractions |

### Validation, structure and simulation

| Tool | Example input | Main output |
| --- | --- | --- |
| `validate_units` | `{"value":1,"unit":"eV","expected_dimension":"energy"}` | dimensional validity |
| `validate_charge` | `{"formula":"NaCl","oxidation_states":{"Na":1,"Cl":-1}}` | total charge and neutrality |
| `validate_recipe_record` | `{"record":{...}}` | schema/physical-range errors and warnings |
| `build_crystal` | `{"structure":"fcc","element":"Cu","a":3.61}` | ASE cell, atoms, volume |
| `predict_xrd_peaks` | `{"formula":"NaCl","phase":"rock-salt","max_two_theta":80}` | crystal-cell-based Cu-Kα powder XRD; polymorphs require an explicit phase |
| `match_xrd_phases` | `{"observed_peaks":[31.69,45.45],"candidate_formula":"NaCl"}` | reviewed local CIF phase ranking, match margins, extension errors and review boundary |
| `dft_interface` | `{"formula":"LiFePO4","task":"band_structure"}` | task template; no real DFT |
| `md_interface` | `{"formula":"Cu","ensemble":"NVT","temperature_k":300}` | MD template; no long MD |

### Image and curve tools

| Tool | Example input | Main output |
| --- | --- | --- |
| `detect_image_type` | `{"image_path":"chart.jpg"}` | line chart / spectrum / micrograph |
| `analyze_image` | `{"image_path":"micrograph.jpg","mode":"particles"}` | contour/particle statistics |
| `analyze_xrd_image` | `{"image_path":"xrd.jpg","top_n":5}` | pixel-domain peaks |
| `extract_curves` | `{"image_path":"chart.jpg","curve_count":3}` | curves, coordinates, confidence, fallback |
| `extract_curves_precision` | `{"image_path":"chart.jpg","curve_count":3}` | precision-mode trajectories |
| `count_chart_curves` | `{"image_path":"chart.jpg","model":"qwen3-vl-4b"}` | VLM curve count |
| `count_chart_curves_consensus` | `{"image_path":"chart.jpg","selection_policy":"balanced"}` | primary/verifier consensus |
| `count_chart_curves_cv` | `{"image_path":"chart.jpg"}` | CV-only curve count |
| `classify_chart_panel` | `{"image_path":"panel.png"}` | chart type and confidence |
| `analyze_curve_file` | `{"curve_file":"curve.json","task":"summary"}` | deterministic numerical metrics |
| `analyze_curve_file` (XRD) | `{"curve_file":"xrd.json","task":"scherrer_size","wavelength_A":1.5406,"shape_factor_k":0.9,"instrument_fwhm_deg":0.08}` | size + FWHM + contract assumptions |
| `analyze_curve_file` (GCD) | `{"curve_file":"gcd.json","task":"gcd_metrics","current_a":0.001,"sample_mass_g":0.002,"time_unit":"h"}` | mAh/g; missing inputs return `insufficient_input` |

### PDF tools

| Tool | Example input | Main output |
| --- | --- | --- |
| `extract_pdf_document` | `{"pdf_path":"paper.pdf"}` | page text, images, document manifest |
| `extract_pdf_recipe` | `{"pdf_path":"paper.pdf","project_id":"proj","sample_id":"sample"}` | recipe draft + page evidence + ELN preview |
| `extract_pdf_document_mineru` | `{"pdf_path":"paper.pdf","pages":"1-2"}` | MinerU sidecar Markdown/images |
| `extract_pdf_document_docling` | `{"pdf_path":"paper.pdf","page_range":[1,2]}` | Docling layout output |
| `search_pdf_document` | `{"document_json":"document.json","query":"voltage"}` | BM25 page hits |
| `find_pdf_figures` | `{"pdf_path":"paper.pdf","render_dpi":120}` | caption-bound figure/panel metadata |
| `extract_pdf_figure_curves` | `{"pdf_path":"paper.pdf","figure_label":"3","curve_count":3}` | curve files for one figure |
| `process_pdf_chart_workflow` | `{"pdf_path":"paper.pdf","query":"Figure 3 voltage"}` | selected figure, curves, overlays, report, ZIP |
| `process_pdf_document_figures` | `{"pdf_path":"paper.pdf","max_figures":4}` | batch figures, curve files, stage progress |
| `process_paper` | `{"pdf_path":"paper.pdf","mode":"full","max_figures":4}` | 摘要、Figure 目录、曲线、配方草稿、`paper_bundle.zip` |

### ELN tools

| Tool | Example input | Main output |
| --- | --- | --- |
| `record_experiment` | `{"record":{"formula":"LiFePO4",...}}` | persisted experiment ID |
| `get_experiment` | `{"experiment_id":"exp_..."}` | experiment, measurements, approvals |
| `search_experiments` | `{"query":"LiFePO4","limit":3}` | matching records |
| `record_approval` | `{"experiment_id":"exp_...","action":"review","decision":"approved"}` | approval record |

## 7. Heavy PDF command

论文级统一入口：

```python
from mcp_servers.document_tool import process_paper

result = process_paper(
    "data/papers/P06_Wang2017_STAM_Li-ion结构性能关系.pdf",
    output_dir="/tmp/paper_check",
    mode="summary",
)
print(result["status"], result["bundle_file"])
```

旧接口批量 Figure 兼容调用（新任务优先使用 `process_paper`）：

```bash
$PY - <<'PY'
from mcp_servers.document_tool import process_pdf_document_figures
result = process_pdf_document_figures(
    "data/uploads/web-chat-user/upload_e03610721d7d4a06a855ef3e13703487.pdf",
    max_figures=4,
    max_workers=2,
    panel_workers=2,
    progress_file="/tmp/pdf_progress.json",
    output_dir="/tmp/pdf_test",
)
print(result["status"], result["figures_requested"])
PY
```

## 8. Regression tests

All tests:

```bash
$PY -m pytest -q
```

Agent tests:

```bash
$PY -m pytest -q agent/tests
```

Current result for the repository root: `755 passed, 5 warnings, 21 subtests passed`.
Current result for `agent/tests`: `624 passed, 4 warnings, 0 failed`.
仓库 `eval/` 下的独立评测脚本不属于 `agent/tests`；不要把旧的 662 汇总或
531/533/548/727/738 历史快照写成当前回归数。

GPU 完整性检查（任何 VLM 加载前必须执行）：

```bash
$PY scripts/check_gpu_memory_integrity.py --json
```

2026-12-22 冷重启后的完整证据链是：空载 256 MiB 探针 5/5 通过；加载
`llama-server` 与 GPU MCP、占用 `12832 MiB` 后首次探针即失败，
`mismatch_count=171`、`expected=0x00`、`observed=0x55`；停止全部 GPU 服务后，
单进程 16 GiB 隔离测试在第 1 轮、全局偏移 `12541366300` 字节（约 11.68 GiB）处
出现 `expected=0x00`、`observed=0x04`。这排除了 OOM、高温和多进程竞争，但尚未
完全区分显存硬件与驱动/CUDA 栈。当前节点已停止待迁移；单次空载探针通过不能视为
健康。完整命令与输出见
[GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md](GPU_MEMORY_INTEGRITY_AND_NODE_ACCEPTANCE_CN.md)。

Single-host reliability:

```bash
$PY scripts/verify_single_host_runtime.py
```

Current result: `status=ok`, 7 MCP servers / 41 tools, readiness and worker checks
pass, idempotency/retry/Max Try/cancellation/upload-constraint paths pass.

Real HTTP Test100 acceptance:

```bash
$PY scripts/evaluate_matcurvs_test100.py \
  --base-url http://127.0.0.1:8090 \
  --user-id matcurvs-qa-test100 \
  --reuse-uploads \
  --run-id test100_v97_20261220 \
  --output eval/matcurvs_test100_v97_20261220.json
```

Current result: `100/100` valid, `ok=66`, `degraded=34`, `errors=0`;
curve-count match `95/100`, family match `94/100`, real-x ready `98/100`,
trajectory cache hits `0`, total elapsed `602.576 s`, effective
`6.026 s/image` with 5 batches and up to 4 active jobs; single
`extract_curves` tool latency is median `0.737 s` / P90 `5.573 s`.

`--reuse-uploads` reuses existing immutably uploaded image copies only; it is
not a claim of strict cold caching across every layer. Test100 has no
pixel-trajectory GT, so LR/IoU is `not_applicable`; use Hold90 for pixel
trajectory and oracle-K measurements.

当前故障 GPU 上的重型 smoke（确定性路径 + VLM 安全门禁）：

```bash
$PY scripts/agent_smoke_matrix.py --include-heavy \
  --tools extract_curves extract_curves_precision \
          count_chart_curves count_chart_curves_consensus \
          classify_chart_panel
```

结果：5/5 按预期完成且无崩溃；`extract_curves=ok`，4 个依赖 Qwen-VL 的工具
在加载前以 `gpu_memory_integrity_failed` 安全降级为 `degraded`。完整 VLM
`status=ok` 只能在健康 GPU 上重新验收，当前主机不能宣称通过。

## 9. Interpretation

- `ok`: deterministic result usable.
- `degraded`: useful result with fallback or incomplete calibration.
- `needs_review`: result must be inspected before use.
- `partial`: some items succeeded.
- `error`: no usable result.
- `interface_only`/`not_trained`: capability boundary, not a computed result.

Do not treat `degraded` as exact physical data. Always inspect coordinate space,
confidence, caveat and review flag.
