# Mat-AI Studio Feature Sample Report

- Date: 2026-12-30 UTC
- Service: `http://127.0.0.1:8090/studio`
- Isolated verification identity: `studio-verification-f4ef90d9d2`
- Raw evidence:
  - `DIRECT_TOOL_SAMPLES.json`
  - `INTERACTIVE_AND_FILE_SAMPLES.json`
  - `WORKBENCH_AND_LIVE_RECHECK.json`
  - `FEATURE_SAMPLE_RESULTS.json`

These samples exercise the local running service with isolated verification users. They are technical integration samples, not scientific-accuracy validation and not production approval. The existing Holdout, model weights, production configuration, and shared environment were not modified.

## Result summary

- 9/9 Studio entry points have at least one exercised sample.
- 37 recorded sample cases: 33 passed, 3 intentionally failed closed by the shared data registry, and 1 pre-fix failure retained for audit.
- The retained failure was fixed; two subsequent live rechecks passed.
- 8/8 live/read-only workbench checks passed.
- Full AGENT regression: 1513 passed.

## 1. 自由对话 / Chat

- Sample: `free_chat_v2` (`job_4a436568ecd64c14b90c`)
- Result: succeeded; `Qwen3-14B-Q4_K_M.gguf` answered a two-sentence XRD versus Raman question with two local literature citations.
- Trace: `trace_d8a37ff023994854993fe3cafc021608`; one model invocation, four chain nodes.
- Quality contract: `verified`, `answer_allowed=true`, `review_required=false`; this is an execution/evidence contract and is not a domain-expert correctness guarantee.

## 2. 研究工作台 / Research Workbench

- Aggregation API: `job_3381dcc0a35a4d98945d`; returned job, result, three artifacts, event/artifact/trace/review sections.
- `aggregation.complete=false` is expected for this sample because the batch result's bulk `items` payload is deliberately omitted/truncated with warning `result_summary_truncated`; no section was unavailable.
- Artifact download: HTTP 200, 1,219 bytes, SHA-256 verified.
- Trace query: `trace_d8a37ff023994854993fe3cafc021608`, one invocation and four chain nodes.
- Review queue read-only query: one existing item returned; no review state was changed.
- MCP registry: 7 servers and 44 tools; `/ready` reports chat, OCR, Plottracer, vision, and MCP capabilities ready.

## 3. MP 材料库 / Materials Project

- `mp_discovery`: Li-Fe-O, band gap 1.0-2.5 eV, e_hull <= 0.05; 413 matches, 5 returned; first result `mp-1177781` (`Li2VFe(P2O7)2`, 2.0322 eV).
- `mp_archive_formula`: exact `SiO2` lookup returned four polymorphs; profile `mp-7000` (5.678 eV, e_hull 0).
- `mp_compare`: `mp-1020122` (`MgS2O7`) and `mp-19017` (`LiFePO4`) resolved 2/2; band gaps 5.5211 and 3.9224 eV.
- Boundary: Materials Project values are computational database entries, not experimental measurements or synthesis guarantees.

## 4. 批量文件 / Batch files

- PDF extraction: one-page PDF parsed successfully, document ID `7e8c9ec89f425ab6`, one text section produced.
- Paper batch: one PDF, one succeeded, zero failed; three artifacts generated.
- The sample located one Figure in summary mode and intentionally did not run curve extraction (`analyzed_figures=0`, `curves=0`).
- A real defect was found in Tool Lab document search: `document_json` upload fields were not resolved by the worker. The worker now resolves `document_json` through the per-user upload root; the original failure is retained in the evidence and two live rechecks pass (`"Synthetic XRD curves"` hit, score 0.863).

## 5. 图谱分析 / Image analysis

- Chart type detection: identified the synthetic image as `line_chart`, route `chart`, no classification conflict.
- CV curve count: two curves, confidence 0.87, legend/color evidence reported.
- Vision model curve count: two curves (`{"total_lines_num": 2}`), 0.5352 s.
- Automatic batch analysis: technical pipeline completed with 0 succeeded, 1 degraded, 0 failed. The small 280px synthetic chart did not yield a reliable x-axis calibration, so the result correctly stayed in pixel/normalized space, reported `trend_only`, and created a review item (`rev_cf65d40c16534c2ccdc9`).
- Boundary: the degraded status is the quality contract working as designed, not a hidden success. CV and vision counts are model/heuristic outputs, not human Gold.

## 6. XRD 模拟 / XRD

- `xrd_predict`: alpha-quartz `SiO2` produced an ideal Cu K-alpha powder pattern with representative peaks at 20.88, 26.66, 36.58, and 39.50 degrees.
- `xrd_phase_match`: a NaCl peak set ranked rock-salt NaCl first with score 0.930608 and observed coverage 1.0; the result is explicitly labeled candidate-requires-confirmation.
- Boundary: ideal kinematical patterns and phase candidates are not experimental Rietveld refinement or final phase identification.

## 7. 文献检索 / Literature

- `search_literature` returned three results from the local static snapshot of 14,877 chunks.
- Retrieval mode was `hybrid_full`; BM25, Dense, and BGE Reranker were all loaded and executed; `degraded=false`.
- The response explicitly reports `freshness_verified=false` and local static-snapshot mode; it is not a live web search.

## 8. 曲线计算 / Curve calculator

Nine deterministic samples passed:

- summary/area: 401 points, x range 10-30, signed trapezoid area 129.578214;
- peak detection: peaks at 20.0 and 24.0;
- y-at-x: 15.000000001 at x=20;
- range maximum: argmax x=20.0;
- FWHM: 2.354639 at x=20.0;
- Raman D/G ratio: 0.785714286;
- EIS high-frequency intercept: 1.2;
- stacked baseline offset: 5.0;
- two-range peak ratio: 0.785714.

Boundary: these are deterministic calculations on generated test curves. Their `research_readiness` field still constrains scientific use; generic analysis does not automatically imply a validated material-specific conclusion.

## 9. 工具实验室 / Tool Lab

Passed deterministic/interface samples include:

- unit validation: `350 mAh/g` validated as `[current] * [time] / [mass]`, SI value 1,260,000;
- formula parsing: `Fe2O3`, molar mass 159.687 g/mol, Fe/O mass fractions 0.6994/0.3006;
- composition feasibility: `LiCoO2` feasible under SMACT screening (not a thermodynamic/synthesis guarantee);
- crystal build: fcc Cu, lattice constant 3.61 Å, 1 atom, cell length 2.553 Å;
- structure/contract analysis: `SiO2` composition and periodic-structure contract exercised;
- ELN read-only search: one `LiFePO4` record returned without mutation;
- recipe validation: valid, with source-span/source-document warnings preserved;
- DFT and MD interfaces: `interface_only`; no real DFT or MD calculation was claimed or run;
- uploaded PDF document search rechecks: path resolution and lexical hit both passed.

Three protected data-source tools (`query_materials_data`, `query_jarvis_material`, `query_starrydata2_curves`) failed closed with `materials data access blocked by the shared registry policy`. This is an intentional authorization boundary, not an unhandled service outage.

## Defect found and fixed during sampling

The Tool Lab `search_pdf_document` sample initially failed with `manifest_not_found` because the worker resolved `*_file`, `*_path`, `file`, and `manifest`, but not `document_json`. The fix adds `document_json` to the uploaded-field resolver in `agent/worker.py`, with a regression test in `agent/tests/test_worker_contracts.py`. The original failed sample was retained, and the two post-fix live calls succeeded.

## Remaining boundaries

- Scientific correctness is not established by these smoke/integration samples.
- Protected external data sources remain blocked by registry authorization policy.
- The automatic synthetic-chart sample remains degraded because axis calibration is unreliable at that image size.
- No real browser screenshot acceptance was possible in this environment.
- These results do not authorize production release, model promotion, service changes, or Holdout access.
