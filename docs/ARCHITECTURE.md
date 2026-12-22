# Architecture

Deployment status and the deferred Docker Compose target are recorded in
[`DEPLOYMENT_PLAN.md`](DEPLOYMENT_PLAN.md). Packaging intentionally starts only
after the Agent tool and data contracts stabilize.

## Roles

The system has three layers:

1. Agent orchestration: plans a request, selects a tool, and writes a grounded
   response.
2. MCP tools: deterministic document, curve, structure, property, and
   literature operations exposed over stdio.
3. Models and data: local Qwen models, MatCurvs-compatible extraction assets,
   and the MatCurvs/Open materials data store.

## Agent layer

`agent/core.py` implements a bounded JSON ReAct loop:

```text
question
  -> planner prompt
  -> tool selection JSON
  -> deterministic tool call
  -> evidence
  -> grounded answer with source labels
```

The default backend is the local llama-server OpenAI-compatible endpoint.
The architecture supports both native Ollama APIs and llama-server.

## MCP servers

The current registry is `deploy/mcp_registry.json`: **7 MCP servers / 41 tools**
(`materials-calc` 13, `materials-document` 10, `matcurvs` 6,
`materials-property` 3, `materials-eln` 4, `materials-structure` 3,
`materials-literature` 2). Materials Project is an internal provider under
`materials-property:8107`, not a separate server or port.

| Server | Responsibility |
| --- | --- |
| `materials-literature` | BM25 literature retrieval with source metadata |
| `materials-property` | Local property prediction, Materials Project lookup/screening and deterministic comparison |
| `materials-structure` | Formula and composition calculations |
| `materials-calc` | pymatgen, ASE, XRD, image, and simulation interfaces |
| `matcurvs` | Chart extraction wrapper and explicit degraded fallbacks |
| `materials-document` | PDF page retrieval, caption/figure binding, panel routing, curve workflow |
| `materials-eln` | SQLite experiment records, artifact hashes, search and approvals |

Each server is an independent process using the MCP stdio transport. They can
be used by Codex or another MCP-capable client.

## MatCurvs extraction

The intended extraction path remains:

```text
panel image
  -> axis and legend models
  -> foreground curves
  -> curve count
  -> curve separation
  -> pixel polylines
  -> axis calibration
  -> JSON and XLSX
```

Missing official checkpoints are handled through an explicitly labelled
alternative path. Alternative output must never be reported as official
MatCurvs accuracy.

The alternative fallback order is:

```text
official stage-3 hybrid with local foreground (quality-gated)
-> Plottracer
-> L1-trained foreground alternative + adaptive graph/KMeans separation
-> matcurvs_lite
-> OpenCV peak-only fallback
```

Compound PDF figures are routed through axis YOLO first; whitespace splitting
is used only when axis YOLO cannot find at least two plot regions.

`matcurvs.separation_mode` accepts `adaptive` (runtime default), `components`
or `kmeans`, allowing the graph tracer and the older KMeans path to be compared
or selected without code changes.

Current MatCurvs contracts use `SEMANTIC_VERSION = 42` and
`CALIBRATION_VERSION = 21` in cache keys. Curve output must expose
`coordinate_space`, `color_class`, role binding where applicable, and
`teleport_repair` when an OCR-label excursion was removed. A curve with no
numeric y axis remains `x_real_y_pixel`, never `real`; a degraded axis remains
`pixel` with an explicit review reason.

PDF parsing supports PyMuPDF as the default and Docling native as an optional
higher-structure fallback. Chart classification and curve counting are separate
Qwen-VL tasks: `classify_chart_panel` and `count_chart_curves`.
The panel pre-annotation bootstrap distinguishes all recognized chart panels
from the line-chart subset consumed by the curve runtime.

`materials-calc` exposes deterministic `validate_units`, `validate_charge` and
`validate_recipe_record` checks. They are constraint tools, not LLM judgment:
Pint handles dimensions and conversions, while pymatgen parses formulas and
checks explicitly supplied oxidation states.

Axis YOLO and official calibration code map extracted pixel coordinates to
real units. OCR runs in the isolated Plottracer environment through RapidOCR
(PP-OCR ONNX), so PaddlePaddle is not required in the training environment.
Curves carry one of three explicit coordinate states:

- `real`;
- `x_real_y_pixel`;
- `pixel`.

Material calculations requiring both physical axes reject incomplete states.

## Data boundaries

- `train/l1`: manual pixel polylines and calibration annotations.
- `train/l2`: screened real-coordinate panels and reasoning questions.
- `test`: project holdout with curve summaries and QA labels.
- `data/`: agent literature, papers, RAG index, and materials-property data.

The COD raw assets are audited in `COD_RAW_ASSET_AUDIT_20261220.md`.
`COD_xrd_patterns_1000.pt` is a normalized `[1000, 4500]` intensity matrix with
no embedded 2θ grid or step metadata and 9 all-zero rows; it must not be
described as calibrated XRD curves. `crystallography_dict.json` is JSONL of
44,580 Russian/English translation paragraphs, not a structured phase database.
Neither local file has a locally verified upstream license record.

The L1 leakage-clean list is evaluation-only. It must not be used for fitting,
hyperparameter selection, or pseudo-label generation.

