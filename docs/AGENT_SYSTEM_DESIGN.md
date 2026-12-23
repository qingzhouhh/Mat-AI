# Materials AI Agent System Design

> 读者定位：本文件保留早期设计思路和能力路线图，是设计背景，不是当前部署或使用手册。
> 当前运行边界以 [系统架构](ARCHITECTURE.md) 为准，部署步骤以
> [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md) 为准，工具清单以
> [`deploy/mcp_registry.json`](../deploy/mcp_registry.json) 为准。

> Status: architecture rationale and capability map. For the current runtime
> boundaries see [`ARCHITECTURE.md`](ARCHITECTURE.md), and for the authoritative
> tool list see [`deploy/mcp_registry.json`](../deploy/mcp_registry.json).

## Principle

A materials Agent must operate as a closed loop:

```text
perceive -> reason -> act -> remember -> collaborate
```

It must be able to read, retrieve, calculate, verify and record. The Agent should
not ask an LLM to guess values that a deterministic tool can calculate.

## Layer 1: perception

### Chart-to-data

Current tools:

- `find_pdf_figures`;
- `classify_chart_panel`;
- `count_chart_curves`;
- `extract_curves`;
- `process_pdf_chart_workflow`.

Outputs retain page, caption, panel, calibration, extraction source,
confidence/caveat and human-review status.

### PDF and entity extraction

Current parsers:

- PyMuPDF default;
- Docling native optional.

Docling native can provide page text, picture boxes, embedded images and page
provenance when its optional layout assets are installed. Missing assets must
degrade to the available parser output rather than inventing structure.

Materials Project lookup, discovery and comparison are implemented through the
`materials-property` MCP service and keep their query source in the result.
OQMD and ICSD entity linking are not integrated.

### Multimodal routing

The Agent has chart classification and curve extraction. General SEM/TEM,
phase diagram and crystal-structure understanding should route to dedicated
tools; they should not be treated as curve-extraction inputs.

## Panel-box pre-correction

Manual correction of every panel is expensive. Use this review economy:

```text
axis YOLO / Docling / caption candidates
-> Qwen3-VL panel classification and ranking
-> accept high-confidence line panels
-> send only absent/ambiguous/overlapping boxes to human review
```

For demonstration, Qwen3-VL-4B is preferred because it fits together with the
Qwen3-14B planner. Qwen2.5-VL-7B remains the quality-first offline counter.

The current `extract_pdf_figure_curves` accepts `classifier_model`, so VLM
classification can be enabled without changing the pipeline.

## Layer 2: reasoning

Current deterministic validators:

- charge balance;
- chemical formula validity;
- unit and range validation;
- XRD peak/angle range checks;
- EIS non-negative real impedance where applicable;
- Raman/XRD curve existence and coordinate calibration;
- uncertainty and provenance presence.

A materials knowledge graph and broad thermodynamics reasoning layer are useful
later, but not prerequisites for the first working Agent.

## Layer 3: action

Tool interfaces should remain explicit:

```text
DFT/MD interface -> generate validated job specification
experiment interface -> generate protocol requiring approval
database interface -> query/read/write with provenance
```

Real experiment execution and expensive HPC submission must stop at a
human-in-the-loop approval gate.

## Layer 4: memory

The minimum viable memory is a structured Electronic Lab Notebook:

```text
project_id
sample_id
batch_id
material/formula
process conditions
characterization evidence
analysis outputs
failure reasons
artifact paths and hashes
operator/approval records
```

Semantic retrieval can sit on this structure later. Chat history alone is not a
research record.

## Layer 5: collaboration

Start with one orchestrator and specialized tools. Add multiple Agents only when
the task graph and shared memory are stable.

Required human approvals:

- new physical experiments;
- expensive compute jobs;
- destructive DB writes;
- acceptance of low-confidence extraction.

## Mapping to official MatCurvs tiers

### L0 responsibilities in the Agent

```text
PDF/page -> figure/panel routing -> chart type/taxonomy classification
```

Implemented through document parsing, axis-YOLO/panel routing and local Qwen
chart classification.

### L1 responsibilities

```text
manual polyline -> offline training/evaluation -> quality reference
```

L1 is not a runtime database. The 90-panel hold remains evaluation-only.

### L2 responsibilities

```text
MatDeplot extraction -> QA/calculation -> gated pseudo-label source
```

The Agent embeds the extraction and calculation workflow. L2 files can later
provide gated pseudo-labels.

## MatDeplot in the Agent

MatDeplot is the model/tool library for axis/legend detection, foreground
segmentation, curve counting, separation, calibration and export. The Agent is
the higher-level orchestrator that selects backends, checks quality, retries,
calculates material properties and records evidence.

## Current reference workflows

The supported reference workflows cover four scenarios:

1. Submit a paper, locate Figure N, extract multiple curves and export
   JSON/CSV/XLSX.
2. Perform a material calculation such as Raman ID/IG, XRD Scherrer size or EIS
   intercept, with unit/calibration checks.
3. Ask a project-history question answered from the ELN and literature index,
   not from model memory.
4. Propose a next experiment or calculation, require approval, and record the
   approved result.

## Implemented capabilities and remaining roadmap

Implemented:

- Materials Project lookup, discovery and deterministic comparison through the
  `materials-property` MCP service;
- structured recipe extraction as a page-cited draft that requires human review;
- SQLite ELN records, search, review and human approval;
- batch paper endpoints and persistent asynchronous Worker jobs;
- DFT/MD task-specification interfaces that stop before execution.

Not yet implemented:

- OQMD and ICSD entity linking;
- learned process-property extraction beyond reviewable draft extraction;
- cross-session semantic memory built on top of ELN records;
- real experiment/HPC execution connectors with approval gates;
- Bayesian optimization for next-experiment selection;
- full specialist SEM/TEM and crystal-structure workflows;
- multi-Agent separation after task and memory contracts stabilize.

## Synthetic-data strategy

The official selected foreground experiment is named `v11_raw40k`; exact
composition of the private 40k corpus is not released. Our current Matplotlib
generator is not merely ordinary image augmentation: it programmatically
renders new charts from real L1 polyline shapes. It is still not a physical
scan simulator.

Next synthetic version should add:

- crop and missing-axis labels;
- arrows/text/annotations over curves;
- opaque occluders and overlapping curves;
- perspective, rotation, blur and scan artifacts;
- multi-panel crops and partial legends;
- marker-only and same-color tracks;
- visible-mask updates after occlusion.

Do not scale to 40k until source-shape diversity, simulation fidelity and real
repeats are balanced. Repeating 203 source curves 40k times would increase
volume without equivalent information.
