# Panel Pre-annotation, Synthetic Data, Entity Validation and ELN

This record separates implemented capabilities from design targets. It must not
be used to claim that the unpublished official MatCurvs checkpoints were
reproduced.

## Panel-box pre-annotation

Implemented tool:

```text
scripts/preannotate_subfigure_boxes.py
```

The input is the weak subfigure dataset built from PDF pages and axis-YOLO
candidates. Each candidate crop is sent to local Qwen3-VL-4B for semantic
classification. Accepted panels are written as YOLO labels; ambiguous,
low-confidence and non-chart candidates are retained in `preannotations.json`
for human review.

The default dataset includes every recognized scientific chart type and stores
`is_line_chart` as metadata. `--line-only` creates the smaller runtime subset
for curve extraction. This distinction matters because a subfigure detector
should learn all panels, while the current curve pipeline only consumes line
charts.

This is a semantic and routing correction. The VLM does not freely redraw the
box coordinates. Candidate coordinates still come from axis YOLO, Docling or
another detector; the VLM decides whether the crop is a valid chart panel.
Coordinate nudging remains a human drag operation or a later Grounding-DINO
stage, because unconstrained VLM coordinates are not reliable enough for label
production.

Verified smoke results:

```text
first 2 pages: 4 candidates
accepted: 3 (2 line charts + 1 scatter plot)
review: 1

first 5 pages, line-only original policy: 17 candidates
accepted line charts: 2
review: 15
```

The 20-page pilot output is:

```text
/root/autodl-tmp/matcurvs/datasets/subfigure_yolo_preannot_v2_20pages
```

The pilot produced 28 accepted boxes across 13 pages: 10 line charts and 18
scatter plots. Fifteen candidates were retained for review, including 12
unknown/non-chart crops and 3 low-confidence chart crops.

The long run must use the local llama virtual environment:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/preannotate_subfigure_boxes.py \
  --dataset /root/autodl-tmp/matcurvs/datasets/subfigure_yolo_weak_v1 \
  --output /root/autodl-tmp/matcurvs/datasets/subfigure_yolo_preannot_v2
```

## Synthetic data expansion

New sets generated on 2026-12-11:

| Set | Images | Curves | Points | Main purpose |
| --- | ---: | ---: | ---: | --- |
| `foreground_v2_2000` | 2,000 | 5,902 | 222,307 | clean foreground pretraining |
| `capture_simulation_v2_500` | 500 | 1,487 | 55,825 | hard capture/corruption robustness |
| `capture_simulation_v3_500` | 500 | 1,500 | 56,774 | trainable capture simulation with visible labels |

Combined with the previous sets, the current synthetic inventory is:

```text
4,100 images
12,092 curves
459,007 ordered points
```

All newly generated ordered-polyline points remain inside their saved image
bounds. The datasets include 1-6 curves, same-color and stacked tracks,
marker-only/mixed series, multiple line styles, grids, legends, font and DPI
variation. The capture-simulation set additionally applies perspective,
cropping, text/arrows over curves, partial opaque masking, grayscale, blur,
sensor noise and JPEG degradation.

These are programmatic simulations generated from 203 real L1 curve shapes.
They are not 40k independent real examples. Scaling the same 203 shapes to 40k
would increase disk volume much faster than information content.

`capture_simulation_v2_500` remains a hard/evaluation set. Its occluders can
hide curve pixels while the annotation still knows the hidden trajectory.
`capture_simulation_v3_500` fixes this bootstrap issue by recording simulation
operations and removing ordered points covered by opaque occlusion boxes. The
v3 audit found 148 occlusion boxes, zero out-of-bounds points and zero retained
points inside occlusion boxes. A separately predicted visibility mask remains
the better long-term representation for text/arrow and soft occlusion.

## Training readiness without official base weights

The data is now sufficient for an alternative fine-tuning pilot, but not for
claiming an official checkpoint reproduction.

Recommended sequence:

1. Initialize from the selected local L1 checkpoint.
2. Keep the MiT-B3 encoder frozen.
3. Train the pixel decoder, transformer decoder and mask heads on
   94 article-disjoint calibration panels plus 3,000 clean synthetic charts.
4. Select by article-disjoint validation LR0.5 and binary IoU.
5. Open the locked 90-panel hold only after the run is complete.

Command:

```bash
/root/autodl-tmp/local-llama/venv/bin/python \
  scripts/train_l1_foreground.py \
  --data-root /root/autodl-tmp/matcurvs/datasets/matcurvs/train/l1 \
  --output training_runs/l1_foreground_synth_v2 \
  --epochs 8 --batch-size 2 --image-size 640 --workers 8 \
  --real-repeats 8 \
  --synthetic-dir /root/autodl-tmp/matcurvs/synthetic/foreground_v1_1000 \
  --synthetic-dir /root/autodl-tmp/matcurvs/synthetic/foreground_v2_2000 \
  --lr 2e-5 --warmup-epochs 1 --min-epochs 4 --patience 3 \
  --init-checkpoint training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt
```

The repository's official-engine adapter is intentionally different. A smoke
run from ImageNet MiT-B3 initialization collapsed to `pred_fg_ratio=1.0`.
Without the unpublished upstream foreground/base checkpoint, that engine is
not a viable turnkey reproduction. The stable alternative trainer is the
usable path.

The first expanded-data run should be treated as a controlled experiment:

```text
E1: existing selected local checkpoint
E2: warm-start + clean synthetic v1/v2
E3: warm-start + clean synthetic + capture simulation with ignore masks
```

Do not promote a new checkpoint unless the fixed hold evaluation improves.

### Expanded clean-synthetic experiment result

The first warm-start experiment used 94 real train panels, 3,000 clean
synthetic images and 20 article-disjoint validation panels:

```text
output:
training_runs/l1_foreground_synth_v2

epochs: 4
best epoch: 3
validation binary IoU: 0.5084
validation precision/recall/F1: 0.5781 / 0.8083 / 0.6741
validation oracle-K LR0.5 (training evaluator): 0.3050
```

The candidate was then evaluated without opening the hold for selection:

| Metric on fixed data | Existing checkpoint | New synthetic checkpoint |
| --- | ---: | ---: |
| 20-val LR0.5, query head, spatial 0.5 | 31.5% | 3.0% |
| 20-val LR0.5, stored fused head, spatial 0.5 | - | 30.5% |
| 90-hold foreground + KMeans LR0.5 | 26.06% | 22.17% |
| 90-hold foreground + adaptive tracer LR0.5 | 30.74% | **34.26%** |
| Plottracer-first + adaptive fallback LR0.5 | **39.81%** | 39.35% |

The new checkpoint improves trajectory tracing when foreground is used alone,
but it does not improve the end-to-end Plottracer-first hybrid and is not
promoted. This is evidence that adding more union-mask examples has saturated:
the next gain must come from instance identity and trajectory supervision, not
simply more foreground images.

## Recipe and entity extraction

There is no single dedicated open model that reliably extracts every material,
precursor, amount, unit, temperature, atmosphere and relationship from an
arbitrary paper. The reliable design is a hybrid:

| Responsibility | Recommended tools |
| --- | --- |
| PDF layout, sections, tables, captions | Docling, GROBID, MinerU |
| Materials language representation | MatBERT, MaterialsBERT, SciBERT |
| Chemical entities, properties, relations | ChemDataExtractor plus material dictionaries |
| VLM fallback for charts/table semantics | Qwen3-VL / Qwen2.5-VL |
| Formula normalization and structure | pymatgen |
| Numeric/unit normalization | Pint plus explicit field schema |
| External material linking | Materials Project/OQMD/ICSD identifiers |

Recommended extraction contract:

```json
{
  "material": null,
  "precursors": [],
  "amounts": [],
  "solvent": null,
  "temperature_c": null,
  "duration_min": null,
  "atmosphere": null,
  "characterization": [],
  "source_document": null,
  "page": null,
  "source_span": null,
  "confidence": null
}
```

Every field must retain a source span. A Qwen extraction without a source span
is a hypothesis, not an ELN fact.

## Deterministic physical and unit validation

The `materials-calc` MCP server now exposes:

```text
validate_units
validate_charge
validate_recipe_record
```

Examples of what they check:

- capacity `350 mAh/g` has dimension charge/mass and converts to `350 Ah/kg`;
- temperature `25 degC` is dimensionally temperature and converts to `298.15 K`;
- a formula is parsed by pymatgen;
- explicit oxidation states sum to the requested total charge;
- component fractions sum to approximately one;
- temperature and duration are physically plausible and positive;
- warnings are emitted when document/page/span provenance is absent.

These are deterministic checks. They do not claim that a synthesis route is
thermodynamically feasible. More advanced validators can use spglib for
symmetry, Materials Project/OQMD for phase references, and domain-specific
rules for XRD, Raman, XPS, EIS and electrochemical curves.

## ELN

The ELN is a structured electronic lab notebook, not the LLM chat transcript.
It records what was planned, executed, measured, approved and produced.

Implemented MVP server:

```text
mcp_servers/eln.py
server name: materials-eln
database: data/eln/materials_agent.db
```

Current tables:

```text
projects
samples
experiments
measurements
approvals
```

Current tools:

```text
record_experiment
get_experiment
search_experiments
record_approval
```

Artifact paths are converted to resolved paths and SHA-256 hashes when the file
exists. This gives the evidence chain:

```text
sample -> experiment -> measurement -> artifact hash -> source citation
```

The SQLite MVP is suitable for the interview demonstration and local
single-user use. Production should migrate to PostgreSQL, store large
artifacts in MinIO/S3, add users and role-based approvals, migration scripts,
backup/retention policy, and immutable audit events.

A typical workflow is:

```text
paper or operator input
-> entity extraction with source spans
-> validate units/charge/recipe
-> human review of uncertain fields
-> create sample and experiment in the ELN
-> attach figure/curve/measurement artifacts and hashes
-> request approval for an experiment or expensive calculation
-> record decision and execution outcome
```

The new MCP registration is in `/root/.codex/config.toml`. The Codex
application must be restarted before the new `materials-eln` server becomes
available in an already-running Codex session.
