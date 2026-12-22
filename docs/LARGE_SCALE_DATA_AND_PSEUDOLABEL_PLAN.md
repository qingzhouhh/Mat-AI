# Large-Scale Synthetic and Pseudo-Label Plan

## Can Mn be used for model training?

Mn is useful, but not as direct pixel-level supervision. It contains papers,
supplements and figures without per-curve ordered GT for most panels.

Use it as a source of:

- real panel appearance;
- chart-family/taxonomy distribution;
- weak curve-count labels;
- pseudo trajectories after extraction and QA;
- hard negatives for panel/document routing;
- real image anomaly controls.

Do not train the foreground or instance model directly on unreviewed Mn output.

## Recommended data tiers

| Tier | Source | Use |
| --- | --- | --- |
| A | L1 manual polylines | supervised real training/evaluation |
| B | Official/Plottracer trajectories passing K, calibration and continuity gates | pseudo-label training |
| C | Count/classification correct but partial trajectory | foreground/centerline only |
| D | Qwen/VLM or parser failure | routing, review and negative examples |

Every pseudo label retains paper hash, page, figure, panel, K source, extraction
engine, calibration state and quality score. Splits must be by paper hash.

## LLM and VLM pre-labeling

Large models are suitable for pre-labeling, but not for inventing pixel truth:

```text
Docling/PyMuPDF
-> panel routing
-> Qwen3-VL chart classification
-> Qwen2.5/3-VL curve count
-> official/Plottracer pixel extraction
-> Qwen judge for K/axis/legend consistency
-> deterministic continuity and calibration gates
-> A/B/C labels
```

Qwen should select, count and audit. Pixel coordinates must still come from a
segmentation/tracing model or deterministic parser.

## 100k / 50k feasibility

Measured current generator size and speed imply:

| Dataset | Images | Approx. disk | Approx. generation |
| --- | ---: | ---: | ---: |
| exact clean synthetic | 100,000 | 5.7 GB | 5-7 hours |
| capture/hard simulation | 50,000 | 2.8 GB | 2-3 hours |

The disk budget is feasible, but the current generator draws from only 203 L1
curve shapes. Generating 100k immediately would mostly repeat the same source
geometry.

Required prerequisite:

1. extract high-quality Mn panel trajectories;
2. grow source shapes from 203 to at least 2,000-5,000;
3. generate a 5k-10k pilot;
4. validate real-domain gains;
5. only then scale to 50k/100k.

## Recommended final mixture

```text
real L1 and manually reviewed panels:      5k-10k effective real repeats
exact synthetic clean:                    50k
capture/hard simulation:                  50k
hard negatives / routing anomalies:       5k-10k
```

The mixture must keep a real-data floor. More synthetic copies cannot replace
independent source trajectories.

## Verified Mn pseudo-label smoke

One Mn paper (`Mn4+ CEJ.pdf`, Figure 1) was processed through:

```text
PyMuPDF
-> caption binding
-> panel routing
-> Qwen3-VL chart classification
-> Qwen3-VL curve count
-> official-first/Plottracer fallback
-> JSON/CSV/XLSX
-> degraded review gate
```

Qwen classified both panels as line charts at confidence 0.95 and 0.90.
One panel was counted as K=5 but Plottracer recovered one trajectory; another
was counted as K=1 and recovered one. Both were correctly marked degraded and
sent to review rather than admitted as A-grade labels.

Output:

```text
data/documents/mn_pseudo_smoke/
```

This confirms that LLM/VLM pre-labeling is useful, but count confidence alone
is not sufficient for pixel-label admission.

## Mn pseudo-label pilot and training result

Five selected Mn PDFs produced ten routed panels:

```text
A_union: 6
B: 3
C: 1
```

The A_union labels passed point-count, span, continuity and ink gates. A
two-epoch low-learning-rate foreground warm-start used:

```text
6 A_union panels x 4 repeats
+ 1,000 exact synthetic charts
+ L1 real repeats
```

Validation:

```text
epoch 1 LR0.5: 30.5%
epoch 2 LR0.5: 28.0%
```

This is below the existing local foreground validation result around 32%.
The checkpoint was not promoted and the hold was not opened. Six panels are
far too few; they add domain examples but not enough independent instance
structure.
