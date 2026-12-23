# Chart-Family Data Outputs

> 读者定位：本文件是图型分析结果的字段与边界参考，不是部署教程。部署与首次使用请先看
> [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md)；输入契约见
> [材料分析契约](MATERIALS_ANALYSIS_CONTRACT.md)。下文保留实现术语，便于核对 Tool 输出。

MatCurvs produces coordinates and peak candidates first. The deterministic
`ChartAnalyzer` then dispatches to the `agent/analyzers/` family modules and
returns a unified `family_analysis` contract. It does not generate the same
generic paragraph for every chart. Full input requirements, refusals and
limits are in [MATERIALS_ANALYSIS_CONTRACT.md](MATERIALS_ANALYSIS_CONTRACT.md).

| Family | Deterministic output | Explicit boundary |
| --- | --- | --- |
| XRD | 2θ positions, d-spacing, relative peak intensity, Miller-index OCR, sample curve labels, optional reviewed-local-CIF `match_xrd_phases`, reference-card notice | Extracted curve peak heights are not measured structure factors; phase ID requires reference matching and the local CIF library is small |
| Raman | Raman shift, detected D/G bands, relative ID/IG when both regions exist | Reports band maximum fallback when it is not a resolved fitted peak |
| XPS | binding energy, spin-orbit doublet assignment, observed splitting, candidate oxidation-state window, optional Gaussian/Lorentzian/pseudo-Voigt deconvolution | Peak height is not peak area; valence fractions need background, line shape, sensitivity factors and chemical constraints; pixel-y fits remain `degraded` |
| EIS | real-axis range, high-frequency impedance intercept, geometry summary, optional frequency-aligned Randles-CPE fit | Without a real frequency axis, circuit fitting is refused; a fitted circuit is a candidate model, not a unique mechanism |
| GCD | duration, voltage/potential range, explicit charge/discharge branch capacity and efficiency when current, mass, time unit and branches are given | Missing current/mass/unit or branch intervals return `insufficient_input`; total-curve integration is not reported as reversible capacity |
| CV | potential window, current and curve metrics | Reversibility claims require peak-pair fitting and scan-rate series |
| Cycling | capacity/retention metrics available from calibrated axes | Cross-sample comparison requires comparable active mass and test conditions |
| UV-Vis | wavelength range and detected absorption features | Bandgap claims require the appropriate Tauc transform and linear-fit validation |
| Micrograph | particle/edge statistics and optional Frangi fiber count, length/width, aspect ratio and orientation | Real grain/fiber size needs reliable pixel-to-length calibration; the fiber path is approximate image geometry |
| Generic | coordinate trace and peak statistics | No cross-family interpretation is added |

## XRD layout fallback

The analyzer now recognizes XRD when OCR misses a literal `2θ` label but the
image contains strong layout evidence:

- `JCPDS`, `ICDD`, `ICSD` or `PDF#` reference-card legend;
- at least two three-index Miller labels with an intensity axis;
- explicit `2θ` or `2 theta` axis text.

Miller labels such as `101`, `113`, `024` and `220` are stored as
`miller_labels`; they are not reported as numeric 2θ annotations.

Legend labels are bound by line color when possible. A JCPDS reference card
without an independently extracted blue curve remains a reference label and is
not forcibly assigned to a sample curve.

For XPS and other stacked spectra, OCR labels may be split across multiple
lines (for example `Delithiated` and `LIA`). Same-colour labels within a short
vertical distance are merged before curve binding, so `Delithiated LIA` remains
one series name instead of becoming an extra curve.

XPS stacked-curve labels are matched to traces by red/blue/green colour rather
than vertical position. A single `Al 2p` envelope is not given a spin-orbit
3:2 ratio note; that note is emitted only when a d-orbital doublet is actually
resolved. Descending binding-energy axes are written as their plotting
direction, such as `80→70 eV（从左到右递减）`.

For coloured XPS envelopes, generic tracing is followed by full-span colour
retracing. This prevents a two-curve Si 2p figure from losing one side of the
red curve and reporting only three peaks. Adjacent local maxima within 1.5 eV
on the same XPS envelope are merged into one broad candidate peak; resolved
spin-orbit doublets are much farther apart and remain separate.

For stacked XRD comparison figures with a JCPDS/PDF card, a family-specific
postprocessor now:

1. retains the longest valid dark sample trace;
2. removes axis-text trajectories and duplicate dark fragments;
3. restores missing red/green sample traces by colour;
4. leaves the JCPDS reference card outside the sample curve count;
5. uses a lower XRD peak-prominence threshold (0.08) so weak Bragg peaks are
   not silently dropped.

XRD text output lists candidate peaks in ascending 2θ rather than calling one
peak the “main peak” from an incomplete trace. Every XRD peak includes the
Cu-Kα d-spacing when the x axis is calibrated in degrees.

## Reliability semantics

Family-specific output is still conditional on extraction quality:

- calibrated x axis and complete curve increase reliability;
- OCR fallback or unresolved legend binding adds `review_required`;
- y-axis normalization and peak height remain separate from peak area;
- reversed XPS binding-energy axes are reported by direction, for example
  `80→70 eV（从左到右递减）`, instead of only showing a sorted 70–80 range;
- missing reference data prevents definitive phase or oxidation-state claims;
- degraded status is preserved in the tool envelope and artifacts.

Every curve-export operation also writes `curve_overlay.png`: the source image
with traced curves and yellow candidate-peak markers, plus a normalized
physical-axis preview below it. The PNG is registered as an artifact and is
shown inline by the Studio/chat artifact grid.

## Cross-family invariants and cache safety

Derived results can no longer silently diverge between the semantic,
peak-analysis and UI layers:

- a curve-name lookup always uses `curve_index`, never display order;
- before export, `_apply_analysis_contract` corrects mismatched series names,
  removes peaks outside the calibrated x range, sorts peaks and detects
  duplicate/unresolved series;
- a failed contract marks `review_required`;
- `matcurvs_tool.py` source fingerprint is part of both semantic and trajectory
  cache keys, so algorithm changes invalidate stale derived caches;
- on a trajectory-cache hit, semantic binding, peak analysis, the analysis
  contract and overlay are recalculated with the current code.
