# Demo Samples

For the complete Chinese evaluation/demo guide (Studio entries, suggested prompts,
expected routes, reliability checks and pitfalls), see
[EVALUATION_DEMO_SAMPLES_CN.md](EVALUATION_DEMO_SAMPLES_CN.md).

Stable demo inputs are stored in:

```text
data/demo_samples/
```

| File | Type | Suggested prompt | Expected route |
| --- | --- | --- | --- |
| `01_micrograph.png` | micrograph | 分析这张显微图 | `detect_image_type -> analyze_image`; degraded without scale bar |
| `02_xrd_pattern.png` | axis-less curve | 边界/负样例 | do not use as the primary XRD success demo |
| `03_al2p_xps.jpg` | Al 2p XPS | 分析这个图，说明材料和坐标 | `extract_curves`, 3 curves, ok |
| `04_si2p_xps.jpg` | Si 2p XPS | 分析 Si 2p 图并导出坐标 | `extract_curves`, 2 curves, CSV/XLSX |
| `05_p06_wang_li_ion.pdf` | review PDF | 概述这篇 PDF，并提取 Figure 3 的曲线 | `process_paper`, 2 curves, partial |
| `06_li_s_bht_curves.pdf` | Li-S paper | 整篇扫描候选 Figure | PDF candidate scan |
| `07_vs4_raman.jpg` | Raman spectra | 分析这张 Raman 谱图 | Raman, 4 series, cm^-1 peaks |
| `08_calibrated_peak_curve.csv` | synthetic calibrated curve | 运行峰位/FWHM/峰比 | deterministic curve calculation |
| `09_raman_id_ig_demo.csv` | synthetic Raman curve | 计算 I_D/I_G | default height ratio ≈ 0.689 |
| `10_sno2_xrd.jpg` | three-curve XRD | 提取曲线、峰位和 d 间距 | XRD, x=10→80 degree, review OCR labels |
| `11_rietveld_template.jpg` | Rietveld graph template | 提取 Sim/Exp/Difference 与反射位置 | graph template only; no Rwp/phase quantification |

## Batch prompts

Multiple images:

```text
请逐个分析这些图，说明材料、谱型、坐标空间和可靠性，并分别导出数据。
```

Single PDF:

```text
整篇 PDF 批量分析所有带有数据的 Figure。
```

For a large PDF, first ask for candidate figures:

```text
提取上传 PDF 中的曲线，并列出可处理的 Figure。
```

Then select:

```text
提取 Figure 3 的曲线
```

## Limits

- Web multi-file batch supports at most 20 files.
- `agent.batch` timeout is 7200 seconds.
- Files are processed sequentially; the loaded Agent and vision model cache are
  reused across files in one batch.
- A failed file does not stop the remaining files. The final status is
  `partial` when some items fail.
