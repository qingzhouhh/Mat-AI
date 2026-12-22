# P1 Pipeline Upgrades

## Vector PDF direct extraction

For a vector-rendered figure containing one chart panel, the PDF box is passed
directly to Plottracer instead of tracing a rasterized PNG:

```text
PyMuPDF figure bbox
-> bottom-left PDF coordinates
-> Plottracer PDF/page/box
-> real + page-coordinate points
```

Compound vector figures still use the raster panel route because direct PDF
tracing can mix panel series.

Verified with a generated two-curve vector PDF:

```text
source = plottracer_vector_pdf
curves = 2
coordinate_space = real
first point = [10.0, 113.102]
```

## Calibration confidence

Every linear/log axis mapping now reports:

- numeric tick count;
- monotonic pixel positions;
- monotonic transformed tick values;
- normalized linearization residual;
- per-axis confidence;
- combined `calibration_confidence`.

The combined confidence is the minimum of x/y confidence for real coordinates.
For `x_real_y_pixel`, x confidence is discounted because physical y remains
unknown. Calibrated outputs below 0.60 enter the review queue.

## Adaptive grid removal

The plot-area fallback no longer always applies `--remove-grid`. It inspects
the interior crop for groups of long horizontal/vertical rules:

```text
at least 2 horizontal and 2 vertical groups
or at least 5 rules on one orientation
-> remove grid

otherwise
-> preserve the image
```

The decision and line counts are returned as `grid_removal` metadata.

Examples:

| Panel | Horizontal rules | Vertical rules | Decision |
| --- | ---: | ---: | --- |
| grid-like test panel | 5 | 3 | remove |
| clean two-curve panel | 0 | 0 | keep |

## Peak fitting

`analyze_curve_file` adds `task=fit_peaks` with:

```text
gaussian
lorentzian
pseudo_voigt
```

Each detected peak is fitted in a local window with a constant baseline and
returns center, amplitude, FWHM, area, Lorentzian fraction, R² and fit range.

Scherrer analysis now uses the fitted FWHM when `fwhm_deg` is not explicitly
provided and falls back to the previous half-height method only when fitting
fails. The output records `fwhm_source=explicit|fitted|half_height`.

Synthetic two-Gaussian smoke:

```text
true FWHM 2.3548 -> fitted 2.3546
true center 20.0 -> fitted 20.000008
fit R² 1.0
```

## API changes

New/updated surfaces:

```text
process_pdf_chart_workflow(..., prefer_vector_pdf=True, peak_model=...)
analyze_curve_file(..., task="fit_peaks", peak_model=..., max_peaks=...)
```
