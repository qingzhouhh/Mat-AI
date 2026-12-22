# Provenance

## Upstream MatCurvs

- Upstream repository: `https://github.com/yinliang420/matcurvs`
- Local checkout: `/root/for_SICCAS/Mat-AI/matcurvs`
- Inspected commit: `ee46694`
- Upstream license: MIT for code; dataset access and data license are separate.
- Official runtime scripts: `run_chart.py`, `run_document.py`,
  `predict_qwen25_counts.py`, and `judge_extraction.py`.

## Uploaded material-agent code

The following directories did not come from the official MatCurvs repository.
They were supplied as a separate ZIP bundle and are maintained here as the
project-specific agent layer:

- `agent/`
- `mcp_servers/`
- `scripts/`
- `ui/`
- `cloud/`
- `eval/`

These files originated from an earlier Windows project that used
`D:\Mat-AI` paths. The local configuration has been adapted for Linux and the
current MatCurvs checkout.

## Models and external tools

- `Qwen/Qwen2.5-VL-7B-Instruct`
- `Qwen/Qwen3-VL-4B-Instruct`
- `Qwen/Qwen3-Embedding-0.6B`
- `BAAI/bge-reranker-v2-m3`
- `rednote-hilab/dots.mocr-svg`
- `SMTG-Bham/plottracer`
- `RapidAI/RapidOCR` with PP-OCR ONNX models (already bundled in the Plottracer
  environment)
- `PaddlePaddle/PaddleOCR`
- `docling-project/docling`
- `pydantic/pydantic-ai`

Qwen weights and model files are stored on the AutoDL data disk and exposed
through project-level symlinks. Source archives are retained until the final
reproducibility package is assembled.

The embedding/reranker archive `/root/WSDownload.zip` had SHA-256
`bd36da5fb8782b1f929134597b685eade6075365407bc8450538a1a9651619d4`.
Extracted paths:

```text
/root/autodl-tmp/local-llama/models/Qwen3-Embedding-0.6B
/root/autodl-tmp/local-llama/models/BAAI-bge-reranker-v2-m3
```

Official-first chart processing uses PaddleOCR 3.8.0 from
`/root/autodl-tmp/mat-ai/envs/paddleocr`. RapidOCR/PP-OCR ONNX remains the
fallback when the isolated Paddle subprocess fails.

## Missing upstream artifacts

The following official MatCurvs artifacts are not publicly included in the
code repository:

- `mask2foremer_q12_d3_h256_best.pt`
- `subfigure_yolo11x_best.pt`

Their absence means the current alternative pipeline is not an official
MatCurvs reproduction. Any alternative result must be labelled separately.

## Research references not yet integrated

- `AlexeyKulaev/FTimg`: SegFormer-B2 chart parser with foreground, centerline,
  point and instance-ID labels. The repository exposed no license metadata when
  checked on 2026-12-11, so it is suitable only as an architecture reference
  until the license is clarified.
- `MaterialEyes/Plot2Spec`: Plot2Spectra, a published spectroscopy digitizer
  that uses optical-flow constraints to assign same-color line pixels to curve
  instances. The code is GPL-3.0 and its original environment targets PyTorch
  1.7 / mmdet 2.11; use it as an algorithmic reference or separately licensed
  baseline.
- `facebookresearch/sam2`: promptable segmentation for local repair. It should
  not be treated as an automatic curve-instance counter.

Name collision warning: the local `plottracer` CLI is
`SMTG-Bham/plottracer` (LGPL-3.0, Python), not the similarly named
`katalystnord/plottracer` Electron application (AGPL-3.0). All current project
integration uses the SMTG-Bham CLI.

