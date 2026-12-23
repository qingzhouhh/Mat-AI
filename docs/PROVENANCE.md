# Provenance and Asset Boundaries

> 读者定位：本文件说明代码、依赖、模型、用户文件和结果的来源及发布边界。部署与模型目录
> 准备见 [操作指南](OPERATIONS_AND_HARNESS_GUIDE_CN.md) 和
> [模型资产说明](MODEL_ASSETS_AND_RELEASE_CN.md)。

Mat-AI combines project-specific Agent code with external scientific libraries,
public model weights, and optional local datasets. The public Git repository
contains source code, configuration templates, tests, deployment skeletons, and
public documentation only.

## Code provenance

- The upstream chart digitisation project is pinned in deployment notes and
  adapted through `matcurvs_patch/`.
- The Agent, API, MCP servers, web UI, and deployment scripts are part of this
  repository.
- Project-specific fixes to upstream MatCurvs are recorded as patch files under
  `matcurvs_patch/upstream/`.

## External libraries and tools

Runtime capabilities rely on separately installed open-source components,
including PaddleOCR, RapidOCR, Plottracer, PyMuPDF, Docling, pymatgen, ASE,
PyTorch, Transformers, FastAPI, and the MCP SDK. Each dependency keeps its own
license; see `THIRD_PARTY_NOTICES.md` and the package metadata for details.

## Models and local data

Model weights, private checkpoints, user-supplied files, local literature indexes,
training data, evaluation caches, and runtime databases are not tracked in Git.
They are resolved from deployment-specific directories or environment
configuration and are checked by `scripts/verify_model_assets.py`. Public
upstream models are downloaded from the fixed commit revisions recorded in the
manifest, while project-trained assets, the band-gap model, and Axis/Legend
weights with `UNVERIFIED` redistribution terms are packed into
`bundle/Mat-AI-model-assets-v2.tar.gz` and served from a private versioned model
repository until redistribution terms are confirmed. `scripts/download_model_assets.py`
downloads the bundle once, verifies `SHA256SUMS`, safely extracts regular files,
checks every manifest member and then installs it. `scripts/upload_model_assets.py`
validates only manifest-approved private release assets, builds the deterministic archive,
writes a model card and checksum manifest, creates a private repository commit, and
keeps that repository private unless license and provenance review has completed.
Public Qwen/BGE models are not duplicated in the project bundle. Axis/Legend may be
delivered only through the private bundle while their redistribution terms remain
`UNVERIFIED`.

The machine-readable asset list is
[`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json).
Missing or mismatched assets must be reported as `degraded` or `unavailable`;
they must not trigger fabricated results.

The public `examples/sample_data/` directory contains only two project smoke-test
images and two synthetic calibrated curves. Third-party papers, user files, and
restricted benchmark images stay outside Git; the sample checksums are recorded
in `examples/sample_data/SHA256SUMS`.

## Output provenance

Every analysis result should retain:

- source tool and input file;
- coordinate space and axis-calibration status;
- units, formulas, assumptions, and rejection conditions;
- confidence or rule-quality score, plus its non-probabilistic meaning;
- degradation reasons, review requirements, and artifact hashes.

Project source is licensed under Apache-2.0. Third-party code, datasets,
pre-trained weights, and publication figures retain their own licenses and
redistribution terms.
