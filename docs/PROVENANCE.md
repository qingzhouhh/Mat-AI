# Provenance and Asset Boundaries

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

Model weights, private checkpoints, uploaded files, local literature indexes,
training data, evaluation caches, and runtime databases are not tracked in Git.
They are resolved from deployment-specific directories or environment
configuration and are checked by `scripts/verify_model_assets.py`.

The machine-readable asset list is
[`deploy/model_assets.manifest.json`](../deploy/model_assets.manifest.json).
Missing or mismatched assets must be reported as `degraded` or `unavailable`;
they must not trigger fabricated results.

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
