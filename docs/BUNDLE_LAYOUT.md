# Code, Data and Model Bundles

The project is packaged into independent layers:

```text
code bundle
runtime data bundle
research data bundle
core model bundle
Qwen VLM model bundle
container image (optional)
```

## Commands

```bash
./scripts/package_bundles.sh code
./scripts/package_bundles.sh data-runtime
./scripts/package_bundles.sh data-research
./scripts/package_bundles.sh models-core
./scripts/package_bundles.sh models-vlm-lite
./scripts/package_bundles.sh all
```

`all` creates code, runtime data and core models. Large research data and Qwen
models are explicit opt-in.

## Code bundle

Contains:

```text
Agent, API, MCP, MatCurvs patches, scripts, docs, deploy files
```

Excludes:

```text
data, training_runs, eval, outputs, blobs, dist, model weights
```

Restore:

```bash
mkdir -p /root/autodl-tmp/mat-ai/projects
tar -xzf material-agent-code-<stamp>.tar.gz \
  -C /root/autodl-tmp/mat-ai/projects/material-agent
tar -xzf matcurvs-code-<stamp>.tar.gz \
  -C /root/for_SICCAS/Mat-AI
```

## Runtime data bundle

Contains:

```text
literature index and semantic index
property datasets
reasoning sets
literature/documents/papers
parser benchmark data
```

Restore to `/`. Archive paths preserve the absolute workspace layout.

## Research data bundle

Contains:

```text
L1/L2 derived manifests
pseudo labels
synthetic charts
paper batches
teacher labels
annotation queues
artifact blobs
```

This bundle is large and is not needed for a normal web demo.

## Core model bundle

Contains:

```text
Axis YOLO
Legend YOLO
SAM2 Tiny
PaddleOCR cached models
production foreground checkpoint
instance/centerline checkpoint
router policy and manifest
```

Restore to `/`. This is the minimum custom-model package for MatCurvs live
demo.

## Qwen VLM lite bundle

Contains:

```text
Qwen3-VL-4B-Instruct
Qwen3-4B GGUF planner
Qwen3 embedding model
BGE reranker
```

This is optional for CPU replay. It is suitable for a 24 GB GPU live demo when
Qwen2.5-VL-7B and Qwen3-14B are not loaded simultaneously.

## Verification

Each bundle directory contains:

```text
SHA256SUMS
```

Verify before restore:

```bash
cd dist/latest
sha256sum -c SHA256SUMS
```

## Security

Do not include:

```text
.env
API keys
data/uploads user files
data/jobs databases
ELN user data
```

The runtime `data` archive intentionally excludes uploads, jobs and ELN state.
