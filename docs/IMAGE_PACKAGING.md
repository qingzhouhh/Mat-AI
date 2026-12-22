# Image and Source Packaging

## Decision

Preserve the project in three layers:

```text
application image
+ external model volume
+ replay/demo data bundle
```

Do not bake the 46 GB model directory and 38 GB workspace into one image.

## Images

### `material-agent-api`

CPU-only API image:

```text
base: python:3.11-slim
contents: Agent API, job/artifact contracts, config
use: replay demo, job API, external application API
```

Build:

```bash
docker build -f deploy/Dockerfile.api -t material-agent-api:local .
```

### `material-agent-live`

Full live runtime image:

```text
base: PyTorch CUDA runtime
contents: API, workers, MCP, MatCurvs patches, training/evaluation scripts
models: mounted read-only or downloaded separately
```

Build:

```bash
docker build -f deploy/Dockerfile.agent -t material-agent-live:local .
```

## Model volume

Required for live GPU inference:

```text
Qwen text/planner model
Qwen3-VL-4B or Qwen2.5-VL-7B
Axis YOLO
Legend YOLO
foreground checkpoint
instance/centerline checkpoint
PaddleOCR models
SAM2 optional
```

Mount models outside the image:

```text
/models
```

The container configuration should use environment/path overrides rather than
hard-coded host paths.

## Offline export

On a Docker-enabled machine:

```bash
./scripts/package_release.sh
```

It creates:

```text
dist/<timestamp>/material-agent-source.tar.gz
dist/<timestamp>/matcurvs-source.tar.gz
dist/<timestamp>/material-agent-api-<timestamp>.tar.gz
dist/<timestamp>/material-agent-live-<timestamp>.tar.zst
dist/<timestamp>/SHA256SUMS
```

Restore:

```bash
gzip -dc material-agent-api-<timestamp>.tar.gz | docker load
zstd -dc material-agent-live-<timestamp>.tar.zst | docker load
```

## Demo data bundle

For GPU-expiry-safe demonstration, export:

```text
original image/PDF or panel
extraction JSON/XLSX
candidate overlays
router result
coordinate calibration
QA and material calculation
metrics
```

The replay API should serve this bundle without importing PyTorch or loading a
model.

The web console is served by the same API image:

```text
http://<host>:8090/demo
http://<host>:8090/demo/tools
```

## Resource expectations

| Profile | GPU | RAM | Image/disk |
| --- | ---: | ---: | ---: |
| CPU replay | none | 4-8 GB | 2-4 GB |
| CPU live lite | none | 16-32 GB | 10-20 GB |
| GPU live lite | 24 GB | 32 GB | 25-35 GB |
| GPU quality with Qwen2.5-VL-7B + Qwen3-14B | 32-48 GB | 64 GB | 45-65 GB |

## Current host limitation

This host currently has no Docker executable. Source archives and image
definitions can be prepared here, but actual image build/export must run on a
Docker-capable machine.
