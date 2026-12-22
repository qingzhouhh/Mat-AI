#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DIST="${ROOT}/dist/${STAMP}"
mkdir -p "${DIST}"

pack_paths() {
  local name="$1"
  local paths_file="$2"
  local output="${DIST}/${name}-${STAMP}.tar.zst"
  tar \
    --ignore-failed-read \
    --warning=no-file-changed \
    -C / \
    --files-from "${paths_file}" \
    -I 'zstd -3 -T0' \
    -cf "${output}"
  printf '%s\n' "${output}"
}

archive_code() {
  local output="${DIST}/material-agent-code-${STAMP}.tar.gz"
  tar \
    --exclude='./data' \
    --exclude='./training_runs' \
    --exclude='./eval' \
    --exclude='./outputs' \
    --exclude='./blobs' \
    --exclude='./dist' \
    --exclude='./.pytest_cache' \
    --exclude='**/__pycache__' \
    --exclude='*.pyc' \
    --exclude='.git' \
    -C "${ROOT}" \
    -czf "${output}" .
  tar \
    --exclude='**/__pycache__' \
    --exclude='*.pyc' \
    -C /root/for_SICCAS/Mat-AI \
    -czf "${DIST}/matcurvs-code-${STAMP}.tar.gz" \
    matcurvs
}

case "${1:-all}" in
  code)
    archive_code
    ;;
  data-runtime)
    pack_paths data-runtime "${ROOT}/deploy/bundles/data-runtime.paths"
    ;;
  data-research)
    pack_paths data-research "${ROOT}/deploy/bundles/data-research.paths"
    ;;
  models-core)
    pack_paths models-core "${ROOT}/deploy/bundles/models-core.paths"
    ;;
  models-vlm-lite)
    pack_paths models-vlm-lite "${ROOT}/deploy/bundles/models-vlm-lite.paths"
    ;;
  all)
    archive_code
    pack_paths data-runtime "${ROOT}/deploy/bundles/data-runtime.paths"
    pack_paths models-core "${ROOT}/deploy/bundles/models-core.paths"
    ;;
  *)
    printf 'Usage: %s {code|data-runtime|data-research|models-core|models-vlm-lite|all}\n' "$0" >&2
    exit 2
    ;;
esac

sha256sum "${DIST}"/* > "${DIST}/SHA256SUMS"
ln -sfn "${STAMP}" "${ROOT}/dist/latest"
printf 'Bundle directory: %s\n' "${DIST}"
