#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DIST="${ROOT}/dist/${STAMP}"
mkdir -p "${DIST}"

cd "${ROOT}"

archive_source() {
  local output="$1"
  shift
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
    -czf "${output}" "$@"
}

archive_source "${DIST}/material-agent-source.tar.gz" .
archive_source \
  "${DIST}/matcurvs-source.tar.gz" \
  -C /root/for_SICCAS/Mat-AI \
  matcurvs

if command -v docker >/dev/null 2>&1; then
  docker build \
    -f deploy/Dockerfile.api \
    -t material-agent-api:"${STAMP}" \
    .
  docker build \
    -f deploy/Dockerfile.agent \
    -t material-agent-live:"${STAMP}" \
    .
  docker save material-agent-api:"${STAMP}" \
    | gzip -1 > "${DIST}/material-agent-api-${STAMP}.tar.gz"
  docker save material-agent-live:"${STAMP}" \
    | zstd -3 -T0 > "${DIST}/material-agent-live-${STAMP}.tar.zst"
else
  printf '%s\n' \
    "Docker is not installed. Source archives were created; image export was skipped." \
    > "${DIST}/IMAGE_BUILD_SKIPPED.txt"
fi

sha256sum "${DIST}"/* > "${DIST}/SHA256SUMS"
printf 'Release bundle: %s\n' "${DIST}"
