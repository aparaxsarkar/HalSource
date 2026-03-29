#!/usr/bin/env bash
# sync_configs.sh — archive a snapshot of configs/ to scratch for this run.
# Preserves the exact config state that produced a given experiment.
set -euo pipefail

SCRATCH="${SCRATCH:-/scratch/as5760/noise-hallucination}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo 'nogit')"
ARCHIVE_DIR="${SCRATCH}/config_snapshots/${TIMESTAMP}_${GIT_COMMIT}"

mkdir -p "${ARCHIVE_DIR}"
cp -r configs/ "${ARCHIVE_DIR}/configs"
cp -r manifests/ "${ARCHIVE_DIR}/manifests"

echo "Config snapshot saved to: ${ARCHIVE_DIR}"
