#!/usr/bin/env bash
# setup_scratch.sh — create the $SCRATCH directory tree
# Safe to run multiple times (idempotent).
set -euo pipefail

SCRATCH="${SCRATCH:-/scratch/as5760/noise-hallucination}"

echo "==> Creating scratch directory tree at ${SCRATCH}"

mkdir -p "${SCRATCH}"/{
data/{pool/{raw,tokenized},baseline/{raw,tokenized},noise_injected},
checkpoints,
logs,
results,
indices/{bm25,faiss},
evidence,
cache,
manifests/noise_injected
}

echo "==> Done. Tree:"
find "${SCRATCH}" -maxdepth 3 -type d | sort
