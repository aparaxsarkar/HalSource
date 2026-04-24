#!/usr/bin/env bash
# setup_ilab.sh — one-shot setup for Rutgers iLab head node
# Run once after cloning: bash environment/setup_ilab.sh
set -euo pipefail

NETID="as5760"
SCRATCH="/freespace/local/${NETID}/noise-hallucination"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "==> Setting up noise-hallucination-study on iLab"
echo "    NETID:      ${NETID}"
echo "    SCRATCH:    ${SCRATCH}"
echo "    REPO_ROOT:  ${REPO_ROOT}"
echo ""

# ── 1. Load required modules ──────────────────────────────────────────────────
echo "==> Loading modules..."
# Verify available modules with: module avail cuda  /  module avail anaconda
module load anaconda3 2>/dev/null || module load anaconda 2>/dev/null || \
    echo "WARNING: anaconda module not found — assuming conda already in PATH"
module load cuda/12.1 2>/dev/null || \
    echo "WARNING: cuda/12.1 not found — check 'module avail cuda' and update this script"

# ── 2. Create conda environment ───────────────────────────────────────────────
echo "==> Creating conda environment 'noise-hallucination'..."
# iLab /tmp has a 2 GB per-user quota; redirect pip's build/tmp dirs to avoid EDQUOT
# when installing large CUDA wheels (nvidia-*, triton, etc.)
export TMPDIR="${FREESPACE_SCRATCH:-/freespace/local/${NETID}}/tmp"
mkdir -p "${TMPDIR}"
export PIP_CACHE_DIR="${FREESPACE_SCRATCH:-/freespace/local/${NETID}}/pip-cache"
mkdir -p "${PIP_CACHE_DIR}"

if conda env list | grep -q "^noise-hallucination "; then
    echo "    Environment already exists — updating..."
    conda env update -f "${REPO_ROOT}/environment/environment.yml" --prune
else
    conda env create -f "${REPO_ROOT}/environment/environment.yml"
fi

# ── 3. Create scratch directory tree ─────────────────────────────────────────
echo "==> Creating scratch directories at ${SCRATCH}..."
mkdir -p "${SCRATCH}"/{data/{pool,baseline,noise_injected,tokenized},checkpoints,logs,results,indices/{bm25,faiss},evidence,cache}

# ── 4. Export SCRATCH env var (append to ~/.bashrc if not already there) ─────
if ! grep -q "SCRATCH=" ~/.bashrc 2>/dev/null; then
    echo "" >> ~/.bashrc
    echo "# noise-hallucination-study scratch root" >> ~/.bashrc
    echo "export SCRATCH=\"${SCRATCH}\"" >> ~/.bashrc
    echo "    Added SCRATCH export to ~/.bashrc"
else
    echo "    SCRATCH already set in ~/.bashrc — skipping"
fi
export SCRATCH="${SCRATCH}"

# ── 5. Symlink scratch into repo for convenience ──────────────────────────────
SYMLINK="${REPO_ROOT}/scratch_link"
if [ ! -L "${SYMLINK}" ]; then
    ln -s "${SCRATCH}" "${SYMLINK}"
    echo "    Created symlink: ${SYMLINK} -> ${SCRATCH}"
fi

# ── 6. Pre-download model weights to scratch (must be done on head node) ─────
echo ""
echo "==> NOTE: Compute nodes have NO internet access."
echo "    You must pre-download model weights on the head node."
echo "    Run the following commands now (or they will fail on GPU nodes):"
echo ""
echo "    conda activate noise-hallucination"
echo ""
echo "    # GPT-NeoX tokenizer (used for training)"
echo "    python -c \"from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('EleutherAI/gpt-neox-20b', cache_dir='${SCRATCH}/cache')\""
echo ""
echo "    # DeBERTa-v3-large for NLI labeling"
echo "    python -c \"from transformers import AutoModel; AutoModel.from_pretrained('cross-encoder/nli-deberta-v3-large', cache_dir='${SCRATCH}/cache')\""
echo ""
echo "    # Sentence transformer for FAISS embedding"
echo "    python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5', cache_folder='${SCRATCH}/cache')\""
echo ""
echo "    # Llama-3.1 8B Instruct for claim extraction (requires HF token)"
echo "    # huggingface-cli login"
echo "    # python -c \"from transformers import AutoModelForCausalLM; AutoModelForCausalLM.from_pretrained('meta-llama/Llama-3.1-8B-Instruct', cache_dir='${SCRATCH}/cache')\""
echo ""

# ── 7. Done ───────────────────────────────────────────────────────────────────
echo "==> Setup complete."
echo "    Next steps:"
echo "      1. conda activate noise-hallucination"
echo "      2. Pre-download model weights (commands above)"
echo "      3. make download-pool  (submits SLURM job)"
echo "      4. make download-base"
echo "      5. make test           (local smoke test)"
