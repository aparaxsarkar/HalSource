#!/usr/bin/env bash
# download_dclm_pool.sh — download DCLM-Pool shards to scratch
# Run on head node (has internet). Do NOT submit to GPU compute nodes.
# Usage: bash data/download/download_dclm_pool.sh [--n-shards N]
set -euo pipefail

# Download jobs need internet — override the offline flags set by slurm_header.sh
unset HF_DATASETS_OFFLINE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

SCRATCH="${SCRATCH:-/common/users/as5760/scratch/noise-hallucination}"
OUTPUT_DIR="${SCRATCH}/data/pool/raw"
MANIFEST="manifests/dclm_pool_shards.tsv"
N_SHARDS=50       # number of shards to download (~1-2GB each compressed)
                  # 50 shards ≈ 100GB compressed ≈ 10-15B tokens

while [[ $# -gt 0 ]]; do
    case "$1" in
        --n-shards) N_SHARDS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

mkdir -p "${OUTPUT_DIR}"
echo "==> Downloading ${N_SHARDS} DCLM-Pool shards to ${OUTPUT_DIR}"
echo "    This may take several hours. Consider running in a tmux session."

# Activate conda env
conda activate noise-hallucination 2>/dev/null || true

python - <<PYEOF
import os, sys, hashlib, json
from datasets import load_dataset
from huggingface_hub import snapshot_download
from tqdm import tqdm

output_dir = "${OUTPUT_DIR}"
n_shards = ${N_SHARDS}

print(f"Streaming DCLM-Pool from HuggingFace datasets...")
# mlfoundations/dclm-pool is not publicly available; use dclm-baseline-1.0
# as the pool source (unshuffled, treated as the raw/unfiltered condition).
# Each shard is one parquet/jsonl.zst file
ds = load_dataset(
    "mlfoundations/dclm-baseline-1.0",
    split="train",
    streaming=True,
    trust_remote_code=True,
)

shard_size = 200_000  # documents per shard file
shard_idx = 0
docs_in_shard = 0
current_shard_path = None
current_shard_file = None

manifest_rows = []

for doc in tqdm(ds, desc="Downloading"):
    if docs_in_shard == 0:
        if current_shard_file:
            current_shard_file.close()
            # compute md5
            md5 = hashlib.md5(open(current_shard_path, 'rb').read()).hexdigest()
            size = os.path.getsize(current_shard_path)
            manifest_rows[-1].update({"md5": md5, "byte_size_compressed": size})

        if shard_idx >= n_shards:
            break

        current_shard_path = os.path.join(output_dir, f"pool_shard_{shard_idx:05d}.jsonl")
        current_shard_file = open(current_shard_path, 'w')
        manifest_rows.append({"shard_id": shard_idx, "filename": f"pool_shard_{shard_idx:05d}.jsonl"})
        shard_idx += 1

    current_shard_file.write(json.dumps({"text": doc["text"]}) + "\n")
    docs_in_shard += 1
    if docs_in_shard >= shard_size:
        docs_in_shard = 0

if current_shard_file and not current_shard_file.closed:
    current_shard_file.close()

print(f"\nDownloaded {shard_idx} shards to {output_dir}")
print("Run data/download/verify_checksums.py to validate.")
PYEOF

echo "==> Done. Next: bash data/download/verify_checksums.py --corpus pool"
echo "    Then:    bash data/download/match_subsets.py to build matched manifest"
