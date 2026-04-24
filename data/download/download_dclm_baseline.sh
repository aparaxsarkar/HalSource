#!/usr/bin/env bash
# download_dclm_baseline.sh — download DCLM-Baseline-1.0 shards to scratch
# Run on head node (has internet). Do NOT submit to GPU compute nodes.
set -euo pipefail

# Download jobs need internet — override the offline flags set by slurm_header.sh
unset HF_DATASETS_OFFLINE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE

SCRATCH="${SCRATCH:-/common/users/as5760/scratch/noise-hallucination}"
OUTPUT_DIR="${SCRATCH}/data/baseline/raw"
N_SHARDS=50

while [[ $# -gt 0 ]]; do
    case "$1" in
        --n-shards) N_SHARDS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

mkdir -p "${OUTPUT_DIR}"
echo "==> Downloading ${N_SHARDS} DCLM-Baseline shards to ${OUTPUT_DIR}"

conda activate noise-hallucination 2>/dev/null || true

python - <<PYEOF
import os, hashlib, json
from datasets import load_dataset
from tqdm import tqdm

output_dir = "${OUTPUT_DIR}"
n_shards = ${N_SHARDS}

print("Streaming DCLM-Baseline-1.0 from HuggingFace datasets...")
ds = load_dataset(
    "mlfoundations/dclm-baseline-1.0",
    split="train",
    streaming=True,
    trust_remote_code=True,
)

shard_size = 200_000
shard_idx = 0
docs_in_shard = 0
current_shard_file = None
current_shard_path = None

for doc in tqdm(ds, desc="Downloading"):
    if docs_in_shard == 0:
        if current_shard_file:
            current_shard_file.close()
        if shard_idx >= n_shards:
            break
        current_shard_path = os.path.join(output_dir, f"baseline_shard_{shard_idx:05d}.jsonl")
        current_shard_file = open(current_shard_path, 'w')
        shard_idx += 1

    current_shard_file.write(json.dumps({"text": doc["text"]}) + "\n")
    docs_in_shard += 1
    if docs_in_shard >= shard_size:
        docs_in_shard = 0

if current_shard_file and not current_shard_file.closed:
    current_shard_file.close()

print(f"\nDownloaded {shard_idx} shards.")
PYEOF

echo "==> Done."
