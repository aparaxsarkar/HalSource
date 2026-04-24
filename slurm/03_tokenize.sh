#!/usr/bin/env bash
#SBATCH --job-name=dclm-tokenize
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-tokenize.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-tokenize.err

# Tokenize all corpora: pool, baseline, and all noise-injected variants
source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

CORPORA=(
    "${SCRATCH}/data/pool/raw:${SCRATCH}/data/pool/tokenized"
    "${SCRATCH}/data/baseline/raw:${SCRATCH}/data/baseline/tokenized"
    "${SCRATCH}/data/noise_injected/entity_swap:${SCRATCH}/data/noise_injected/entity_swap_tok"
    "${SCRATCH}/data/noise_injected/date_corruption:${SCRATCH}/data/noise_injected/date_corruption_tok"
    "${SCRATCH}/data/noise_injected/citation_corruption:${SCRATCH}/data/noise_injected/citation_corruption_tok"
    "${SCRATCH}/data/noise_injected/near_duplicate_contradiction:${SCRATCH}/data/noise_injected/near_dup_tok"
    "${SCRATCH}/data/noise_injected/boilerplate_dilution:${SCRATCH}/data/noise_injected/boilerplate_tok"
)

for PAIR in "${CORPORA[@]}"; do
    INPUT_DIR="${PAIR%%:*}"
    OUTPUT_DIR="${PAIR##*:}"

    if [[ ! -d "${INPUT_DIR}" ]]; then
        echo "Skipping ${INPUT_DIR} (not found)"
        continue
    fi

    echo "==> Tokenizing ${INPUT_DIR} → ${OUTPUT_DIR}"
    python data/tokenization/tokenize_and_shard.py \
        --input-dir  "${INPUT_DIR}" \
        --output-dir "${OUTPUT_DIR}" \
        --config     configs/data/tokenizer.yaml \
        --seq-len    2048 \
        --max-tokens 10000000000

    echo "    Stats:"
    python data/tokenization/shard_stats.py --tokenized-dir "${OUTPUT_DIR}"
done

echo "==> Tokenization complete at $(date)"
