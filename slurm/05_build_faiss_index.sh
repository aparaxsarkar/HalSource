#!/usr/bin/env bash
#SBATCH --job-name=build-index
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-index.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-index.err

# Builds BM25 + FAISS indices for all conditions
source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

CONDITIONS=("pool" "baseline" "entity_swap" "date_corruption" "citation_corruption" "near_dup" "boilerplate")
MANIFESTS=(
    "manifests/dclm_pool_shards.tsv"
    "manifests/dclm_baseline_shards.tsv"
    "manifests/noise_injected/entity_swap.jsonl"
    "manifests/noise_injected/date_corruption.jsonl"
    "manifests/noise_injected/citation_corruption.jsonl"
    "manifests/noise_injected/near_dup.jsonl"
    "manifests/noise_injected/boilerplate.jsonl"
)
DATA_DIRS=(
    "${SCRATCH}/data/pool/raw"
    "${SCRATCH}/data/baseline/raw"
    "${SCRATCH}/data/noise_injected/entity_swap"
    "${SCRATCH}/data/noise_injected/date_corruption"
    "${SCRATCH}/data/noise_injected/citation_corruption"
    "${SCRATCH}/data/noise_injected/near_duplicate_contradiction"
    "${SCRATCH}/data/noise_injected/boilerplate_dilution"
)

for i in "${!CONDITIONS[@]}"; do
    COND="${CONDITIONS[$i]}"
    MANIFEST="${MANIFESTS[$i]}"
    DATA_DIR="${DATA_DIRS[$i]}"

    if [[ ! -d "${DATA_DIR}" ]]; then
        echo "Skipping ${COND} (data dir not found)"
        continue
    fi

    echo "==> Building BM25 index for ${COND}..."
    python attribution/build_bm25_index.py \
        --manifest "${MANIFEST}" \
        --data-dir "${DATA_DIR}" \
        --output   "${SCRATCH}/indices/bm25/${COND}"

    echo "==> Building FAISS index for ${COND}..."
    python attribution/build_faiss_index.py \
        --doc-store "${SCRATCH}/indices/bm25/${COND}/doc_store.jsonl" \
        --output    "${SCRATCH}/indices/faiss/${COND}" \
        --config    configs/attribution/faiss.yaml
done

echo "==> Index building complete at $(date)"
