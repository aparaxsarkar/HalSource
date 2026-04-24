#!/usr/bin/env bash
#SBATCH --job-name=attribution
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-attr.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-attr.err

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

# Retrieve attribution for all hallucinated claims, then classify
for CLAIMS_FILE in "${SCRATCH}"/results/*_claims.jsonl; do
    [[ -f "${CLAIMS_FILE}" ]] || continue
    BASENAME="$(basename "${CLAIMS_FILE}" _claims.jsonl)"
    COND="$(echo "${BASENAME}" | cut -d'_' -f1)"

    echo "==> Attribution retrieval for ${BASENAME}..."
    python attribution/retrieve.py \
        --claims    "${CLAIMS_FILE}" \
        --bm25-dir  "${SCRATCH}/indices/bm25/${COND}" \
        --faiss-dir "${SCRATCH}/indices/faiss/${COND}" \
        --output    "${SCRATCH}/results/${BASENAME}_attribution.jsonl"

    echo "==> Classifying attribution categories..."
    python attribution/analyze_attribution.py \
        --attribution "${SCRATCH}/results/${BASENAME}_attribution.jsonl" \
        --output      "${SCRATCH}/results/${BASENAME}_attribution_classified.jsonl"
done

echo "==> Attribution complete at $(date)"
