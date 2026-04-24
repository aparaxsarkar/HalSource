#!/usr/bin/env bash
#SBATCH --job-name=run-eval
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-eval.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-eval.err

# Run evaluation on all checkpoints found in $SCRATCH/checkpoints/
# Usage: sbatch slurm/06_run_eval.sh [--condition pool] [--seed 42] [--scale 1000000000]

CONDITION="all"
SEED="all"
SCALE="all"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --condition) CONDITION="$2"; shift 2 ;;
        --seed)      SEED="$2";      shift 2 ;;
        --scale)     SCALE="$2";     shift 2 ;;
        *) shift ;;
    esac
done

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

# Find all checkpoint directories matching the pattern
CKPT_ROOT="${SCRATCH}/checkpoints"

for CKPT_DIR in "${CKPT_ROOT}"/*/; do
    EXP_NAME="$(basename "${CKPT_DIR}")"

    # Parse condition/scale/seed from experiment name (e.g., pool_1b_s42)
    COND=$(echo "${EXP_NAME}" | cut -d'_' -f1)
    SCALE_STR=$(echo "${EXP_NAME}" | cut -d'_' -f2)
    SEED_NUM=$(echo "${EXP_NAME}" | grep -oP 's\K\d+' || echo "42")

    # Convert scale string to token count
    case "${SCALE_STR}" in
        100m) SCALE_TOKENS=100000000 ;;
        1b)   SCALE_TOKENS=1000000000 ;;
        10b)  SCALE_TOKENS=10000000000 ;;
        *)    SCALE_TOKENS=0 ;;
    esac

    # Find latest checkpoint step
    LATEST_CKPT=$(ls -d "${CKPT_DIR}"step_* 2>/dev/null | sort | tail -1)
    if [[ -z "${LATEST_CKPT}" ]]; then
        echo "No checkpoint found in ${CKPT_DIR}, skipping."
        continue
    fi

    echo "==> Evaluating ${EXP_NAME} (checkpoint: ${LATEST_CKPT})"
    python eval/run_eval.py \
        --checkpoint "${LATEST_CKPT}" \
        --condition  "${COND}" \
        --scale      "${SCALE_TOKENS}" \
        --seed       "${SEED_NUM}" \
        --scratch    "${SCRATCH}"
done

echo "==> Aggregating results..."
python eval/scoring/aggregate_results.py \
    --results-dir "${SCRATCH}/results" \
    --output "${SCRATCH}/results/summary.csv"

echo "==> Evaluation complete at $(date)"
