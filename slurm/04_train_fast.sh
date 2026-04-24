#!/usr/bin/env bash
#SBATCH --job-name=noise-fast
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-%x.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-%x.err
#SBATCH --signal=SIGTERM@120
# ──────────────────────────────────────────────────────────────────────────────
# Fast-training script for smaller models (125M) — no --constraint.
# Pin to a specific node with: sbatch --nodelist=ilab1 slurm/04_train_fast.sh ...
#
# Usage:
#   sbatch --nodelist=ilab1 slurm/04_train_fast.sh \
#     --train-config configs/training/train_pilot_125m.yaml \
#     --data-config  configs/data/dclm_pool_10b.yaml \
#     --experiment-name pilot_125m_pool_s42
#
#   sbatch --nodelist=ilab2 slurm/04_train_fast.sh \
#     --train-config configs/training/train_pilot_125m.yaml \
#     --data-config  configs/data/dclm_baseline_10b.yaml \
#     --experiment-name pilot_125m_base_s42
# ──────────────────────────────────────────────────────────────────────────────

TRAIN_CONFIG="configs/training/train_pilot_125m.yaml"
DATA_CONFIG="configs/data/dclm_pool_10b.yaml"
EXPERIMENT_NAME="pilot_125m_default"
SEED=42

while [[ $# -gt 0 ]]; do
    case "$1" in
        --train-config)    TRAIN_CONFIG="$2";    shift 2 ;;
        --data-config)     DATA_CONFIG="$2";     shift 2 ;;
        --experiment-name) EXPERIMENT_NAME="$2"; shift 2 ;;
        --seed)            SEED="$2";            shift 2 ;;
        --scratch-root)    SCRATCH="$2";         shift 2 ;;
        *) echo "Unknown arg: $1"; shift ;;
    esac
done

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

mkdir -p "${SCRATCH}/logs"
cd "/common/users/as5760/FFM/Project/HalSource"

echo "==> Launching fast training: ${EXPERIMENT_NAME} (seed=${SEED}) on $(hostname)"
echo "    Train config: ${TRAIN_CONFIG}"
echo "    Data config:  ${DATA_CONFIG}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun \
    --nproc_per_node=8 \
    --master_port=29501 \
    training/train.py \
    --config "${TRAIN_CONFIG}" \
    --data-config "${DATA_CONFIG}" \
    --scratch-root "${SCRATCH}" \
    --experiment-name "${EXPERIMENT_NAME}" \
    --seed "${SEED}" &

TRAIN_PID=$!
setup_sigterm_trap "${TRAIN_PID}"

wait "${TRAIN_PID}"
EXIT_CODE=$?

echo "==> Training process exited with code ${EXIT_CODE} at $(date)"
exit "${EXIT_CODE}"
