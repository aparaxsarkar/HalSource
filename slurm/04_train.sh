#!/usr/bin/env bash
#SBATCH --job-name=noise-train
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-%x.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-%x.err
#SBATCH --constraint="a4500"   # 20 GB VRAM; excludes A4000 (16 GB)
#SBATCH --signal=SIGTERM@120    # send SIGTERM 120s before wall time limit
# ──────────────────────────────────────────────────────────────────────────────
# Usage:
#   sbatch slurm/04_train.sh \
#     --train-config configs/training/train_default.yaml \
#     --data-config  configs/data/dclm_pool_10b.yaml \
#     --experiment-name pool_10b_s42 \
#     --seed 42
#
# Or via make:
#   make train-pilot
# ──────────────────────────────────────────────────────────────────────────────

# ── Parse job arguments (passed after script name in sbatch call) ──────────────
TRAIN_CONFIG="configs/training/train_default.yaml"
DATA_CONFIG="configs/data/dclm_baseline_10b.yaml"
EXPERIMENT_NAME="default_run"
SEED=42

while [[ $# -gt 0 ]]; do
    case "$1" in
        --train-config)   TRAIN_CONFIG="$2";    shift 2 ;;
        --data-config)    DATA_CONFIG="$2";     shift 2 ;;
        --experiment-name) EXPERIMENT_NAME="$2"; shift 2 ;;
        --seed)           SEED="$2";            shift 2 ;;
        --scratch-root)   SCRATCH="$2";         shift 2 ;;
        *) echo "Unknown arg: $1"; shift ;;
    esac
done

# ── Environment setup ──────────────────────────────────────────────────────────
source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

mkdir -p "${SCRATCH}/logs"
cd "${SLURM_SUBMIT_DIR:-.}"

# ── Launch training with torchrun + SIGTERM forwarding ────────────────────────
echo "==> Launching training: ${EXPERIMENT_NAME} (seed=${SEED})"
echo "    Train config: ${TRAIN_CONFIG}"
echo "    Data config:  ${DATA_CONFIG}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun \
    --nproc_per_node=4 \
    --master_port=$((29500 + SLURM_JOB_ID % 1000)) \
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
