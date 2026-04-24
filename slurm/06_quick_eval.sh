#!/usr/bin/env bash
#SBATCH --job-name=noise-eval
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-%x.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-%x.err

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"

cd "/common/users/as5760/FFM/Project/HalSource"

SCRATCH="${SCRATCH:-/common/users/as5760/scratch/noise-hallucination}"
POOL_CKPT="$SCRATCH/checkpoints/open_lm_125m_153M_dclm_pool_20260403_063229/step_00000382"
BASE_CKPT="$SCRATCH/checkpoints/open_lm_125m_153M_dclm_baseline_20260403_064348/step_00000382"

python eval/quick_analysis.py \
    --pool-ckpt  "$POOL_CKPT" \
    --base-ckpt  "$BASE_CKPT" \
    --pool-log   "$SCRATCH/logs/pilot_125m.jsonl" \
    --base-log   "$SCRATCH/logs/pilot_125m_base.jsonl" \
    --scratch    "$SCRATCH" \
    --model-cfg  configs/base/model_125m.yaml \
    --n-eval-seqs 100 \
    --out        "$SCRATCH/results/quick_analysis_125m.json"
