#!/usr/bin/env bash
#SBATCH --job-name=noise-eval-all
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-eval-all.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-eval-all.err

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

cd "/common/users/as5760/FFM/Project/HalSource"
SCRATCH="${SCRATCH:-/common/users/as5760/scratch/noise-hallucination}"
CKPTS="${SCRATCH}/checkpoints"

run_eval() {
    local CKPT="$1"
    local MODEL_CFG="$2"
    local CONDITION="$3"
    local SCALE="$4"

    if [[ ! -f "${CKPT}/COMPLETE" ]]; then
        echo "[SKIP] ${CKPT} — missing COMPLETE sentinel"
        return
    fi

    echo ""
    echo "========================================"
    echo "Evaluating: ${CKPT}"
    echo "Condition:  ${CONDITION}  Scale: ${SCALE}"
    echo "========================================"

    python eval/run_eval.py \
        --checkpoint  "${CKPT}" \
        --model-cfg   "${MODEL_CFG}" \
        --condition   "${CONDITION}" \
        --scale       "${SCALE}" \
        --seed        42 \
        --scratch     "${SCRATCH}" \
        --config      configs/eval/benchmarks.yaml
}

# ── 125M models (step 382, ~100M tokens) ──────────────────────────────────────
run_eval \
    "${CKPTS}/open_lm_125m_153M_dclm_baseline_20260403_064348/step_00000382" \
    "configs/base/model_125m.yaml" \
    "dclm_baseline" 100000000

run_eval \
    "${CKPTS}/open_lm_125m_153M_dclm_pool_20260403_063229/step_00000382" \
    "configs/base/model_125m.yaml" \
    "dclm_pool" 100000000

# ── 1B models ─────────────────────────────────────────────────────────────────
# Baseline: best checkpoint = step 1000 (loss 5.9497 per best.json)
run_eval \
    "${CKPTS}/open_lm_1b_1320M_dclm_baseline_20260403_142458/step_00001000" \
    "configs/base/model_1b.yaml" \
    "dclm_baseline" 200000000

# Pool: step 400 (best per best.json, loss 7.08; COMPLETE sentinel present; crash was post-save)
run_eval \
    "${CKPTS}/open_lm_1b_1320M_dclm_pool_20260403_130953/step_00000400" \
    "configs/base/model_1b.yaml" \
    "dclm_pool" 100000000

# ── Aggregate ─────────────────────────────────────────────────────────────────
echo ""
echo "==> Aggregating results..."
python eval/scoring/aggregate_results.py \
    --results-dir "${SCRATCH}/results" \
    --output      "${SCRATCH}/results/summary.csv"

echo "==> All evaluations complete at $(date)"
