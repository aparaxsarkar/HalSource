#!/usr/bin/env bash
#SBATCH --job-name=noise-eval
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=72:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-eval.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-eval.err

# Usage: sbatch 08_eval_single.sh --checkpoint PATH --model-cfg PATH --condition NAME --scale N
#   Pass --checkpoint best:<ckpt_dir> to resolve the best checkpoint from best.json at runtime.

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
set -eo pipefail   # after header so conda/module quirks don't trip it
log_job_info

cd "/common/users/as5760/FFM/Project/HalSource"
SCRATCH="${SCRATCH:-/common/users/as5760/scratch/noise-hallucination}"

# Parse named args forwarded from sbatch --export or command line
CKPT=""
MODEL_CFG=""
CONDITION=""
SCALE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint)  CKPT="$2";      shift 2 ;;
        --model-cfg)   MODEL_CFG="$2"; shift 2 ;;
        --condition)   CONDITION="$2"; shift 2 ;;
        --scale)       SCALE="$2";     shift 2 ;;
        *) echo "[WARN] Unknown arg: $1"; shift ;;
    esac
done

if [[ -z "$CKPT" || -z "$MODEL_CFG" || -z "$CONDITION" || -z "$SCALE" ]]; then
    echo "[ERROR] Missing required args. Need --checkpoint --model-cfg --condition --scale"
    exit 1
fi

# Resolve "best:<ckpt_dir>" to the best.json checkpoint at runtime
if [[ "$CKPT" == best:* ]]; then
    CKPT_DIR="${CKPT#best:}"
    BEST_JSON="${CKPT_DIR}/best.json"
    if [[ ! -f "$BEST_JSON" ]]; then
        echo "[ERROR] No best.json found in ${CKPT_DIR}"
        exit 1
    fi
    CKPT=$(python -c "import json; d=json.load(open('${BEST_JSON}')); print(d['best_checkpoint'])")
    echo "[INFO] Resolved best checkpoint: ${CKPT}"
fi

if [[ ! -f "${CKPT}/COMPLETE" ]]; then
    echo "[ERROR] ${CKPT} is missing COMPLETE sentinel — aborting."
    exit 1
fi

echo ""
echo "========================================"
echo "Evaluating: ${CKPT}"
echo "Condition:  ${CONDITION}   Scale: ${SCALE}"
echo "========================================"

python eval/run_eval.py \
    --checkpoint  "${CKPT}" \
    --model-cfg   "${MODEL_CFG}" \
    --condition   "${CONDITION}" \
    --scale       "${SCALE}" \
    --seed        42 \
    --scratch     "${SCRATCH}" \
    --config      configs/eval/benchmarks.yaml

echo ""
echo "==> Done at $(date)"
