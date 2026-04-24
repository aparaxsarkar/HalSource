#!/usr/bin/env bash
#SBATCH --job-name=cascade
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-cascade.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-cascade.err

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

for GENS_FILE in "${SCRATCH}"/results/*_generations.jsonl; do
    [[ -f "${GENS_FILE}" ]] || continue
    BASENAME="$(basename "${GENS_FILE}" _generations.jsonl)"
    COND="$(echo "${BASENAME}" | cut -d'_' -f1)"
    SEED="$(echo "${BASENAME}" | grep -oP 's\K\d+' || echo '42')"

    echo "==> Annotating sequences for ${BASENAME}..."
    python cascade/annotate_sequences.py \
        --generations "${GENS_FILE}" \
        --output      "${SCRATCH}/results/${BASENAME}_sequences.jsonl" \
        --condition   "${COND}" \
        --seed        "${SEED}" \
        --scratch     "${SCRATCH}"

    echo "==> Computing cascade statistics..."
    python cascade/cascade_stats.py \
        --sequences "${SCRATCH}/results/${BASENAME}_sequences.jsonl" \
        --output    "${SCRATCH}/results/${BASENAME}_cascade_stats.json"
done

# Visualize all conditions together
STATS_FILES=("${SCRATCH}"/results/*_cascade_stats.json)
if [[ ${#STATS_FILES[@]} -gt 0 ]]; then
    python cascade/visualize_cascade.py \
        --stats-files "${STATS_FILES[@]}" \
        --output "${SCRATCH}/results/cascade_comparison.png"
fi

echo "==> Cascade analysis complete at $(date)"
