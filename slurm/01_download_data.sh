#!/usr/bin/env bash
#SBATCH --job-name=dclm-download
#SBATCH --partition=unlimited     # iLab: CPU-capable jobs (no GPU)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-download.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-download.err

# Usage: sbatch slurm/01_download_data.sh --corpus pool [--n-shards 50]
#   or:  sbatch slurm/01_download_data.sh --corpus baseline

CORPUS="pool"
N_SHARDS=50

while [[ $# -gt 0 ]]; do
    case "$1" in
        --corpus)   CORPUS="$2";   shift 2 ;;
        --n-shards) N_SHARDS="$2"; shift 2 ;;
        *) shift ;;
    esac
done

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

# Download head node has internet; compute nodes do NOT
# This script should be submitted to a CPU partition with internet access
# Check iLab's policy on compute node internet access

echo "==> Downloading DCLM-${CORPUS} (${N_SHARDS} shards)"

if [[ "${CORPUS}" == "pool" ]]; then
    bash data/download/download_dclm_pool.sh --n-shards "${N_SHARDS}"
else
    bash data/download/download_dclm_baseline.sh --n-shards "${N_SHARDS}"
fi

echo "==> Download complete. Running subset matching..."
python data/download/match_subsets.py --scratch "${SCRATCH}"

echo "==> Verifying checksums..."
python data/download/verify_checksums.py --corpus pool
python data/download/verify_checksums.py --corpus baseline

echo "==> Done at $(date)"
