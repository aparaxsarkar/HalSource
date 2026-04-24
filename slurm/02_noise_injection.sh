#!/usr/bin/env bash
#SBATCH --job-name=noise-inject
#SBATCH --partition=unlimited
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --array=0-4              # one task per noise type (C through G)
#SBATCH --output=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-%a-inject.out
#SBATCH --error=/common/users/%u/FFM/Project/HalSource/slurm-logs/slurm-%j-%a-inject.err

source "/common/users/as5760/FFM/Project/HalSource/slurm/templates/slurm_header.sh"
log_job_info

# Map array index to noise type
NOISE_TYPES=("entity_swap" "date_corruption" "citation_corruption" "near_duplicate_contradiction" "boilerplate_dilution")
NOISE_TYPE="${NOISE_TYPES[$SLURM_ARRAY_TASK_ID]}"

echo "==> Injecting noise type: ${NOISE_TYPE} (array task ${SLURM_ARRAY_TASK_ID})"

INPUT_DIR="${SCRATCH}/data/baseline/raw"
OUTPUT_DIR="${SCRATCH}/data/noise_injected/${NOISE_TYPE}"
MANIFEST_OUT="${SCRATCH}/manifests/noise_injected/${NOISE_TYPE}.jsonl"

mkdir -p "${OUTPUT_DIR}" "${SCRATCH}/manifests/noise_injected"

python -c "
import yaml, json, os, glob
from data.noise_injection import run_noise_pipeline

with open('configs/data/noise_injection.yaml') as f:
    config = yaml.safe_load(f)

noise_type = '${NOISE_TYPE}'
noise_config = config['noise_types'][noise_type]
base_seed = 42

input_shards = sorted(glob.glob(os.path.join('${INPUT_DIR}', '*.jsonl')))
result = run_noise_pipeline(
    noise_type=noise_type,
    input_shards=input_shards,
    output_dir='${OUTPUT_DIR}',
    config=noise_config,
    base_seed=base_seed,
)

with open('${MANIFEST_OUT}', 'w') as f:
    f.write(json.dumps(result) + '\n')

print(f'Done. Modified {result[\"total_modified\"]:,} / {result[\"total_docs\"]:,} docs')
"

echo "==> Noise injection complete for ${NOISE_TYPE} at $(date)"
