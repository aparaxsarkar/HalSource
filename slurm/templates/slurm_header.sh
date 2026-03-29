#!/usr/bin/env bash
# slurm_header.sh — reusable SBATCH header + SIGTERM trap + auto-requeue
#
# Source this file at the top of every SLURM job script:
#   source slurm/templates/slurm_header.sh
#
# Provides:
#   - Standard SBATCH directives (override per-script after sourcing)
#   - SIGTERM trap: saves emergency checkpoint + requeues job
#   - Environment setup: modules, conda, SCRATCH, PYTHONPATH

# ── iLab module loads ──────────────────────────────────────────────────────────
# Verify with: module avail cuda  /  module avail anaconda
module load anaconda3 2>/dev/null || module load anaconda 2>/dev/null || true
module load cuda/12.1 2>/dev/null || true

# ── Conda environment ──────────────────────────────────────────────────────────
conda activate noise-hallucination

# ── Environment variables ──────────────────────────────────────────────────────
export SCRATCH="/scratch/as5760/noise-hallucination"
export PYTHONPATH="${SLURM_SUBMIT_DIR}:${PYTHONPATH:-}"

# NCCL settings for iLab (disable InfiniBand if not available on your nodes)
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=4

# HuggingFace cache (no internet on compute nodes — must be pre-downloaded)
export TRANSFORMERS_CACHE="${SCRATCH}/cache"
export HF_HOME="${SCRATCH}/cache"
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ── SIGTERM trap (SLURM preemption safety) ────────────────────────────────────
# When SLURM sends SIGTERM before killing the job, we:
#   1. Let train.py handle it via its own signal handler (sets _SIGTERM_RECEIVED=True)
#   2. Wait for the process to finish its current step + checkpoint
#   3. Requeue the job so it auto-resumes
_JOB_PID=""

setup_sigterm_trap() {
    # Call this function after launching the training process in the background
    # Usage: setup_sigterm_trap $!
    _JOB_PID="${1}"
    trap '_sigterm_handler' SIGTERM SIGINT
}

_sigterm_handler() {
    echo "[SLURM] SIGTERM received at $(date). Forwarding to training process PID=${_JOB_PID}..."
    if [[ -n "${_JOB_PID}" ]]; then
        kill -SIGTERM "${_JOB_PID}" 2>/dev/null || true
        wait "${_JOB_PID}" 2>/dev/null || true
    fi
    echo "[SLURM] Training process exited. Requeueing job ${SLURM_JOB_ID}..."
    scontrol requeue "${SLURM_JOB_ID}"
    exit 0
}

# ── Logging helpers ────────────────────────────────────────────────────────────
log_job_info() {
    echo "============================="
    echo "Job: ${SLURM_JOB_NAME} (${SLURM_JOB_ID})"
    echo "Node: $(hostname)"
    echo "GPUs: ${SLURM_GPUS_ON_NODE:-N/A}"
    echo "Start: $(date)"
    echo "SCRATCH: ${SCRATCH}"
    echo "PYTHONPATH: ${PYTHONPATH}"
    echo "============================="
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
    echo "============================="
}
