# SLURM Job Scripts

## Order of Submission

```
01_download_data.sh     → Downloads DCLM-Pool and DCLM-Baseline shards
02_noise_injection.sh   → Array job: injects noise into Baseline (5 conditions)
03_tokenize.sh          → Tokenizes all corpora to .npy shards
04_train.sh             → Main training job (GPU, SIGTERM-safe)
05_build_faiss_index.sh → Builds BM25 + FAISS attribution indices
06_run_eval.sh          → Evaluates all checkpoints
07_retrieve_attribution.sh → Traces hallucinations → training docs
08_cascade_analysis.sh  → Cascade propagation analysis
```

## GPU Requirements per Job

| Script | Partition | GPUs | Mem  | Time  |
|--------|-----------|------|------|-------|
| 01     | cpu       | 0    | 32G  | 12h   |
| 02     | cpu       | 0    | 64G  | 8h    |
| 03     | cpu       | 0    | 64G  | 12h   |
| 04     | gpu       | 8    | 128G | 24h   |
| 05     | gpu       | 1    | 64G  | 6h    |
| 06     | gpu       | 2    | 64G  | 8h    |
| 07     | gpu       | 1    | 64G  | 6h    |
| 08     | gpu       | 1    | 32G  | 4h    |

## SIGTERM / Preemption Safety

`04_train.sh` uses `#SBATCH --signal=SIGTERM@120` to receive SIGTERM 120 seconds
before the wall time limit. The training loop catches SIGTERM, saves a checkpoint,
and the SLURM script calls `scontrol requeue` to auto-resubmit the job.
Training auto-resumes from the latest checkpoint via `training/callbacks/resume.py`.

## Checking Jobs

```bash
squeue -u $USER                    # all your jobs
sacct -j <jobid> --format=State   # job status after completion
cat $SCRATCH/logs/slurm-<jobid>.out  # job stdout
```

## Common Failures

- **OOM**: Reduce `batch_size_per_gpu` in the training config
- **Module not found**: Verify `module avail cuda` — CUDA module name may differ on iLab1 vs iLab2/3
- **No internet on compute**: Pre-download all model weights on head node via `setup_ilab.sh`
- **NCCL error**: Set `NCCL_IB_DISABLE=1` in `slurm_header.sh` if InfiniBand is unavailable
