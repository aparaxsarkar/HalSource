# noise-hallucination-study

Causal study of training-data noise and LLM hallucinations using DCLM.

## Research Question
Does training-data noise causally produce hallucinations, and which noise types produce which hallucination morphologies?

## Experimental Design
- **Condition A** — DCLM-Baseline (clean, quality-filtered)
- **Condition B** — DCLM-Pool (raw Common Crawl, unfiltered)
- **Conditions C–G** — Baseline + controlled noise injection (entity swap, date corruption, citation corruption, near-duplicate contradiction, boilerplate dilution)

Each condition: 3 token scales (100M / 1B / 10B) × 2 seeds = up to 42 training runs.
A **Stage-3 gate** (Cohen's h ≥ 0.1 at 1B scale, both seeds) controls which conditions are promoted to 10B.

## Quick Start (iLab)

```bash
# 1. Clone on head node
git clone <repo-url> ~/repos/noise-hallucination-study
cd ~/repos/noise-hallucination-study

# 2. Set up environment + scratch dirs
bash environment/setup_ilab.sh

# 3. Activate conda env
conda activate noise-hallucination

# 4. Download DCLM data (submits SLURM job)
make download-pool
make download-base

# 5. Smoke test (no GPU needed)
make test

# 6. Run pilot training (100M tokens, seed=42)
make train-pilot

# 7. After pilot passes, run main ablation grid
make train
```

## Repo Layout
```
configs/          All experiment parameters (git-tracked YAML)
manifests/        Data shard lists + checksums (git-tracked)
data/             Pipeline code: download, noise injection, tokenization
training/         open_lm-based training loop
eval/             Benchmarks, claim extraction, NLI labeling, contamination check
attribution/      BM25 + FAISS retrieval to trace hallucinations → training docs
cascade/          Hallucination propagation analysis
analysis/         Cross-condition comparison + notebooks
slurm/            SLURM job scripts (signal-safe, auto-requeue)
scripts/          Utility scripts (setup, promotion gate, log aggregation)
tests/            pytest suite (runs locally, no GPU required)
```

## Reproducibility
Every logged row carries: `git_commit`, `config_hash`, `data_manifest_hash`, `seed`, `node`, `cuda_version`.
Claim labeling runs against a frozen Wikipedia dump locked in `configs/eval/evidence_snapshot.yaml`.

## Hardware
Rutgers iLab clusters — 8× RTX A4500 (20 GB) per node.
User: as5760 | Scratch: `/scratch/as5760/noise-hallucination/`

## Citation / References
- DataComp-LM: https://arxiv.org/abs/2406.11794
- FActScore: https://arxiv.org/abs/2305.14251
- open_lm: https://github.com/mlfoundations/open_lm
