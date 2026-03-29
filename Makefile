# noise-hallucination-study Makefile
# Usage: make <target>
# All SLURM targets submit jobs; they do not block.

SCRATCH ?= /scratch/as5760/noise-hallucination
REPO    := $(shell pwd)

.PHONY: help setup download-pool download-base tokenize \
        inject-noise train-pilot train build-index eval \
        attribute cascade check-gate test check-jobs clean-logs

help:
	@echo ""
	@echo "  setup           Set up conda env + scratch directories"
	@echo "  download-pool   Submit SLURM job to download DCLM-Pool shards"
	@echo "  download-base   Submit SLURM job to download DCLM-Baseline shards"
	@echo "  tokenize        Submit SLURM job to tokenize + shard both corpora"
	@echo "  inject-noise    Submit SLURM array job for all 5 noise conditions"
	@echo "  train-pilot     Submit pilot training run (100M, seed=42, smoke test)"
	@echo "  train           Submit full training grid (all conditions, all scales)"
	@echo "  build-index     Submit SLURM job to build BM25 + FAISS attribution indices"
	@echo "  eval            Submit SLURM eval job for all checkpoints"
	@echo "  attribute       Submit SLURM attribution retrieval job"
	@echo "  cascade         Submit SLURM cascade analysis job (CPU)"
	@echo "  check-gate      Run Stage-3 gate check on 1B results (local)"
	@echo "  test            Run pytest suite locally (no GPU required)"
	@echo "  check-jobs      Show your running SLURM jobs"
	@echo "  clean-logs      Remove empty SLURM log files from scratch"
	@echo ""

setup:
	bash environment/setup_ilab.sh

download-pool:
	sbatch slurm/01_download_data.sh --corpus pool

download-base:
	sbatch slurm/01_download_data.sh --corpus baseline

tokenize:
	sbatch slurm/03_tokenize.sh

inject-noise:
	sbatch --array=0-4 slurm/02_noise_injection.sh

train-pilot:
	sbatch slurm/04_train.sh \
		--train-config $(REPO)/configs/training/train_pilot.yaml \
		--data-config  $(REPO)/configs/data/dclm_pool_10b.yaml \
		--scratch-root $(SCRATCH)

train:
	@echo "Submitting full ablation grid (all conditions x 100M, 1B)..."
	bash scripts/submit_ablation_grid.sh --scratch-root $(SCRATCH)

build-index:
	sbatch slurm/05_build_faiss_index.sh

eval:
	sbatch slurm/06_run_eval.sh

attribute:
	sbatch slurm/07_retrieve_attribution.sh

cascade:
	sbatch slurm/08_cascade_analysis.sh

check-gate:
	python scripts/check_promotion_gate.py --results-dir $(SCRATCH)/results

test:
	pytest tests/ -v --tb=short

check-jobs:
	squeue -u $$USER

clean-logs:
	find $(SCRATCH)/logs -name "slurm-*.out" -empty -delete
	find $(SCRATCH)/logs -name "slurm-*.err" -empty -delete
