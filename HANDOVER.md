# Handover: iLab / Rutgers setup work (March 2026)

This file summarizes **local changes** made so a new session can continue without re-deriving context. Read this first, then the paths and files listed below.

## Repository location

- Working clone used for edits: **`/common/users/as5760/FFM/Project/HalSource`** (GitHub: `aparaxsarkar/HalSource`).
- The Cursor workspace `HalSource` under `FFM/Project` was empty; work was done in the clone above.

## Conda environment: `noise-hallucination`

**Path:** `/common/users/as5760/Environments/miniconda/envs/noise-hallucination`

### `environment/environment.yml`

- **`pandas==2.1.4`** (with comment): **`open-lm` pins `pandas==2.1.4`**. The original `pandas==2.2.*` caused **pip resolution failure** against `open-lm`.

### Disk quota (Errno 122)

- Full `conda env create` / `conda env update` sometimes failed with **disk quota exceeded** while installing pip packages (user quota on Lustre).
- Mitigations that worked:
  - Remove duplicate/partial envs, **`conda clean -a`**, clear **`~/.cache/pip`** (was multi‑GB).
  - **Do not** let `open-lm` pull a **second PyTorch/CUDA** stack via pip (see below).

### `open-lm` install strategy (critical)

- Normal `pip install open-lm` resolves **torch ~2.11 + large NVIDIA wheels** and blows quota.
- **Working approach:**
  1. `pip install --no-deps 'open-lm @ git+https://github.com/mlfoundations/open_lm.git'`
  2. `pip install --no-cache-dir -r environment/requirements-pip.txt`
- **`environment/requirements-pip.txt`** was added: mirrors the `pip:` section of `environment.yml` but **omits** the `open-lm` line (see comment at top of that file).

### Extra pip packages installed manually

- Lightweight deps `open-lm` expects: `boto3`, `loguru`, `tiktoken`, `pysimdjson`, `s3fs`, `wikipedia`, `pre-commit`.
- **Not** installed in this pass (large / optional until training needs them): **`mosaicml`**, **`ray[all]`**, **`xformers`**. Pip will warn until these are added if code imports them.

## SLURM and paths (Rutgers cluster)

Cluster **`sinfo`** showed partitions like **`unlimited`**, not `cpu` or `gpu`. Jobs failed with **invalid partition** until updated.

### Partition

- All **`slurm/*.sh`** that used `#SBATCH --partition=cpu` or `gpu` now use **`#SBATCH --partition=unlimited`**.

### Log file paths

- **`#SBATCH --output` / `--error`** no longer use `/scratch/as5760/...` (that path **does not exist** on the head node used here).
- They now use: **`/common/users/%u/scratch/noise-hallucination/logs/...`**
- Ensure **`mkdir -p .../logs`** exists before submitting (or rely on job script + header).

### `source` path for `slurm_header.sh` (critical)

- Slurm copies the batch script under **`/var/spool/slurmd/...`**, so **`$(dirname "$0")`** does **not** point at the repo.
- **Fix applied in every job script:**  
  `source "${SLURM_SUBMIT_DIR:-.}/slurm/templates/slurm_header.sh"`

### `slurm/templates/slurm_header.sh`

1. **`SCRATCH`:** `export SCRATCH="${SCRATCH:-/common/users/${USER}/scratch/noise-hallucination}"`  
   - Preserves **`SCRATCH` already set** by scripts that parse **`--scratch-root`** (e.g. `04_train.sh`) before sourcing the header. Previously the header **overwrote** `SCRATCH` unconditionally.

2. **Conda in batch jobs:** non-interactive jobs need **`source .../conda.sh`** before **`conda activate`**. Added lookup for:
   - `/common/users/${USER}/Environments/miniconda/etc/profile.d/conda.sh`
   - fallbacks: `${HOME}/miniconda3`, `${HOME}/anaconda3`

3. Comment added documenting default scratch layout.

### `slurm/04_train.sh`

- After sourcing the header: **`cd "${SLURM_SUBMIT_DIR:-.}"`** so **`training/train.py`** and **`PYTHONPATH`** resolve correctly.

## `Makefile`

- **`SCRATCH ?= /common/users/$(USER)/scratch/noise-hallucination`**  
  (replaces hardcoded `/scratch/as5760/...` for this environment.)

## Eval / Wikipedia snapshot

- **`configs/eval/evidence_snapshot.yaml`:** **`dump_date`** set to **`"2026-03-01"`** (matches default first-of-month style used by `eval/evidence/download_wiki_snapshot.sh` when run around March 2026).
- **`sha256`** left **`TBD`** until a full dump download completes and the script’s **`sed`** lines run (or update manually).
- A full Wikipedia **`wget`** (~23 GB) may have been started; check quota and **`SCRATCH`/evidence** dirs if partial files exist.

## Test status

- **`make test`:** **24 passed**, **2 failed** — `tests/test_noise_injection.py` **`TestDateCorruption`** (`test_shifts_year`, `test_multiple_years_consistent_shift`): assertion **`was_modified`** is **`False`**.

## Pipeline / jobs — what blocked “done”

1. **Hugging Face / DCLM:** Download jobs logged **`DatasetNotFoundError`** / cannot access **`mlfoundations/dclm-pool`** — likely need **`huggingface-cli login`** and **dataset access** if gated.
2. **Training:** After SLURM fixes, **`train-pilot`** fails until **tokenized shards** exist:  
   `.../scratch/noise-hallucination/data/pool/tokenized` — run **download → tokenize** first.
3. **`slurm_header.sh`** sets **`HF_DATASETS_OFFLINE=1`** / **`TRANSFORMERS_OFFLINE=1`**: appropriate for **compute nodes without internet**; head-node download jobs may need those **unset** or run in an environment with network + cache populated.

## Quick verification commands

```bash
conda activate noise-hallucination
cd /common/users/as5760/FFM/Project/HalSource
export SCRATCH=/common/users/$USER/scratch/noise-hallucination
make test
```

```bash
# Submit from repo root so SLURM_SUBMIT_DIR is correct
make download-pool    # after HF auth / access
make tokenize
make train-pilot
```

## Files to diff for exact edits

| Area | Files |
|------|--------|
| Conda | `environment/environment.yml`, `environment/requirements-pip.txt` |
| SLURM | `slurm/01_download_data.sh` … `slurm/08_cascade_analysis.sh`, `slurm/templates/slurm_header.sh` |
| Make | `Makefile` |
| Eval | `configs/eval/evidence_snapshot.yaml` |

---

*End of handover. Next owner: align `SCRATCH` with official iLab `/scratch/$NETID` if your account uses that symlink on compute nodes; merge or revert path defaults if upstream expects only `/scratch`.*
