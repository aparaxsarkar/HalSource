# Architecture & Design Decisions

## 1. Research Hypothesis
Training-data noise causally increases hallucination rates, and different noise types
produce distinct hallucination morphologies. Clean data (DCLM-Baseline) should yield
fewer unsupported atomic claims than dirty data (DCLM-Pool) under fixed architecture,
optimizer, and token budget.

## 2. Training Framework: open_lm
We use open_lm (the DCLM-native training framework) rather than HuggingFace Trainer.

**Rationale:**
- open_lm reads DCLM's WebDataset/JSONL shard format natively — no adapter layer
- Uses the same config schema and tokenizer (GPT-NeoX-20B) as the DCLM paper
- Ensures our results are directly comparable to DCLM ablations in the literature

**Trade-off acknowledged:** Less community tooling, steeper learning curve for new contributors.

## 3. Matched Subset Construction
Pool and Baseline subsets are **domain/length/date-matched**, not random draws.

Matching procedure (see `data/download/match_subsets.py`):
1. Compute domain (URL TLD), document length bucket, and year for each Baseline shard
2. Sample Pool shards with matching marginal distributions (rejection sampling)
3. Record the matched shard lists in `manifests/`

This controls for domain shift as a confounder.

## 4. Staged Run Schedule
| Stage | Token Scale | Wall Time (est.) | Wall Time (fallback 1.5–2×) |
|-------|------------|------------------|------------------------------|
| 1     | 100M       | ~30 min          | ~45–60 min                   |
| 2     | 1B         | ~3–6 hrs         | ~5–12 hrs                    |
| 3     | 10B        | ~9–16 hrs        | ~14–32 hrs                   |

Stage-3 (10B) is only run for conditions that pass the **Stage-3 gate** at Stage 2.

## 5. Stage-3 Gate Rule
A noise condition is promoted to 10B if and only if:
- Both seeds (42 and 1337) at 1B scale show hallucination rate difference ≥ threshold vs Baseline
- Effect size: Cohen's h ≥ 0.1

Check with: `python scripts/check_promotion_gate.py --results-dir $SCRATCH/results/`

## 6. Primary Statistical Test (Preregistered)
These tests are defined BEFORE any 10B jobs are submitted.

- **Primary metric**: atomic hallucination rate = unsupported_claims / total_claims
- **Effect size**: Cohen's h for proportions
  - h = 2·arcsin(√p₁) − 2·arcsin(√p₂)
- **Confidence interval**: two-sided bootstrap CI, n=10,000 resamples, α=0.05
- **Significance threshold**: p < 0.05 AND Cohen's h ≥ 0.1 (non-trivial effect)
- **Multiple comparison correction**: Bonferroni over 5 noise conditions

No post-hoc threshold changes. Document any deviations in CHANGELOG.md.

## 7. Attribution Pipeline
Two-stage retrieval over the **used subset only** (not all of DCLM):
1. **BM25** (lexical, fast): retrieve top-50 candidate documents per hallucinated claim
2. **FAISS** (dense, semantic): rerank candidates, return top-10

Claim-document pairs are classified as:
- `world_false_train_supported`: model learned a wrong fact from training
- `world_false_train_contradicted`: training contradicted itself
- `unsupported_no_source`: confabulation with no training-data anchor

## 8. Cascade Experiment Decoding Settings
All cascade experiments use **locked decoding** to isolate hallucination propagation
from decoding stochasticity:
- **Greedy**: temperature=0, do_sample=False
- **Sampling**: temperature=0.7, top_p=0.9, seed fixed per run

Decoding params recorded in every generation log row.

## 9. Evidence Snapshot for Labeling
Claim support labels run against a **frozen Wikipedia dump** (date-locked in
`configs/eval/evidence_snapshot.yaml`). This ensures:
- Labels are reproducible months later
- "Supported" does not drift as Wikipedia is edited

## 10. Run Metadata (every JSONL row)
```json
{
  "git_commit": "abc1234",
  "config_hash": "sha256:...",
  "data_manifest_hash": "sha256:...",
  "seed": 42,
  "node": "ilab1",
  "cuda_version": "12.1",
  "timestamp_utc": "2026-03-28T12:00:00Z"
}
```

## 11. Known Risks and Mitigations
| Risk | Mitigation |
|------|-----------|
| Domain confounding in Pool vs Baseline | Matched subset construction |
| Benchmark contamination inflating scores | n-gram contamination check before every run |
| Automatic judge drift on ambiguous claims | Frozen Wikipedia + manual spot-check subset |
| Noise type confounding with doc length | Noise injected at fixed rate, length-controlled |
| SLURM preemption losing training progress | Signal-safe checkpointing + auto-requeue |
| Clock skew between log rows | UTC timestamps, node name in every row |
