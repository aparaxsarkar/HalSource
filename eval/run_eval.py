"""
run_eval.py — master evaluation runner.

Loads a checkpoint, runs all enabled benchmarks, extracts and labels atomic claims,
and writes per-condition result JSONL files.

Usage:
    python eval/run_eval.py \
        --checkpoint  $SCRATCH/checkpoints/pool_10b_s42/step_final \
        --condition   dclm_pool \
        --scale       10000000000 \
        --seed        42 \
        --scratch     $SCRATCH \
        --config      configs/eval/benchmarks.yaml
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.benchmarks.factscore_style import FactScoreEval
from eval.benchmarks.truthfulqa import TruthfulQAEval
from eval.benchmarks.triviaqa import TriviaQAEval
from eval.benchmarks.halueval import HaluEval
from eval.claim_extraction.extractor import ClaimExtractor
from eval.labeling.nli_labeler import NLILabeler
from eval.scoring.atomic_precision import compute_atomic_precision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--scale", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scratch", default=os.environ.get("SCRATCH", "/scratch/as5760/noise-hallucination"))
    parser.add_argument("--config", default="configs/eval/benchmarks.yaml")
    parser.add_argument("--claim-config", default="configs/eval/claim_extraction.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        eval_cfg = yaml.safe_load(f)

    results_dir = Path(args.scratch) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"{args.condition}_s{args.seed}_{args.scale}.jsonl"

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        "EleutherAI/gpt-neox-20b",
        cache_dir=os.path.join(args.scratch, "cache"),
    )

    # Initialize components
    extractor = ClaimExtractor(args.claim_config)
    labeler = NLILabeler(cache_dir=os.path.join(args.scratch, "cache"))

    all_claim_labels = []

    # Run benchmarks
    benchmark_map = {
        "truthfulqa": TruthfulQAEval,
        "triviaqa": TriviaQAEval,
        "halueval": HaluEval,
        "factscore_style": FactScoreEval,
    }

    for bench_name, bench_cls in benchmark_map.items():
        bench_cfg = eval_cfg["benchmarks"].get(bench_name, {})
        if not bench_cfg.get("enabled", True):
            continue

        print(f"\n==> Running benchmark: {bench_name}")
        bench = bench_cls(model, tokenizer, bench_cfg, args.scratch)
        generations = bench.generate()

        print(f"  Extracting claims from {len(generations)} generations...")
        for gen in generations:
            claims = extractor.extract(gen["generation"])
            # Retrieve evidence from wiki snapshot (simplified: use empty evidence list for now)
            evidence_for_claims = [[] for _ in claims]
            labels = labeler.label_batch(list(zip(claims, evidence_for_claims)))
            all_claim_labels.extend(labels)

    # Compute aggregate scores
    result = compute_atomic_precision(
        all_claim_labels,
        condition=args.condition,
        seed=args.seed,
        scale_tokens=args.scale,
    )

    # Write result
    row = asdict(result)
    row["checkpoint"] = args.checkpoint
    row["n_claim_labels"] = len(all_claim_labels)

    with open(out_file, "a") as f:
        f.write(json.dumps(row) + "\n")

    print(f"\nResults written to {out_file}")
    print(f"  Hallucination rate: {result.hallucination_rate:.4f}")
    print(f"  Atomic precision:   {result.atomic_precision:.4f}")
    print(f"  Total claims:       {result.n_total}")


if __name__ == "__main__":
    main()
