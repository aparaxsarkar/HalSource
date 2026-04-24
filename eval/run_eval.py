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
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

from eval.benchmarks.factscore_style import FactScoreEval
from eval.benchmarks.truthfulqa import TruthfulQAEval
from eval.benchmarks.triviaqa import TriviaQAEval
from eval.benchmarks.halueval import HaluEval
from eval.claim_extraction.extractor import ClaimExtractor
from eval.labeling.nli_labeler import NLILabeler
from eval.scoring.atomic_precision import compute_atomic_precision


def load_model(ckpt_dir: str, model_cfg_path: str, device: str):
    """Load a model from our raw checkpoint format (model.pt + model config yaml)."""
    with open(model_cfg_path) as f:
        m = yaml.safe_load(f)["model"]
    hf_cfg = AutoConfig.for_model(
        "llama",
        hidden_size=m["d_model"],
        num_hidden_layers=m["n_layers"],
        num_attention_heads=m["n_heads"],
        num_key_value_heads=m.get("n_kv_heads", m["n_heads"]),
        intermediate_size=m["ffn_hidden_dim"],
        max_position_embeddings=m["max_seq_len"],
        vocab_size=m["vocab_size"],
        rms_norm_eps=m.get("norm_eps", 1e-5),
    )
    model = AutoModelForCausalLM.from_config(hf_cfg)
    state = torch.load(Path(ckpt_dir) / "model.pt", map_location="cpu")
    model.load_state_dict(state)
    model = model.to(device=device, dtype=torch.bfloat16)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--model-cfg",   required=True, help="Path to model architecture yaml")
    parser.add_argument("--condition",   required=True)
    parser.add_argument("--scale",       type=int, required=True)
    parser.add_argument("--seed",        type=int, required=True)
    parser.add_argument("--scratch",     default=os.environ.get("SCRATCH", "/scratch/as5760/noise-hallucination"))
    parser.add_argument("--config",      default="configs/eval/benchmarks.yaml")
    parser.add_argument("--claim-config",default="configs/eval/claim_extraction.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        eval_cfg = yaml.safe_load(f)

    results_dir = Path(args.scratch) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"{args.condition}_s{args.seed}_{args.scale}.jsonl"

    # Load model from raw checkpoint
    print(f"Loading model from {args.checkpoint}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, args.model_cfg, device)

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
            # Use reference answer as evidence where available (TruthfulQA, TriviaQA, HaluEval).
            # FActScore has no reference, so evidence stays empty (claims labeled undecidable).
            ref = gen.get("reference") or gen.get("gold_answer") or ""
            source_id = f"{gen.get('benchmark', 'unknown')}:{gen.get('question', gen.get('entity', ''))[:60]}"
            evidence = [(ref, source_id)] if ref.strip() else []
            evidence_for_claims = [evidence for _ in claims]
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
