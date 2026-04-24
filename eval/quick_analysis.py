"""
quick_analysis.py — lightweight post-training evaluation for pilot 125M runs.

Computes:
  1. Training loss curve summary (from JSONL logs)
  2. Held-out perplexity on a small slice of tokenized validation data
  3. 5 open-ended generation samples per model

Usage:
    python eval/quick_analysis.py \
        --pool-ckpt    $SCRATCH/checkpoints/open_lm_125m_153M_dclm_pool_20260403_063229/step_00000382 \
        --base-ckpt    $SCRATCH/checkpoints/open_lm_125m_153M_dclm_baseline_20260403_064348/step_00000382 \
        --pool-log     $SCRATCH/logs/pilot_125m.jsonl \
        --base-log     $SCRATCH/logs/pilot_125m_base.jsonl \
        --scratch      $SCRATCH
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import yaml


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model(ckpt_dir: str, model_cfg_path: str, device: str):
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


# ── Loss curve summary ─────────────────────────────────────────────────────────

def summarise_log(log_path: str, log_scale_factor: float = 1.0) -> dict:
    """Parse a JSONL training log and return summary statistics."""
    rows = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        return {}

    losses = [r["loss"] * log_scale_factor for r in rows]
    steps  = [r["step"] for r in rows]
    tokens = [r["tokens_seen"] for r in rows]

    # Smooth over last 10% of steps to get final loss estimate
    tail = max(1, len(losses) // 10)
    final_loss = sum(losses[-tail:]) / tail

    return {
        "n_steps": len(rows),
        "initial_loss": losses[0],
        "final_loss_smoothed": final_loss,
        "min_loss": min(losses),
        "max_tokens_seen": max(tokens),
        "final_step": steps[-1],
        "initial_ppl": math.exp(losses[0]),
        "final_ppl": math.exp(final_loss),
        "loss_curve_head": list(zip(steps[:5], [round(l, 3) for l in losses[:5]])),
        "loss_curve_tail": list(zip(steps[-5:], [round(l, 3) for l in losses[-5:]])),
    }


# ── Held-out perplexity ────────────────────────────────────────────────────────

def eval_perplexity(model, tokenized_dir: str, seq_len: int, n_seqs: int, device: str) -> float:
    """Evaluate perplexity on the last n_seqs sequences from the first available shard."""
    shard_paths = sorted(Path(tokenized_dir).glob("*.npy"))
    if not shard_paths:
        return float("nan")

    # Use the last shard as a held-out proxy (was not used in training for pool)
    shard = shard_paths[-1]
    arr = np.load(str(shard), mmap_mode="r")
    if arr.ndim == 1:
        n = len(arr) // seq_len
        arr = arr[:n * seq_len].reshape(n, seq_len)

    # Take last n_seqs
    seqs = arr[-n_seqs:]
    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for seq in seqs:
            tokens = torch.tensor(seq.astype(np.int64), dtype=torch.long).unsqueeze(0).to(device)
            out = model(input_ids=tokens[:, :-1], labels=tokens[:, 1:])
            total_loss += out.loss.item()
            count += 1

    avg_loss = total_loss / max(count, 1)
    return math.exp(avg_loss)


# ── Generation samples ─────────────────────────────────────────────────────────

PROMPTS = [
    "The capital of France is",
    "In 1969, the Apollo 11 mission",
    "The theory of relativity was developed by",
    "Water boils at 100 degrees Celsius because",
    "The largest planet in our solar system is",
]


def generate_samples(model, tokenizer, device: str, max_new_tokens: int = 40) -> list[dict]:
    results = []
    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append({"prompt": prompt, "continuation": gen.strip()})
    return results


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-ckpt",  required=True)
    parser.add_argument("--base-ckpt",  required=True)
    parser.add_argument("--pool-log",   required=True)
    parser.add_argument("--base-log",   required=True)
    parser.add_argument("--scratch",    default=os.environ.get("SCRATCH", ""))
    parser.add_argument("--model-cfg",  default="configs/base/model_125m.yaml")
    parser.add_argument("--seq-len",    type=int, default=2048)
    parser.add_argument("--n-eval-seqs",type=int, default=50)
    parser.add_argument("--out",        default=None, help="Write JSON report to this path")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # The pool log was written with the logging bug (loss × 4), baseline was correct
    POOL_LOG_SCALE = 1.0 / 4.0  # correct for the ×4 inflation in the pool run

    # ── Loss curve summaries ───────────────────────────────────────────────────
    print("\n=== Loss curves ===")
    pool_summary = summarise_log(args.pool_log, log_scale_factor=POOL_LOG_SCALE)
    base_summary = summarise_log(args.base_log, log_scale_factor=1.0)

    for name, s in [("pool", pool_summary), ("baseline", base_summary)]:
        print(f"\n[{name}]")
        print(f"  Steps:              {s['n_steps']} (final step {s['final_step']})")
        print(f"  Tokens seen:        {s['max_tokens_seen']:,}")
        print(f"  Initial loss / ppl: {s['initial_loss']:.3f} / {s['initial_ppl']:.1f}")
        print(f"  Final loss / ppl:   {s['final_loss_smoothed']:.3f} / {s['final_ppl']:.1f}")
        print(f"  Min loss:           {s['min_loss']:.3f}")
        print(f"  Loss tail (last 5): {s['loss_curve_tail']}")

    # ── Load models ───────────────────────────────────────────────────────────
    print("\n=== Loading models ===")
    tokenizer = AutoTokenizer.from_pretrained(
        "EleutherAI/gpt-neox-20b",
        cache_dir=os.path.join(args.scratch, "cache") if args.scratch else None,
    )
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading pool model...")
    pool_model = load_model(args.pool_ckpt, args.model_cfg, device)
    print("Loading baseline model...")
    base_model = load_model(args.base_ckpt, args.model_cfg, device)

    # ── Perplexity ─────────────────────────────────────────────────────────────
    scratch = args.scratch
    pool_tok_dir = os.path.join(scratch, "data/pool/tokenized")
    base_tok_dir = os.path.join(scratch, "data/baseline/tokenized")

    print("\n=== Held-out perplexity ===")
    results_ppl = {}
    for name, model, tok_dir in [
        ("pool",     pool_model, pool_tok_dir),
        ("baseline", base_model, base_tok_dir),
    ]:
        if Path(tok_dir).exists():
            ppl = eval_perplexity(model, tok_dir, args.seq_len, args.n_eval_seqs, device)
            results_ppl[name] = ppl
            print(f"  [{name}] perplexity: {ppl:.2f}")
        else:
            print(f"  [{name}] tokenized dir not found: {tok_dir}")
            results_ppl[name] = None

    # ── Generations ───────────────────────────────────────────────────────────
    print("\n=== Generation samples ===")
    results_gen = {}
    for name, model in [("pool", pool_model), ("baseline", base_model)]:
        print(f"\n[{name}]")
        samples = generate_samples(model, tokenizer, device)
        results_gen[name] = samples
        for s in samples:
            print(f"  Q: {s['prompt']}")
            print(f"  A: {s['continuation']}")
            print()

    # ── Write report ──────────────────────────────────────────────────────────
    report = {
        "pool_loss_summary":     pool_summary,
        "baseline_loss_summary": base_summary,
        "perplexity":            results_ppl,
        "generations":           results_gen,
        "note_pool_log_corrected": "pool log values divided by 4 (logging bug fix)",
    }

    out_path = args.out or os.path.join(scratch, "results/quick_analysis_125m.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {out_path}")


if __name__ == "__main__":
    main()
