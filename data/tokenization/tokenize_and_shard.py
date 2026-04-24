"""
tokenize_and_shard.py — tokenize JSONL shards and write .npy token arrays.

Reads JSONL files (one doc per line, "text" field), tokenizes with GPT-NeoX tokenizer,
packs sequences to max_seq_len, writes output as numpy uint16 arrays.
Records per-shard stats in a manifest.

Usage:
    python data/tokenization/tokenize_and_shard.py \
        --input-dir  $SCRATCH/data/pool/raw \
        --output-dir $SCRATCH/data/pool/tokenized \
        --config     configs/data/tokenizer.yaml \
        --max-tokens 10_000_000_000
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm
from transformers import AutoTokenizer


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def tokenize_shard(
    shard_path: str,
    tokenizer: AutoTokenizer,
    seq_len: int,
    max_tokens: int | None = None,
) -> tuple[np.ndarray, int]:
    """
    Tokenize all documents in a JSONL shard, pack into sequences of length seq_len.

    Returns:
        (packed_tokens: uint16 array of shape [n_seqs, seq_len], total_tokens: int)
    """
    eos_id = tokenizer.eos_token_id or 0
    buffer: list[int] = []
    sequences: list[list[int]] = []
    total_tokens = 0

    with open(shard_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
                text = doc.get("text", "")
            except (json.JSONDecodeError, KeyError):
                continue

            ids = tokenizer.encode(text, add_special_tokens=False)
            ids.append(eos_id)
            buffer.extend(ids)
            total_tokens += len(ids)

            # Drain buffer into full sequences
            while len(buffer) >= seq_len:
                sequences.append(buffer[:seq_len])
                buffer = buffer[seq_len:]

            if max_tokens and total_tokens >= max_tokens:
                break

    if not sequences:
        return np.array([], dtype=np.uint16), 0

    arr = np.array(sequences, dtype=np.uint16)
    return arr, total_tokens


def main():
    parser = argparse.ArgumentParser(description="Tokenize DCLM shards to .npy format")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default="configs/data/tokenizer.yaml")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Stop after accumulating this many tokens (for staged budgets)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    config = load_config(args.config)
    tok_config = config["tokenizer"]

    cache_dir = tok_config.get("cache_dir", None)
    if cache_dir:
        cache_dir = os.path.expandvars(cache_dir)

    print(f"Loading tokenizer: {tok_config['hf_name']}")
    tokenizer = AutoTokenizer.from_pretrained(
        tok_config["hf_name"],
        cache_dir=cache_dir,
        use_fast=True,
    )

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(input_dir.glob("*.jsonl"))
    if not shards:
        print(f"No .jsonl shards found in {input_dir}")
        sys.exit(1)

    manifest_rows = []
    total_tokens_so_far = 0

    for shard_path in tqdm(shards, desc="Tokenizing"):
        remaining = None
        if args.max_tokens:
            remaining = args.max_tokens - total_tokens_so_far
            if remaining <= 0:
                break

        out_path = output_dir / (shard_path.stem + ".npy")
        if out_path.exists():
            # Resume: count existing tokens toward budget without re-tokenizing
            n_sequences = np.load(str(out_path), mmap_mode='r').shape[0]
            n_tokens = n_sequences * args.seq_len
            total_tokens_so_far += n_tokens
            manifest_rows.append({
                "shard": shard_path.name,
                "output": out_path.name,
                "n_sequences": n_sequences,
                "n_tokens": n_tokens,
            })
            continue

        arr, n_tokens = tokenize_shard(
            str(shard_path), tokenizer, args.seq_len, max_tokens=remaining
        )

        if arr.size == 0:
            continue

        np.save(str(out_path), arr)

        total_tokens_so_far += n_tokens
        manifest_rows.append({
            "shard": shard_path.name,
            "output": out_path.name,
            "n_sequences": len(arr),
            "n_tokens": n_tokens,
        })

        if args.max_tokens and total_tokens_so_far >= args.max_tokens:
            print(f"Reached token budget ({args.max_tokens:,}). Stopping.")
            break

    # Write tokenization manifest
    manifest_path = output_dir / "tokenization_manifest.jsonl"
    with open(manifest_path, "w") as f:
        for row in manifest_rows:
            f.write(json.dumps(row) + "\n")

    print(f"\nDone. {total_tokens_so_far:,} tokens across {len(manifest_rows)} shards.")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
