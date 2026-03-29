"""shard_stats.py — report token counts and sequence length distributions per shard."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Print tokenized shard statistics")
    parser.add_argument("--tokenized-dir", required=True)
    args = parser.parse_args()

    tokenized_dir = Path(args.tokenized_dir)
    shards = sorted(tokenized_dir.glob("*.npy"))

    total_seqs = 0
    total_tokens = 0

    print(f"{'Shard':<45} {'Seqs':>8} {'Tokens':>12} {'GB':>6}")
    print("-" * 75)

    for shard in shards:
        arr = np.load(str(shard), mmap_mode="r")
        n_seqs, seq_len = arr.shape if arr.ndim == 2 else (len(arr), 0)
        n_tokens = n_seqs * seq_len
        gb = arr.nbytes / 1e9
        print(f"{shard.name:<45} {n_seqs:>8,} {n_tokens:>12,} {gb:>6.2f}")
        total_seqs += n_seqs
        total_tokens += n_tokens

    print("-" * 75)
    print(f"{'TOTAL':<45} {total_seqs:>8,} {total_tokens:>12,}")
    print(f"\nTotal tokens: {total_tokens / 1e9:.2f}B")


if __name__ == "__main__":
    main()
