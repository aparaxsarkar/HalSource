"""
dclm_dataset.py — PyTorch Dataset over pre-tokenized .npy shard files.

Each shard is a uint16 numpy array of shape [n_sequences, seq_len].
The dataset iterates sequences in order within each shard, shards in manifest order.
For multi-GPU training, use DistributedSampler — do NOT pass shuffle=True
(sequences within a doc should remain contiguous across workers).
"""
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset


class ShardedTokenDataset(IterableDataset):
    """
    Iterable dataset streaming over .npy tokenized shards.

    Compatible with open_lm's data pipeline expectations.
    Supports distributed training: each worker processes a non-overlapping
    subset of shards.
    """

    def __init__(
        self,
        tokenized_dir: str,
        seq_len: int = 2048,
        max_tokens: int | None = None,
    ):
        super().__init__()
        self.tokenized_dir = Path(tokenized_dir)
        self.seq_len = seq_len
        self.max_tokens = max_tokens

        # Load manifest if available, otherwise glob all .npy files
        manifest_path = self.tokenized_dir / "tokenization_manifest.jsonl"
        if manifest_path.exists():
            with open(manifest_path) as f:
                self.shards = [
                    self.tokenized_dir / json.loads(line)["output"]
                    for line in f
                ]
        else:
            self.shards = sorted(self.tokenized_dir.glob("*.npy"))

        if not self.shards:
            raise FileNotFoundError(f"No tokenized shards found in {tokenized_dir}")

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        shards = self._get_worker_shards(worker_info)

        tokens_yielded = 0
        for shard_path in shards:
            arr = np.load(str(shard_path), mmap_mode="r")
            if arr.ndim == 1:
                # Flatten 1D arrays into sequences
                n_seqs = len(arr) // self.seq_len
                arr = arr[: n_seqs * self.seq_len].reshape(n_seqs, self.seq_len)

            for seq in arr:
                tokens = torch.tensor(seq.astype(np.int64), dtype=torch.long)
                # Causal LM: input is [:-1], target is [1:]
                yield {
                    "input_ids": tokens[:-1],
                    "labels": tokens[1:],
                }
                tokens_yielded += self.seq_len
                if self.max_tokens and tokens_yielded >= self.max_tokens:
                    return

    def _get_worker_shards(self, worker_info) -> list[Path]:
        if worker_info is None:
            return self.shards
        total_workers = worker_info.num_workers
        worker_id = worker_info.id
        return [s for i, s in enumerate(self.shards) if i % total_workers == worker_id]

    def approx_total_tokens(self) -> int:
        """Estimate total tokens by reading manifest stats (fast, no full scan)."""
        manifest_path = self.tokenized_dir / "tokenization_manifest.jsonl"
        if not manifest_path.exists():
            return 0
        total = 0
        with open(manifest_path) as f:
            for line in f:
                row = json.loads(line)
                total += row.get("n_tokens", 0)
        return total
