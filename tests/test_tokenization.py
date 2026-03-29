"""Unit tests for tokenization pipeline."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


class TestTokenizeAndShard:
    def test_tokenizes_shard(self, tiny_jsonl_shard, tmp_dir):
        """Test that tokenization produces .npy files with correct shapes."""
        from data.tokenization.tokenize_and_shard import tokenize_shard

        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.side_effect = lambda text, **kw: list(range(min(len(text.split()) * 3, 200)))
        mock_tokenizer.eos_token_id = 0

        arr, n_tokens = tokenize_shard(
            str(tiny_jsonl_shard),
            tokenizer=mock_tokenizer,
            seq_len=64,
        )

        assert arr.ndim == 2
        assert arr.shape[1] == 64
        assert n_tokens > 0
        assert arr.dtype == np.uint16

    def test_respects_max_tokens(self, tiny_jsonl_shard, tmp_dir):
        """tokenize_shard should stop after reaching max_tokens."""
        from data.tokenization.tokenize_and_shard import tokenize_shard

        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.side_effect = lambda text, **kw: [1] * 100
        mock_tokenizer.eos_token_id = 0

        arr, n_tokens = tokenize_shard(
            str(tiny_jsonl_shard),
            tokenizer=mock_tokenizer,
            seq_len=64,
            max_tokens=300,
        )
        assert n_tokens <= 400  # Allow slight overshoot per-doc


class TestShardDataset:
    def test_iterates_sequences(self, tmp_dir):
        """ShardedTokenDataset should yield input_ids and labels tensors."""
        import torch
        from training.data_loader.dclm_dataset import ShardedTokenDataset

        # Create a fake .npy shard
        seq_len = 16
        n_seqs = 10
        arr = np.random.randint(0, 1000, size=(n_seqs, seq_len), dtype=np.uint16)
        shard_path = tmp_dir / "test.npy"
        np.save(str(shard_path), arr)

        # Write a manifest
        manifest = tmp_dir / "tokenization_manifest.jsonl"
        with open(manifest, "w") as f:
            f.write(json.dumps({"output": "test.npy", "n_tokens": n_seqs * seq_len}) + "\n")

        dataset = ShardedTokenDataset(str(tmp_dir), seq_len=seq_len)
        samples = list(dataset)

        assert len(samples) == n_seqs
        assert all("input_ids" in s and "labels" in s for s in samples)
        assert all(s["input_ids"].shape == torch.Size([seq_len - 1]) for s in samples)
