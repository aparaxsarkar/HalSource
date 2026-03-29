"""Tests for attribution pipeline — build tiny index, retrieve, check recall."""
import json
import pickle
from pathlib import Path

import numpy as np
import pytest


class TestBM25Index:
    def test_build_and_retrieve(self, tiny_corpus_dir, tmp_dir):
        """Build a BM25 index over tiny corpus and check retrieval."""
        from rank_bm25 import BM25Okapi

        # Load corpus
        docs = []
        for shard in sorted(tiny_corpus_dir.glob("*.jsonl")):
            with open(shard) as f:
                for line in f:
                    doc = json.loads(line)
                    docs.append(doc["text"].lower().split())

        bm25 = BM25Okapi(docs)
        query = "Einstein relativity".lower().split()
        scores = bm25.get_scores(query)
        top_idx = scores.argsort()[::-1][0]

        # The top result should be Einstein-related
        top_doc = docs[top_idx]
        assert any("einstein" in token.lower() for token in top_doc)

    def test_query_returns_scores_for_all_docs(self, tiny_corpus_dir, tmp_dir):
        from rank_bm25 import BM25Okapi

        docs = [["the", "cat", "sat"], ["the", "dog", "ran"], ["a", "bird", "flew"]]
        bm25 = BM25Okapi(docs)
        scores = bm25.get_scores(["cat"])
        assert len(scores) == len(docs)


class TestCascadeStats:
    def test_cascade_stats_computation(self, tmp_dir):
        """Test cascade statistics with known input."""
        import json
        from cascade.cascade_stats import cohens_h

        # Test Cohen's h
        h = cohens_h(0.8, 0.4)
        assert h > 0
        assert abs(h) > 0.1  # should be a large effect

        h_zero = cohens_h(0.5, 0.5)
        assert abs(h_zero) < 1e-6

    def test_full_cascade_pipeline(self, tmp_dir):
        """End-to-end test with synthetic sequence data."""
        sequences_file = tmp_dir / "sequences.jsonl"
        output_file = tmp_dir / "stats.json"

        # Write synthetic sequence: 10 responses, each with 5 claims
        # Pattern: claim[0] hallucinated → subsequent claims also hallucinated
        with open(sequences_file, "w") as f:
            for resp_id in range(10):
                for pos in range(5):
                    label = "contradicted" if pos > 0 else "supported"
                    row = {
                        "response_id": str(resp_id),
                        "position": pos,
                        "n_claims_in_response": 5,
                        "claim": f"Claim {pos}",
                        "label": label,
                        "entailment_score": 0.1,
                        "evidence_snippet": "",
                        "condition": "test",
                        "seed": 42,
                        "decoding": "greedy",
                    }
                    f.write(json.dumps(row) + "\n")

        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "cascade/cascade_stats.py",
             "--sequences", str(sequences_file),
             "--output", str(output_file)],
            capture_output=True, text=True
        )
        assert result.returncode == 0
        with open(output_file) as f:
            stats = json.load(f)
        assert "hallucination_rate_by_position" in stats
        assert stats["n_responses"] == 10
