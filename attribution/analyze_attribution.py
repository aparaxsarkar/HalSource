"""
analyze_attribution.py — classify hallucinated claims by their attribution pattern.

Categories (from ARCHITECTURE.md):
  world_false_train_supported   — model learned a wrong fact from training data
  world_false_train_contradicted — training was internally inconsistent
  unsupported_no_source         — confabulation with no training-data anchor
  undecidable                   — insufficient evidence to classify

Usage:
    python attribution/analyze_attribution.py \
        --attribution $SCRATCH/results/pool_10b_s42_attribution.jsonl \
        --output      $SCRATCH/results/pool_10b_s42_attribution_classified.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


WORLD_FALSE_LABELS = {"contradicted", "unsupported"}  # claim label from NLI labeler


def classify(claim_row: dict) -> str:
    """
    Classify a claim based on:
    - claim_label: NLI verdict against Wikipedia (supported/contradicted/undecidable)
    - retrieved_docs: top-k training documents retrieved for this claim
    """
    claim_label = claim_row.get("label", "undecidable")
    retrieved_docs = claim_row.get("retrieved_docs", [])

    # A claim is "world_false" if it is not supported by Wikipedia
    world_false = claim_label in WORLD_FALSE_LABELS

    if not retrieved_docs:
        if world_false:
            return "unsupported_no_source"
        return "undecidable"

    # Check if the top retrieved training document is relevant (score threshold)
    top_doc = retrieved_docs[0]
    high_confidence_retrieval = top_doc["faiss_score"] > 0.7

    if not high_confidence_retrieval:
        if world_false:
            return "unsupported_no_source"
        return "undecidable"

    if world_false:
        # Training document is highly similar to the claim (likely source of wrong belief)
        return "world_false_train_supported"
    else:
        # Claim is supported by Wikipedia but not by training data — contradiction
        return "world_false_train_contradicted"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attribution", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    counts = Counter()
    with open(args.attribution) as fin, open(args.output, "w") as fout:
        for line in fin:
            row = json.loads(line)
            category = classify(row)
            row["attribution_category"] = category
            counts[category] += 1
            fout.write(json.dumps(row) + "\n")

    total = sum(counts.values())
    print("\nAttribution category distribution:")
    for cat, count in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {cat:<40} {count:>6} ({count/max(total,1)*100:.1f}%)")
    print(f"  {'TOTAL':<40} {total:>6}")
    print(f"\nClassified results written to {args.output}")


if __name__ == "__main__":
    main()
