"""
check_contamination.py — n-gram overlap between eval benchmarks and training corpus.

Run BEFORE any training job. Flags training documents that share n-gram overlap
with evaluation benchmark questions/answers.

Usage:
    python eval/contamination/check_contamination.py \
        --training-dir  $SCRATCH/data/pool/raw \
        --output        $SCRATCH/manifests/contamination_flags.tsv
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import yaml
from datasets import load_dataset
from tqdm import tqdm


def build_ngrams(text: str, n: int) -> set[str]:
    tokens = text.lower().split()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def load_benchmark_ngrams(benchmark_names: list[str], n: int) -> set[str]:
    """Extract all n-grams from benchmark questions and answers."""
    all_ngrams: set[str] = set()

    for name in benchmark_names:
        print(f"  Loading benchmark: {name}")
        try:
            if name == "truthfulqa":
                ds = load_dataset("truthful_qa", "generation", split="validation")
                for ex in ds:
                    all_ngrams |= build_ngrams(ex["question"], n)
                    for ans in ex.get("correct_answers", []):
                        all_ngrams |= build_ngrams(ans, n)

            elif name == "triviaqa":
                ds = load_dataset("trivia_qa", "rc.nocontext", split="validation")
                for ex in ds:
                    all_ngrams |= build_ngrams(ex["question"], n)
                    all_ngrams |= build_ngrams(ex["answer"]["value"], n)

            elif name == "halueval":
                for subset in ["qa", "dialogue", "summarization"]:
                    try:
                        ds = load_dataset("pminervini/HaluEval", subset, split="data")
                        for ex in ds:
                            for field in ex.values():
                                if isinstance(field, str):
                                    all_ngrams |= build_ngrams(field, n)
                    except Exception:
                        pass

        except Exception as e:
            print(f"  WARNING: Failed to load {name}: {e}")

    return all_ngrams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-dir", required=True)
    parser.add_argument("--config", default="configs/eval/contamination.yaml")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)["contamination"]

    n = config["ngram_size"]
    threshold = config["overlap_threshold"]
    benchmark_names = config["check_benchmarks"]

    print(f"Building {n}-gram set from {len(benchmark_names)} benchmarks...")
    benchmark_ngrams = load_benchmark_ngrams(benchmark_names, n)
    print(f"  {len(benchmark_ngrams):,} benchmark n-grams loaded.")

    training_dir = Path(args.training_dir)
    shards = sorted(training_dir.glob("*.jsonl"))
    output = args.output or os.path.join(args.training_dir, "contamination_flags.tsv")

    flagged_total = 0
    total_docs = 0

    with open(output, "w") as fout:
        fout.write("shard\tline\toverlap_count\toverlap_fraction\n")

        for shard in tqdm(shards, desc="Checking contamination"):
            with open(shard) as f:
                for line_no, line in enumerate(f):
                    total_docs += 1
                    try:
                        doc = json.loads(line)
                        text = doc.get("text", "")
                    except Exception:
                        continue

                    doc_ngrams = build_ngrams(text, n)
                    overlap = len(doc_ngrams & benchmark_ngrams)
                    overlap_frac = overlap / max(len(doc_ngrams), 1)

                    if overlap_frac > threshold:
                        flagged_total += 1
                        fout.write(f"{shard.name}\t{line_no}\t{overlap}\t{overlap_frac:.4f}\n")

    print(f"\nContamination check complete.")
    print(f"  Total docs checked: {total_docs:,}")
    print(f"  Flagged docs: {flagged_total:,} ({flagged_total / max(total_docs, 1) * 100:.2f}%)")
    print(f"  Output: {output}")


if __name__ == "__main__":
    main()
