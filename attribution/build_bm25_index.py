"""
build_bm25_index.py — build a BM25 index over the used training subset.

Reads shards listed in the run manifest (not all of DCLM — only the used subset).
Serializes the index + doc store to disk for reuse.

Usage:
    python attribution/build_bm25_index.py \
        --manifest manifests/dclm_pool_shards.tsv \
        --data-dir $SCRATCH/data/pool/raw \
        --output   $SCRATCH/indices/bm25/pool
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi
from tqdm import tqdm


def tokenize_for_bm25(text: str) -> list[str]:
    return text.lower().split()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-docs", type=int, default=None,
                        help="Limit docs for pilot testing")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read manifest to get list of shards used for this condition
    shards = []
    with open(args.manifest) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("shard_id", "").startswith("#"):
                continue
            shards.append(row["filename"])

    # Load all documents
    corpus: list[list[str]] = []
    doc_store: list[dict] = []   # {shard, line, text_preview}

    for shard_name in tqdm(shards, desc="Loading corpus"):
        shard_path = data_dir / shard_name
        if not shard_path.exists():
            continue
        with open(shard_path) as f:
            for line_no, line in enumerate(f):
                if args.max_docs and len(corpus) >= args.max_docs:
                    break
                try:
                    doc = json.loads(line)
                    text = doc.get("text", "")
                    tokens = tokenize_for_bm25(text)
                    corpus.append(tokens)
                    doc_store.append({
                        "shard": shard_name,
                        "line": line_no,
                        "text_preview": text[:300],
                    })
                except Exception:
                    continue

    print(f"Indexed {len(corpus):,} documents. Building BM25...")
    bm25 = BM25Okapi(corpus)

    # Save index and doc store
    with open(output_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    with open(output_dir / "doc_store.jsonl", "w") as f:
        for doc in doc_store:
            f.write(json.dumps(doc) + "\n")

    print(f"BM25 index saved to {output_dir}")


if __name__ == "__main__":
    main()
