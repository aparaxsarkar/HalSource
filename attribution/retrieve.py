"""
retrieve.py — two-stage attribution retrieval: BM25 → FAISS rerank.

For each hallucinated claim, retrieves the top-k training documents most likely
to have planted that belief. Returns (doc_text, doc_id, score) tuples.

Usage:
    python attribution/retrieve.py \
        --claims     $SCRATCH/results/pool_10b_s42_claims.jsonl \
        --bm25-dir   $SCRATCH/indices/bm25/pool \
        --faiss-dir  $SCRATCH/indices/faiss/pool \
        --output     $SCRATCH/results/pool_10b_s42_attribution.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import yaml
from tqdm import tqdm

from attribution.embedder import Embedder


@dataclass
class RetrievedDoc:
    doc_id: int
    shard: str
    line: int
    text_preview: str
    bm25_rank: int
    faiss_score: float


def load_bm25(bm25_dir: str):
    with open(os.path.join(bm25_dir, "bm25.pkl"), "rb") as f:
        bm25 = pickle.load(f)
    doc_store = []
    with open(os.path.join(bm25_dir, "doc_store.jsonl")) as f:
        for line in f:
            doc_store.append(json.loads(line))
    return bm25, doc_store


def load_faiss(faiss_dir: str, nprobe: int = 64):
    index = faiss.read_index(os.path.join(faiss_dir, "index.faiss"))
    index.nprobe = nprobe
    return index


def retrieve(
    claim: str,
    bm25,
    doc_store: list[dict],
    faiss_index,
    embedder: Embedder,
    bm25_top_k: int = 50,
    final_top_k: int = 10,
) -> list[RetrievedDoc]:
    # Stage 1: BM25 candidate retrieval
    query_tokens = claim.lower().split()
    bm25_scores = bm25.get_scores(query_tokens)
    bm25_top_ids = bm25_scores.argsort()[::-1][:bm25_top_k].tolist()

    if not bm25_top_ids:
        return []

    # Stage 2: FAISS rerank
    candidate_texts = [doc_store[i]["text_preview"] for i in bm25_top_ids]
    candidate_embeddings = embedder.encode(candidate_texts)
    query_embedding = embedder.encode([claim])

    scores = (candidate_embeddings @ query_embedding.T).squeeze()
    if scores.ndim == 0:
        scores = np.array([float(scores)])
    top_reranked = scores.argsort()[::-1][:final_top_k]

    results = []
    for rank, idx in enumerate(top_reranked):
        doc_id = bm25_top_ids[idx]
        results.append(RetrievedDoc(
            doc_id=doc_id,
            shard=doc_store[doc_id]["shard"],
            line=doc_store[doc_id]["line"],
            text_preview=doc_store[doc_id]["text_preview"],
            bm25_rank=bm25_top_ids.index(doc_id),
            faiss_score=float(scores[idx]),
        ))

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", required=True, help="JSONL with hallucinated claims")
    parser.add_argument("--bm25-dir", required=True)
    parser.add_argument("--faiss-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/attribution/faiss.yaml")
    args = parser.parse_args()

    scratch = os.environ.get("SCRATCH", "/scratch/as5760/noise-hallucination")
    with open(args.config) as f:
        config = yaml.safe_load(f)

    print("Loading indices...")
    bm25, doc_store = load_bm25(args.bm25_dir)
    faiss_index = load_faiss(args.faiss_dir, nprobe=config["faiss"].get("nprobe", 64))
    embedder = Embedder(
        model_name=config["faiss"]["embedding_model"],
        cache_dir=config["faiss"].get("cache_dir", "").replace("${SCRATCH}", scratch),
    )

    claims = []
    with open(args.claims) as f:
        for line in f:
            claims.append(json.loads(line))

    print(f"Retrieving attribution for {len(claims)} claims...")
    with open(args.output, "w") as fout:
        for claim_row in tqdm(claims):
            claim_text = claim_row.get("claim", "")
            if not claim_text:
                continue
            retrieved = retrieve(
                claim_text, bm25, doc_store, faiss_index, embedder,
                bm25_top_k=config["bm25"]["top_k"],
                final_top_k=config["faiss"]["top_k"],
            )
            out_row = {
                **claim_row,
                "retrieved_docs": [asdict(r) for r in retrieved],
            }
            fout.write(json.dumps(out_row) + "\n")

    print(f"Attribution results written to {args.output}")


if __name__ == "__main__":
    main()
