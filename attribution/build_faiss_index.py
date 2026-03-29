"""
build_faiss_index.py — build a dense FAISS index over the used training subset.

Reads the doc_store written by build_bm25_index.py (to reuse the same doc IDs),
embeds documents using sentence-transformers, and writes an IVFFlat FAISS index.

Usage:
    python attribution/build_faiss_index.py \
        --doc-store   $SCRATCH/indices/bm25/pool/doc_store.jsonl \
        --output      $SCRATCH/indices/faiss/pool \
        --config      configs/attribution/faiss.yaml
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np
import yaml
from tqdm import tqdm

from attribution.embedder import Embedder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-store", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default="configs/attribution/faiss.yaml")
    args = parser.parse_args()

    scratch = os.environ.get("SCRATCH", "/scratch/as5760/noise-hallucination")
    with open(args.config) as f:
        config = yaml.safe_load(f)["faiss"]

    cache_dir = config.get("cache_dir", os.path.join(scratch, "cache")).replace("${SCRATCH}", scratch)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load doc store
    docs: list[str] = []
    with open(args.doc_store) as f:
        for line in tqdm(f, desc="Loading doc store"):
            doc = json.loads(line)
            docs.append(doc["text_preview"])

    print(f"Embedding {len(docs):,} documents...")
    embedder = Embedder(
        model_name=config["embedding_model"],
        cache_dir=cache_dir,
        batch_size=512,
    )
    embeddings = embedder.encode(docs, show_progress=True)

    dim = embedder.dim
    nlist = min(config.get("nlist", 1024), len(docs) // 10)  # at least 10 docs per centroid

    print(f"Building IVFFlat index (dim={dim}, nlist={nlist})...")
    quantizer = faiss.IndexFlatIP(dim)   # inner product (L2-normalized = cosine)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

    # GPU-accelerate index building if available
    if config.get("use_gpu", True):
        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, config.get("gpu_id", 0), index)
        except Exception:
            print("GPU FAISS unavailable, falling back to CPU.")

    index.train(embeddings)
    index.add(embeddings)
    index.nprobe = config.get("nprobe", 64)

    # Convert back to CPU for saving
    if hasattr(index, "index"):  # was on GPU
        index = faiss.index_gpu_to_cpu(index)

    faiss.write_index(index, str(output_dir / "index.faiss"))
    print(f"FAISS index saved to {output_dir} ({index.ntotal:,} vectors)")


if __name__ == "__main__":
    main()
