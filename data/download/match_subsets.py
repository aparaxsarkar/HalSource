"""
match_subsets.py — build matched Pool/Baseline shard manifests.

For each Baseline shard, find a Pool shard with matching marginal distributions
over domain (URL TLD), document length bucket, and publication year.
This controls for domain/style confounding in the Pool vs Baseline comparison.

Usage:
    python data/download/match_subsets.py \
        --scratch $SCRATCH \
        --target-tokens 10_000_000_000
"""
import argparse
import json
import os
import re
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional
import csv

from tqdm import tqdm


LENGTH_BUCKETS = {"short": (0, 300), "medium": (300, 1500), "long": (1500, float("inf"))}


def length_bucket(text: str) -> str:
    n = len(text.split())
    for bucket, (lo, hi) in LENGTH_BUCKETS.items():
        if lo <= n < hi:
            return bucket
    return "long"


def extract_year(text: str) -> Optional[int]:
    """Heuristically extract the most prominent 4-digit year in a document."""
    years = re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", text)
    if not years:
        return None
    counts = Counter(int(y) for y in years)
    return counts.most_common(1)[0][0]


def extract_tld(text: str) -> str:
    """Extract TLD from URLs in document, or return 'unknown'."""
    urls = re.findall(r"https?://[^\s/]+", text)
    tlds = []
    for url in urls:
        parts = url.rstrip("/").split(".")
        if len(parts) >= 2:
            tlds.append(parts[-1].lower()[:6])
    if not tlds:
        return "unknown"
    return Counter(tlds).most_common(1)[0][0]


def profile_shard(shard_path: Path, max_docs: int = 5000) -> dict:
    """Compute domain/year/length distribution for a shard (sample first max_docs)."""
    tlds, years, lengths = Counter(), Counter(), Counter()
    n = 0
    with open(shard_path) as f:
        for line in f:
            if n >= max_docs:
                break
            try:
                doc = json.loads(line)
                text = doc.get("text", "")
                tlds[extract_tld(text)] += 1
                y = extract_year(text)
                years[str(y) if y else "unknown"] += 1
                lengths[length_bucket(text)] += 1
                n += 1
            except (json.JSONDecodeError, KeyError):
                continue
    total = max(n, 1)
    return {
        "domain_dist": {k: v / total for k, v in tlds.most_common(5)},
        "year_dist": {k: v / total for k, v in years.most_common(5)},
        "length_dist": {k: v / total for k, v in lengths.items()},
        "n_sampled": n,
    }


def distribution_distance(a: dict, b: dict) -> float:
    """L1 distance between two distribution dicts (ignoring missing keys)."""
    all_keys = set(a) | set(b)
    return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in all_keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", default=os.environ.get("SCRATCH", "/scratch/as5760/noise-hallucination"))
    parser.add_argument("--target-tokens", type=int, default=10_000_000_000)
    args = parser.parse_args()

    scratch = Path(args.scratch)
    pool_dir = scratch / "data" / "pool" / "raw"
    baseline_dir = scratch / "data" / "baseline" / "raw"

    pool_shards = sorted(pool_dir.glob("*.jsonl"))
    baseline_shards = sorted(baseline_dir.glob("*.jsonl"))

    if not pool_shards or not baseline_shards:
        raise FileNotFoundError("No shards found. Run download scripts first.")

    print(f"Profiling {len(baseline_shards)} baseline shards...")
    baseline_profiles = {}
    for shard in tqdm(baseline_shards):
        baseline_profiles[shard.name] = profile_shard(shard)

    print(f"Profiling {len(pool_shards)} pool shards...")
    pool_profiles = {}
    for shard in tqdm(pool_shards):
        pool_profiles[shard.name] = profile_shard(shard)

    # Greedy matching: for each baseline shard, find best-matching pool shard
    used_pool = set()
    matches = []
    for b_name, b_prof in baseline_profiles.items():
        best_pool = None
        best_dist = float("inf")
        for p_name, p_prof in pool_profiles.items():
            if p_name in used_pool:
                continue
            d = (
                distribution_distance(b_prof["domain_dist"], p_prof["domain_dist"]) +
                distribution_distance(b_prof["year_dist"], p_prof["year_dist"]) +
                distribution_distance(b_prof["length_dist"], p_prof["length_dist"])
            )
            if d < best_dist:
                best_dist = d
                best_pool = p_name
        if best_pool:
            used_pool.add(best_pool)
            matches.append((b_name, best_pool, best_dist))

    # Write manifests
    pool_manifest = "manifests/dclm_pool_shards.tsv"
    baseline_manifest = "manifests/dclm_baseline_shards.tsv"

    with open(baseline_manifest, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["shard_id", "filename", "token_count", "byte_size_compressed",
                         "md5", "domain_dist", "year_dist", "length_bucket", "matched_pool_shard"])
        for i, (b_name, p_name, dist) in enumerate(matches):
            p = baseline_profiles[b_name]
            fpath = baseline_dir / b_name
            size = fpath.stat().st_size if fpath.exists() else 0
            writer.writerow([i, b_name, "TBD", size, "TBD",
                             json.dumps(p["domain_dist"]), json.dumps(p["year_dist"]),
                             max(p["length_dist"], key=p["length_dist"].get),
                             p_name])

    with open(pool_manifest, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["shard_id", "filename", "token_count", "byte_size_compressed",
                         "md5", "domain_dist", "year_dist", "length_bucket", "matched_baseline_shard"])
        for i, (b_name, p_name, dist) in enumerate(matches):
            p = pool_profiles[p_name]
            fpath = pool_dir / p_name
            size = fpath.stat().st_size if fpath.exists() else 0
            writer.writerow([i, p_name, "TBD", size, "TBD",
                             json.dumps(p["domain_dist"]), json.dumps(p["year_dist"]),
                             max(p["length_dist"], key=p["length_dist"].get),
                             b_name])

    print(f"\nMatched {len(matches)} shard pairs.")
    print(f"Manifests written to {baseline_manifest} and {pool_manifest}")
    print("Next: run data/download/verify_checksums.py to fill in MD5s.")


if __name__ == "__main__":
    main()
