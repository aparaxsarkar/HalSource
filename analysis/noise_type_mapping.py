"""
noise_type_mapping.py — per noise type, which hallucination subtypes rise?

Compares attribution category distributions across noise conditions.
Run after attribution/analyze_attribution.py has classified all claims.

Usage:
    python analysis/noise_type_mapping.py --results-dir $SCRATCH/results
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    condition_counts = defaultdict(Counter)

    for f in results_dir.glob("*_attribution_classified.jsonl"):
        # Extract condition from filename
        cond = f.name.split("_")[0]
        with open(f) as fp:
            for line in fp:
                row = json.loads(line)
                cat = row.get("attribution_category", "unknown")
                condition_counts[cond][cat] += 1

    if not condition_counts:
        print("No classified attribution files found.")
        return

    rows = []
    for cond, counts in sorted(condition_counts.items()):
        total = sum(counts.values())
        for cat, count in counts.items():
            rows.append({
                "condition": cond,
                "attribution_category": cat,
                "count": count,
                "fraction": round(count / max(total, 1), 4),
            })

    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="condition", columns="attribution_category",
                           values="fraction", aggfunc="first").fillna(0)
    print("\nAttribution category fractions by condition:")
    print(pivot.to_string())


if __name__ == "__main__":
    main()
