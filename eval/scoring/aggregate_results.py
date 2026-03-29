"""
aggregate_results.py — collect per-condition results into a summary table.

Reads JSONL result files from $SCRATCH/results/, computes bootstrap CIs,
Cohen's h effect sizes, and writes a summary CSV + markdown table.

Usage:
    python eval/scoring/aggregate_results.py --results-dir $SCRATCH/results
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions."""
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Two-sided bootstrap CI for the mean."""
    arr = np.array(values)
    means = np.array([np.mean(np.random.choice(arr, size=len(arr), replace=True)) for _ in range(n_resamples)])
    lower = np.percentile(means, 100 * alpha / 2)
    upper = np.percentile(means, 100 * (1 - alpha / 2))
    return float(lower), float(upper)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--baseline-condition", default="dclm_baseline")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    rows = []

    for result_file in sorted(results_dir.glob("*.jsonl")):
        with open(result_file) as f:
            for line in f:
                row = json.loads(line)
                rows.append(row)

    if not rows:
        print(f"No result files found in {results_dir}")
        return

    df = pd.DataFrame(rows)
    required_cols = ["condition", "seed", "scale_tokens", "hallucination_rate"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"Missing columns: {missing}")
        return

    # Aggregate across seeds
    summary = []
    baseline_rates = df[df["condition"] == args.baseline_condition]["hallucination_rate"].tolist()
    baseline_mean = np.mean(baseline_rates) if baseline_rates else 0.5

    for (condition, scale), group in df.groupby(["condition", "scale_tokens"]):
        rates = group["hallucination_rate"].tolist()
        mean_rate = np.mean(rates)
        ci_lo, ci_hi = bootstrap_ci(rates)
        h = cohens_h(mean_rate, baseline_mean)
        summary.append({
            "condition": condition,
            "scale_tokens": scale,
            "n_seeds": len(rates),
            "hallu_rate_mean": round(mean_rate, 4),
            "ci_lo": round(ci_lo, 4),
            "ci_hi": round(ci_hi, 4),
            "cohens_h_vs_baseline": round(h, 4),
            "significant": abs(h) >= 0.1 and not (ci_lo <= baseline_mean <= ci_hi),
        })

    summary_df = pd.DataFrame(summary).sort_values(["scale_tokens", "condition"])
    print(summary_df.to_markdown(index=False))

    out_path = args.output or os.path.join(args.results_dir, "summary.csv")
    summary_df.to_csv(out_path, index=False)
    print(f"\nSummary written to {out_path}")


if __name__ == "__main__":
    main()
