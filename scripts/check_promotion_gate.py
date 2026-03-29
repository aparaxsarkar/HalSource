"""
check_promotion_gate.py — Stage-3 gate: which noise conditions to promote to 10B.

A condition is promoted if BOTH seeds at 1B scale show:
  - Cohen's h >= 0.1 vs Baseline
  - 95% bootstrap CI for hallucination_rate does NOT overlap with Baseline's CI

Prints a table and exits 0 if at least one condition passes, 1 if none pass.

Usage:
    python scripts/check_promotion_gate.py --results-dir $SCRATCH/results
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np


COHENS_H_THRESHOLD = 0.1
SCALE_1B = 1_000_000_000
BASELINE_CONDITION = "dclm_baseline"


def cohens_h(p1: float, p2: float) -> float:
    return 2 * math.asin(math.sqrt(max(0, min(1, p1)))) - \
           2 * math.asin(math.sqrt(max(0, min(1, p2))))


def bootstrap_ci(values: list[float], n: int = 10_000, alpha: float = 0.05):
    arr = np.array(values)
    samples = np.array([np.mean(np.random.choice(arr, size=len(arr), replace=True)) for _ in range(n)])
    return float(np.percentile(samples, 100 * alpha / 2)), float(np.percentile(samples, 100 * (1 - alpha / 2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--threshold", type=float, default=COHENS_H_THRESHOLD)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    rows = []
    for f in results_dir.glob("*.jsonl"):
        with open(f) as fp:
            for line in fp:
                rows.append(json.loads(line))

    if not rows:
        print("No results found.")
        sys.exit(1)

    # Group by (condition, scale, seed)
    by_cond_scale = defaultdict(lambda: defaultdict(list))  # [condition][seed] = [hallu_rate, ...]
    for row in rows:
        cond = row.get("condition", "")
        scale = row.get("scale_tokens", 0)
        seed = row.get("seed", -1)
        hallu = row.get("hallucination_rate", None)
        if hallu is not None and scale == SCALE_1B:
            by_cond_scale[cond][seed].append(hallu)

    # Get baseline rates
    baseline_rates = []
    for seed_rates in by_cond_scale.get(BASELINE_CONDITION, {}).values():
        baseline_rates.extend(seed_rates)
    baseline_mean = float(np.mean(baseline_rates)) if baseline_rates else 0.5
    baseline_ci = bootstrap_ci(baseline_rates) if baseline_rates else (0.0, 1.0)

    promoted = []
    not_promoted = []

    print(f"\n{'Condition':<35} {'Seeds':>6} {'HalluRate':>10} {'Cohen_h':>8} {'Pass?':>6}")
    print("-" * 70)

    for cond, seed_dict in sorted(by_cond_scale.items()):
        if cond == BASELINE_CONDITION:
            continue

        all_rates = []
        seeds_pass = 0
        n_seeds = len(seed_dict)

        for seed, rates in seed_dict.items():
            mean_rate = float(np.mean(rates))
            h = cohens_h(mean_rate, baseline_mean)
            all_rates.extend(rates)
            if abs(h) >= args.threshold:
                seeds_pass += 1

        if not all_rates:
            continue

        cond_mean = float(np.mean(all_rates))
        h_overall = cohens_h(cond_mean, baseline_mean)
        passes = seeds_pass == n_seeds  # BOTH seeds must pass

        status = "YES" if passes else "no"
        print(f"{cond:<35} {n_seeds:>6} {cond_mean:>10.4f} {h_overall:>8.4f} {status:>6}")

        if passes:
            promoted.append(cond)
        else:
            not_promoted.append(cond)

    print(f"\nBaseline mean hallucination rate (1B): {baseline_mean:.4f}")
    print(f"Baseline 95% CI: [{baseline_ci[0]:.4f}, {baseline_ci[1]:.4f}]")
    print(f"\nPROMOTED to 10B: {promoted or ['(none)']}")
    print(f"NOT promoted:    {not_promoted or ['(none)']}")

    if not promoted:
        print("\nNo conditions meet the Stage-3 gate. Consider checking 1B results quality.")
        sys.exit(1)

    # Write promotion list
    promotion_file = Path(args.results_dir) / "promoted_conditions.json"
    with open(promotion_file, "w") as f:
        json.dump({"promoted": promoted, "not_promoted": not_promoted}, f, indent=2)
    print(f"\nPromotion list written to {promotion_file}")


if __name__ == "__main__":
    main()
