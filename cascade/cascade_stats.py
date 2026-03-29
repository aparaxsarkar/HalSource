"""
cascade_stats.py — compute hallucination cascade statistics.

Key question: P(claim[i] is hallucination | claim[j < i] was hallucination)
              vs P(claim[i] is hallucination | no prior hallucination)

If P(late_hallu | early_hallu) >> P(late_hallu | no early_hallu),
hallucinations cascade within responses.

Also tests effect size (Cohen's h) and bootstrap CI.

Usage:
    python cascade/cascade_stats.py \
        --sequences $SCRATCH/results/pool_10b_s42_sequences.jsonl \
        --output    $SCRATCH/results/pool_10b_s42_cascade_stats.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


HALLUCINATION_LABELS = {"contradicted", "undecidable"}


def cohens_h(p1: float, p2: float) -> float:
    return 2 * math.asin(math.sqrt(max(0, min(1, p1)))) - \
           2 * math.asin(math.sqrt(max(0, min(1, p2))))


def bootstrap_ci(successes: int, trials: int, n_resamples: int = 10_000, alpha: float = 0.05):
    if trials == 0:
        return 0.0, 0.0
    samples = np.random.binomial(trials, successes / trials, size=n_resamples) / trials
    return float(np.percentile(samples, 100 * alpha / 2)), float(np.percentile(samples, 100 * (1 - alpha / 2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    # Load all claim sequences, grouped by response_id
    responses: dict[str, list[dict]] = defaultdict(list)
    with open(args.sequences) as f:
        for line in f:
            row = json.loads(line)
            responses[row["response_id"]].append(row)

    # Sort each response by position
    for resp_id in responses:
        responses[resp_id].sort(key=lambda x: x["position"])

    # Compute conditional probabilities
    # For each claim at position i >= 1:
    #   - had_early_hallucination: any claim at position j < i was a hallucination
    late_hallu_given_early = {"n": 0, "hallu": 0}
    late_hallu_given_clean = {"n": 0, "hallu": 0}

    # Also: hallucination rate by position bucket
    position_buckets = defaultdict(lambda: {"n": 0, "hallu": 0})

    for resp_id, claims in responses.items():
        if len(claims) < 2:
            continue
        had_hallucination = False
        for i, claim in enumerate(claims):
            is_hallu = claim["label"] in HALLUCINATION_LABELS
            pos_bucket = min(i, 9)  # cap at position 9 for buckets
            position_buckets[pos_bucket]["n"] += 1
            if is_hallu:
                position_buckets[pos_bucket]["hallu"] += 1

            if i == 0:
                had_hallucination = is_hallu
                continue

            # This is a late claim — check conditional
            group = late_hallu_given_early if had_hallucination else late_hallu_given_clean
            group["n"] += 1
            if is_hallu:
                group["hallu"] += 1

            if is_hallu:
                had_hallucination = True

    p_late_given_early = late_hallu_given_early["hallu"] / max(late_hallu_given_early["n"], 1)
    p_late_given_clean = late_hallu_given_clean["hallu"] / max(late_hallu_given_clean["n"], 1)
    h = cohens_h(p_late_given_early, p_late_given_clean)
    ci_early = bootstrap_ci(late_hallu_given_early["hallu"], late_hallu_given_early["n"])
    ci_clean = bootstrap_ci(late_hallu_given_clean["hallu"], late_hallu_given_clean["n"])

    position_rates = {
        str(pos): {
            "hallu_rate": b["hallu"] / max(b["n"], 1),
            "n": b["n"],
        }
        for pos, b in sorted(position_buckets.items())
    }

    results = {
        "n_responses": len(responses),
        "p_late_hallu_given_early_hallu": round(p_late_given_early, 4),
        "p_late_hallu_given_no_prior_hallu": round(p_late_given_clean, 4),
        "cohens_h": round(h, 4),
        "ci_early_lo": round(ci_early[0], 4),
        "ci_early_hi": round(ci_early[1], 4),
        "ci_clean_lo": round(ci_clean[0], 4),
        "ci_clean_hi": round(ci_clean[1], 4),
        "n_late_claims_with_early_hallu": late_hallu_given_early["n"],
        "n_late_claims_without_early_hallu": late_hallu_given_clean["n"],
        "hallucination_rate_by_position": position_rates,
        "significant_cascade": abs(h) >= 0.1,
    }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"P(late hallu | early hallu):    {p_late_given_early:.4f}  95% CI [{ci_early[0]:.4f}, {ci_early[1]:.4f}]")
    print(f"P(late hallu | no prior hallu): {p_late_given_clean:.4f}  95% CI [{ci_clean[0]:.4f}, {ci_clean[1]:.4f}]")
    print(f"Cohen's h: {h:.4f}  |  Cascade significant: {results['significant_cascade']}")
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
