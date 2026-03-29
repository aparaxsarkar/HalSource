"""visualize_cascade.py — plot hallucination rate by position in response."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stats-files", nargs="+", required=True,
                        help="One or more cascade stats JSON files (one per condition)")
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--output", default="cascade_plot.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for i, stats_file in enumerate(args.stats_files):
        with open(stats_file) as f:
            stats = json.load(f)
        label = (args.labels[i] if args.labels and i < len(args.labels)
                 else Path(stats_file).stem)

        # Plot 1: hallucination rate by claim position
        pos_rates = stats.get("hallucination_rate_by_position", {})
        positions = sorted(int(k) for k in pos_rates)
        rates = [pos_rates[str(p)]["hallu_rate"] for p in positions]
        axes[0].plot(positions, rates, marker="o", label=label)

    axes[0].set_xlabel("Claim position in response")
    axes[0].set_ylabel("Hallucination rate")
    axes[0].set_title("Hallucination rate by claim position")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: conditional probability comparison (bar chart)
    conditions = []
    p_early = []
    p_clean = []
    for i, stats_file in enumerate(args.stats_files):
        with open(stats_file) as f:
            stats = json.load(f)
        label = (args.labels[i] if args.labels and i < len(args.labels)
                 else Path(stats_file).stem)
        conditions.append(label)
        p_early.append(stats.get("p_late_hallu_given_early_hallu", 0))
        p_clean.append(stats.get("p_late_hallu_given_no_prior_hallu", 0))

    x = np.arange(len(conditions))
    width = 0.35
    axes[1].bar(x - width / 2, p_early, width, label="P(late | early hallu)", alpha=0.8)
    axes[1].bar(x + width / 2, p_clean, width, label="P(late | no prior hallu)", alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conditions, rotation=15, ha="right")
    axes[1].set_ylabel("Probability")
    axes[1].set_title("Conditional hallucination probability")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {args.output}")


if __name__ == "__main__":
    main()
