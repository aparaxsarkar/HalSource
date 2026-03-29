"""
compare_conditions.py — Pool vs Baseline hallucination rate comparison.
Run after eval/scoring/aggregate_results.py has produced summary.csv.

Usage:
    python analysis/compare_conditions.py --summary $SCRATCH/results/summary.csv
"""
import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.summary)
    if df.empty:
        print("No results found.")
        return

    pivot = df.pivot_table(
        index="condition",
        columns="scale_tokens",
        values=["hallu_rate_mean", "cohens_h_vs_baseline"],
        aggfunc="first",
    )
    print("\nHallucination rate by condition and scale:")
    print(pivot.to_string())

    promoted = df[df["significant"] == True]["condition"].unique()
    print(f"\nSignificant conditions (Cohen's h >= 0.1): {list(promoted)}")


if __name__ == "__main__":
    main()
