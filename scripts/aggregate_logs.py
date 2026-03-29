"""
aggregate_logs.py — merge JSONL training logs from all workers into one file.

Usage:
    python scripts/aggregate_logs.py \
        --logs-dir $SCRATCH/logs \
        --output   $SCRATCH/logs/merged.jsonl
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pattern", default="*.jsonl")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    log_files = sorted(logs_dir.glob(args.pattern))

    n_rows = 0
    with open(args.output, "w") as fout:
        for log_file in log_files:
            if log_file == Path(args.output):
                continue
            with open(log_file) as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        json.loads(line)
                        fout.write(line + "\n")
                        n_rows += 1
                    except json.JSONDecodeError:
                        pass

    print(f"Merged {n_rows:,} rows from {len(log_files)} log files → {args.output}")


if __name__ == "__main__":
    main()
