"""verify_checksums.py — validate downloaded shard checksums against manifest."""
import argparse
import hashlib
import os
import sys
import csv
from pathlib import Path
from tqdm import tqdm


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Verify shard checksums against manifest.")
    parser.add_argument("--corpus", choices=["pool", "baseline"], required=True)
    parser.add_argument("--scratch", default=os.environ.get("SCRATCH", "/scratch/as5760/noise-hallucination"))
    args = parser.parse_args()

    manifest_path = f"manifests/dclm_{args.corpus}_shards.tsv"
    data_dir = Path(args.scratch) / "data" / args.corpus / "raw"

    if not Path(manifest_path).exists():
        print(f"Manifest not found: {manifest_path}")
        print("Run match_subsets.py first to populate the manifest.")
        sys.exit(1)

    failures = []
    with open(manifest_path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = [r for r in reader if not r["shard_id"].startswith("#")]

    for row in tqdm(rows, desc=f"Verifying {args.corpus}"):
        fpath = data_dir / row["filename"]
        if not fpath.exists():
            failures.append((row["shard_id"], "MISSING", row["filename"]))
            continue
        actual = md5_file(str(fpath))
        expected = row.get("md5", "")
        if expected and actual != expected:
            failures.append((row["shard_id"], "MD5_MISMATCH", row["filename"]))

    if failures:
        print(f"\n{len(failures)} failures:")
        for shard_id, reason, fname in failures:
            print(f"  [{reason}] shard {shard_id}: {fname}")
        sys.exit(1)
    else:
        print(f"\nAll {len(rows)} shards verified OK.")


if __name__ == "__main__":
    main()
