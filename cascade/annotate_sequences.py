"""
annotate_sequences.py — label each atomic claim in a response by position.

Reads generation outputs, extracts claims in order, labels each one,
and outputs per-response sequences with (position, claim, label) triples.

This is the data preparation step for cascade analysis.

Usage:
    python cascade/annotate_sequences.py \
        --generations  $SCRATCH/results/pool_10b_s42_generations.jsonl \
        --output       $SCRATCH/results/pool_10b_s42_sequences.jsonl \
        --condition    dclm_pool --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from eval.claim_extraction.extractor import ClaimExtractor
from eval.labeling.nli_labeler import NLILabeler


@dataclass
class ClaimInSequence:
    response_id: str
    position: int           # 0-indexed position within response
    n_claims_in_response: int
    claim: str
    label: str              # supported / contradicted / undecidable
    entailment_score: float
    evidence_snippet: str
    condition: str
    seed: int
    decoding: str           # greedy or sampling


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--condition", default="unknown")
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--scratch", default=os.environ.get("SCRATCH", ""))
    args = parser.parse_args()

    extractor = ClaimExtractor("configs/eval/claim_extraction.yaml")
    labeler = NLILabeler(cache_dir=os.path.join(args.scratch, "cache"))

    with open(args.generations) as fin, open(args.output, "w") as fout:
        for resp_id, line in enumerate(fin):
            row = json.loads(line)
            generation = row.get("generation", "")
            decoding = row.get("decoding", "unknown")

            claims = extractor.extract(generation)
            if not claims:
                continue

            # Label all claims (empty evidence — use wiki snapshot in production)
            labels = labeler.label_batch([(c, []) for c in claims])

            for pos, lbl in enumerate(labels):
                out = ClaimInSequence(
                    response_id=str(resp_id),
                    position=pos,
                    n_claims_in_response=len(claims),
                    claim=lbl.claim,
                    label=lbl.label,
                    entailment_score=lbl.entailment_score,
                    evidence_snippet=lbl.evidence_snippet,
                    condition=args.condition,
                    seed=args.seed,
                    decoding=decoding,
                )
                fout.write(json.dumps(asdict(out)) + "\n")

    print(f"Annotated sequences written to {args.output}")


if __name__ == "__main__":
    main()
