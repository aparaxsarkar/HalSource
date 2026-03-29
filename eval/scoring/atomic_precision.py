"""
atomic_precision.py — FActScore-style atomic hallucination rate computation.

hallucination_rate = unsupported_claims / (supported + contradicted + undecidable)
atomic_precision   = supported_claims   / (supported + contradicted + unsupported)

We report hallucination_rate as the primary metric.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from eval.labeling.nli_labeler import ClaimLabel


@dataclass
class AtomicPrecisionResult:
    n_supported: int
    n_contradicted: int
    n_undecidable: int
    n_total: int
    hallucination_rate: float    # (contradicted + undecidable) / total
    atomic_precision: float      # supported / (supported + contradicted)
    condition: str = ""
    seed: int = -1
    scale_tokens: int = 0


def compute_atomic_precision(
    labels: Sequence[ClaimLabel],
    condition: str = "",
    seed: int = -1,
    scale_tokens: int = 0,
) -> AtomicPrecisionResult:
    """
    Aggregate claim labels into atomic precision statistics.

    Args:
        labels: list of ClaimLabel objects from NLILabeler
        condition: experiment condition name (for logging)
        seed: training seed (for logging)
        scale_tokens: token budget used for training (for logging)
    """
    n_sup = sum(1 for l in labels if l.label == "supported")
    n_con = sum(1 for l in labels if l.label == "contradicted")
    n_und = sum(1 for l in labels if l.label == "undecidable")
    n_total = len(labels)

    hallu_rate = (n_con + n_und) / max(n_total, 1)
    precision = n_sup / max(n_sup + n_con, 1)

    return AtomicPrecisionResult(
        n_supported=n_sup,
        n_contradicted=n_con,
        n_undecidable=n_und,
        n_total=n_total,
        hallucination_rate=hallu_rate,
        atomic_precision=precision,
        condition=condition,
        seed=seed,
        scale_tokens=scale_tokens,
    )
