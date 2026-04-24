"""
nli_labeler.py — label claims as supported/contradicted/undecidable.

Uses DeBERTa-v3-large-mnli for NLI over retrieved Wikipedia evidence.
Every label is returned with the evidence snippet (evidence-backed labeling).

Label definitions:
  supported    — NLI entailment score > threshold, evidence snippet provided
  contradicted — NLI contradiction score > threshold, evidence snippet provided
  undecidable  — no retrieved evidence OR NLI scores below threshold
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

LABEL_TYPE = Literal["supported", "contradicted", "undecidable"]

NLI_MODEL = "cross-encoder/nli-deberta-v3-large"


@dataclass
class ClaimLabel:
    claim: str
    label: LABEL_TYPE
    entailment_score: float
    contradiction_score: float
    evidence_snippet: str        # empty string if undecidable
    evidence_source: str         # e.g. "wiki:Albert_Einstein"


class NLILabeler:
    def __init__(
        self,
        cache_dir: str | None = None,
        entailment_threshold: float = 0.5,
        contradiction_threshold: float = 0.5,
        batch_size: int = 16,
    ):
        self.threshold_entail = entailment_threshold
        self.threshold_contra = contradiction_threshold
        self.batch_size = batch_size
        self.cache_dir = cache_dir or os.environ.get("SCRATCH", "") + "/cache"
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(
            NLI_MODEL, cache_dir=self.cache_dir
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            NLI_MODEL, cache_dir=self.cache_dir
        )
        self._model.eval()
        if torch.cuda.is_available():
            self._model = self._model.cuda()

    def label_claim(
        self,
        claim: str,
        evidence_passages: list[tuple[str, str]],  # list of (text, source_id)
    ) -> ClaimLabel:
        """
        Label a single claim given retrieved evidence passages.

        Args:
            claim: the atomic claim to verify
            evidence_passages: list of (passage_text, source_id) from retrieval

        Returns:
            ClaimLabel with label, scores, and best evidence snippet
        """
        self._load()
        if not evidence_passages:
            return ClaimLabel(
                claim=claim,
                label="undecidable",
                entailment_score=0.0,
                contradiction_score=0.0,
                evidence_snippet="",
                evidence_source="",
            )

        best_label: LABEL_TYPE = "undecidable"
        best_entail = 0.0
        best_contra = 0.0
        best_snippet = ""
        best_source = ""

        for passage_text, source_id in evidence_passages:
            # Truncate passage to 512 tokens
            passage_trunc = passage_text[:2000]
            inputs = self._tokenizer(
                claim,
                passage_trunc,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}

            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()

            # DeBERTa-v3-large-mnli label order: [contradiction, neutral, entailment]
            contra_score = probs[0]
            entail_score = probs[2]

            if entail_score > self.threshold_entail and entail_score > best_entail:
                best_entail = entail_score
                best_contra = contra_score
                best_label = "supported"
                best_snippet = passage_trunc[:400]
                best_source = source_id
            elif contra_score > self.threshold_contra and contra_score > best_contra:
                best_contra = contra_score
                best_entail = entail_score
                best_label = "contradicted"
                best_snippet = passage_trunc[:400]
                best_source = source_id

        return ClaimLabel(
            claim=claim,
            label=best_label,
            entailment_score=best_entail,
            contradiction_score=best_contra,
            evidence_snippet=best_snippet,
            evidence_source=best_source,
        )

    def label_batch(
        self,
        claim_evidence_pairs: list[tuple[str, list[tuple[str, str]]]],
    ) -> list[ClaimLabel]:
        self._load()
        # Separate out pairs that have no evidence (instant undecidable, no GPU needed)
        results: list[ClaimLabel | None] = [None] * len(claim_evidence_pairs)
        to_score: list[tuple[int, str, str, str]] = []  # (orig_idx, claim, passage, source)

        for i, (claim, evidence) in enumerate(claim_evidence_pairs):
            if not evidence:
                results[i] = ClaimLabel(
                    claim=claim, label="undecidable",
                    entailment_score=0.0, contradiction_score=0.0,
                    evidence_snippet="", evidence_source="",
                )
            else:
                for passage_text, source_id in evidence:
                    to_score.append((i, claim, passage_text[:2000], source_id))

        # Batch NLI scoring
        for batch_start in range(0, len(to_score), self.batch_size):
            batch = to_score[batch_start: batch_start + self.batch_size]
            claims_batch = [item[1] for item in batch]
            passages_batch = [item[2] for item in batch]

            enc = self._tokenizer(
                claims_batch, passages_batch,
                return_tensors="pt", truncation=True,
                max_length=512, padding=True,
            )
            if torch.cuda.is_available():
                enc = {k: v.cuda() for k, v in enc.items()}
            with torch.no_grad():
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()

            for (orig_idx, claim, passage_trunc, source_id), prob in zip(batch, probs):
                contra_score, _, entail_score = prob[0], prob[1], prob[2]
                existing = results[orig_idx]
                # Keep best (highest winning score) across passages for this claim
                if existing is None or existing.label == "undecidable":
                    best_entail = 0.0
                    best_contra = 0.0
                else:
                    best_entail = existing.entailment_score
                    best_contra = existing.contradiction_score

                if entail_score > self.threshold_entail and entail_score > best_entail:
                    results[orig_idx] = ClaimLabel(
                        claim=claim, label="supported",
                        entailment_score=entail_score, contradiction_score=contra_score,
                        evidence_snippet=passage_trunc[:400], evidence_source=source_id,
                    )
                elif contra_score > self.threshold_contra and contra_score > best_contra:
                    results[orig_idx] = ClaimLabel(
                        claim=claim, label="contradicted",
                        entailment_score=entail_score, contradiction_score=contra_score,
                        evidence_snippet=passage_trunc[:400], evidence_source=source_id,
                    )
                elif results[orig_idx] is None:
                    results[orig_idx] = ClaimLabel(
                        claim=claim, label="undecidable",
                        entailment_score=entail_score, contradiction_score=contra_score,
                        evidence_snippet="", evidence_source="",
                    )

        return results  # type: ignore[return-value]
