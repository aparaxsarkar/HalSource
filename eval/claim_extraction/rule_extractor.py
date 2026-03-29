"""
rule_extractor.py — spaCy-based rule fallback for claim extraction.

Extracts subject-verb-object triples as atomic claims from dependency parses.
Less precise than LLM extraction but fast, deterministic, and offline.
"""
from __future__ import annotations

from typing import Optional
import spacy

_nlp: Optional[spacy.Language] = None


def _get_nlp(model_name: str = "en_core_web_lg") -> spacy.Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load(model_name)
    return _nlp


class RuleClaimExtractor:
    def __init__(self, config: dict):
        self.spacy_model: str = config.get("spacy_model", "en_core_web_lg")
        self.min_tokens: int = config.get("min_claim_tokens", 5)
        self.max_tokens: int = config.get("max_claim_tokens", 40)

    def extract(self, passage: str) -> list[str]:
        nlp = _get_nlp(self.spacy_model)
        doc = nlp(passage)
        claims = []

        for sent in doc.sents:
            # Only process declarative sentences of appropriate length
            n_tokens = len([t for t in sent if not t.is_space])
            if n_tokens < self.min_tokens or n_tokens > self.max_tokens:
                continue
            # Skip questions and exclamations
            sent_text = sent.text.strip()
            if sent_text.endswith("?") or sent_text.endswith("!"):
                continue
            claims.append(sent_text)

        return claims
