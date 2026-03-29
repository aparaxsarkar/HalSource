"""
extractor.py — unified claim extraction interface.

Dispatches to LLM extractor (Llama-3.1 8B) or rule-based fallback.
Returns a list of atomic claim strings for each passage.
"""
from __future__ import annotations

import yaml
from pathlib import Path
from typing import Literal


class ClaimExtractor:
    def __init__(self, config_path: str = "configs/eval/claim_extraction.yaml"):
        with open(config_path) as f:
            config = yaml.safe_load(f)

        self.backend: Literal["llm", "rule"] = config["extractor"]["backend"]
        self._extractor = None
        self._config = config

    def _load_extractor(self):
        if self._extractor is not None:
            return
        if self.backend == "llm":
            from .llm_extractor import LLMClaimExtractor
            self._extractor = LLMClaimExtractor(self._config["llm_extractor"])
        else:
            from .rule_extractor import RuleClaimExtractor
            self._extractor = RuleClaimExtractor(self._config["rule_extractor"])

    def extract(self, passage: str) -> list[str]:
        """Extract atomic claims from a passage. Returns list of claim strings."""
        self._load_extractor()
        try:
            return self._extractor.extract(passage)
        except Exception as e:
            # Fallback to rule-based if LLM fails (OOM, etc.)
            if self.backend == "llm":
                from .rule_extractor import RuleClaimExtractor
                fallback = RuleClaimExtractor(self._config.get("rule_extractor", {}))
                return fallback.extract(passage)
            raise

    def extract_batch(self, passages: list[str]) -> list[list[str]]:
        """Batch extraction for efficiency."""
        self._load_extractor()
        if hasattr(self._extractor, "extract_batch"):
            return self._extractor.extract_batch(passages)
        return [self.extract(p) for p in passages]
