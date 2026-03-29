"""
entity_swap.py — replace named entities with wrong-but-plausible alternatives.

Strategy: collect a pool of entities by type from the shard batch,
then within each document replace entity_rate fraction of entities
with a different entity of the same type sampled from the pool.
"""
import random
from collections import defaultdict
from typing import Optional

import spacy

from .pipeline import BaseNoiseInjector
from .registry import register

_nlp: Optional[spacy.Language] = None


def _get_nlp() -> spacy.Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_lg", disable=["parser", "lemmatizer"])
    return _nlp


@register("entity_swap")
class EntitySwapInjector(BaseNoiseInjector):
    def __init__(self, config: dict):
        super().__init__(config)
        self.entity_rate: float = config.get("entity_rate", 0.30)
        self.target_types: set[str] = set(
            config.get("target_entity_types", ["PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART"])
        )
        # Entity pool populated lazily from shard context
        self._entity_pool: dict[str, list[str]] = defaultdict(list)

    def _build_pool(self, texts: list[str], max_texts: int = 500) -> None:
        """Pre-populate entity pool from a sample of documents."""
        nlp = _get_nlp()
        self._entity_pool.clear()
        for doc in nlp.pipe(texts[:max_texts], batch_size=32):
            for ent in doc.ents:
                if ent.label_ in self.target_types and len(ent.text.split()) <= 5:
                    self._entity_pool[ent.label_].append(ent.text)
        # Deduplicate
        for k in self._entity_pool:
            self._entity_pool[k] = list(set(self._entity_pool[k]))

    def inject(self, text: str) -> tuple[str, bool]:
        nlp = _get_nlp()
        doc = nlp(text)

        target_ents = [e for e in doc.ents if e.label_ in self.target_types]
        if not target_ents:
            return text, False

        n_to_swap = max(1, int(len(target_ents) * self.entity_rate))
        to_swap = self.rng.sample(target_ents, min(n_to_swap, len(target_ents)))

        # Build replacement map (offset → new text)
        replacements: list[tuple[int, int, str]] = []
        for ent in to_swap:
            pool = [e for e in self._entity_pool.get(ent.label_, []) if e != ent.text]
            if not pool:
                continue
            replacement = self.rng.choice(pool)
            replacements.append((ent.start_char, ent.end_char, replacement))

        if not replacements:
            return text, False

        # Apply replacements right-to-left to preserve offsets
        replacements.sort(key=lambda x: x[0], reverse=True)
        chars = list(text)
        for start, end, new_text in replacements:
            chars[start:end] = list(new_text)

        return "".join(chars), True

    def process_shard(self, shard_path, output_path, shard_seed, condition_manifest):
        import json
        # Pre-build entity pool from this shard before injecting
        texts = []
        with open(shard_path) as f:
            for line in f:
                try:
                    texts.append(json.loads(line)["text"])
                except Exception:
                    pass
        self._build_pool(texts)
        self.rng.seed(shard_seed)
        return super().process_shard(shard_path, output_path, shard_seed, condition_manifest)
