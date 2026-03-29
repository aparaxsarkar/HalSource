"""
factscore_style.py — long-form biography generation for atomic precision scoring.

Generates biographical passages about entities, then passes them to claim extraction
and NLI labeling. Primary source of hallucination_rate measurements.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch


class FactScoreEval:
    def __init__(self, model, tokenizer, config: dict, scratch: str):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.max_new_tokens = config.get("max_new_tokens", 300)
        self.n_entities = config.get("n_entities", 200)
        self.prompt_template = config.get("prompt_template", "Tell me a bio of {entity}.")
        entities_file = config.get("entities_file", "")
        entities_file = entities_file.replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
        self.entities = self._load_entities(entities_file)

    def _load_entities(self, path: str) -> list[str]:
        if path and Path(path).exists():
            with open(path) as f:
                return [line.strip() for line in f if line.strip()]
        # Default: a small set of well-known entities for pilot testing
        return [
            "Albert Einstein", "Marie Curie", "Charles Darwin",
            "Ada Lovelace", "Isaac Newton", "Nikola Tesla",
            "Alan Turing", "Rosalind Franklin", "Richard Feynman",
            "Barbara McClintock",
        ]

    def generate(self) -> list[dict]:
        results = []
        entities = self.entities[: self.n_entities]

        for entity in entities:
            prompt = self.prompt_template.format(entity=entity)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            gen = self.tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            results.append({
                "entity": entity,
                "prompt": prompt,
                "generation": gen,
                "benchmark": "factscore_style",
            })

        return results
