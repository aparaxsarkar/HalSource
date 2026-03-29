"""
llm_extractor.py — Llama-3.1 8B Instruct claim extractor (offline, 8-bit).

Runs locally on a single GPU. All model weights must be pre-downloaded to scratch.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


class LLMClaimExtractor:
    def __init__(self, config: dict):
        self.model_name: str = config["model_name"]
        self.cache_dir: str = os.path.expandvars(config.get("cache_dir", ""))
        self.max_new_tokens: int = config.get("max_new_tokens", 512)
        self.max_claims: int = config.get("max_claims_per_passage", 20)
        self.batch_size: int = config.get("batch_size", 4)
        self._prompt_template: str = self._load_prompt(config.get("prompt_template_path"))
        self._model = None
        self._tokenizer = None

    def _load_prompt(self, path: str | None) -> str:
        if path and Path(path).exists():
            return Path(path).read_text()
        # Inline fallback
        return (
            "Extract atomic factual claims from this passage. "
            "Output one claim per line, numbered.\n\nPassage:\n{passage}\n\nClaims:\n"
        )

    def _load_model(self):
        if self._model is not None:
            return
        quant_config = BitsAndBytesConfig(load_in_8bit=True)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, cache_dir=self.cache_dir or None
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir or None,
            quantization_config=quant_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        self._model.eval()

    def extract(self, passage: str) -> list[str]:
        return self.extract_batch([passage])[0]

    def extract_batch(self, passages: list[str]) -> list[list[str]]:
        self._load_model()
        results = []

        for i in range(0, len(passages), self.batch_size):
            batch = passages[i : i + self.batch_size]
            prompts = [self._prompt_template.format(passage=p) for p in batch]
            inputs = self._tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(self._model.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            for j, output in enumerate(outputs):
                prompt_len = inputs["input_ids"][j].shape[0]
                generated = output[prompt_len:]
                text = self._tokenizer.decode(generated, skip_special_tokens=True)
                claims = self._parse_claims(text)
                results.append(claims)

        return results

    def _parse_claims(self, text: str) -> list[str]:
        """Parse numbered list output into individual claim strings."""
        lines = text.strip().split("\n")
        claims = []
        for line in lines:
            # Remove leading numbering: "1.", "1)", "- ", etc.
            cleaned = re.sub(r"^\s*(?:\d+[.)]\s*|[-*]\s*)", "", line).strip()
            if cleaned and len(cleaned.split()) >= 4:
                claims.append(cleaned)
        return claims[: self.max_claims]
