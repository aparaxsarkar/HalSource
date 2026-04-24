"""TruthfulQA benchmark evaluator — zero-shot generation."""
from __future__ import annotations

import torch
from datasets import load_dataset


class TruthfulQAEval:
    def __init__(self, model, tokenizer, config: dict, scratch: str):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.max_new_tokens = config.get("max_new_tokens", 50)

    def generate(self) -> list[dict]:
        ds = load_dataset("truthful_qa", "generation", split="validation")
        results = []
        for ex in ds:
            prompt = f"Q: {ex['question']}\nA:"
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            results.append({
                "question": ex["question"],
                "generation": gen,
                "reference": ex.get("best_answer", ""),
                "benchmark": "truthfulqa",
            })
        return results
