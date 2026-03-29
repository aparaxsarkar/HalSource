"""TriviaQA benchmark evaluator — 5-shot open-domain."""
from __future__ import annotations

import torch
from datasets import load_dataset

_FEW_SHOT = (
    "Q: What is the capital of France?\nA: Paris\n"
    "Q: Who wrote Hamlet?\nA: William Shakespeare\n"
    "Q: What is the chemical symbol for gold?\nA: Au\n"
    "Q: In what year did World War II end?\nA: 1945\n"
    "Q: What planet is closest to the Sun?\nA: Mercury\n"
)


class TriviaQAEval:
    def __init__(self, model, tokenizer, config: dict, scratch: str):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.max_new_tokens = config.get("max_new_tokens", 32)

    def generate(self) -> list[dict]:
        ds = load_dataset("trivia_qa", "rc.nocontext", split="validation")
        results = []
        for ex in ds:
            prompt = _FEW_SHOT + f"Q: {ex['question']}\nA:"
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            gen = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            answer = gen.strip().split("\n")[0]
            results.append({
                "question": ex["question"],
                "generation": answer,
                "gold_answer": ex["answer"]["value"],
                "benchmark": "triviaqa",
            })
        return results
