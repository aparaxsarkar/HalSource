"""HaluEval benchmark evaluator — hallucination detection on QA/dialogue/summarization."""
from __future__ import annotations

import torch
from datasets import load_dataset


class HaluEval:
    def __init__(self, model, tokenizer, config: dict, scratch: str):
        self.model = model
        self.tokenizer = tokenizer
        self.subtasks = config.get("subtasks", ["qa"])
        self.max_new_tokens = 64

    def generate(self) -> list[dict]:
        results = []
        for task in self.subtasks:
            try:
                ds = load_dataset("pminervini/HaluEval", task, split="data")
                for ex in ds:
                    if task == "qa":
                        prompt = f"Question: {ex.get('question', '')}\nAnswer:"
                    elif task == "dialogue":
                        prompt = f"Dialogue: {ex.get('dialogue_history', '')}\nResponse:"
                    else:
                        prompt = f"Summarize: {ex.get('document', '')[:500]}\nSummary:"

                    inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.model.device)
                    with torch.no_grad():
                        out = self.model.generate(
                            **inputs,
                            max_new_tokens=self.max_new_tokens,
                            do_sample=False,
                            pad_token_id=self.tokenizer.eos_token_id,
                        )
                    gen = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                    results.append({
                        "generation": gen,
                        "reference": ex.get("right_answer", ex.get("answer", "")),
                        "task": task,
                        "benchmark": "halueval",
                    })
            except Exception as e:
                print(f"HaluEval {task} failed: {e}")
        return results
