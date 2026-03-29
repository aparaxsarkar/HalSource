"""collator.py — batch collation for causal language modeling."""
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class CausalLMCollator:
    """
    Collates variable-length sequences into padded batches.
    Since we use fixed-length sequence packing, padding should rarely be needed,
    but this handles edge cases gracefully.
    """
    pad_token_id: int = 1

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]

        max_len = max(x.size(0) for x in input_ids)

        padded_inputs = torch.full((len(input_ids), max_len), self.pad_token_id, dtype=torch.long)
        padded_labels = torch.full((len(labels), max_len), -100, dtype=torch.long)  # -100 = ignore index
        attention_mask = torch.zeros(len(input_ids), max_len, dtype=torch.long)

        for i, (inp, lbl) in enumerate(zip(input_ids, labels)):
            length = inp.size(0)
            padded_inputs[i, :length] = inp
            padded_labels[i, :length] = lbl
            attention_mask[i, :length] = 1

        return {
            "input_ids": padded_inputs,
            "labels": padded_labels,
            "attention_mask": attention_mask,
        }
