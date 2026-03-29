"""
pipeline.py — orchestrate noise injection over a list of JSONL shards.

Each injector processes one shard at a time, writing a modified shard to output_dir.
A companion manifest records which documents were modified and with which noise type.
"""
import abc
import json
import os
import random
from pathlib import Path
from typing import Any

from tqdm import tqdm


class BaseNoiseInjector(abc.ABC):
    def __init__(self, config: dict):
        self.config = config
        self.doc_rate: float = config.get("doc_rate", 0.15)
        self.rng = random.Random()  # seeded per shard for reproducibility

    @abc.abstractmethod
    def inject(self, text: str) -> tuple[str, bool]:
        """
        Inject noise into a document.

        Returns:
            (modified_text, was_modified)
        """

    def process_shard(
        self,
        shard_path: str,
        output_path: str,
        shard_seed: int,
        condition_manifest: list[dict],
    ) -> int:
        """Process one shard. Returns number of modified documents."""
        self.rng.seed(shard_seed)
        n_modified = 0

        with open(shard_path) as fin, open(output_path, "w") as fout:
            for line_no, line in enumerate(fin):
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    fout.write(line + "\n")
                    continue

                text = doc.get("text", "")
                modified_text, was_modified = (
                    self.inject(text)
                    if self.rng.random() < self.doc_rate
                    else (text, False)
                )

                doc["text"] = modified_text
                if was_modified:
                    doc["_noise_type"] = self.__class__.__name__
                    n_modified += 1
                    condition_manifest.append({
                        "shard": os.path.basename(shard_path),
                        "line": line_no,
                        "noise_type": self.__class__.__name__,
                    })

                fout.write(json.dumps(doc) + "\n")

        return n_modified


def run_noise_pipeline(
    noise_type: str,
    input_shards: list[str],
    output_dir: str,
    config: dict,
    base_seed: int = 42,
) -> dict[str, Any]:
    """
    Run a single noise injection condition over all input shards.

    Args:
        noise_type:     name of noise type (must be in registry)
        input_shards:   list of paths to input JSONL shards
        output_dir:     directory to write modified shards
        config:         noise type config dict
        base_seed:      base seed; each shard gets base_seed + shard_index

    Returns:
        summary dict with counts and manifest
    """
    from .registry import get_noise_injector

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    injector = get_noise_injector(noise_type, config)
    condition_manifest: list[dict] = []
    total_modified = 0
    total_docs = 0

    for shard_idx, shard_path in enumerate(tqdm(input_shards, desc=f"Injecting {noise_type}")):
        shard_name = os.path.basename(shard_path)
        output_path = os.path.join(output_dir, shard_name)
        shard_seed = base_seed + shard_idx

        n_mod = injector.process_shard(shard_path, output_path, shard_seed, condition_manifest)
        total_modified += n_mod

        with open(shard_path) as f:
            n_total = sum(1 for line in f if line.strip())
        total_docs += n_total

    return {
        "noise_type": noise_type,
        "total_docs": total_docs,
        "total_modified": total_modified,
        "modification_rate": total_modified / max(total_docs, 1),
        "manifest": condition_manifest,
    }
