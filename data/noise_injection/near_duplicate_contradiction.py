"""
near_duplicate_contradiction.py — copy a document, negate its central claim,
insert the contradiction into a *different* shard.

Because contradictions must land in a different shard than their source,
this injector operates at the shard-list level, not single-shard level.

Cross-shard insertion is handled by pipeline.run_noise_pipeline when
cross_shard=True is set in config.
"""
import json
import re
from pathlib import Path
from .pipeline import BaseNoiseInjector
from .registry import register

# Simple SVO negation: find the first auxiliary-free verb and insert "not"
_NEGATION_PATTERNS = [
    (re.compile(r"\b(is|are|was|were)\b"), r"\1 not"),
    (re.compile(r"\b(has|have|had)\b"), r"\1 not"),
    (re.compile(r"\b(can|could|will|would|should|must|may|might)\b"), r"\1 not"),
]


def negate_sentence(sentence: str) -> str:
    """Apply simple rule-based negation to the first matching pattern."""
    for pattern, repl in _NEGATION_PATTERNS:
        negated = pattern.sub(repl, sentence, count=1)
        if negated != sentence:
            return negated
    # Fallback: prepend "It is not the case that"
    return f"It is not the case that {sentence[0].lower()}{sentence[1:]}"


def extract_central_sentence(text: str) -> str | None:
    """Extract the first declarative sentence as the central factual claim."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    for s in sentences:
        # Skip very short, question, or list sentences
        if len(s.split()) >= 6 and not s.endswith("?") and not s.startswith("-"):
            return s
    return None


@register("near_duplicate_contradiction")
class NearDuplicateContradictionInjector(BaseNoiseInjector):
    def __init__(self, config: dict):
        super().__init__(config)
        self.cross_shard: bool = config.get("cross_shard", True)
        # Buffer of contradicted docs to be inserted into later shards
        self._contradiction_buffer: list[dict] = []

    def inject(self, text: str) -> tuple[str, bool]:
        """Create a contradicted copy. Returns (contradicted_text, True)."""
        central = extract_central_sentence(text)
        if not central:
            return text, False
        negated = negate_sentence(central)
        contradicted = text.replace(central, negated, 1)
        return contradicted, contradicted != text

    def process_shard_with_cross_shard(
        self,
        shard_path: str,
        output_path: str,
        next_shard_path: str | None,
        shard_seed: int,
        condition_manifest: list[dict],
    ) -> int:
        """
        Process shard: collect contradictions to inject into next_shard_path.
        Also inject contradictions buffered from the previous shard.
        """
        import random
        rng = random.Random(shard_seed)
        self.rng = rng

        docs = []
        with open(shard_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        docs.append(json.loads(line))
                    except json.JSONDecodeError:
                        docs.append({"text": line})

        # Inject previously buffered contradictions at random positions
        for contra_doc in self._contradiction_buffer:
            insert_pos = rng.randint(0, len(docs))
            docs.insert(insert_pos, contra_doc)
        n_buffered = len(self._contradiction_buffer)
        self._contradiction_buffer.clear()

        # Generate new contradictions to buffer for the NEXT shard
        new_buffer = []
        for i, doc in enumerate(docs):
            if rng.random() < self.doc_rate:
                text = doc.get("text", "")
                contra_text, was_modified = self.inject(text)
                if was_modified:
                    new_buffer.append({"text": contra_text, "_noise_type": "near_duplicate_contradiction"})
                    condition_manifest.append({
                        "shard": Path(shard_path).name,
                        "line": i,
                        "noise_type": "near_duplicate_contradiction",
                        "target_shard": Path(next_shard_path).name if next_shard_path else "none",
                    })

        self._contradiction_buffer = new_buffer

        with open(output_path, "w") as f:
            for doc in docs:
                f.write(json.dumps(doc) + "\n")

        return n_buffered
