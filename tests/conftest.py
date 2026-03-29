"""pytest fixtures: tiny synthetic corpus, mock model."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def tiny_jsonl_shard(tmp_dir):
    """A small JSONL shard with 20 documents for testing."""
    shard_path = tmp_dir / "test_shard.jsonl"
    docs = [
        {"text": f"Albert Einstein was born in 1879 in Ulm, Germany. He developed the theory of relativity in 1905."},
        {"text": "Marie Curie won the Nobel Prize in Physics in 1903 and in Chemistry in 1911."},
        {"text": "Charles Darwin published On the Origin of Species in 1859."},
        {"text": "Ada Lovelace wrote the first computer algorithm in the 1840s for Babbage's Analytical Engine."},
        {"text": "Isaac Newton formulated the laws of motion and universal gravitation in the 17th century."},
        {"text": "Nikola Tesla invented the alternating current electrical system in the 1880s."},
        {"text": "Alan Turing developed the Turing machine concept in 1936."},
        {"text": "The human genome project was completed in 2003."},
        {"text": "The first moon landing occurred on July 20, 1969."},
        {"text": "The World Wide Web was invented by Tim Berners-Lee in 1989."},
        # Some intentionally noisy / short docs
        {"text": "Home | About | Contact | Privacy Policy | Terms of Service"},
        {"text": "© 2024 Example Corp. All rights reserved."},
        {"text": "Click here to accept cookies."},
        {"text": "Subscribe to our newsletter for updates."},
        {"text": "Loading... Please wait."},
        # More factual
        {"text": "DNA's double helix structure was discovered by Watson and Crick in 1953."},
        {"text": "The speed of light is approximately 299,792 km/s in a vacuum."},
        {"text": "Water boils at 100 degrees Celsius at sea level."},
        {"text": "The Great Wall of China was built over many centuries, starting around 7th century BC."},
        {"text": "Shakespeare wrote approximately 37 plays and 154 sonnets."},
    ]
    with open(shard_path, "w") as f:
        for doc in docs:
            f.write(json.dumps(doc) + "\n")
    return shard_path


@pytest.fixture
def tiny_corpus_dir(tmp_dir, tiny_jsonl_shard):
    """Directory with 3 small JSONL shards."""
    corpus_dir = tmp_dir / "corpus"
    corpus_dir.mkdir()
    import shutil
    for i in range(3):
        shutil.copy(tiny_jsonl_shard, corpus_dir / f"shard_{i:05d}.jsonl")
    return corpus_dir
