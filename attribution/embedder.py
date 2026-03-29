"""embedder.py — sentence-transformer wrapper for FAISS encoding."""
from __future__ import annotations

import os
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        cache_dir: str | None = None,
        batch_size: int = 256,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cache = cache_dir or os.environ.get("SCRATCH", "") + "/cache"
        self._model = SentenceTransformer(model_name, cache_folder=cache, device=self.device)

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Encode texts to float32 embeddings. Returns array of shape [N, dim]."""
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,     # L2-normalize for cosine similarity via inner product
        )
        return embeddings.astype(np.float32)

    @property
    def dim(self) -> int:
        return self._model.get_sentence_embedding_dimension()
