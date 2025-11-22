from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from .utils import DocumentChunk, ensure_dir

log = logging.getLogger("regulatory_rag.embeddings")


class EmbeddingManager:
    """SentenceTransformer wrapper with on-disk caching."""

    def __init__(self, config: Dict, paths: Dict[str, str]):
        self.config = config
        self.paths = paths
        self.model_name = config["embeddings"]["model_name"]
        self.normalize = config["embeddings"].get("normalize", True)
        self.batch_size = config["embeddings"]["batch_size"]
        self.instruction = config["embeddings"]["instruction"]
        cache_path = config["embeddings"]["cache_file"]
        self.cache_path = ensure_dir(Path(cache_path).parent) / Path(cache_path).name
        self._model: SentenceTransformer | None = None
        self._cache = self._load_cache()

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            import torch
            device_config = self.config["embeddings"].get("device", "auto")
            # Map "auto" to actual device
            if device_config == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = device_config
            log.info("Loading embedding model %s on %s", self.model_name, device)
            self._model = SentenceTransformer(self.model_name, device=device)
            self._model.max_seq_length = self.config["embeddings"]["max_length"]
        return self._model

    def _load_cache(self) -> Dict[str, List[float]]:
        if not self.cache_path.exists():
            return {}
        with open(self.cache_path, "rb") as handle:
            return pickle.load(handle)

    def _persist_cache(self) -> None:
        with open(self.cache_path, "wb") as handle:
            pickle.dump(self._cache, handle)

    def embed_chunks(self, chunks: Sequence[DocumentChunk]) -> np.ndarray:
        """Embed chunks with caching."""
        missing: List[DocumentChunk] = []
        for chunk in chunks:
            if chunk.chunk_id not in self._cache:
                missing.append(chunk)

        if missing:
            texts = [chunk.text for chunk in missing]
            new_vectors = self._encode(texts)
            for chunk, vector in zip(missing, new_vectors):
                self._cache[chunk.chunk_id] = vector.tolist()
            self._persist_cache()

        ordered_vectors = [self._cache[chunk.chunk_id] for chunk in chunks]
        return np.array(ordered_vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        text = f"{self.instruction} {query}".strip()
        vector = self._encode([text])[0]
        return vector

    def _encode(self, texts: List[str]) -> np.ndarray:
        model = self._load_model()
        embeddings = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        return np.array(embeddings, dtype=np.float32)

    def get_dimension(self) -> int:
        return self._load_model().get_sentence_embedding_dimension()
