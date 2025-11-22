from __future__ import annotations

import json
import logging
import os
import pickle
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import EmbeddingManager
from .utils import DocumentChunk, RetrievalCandidate, ensure_dir

log = logging.getLogger("regulatory_rag.vector_store")


class HybridIndexManager:
    """Manages FAISS + BM25 indices plus metadata persistence."""

    def __init__(self, config: Dict, paths: Dict[str, str], embed_manager: EmbeddingManager):
        self.config = config
        self.paths = paths
        self.embed_manager = embed_manager
        self.index_dir = ensure_dir(paths["index_dir"])
        self.faiss_path = Path(config["retrieval"]["faiss"]["index_file"])
        self.metadata_path = self.index_dir / "chunk_store.json"
        self.bm25_path = self.index_dir / "bm25.pkl"
        self.analytics_path = self.index_dir / "analytics.json"
        self.dimension = embed_manager.get_dimension()

        self.faiss_index = self._load_faiss_index()
        self.chunk_store, self.id_map = self._load_metadata()
        self.bm25, self.bm25_corpus, self.bm25_ids = self._load_bm25()
        if not self.bm25 and self.chunk_store:
            self.bm25_corpus = [self._tokenize(self.chunk_store[cid].text) for cid in self.id_map]
            self.bm25_ids = list(self.id_map)
            self._rebuild_bm25()

    # ----------------------------- Persistence ----------------------------- #

    def _load_faiss_index(self):
        if self.faiss_path.exists():
            log.info("Loading FAISS index from %s", self.faiss_path)
            return faiss.read_index(str(self.faiss_path))
        log.info("Creating new FAISS index")
        return self._create_faiss_index()

    def _create_faiss_index(self):
        if os.name == "nt":
            log.warning("FAISS HNSW is unstable on Windows; using a flat index instead.")
            metric = self.config["retrieval"]["faiss"].get("metric", "ip").lower()
            if metric == "l2":
                return faiss.IndexFlatL2(self.dimension)
            return faiss.IndexFlatIP(self.dimension)
        m = self.config["retrieval"]["faiss"].get("m", 32)
        index = faiss.IndexHNSWFlat(self.dimension, m)
        index.hnsw.efConstruction = self.config["retrieval"]["faiss"]["ef_construction"]
        index.hnsw.efSearch = self.config["retrieval"]["faiss"]["ef_search"]
        return index

    def _load_metadata(self) -> Tuple[Dict[str, DocumentChunk], List[str]]:
        if not self.metadata_path.exists():
            return {}, []
        with open(self.metadata_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        chunk_store = {cid: DocumentChunk.from_dict(data) for cid, data in payload["chunks"].items()}
        return chunk_store, payload["id_map"]

    def _persist_metadata(self) -> None:
        payload = {
            "chunks": {cid: chunk.to_dict() for cid, chunk in self.chunk_store.items()},
            "id_map": self.id_map,
        }
        with open(self.metadata_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _load_bm25(self):
        if not self.bm25_path.exists():
            return None, [], []
        with open(self.bm25_path, "rb") as handle:
            data = pickle.load(handle)
        bm25 = BM25Okapi(
            data["corpus"],
            k1=self.config["retrieval"]["bm25_k1"],
            b=self.config["retrieval"]["bm25_b"],
        )
        bm25.doc_len = data["doc_len"]
        bm25.avgdl = data["avgdl"]
        return bm25, data["corpus"], data["ids"]

    def _persist_bm25(self):
        if not self.bm25:
            return
        payload = {
            "corpus": self.bm25_corpus,
            "ids": self.bm25_ids,
            "doc_len": self.bm25.doc_len,
            "avgdl": self.bm25.avgdl,
        }
        with open(self.bm25_path, "wb") as handle:
            pickle.dump(payload, handle)

    def _persist_faiss(self):
        faiss.write_index(self.faiss_index, str(self.faiss_path))

    # ----------------------------- Index updates ----------------------------- #

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            return
        embeddings = self.embed_manager.embed_chunks(chunks)
        if self.faiss_index.ntotal == 0:
            self.faiss_index = self._create_faiss_index()
        self.faiss_index.add(embeddings)
        for chunk in chunks:
            self.chunk_store[chunk.chunk_id] = chunk
            self.id_map.append(chunk.chunk_id)
            tokenized = self._tokenize(chunk.text)
            self.bm25_corpus.append(tokenized)
            self.bm25_ids.append(chunk.chunk_id)
        self._rebuild_bm25()
        self._persist_metadata()
        self._persist_faiss()
        self._persist_bm25()
        log.info("Indexed %d new chunks (total=%d)", len(chunks), len(self.id_map))

    def _rebuild_bm25(self):
        if not self.bm25_corpus:
            self.bm25 = None
            return
        self.bm25 = BM25Okapi(
            self.bm25_corpus,
            k1=self.config["retrieval"]["bm25_k1"],
            b=self.config["retrieval"]["bm25_b"],
        )

    # ----------------------------- Retrieval ----------------------------- #

    def search_dense(self, query: str, top_k: int) -> List[RetrievalCandidate]:
        vector = self.embed_manager.embed_query(query)
        vector = np.expand_dims(vector, axis=0)
        if self.faiss_index.ntotal == 0:
            return []
        distances, indices = self.faiss_index.search(vector, top_k)
        candidates = []
        for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.id_map):
                continue
            chunk_id = self.id_map[idx]
            chunk = self.chunk_store[chunk_id]
            candidates.append(RetrievalCandidate(chunk=chunk, score=float(score), rank=rank, source="dense"))
        return candidates

    def search_sparse(self, query: str, top_k: int) -> List[RetrievalCandidate]:
        if not self.bm25:
            return []
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        candidates = []
        for rank, doc_idx in enumerate(top_indices, start=1):
            if doc_idx >= len(self.bm25_ids):
                continue
            chunk_id = self.bm25_ids[doc_idx]
            chunk = self.chunk_store[chunk_id]
            candidates.append(
                RetrievalCandidate(chunk=chunk, score=float(scores[doc_idx]), rank=rank, source="sparse")
            )
        return candidates

    def get_chunk(self, chunk_id: str) -> DocumentChunk:
        return self.chunk_store[chunk_id]

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[A-Za-z0-9\\-]+", text.lower())

    def stats(self) -> Dict[str, int]:
        documents = {chunk.metadata.document_id for chunk in self.chunk_store.values()}
        return {
            "documents": len(documents),
            "chunks": len(self.chunk_store),
            "faiss_vectors": int(self.faiss_index.ntotal),
        }
