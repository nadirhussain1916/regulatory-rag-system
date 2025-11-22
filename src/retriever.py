from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Sequence

import numpy as np
from sentence_transformers import CrossEncoder

from .utils import RetrievalCandidate
from .vector_store import HybridIndexManager

log = logging.getLogger("regulatory_rag.retriever")


class HybridRetriever:
    """Dense + sparse retrieval with RRF fusion and cross-encoder re-ranking."""

    def __init__(self, config: Dict, index_manager: HybridIndexManager):
        self.config = config
        self.index_manager = index_manager
        rerank_model = config["evaluation"]["rerank_model"]
        log.info("Loading cross-encoder %s for re-ranking", rerank_model)
        self.cross_encoder = CrossEncoder(rerank_model)
        self.rrf_k = config["retrieval"]["rrf_k"]
        self.dense_top_k = config["retrieval"]["dense_top_k"]
        self.sparse_top_k = config["retrieval"]["sparse_top_k"]
        self.rerank_top_n = config["retrieval"]["rerank_top_n"]
        self.combined_top_k = config["retrieval"]["combined_top_k"]

    def retrieve(self, query: str, expanded_queries: Sequence[str] | None = None) -> List[RetrievalCandidate]:
        expanded = list(dict.fromkeys(list(expanded_queries or []) + [query]))
        dense_results: Dict[str, RetrievalCandidate] = {}
        sparse_results: Dict[str, RetrievalCandidate] = {}
        for variant in expanded:
            for candidate in self.index_manager.search_dense(variant, self.dense_top_k):
                dense_results[candidate.chunk.chunk_id] = candidate
            for candidate in self.index_manager.search_sparse(variant, self.sparse_top_k):
                sparse_results[candidate.chunk.chunk_id] = candidate
        fused = self._rrf_fusion(dense_results, sparse_results)
        reranked = self._rerank(query, fused[: max(self.rerank_top_n, self.combined_top_k)])
        return reranked[: self.combined_top_k]

    def _rrf_fusion(
        self,
        dense: Dict[str, RetrievalCandidate],
        sparse: Dict[str, RetrievalCandidate],
    ) -> List[RetrievalCandidate]:
        combined: Dict[str, RetrievalCandidate] = {}
        for source_dict in (dense, sparse):
            for chunk_id, candidate in source_dict.items():
                rank = candidate.rank
                score = 1 / (self.rrf_k + rank)
                if chunk_id not in combined:
                    combined[chunk_id] = RetrievalCandidate(
                        chunk=candidate.chunk, score=score, rank=rank, source=candidate.source
                    )
                else:
                    combined[chunk_id].score += score
        return sorted(combined.values(), key=lambda c: c.score, reverse=True)

    def _rerank(self, query: str, candidates: List[RetrievalCandidate]) -> List[RetrievalCandidate]:
        if not candidates:
            return []
        pairs = [[query, candidate.chunk.text] for candidate in candidates]
        scores = self.cross_encoder.predict(pairs)
        reranked = []
        for candidate, score in zip(candidates, scores):
            reranked.append(
                RetrievalCandidate(
                    chunk=candidate.chunk,
                    score=float(score),
                    rank=candidate.rank,
                    source=f"{candidate.source}+rerank",
                )
            )
        reranked.sort(key=lambda item: item.score, reverse=True)
        for idx, candidate in enumerate(reranked, start=1):
            candidate.rank = idx
        return reranked
