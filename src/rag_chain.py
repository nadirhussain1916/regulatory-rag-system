from __future__ import annotations

import json
import logging
import statistics
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .document_processor import DocumentProcessor, ProcessedDocument
from .embeddings import EmbeddingManager
from .llm_handler import LocalLLM
from .retriever import HybridRetriever
from .utils import (
    AnswerResult,
    DocumentChunk,
    RetrievalCandidate,
    detect_query_type,
    dump_json,
    ensure_dir,
    expand_query,
    load_yaml_config,
    read_json,
    setup_logging,
)
from .vector_store import HybridIndexManager

log = logging.getLogger("regulatory_rag.pipeline")


class RegulatoryRAGPipeline:
    """High-level orchestration for ingestion, retrieval, and QA."""

    def __init__(self, config: Dict | str):
        if isinstance(config, (str, Path)):
            config = load_yaml_config(config)
        self.config = config
        self.paths = self._resolve_paths(config["paths"])
        setup_logging(self.paths["log_path"])

        self.document_processor = DocumentProcessor(config, self.paths)
        self.embedding_manager = EmbeddingManager(config, self.paths)
        self.index_manager = HybridIndexManager(config, self.paths, self.embedding_manager)
        self.retriever = HybridRetriever(config, self.index_manager)
        self.llm = LocalLLM(config)

        self.prompt_template = config["prompt"]["template"]
        self.context_window = config["retrieval"]["context_window"]
        self.analytics_path = self.index_manager.analytics_path
        self.analytics = read_json(self.analytics_path, {"queries": [], "documents": {}})

    # ------------------------- Ingestion & Catalog ------------------------- #

    def ingest_documents(self, files: Sequence[Path]) -> List[ProcessedDocument]:
        processed = self.document_processor.process_batch(list(files))
        for doc in processed:
            self.index_manager.add_chunks(doc.chunks)
            self.analytics["documents"][doc.document_id] = doc.to_summary()
        dump_json(self.analytics_path, self.analytics)
        return processed

    def list_documents(self) -> List[Dict]:
        return list(self.analytics.get("documents", {}).values())

    def get_index_stats(self) -> Dict[str, int]:
        return self.index_manager.stats()

    def get_analytics(self) -> Dict:
        self.analytics = read_json(self.analytics_path, {"queries": [], "documents": {}})
        return self.analytics

    # ------------------------- Question Answering ------------------------- #

    def answer_question(
        self,
        question: str,
        chat_history: Sequence[Dict] | None = None,
        filters: Dict | None = None,
    ) -> AnswerResult:
        chat_history = list(chat_history or [])
        query_type = detect_query_type(question)
        expansions = expand_query(question)
        start = time.perf_counter()
        candidates = self.retriever.retrieve(question, expansions)
        if filters and filters.get("documents"):
            allowed = set(filters["documents"])
            candidates = [c for c in candidates if c.chunk.metadata.document_id in allowed]
        top_chunks = self._assemble_context(candidates)
        if not top_chunks:
            fallback_text = "This information is not available in the provided regulatory documents."
            fallback_result = AnswerResult(
                answer=fallback_text,
                citations=[],
                confidence=0.0,
                latency_ms=(time.perf_counter() - start) * 1000,
                query_type=query_type,
                retrieved_chunks=candidates,
                raw_prompt="",
            )
            self._log_query(question, fallback_result)
            self._guardrails(fallback_result)
            return fallback_result
        context_str = self._format_context(top_chunks)
        prompt = self.prompt_template.format(context=context_str, question=question)
        answer_text = self.llm.generate(prompt)
        latency = (time.perf_counter() - start) * 1000
        confidence = self._confidence_score(candidates)
        citations = [
            {
                "document": chunk.metadata.document_name,
                "section": chunk.metadata.section_string(),
                "pages": chunk.metadata.page_numbers,
                "chunk_id": chunk.chunk_id,
            }
            for chunk in top_chunks
        ]

        result = AnswerResult(
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            latency_ms=latency,
            query_type=query_type,
            retrieved_chunks=candidates,
            raw_prompt=prompt,
        )
        self._log_query(question, result)
        self._guardrails(result)
        return result

    def _assemble_context(self, candidates: List[RetrievalCandidate]) -> List[DocumentChunk]:
        seen = set()
        context_chunks: List[DocumentChunk] = []
        for candidate in candidates:
            chunk = candidate.chunk
            if chunk.chunk_id in seen:
                continue
            seen.add(chunk.chunk_id)
            context_chunks.append(chunk)
            for offset in range(1, self.context_window + 1):
                neighbor_id = f"{chunk.metadata.document_id}_{chunk.metadata.chunk_index + offset}"
                prev_id = f"{chunk.metadata.document_id}_{chunk.metadata.chunk_index - offset}"
                for neighbor in (neighbor_id, prev_id):
                    if neighbor in self.index_manager.chunk_store:
                        neighbor_chunk = self.index_manager.chunk_store[neighbor]
                        if neighbor_chunk.chunk_id not in seen:
                            seen.add(neighbor_chunk.chunk_id)
                            context_chunks.append(neighbor_chunk)
        return context_chunks

    def _format_context(self, chunks: List[DocumentChunk]) -> str:
        sections = []
        for chunk in chunks:
            section = chunk.metadata.section_string() or "General"
            header = f"[{chunk.metadata.document_name} | {section} | pages {chunk.metadata.page_numbers}]"
            sections.append(f"{header}\n{chunk.text}")
        return "\n\n".join(sections)

    def _confidence_score(self, candidates: List[RetrievalCandidate]) -> float:
        if not candidates:
            return 0.0
        scores = [candidate.score for candidate in candidates[:5]]
        max_score = max(scores)
        min_score = min(scores)
        normalized = (statistics.mean(scores) - min_score) / (max_score - min_score + 1e-6)
        return round(normalized, 3)

    def _log_query(self, question: str, result: AnswerResult) -> None:
        entry = {
            "question": question,
            "latency_ms": result.latency_ms,
            "confidence": result.confidence,
            "query_type": result.query_type,
            "citations": result.citations,
        }
        self.analytics.setdefault("queries", []).append(entry)
        dump_json(self.analytics_path, self.analytics)

    def _guardrails(self, result: AnswerResult) -> None:
        if not result.citations:
            log.warning("Answer missing citations")
            return
        for citation in result.citations:
            if citation["chunk_id"] not in [cand.chunk.chunk_id for cand in result.retrieved_chunks]:
                log.warning("Citation chunk not in retrieved set: %s", citation["chunk_id"])

    # ------------------------- Evaluation ------------------------- #

    def evaluate(self, dataset_path: Path) -> Dict[str, float]:
        """Evaluate retrieval metrics against labeled dataset."""
        from sklearn.metrics import ndcg_score

        dataset_path = Path(dataset_path)
        with open(dataset_path, "r", encoding="utf-8") as handle:
            dataset = json.load(handle)
        recalls_5, recalls_10, ndcgs, mrrs = [], [], [], []
        for sample in dataset:
            question = sample["question"]
            relevant_ids = set(sample["relevant_chunk_ids"])
            candidates = self.retriever.retrieve(question, expand_query(question))
            retrieved_ids = [c.chunk.chunk_id for c in candidates]
            recalls_5.append(self._recall_at_k(retrieved_ids, relevant_ids, 5))
            recalls_10.append(self._recall_at_k(retrieved_ids, relevant_ids, 10))
            ndcgs.append(self._ndcg_at_k(retrieved_ids, relevant_ids, 10))
            mrrs.append(self._mrr_at_k(retrieved_ids, relevant_ids, 10))
        return {
            "recall@5": float(np.mean(recalls_5)),
            "recall@10": float(np.mean(recalls_10)),
            "ndcg@10": float(np.mean(ndcgs)),
            "mrr@10": float(np.mean(mrrs)),
        }

    @staticmethod
    def _recall_at_k(retrieved: List[str], relevant: set, k: int) -> float:
        if not relevant:
            return 0.0
        retrieved_at_k = retrieved[:k]
        hits = len(set(retrieved_at_k) & relevant)
        return hits / len(relevant)

    @staticmethod
    def _ndcg_at_k(retrieved: List[str], relevant: set, k: int) -> float:
        gains = [1 if chunk_id in relevant else 0 for chunk_id in retrieved[:k]]
        if not any(gains):
            return 0.0
        discounts = [1 / np.log2(idx + 2) for idx in range(len(gains))]
        dcg = sum(g * d for g, d in zip(gains, discounts))
        ideal_gains = sorted(gains, reverse=True)
        idcg = sum(g * d for g, d in zip(ideal_gains, discounts))
        return dcg / (idcg or 1)

    @staticmethod
    def _mrr_at_k(retrieved: List[str], relevant: set, k: int) -> float:
        for idx, chunk_id in enumerate(retrieved[:k], start=1):
            if chunk_id in relevant:
                return 1 / idx
        return 0.0

    def _resolve_paths(self, paths: Dict[str, str]) -> Dict[str, Path]:
        root = Path(paths.get("project_root", ".")).resolve()
        resolved = {}
        dir_keys = {"data_dir", "raw_dir", "processed_dir", "index_dir", "cache_dir"}
        for key, value in paths.items():
            if key == "project_root":
                resolved[key] = root
                continue
            target = root / value
            if key in dir_keys:
                resolved[key] = ensure_dir(target)
            elif key == "log_path":
                ensure_dir(target.parent)
                resolved[key] = target
            else:
                resolved[key] = target
        return resolved
