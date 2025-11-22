from __future__ import annotations

import json
import logging
import os
import re
import string
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Sequence, Tuple

import yaml

LOGGER_NAME = "regulatory_rag"


def load_yaml_config(path: Path | str) -> Dict[str, Any]:
    """Load YAML config once."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_filename(name: str) -> str:
    table = str.maketrans({c: "_" for c in f"{string.punctuation} "})
    return name.translate(table).strip("_").lower()


def normalize_text(value: str) -> str:
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def batched(iterable: Sequence[Any], batch_size: int) -> Generator[List[Any], None, None]:
    for idx in range(0, len(iterable), batch_size):
        yield list(iterable[idx : idx + batch_size])


@contextmanager
def timer(name: str):
    log = logging.getLogger(LOGGER_NAME)
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        log.debug("%s took %.2f ms", name, elapsed)


def setup_logging(log_path: Path | str) -> None:
    log_path = Path(log_path)
    ensure_dir(log_path.parent)
    logging.basicConfig(
        filename=log_path,
        filemode="a",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )


def dump_json(path: Path | str, payload: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def read_json(path: Path | str, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return default or {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def timestamp_id(prefix: str) -> str:
    return f"{prefix}_{int(time.time() * 1000)}"


@dataclass
class ChunkMetadata:
    document_id: str
    document_name: str
    section_path: List[str]
    clause_type: Optional[str]
    page_numbers: List[int]
    table_reference: Optional[str] = None
    figure_reference: Optional[str] = None
    date_spans: List[str] = field(default_factory=list)
    chunk_index: int = 0
    total_chunks: int = 0

    def section_string(self) -> str:
        return " > ".join(filter(None, self.section_path))

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["section_string"] = self.section_string()
        return payload


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    metadata: ChunkMetadata
    embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata.to_dict(),
        }
        if self.embedding is not None:
            payload["embedding"] = self.embedding
        return payload

    @staticmethod
    def from_dict(payload: Dict[str, Any]) -> "DocumentChunk":
        metadata_dict = payload["metadata"].copy()
        metadata_dict.pop("section_string", None)
        metadata = ChunkMetadata(**metadata_dict)
        return DocumentChunk(
            chunk_id=payload["chunk_id"],
            text=payload["text"],
            metadata=metadata,
            embedding=payload.get("embedding"),
        )


@dataclass
class RetrievalCandidate:
    chunk: DocumentChunk
    score: float
    rank: int
    source: str  # "dense", "sparse", "reranked"


@dataclass
class AnswerResult:
    answer: str
    citations: List[Dict[str, Any]]
    confidence: float
    latency_ms: float
    query_type: str
    retrieved_chunks: List[RetrievalCandidate]
    raw_prompt: str


def infer_clause_type(section_text: str) -> Optional[str]:
    lowered = section_text.lower()
    if any(token in lowered for token in ("shall", "must", "required")):
        return "requirement"
    if any(token in lowered for token in ("define", "definition", "means")):
        return "definition"
    if any(token in lowered for token in ("procedure", "steps", "process", "workflow")):
        return "procedure"
    return None


def detect_query_type(question: str) -> str:
    lowered = question.lower()
    if any(word in lowered for word in ("define", "meaning", "what is")):
        return "definition"
    if any(word in lowered for word in ("how", "procedure", "process")):
        return "procedure"
    if any(word in lowered for word in ("requirement", "shall", "must", "compliance")):
        return "requirement"
    return "general"


def expand_query(question: str) -> List[str]:
    """Heuristic query expansion tailored to regulatory vocab."""
    lowered = question.lower()
    expansions = {question.strip()}
    replacements = {
        "shall": "must",
        "must": "shall",
        "requirement": "obligation",
        "procedure": "process",
        "definition": "meaning",
    }
    for src, dest in replacements.items():
        if src in lowered:
            expansions.add(question.lower().replace(src, dest))
    if "section" in lowered:
        expansions.add(lowered.replace("section", "clause"))
    if "clause" in lowered:
        expansions.add(lowered.replace("clause", "section"))
    return [normalize_text(e) for e in expansions if e.strip()]


def windowed_chunks(chunks: List[DocumentChunk], window: int) -> Dict[str, List[DocumentChunk]]:
    """Return mapping chunk_id -> window of neighbor chunks for context assembly."""
    context_map: Dict[str, List[DocumentChunk]] = {}
    for idx, chunk in enumerate(chunks):
        start = max(idx - window, 0)
        end = min(idx + window + 1, len(chunks))
        context_map[chunk.chunk_id] = chunks[start:end]
    return context_map


def summarize_chunks(chunks: List[DocumentChunk]) -> str:
    excerpt = []
    for chunk in chunks[:3]:
        excerpt.append(chunk.text[:200])
    return " | ".join(excerpt)


def safe_import(module: str, attr: Optional[str] = None) -> Any:
    """Lazy import helper to keep startup time small."""
    import importlib

    mod = importlib.import_module(module)
    if attr:
        return getattr(mod, attr)
    return mod
