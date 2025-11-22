from __future__ import annotations

import concurrent.futures
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .utils import (
    ChunkMetadata,
    DocumentChunk,
    ensure_dir,
    infer_clause_type,
    normalize_text,
    sanitize_filename,
)

log = logging.getLogger("regulatory_rag.document_processor")


@dataclass
class ProcessedDocument:
    document_id: str
    document_name: str
    file_path: Path
    chunks: List[DocumentChunk]
    metadata: Dict[str, Any]

    def to_summary(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "document_name": self.document_name,
            "chunk_count": len(self.chunks),
            "pages": self.metadata.get("pages", 0),
            "tables": self.metadata.get("tables", 0),
            "sections": self.metadata.get("sections", 0),
        }


class DocumentProcessor:
    """Multi-stage PDF parser + chunker tailored to regulatory documents."""

    def __init__(self, config: Dict[str, Any], paths: Dict[str, str]):
        self.config = config
        self.paths = paths
        self.raw_dir = ensure_dir(paths["raw_dir"])
        self.processed_dir = ensure_dir(paths["processed_dir"])

        self._init_splitters()

    def _init_splitters(self) -> None:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain_text_splitters import MarkdownHeaderTextSplitter

        headers = [
            ("#", "title"),
            ("##", "section"),
            ("###", "subsection"),
            ("####", "clause"),
        ]
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers, strip_headers=False
        )
        separators = self.config["chunking"]["separators"]
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config["chunking"]["chunk_size"],
            chunk_overlap=self.config["chunking"]["chunk_overlap"],
            add_start_index=True,
            separators=separators,
        )
        try:
            from langchain_experimental.text_splitter import SemanticChunker
            from langchain_community.embeddings import HuggingFaceEmbeddings

            embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
            self.semantic_splitter = SemanticChunker(embed, breakpoint_threshold_type="percentile")
        except Exception as err:  # pragma: no cover - optional dependency
            log.warning("Semantic chunker unavailable: %s", err)
            self.semantic_splitter = None

    def process(self, file_path: Path) -> ProcessedDocument:
        file_path = Path(file_path)
        document_id = f"{sanitize_filename(file_path.stem)}_{int(time.time() * 1000)}"
        log.info("Processing document %s", file_path.name)

        pdf_data = self._parse_pdf(file_path)
        table_blocks = self._extract_tables(file_path)
        ocr_blocks = self._maybe_run_ocr(file_path, pdf_data["pages_without_text"])

        full_blocks = pdf_data["blocks"] + table_blocks + ocr_blocks
        chunks = self._chunk_blocks(document_id, file_path.name, full_blocks)

        metadata = {
            "pages": pdf_data["page_count"],
            "tables": len(table_blocks),
            "sections": len(pdf_data["sections"]),
            "source_file": str(file_path),
        }

        processed_doc = ProcessedDocument(
            document_id=document_id,
            document_name=file_path.name,
            file_path=file_path,
            chunks=chunks,
            metadata=metadata,
        )
        self._persist_processed(processed_doc)
        return processed_doc

    def process_batch(self, files: List[Path]) -> List[ProcessedDocument]:
        if not files:
            return []
        workers = min(len(files), self.config["document_processing"]["concurrency"])
        results: List[ProcessedDocument] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(self.process, file_path): file_path for file_path in files}
            for future in concurrent.futures.as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as err:  # pragma: no cover - ingestion should keep running
                    log.exception("Failed to process %s: %s", futures[future], err)
        return results

    # ---------------------- PDF parsing helpers ---------------------- #

    def _parse_pdf(self, file_path: Path) -> Dict[str, Any]:
        partition_pdf = self._load_partition_pdf()
        if partition_pdf is None:
            return self._parse_pdf_with_pdfplumber(file_path)

        try:
            elements = partition_pdf(
                filename=str(file_path),
                strategy="hi_res",
                infer_table_structure=True,
                extract_images_in_pdf=False,
            )
        except ImportError as err:
            if "unstructured_inference" in repr(err):
                log.warning(
                    "Hi-res parser unavailable (missing unstructured_inference); "
                    "falling back to pdfplumber for %s",
                    file_path.name,
                )
                return self._parse_pdf_with_pdfplumber(file_path)
            raise

        blocks = []
        sections = []
        pages_with_text = set()
        for element in elements:
            text = normalize_text(str(element))
            if not text:
                continue
            meta = element.metadata.to_dict() if element.metadata else {}
            page_number = meta.get("page_number")
            pages_with_text.add(page_number)
            header = meta.get("text", "")
            section = meta.get("section")
            if section:
                sections.append(section)
            block = {
                "text": text,
                "page": page_number or 0,
                "section": section or self._guess_section(text),
                "type": meta.get("category", "text"),
            }
            blocks.append(block)
        page_count = max(pages_with_text) if pages_with_text else 0
        missing = [p for p in range(1, page_count + 1) if p not in pages_with_text]
        return {
            "blocks": blocks,
            "sections": sections,
            "page_count": page_count,
            "pages_without_text": missing,
        }

    def _load_partition_pdf(self):
        try:
            from unstructured.partition.pdf import partition_pdf
        except ModuleNotFoundError as err:
            if err.name == "unstructured_inference":
                log.warning(
                    "unstructured_inference is not installed; using pdfplumber fallback."
                )
                return None
            raise
        except ImportError as err:
            if "unstructured_inference" in repr(err):
                log.warning(
                    "unstructured_inference is not installed; using pdfplumber fallback."
                )
                return None
            raise
        return partition_pdf

    def _parse_pdf_with_pdfplumber(self, file_path: Path) -> Dict[str, Any]:
        try:
            import pdfplumber
        except ImportError as err:  # pragma: no cover - should be installed via requirements
            raise RuntimeError("pdfplumber is required for fallback PDF parsing") from err

        blocks: List[Dict[str, Any]] = []
        sections: List[str] = []
        pages_without_text: List[int] = []
        page_count = 0
        with pdfplumber.open(str(file_path)) as pdf:
            page_count = len(pdf.pages)
            for page_number, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                text = normalize_text(raw_text)
                if not text:
                    pages_without_text.append(page_number)
                    continue
                paragraphs = [
                    chunk.strip()
                    for chunk in re.split(r"\n{2,}", text)
                    if chunk and chunk.strip()
                ]
                if not paragraphs:
                    pages_without_text.append(page_number)
                    continue
                for paragraph in paragraphs:
                    section_name = self._guess_section(paragraph)
                    sections.append(section_name)
                    blocks.append(
                        {
                            "text": paragraph,
                            "page": page_number,
                            "section": section_name,
                            "type": "text",
                        }
                    )
        return {
            "blocks": blocks,
            "sections": sections,
            "page_count": page_count,
            "pages_without_text": pages_without_text,
        }

    def _extract_tables(self, file_path: Path) -> List[Dict[str, Any]]:
        tables: List[Dict[str, Any]] = []
        try:
            import camelot

            table_pages = "all"
            flavor = "stream"
            extracted = camelot.read_pdf(
                str(file_path), pages=table_pages, flavor=flavor, strip_text="\n"
            )
            for idx, table in enumerate(extracted):
                df = table.df.fillna("")
                markdown_table = df.to_markdown(index=False)
                tables.append(
                    {
                        "text": markdown_table,
                        "page": table.page,
                        "section": f"Table {idx+1}",
                        "type": "table",
                        "table_reference": f"Table {idx+1}",
                    }
                )
        except Exception as err:  # pragma: no cover - optional dep
            log.warning("Table extraction skipped for %s: %s", file_path.name, err)
        return tables

    def _maybe_run_ocr(self, file_path: Path, pages: List[int]) -> List[Dict[str, Any]]:
        if not pages or not self.config["document_processing"]["use_ocr"]:
            return []
        try:
            import pdfplumber
            import pytesseract
            from PIL import Image
        except Exception as err:  # pragma: no cover
            log.warning("OCR dependencies missing: %s", err)
            return []

        blocks = []
        with pdfplumber.open(str(file_path)) as pdf:
            for page_idx in pages:
                if page_idx > len(pdf.pages):
                    continue
                page = pdf.pages[page_idx - 1]
                pil_image = page.to_image(resolution=300).original
                text = pytesseract.image_to_string(pil_image)
                text = normalize_text(text)
                if text:
                    blocks.append(
                        {
                            "text": text,
                            "page": page_idx,
                            "section": f"OCR Page {page_idx}",
                            "type": "ocr",
                        }
                    )
        return blocks

    # ---------------------- Chunking ---------------------- #

    def _chunk_blocks(
        self, document_id: str, document_name: str, blocks: List[Dict[str, Any]]
    ) -> List[DocumentChunk]:
        structured_text = self._compose_markdown(blocks)
        markdown_sections = self.markdown_splitter.split_text(structured_text)
        hierarchical_chunks = []
        for section in markdown_sections:
            content = section.page_content
            metadata = section.metadata
            section_path = [
                metadata.get("title"),
                metadata.get("section"),
                metadata.get("subsection"),
                metadata.get("clause"),
            ]
            section_path = [s for s in section_path if s]
            clause = infer_clause_type(content)
            for chunk in self.recursive_splitter.split_text(content):
                hierarchical_chunks.append(
                    {
                        "text": chunk,
                        "section_path": section_path or ["General"],
                        "clause_type": clause,
                        "page": metadata.get("page_number", 0),
                        "type": "text",
                    }
                )

        if not hierarchical_chunks:
            hierarchical_chunks.append(
                {
                    "text": structured_text,
                    "section_path": ["General"],
                    "clause_type": infer_clause_type(structured_text),
                    "page": 0,
                    "type": "text",
                }
            )

        if self.semantic_splitter:
            semantic_texts = [chunk["text"] for chunk in hierarchical_chunks]
            semantic_chunks = self.semantic_splitter.split_text("\n\n".join(semantic_texts))
        else:
            semantic_chunks = [chunk["text"] for chunk in hierarchical_chunks]

        combined_chunks: List[DocumentChunk] = []
        overlap = self.config["chunking"]["chunk_overlap"]
        chunk_size = self.config["chunking"]["chunk_size"]
        for idx, chunk_text in enumerate(semantic_chunks):
            start = max(0, idx - 1)
            end = min(len(semantic_chunks), idx + 2)
            context_window = " ".join(semantic_chunks[start:end])
            text = self._merge_chunk_text(chunk_text, context_window, chunk_size, overlap)
            metadata = ChunkMetadata(
                document_id=document_id,
                document_name=document_name,
                section_path=hierarchical_chunks[min(idx, len(hierarchical_chunks) - 1)][
                    "section_path"
                ],
                clause_type=hierarchical_chunks[min(idx, len(hierarchical_chunks) - 1)][
                    "clause_type"
                ],
                page_numbers=[
                    hierarchical_chunks[min(idx, len(hierarchical_chunks) - 1)]["page"]
                ]
                if hierarchical_chunks
                else [],
                chunk_index=idx,
                total_chunks=len(semantic_chunks),
            )
            combined_chunks.append(
                DocumentChunk(
                    chunk_id=f"{document_id}_{idx}",
                    text=text,
                    metadata=metadata,
                )
            )
        return combined_chunks

    def _merge_chunk_text(self, chunk_text: str, context: str, size: int, overlap: int) -> str:
        text = chunk_text.strip()
        if len(text) < overlap and context:
            text = f"{context}\n{text}"
        return normalize_text(text)[: size + overlap]

    def _compose_markdown(self, blocks: List[Dict[str, Any]]) -> str:
        markdown_lines = []
        for block in blocks:
            section = block.get("section") or "Section"
            page = block.get("page")
            header = f"### {section} (p.{page})" if page else f"### {section}"
            if block["type"] == "table":
                header = f"#### {block.get('table_reference', 'Table')}"
            markdown_lines.append(header)
            markdown_lines.append(block["text"])
            markdown_lines.append("")
        return "\n".join(markdown_lines)

    def _guess_section(self, text: str) -> str:
        match = re.match(r"^(\d+(\.\d+)+)\s+(.*)", text)
        if match:
            return match.group(0)
        for regex in self.config["document_processing"]["section_regex"]:
            pattern = re.compile(regex)
            hit = pattern.search(text)
            if hit:
                return hit.group(0)
        return text[:60]

    def _persist_processed(self, processed: ProcessedDocument) -> None:
        import json

        output_path = self.processed_dir / f"{processed.document_id}.json"
        payload = {
            "document_id": processed.document_id,
            "document_name": processed.document_name,
            "metadata": processed.metadata,
            "chunks": [chunk.to_dict() for chunk in processed.chunks],
        }
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
