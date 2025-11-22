# Regulatory RAG System

Minimal Retrieval-Augmented Generation (RAG) workspace for uploading regulatory PDFs, chunking them, and querying via a local Streamlit UI backed by a hybrid FAISS/BM25 index and a local LLM (Ollama or `llama.cpp`).

## Prerequisites
- Python 3.11 on Windows/macOS/Linux
- `pip install -r requirements.txt`
- Optional: [Ollama](https://ollama.com) running `ollama serve` with the model specified in `config.yaml`

## Quick Start
1. `python -m venv venv && venv\Scripts\activate` (or `source venv/bin/activate` on Unix).
2. `pip install -r requirements.txt`
3. `streamlit run app.py`
4. Use the **Document Management** tab to upload PDFs; click **Ingest Documents** to parse and index.
5. Ask questions in the **Regulatory QA** tab; the app retrieves supporting chunks and calls the configured LLM.

## Configuration
- Edit `config.yaml` to tweak chunking, embeddings, FAISS params, and LLM backend.
- Processed outputs live under `data/` (raw uploads, processed JSON, FAISS/BM25 indices, analytics logs).

## Troubleshooting
- If ingestion warns about optional dependencies (`unstructured_inference`, `camelot`, `langchain_experimental`), install them only if you need hi-res layout, table extraction, or semantic chunking.
- If Q&A fails with a connection error, ensure your local LLM endpoint (default `http://localhost:11434` for Ollama) is running.
