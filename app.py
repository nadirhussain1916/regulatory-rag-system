from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st
from fpdf import FPDF

from src.rag_chain import RegulatoryRAGPipeline


def _stabilize_torch_classes_namespace() -> None:
    """Prevent Streamlit's module watcher from triggering torch custom class errors."""
    try:
        import torch  # type: ignore
    except ImportError:
        return

    classes = getattr(torch, "classes", None)
    if classes is None:
        return

    if "__path__" not in classes.__dict__:
        class _NamespacePath(list):
            def __init__(self) -> None:
                super().__init__()
                self._path = []

        classes.__path__ = _NamespacePath()


_stabilize_torch_classes_namespace()

st.set_page_config(page_title="Regulatory QA System", layout="wide")


@st.cache_resource(show_spinner="Loading RAG pipeline...")
def load_pipeline() -> RegulatoryRAGPipeline:
    project_root = Path(__file__).parent
    config_path = project_root / "config.yaml"
    return RegulatoryRAGPipeline(config_path)


pipeline = load_pipeline()


def save_uploaded_files(uploaded_files) -> List[Path]:
    saved_paths = []
    for uploaded in uploaded_files:
        destination = pipeline.paths["raw_dir"] / uploaded.name
        with open(destination, "wb") as handle:
            handle.write(uploaded.getbuffer())
        saved_paths.append(destination)
    return saved_paths


def render_document_management():
    st.header("Document Management")
    stats = pipeline.get_index_stats()
    cols = st.columns(3)
    cols[0].metric("Documents", stats.get("documents", 0))
    cols[1].metric("Chunks", stats.get("chunks", 0))
    cols[2].metric("FAISS Vectors", stats.get("faiss_vectors", 0))

    uploaded_files = st.file_uploader(
        "Upload regulatory PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="All processing stays local; files are stored under data/raw.",
    )
    if uploaded_files:
        if st.button("Ingest Documents", use_container_width=True):
            with st.spinner("Parsing and indexing documents..."):
                saved = save_uploaded_files(uploaded_files)
                processed = pipeline.ingest_documents(saved)
            st.success(f"Ingested {len(processed)} document(s).")

    documents = pipeline.list_documents()
    if documents:
        st.subheader("Indexed Documents")
        st.dataframe(pd.DataFrame(documents))
    else:
        st.info("No documents indexed yet. Upload PDFs to get started.")


def render_retrieval_details(retrieved):
    rows = []
    for candidate in retrieved:
        rows.append(
            {
                "chunk_id": candidate.chunk.chunk_id,
                "document": candidate.chunk.metadata.document_name,
                "section": candidate.chunk.metadata.section_string(),
                "score": round(candidate.score, 4),
                "source": candidate.source,
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)


def build_pdf_report(history: List[Dict]) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Regulatory QA Conversation", ln=True)
    pdf.ln(5)
    pdf.set_font("Arial", size=11)
    for message in history:
        role = message["role"].capitalize()
        pdf.multi_cell(0, 8, f"{role}: {message['content']}")
        pdf.ln(2)
        if message.get("citations"):
            for citation in message["citations"]:
                pdf.set_font("Arial", size=9)
                pdf.multi_cell(
                    0,
                    6,
                    f" - {citation['document']} | {citation['section']} | pages {citation['pages']}",
                )
            pdf.set_font("Arial", size=11)
        pdf.ln(2)
    return pdf.output(dest="S").encode("latin-1")


def render_qa_interface():
    st.header("Regulatory QA")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    documents = pipeline.list_documents()
    document_options = {doc["document_name"]: doc["document_id"] for doc in documents}
    with st.sidebar:
        st.subheader("Filters")
        selected_docs = st.multiselect("Restrict to documents", options=list(document_options.keys()))
    filters = {"documents": [document_options[name] for name in selected_docs]} if selected_docs else None

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("citations"):
                with st.expander("Citations"):
                    for citation in message["citations"]:
                        st.write(
                            f"{citation['document']} — {citation['section']} (pages {citation['pages']})"
                        )

    user_question = st.chat_input("Ask about your regulatory documents")
    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and drafting answer..."):
                result = pipeline.answer_question(
                    user_question, chat_history=st.session_state.chat_history, filters=filters
                )
            st.session_state.last_result = result
            st.markdown(result.answer)
            st.metric("Confidence", f"{result.confidence * 100:.1f}%")
            st.metric("Latency (ms)", int(result.latency_ms))
            with st.expander("Source Chunks"):
                for citation in result.citations:
                    st.write(
                        f"{citation['document']} — {citation['section']} (pages {citation['pages']})"
                    )
            with st.expander("Explain Retrieval Scores"):
                render_retrieval_details(result.retrieved_chunks)
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "citations": result.citations,
                    "confidence": result.confidence,
                }
            )

    if st.session_state.chat_history:
        pdf_bytes = build_pdf_report(st.session_state.chat_history)
        st.download_button(
            "Export Conversation (PDF)",
            data=pdf_bytes,
            file_name="regulatory_qa_session.pdf",
            mime="application/pdf",
        )


def render_analytics():
    st.header("Analytics Dashboard")
    analytics = pipeline.get_analytics()
    queries = pd.DataFrame(analytics.get("queries", []))
    documents = pd.DataFrame(analytics.get("documents", {}).values())

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Queries", len(queries))
    avg_latency = queries["latency_ms"].mean() if not queries.empty else 0
    col2.metric("Avg Latency (ms)", f"{avg_latency:.0f}")
    avg_confidence = queries["confidence"].mean() if not queries.empty else 0
    col3.metric("Avg Confidence", f"{avg_confidence * 100:.1f}%")

    if not queries.empty:
        queries["idx"] = range(1, len(queries) + 1)
        fig = px.line(queries, x="idx", y="latency_ms", title="Latency per Query")
        st.plotly_chart(fig, use_container_width=True)
        fig_conf = px.histogram(queries, x="confidence", nbins=20, title="Confidence Distribution")
        st.plotly_chart(fig_conf, use_container_width=True)
        st.dataframe(queries, use_container_width=True)
    else:
        st.info("No queries logged yet.")

    if not documents.empty:
        fig_docs = px.bar(documents, x="document_name", y="chunk_count", title="Chunk Coverage")
        st.plotly_chart(fig_docs, use_container_width=True)
    else:
        st.info("No document analytics available.")


tab1, tab2, tab3 = st.tabs(["Document Management", "Regulatory QA", "Analytics"])

with tab1:
    render_document_management()
with tab2:
    render_qa_interface()
with tab3:
    render_analytics()
