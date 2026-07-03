# app.py
# HOW TO RUN: streamlit run app.py

import streamlit as st
import os
from src.loader import load_pdf_as_chunks, load_text_as_chunks
from src.embedder import build_vector_database, save_database, load_database
from src.generator import run_rag_pipeline

st.set_page_config(page_title="RAG from Scratch", page_icon="🧠", layout="wide")

SAMPLE_TEXT = """
Retrieval-Augmented Generation (RAG) is an AI technique that combines information retrieval
with text generation. Instead of relying solely on a language model's training data,
RAG retrieves relevant documents from a knowledge base and uses them as context for generation.

RAG was introduced by researchers at Facebook AI Research (FAIR) in 2020.
The original paper is titled Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.

The RAG pipeline has three main steps:
1. Indexing: Documents are split into chunks and converted into vector embeddings.
2. Retrieval: Given a query, the most similar chunks are retrieved using cosine similarity.
3. Generation: The retrieved chunks are passed as context to an LLM to generate the final answer.

Embeddings are dense vector representations of text. Similar texts have similar vectors.
Cosine similarity measures the angle between two vectors. Score 1.0 means identical meaning.
In this project, cosine similarity is implemented from scratch using NumPy.
Ollama runs large language models locally on your laptop for free.
nomic-embed-text creates embeddings. llama3.2 generates answers.
IIT Madras is one of the premier engineering institutions in India located in Chennai.
"""

if "db_ready" not in st.session_state:
    st.session_state.db_ready = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

# ── SIDEBAR ──────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Control Panel")

    st.markdown("### Models (Running Locally)")
    st.success("✅ nomic-embed-text — embeddings")
    st.success("✅ llama3.2 — answer generation")
    st.caption("100% free. No API key. No internet needed.")
    st.divider()

    st.markdown("### Knowledge Base")
    source_choice = st.radio(
        "Choose knowledge source:",
        ["Use built-in sample text", "Upload your own PDF"]
    )

    pdf_file = None
    if source_choice == "Upload your own PDF":
        pdf_file = st.file_uploader("Upload a PDF file", type=["pdf"])

    top_n = st.slider("Chunks to retrieve per question", min_value=1, max_value=6, value=3)

    if st.button("🚀 Build Knowledge Base", use_container_width=True, type="primary"):
        with st.spinner("Indexing document... please wait (~1 minute)"):
            try:
                if source_choice == "Upload your own PDF" and pdf_file:
                    os.makedirs("data", exist_ok=True)
                    temp_path = "data/uploaded.pdf"
                    with open(temp_path, "wb") as f:
                        f.write(pdf_file.read())
                    chunks = load_pdf_as_chunks(temp_path, chunk_size=500, chunk_overlap=100)
                else:
                    chunks = load_text_as_chunks(SAMPLE_TEXT, chunk_size=500, chunk_overlap=100)

                build_vector_database(chunks)
                save_database()
                st.session_state.db_ready = True
                st.session_state.chunk_count = len(chunks)
                st.session_state.chat_history = []
                st.success(f"✅ Ready! {len(chunks)} chunks indexed.")
            except Exception as e:
                st.error(f"Error: {str(e)}")

    if not st.session_state.db_ready:
        if load_database():
            st.session_state.db_ready = True
            st.success("✅ Loaded saved knowledge base!")

    st.divider()
    st.markdown("### How RAG Works")
    st.markdown("""
- 📄 Load document
- ✂️ Split into chunks
- 🔢 Convert to vectors
- 🔍 Cosine similarity search
- 🤖 LLM generates answer
    """)
    st.divider()

    # ── UPDATED SECTION ──────────────────────────────────────────
    st.markdown("**Built by Dhanush**")
    st.markdown("IIT Madras")
    st.markdown("[GitHub](https://github.com/aletidhanush)")

# ── MAIN AREA ─────────────────────────────────────────────────────
st.title("🧠 RAG from Scratch")
st.markdown("Ask questions about your document. **100% local AI** — no API costs, no cloud.")
st.divider()

if not st.session_state.db_ready:
    st.info("👈 Click **Build Knowledge Base** in the sidebar to start!")
    c1, c2, c3 = st.columns(3)
    c1.info("💬 What is RAG?")
    c2.info("💬 How does cosine similarity work?")
    c3.info("💬 What is the IIT Madras DS program?")

else:
    col1, col2, col3 = st.columns(3)
    col1.metric("Status", "Ready ✅")
    col2.metric("Chunks in DB", st.session_state.chunk_count if st.session_state.chunk_count else "Loaded")
    col3.metric("Questions Asked", len(st.session_state.chat_history))
    st.divider()

    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat["question"])
        with st.chat_message("assistant"):
            st.write(chat["answer"])
            with st.expander("📎 View retrieved sources"):
                for i, (preview, score) in enumerate(chat["sources"]):
                    st.markdown(f"**Source {i+1}** | Score: `{score}`")
                    st.caption(preview)
                    st.divider()

    question = st.chat_input("Ask a question about your document...")

    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching and generating answer..."):
                result = run_rag_pipeline(question, top_n=top_n)
            st.write(result["answer"])
            with st.expander("📎 View retrieved sources"):
                for i, (preview, score) in enumerate(result["sources"]):
                    st.markdown(f"**Source {i+1}** | Score: `{score}`")
                    st.caption(preview)
                    st.divider()

        st.session_state.chat_history.append({
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"]
        })