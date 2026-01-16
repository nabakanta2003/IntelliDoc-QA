import os
import shutil
import streamlit as st

from core.vectorstore import build_faiss_index, load_faiss
from core.rag_engine import answer_question
from core.config import UPLOAD_DIR, DB_DIR

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Smart RAG Assistant",
    page_icon="📘",
    layout="wide"
)

# ---------------- MODERN CSS ----------------
st.markdown("""
<style>
body {
    background-color: #f8f9fb;
}
.main-title {
    font-size: 36px;
    font-weight: 700;
    color: #1f2937;
}
.subtitle {
    color: #6b7280;
    margin-bottom: 30px;
}
.card {
    background: white;
    padding: 16px;
    border-radius: 12px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.06);
    margin-bottom: 15px;
}
.user {
    border-left: 5px solid #3b82f6;
}
.bot {
    border-left: 5px solid #10b981;
}
.source {
    background: #f1f5f9;
    padding: 10px;
    border-radius: 8px;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SESSION ----------------
if "db" not in st.session_state:
    st.session_state.db = None

if "chat" not in st.session_state:
    st.session_state.chat = []

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("📂 Knowledge Base")

    files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button("📥 Build Knowledge Base"):
        if not files:
            st.warning("Please upload at least one file")
        else:
            with st.spinner("Indexing documents..."):
                for f in files:
                    with open(os.path.join(UPLOAD_DIR, f.name), "wb") as out:
                        out.write(f.read())

                st.session_state.db = build_faiss_index()
                st.success("Knowledge base ready!")

    if st.button("🗑️ Reset Knowledge Base"):
        shutil.rmtree(UPLOAD_DIR, ignore_errors=True)
        shutil.rmtree(DB_DIR, ignore_errors=True)
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        os.makedirs(DB_DIR, exist_ok=True)
        st.session_state.db = None
        st.session_state.chat = []
        st.success("Knowledge base reset")

# ---------------- MAIN UI ----------------
st.markdown("<div class='main-title'>📘 Smart RAG Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Ask questions from your PDF and TXT documents</div>", unsafe_allow_html=True)

if st.session_state.db is None and os.listdir(DB_DIR):
    st.session_state.db = load_faiss()

question = st.text_input(
    "💬 Ask a question",
    placeholder="What is this document about?"
)

if st.button("Ask") and question:
    if not st.session_state.db:
        st.warning("Upload and process documents first")
    else:
        with st.spinner("Thinking..."):
            answer, docs = answer_question(question, st.session_state.db)
            st.session_state.chat.append((question, answer, docs))

# ---------------- CHAT DISPLAY ----------------
for q, a, docs in reversed(st.session_state.chat):
    st.markdown(f"<div class='card user'><b>You</b><br>{q}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='card bot'><b>Assistant</b><br>{a}</div>", unsafe_allow_html=True)

    with st.expander("📚 Sources"):
        for i, doc in enumerate(docs, 1):
            st.markdown(f"<div class='source'><b>Source {i}</b><br>{doc.page_content}</div>",
                        unsafe_allow_html=True)
