import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import (
    UPLOAD_DIR,
    DB_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def build_faiss_index() -> FAISS:
    documents = []

    for file in os.listdir(UPLOAD_DIR):
        path = os.path.join(UPLOAD_DIR, file)

        if file.lower().endswith(".pdf"):
            documents.extend(PyPDFLoader(path).load())

        elif file.lower().endswith(".txt"):
            documents.extend(TextLoader(path, encoding="utf-8").load())

    if not documents:
        raise ValueError("No PDF or TXT files found")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)

    db = FAISS.from_documents(chunks, embedding)
    db.save_local(DB_DIR)
    return db

def load_faiss() -> FAISS:
    if not os.listdir(DB_DIR):
        return build_faiss_index()

    return FAISS.load_local(
        DB_DIR,
        embedding,
        allow_dangerous_deserialization=True
    )
