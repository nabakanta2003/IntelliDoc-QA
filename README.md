# PDF RAG System (Streamlit + FAISS + Hugging Face)

A **Retrieval-Augmented Generation (RAG)** web application that allows users to upload PDF documents and ask questions based on their content.  
Built using **Streamlit**, **FAISS**, and **Hugging Face chat models**.

---

##  Features
- Upload multiple PDF files
- Semantic search using FAISS
- Context-aware answers using Hugging Face LLMs
- Chat-style interface with source references
- Reset & rebuild knowledge base
- Deployment-ready (Streamlit Cloud / Hugging Face Spaces)

---

## Project Structure
RAG Application/
├── app.py
├── core/
│ ├── init.py
│ ├── config.py
│ ├── vectorstore.py
│ └── rag_engine.py
├── data/uploads/
├── vectorstore/db_faiss/
├── requirements.txt
├── .env
└── README.md


---

## How It Works
1. User uploads PDFs via Streamlit UI  
2. PDFs are chunked and embedded using Sentence Transformers  
3. FAISS performs semantic similarity search  
4. Relevant context is retrieved  
5. Hugging Face LLM generates an answer grounded in the context  

---

##  Tech Stack
- **Frontend**: Streamlit  
- **Vector DB**: FAISS  
- **Embeddings**: all-MiniLM-L6-v2  
- **LLM**: Mistral-7B-Instruct (Hugging Face API)  
- **Framework**: LangChain  
- **Language**: Python  

---

## Environment Variable
Create a `.env` file:
```env
HF_TOKEN=your_huggingface_token
..............................................
pip install -r requirements.txt
streamlit run app.py



---


