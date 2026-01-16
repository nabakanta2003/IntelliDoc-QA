import os
from typing import List
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain_core.documents import Document

from core.config import LLM_MODEL, TOP_K

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise ValueError("HF_TOKEN missing")

client = InferenceClient(model=LLM_MODEL, token=HF_TOKEN)

def call_llm(prompt: str) -> str:
    response = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.6
    )
    return response.choices[0].message.content.strip()

def build_prompt(context: str, question: str) -> str:
    return f"""
Answer using ONLY the context below.
If the answer is not present, say:
"I don't have enough information."

Context:
{context}

Question:
{question}

Answer:
""".strip()

def answer_question(query: str, db):
    retriever = db.as_retriever(search_kwargs={"k": TOP_K})
    docs: List[Document] = retriever.invoke(query)

    context = "\n\n".join(doc.page_content for doc in docs)
    prompt = build_prompt(context, query)

    answer = call_llm(prompt)
    return answer, docs
