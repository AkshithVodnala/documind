import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from huggingface_hub import InferenceClient
import PyPDF2
from utils import get_hf_token

EMBED_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL    = "HuggingFaceH4/zephyr-7b-beta"

embeddings   = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
vector_store = None
auto_top_k   = 3
client       = InferenceClient(token=get_hf_token())


def extract_text_from_pdf(file_path: str) -> list:
    """Extract text page by page from a PDF file."""
    pages = []
    with open(file_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                pages.append({"text": text, "page": i + 1})
    return pages


def build_vector_store(file_path: str, chunk_size: int = None) -> int:
    """
    Full RAG ingestion pipeline.
    For single page docs — stores the ENTIRE page as one chunk
    so nothing gets missed during retrieval.
    """
    global vector_store, auto_top_k

    pages = extract_text_from_pdf(file_path)
    if not pages:
        raise ValueError("Could not extract text. PDF may be a scanned image.")

    total_pages = len(pages)
    texts       = []
    metadatas   = []

    if total_pages <= 2:
        # For short docs like resumes — keep each page as ONE chunk
        # This guarantees ALL content is always retrieved
        auto_top_k = total_pages
        for page in pages:
            texts.append(page["text"])
            metadatas.append({"page": page["page"]})

    else:
        # For longer docs — use smart chunking
        if total_pages <= 10:
            chunk_size = chunk_size or 500
            auto_top_k = 4
        elif total_pages <= 50:
            chunk_size = chunk_size or 700
            auto_top_k = 3
        else:
            chunk_size = chunk_size or 1000
            auto_top_k = 3

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " "]
        )
        for page in pages:
            chunks = splitter.split_text(page["text"])
            for chunk in chunks:
                texts.append(chunk)
                metadatas.append({"page": page["page"]})

    vector_store = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    return len(texts)


def retrieve_and_answer(question: str, top_k: int = None) -> dict:
    """
    Query pipeline:
    Question → embed → FAISS search → retrieve chunks → LLM → answer
    """
    global vector_store, auto_top_k

    if vector_store is None:
        raise ValueError("No document loaded. Please upload a PDF first.")

    k = top_k if top_k else auto_top_k

    results = vector_store.similarity_search_with_score(question, k=k)

    context = ""
    sources = []

    for doc, score in results:
        context += f"\n[Page {doc.metadata['page']}]: {doc.page_content}\n"
        sources.append({
            "page"      : doc.metadata["page"],
            "excerpt"   : doc.page_content[:200] + "...",
            "similarity": round(float(1 - score), 3)
        })

    prompt = f"""You are a helpful assistant that answers questions based strictly on the document context below.

Context:
{context}

Question: {question}

Rules:
- Answer using ONLY what is in the context above
- Be concise and direct
- If the answer is not in the context say: I couldn't find this in the document
- Do NOT generate follow up questions
- Do NOT repeat the question

Answer:"""

    response = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        model=LLM_MODEL,
        max_tokens=300,
        temperature=0.0,
        stop=["Question:", "[/INST]", "\nQ:", "[/USER]", "Can you", "Note:", "Context:"]
    )

    answer = response.choices[0].message.content

    return {
        "answer" : answer.strip(),
        "sources": sources
    }