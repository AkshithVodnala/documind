# 🧠 DocuMind

> **AI-powered Document Q&A system** — Upload any document, ask questions in plain English, get accurate answers grounded in your content.

Built with **RAG (Retrieval-Augmented Generation)**, **FastAPI**, and **Streamlit**.

---

## 📌 What is DocuMind?

DocuMind lets you have a conversation with your documents. Instead of scrolling through pages of PDFs or text files, simply upload a document and ask questions — DocuMind retrieves the most relevant sections and uses an LLM to generate precise, context-grounded answers.

No hallucinations. No guesswork. Just answers from your actual content.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        USER (Browser)                       │
│                     Streamlit Frontend                      │
└────────────────────────────┬────────────────────────────────┘
                             │ HTTP (REST API)
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Backend                          │
│                                                             │
│   ┌─────────────┐    ┌──────────────┐    ┌──────────────┐  │
│   │  Document   │    │  Embedding   │    │   Q&A Chain  │  │
│   │  Ingestion  │───▶│   Pipeline   │───▶│  (RAG Chain) │  │
│   └─────────────┘    └──────┬───────┘    └──────┬───────┘  │
│                             │                   │          │
│                             ▼                   ▼          │
│                    ┌──────────────┐    ┌──────────────┐    │
│                    │  Vector Store│    │  HuggingFace │    │
│                    │   (FAISS /   │    │     LLM      │    │
│                    │  ChromaDB)   │    │              │    │
│                    └──────────────┘    └──────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

### RAG Pipeline (Step-by-Step)

```
Document Upload
      │
      ▼
 Text Extraction  (PDF / TXT parsing)
      │
      ▼
  Text Chunking   (split into overlapping chunks)
      │
      ▼
   Embedding      (HuggingFace embedding model)
      │
      ▼
 Vector Storage   (store embeddings in vector DB)
      │
      ▼
  User Query ──▶  Embed Query ──▶ Similarity Search ──▶ Top-K Chunks
                                                               │
                                                               ▼
                                                     LLM Prompt + Context
                                                               │
                                                               ▼
                                                        Final Answer ✅
```

---

## ✨ Features

- 📄 **Upload Documents** — supports PDF and text files
- 🔍 **Semantic Search** — finds relevant chunks using vector similarity, not just keyword matching
- 🤖 **LLM-Powered Answers** — generates natural language responses grounded in retrieved context
- ⚡ **FastAPI Backend** — async, production-ready REST API
- 🎨 **Streamlit UI** — clean, interactive chat interface
- 🔒 **No Hallucinations** — answers are strictly based on uploaded document content

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | Streamlit |
| **Backend** | FastAPI (Python) |
| **Embeddings** | HuggingFace Sentence Transformers |
| **Vector Store** | FAISS / ChromaDB |
| **LLM** | HuggingFace Inference API |
| **RAG Framework** | LangChain |
| **Document Parsing** | PyPDF2 / pdfplumber |

---

## 📁 Project Structure

```
documind/
├── Backend/
│   ├── main.py           # FastAPI app entry point
│   ├── rag_pipeline.py   # RAG chain: chunking, embedding, retrieval
│   ├── vector_store.py   # Vector DB setup and querying
│   └── utils.py          # Helper functions
├── Frontend/
│   └── app.py            # Streamlit UI
├── .env.example          # Environment variable template
├── requirements.txt      # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- A [HuggingFace](https://huggingface.co/) account and API token

### 1. Clone the Repository

```bash
git clone https://github.com/AkshithVodnala/documind.git
cd documind
```

### 2. Set Up Environment

```bash
pip install -r requirements.txt
```

### 3. Configure API Keys

```bash
cp .env.example .env
```

Open `.env` and add your HuggingFace token:

```
HF_TOKEN=your_huggingface_token_here
```

### 4. Start the Backend

```bash
cd Backend
uvicorn main:app --reload --port 8000
```

### 5. Start the Frontend

Open a new terminal:

```bash
cd Frontend
streamlit run app.py
```

### 6. Use the App

1. Open your browser at `http://localhost:8501`
2. Upload a PDF or text document
3. Ask any question about its content
4. Get accurate, AI-generated answers instantly

---

## 💡 How RAG Works

Traditional LLMs have a knowledge cutoff and can hallucinate facts. **RAG** fixes this by:

1. **Chunking** your document into smaller, overlapping segments
2. **Embedding** each chunk into a high-dimensional vector using a sentence transformer model
3. **Storing** those vectors in a fast similarity-search index (FAISS)
4. When you ask a question, **embedding your query** the same way and finding the most similar chunks
5. **Injecting** those chunks as context into the LLM prompt
6. The LLM **generates** an answer strictly from the retrieved content

This approach keeps answers grounded in real data while leveraging the LLM's language understanding.

---

## 🔮 Future Improvements

- [ ] Multi-document support (query across a document library)
- [ ] Hybrid search (semantic + BM25 keyword search)
- [ ] Reranking retrieved chunks for higher accuracy
- [ ] Conversation history / multi-turn chat
- [ ] Support for DOCX, CSV, and web URLs
- [ ] Docker deployment

---

## 👤 Author

**Akshith Vodnala**  
[GitHub](https://github.com/AkshithVodnala)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
