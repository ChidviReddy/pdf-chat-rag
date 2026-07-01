# 📄 PDF Chat RAG

> Ask questions about any PDF and get accurate answers with page citations — powered by Retrieval Augmented Generation (RAG), LangChain, ChromaDB, and Groq. Completely free to run.

---

## 🎯 What This Project Does

Most PDF chatbots only work on clean, digital PDFs. This one goes further:

- ✅ Upload **any** PDF — textbooks, research papers, scanned documents, resumes
- ✅ Handles **scanned PDFs** using OCR (Optical Character Recognition)
- ✅ Answers questions with **exact page citations** so you can verify every answer
- ✅ Remembers **conversation history** within a session
- ✅ **Never re-embeds** the same PDF twice — loads from disk after first run
- ✅ Runs **completely free** — no paid API needed for embeddings

---

## 🖼 Demo

```
User: What is RAG and how does it work?

Answer: According to the document (Page 4), Retrieval Augmented Generation (RAG)
is a technique that combines large language models with a retrieval system to
produce more accurate and up-to-date answers. The RAG pipeline has two phases:
indexing (splitting documents into chunks and storing them as vectors) and
retrieval (finding relevant chunks and passing them to the LLM as context).
```

---

## 🏗 Architecture

```
                        INDEXING PHASE (runs once per PDF)
                        ───────────────────────────────────
PDF File
   │
   ▼
parser.py ──────────► Extract text from each page
   │                   (PyMuPDF for digital PDFs)
   │                   (Pytesseract OCR for scanned PDFs)
   ▼
chunker.py ─────────► Split into chunks
   │                   (1000 chars, 200 char overlap)
   │                   (attach page number to each chunk)
   ▼
vectorstore.py ─────► Convert chunks to vectors
   │                   (sentence-transformers, runs locally)
   ▼
ChromaDB ───────────► Save vectors to disk
                       (chroma_db/ folder)


                        RETRIEVAL PHASE (runs every question)
                        ──────────────────────────────────────
User Question
   │
   ▼
Embed question ─────► Convert to vector
   │                   (same embedding model)
   ▼
ChromaDB search ────► Find top 4 most similar chunks
   │                   (cosine similarity)
   ▼
rag_chain.py ───────► Format prompt with chunks + question
   │
   ▼
Groq LLM ───────────► Generate answer with page citations
   │                   (llama-3.1-8b-instant)
   ▼
Streamlit UI ───────► Display answer + conversation history
```

---

## 🛠 Tech Stack

| Layer | Tool | Why This Choice |
|---|---|---|
| PDF Parsing | PyMuPDF (fitz) | Faster and more reliable than PyPDF2, handles complex layouts |
| OCR | Pytesseract + Pillow | Industry standard OCR, handles scanned pages cleanly |
| Chunking | LangChain RecursiveCharacterTextSplitter | Splits on paragraphs first, then sentences — preserves meaning better than fixed splits |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Runs 100% locally, no API cost, strong performance for semantic search |
| Vector Database | ChromaDB | Runs locally with zero setup, persists to disk, perfect for single-user apps |
| LLM | Groq (llama-3.1-8b-instant) | Free tier with 14,400 requests/day, extremely fast inference |
| UI | Streamlit | Build a working web UI in pure Python with no frontend knowledge needed |

---

## 📁 Project Structure

```
pdf-chat-rag/
│
├── ingestion/
│   ├── parser.py          # PDF text extraction + OCR fallback for scanned pages
│   └── chunker.py         # Split pages into overlapping chunks for better retrieval
│
├── retrieval/
│   └── vectorstore.py     # Embed chunks, store in ChromaDB, load existing on rerun
│
├── chain/
│   └── rag_chain.py       # Connect retriever → prompt template → Groq LLM
│
├── eval/                  # Evaluation suite (coming soon)
│
├── app.py                 # Streamlit UI — main entry point
├── requirements.txt       # All Python dependencies
├── .env.example           # Template for environment variables
├── .gitignore             # Excludes venv, .env, chroma_db from git
└── README.md
```

---

## ⚙️ Design Decisions

**Why chunk size 1000 with 200 overlap?**
Through experimentation, 1000 characters (~150 words) captures enough context for a complete idea without pulling in irrelevant surrounding content. The 200 character overlap ensures that sentences spanning chunk boundaries are not lost — without overlap, an answer that sits at the edge of two chunks would be missed entirely.

**Why sentence-transformers over OpenAI embeddings?**
The `all-MiniLM-L6-v2` model runs locally with zero API cost, produces 384-dimensional embeddings, and performs surprisingly well on semantic similarity tasks. For a portfolio project that needs to be free and reproducible by anyone, local embeddings are the right call.

**Why ChromaDB over Pinecone or Weaviate?**
ChromaDB runs locally with no signup, no API key, and no network dependency. It persists data to disk automatically. For a single-user PDF chat app, there is no need for a hosted vector database — ChromaDB is simpler and faster for this use case.

**Why Groq over OpenAI?**
Groq's free tier offers 14,400 requests per day with extremely low latency (responses in under 1 second). The `llama-3.1-8b-instant` model is more than capable for document Q&A. This keeps the project completely free while still using a production-quality LLM.

**Why retrieve top 4 chunks (k=4)?**
Retrieving too few chunks risks missing the answer. Retrieving too many fills the LLM's context window with irrelevant text and increases hallucination risk. k=4 at 1000 chars each gives ~4000 characters of context — enough to answer most questions without overwhelming the model.

---

## 🚀 Setup and Installation

### Prerequisites

- Python 3.10 or higher
- Git
- Tesseract OCR (for scanned PDFs)

### Step 1 — Clone the repository

```bash
git clone https://github.com/your-username/pdf-chat-rag.git
cd pdf-chat-rag
```

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python -m venv venv
source venv/bin/activate
```

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Install Tesseract OCR

**Windows:**
1. Download the installer from: https://github.com/UB-Mannheim/tesseract/wiki
2. Run the installer and keep the default path: `C:\Program Files\Tesseract-OCR\`
3. No code changes needed — `parser.py` already points to this path

**Mac:**
```bash
brew install tesseract
```

**Linux:**
```bash
sudo apt install tesseract-ocr
```

### Step 5 — Get a free Groq API key

1. Go to https://console.groq.com
2. Sign up (free, no credit card needed)
3. Click **API Keys** → **Create API Key**
4. Copy the key

### Step 6 — Set up environment variables

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_actual_key_here
```

### Step 7 — Run the app

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 💡 How to Use

1. **Upload a PDF** using the file uploader (supports normal and scanned PDFs)
2. Wait for indexing to complete (first time only — subsequent loads are instant)
3. **Type your question** in the text box
4. Click **Ask** and get an answer with page citations
5. Ask follow-up questions — conversation history is shown below

---

## 💰 Cost Breakdown

| Component | Cost |
|---|---|
| Embeddings (sentence-transformers) | Free — runs locally |
| Vector DB (ChromaDB) | Free — runs locally |
| LLM (Groq free tier) | Free — 14,400 requests/day |
| Deployment (Hugging Face Spaces) | Free |
| **Total** | **$0** |


---

## 📄 License

MIT License — feel free to use, modify, and build on this project.