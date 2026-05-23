# 📄 RAG Document Q&A System

> **Resume-ready project** — demonstrates LangChain, ChromaDB, vector embeddings, FastAPI, and Streamlit.

## 🏗️ Architecture

```
User uploads PDF/TXT
        │
        ▼
  [Document Loader]  ←── PyPDFLoader / TextLoader
        │
        ▼
  [Text Splitter]    ←── RecursiveCharacterTextSplitter (500 chars, 50 overlap)
        │
        ▼
  [Embedding Model]  ←── HuggingFace MiniLM (FREE, runs locally)
        │
        ▼
  [ChromaDB]         ←── Persisted vector store on disk
        │
  ── ask question ──
        │
        ▼
  [Retriever]        ←── Cosine similarity search, top-k chunks
        │
        ▼
  [LLM (GPT/Ollama)] ←── Context + question → answer
        │
        ▼
   JSON response     ←── answer + source chunks + confidence
```

## 🚀 Quick Setup (5 minutes)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your API key
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

**Free alternative (no API key needed):**
```bash
# Install Ollama from https://ollama.ai
ollama pull llama3

# Then in rag_engine.py, replace:
#   from langchain_openai import ChatOpenAI
# with:
#   from langchain_community.llms import Ollama
#   self._llm = Ollama(model="llama3")
```

### 3. Start the backend
```bash
uvicorn app:app --reload
# Runs at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

### 4. Start the frontend (new terminal)
```bash
streamlit run ui.py
# Opens at http://localhost:8501
```

## 📡 API Endpoints

| Method | Endpoint       | Description                     |
|--------|----------------|---------------------------------|
| POST   | `/upload`      | Upload and index a PDF/TXT file |
| POST   | `/ask`         | Ask a question, get an answer   |
| GET    | `/documents`   | List all indexed documents      |
| DELETE | `/documents`   | Clear the vector store          |
| GET    | `/health`      | Health check                    |

### Example API call
```python
import requests

# Upload a document
with open("my_doc.pdf", "rb") as f:
    requests.post("http://localhost:8000/upload", files={"file": f})

# Ask a question
resp = requests.post("http://localhost:8000/ask", json={
    "question": "What is the main topic of this document?",
    "top_k": 3
})
print(resp.json()["answer"])
```

## 🧠 Key Concepts for Interviews

| Concept | What it does in this project |
|---|---|
| **Chunking** | Splits long docs into 500-char pieces the LLM can fit in context |
| **Embeddings** | Converts text to 384-dim vectors capturing semantic meaning |
| **Cosine Similarity** | Finds chunks most similar in meaning to the question |
| **ChromaDB** | Stores and searches millions of vectors efficiently |
| **RAG vs Fine-tuning** | RAG updates knowledge without retraining; fine-tuning changes model weights |
| **Hallucination reduction** | Grounding the LLM in retrieved context reduces made-up answers |

## 📈 How to Improve (for your resume)

- [ ] Add **reranking** with `cross-encoder/ms-marco-MiniLM` for better retrieval
- [ ] Add **conversation memory** — multi-turn Q&A
- [ ] Support **web URLs** as knowledge sources
- [ ] Add **evaluation** with RAGAS framework (measures faithfulness, relevancy)
- [ ] Deploy to **HuggingFace Spaces** (free hosting)
- [ ] Add **authentication** with JWT tokens

## 📁 File Structure
```
rag_qa_system/
├── app.py           ← FastAPI server (REST endpoints)
├── rag_engine.py    ← Core RAG logic (chunking, embedding, retrieval, generation)
├── ui.py            ← Streamlit frontend
├── requirements.txt ← All dependencies
├── .env.example     ← API key template
└── chroma_db/       ← Auto-created, persisted vector store
```
