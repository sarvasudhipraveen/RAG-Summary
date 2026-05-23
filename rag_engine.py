"""
RAG Engine
==========
Handles: Document loading → Chunking → Embedding → Vector Store → Retrieval → Generation
"""

import os
import io
import hashlib
from typing import Optional

# ── LangChain imports ─────────────────────────────────────────────────────────
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings   # FREE, no API key
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.schema import Document
from langchain_openai import ChatOpenAI                             # swap to any LLM
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import tempfile


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION  (edit these)
# ─────────────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"  # runs locally, free
CHROMA_DIR        = "./chroma_db"                              # persisted on disk
CHUNK_SIZE        = 500    # characters per chunk
CHUNK_OVERLAP     = 50     # overlap to preserve context across chunks
LLM_MODEL         = "gpt-3.5-turbo"                           # or "gpt-4o"
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")           # set in .env

# Custom RAG prompt — tells the LLM to stick to the retrieved context
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Answer the question using ONLY the
provided context. If the answer is not in the context, say "I don't have enough
information to answer that."

Context:
{context}

Question: {question}

Answer:"""
)
# ─────────────────────────────────────────────────────────────────────────────


class RAGEngine:
    """
    Core RAG pipeline:
      ingest_document() → splits + embeds → stores in ChromaDB
      answer()          → retrieves relevant chunks → feeds to LLM
    """

    def __init__(self):
        # Load embedding model once (downloads ~90 MB on first run)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},  # change to "cuda" if GPU available
        )

        # Persistent vector store
        self.vector_store = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
            collection_name="documents",
        )

        # Text splitter — RecursiveCharacterTextSplitter is the best default
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],  # tries paragraph first
        )

        # LLM for generation (requires OPENAI_API_KEY)
        # Swap ChatOpenAI for any other LangChain-compatible LLM:
        #   from langchain_community.llms import Ollama → Ollama(model="llama3")
        self._llm = None  # lazy-loaded so app starts without API key

    # ── Document ingestion ────────────────────────────────────────────────────

    def ingest_document(self, file_bytes: bytes, filename: str) -> dict:
        """
        Load → chunk → embed → store in ChromaDB.
        Returns how many chunks were created.
        """
        docs = self._load_bytes(file_bytes, filename)

        # Add source metadata to every chunk
        chunks = self.splitter.split_documents(docs)
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "source": filename,
                "chunk_id": i,
                "doc_hash": hashlib.md5(file_bytes).hexdigest()[:8],
            })

        self.vector_store.add_documents(chunks)
        self.vector_store.persist()

        return {"chunks": len(chunks), "filename": filename}

    def _load_bytes(self, file_bytes: bytes, filename: str) -> list[Document]:
        """Write bytes to a temp file and load with the right LangChain loader."""
        suffix = ".pdf" if filename.endswith(".pdf") else ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        else:
            loader = TextLoader(tmp_path, encoding="utf-8")

        docs = loader.load()
        os.unlink(tmp_path)  # clean up temp file
        return docs

    # ── Retrieval + Generation ─────────────────────────────────────────────────

    def answer(self, question: str, top_k: int = 3) -> dict:
        """
        1. Embed the question
        2. Retrieve top_k most similar chunks (cosine similarity)
        3. Feed chunks + question to LLM
        4. Return answer + sources
        """
        # Step 1 & 2: Semantic search
        retriever = self.vector_store.as_retriever(
            search_type="similarity",          # or "mmr" for diverse results
            search_kwargs={"k": top_k},
        )

        # Step 3: Generation
        llm = self._get_llm()
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",                # "stuff" = pack all chunks into one prompt
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": RAG_PROMPT},
        )

        result = qa_chain({"query": question})

        # Build source list for the response
        sources = [
            {
                "source": doc.metadata.get("source", "unknown"),
                "chunk_id": doc.metadata.get("chunk_id", 0),
                "text_preview": doc.page_content[:200] + "...",
            }
            for doc in result["source_documents"]
        ]

        # Simple confidence heuristic — real apps use reranker scores
        confidence = round(1.0 - (0.1 * len(sources)), 2)

        return {
            "answer": result["result"],
            "sources": sources,
            "confidence": max(confidence, 0.1),
        }

    # ── Utility ───────────────────────────────────────────────────────────────

    def has_documents(self) -> bool:
        return self.doc_count() > 0

    def doc_count(self) -> int:
        return self.vector_store._collection.count()

    def list_documents(self) -> list[str]:
        """Return unique filenames in the vector store."""
        results = self.vector_store._collection.get(include=["metadatas"])
        names = {m.get("source", "") for m in results["metadatas"]}
        return sorted(names)

    def clear(self):
        self.vector_store._collection.delete(
            where={"source": {"$ne": ""}}  # delete all
        )
        self.vector_store.persist()

    def _get_llm(self):
        """Lazy-load LLM to avoid crashing on startup without API key."""
        if self._llm is None:
            if not OPENAI_API_KEY:
                raise RuntimeError(
                    "OPENAI_API_KEY not set. "
                    "Set it in .env or replace ChatOpenAI with Ollama."
                )
            self._llm = ChatOpenAI(
                model=LLM_MODEL,
                temperature=0,                 # 0 = deterministic, good for Q&A
                openai_api_key=OPENAI_API_KEY,
            )
        return self._llm
