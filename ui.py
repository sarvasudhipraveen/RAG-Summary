"""
Streamlit Frontend — RAG Document Q&A
Run: streamlit run ui.py
"""

import streamlit as st
import requests

API_URL = "http://localhost:8000"   # FastAPI backend

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📄",
    layout="wide",
)

st.title("📄 RAG Document Q&A System")
st.caption("Upload documents → Ask questions → Get AI answers with sources")

# ── Sidebar: Upload & Document List ──────────────────────────────────────────
with st.sidebar:
    st.header("📁 Documents")

    uploaded = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded:
        for f in uploaded:
            with st.spinner(f"Indexing {f.name}..."):
                resp = requests.post(
                    f"{API_URL}/upload",
                    files={"file": (f.name, f.read(), f.type)},
                )
            if resp.ok:
                st.success(f"✅ {resp.json()['message']}")
            else:
                st.error(f"❌ {resp.json().get('detail', 'Upload failed')}")

    st.divider()

    # List indexed docs
    try:
        docs = requests.get(f"{API_URL}/documents").json().get("documents", [])
        if docs:
            st.subheader("Indexed documents")
            for d in docs:
                st.markdown(f"- `{d}`")
        else:
            st.info("No documents yet. Upload one above.")
    except Exception:
        st.warning("Backend not reachable. Start the FastAPI server first.")

    if st.button("🗑️ Clear all documents", type="secondary"):
        requests.delete(f"{API_URL}/documents")
        st.rerun()

# ── Main: Q&A Interface ───────────────────────────────────────────────────────
col1, col2 = st.columns([2, 1])

with col1:
    # Chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("📎 Sources used"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['source']}** (chunk {s['chunk_id']})")
                        st.caption(s["text_preview"])

    # Question input
    if question := st.chat_input("Ask a question about your documents..."):
        # Show user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        # Call backend
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    resp = requests.post(
                        f"{API_URL}/ask",
                        json={"question": question, "top_k": 3},
                    )
                    if resp.ok:
                        data = resp.json()
                        st.write(data["answer"])
                        st.caption(f"Confidence: {data['confidence']:.0%}")
                        with st.expander("📎 Sources used"):
                            for s in data["sources"]:
                                st.markdown(f"**{s['source']}** (chunk {s['chunk_id']})")
                                st.caption(s["text_preview"])

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": data["answer"],
                            "sources": data["sources"],
                        })
                    else:
                        err = resp.json().get("detail", "Error")
                        st.error(f"❌ {err}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot connect to backend. Run: uvicorn app:app --reload")

with col2:
    st.subheader("⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (top_k)", 1, 8, 3)
    st.caption("More chunks = more context but slower/costlier")

    st.divider()
    st.subheader("🧠 How it works")
    st.markdown("""
    1. **Upload** — PDF/TXT split into ~500-char chunks
    2. **Embed** — each chunk → 384-dim vector (MiniLM)
    3. **Store** — vectors saved in ChromaDB (local disk)
    4. **Query** — your question embedded → cosine similarity search
    5. **Generate** — top chunks + question → LLM → answer
    """)
