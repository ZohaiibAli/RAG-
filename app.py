"""Streamlit web application for the RAG pipeline."""

from pathlib import Path

import groq
import streamlit as st

import rag_pipeline as rag

SAMPLE_FILE = Path(__file__).parent / "sample_docs" / "rag_guide.md"
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
SUGGESTIONS = [
    "What is RAG?",
    "Why is chunk overlap useful?",
    "What are the limitations of RAG?",
]

st.set_page_config(page_title="RAG document chat", page_icon=":material/menu_book:")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("store", None)
st.session_state.setdefault("doc_names", [])


@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def get_embedder():
    return rag.load_embedder()


def get_secret_key() -> str:
    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except FileNotFoundError:  # no secrets.toml
        return ""


def build_index(files: list[tuple[str, bytes]], chunk_size: int, overlap: int) -> None:
    pages = []
    for name, data in files:
        try:
            loaded = rag.load_document(name, data)
        except Exception as error:  # a damaged file should not stop the others
            st.error(f"Could not read {name}: {error}")
            continue
        if not loaded:
            st.warning(f"No text found in {name}. Scanned PDFs need OCR first.")
        pages.extend(loaded)

    chunks = rag.split_pages(pages, chunk_size, overlap)
    if not chunks:
        st.error("Nothing to index. Please upload a document that contains text.")
        return

    embedder = get_embedder()
    with st.spinner(f"Embedding {len(chunks)} chunks..."):
        st.session_state.store = rag.VectorStore(embedder, chunks)
    st.session_state.doc_names = sorted({page.source for page in pages})
    st.session_state.messages = []


def show_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)})", icon=":material/description:"):
        for number, source in enumerate(sources, start=1):
            st.markdown(f"**[{number}] {source['label']}** · similarity {source['score']:.2f}")
            st.text(source["text"])


# Sidebar: configuration and document ingestion
with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader(
        "Upload files", type=rag.SUPPORTED_TYPES, accept_multiple_files=True
    )

    with st.expander("Settings", icon=":material/tune:"):
        model = st.selectbox("Language model", MODELS)
        chunk_size = st.slider("Chunk size (characters)", 300, 2000, 1000, 100)
        overlap = st.slider("Chunk overlap (characters)", 0, 250, 150, 10)
        top_k = st.slider("Chunks retrieved per question", 1, 8, 4)
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.1)
        st.caption("Chunk settings apply the next time you process documents.")

    if st.button("Process documents", type="primary", disabled=not uploads, width="stretch"):
        build_index([(f.name, f.getvalue()) for f in uploads], chunk_size, overlap)

    if st.button("Try the sample document", width="stretch"):
        build_index([(SAMPLE_FILE.name, SAMPLE_FILE.read_bytes())], chunk_size, overlap)

    api_key = get_secret_key()
    if not api_key:
        api_key = st.text_input(
            "Groq API key", type="password", help="Create a free key at console.groq.com/keys"
        ).strip()

    if st.session_state.messages and st.button("Clear chat", icon=":material/delete:", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# Main area: chat
st.title("Chat with your documents")
st.caption("A Retrieval-Augmented Generation app built with FastEmbed, FAISS, Groq and Streamlit.")

store = st.session_state.store

if store is None:
    st.info(
        "Upload documents in the sidebar and click **Process documents**, "
        "or click **Try the sample document**.",
        icon=":material/upload_file:",
    )
    with st.container(border=True):
        st.subheader("How it works")
        st.markdown(
            "1. **Load** the text from your files\n"
            "2. **Chunk** it into overlapping pieces\n"
            "3. **Embed** each chunk with `BAAI/bge-small-en-v1.5`\n"
            "4. **Store** the vectors in a FAISS index\n"
            "5. **Retrieve** the chunks closest to your question\n"
            "6. **Generate** an answer with citations using a Groq-hosted model"
        )
    st.stop()

with st.container(horizontal=True):
    st.metric("Documents", len(st.session_state.doc_names), border=True)
    st.metric("Chunks indexed", len(store.chunks), border=True)
st.caption("Indexed: " + ", ".join(st.session_state.doc_names))

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

suggestion = None
if not st.session_state.messages and st.session_state.doc_names == [SAMPLE_FILE.name]:
    suggestion = st.pills("Try asking", SUGGESTIONS)

question = st.chat_input("Ask a question about your documents") or suggestion

if question:
    if not api_key:
        st.warning("Enter your Groq API key in the sidebar to get answers.", icon=":material/key:")
        st.stop()

    history = list(st.session_state.messages)
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            client = groq.Groq(api_key=api_key)
            with st.spinner("Searching your documents..."):
                search_query = rag.rewrite_question(client, model, question, history)
                results = store.search(search_query, top_k)
            answer = st.write_stream(
                rag.generate_answer(client, model, search_query, results, temperature)
            )
        except groq.AuthenticationError:
            st.error("Groq rejected the API key. Please check it and try again.")
            st.stop()
        except groq.RateLimitError:
            st.error("Groq rate limit reached. Wait a minute, or retrieve fewer chunks.")
            st.stop()
        except groq.APIError as error:
            st.error(f"Groq request failed: {error.message}")
            st.stop()

        sources = [
            {"label": r.chunk.label, "score": r.score, "text": r.chunk.text} for r in results
        ]
        show_sources(sources)

    # Saved only after a successful answer, so a failed request leaves no half turn.
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": sources},
    ]
    if suggestion:
        st.rerun()
