# RAG Document Chat

An end-to-end Retrieval-Augmented Generation (RAG) pipeline with a Streamlit web app.
Upload documents, ask questions, and get answers with cited sources.

**Live app:** _paste your Streamlit link here after deploying_

## Pipeline

```
Files (PDF/DOCX/TXT/MD) -> Load -> Chunk -> Embed -> FAISS index
                                                        |
Question -> rewrite follow-up -> Embed -> Retrieve top-k -> Prompt + LLM -> Answer with citations
```

| Stage      | Tool                                                    |
|------------|---------------------------------------------------------|
| Loading    | pypdf, python-docx                                      |
| Chunking   | LangChain `RecursiveCharacterTextSplitter`              |
| Embeddings | FastEmbed with `BAAI/bge-small-en-v1.5` (no key needed) |
| Vector DB  | FAISS (cosine similarity)                               |
| LLM        | `openai/gpt-oss-120b` or `gpt-oss-20b` on Groq          |
| Web app    | Streamlit                                               |

## Features

- Multiple file upload (PDF, DOCX, TXT, Markdown)
- Adjustable chunk size, overlap, top-k and temperature
- Streaming answers with source passages and similarity scores
- Follow-up questions are rewritten using the chat history before retrieval
- A built-in sample document for quick testing

## Project files

```
app.py                  Streamlit user interface
rag_pipeline.py         The RAG pipeline
requirements.txt        Python packages
sample_docs/            Sample document
.streamlit/config.toml  Theme and upload limit
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Get a free API key at <https://console.groq.com/keys>. Either paste it into the sidebar, or copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put the key there.

## Deploy on Streamlit Community Cloud

1. Create a new **public** repository on GitHub and upload all project files, including the
   `.streamlit/config.toml` and `sample_docs` folders. Do **not** upload `secrets.toml`.
2. Sign in at <https://share.streamlit.io> with GitHub.
3. Click **Create app**, choose the repository and branch, and set the main file to `app.py`.
4. Open **Advanced settings**, select Python **3.12**, and add this under **Secrets**:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
5. Click **Deploy**. The first build takes a few minutes.

If the key is stored in Secrets, everyone who opens the app uses your Groq quota.
