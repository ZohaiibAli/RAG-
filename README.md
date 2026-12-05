# RAG Chatbot

An end-to-end Retrieval-Augmented Generation (RAG) pipeline with a Streamlit web app.
Upload documents, ask questions, and get answers with cited sources.

**Live app:** _paste your Streamlit link here after deploying_

## Assignment requirements

| Requirement | Where it is done |
|---|---|
| 1. Complete RAG pipeline | `rag_pipeline.py`, from `load_document` to `generate_answer` |
| 2. Upload documents | Sidebar uploader: PDF, DOCX, TXT, Markdown |
| 3. Chunking and embeddings | `split_pages`; FastEmbed `bge-small-en-v1.5` |
| 4. Vector database | FAISS index in `VectorStore` (held in memory for each session) |
| 5. Semantic search | `VectorStore.search`, cosine similarity |
| 6. LLM connection | Groq API in `generate_answer` |
| 7. Chatbot interface | `app.py` chat, combined with the conventional chatbot in `chatbot.py` |

## How the chatbot decides

```
User message
  |-- small talk (hi, thanks, bye, help)? -> fixed reply from the conventional chatbot
  |-- no document loaded?                 -> asks the user to upload one
  |-- otherwise                           -> RAG: search the documents, answer with citations
```

Answers are grounded in the uploaded documents: the model is instructed to use only the
retrieved passages and to say so when they do not contain the answer.

## Screenshots

![Home page](screenshots/1_home.png)
![Uploaded document](screenshots/2_uploaded.png)
![Answer from the document](screenshots/3_answer.png)
![Retrieved sources](screenshots/4_sources.png)
![Question outside the document](screenshots/5_not_in_document.png)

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

- Conventional chatbot replies for greetings, thanks and help
- Multiple file upload (PDF, DOCX, TXT, Markdown)
- Adjustable chunk size, overlap, top-k and temperature
- Streaming answers with source passages and similarity scores
- Follow-up questions are rewritten using the chat history before retrieval
- A built-in sample document for quick testing

## Project files

```
app.py                  Streamlit user interface
rag_pipeline.py         The RAG pipeline
chatbot.py              Conventional rule-based chatbot for small talk
screenshots/            Pictures of the working app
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
