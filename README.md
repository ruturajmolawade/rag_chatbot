# RAG Customer Support Chatbot

A retrieval-augmented generation chatbot that answers questions about a
fictional e-commerce shop ("Acme Shop") using a corpus of support docs.
Built end-to-end with local-only components: ChromaDB for vector search,
`sentence-transformers` for embeddings, and Ollama (`llama3.2`) for
generation.

## What I learned

- The five stages of a RAG pipeline: **load → chunk → embed → retrieve → generate**
- How to choose a chunking strategy for structured docs (section-aware vs. blind splitting)
- How to persist and query a vector store with ChromaDB
- How to ground LLM outputs in retrieved context with citations
- The knobs that matter in practice: chunk size, `top_k`, embedding model, prompt design

## Architecture

```
  data/*.md
     │
     ▼  (ingest.py)
  load + section-chunk
     │
     ▼
  embed with all-MiniLM-L6-v2  ──►  ChromaDB (chroma_db/)
                                          ▲
                                          │  (rag.py)
                                  query embedding
                                          │
   user question ─────────────────────────┘
                                          │
                                          ▼
                            top-k chunks + system prompt
                                          │
                                          ▼
                                  Ollama (llama3.2)
                                          │
                                          ▼
                            grounded answer + citations
                                          │
                                          ▼  (app.py)
                                     Gradio UI
```

## Setup

Prereqs: Python 3.10+, [Ollama](https://ollama.com) running locally with `llama3.2` pulled.

```bash
cd rag_chatbot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# pull the LLM if you haven't already
ollama pull llama3.2
```

## Usage

**1. Ingest the knowledge base** (run once, and again whenever you edit `data/`):

```bash
python ingest.py
```

This creates `chroma_db/` with embedded chunks.

**2. Smoke-test the pipeline from the CLI:**

```bash
python rag.py
```

**3. Launch the Gradio chat UI:**

```bash
python app.py
```

Open the local URL Gradio prints (usually `http://127.0.0.1:7860`).

## Project layout

```
rag_chatbot/
├── README.md
├── requirements.txt
├── data/                    # sample support docs (markdown)
│   ├── shipping.md
│   ├── returns.md
│   ├── billing.md
│   ├── account.md
│   └── product.md
├── ingest.py                # load → chunk → embed → persist
├── rag.py                   # retrieve + generate
├── app.py                   # Gradio chat UI
└── chroma_db/               # vector store (created by ingest.py; gitignore)
```

## How RAG works here

**Chunking** (`ingest.py`). Each markdown file is split at `##` headers. Each
chunk is prefixed with `<doc-title> — <section-title>` so the embedding
captures topical context, not just the body text. Sections longer than
1200 chars are sub-split on blank lines.

**Embedding**. `sentence-transformers/all-MiniLM-L6-v2` produces 384-dim
vectors. Embeddings are L2-normalized so cosine similarity becomes a dot
product. ChromaDB is configured with `hnsw:space=cosine`.

**Retrieval** (`rag.py`). The user's question is embedded with the same
model and the top-`k` (default 4) chunks are pulled from ChromaDB.

**Generation**. Retrieved chunks are formatted with `[doc:section]` tags
and stuffed into the user message. The system prompt instructs the model
to answer **only** from the context and cite the source inline. If the
context doesn't contain the answer, the model is told to say so rather
than hallucinate — this is the single most important guardrail in RAG.

## Tuning knobs

| Knob | File | Effect |
|------|------|--------|
| `TOP_K` | `rag.py` | Higher = more context, more tokens, slower. 3–6 is a good range. |
| `MAX_CHUNK_CHARS` | `ingest.py` | Smaller chunks = more precise retrieval, but more chunks needed for the same context. |
| `EMBED_MODEL_NAME` | both | `all-MiniLM-L6-v2` is fast and tiny. Try `BAAI/bge-small-en-v1.5` or `bge-large` for higher quality. |
| `LLM_MODEL` | `rag.py` | Swap to `mistral` or any model in `ollama list`. Bigger models follow citation instructions better. |
| `SYSTEM_PROMPT` | `rag.py` | The "don't make things up" guardrail lives here. |

## Things to try

- Drop one of the source docs and ask a question that only it can answer — confirm the bot refuses cleanly.
- Add a doc with conflicting information and watch how the model handles it.
- Switch the embedder to a larger model and measure whether retrieval improves on edge-case queries.
- Add a re-ranker (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) between retrieval and generation.
- Replace the section chunker with a fixed-size recursive splitter and compare retrieval quality.

