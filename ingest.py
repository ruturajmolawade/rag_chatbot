"""Load support docs, chunk them, embed, and persist to ChromaDB.

Run once after editing files in data/:
    python ingest.py
"""
from __future__ import annotations

import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "support_docs"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_CHUNK_CHARS = 1200


def load_documents(data_dir: Path) -> list[tuple[str, str]]:
    """Return (filename, text) for every .md file under data_dir."""
    docs = []
    for path in sorted(data_dir.glob("*.md")):
        docs.append((path.stem, path.read_text(encoding="utf-8")))
    return docs


def chunk_by_section(doc_name: str, text: str) -> list[dict]:
    """Split a markdown doc into chunks at ## headers.

    Each chunk carries the doc title + section title as a prefix so the
    embedding captures topical context, and metadata for citation.
    """
    title_match = re.match(r"#\s+(.+)", text)
    doc_title = title_match.group(1).strip() if title_match else doc_name

    sections = re.split(r"(?m)^##\s+", text)
    body_sections = sections[1:] if len(sections) > 1 else sections

    chunks: list[dict] = []
    for section in body_sections:
        section = section.strip()
        if not section:
            continue
        section_title, _, section_body = section.partition("\n")
        section_title = section_title.strip()
        section_body = section_body.strip()
        prefixed = f"{doc_title} — {section_title}\n\n{section_body}"

        # If a section is unusually long, split it further on blank lines.
        if len(prefixed) <= MAX_CHUNK_CHARS:
            pieces = [prefixed]
        else:
            pieces = _split_long(prefixed, MAX_CHUNK_CHARS)

        for piece in pieces:
            chunks.append(
                {
                    "text": piece,
                    "doc": doc_name,
                    "section": section_title,
                }
            )
    return chunks


def _split_long(text: str, max_chars: int) -> list[str]:
    paragraphs = text.split("\n\n")
    out, buf = [], ""
    for p in paragraphs:
        if len(buf) + len(p) + 2 <= max_chars:
            buf = f"{buf}\n\n{p}" if buf else p
        else:
            if buf:
                out.append(buf)
            buf = p
    if buf:
        out.append(buf)
    return out


def main() -> None:
    print(f"Loading documents from {DATA_DIR}...")
    docs = load_documents(DATA_DIR)
    if not docs:
        raise SystemExit(f"No .md files found in {DATA_DIR}")

    all_chunks: list[dict] = []
    for name, text in docs:
        all_chunks.extend(chunk_by_section(name, text))
    print(f"Produced {len(all_chunks)} chunks from {len(docs)} documents.")

    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    texts = [c["text"] for c in all_chunks]
    embeddings = embedder.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    print(f"Writing to ChromaDB at {CHROMA_DIR}")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Reset the collection so re-running this script is idempotent.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[f"{c['doc']}::{i}" for i, c in enumerate(all_chunks)],
        documents=texts,
        embeddings=[e.tolist() for e in embeddings],
        metadatas=[{"doc": c["doc"], "section": c["section"]} for c in all_chunks],
    )
    print(f"Done. Collection '{COLLECTION_NAME}' has {collection.count()} chunks.")


if __name__ == "__main__":
    main()
