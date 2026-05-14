"""Retrieve relevant chunks from ChromaDB and generate a grounded answer with Ollama."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
import ollama
from sentence_transformers import SentenceTransformer

CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "support_docs"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.2"
TOP_K = 4

SYSTEM_PROMPT = """You are Acme Shop's customer support assistant.
Answer the customer's question using only the context provided below.
If the context does not contain the answer, say you don't have that
information and suggest contacting human support. Be concise (2-4 sentences),
friendly, and cite the source section in square brackets like [shipping:Tracking].
"""


@dataclass
class Retrieved:
    text: str
    doc: str
    section: str
    distance: float

    @property
    def citation(self) -> str:
        return f"{self.doc}:{self.section}"


class RAGPipeline:
    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        embed_model_name: str = EMBED_MODEL_NAME,
        llm_model: str = LLM_MODEL,
        top_k: int = TOP_K,
    ):
        if not chroma_dir.exists():
            raise FileNotFoundError(
                f"Chroma DB not found at {chroma_dir}. Run `python ingest.py` first."
            )
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_collection(collection_name)
        self.embedder = SentenceTransformer(embed_model_name)
        self.llm_model = llm_model
        self.top_k = top_k

    def retrieve(self, query: str) -> list[Retrieved]:
        query_vec = self.embedder.encode([query], normalize_embeddings=True)[0].tolist()
        result = self.collection.query(query_embeddings=[query_vec], n_results=self.top_k)
        out = []
        for text, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            out.append(
                Retrieved(
                    text=text,
                    doc=meta["doc"],
                    section=meta["section"],
                    distance=dist,
                )
            )
        return out

    def build_prompt(self, query: str, hits: list[Retrieved]) -> list[dict]:
        context_blocks = []
        for h in hits:
            context_blocks.append(f"[{h.citation}]\n{h.text}")
        context = "\n\n---\n\n".join(context_blocks)
        user_msg = (
            f"Context:\n{context}\n\n"
            f"Customer question: {query}\n\n"
            f"Answer using only the context above. Cite sources inline."
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    def answer(self, query: str) -> tuple[str, list[Retrieved]]:
        hits = self.retrieve(query)
        messages = self.build_prompt(query, hits)
        response = ollama.chat(model=self.llm_model, messages=messages)
        return response["message"]["content"], hits


if __name__ == "__main__":
    # CLI smoke test
    rag = RAGPipeline()
    while True:
        try:
            q = input("\nQuestion (Ctrl-C to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        answer, hits = rag.answer(q)
        print(f"\nAnswer:\n{answer}\n")
        print("Sources:")
        for h in hits:
            print(f"  - [{h.citation}]  (distance={h.distance:.3f})")
