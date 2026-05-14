"""Gradio chat UI for the RAG customer support bot.

Run:
    python app.py
"""
from __future__ import annotations

import gradio as gr

from rag import RAGPipeline

rag = RAGPipeline()


def respond(message: str, history: list[dict]) -> str:
    answer, hits = rag.answer(message)
    sources = "\n".join(f"- `{h.citation}` (distance {h.distance:.3f})" for h in hits)
    return f"{answer}\n\n---\n**Sources retrieved**\n{sources}"


demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="Acme Shop Support",
    description=(
        "Ask anything about shipping, returns, billing, your account, or our products. "
        "Answers are grounded in the support docs under `data/`."
    ),
    examples=[
        "How long do refunds take?",
        "Can I change my shipping address after ordering?",
        "Do you ship to PO boxes?",
        "What payment methods do you accept?",
        "How do I enable two-factor authentication?",
    ],
)


if __name__ == "__main__":
    demo.launch()
