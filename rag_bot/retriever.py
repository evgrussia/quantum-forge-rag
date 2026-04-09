"""Load the FAISS index built by scripts/build_index.py and retrieve
the top-k chunks for a query, with a confidence threshold so that
clearly off-domain queries are flagged for an "I don't know" refusal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .config import Settings


@dataclass
class Retrieved:
    doc: Document
    score: float

    @property
    def source(self) -> str:
        return self.doc.metadata.get("source", "?")

    @property
    def title(self) -> str:
        return self.doc.metadata.get("title", "?")

    @property
    def chunk_id(self) -> str:
        return self.doc.metadata.get("chunk_id", "?")


class Retriever:
    """Thin wrapper around the LangChain FAISS store."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embeddings = FastEmbedEmbeddings(model_name=settings.embed_model)
        self.store = FAISS.load_local(
            str(settings.index_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

    def search(self, query: str, k: int | None = None) -> List[Retrieved]:
        k = k or self.settings.top_k
        hits = self.store.similarity_search_with_score(query, k=k)
        return [Retrieved(doc=d, score=float(s)) for d, s in hits]

    def confident_hits(self, query: str, k: int | None = None) -> List[Retrieved]:
        """Return only chunks below the score threshold (= confidently relevant).
        Empty list signals 'I don't know'."""
        return [
            r for r in self.search(query, k=k)
            if r.score <= self.settings.score_threshold
        ]
