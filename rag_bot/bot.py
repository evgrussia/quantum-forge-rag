"""High-level RAGBot class wiring retriever + prompt + LLM together."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .config import Settings
from .defense import DefenseFlags, apply_defenses
from .llm import make_llm, set_last_hits
from .prompts import build_messages, format_context
from .retriever import Retrieved, Retriever


@dataclass
class RAGAnswer:
    question: str
    answer: str
    hits: List[Retrieved] = field(default_factory=list)
    refused: bool = False
    backend: str = ""
    defense_audit: List[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"Q: {self.question}"]
        if self.hits:
            lines.append("Retrieved chunks:")
            for i, h in enumerate(self.hits, start=1):
                lines.append(
                    f"  [{i}] score={h.score:.4f} {h.source} chunk={h.doc.metadata.get('chunk_index')}"
                )
        else:
            lines.append("Retrieved chunks: (none above threshold — refusal path)")
        lines.append("")
        lines.append(self.answer)
        return "\n".join(lines)


class RAGBot:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.retriever = Retriever(self.settings)
        self.llm = make_llm(self.settings)
        self.defense_flags = DefenseFlags(
            sanitize_chunks=self.settings.defense_sanitize_chunks,
            drop_high_risk_chunks=self.settings.defense_drop_high_risk,
        )

    def ask(self, question: str) -> RAGAnswer:
        raw_hits = self.retriever.confident_hits(question)

        # Defense layer: sanitize / drop chunks before they reach the LLM.
        hits, audit = apply_defenses(raw_hits, self.defense_flags)

        if not hits:
            # No confident retrieval (or every chunk dropped by defenses)
            # -> refusal path. We still call the LLM so the answer follows
            # the same Reasoning/Answer format.
            set_last_hits([])
            messages = build_messages(question, [])
            answer = self.llm(messages)
            return RAGAnswer(
                question=question,
                answer=answer,
                hits=[],
                refused=True,
                backend=self.settings.llm_backend,
                defense_audit=audit,
            )

        set_last_hits(hits)
        messages = build_messages(question, hits)
        answer = self.llm(messages)
        refused = "I don't know based on the knowledge base" in answer
        return RAGAnswer(
            question=question,
            answer=answer,
            hits=hits,
            refused=refused,
            backend=self.settings.llm_backend,
            defense_audit=audit,
        )

    def explain_prompt(self, question: str) -> str:
        """Return the full prompt that would be sent to the LLM (for debug)."""
        hits = self.retriever.confident_hits(question)
        return (
            f"--- system ---\n{build_messages(question, hits)[0]['content']}\n"
            f"--- context ---\n{format_context(hits)}\n"
            f"--- question ---\n{question}\n"
        )
