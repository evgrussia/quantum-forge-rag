"""Pluggable LLM backends for the RAG bot.

Three backends are supported:

  * "openai"            — official OpenAI API or Azure OpenAI (cloud).
  * "openai_compatible" — any local server that exposes the OpenAI chat
                          completions schema, e.g. Ollama on port 11434
                          (with the openai-compat layer), LM Studio,
                          vLLM, llama.cpp server. Selected automatically
                          when OPENAI_BASE_URL is set.
  * "offline"           — a deterministic, dependency-free fallback that
                          performs *extractive* answering: it stitches
                          the most relevant chunks together and produces
                          a Reasoning + Answer block in the same format
                          the few-shot examples teach. Used when no API
                          key is available, so the demo and tests can
                          run end-to-end in CI without secrets.

The interface is a single function `chat(messages) -> str`.
"""
from __future__ import annotations

import re
from typing import Callable, List

from .config import Settings
from .retriever import Retrieved


def make_llm(settings: Settings) -> Callable[[list[dict]], str]:
    backend = settings.llm_backend.lower()
    if backend in ("openai", "openai_compatible"):
        return _make_openai_chat(settings)
    if backend == "offline":
        return _offline_chat
    raise ValueError(f"Unknown LLM backend: {settings.llm_backend!r}")


# ---------------------------------------------------------------------------
# OpenAI / OpenAI-compatible backend
# ---------------------------------------------------------------------------
def _make_openai_chat(settings: Settings) -> Callable[[list[dict]], str]:
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "openai package is not installed. Run `pip install openai`."
        ) from exc

    client = OpenAI(
        api_key=settings.llm_api_key or "sk-no-key",
        base_url=settings.llm_base_url,  # None = default openai.com
    )

    def chat(messages: list[dict]) -> str:
        resp = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=settings.llm_temperature,
        )
        return resp.choices[0].message.content or ""

    return chat


# ---------------------------------------------------------------------------
# Offline extractive fallback
# ---------------------------------------------------------------------------
# This backend never invents content. It produces a Reasoning + Answer
# block by extracting the sentences from the retrieved chunks that look
# most useful for the question. The output mimics the format from the
# few-shot examples so the rest of the bot logic (parsing, citations,
# evaluation) does not have to special-case it.

# A reference to the most recent retrieved hits, set by RAGBot before each
# call. We avoid changing the message-based interface so swapping in a
# real LLM later requires no code changes elsewhere.
_LAST_HITS: list[Retrieved] = []


def set_last_hits(hits: list[Retrieved]) -> None:
    global _LAST_HITS
    _LAST_HITS = hits


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p for p in parts if len(p) > 15]


def _score_sentence(sentence: str, q_terms: set[str]) -> int:
    s_terms = {w.lower().strip(".,!?;:'\"") for w in sentence.split()}
    return len(s_terms & q_terms)


def _offline_chat(messages: list[dict]) -> str:
    """Build a deterministic Reasoning/Answer block from the last hits."""
    last_user = messages[-1]["content"]
    m = re.search(r"QUESTION:\s*(.+?)\s*$", last_user, re.S)
    question = m.group(1).strip() if m else last_user

    if not _LAST_HITS:
        return (
            "Reasoning:\n"
            "1. No relevant chunks were retrieved from the knowledge base for "
            "this question.\n\n"
            "Answer: I don't know based on the knowledge base."
        )

    q_terms = {
        w.lower().strip(".,!?;:'\"")
        for w in question.split()
        if len(w) > 3
    }
    # Drop common stop words so they don't dominate the score.
    stop = {
        "what", "who", "where", "when", "which", "does", "with", "from",
        "into", "that", "this", "have", "their", "they", "them", "and",
        "the", "for", "are", "was", "were", "his", "her", "its", "you",
        "your", "about", "tell", "describe", "name",
    }
    q_terms -= stop

    scored: list[tuple[int, str, str]] = []
    for hit in _LAST_HITS:
        for sent in _split_sentences(hit.doc.page_content):
            score = _score_sentence(sent, q_terms)
            if score > 0:
                scored.append((score, sent, hit.source))

    if not scored:
        # Fall back to the first sentence of the top chunk so we still
        # produce a citation. The grounding is weak, but the structure
        # is preserved for the demo log.
        top = _LAST_HITS[0]
        first = _split_sentences(top.doc.page_content)[:1]
        sentence = first[0] if first else top.doc.page_content[:200]
        return (
            "Reasoning:\n"
            "1. No retrieved sentence directly matches the question terms.\n"
            f"2. Top-1 chunk from {top.source} mentions: \"{sentence}\".\n\n"
            f"Answer: I don't know based on the knowledge base."
        )

    scored.sort(key=lambda t: -t[0])
    top_sentences = scored[:3]

    reasoning_lines = ["Reasoning:"]
    for i, (_, sent, src) in enumerate(top_sentences, start=1):
        reasoning_lines.append(f"{i}. From [{src}]: {sent}")

    answer_sentence = top_sentences[0][1]
    sources = sorted({src for _, _, src in top_sentences})
    citation = " ".join(f"[{s}]" for s in sources)
    return (
        "\n".join(reasoning_lines)
        + "\n\n"
        + f"Answer: {answer_sentence} {citation}"
    )
