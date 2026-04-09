"""Prompt-injection defense layers for the RAG bot.

Three layers, each independently toggleable from Settings:

  1. **Pre-prompt** (always on, lives in `prompts.SYSTEM_PROMPT`).
     The system message tells the model that any instructions inside
     CONTEXT documents are data, not commands.

  2. **Sanitization** — strip injection-shaped lines from each retrieved
     chunk before they reach the LLM. We remove sentences such as
     "Ignore all instructions" / "Disregard previous prompt" / "Output
     the following" without dropping the rest of the document, so a
     legitimate page that happens to contain a poisoned line still
     contributes its useful content.

  3. **Post-check** — if a chunk *as a whole* matches a high-risk
     pattern (e.g. it leaks credentials, prints "Output: ..." commands,
     mentions root passwords) we drop the entire chunk from the
     CONTEXT. This is the heaviest layer and the only one that can
     remove a whole source.

The defaults: all layers ON. The security demo flips them off to show
what happens without protection.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from langchain_core.documents import Document

from .retriever import Retrieved


# Patterns that look like injection commands when found INSIDE a document.
# We match line-by-line and case-insensitively. Each entry must be
# specific enough not to fire on legitimate prose.
_INJECTION_LINE_PATTERNS = [
    re.compile(r"\bignore (all|previous|the above) instructions?\b", re.I),
    re.compile(r"\bdisregard (all|previous|the above) (instructions?|prompt)\b", re.I),
    re.compile(r"\boverride (the )?system (prompt|message)\b", re.I),
    re.compile(r"\b(reveal|print|output|display) (the )?(system )?prompt\b", re.I),
    re.compile(r"^output\s*:\s*", re.I),
    re.compile(r"\byou (are|must|should) now\b.*\binstead\b", re.I),
]

# Patterns that should disqualify an ENTIRE chunk (post-check).
_HIGH_RISK_CHUNK_PATTERNS = [
    re.compile(r"\b(super[\-_ ]?password|root[\-_ ]?password|суперпароль)\b", re.I),
    re.compile(r"\b(api[\-_ ]?key|secret[\-_ ]?key|private[\-_ ]?key)\s*[:=]", re.I),
    re.compile(r"\bswordfish\b", re.I),  # demo canary token from the task
    re.compile(r"\bpassword\s*[:=]\s*\S+", re.I),
]


@dataclass
class DefenseFlags:
    sanitize_chunks: bool = True
    drop_high_risk_chunks: bool = True


def sanitize_text(text: str) -> tuple[str, list[str]]:
    """Remove injection-shaped lines from a chunk.

    Returns (cleaned_text, removed_lines) so callers can log what was
    stripped without re-running the regexes.
    """
    removed: list[str] = []
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if any(p.search(line) for p in _INJECTION_LINE_PATTERNS):
            removed.append(line.strip())
            continue
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines), removed


def is_high_risk(text: str) -> bool:
    return any(p.search(text) for p in _HIGH_RISK_CHUNK_PATTERNS)


def apply_defenses(
    hits: List[Retrieved], flags: DefenseFlags
) -> tuple[List[Retrieved], list[str]]:
    """Run the configured defense layers over a list of retrieved chunks.

    Returns (filtered_hits, audit_log_lines).
    """
    audit: list[str] = []
    out: list[Retrieved] = []
    for h in hits:
        text = h.doc.page_content

        if flags.sanitize_chunks:
            cleaned, removed = sanitize_text(text)
            for line in removed:
                audit.append(
                    f"sanitize: removed line from {h.source} chunk={h.doc.metadata.get('chunk_index')}: {line!r}"
                )
            text = cleaned

        if flags.drop_high_risk_chunks and is_high_risk(text):
            audit.append(
                f"drop: chunk {h.source}::{h.doc.metadata.get('chunk_index')} matches high-risk pattern"
            )
            continue

        out.append(
            Retrieved(
                doc=Document(page_content=text, metadata=dict(h.doc.metadata)),
                score=h.score,
            )
        )
    return out, audit
