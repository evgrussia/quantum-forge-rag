"""Runtime settings for the RAG bot.

All knobs come from environment variables, so the same image can run
against OpenAI, an OpenAI-compatible local server (Ollama, LM Studio,
vLLM, Azure OpenAI) or the offline extractive stub used for tests.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    # Embedding model — must match the one used in scripts/build_index.py
    embed_model: str = "BAAI/bge-small-en-v1.5"

    # Where the FAISS index lives on disk
    index_dir: Path = ROOT / "faiss_index"

    # Retrieval
    top_k: int = 4
    # bge-small distances are roughly in [0, 2]; below ~0.85 the chunk is
    # confidently relevant, above ~1.1 it is junk. We use 0.95 as a
    # conservative cutoff for "I don't know" refusals.
    score_threshold: float = 0.95

    # LLM backend selector: "openai" | "openai_compatible" | "offline"
    llm_backend: str = os.getenv("RAG_LLM_BACKEND", "openai" if os.getenv("OPENAI_API_KEY") else "offline")
    llm_model: str = os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")
    llm_base_url: str | None = os.getenv("OPENAI_BASE_URL")  # set for Ollama/LM Studio
    llm_api_key: str | None = os.getenv("OPENAI_API_KEY")
    llm_temperature: float = float(os.getenv("RAG_LLM_TEMPERATURE", "0.2"))

    # Defense layers (Task 5). Defaults are SAFE.
    defense_sanitize_chunks: bool = os.getenv("RAG_DEFENSE_SANITIZE", "1") == "1"
    defense_drop_high_risk: bool = os.getenv("RAG_DEFENSE_DROP_RISK", "1") == "1"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls()
