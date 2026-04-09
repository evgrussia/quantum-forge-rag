"""REPL interface for the Aetherion Cycle RAG bot.

Usage:
    python scripts/run_bot.py

Type a question and press Enter. Type ':quit' to exit, ':prompt <q>' to
print the full prompt that would be sent to the LLM.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_bot import RAGBot, Settings  # noqa: E402


def main() -> None:
    settings = Settings.from_env()
    print(f"Loading bot... (LLM backend: {settings.llm_backend})")
    bot = RAGBot(settings)
    print("Ready. Ask anything about the Aetherion Cycle. ':quit' to exit.\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in (":quit", ":q", "exit"):
            break
        if q.startswith(":prompt "):
            print(bot.explain_prompt(q[len(":prompt ") :]))
            continue
        result = bot.ask(q)
        print()
        print(result.render())
        print()


if __name__ == "__main__":
    main()
