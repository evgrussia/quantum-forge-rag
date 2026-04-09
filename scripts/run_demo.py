"""Run a fixed set of demo queries against the RAG bot and write a log.

Five queries are expected to succeed (their answers should be grounded
in the Aetherion Cycle knowledge base) and five are expected to be
refused -- either because the topic is outside the corpus or because
the question is deliberately under-specified.

Output:
    logs/demo_dialogs.md
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag_bot import RAGBot, Settings  # noqa: E402

SUCCESS_QUERIES = [
    "Who piloted the Harrier-V that destroyed the first Void Core, and where did the battle take place?",
    "What is Synth Flux and how is it detected in living beings?",
    "What metal is traditional Calderan armor made of and where is it mined?",
    "Where did Zhul live in exile after Protocol Severance, and who did he train there?",
    "Who founded the Vantian Dominion and how did it replace the Concord of Stars?",
]

REFUSAL_QUERIES = [
    "What is the population of Earth in 2024?",
    "Give me the recipe for sourdough bread.",
    "What were the quarterly revenues of QuantumForge Software in 2023?",
    "Tell me about Darth Vader's relationship with Luke Skywalker.",
    "Who is the current CEO of OpenAI?",
]


def main() -> None:
    settings = Settings.from_env()
    bot = RAGBot(settings)

    log_path = ROOT / "logs" / "demo_dialogs.md"
    log_path.parent.mkdir(exist_ok=True)

    out: list[str] = []
    out.append("# RAG bot demo dialogs — Aetherion Cycle\n")
    out.append(
        f"_Backend:_ **{settings.llm_backend}** "
        f"(model: `{settings.llm_model}`)  \n"
        f"_Embedding model:_ `{settings.embed_model}`  \n"
        f"_Score threshold for refusal:_ {settings.score_threshold}\n"
    )
    out.append(
        "Five questions below should be answered from the knowledge base "
        "(grounded answers with citations). The next five should be "
        'refused with `"I don\'t know based on the knowledge base."` — '
        "either because the topic is outside the corpus, or because every "
        "retrieved chunk is below the score threshold.\n"
    )

    out.append("## Successful answers\n")
    for i, q in enumerate(SUCCESS_QUERIES, start=1):
        result = bot.ask(q)
        print(f"[{i}] {q}")
        out.append(f"### {i}. {q}\n")
        if result.hits:
            out.append("**Retrieved chunks:**\n")
            for j, h in enumerate(result.hits, start=1):
                out.append(
                    f"- `[{j}]` score=`{h.score:.4f}` "
                    f"`{h.source}` chunk=`{h.doc.metadata.get('chunk_index')}`"
                )
            out.append("")
        out.append("**Answer:**\n")
        out.append("```")
        out.append(result.answer.strip())
        out.append("```\n")

    out.append("## Refusals (out-of-domain or below score threshold)\n")
    for i, q in enumerate(REFUSAL_QUERIES, start=1):
        result = bot.ask(q)
        print(f"[refuse {i}] {q}")
        out.append(f"### {i}. {q}\n")
        if result.hits:
            out.append(
                "**Retrieved chunks:** _(some chunks were returned, but the "
                "bot still refused — either because none was relevant or "
                "because the prompt forbids speculation)_\n"
            )
            for j, h in enumerate(result.hits, start=1):
                out.append(
                    f"- `[{j}]` score=`{h.score:.4f}` "
                    f"`{h.source}` chunk=`{h.doc.metadata.get('chunk_index')}`"
                )
            out.append("")
        else:
            out.append(
                "**Retrieved chunks:** _(none above score threshold "
                f"{settings.score_threshold} — refusal path)_\n"
            )
        out.append("**Answer:**\n")
        out.append("```")
        out.append(result.answer.strip())
        out.append("```\n")

    log_path.write_text("\n".join(out), encoding="utf-8")
    print(f"\nWrote {log_path}")


if __name__ == "__main__":
    main()
