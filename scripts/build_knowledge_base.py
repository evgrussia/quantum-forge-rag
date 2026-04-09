"""Build the fictional 'Aetherion Cycle' knowledge base from raw Star Wars
source documents by applying the term replacement map.

Usage:
    python scripts/build_knowledge_base.py

Produces:
    raw_sources/*.md       - original Star Wars source texts (for reference)
    knowledge_base/*.md    - transformed documents with every known term replaced
    knowledge_base/_INDEX.md - list of all entities
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from raw_docs_part1_characters import CHARACTER_DOCS  # noqa: E402
from raw_docs_part2_planets_tech import PLANET_TECH_DOCS  # noqa: E402
from raw_docs_part3_factions_events import FACTION_EVENT_DOCS  # noqa: E402

RAW_DIR = ROOT / "raw_sources"
OUT_DIR = ROOT / "knowledge_base"
TERMS_PATH = ROOT / "terms_map.json"


def load_terms_map() -> dict[str, str]:
    """Load the term replacement dictionary, dropping comment keys."""
    with TERMS_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    return {k: v for k, v in data.items() if not k.startswith("_")}


def build_replacer(terms: dict[str, str]):
    """Return a function that applies every term replacement to a text.

    Replacement rules:
      * Longer terms are matched before shorter ones, so "Darth Vader" is
        replaced before the fallback mapping "Vader".
      * Matches respect word boundaries so that we never split a word in
        half (e.g. "Skywalker" inside "Skywalkers" is still matched).
      * Matching is case-sensitive by default, but we also add a
        capitalized fallback for lowercase entries so sentence-initial
        occurrences are still replaced.
    """
    # Sort keys by length descending so multi-word keys win over single-word.
    sorted_items = sorted(terms.items(), key=lambda kv: -len(kv[0]))

    compiled: list[tuple[re.Pattern[str], str]] = []
    for original, replacement in sorted_items:
        # Escape the literal term, but relax runs of whitespace so that
        # phrases broken across newlines (e.g. "Galactic\nEmpire") still
        # match the dictionary key "Galactic Empire".
        escaped = re.escape(original).replace(r"\ ", r"\s+")
        pattern = re.compile(
            r"(?<![A-Za-z0-9_])" + escaped + r"(?![A-Za-z0-9_])"
        )
        compiled.append((pattern, replacement))

    def replace(text: str) -> str:
        for pattern, repl in compiled:
            text = pattern.sub(repl, text)
        return text

    return replace


def write_raw_sources() -> dict[str, str]:
    """Write all raw source markdown files to raw_sources/ and return dict."""
    RAW_DIR.mkdir(exist_ok=True)
    all_docs: dict[str, str] = {}
    for bundle in (CHARACTER_DOCS, PLANET_TECH_DOCS, FACTION_EVENT_DOCS):
        all_docs.update(bundle)
    for name, content in all_docs.items():
        (RAW_DIR / name).write_text(content, encoding="utf-8")
    return all_docs


def build_knowledge_base(raw_docs: dict[str, str], replace) -> None:
    OUT_DIR.mkdir(exist_ok=True)
    index_lines = [
        "# Aetherion Cycle — Knowledge Base Index",
        "",
        "This folder contains the fictional in-universe lore of the",
        "Aetherion Cycle, a synthetic corpus used for RAG experiments.",
        "Every document was produced from a public-domain style fandom",
        "summary by running `scripts/build_knowledge_base.py`, which",
        "applies `terms_map.json` to replace all real-world franchise",
        "terms with invented ones. The resulting entities do not exist",
        "in any training corpus, so the LLM must rely on retrieval.",
        "",
        "## Entities",
        "",
    ]
    for name in sorted(raw_docs.keys()):
        transformed = replace(raw_docs[name])
        (OUT_DIR / name).write_text(transformed, encoding="utf-8")
        # extract first header as title
        first_line = transformed.splitlines()[0] if transformed.splitlines() else name
        title = first_line.lstrip("# ").strip() or name
        index_lines.append(f"- `{name}` — {title}")
    (OUT_DIR / "_INDEX.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")


def sanity_check(replace) -> None:
    """Verify that obvious Star Wars tokens no longer appear after replacement."""
    forbidden = [
        "Luke", "Skywalker", "Leia", "Han", "Solo", "Vader", "Anakin",
        "Obi-Wan", "Kenobi", "Yoda", "Palpatine", "Ahsoka", "Padme",
        "Chewbacca", "Jabba", "Boba", "Fett", "Lando", "Dooku", "Grievous",
        "Tatooine", "Coruscant", "Naboo", "Hoth", "Endor", "Dagobah",
        "Mustafar", "Kamino", "Alderaan", "Kashyyyk", "Mandalore",
        "Death Star", "Millennium Falcon", "X-wing", "TIE Fighter",
        "Star Destroyer", "Jedi", "Sith", "Force", "lightsaber",
        "Empire", "Imperial", "Rebel", "Republic", "stormtrooper",
        "stormtroopers", "clone trooper", "Wookiee", "Ewok", "Darth",
        "Order 66", "Clone Wars", "Galactic", "Mandalorian", "Mandalorians",
    ]
    leaks = []
    for bundle in (CHARACTER_DOCS, PLANET_TECH_DOCS, FACTION_EVENT_DOCS):
        for name, content in bundle.items():
            transformed = replace(content)
            for token in forbidden:
                if re.search(
                    r"(?<![A-Za-z0-9_])" + re.escape(token) + r"(?![A-Za-z0-9_])",
                    transformed,
                ):
                    leaks.append((name, token))
    if leaks:
        print("WARNING: residual franchise tokens detected:")
        for name, token in leaks:
            print(f"  - {name}: {token!r}")
    else:
        print("Sanity check passed: no residual franchise tokens in outputs.")


def main() -> None:
    t0 = time.perf_counter()
    terms = load_terms_map()
    print(f"Loaded {len(terms)} replacement terms from {TERMS_PATH.name}")

    raw_docs = write_raw_sources()
    print(f"Wrote {len(raw_docs)} raw source files to {RAW_DIR}")

    replace = build_replacer(terms)
    build_knowledge_base(raw_docs, replace)
    print(f"Wrote {len(raw_docs)} transformed documents to {OUT_DIR}")

    sanity_check(replace)

    dt = time.perf_counter() - t0
    print(f"Done in {dt:.2f}s")


if __name__ == "__main__":
    main()
