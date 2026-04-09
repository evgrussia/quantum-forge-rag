"""Build a FAISS vector index from the Aetherion Cycle knowledge base.

Reads every Markdown document from knowledge_base/, splits it into
overlapping chunks with LangChain's RecursiveCharacterTextSplitter,
embeds each chunk with BAAI/bge-small-en-v1.5 via fastembed (ONNX),
and stores the result as a LangChain FAISS index in faiss_index/.

The script also saves index_stats.json with build metadata and prints
a sample similarity search for a test query.

Usage:
    python scripts/build_index.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
KB_DIR = ROOT / "knowledge_base"
INDEX_DIR = ROOT / "faiss_index"
STATS_PATH = ROOT / "faiss_index" / "index_stats.json"

# Embedding model
#   - BAAI/bge-small-en-v1.5: 384-dim, ~133 MB ONNX, top-tier MTEB for its
#     size, English-first (our Aetherion Cycle corpus is English).
#   - Served via fastembed: no PyTorch, runs on CPU, cold-start in seconds.
#   - HF repo: https://huggingface.co/BAAI/bge-small-en-v1.5
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384

# Chunking: the task spec allows 100-300 words or 500-1000 tokens. For
# small encyclopedia-style entries (~200-300 words each) we pick
# chunk_size=600 with overlap=80, measured in characters, which roughly
# corresponds to ~120 words per chunk and keeps whole paragraphs together.
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80


def load_documents() -> list[Document]:
    """Load every .md file from knowledge_base/ as a LangChain Document.

    The file is stored verbatim in page_content; the heading (first line,
    stripped of the '#' prefix) is kept separately as the 'title' metadata
    field so the retriever can cite it.
    """
    docs: list[Document] = []
    for md_path in sorted(KB_DIR.glob("*.md")):
        if md_path.name.startswith("_"):
            continue  # skip _INDEX.md
        text = md_path.read_text(encoding="utf-8")
        first_line = text.splitlines()[0] if text.strip() else md_path.stem
        title = first_line.lstrip("# ").strip() or md_path.stem
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": md_path.name,
                    "title": title,
                    "path": str(md_path.relative_to(ROOT)),
                },
            )
        )
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Split each document into overlapping chunks, tagging each with
    chunk_id and keeping the original source+title metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Document] = []
    for doc in docs:
        pieces = splitter.split_text(doc.page_content)
        for i, piece in enumerate(pieces):
            chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        **doc.metadata,
                        "chunk_id": f"{doc.metadata['source']}::chunk_{i}",
                        "chunk_index": i,
                    },
                )
            )
    return chunks


def main() -> None:
    print(f"Knowledge base: {KB_DIR}")
    t0 = time.perf_counter()

    docs = load_documents()
    t_load = time.perf_counter() - t0
    print(f"Loaded {len(docs)} documents in {t_load:.2f}s")

    chunks = split_documents(docs)
    t_split = time.perf_counter() - t0 - t_load
    print(
        f"Split into {len(chunks)} chunks "
        f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}) in {t_split:.2f}s"
    )

    print(f"Loading embedding model: {EMBED_MODEL}")
    t_embed_start = time.perf_counter()
    embeddings = FastEmbedEmbeddings(model_name=EMBED_MODEL)

    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    t_embed = time.perf_counter() - t_embed_start
    print(f"Index built in {t_embed:.2f}s (includes model cold-start)")

    INDEX_DIR.mkdir(exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"Index saved to {INDEX_DIR}")

    total_time = time.perf_counter() - t0
    stats = {
        "embedding_model": EMBED_MODEL,
        "embedding_dim": EMBED_DIM,
        "embedding_backend": "fastembed (ONNX, CPU)",
        "knowledge_base_dir": str(KB_DIR.relative_to(ROOT)),
        "num_documents": len(docs),
        "num_chunks": len(chunks),
        "chunk_size_chars": CHUNK_SIZE,
        "chunk_overlap_chars": CHUNK_OVERLAP,
        "splitter": "RecursiveCharacterTextSplitter",
        "index_type": "FAISS (LangChain wrapper)",
        "index_dir": str(INDEX_DIR.relative_to(ROOT)),
        "timings_seconds": {
            "load_documents": round(t_load, 3),
            "split_documents": round(t_split, 3),
            "embed_and_index": round(t_embed, 3),
            "total": round(total_time, 3),
        },
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Stats saved to {STATS_PATH}")

    # ---- Sanity check: a few sample similarity searches -----------------
    sample_queries = [
        "Who destroyed the first Void Core and how?",
        "What is the Synth Flux and how is it detected in living beings?",
        "Describe the Calderan warrior culture and their armor.",
        "Where did Zhul live in exile and who did he train there?",
    ]
    log_lines: list[str] = []
    log_lines.append("# Sample queries against the Aetherion Cycle FAISS index\n")
    log_lines.append(
        f"Model: {EMBED_MODEL} ({EMBED_DIM}d, fastembed ONNX)  \n"
        f"Chunks: {len(chunks)}  "
        f"| chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}\n"
    )
    print("\n=== Sample queries ===")
    for q in sample_queries:
        print(f"\nQ: {q}")
        log_lines.append(f"\n## Q: {q}\n")
        hits = vectorstore.similarity_search_with_score(q, k=3)
        for rank, (doc, score) in enumerate(hits, start=1):
            snippet = doc.page_content.replace("\n", " ").strip()
            short = snippet[:260]
            head = (
                f"[{rank}] score={score:.4f} "
                f"source={doc.metadata['source']} "
                f"chunk={doc.metadata['chunk_index']}"
            )
            print(head)
            print(f"    {short}...")
            log_lines.append(f"**{head}**\n\n> {short}...\n")

    (INDEX_DIR / "sample_queries.md").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )
    print(f"\nSample query log saved to {INDEX_DIR / 'sample_queries.md'}")
    print(f"Total time: {total_time:.2f}s")


if __name__ == "__main__":
    main()
