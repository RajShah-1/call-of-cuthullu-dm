#!/usr/bin/env python3
"""
Build the RAG vector store with LlamaIndex: load scenario markdown, chunk with
sentence/paragraph-aware splitting (SentenceSplitter), embed with Google GenAI,
store in FAISS, and persist. Run from repo root with PYTHONPATH=src.

Usage:
  python -m cthulhu_dm.data.scripts.build_rag_store [--markdown path] [--out-dir dir]
  python src/cthulhu_dm/data/scripts/build_rag_store.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

_SCRIPT_DIR = Path(__file__).resolve().parent
_DATA_DIR = _SCRIPT_DIR.parent
_PROJECT_ROOT = _DATA_DIR.parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
DEFAULT_CONFIG = _PROJECT_ROOT / "config.yaml"

_LOG = logging.getLogger(__name__)

DEFAULT_MARKDOWN = _DATA_DIR / "input.md"
DEFAULT_OUT_DIR = _PROJECT_ROOT / "faiss"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80


def _load_config(config_path: Path) -> dict:
    if not config_path.is_file():
        return {}
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def build_store(
    markdown_path: Path,
    out_dir: Path,
    config_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> None:
    from llama_index.core import Document, VectorStoreIndex, StorageContext
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
    from llama_index.vector_stores.faiss import FaissVectorStore

    import faiss

    markdown_path = markdown_path.resolve()
    if not markdown_path.is_file():
        raise FileNotFoundError(f"Markdown not found: {markdown_path}")

    config = _load_config(config_path)
    api_key = (config.get("gemini_api_key") or "").strip()
    if not api_key:
        raise ValueError("gemini_api_key not set in config (e.g. config.yaml)")

    text = markdown_path.read_text(encoding="utf-8")
    # Drop image markdown lines to avoid embedding noise
    lines = [line for line in text.split("\n") if not line.strip().startswith("![")]
    text = "\n".join(lines)
    documents = [Document(text=text, metadata={"source": str(markdown_path)})]

    # Gemini API uses gemini-embedding-001 (text-embedding-004 not available on v1beta)
    embed_model = GoogleGenAIEmbedding(
        api_key=api_key,
        model_name="gemini-embedding-001",
        embed_batch_size=32,
    )
    dim = 3072  # gemini-embedding-001 default output dimension
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    faiss_index = faiss.IndexFlatL2(dim)
    vector_store = FaissVectorStore(faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[splitter],
        show_progress=True,
    )
    nodes = list(index.docstore.docs.values()) if hasattr(index.docstore, "docs") else []
    num_nodes = len(nodes) if nodes else "?"
    _LOG.info("Indexed %s nodes (chunk_size=%d, overlap=%d)", num_nodes, chunk_size, chunk_overlap)

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    persist_dir = str(out_dir)
    storage_context.persist(persist_dir=persist_dir)
    # FAISS expects a file path, not a directory
    vector_store.persist(persist_path=str(Path(persist_dir) / "faiss.index"))

    _LOG.info("Persisted LlamaIndex store to %s", persist_dir)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build RAG store with LlamaIndex (FAISS + Google GenAI)")
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN, help="Input markdown file")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Persist directory")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Config YAML with gemini_api_key")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=CHUNK_OVERLAP)
    args = parser.parse_args()
    build_store(
        markdown_path=args.markdown,
        out_dir=args.out_dir,
        config_path=args.config,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
