"""Load the prepared chunks into a persistent Chroma vector store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from embeddings import make_embeddings


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "outputs" / "chunks.jsonl"
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "youth_welfare_2026"


def load_chunks() -> list[Document]:
    """Read chunks.jsonl as LangChain Documents with Chroma-compatible metadata."""
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunks not found: {CHUNKS_PATH}")

    chunks: list[Document] = []
    with CHUNKS_PATH.open(encoding="utf-8") as chunks_file:
        for line in chunks_file:
            if not line.strip():
                continue
            record: dict[str, Any] = json.loads(line)
            metadata = record["metadata"].copy()
            metadata = {
                key: value
                for key, value in metadata.items()
                if not (isinstance(value, list) and not value)
            }
            chunks.append(
                Document(page_content=record["page_content"], metadata=metadata)
            )
    return chunks


def make_vector_store() -> Chroma:
    """Create or open the persistent cosine-distance Chroma collection."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=make_embeddings(),
        persist_directory=str(CHROMA_PATH),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def load_chunks_to_vector_store() -> tuple[int, int]:
    """Upsert all chunks with stable IDs and return input and stored counts."""
    chunks = load_chunks()
    if not chunks:
        raise ValueError("No chunks were found in chunks.jsonl.")

    ids = [
        f"youth_welfare_2026-{chunk.metadata['chunk_index']:04d}"
        for chunk in chunks
    ]
    vector_store = make_vector_store()
    vector_store.add_documents(documents=chunks, ids=ids)
    stored_count = len(vector_store.get()["ids"])
    return len(chunks), stored_count


def main() -> None:
    chunk_count, stored_count = load_chunks_to_vector_store()
    print(f"Chunks loaded: {chunk_count}")
    print(f"Chunks stored in Chroma: {stored_count}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Saved: {CHROMA_PATH}")


if __name__ == "__main__":
    main()
