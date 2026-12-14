"""Create Solar Embedding 2 and inspect query/passage embeddings."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_upstage import UpstageEmbeddings


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "outputs" / "chunks.jsonl"
QUESTION = "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?"


def make_embeddings() -> UpstageEmbeddings:
    """Create Solar Embedding 2 using the day08 environment settings."""
    load_dotenv()
    return UpstageEmbeddings(model="solar-embedding-2")


def _print_vector_info(label: str, vector: list[float]) -> None:
    norm = math.sqrt(sum(value * value for value in vector))
    print(f"{label}: dimensions={len(vector)}, norm={norm:.6f}")
    print(f"{label} first 5 values: {vector[:5]}")


def _load_table_chunk() -> str:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunks not found: {CHUNKS_PATH}")
    with CHUNKS_PATH.open(encoding="utf-8") as chunks_file:
        for line in chunks_file:
            record: dict[str, Any] = json.loads(line)
            if "table" in record["metadata"].get("categories", []):
                return record["page_content"]
    raise ValueError("No table chunk was found in chunks.jsonl.")


def main() -> None:
    embeddings = make_embeddings()

    query_vector = embeddings.embed_query(QUESTION)
    _print_vector_info("Query embedding", query_vector)

    table_vector = embeddings.embed_documents([_load_table_chunk()])[0]
    _print_vector_info("Passage embedding", table_vector)


if __name__ == "__main__":
    main()
