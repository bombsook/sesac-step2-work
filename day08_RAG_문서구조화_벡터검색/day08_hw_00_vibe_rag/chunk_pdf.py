"""Group parsed PDF elements into retrieval-friendly chunks."""

from __future__ import annotations

import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from statistics import median
from typing import Any

from langchain_core.documents import Document


BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "outputs" / "parsed_elements.jsonl"
OUTPUT_PATH = BASE_DIR / "outputs" / "chunks.jsonl"
TARGET_TEXT_CHARS = 800
CHUNK_OVERLAP_CHARS = 0


class _ElementText(HTMLParser):
    """Turn parser HTML into readable text while keeping table cell boundaries."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.in_table = False

    def _separator(self, value: str) -> None:
        if self.parts and self.parts[-1] not in {" ", "\n", " | "}:
            self.parts.append(value)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.in_table = True
        elif self.in_table and tag == "tr":
            self._separator("\n")
        elif self.in_table and tag in {"td", "th"}:
            self._separator(" | ")
        elif not self.in_table and tag in {"p", "div", "li", "br"}:
            self._separator(" ")

    def handle_endtag(self, tag: str) -> None:
        if self.in_table and tag in {"td", "th"}:
            self._separator(" | ")
        elif self.in_table and tag == "tr":
            self._separator("\n")
        elif tag == "table":
            self.in_table = False
        elif not self.in_table and tag in {"p", "div", "li", "br"}:
            self._separator(" ")

    def handle_data(self, data: str) -> None:
        value = " ".join(data.split())
        if value:
            self.parts.append(value)


def _element_text(record: dict[str, Any]) -> str:
    parser = _ElementText()
    parser.feed(record["page_content"])
    text = "".join(parser.parts)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _load_elements() -> list[dict[str, Any]]:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Parsed elements not found: {INPUT_PATH}")
    return [
        json.loads(line)
        for line in INPUT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _make_chunk(records: list[dict[str, Any]], chunk_number: int) -> Document:
    first_metadata = records[0]["metadata"]
    categories = list(dict.fromkeys(record["metadata"].get("category", "unknown") for record in records))
    element_ids = [record["metadata"]["id"] for record in records if record["metadata"].get("id")]
    text_parts = [_element_text(record) for record in records]
    page_content = "\n".join(part for part in text_parts if part)
    metadata = {
        "source": first_metadata["source"],
        "page": first_metadata["page"],
        "original_page": first_metadata["original_page"],
        "section": first_metadata["section"],
        "categories": categories,
        "element_ids": element_ids,
        "chunk_index": chunk_number,
    }
    return Document(page_content=page_content, metadata=metadata)


def chunk_documents(elements: list[dict[str, Any]]) -> tuple[list[Document], int]:
    """Keep tables and index elements intact; group nearby short text elements."""
    chunks: list[Document] = []
    text_group: list[dict[str, Any]] = []
    text_group_chars = 0
    skipped_empty = 0

    def flush_text_group() -> None:
        nonlocal text_group, text_group_chars
        if text_group:
            chunks.append(_make_chunk(text_group, len(chunks)))
            text_group = []
            text_group_chars = 0

    for record in elements:
        metadata = record["metadata"]
        category = metadata.get("category", "unknown")
        text = _element_text(record)

        if not text or category in {"header", "footer"}:
            skipped_empty += 1
            continue
        printed_page = str(metadata.get("original_page", ""))
        if text in {metadata.get("section"), printed_page, f"청년층 {printed_page}"}:
            skipped_empty += 1
            continue

        if category in {"table", "index"}:
            flush_text_group()
            chunks.append(_make_chunk([record], len(chunks)))
            continue

        page_changed = bool(
            text_group
            and (
                text_group[-1]["metadata"].get("original_page") != metadata.get("original_page")
                or text_group[-1]["metadata"].get("section") != metadata.get("section")
            )
        )
        if page_changed:
            flush_text_group()

        added_chars = len(text) + (1 if text_group else 0)
        if text_group and text_group_chars + added_chars > TARGET_TEXT_CHARS:
            flush_text_group()
            added_chars = len(text)

        text_group.append(record)
        text_group_chars += added_chars

    flush_text_group()
    return chunks, skipped_empty


def save_chunks(chunks: list[Document]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            record = {"page_content": chunk.page_content, "metadata": chunk.metadata}
            output_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    elements = _load_elements()
    chunks, skipped_empty = chunk_documents(elements)
    if not chunks:
        raise ValueError("No text chunks were created.")
    save_chunks(chunks)

    lengths = [len(chunk.page_content) for chunk in chunks]
    categories = Counter(category for chunk in chunks for category in chunk.metadata["categories"])
    table_chunks = sum("table" in chunk.metadata["categories"] for chunk in chunks)
    print(f"Parsed elements: {len(elements)}")
    print(f"Created chunks: {len(chunks)}")
    print(f"Table chunks kept intact: {table_chunks}")
    print(f"Skipped empty/header/footer elements: {skipped_empty}")
    print(f"Chunk length in characters: min={min(lengths)}, median={median(lengths):.0f}, max={max(lengths)}")
    print(f"Source element categories: {dict(categories)}")
    print(f"Chunk target: {TARGET_TEXT_CHARS} characters; overlap: {CHUNK_OVERLAP_CHARS}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
