"""Parse the youth welfare PDF into element-level LangChain Documents."""

from __future__ import annotations

import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_upstage import UpstageDocumentParseLoader


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "youth_welfare_2026.pdf"
OUTPUT_PATH = BASE_DIR / "outputs" / "parsed_elements.jsonl"


class _HTMLText(HTMLParser):
    """Collect readable text from an HTML element returned by Document Parse."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = " ".join(data.split())
        if text:
            self.parts.append(text)


def _plain_text(content: str) -> str:
    parser = _HTMLText()
    parser.feed(content)
    return " ".join(parser.parts)


def _original_page_number(page_elements: list[Document], pdf_page: int) -> int:
    page_number_pattern = re.compile(r"^(?:[가-힣]+\s+)?(\d{1,3})$")
    for element in reversed(page_elements[-8:]):
        match = page_number_pattern.fullmatch(_plain_text(element.page_content))
        if match:
            return int(match.group(1))
    raise ValueError(
        f"PDF page {pdf_page}: could not find the printed original page number "
        "in the parsed footer elements. Check the parser output before continuing."
    )


def _section_name(page_elements: list[Document]) -> str | None:
    for index, element in enumerate(page_elements):
        header = _plain_text(element.page_content)
        if element.metadata.get("category") != "header":
            continue
        combined_header = re.fullmatch(r"\s*\d+\s+(.+?)\s*", header)
        if combined_header:
            return combined_header.group(1).strip()
        if not re.fullmatch(r"\s*\d+\s*", header):
            continue
        for following in page_elements[index + 1 :]:
            category = following.metadata.get("category")
            if category == "heading1":
                break
            section = _plain_text(following.page_content)
            if category in {"paragraph", "list"} and section:
                return section
    return None


def parse_pdf() -> list[Document]:
    """Parse the PDF and add its printed page number and section to each element."""
    load_dotenv()
    if not os.getenv("UPSTAGE_API_KEY"):
        raise RuntimeError(
            "UPSTAGE_API_KEY was not found. Check the day08 .env without printing its contents."
        )
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    loader = UpstageDocumentParseLoader(
        file_path=str(PDF_PATH),
        split="element",
        output_format="html",
    )
    documents = list(loader.lazy_load())
    if not documents:
        raise ValueError("Document Parse returned no elements.")

    elements_by_page: dict[int, list[Document]] = {}
    for document in documents:
        pdf_page = int(document.metadata["page"])
        elements_by_page.setdefault(pdf_page, []).append(document)

    page_details: dict[int, tuple[int, str]] = {}
    current_section: str | None = None
    for pdf_page in sorted(elements_by_page):
        page_elements = elements_by_page[pdf_page]
        detected_section = _section_name(page_elements)
        if detected_section:
            current_section = detected_section
        if current_section is None:
            raise ValueError(
                f"PDF page {pdf_page}: no section heading was found in the parsed "
                "header elements. Check the parser output before continuing."
            )

        original_page = _original_page_number(page_elements, pdf_page)
        page_details[pdf_page] = (original_page, current_section)

    for document in documents:
        pdf_page = int(document.metadata["page"])
        original_page, section = page_details[pdf_page]
        document.metadata["original_page"] = original_page
        document.metadata["section"] = section
        document.metadata["source"] = str(PDF_PATH)

    return documents


def save_documents(documents: list[Document]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for document in documents:
            record: dict[str, Any] = {
                "page_content": document.page_content,
                "metadata": document.metadata,
            }
            output_file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    documents = parse_pdf()
    save_documents(documents)
    pages = sorted({int(document.metadata["page"]) for document in documents})
    print(f"Parsed elements: {len(documents)}")
    print(f"PDF pages with elements: {len(pages)}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
