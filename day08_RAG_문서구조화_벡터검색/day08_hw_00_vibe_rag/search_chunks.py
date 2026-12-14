"""Search the Chroma collection with optional section metadata filters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma

from load_vectors import make_vector_store


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "outputs" / "search_results.jsonl"
TOP_K = 3
EVALUATION_QUESTIONS = [
    (
        1,
        "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?",
        "고용지원",
    ),
    (
        2,
        "국민내일배움카드로 훈련을 받을 때 근로장려금 수급자는 훈련비를 최대 몇 퍼센트까지 지원받습니까?",
        "고용지원",
    ),
    (3, "창업기숙사 서울센터의 정원은 몇 명입니까?", "고용지원"),
    (
        4,
        "해외일경험지원사업(WELL)으로 호주에 가면 국가별 지원금은 얼마입니까?",
        "고용지원",
    ),
    (5, "청년월세 지원으로 받을 수 있는 임대료 지원 한도는 모두 얼마입니까?", "주거대출"),
]


def search_chunks(
    vector_store: Chroma,
    question: str,
    metadata_filter: dict[str, Any] | None = None,
    k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Return the top-k chunks and distances for a question and optional filter."""
    matches = vector_store.similarity_search_with_score(
        query=question,
        k=k,
        filter=metadata_filter,
    )
    return [
        {
            "rank": rank,
            "page_content": document.page_content,
            "metadata": document.metadata,
            "distance": float(distance),
        }
        for rank, (document, distance) in enumerate(matches, start=1)
    ]


def run_evaluation_searches() -> list[dict[str, Any]]:
    """Run each README question once without a filter and once with its section."""
    vector_store = make_vector_store()
    search_records: list[dict[str, Any]] = []

    for question_number, question, section in EVALUATION_QUESTIONS:
        for metadata_filter in (None, {"section": section}):
            search_records.append(
                {
                    "question_number": question_number,
                    "question": question,
                    "metadata_filter": metadata_filter,
                    "results": search_chunks(
                        vector_store,
                        question,
                        metadata_filter=metadata_filter,
                        k=TOP_K,
                    ),
                }
            )
    return search_records


def save_search_results(search_records: list[dict[str, Any]]) -> None:
    """Save search records as UTF-8 JSON Lines."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for record in search_records:
            output_file.write(
                json.dumps(record, ensure_ascii=False, default=str) + "\n"
            )


def main() -> None:
    search_records = run_evaluation_searches()
    save_search_results(search_records)
    result_count = sum(len(record["results"]) for record in search_records)
    print(f"Search runs: {len(search_records)}")
    print(f"Retrieved chunks: {result_count}")
    print(f"Top-k: {TOP_K}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
