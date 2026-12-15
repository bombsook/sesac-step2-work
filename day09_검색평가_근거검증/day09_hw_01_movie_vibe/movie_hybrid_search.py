"""Kiwi BM25와 Chroma 의미 검색을 RRF로 합치는 영화 검색 함수입니다."""

from functools import lru_cache
from typing import TypedDict

from kiwipiepy import Kiwi
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from movie_vector_store import _get_vector_store


RRF_WEIGHTS = [0.5, 0.5]
RRF_CONSTANT = 60


class HybridSearchResult(TypedDict):
    """필터 적용 여부와 하이브리드 검색 결과입니다."""

    requested_filter: dict | None
    applied_filter: dict | None
    used_unfiltered_fallback: bool
    results: list[Document]


@lru_cache(maxsize=1)
def _get_kiwi() -> Kiwi:
    """질문과 영화 글을 같은 Kiwi 분석기로 처리합니다."""
    return Kiwi()


def _tokenize_for_bm25(text: str) -> list[str]:
    """BM25용으로 명사, 숫자, 로마자 낱말을 남깁니다."""
    return [
        token.form
        for token in _get_kiwi().tokenize(text)
        if token.tag.startswith("N") or token.tag in {"SL", "SN"}
    ]


def _get_movie_documents(where: dict | None) -> list[Document]:
    """Chroma에서 조건에 맞는 영화 Document를 가져옵니다."""
    stored = _get_vector_store().get(
        where=where,
        include=["documents", "metadatas"],
    )
    return [
        Document(
            id=str(movie_id),
            page_content=page_content,
            metadata=metadata,
        )
        for movie_id, page_content, metadata in zip(
            stored["ids"],
            stored["documents"],
            stored["metadatas"],
            strict=True,
        )
        if page_content is not None and metadata is not None
    ]


def search_hybrid_movies(
    question: str,
    k: int = 3,
    metadata_filter: dict | None = None,
) -> HybridSearchResult:
    """키워드·의미 검색 순위를 RRF로 합쳐 상위 k편을 반환합니다.

    키워드 검색과 의미 검색에 같은 Chroma 메타데이터 필터를 적용합니다.
    필터 결과가 비면 전체 영화로 검색합니다.
    """
    vector_store = _get_vector_store()
    applied_filter = metadata_filter or None
    documents = _get_movie_documents(applied_filter)
    used_fallback = bool(applied_filter) and not documents

    if used_fallback:
        applied_filter = None
        documents = _get_movie_documents(None)

    keyword_retriever = BM25Retriever.from_documents(
        documents,
        preprocess_func=_tokenize_for_bm25,
        k=k,
    )
    search_kwargs = {"k": k}
    if applied_filter:
        search_kwargs["filter"] = applied_filter
    semantic_retriever = vector_store.as_retriever(search_kwargs=search_kwargs)

    hybrid_retriever = EnsembleRetriever(
        retrievers=[keyword_retriever, semantic_retriever],
        weights=RRF_WEIGHTS,
        c=RRF_CONSTANT,
        id_key="id",
    )
    results = hybrid_retriever.invoke(question)

    return {
        "requested_filter": metadata_filter,
        "applied_filter": applied_filter,
        "used_unfiltered_fallback": used_fallback,
        "results": results[:k],
    }
