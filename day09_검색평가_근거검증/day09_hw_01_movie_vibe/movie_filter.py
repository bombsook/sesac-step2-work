"""자연어 영화 질문에서 메타데이터 필터를 만들고 필터 안에서 검색합니다."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field

from movie_documents import build_movie_documents
from movie_vector_store import search_similar_movies


ASSIGNMENT_DIR = Path(__file__).parent
FILTER_MODEL = "solar-mini-4-5"
NAME_CONFIDENCE_THRESHOLD = 0.8


class MovieFilterRequest(BaseModel):
    """질문에서 추출한 메타데이터 조건."""

    director_names: list[str] = Field(default_factory=list)
    director_match_any: bool = False
    cast_names: list[str] = Field(default_factory=list)
    cast_match_any: bool = False
    genres: list[str] = Field(default_factory=list)
    genre_match_any: bool = False
    release_months: list[int] = Field(default_factory=list)
    original_languages: list[str] = Field(default_factory=list)
    runtime_min: int | None = None
    runtime_max: int | None = None
    vote_average_min: float | None = None
    vote_average_max: float | None = None
    vote_count_min: int | None = None
    vote_count_max: int | None = None


class PersonNameResolution(BaseModel):
    """질문의 이름을 데이터에 저장된 이름 하나로 맞춘 결과."""

    stored_name: str | None = None
    confidence: float = Field(default=0, ge=0, le=1)


class FilteredMovieSearchResult(TypedDict):
    """필터 적용 여부와 의미 검색 결과."""

    conditions: dict
    requested_filter: dict | None
    applied_filter: dict | None
    used_unfiltered_fallback: bool
    results: list[tuple[Document, float]]


FILTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """영화 검색 질문에서 메타데이터 조건만 추출합니다.
질문에 없는 조건을 만들지 않습니다. 조건이 없으면 빈 목록과 null 을 반환합니다.
장르는 반드시 아래 데이터 장르 중에서 고릅니다: {genres}
원어는 반드시 아래 코드 중에서 고릅니다: {languages}
개봉 시기와 계절은 데이터에 실제로 있는 개월 숫자로 바꿉니다. 봄은 3~5월, 여름은 6~8월, 가을은 9~11월, 겨울은 12·1·2월입니다.
'한국 영화'는 제작 국가 필드가 없으므로 원어 코드 ko 를 뜻하는 요청으로만 해석합니다.
인물 이름은 질문에 나온 표기를 우선 그대로 추출하고, 감독인지 출연인지 구분합니다.
이름 여러 명이나 장르 여러 개에서 '또는'이라고 했을 때만 해당 match_any 를 true 로 둡니다.
러닝타임, 평점, 투표수의 이상·이하 조건은 숫자 필드에 맞춰 추출합니다.
""",
        ),
        ("human", "질문: {question}"),
    ]
)

PERSON_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """질문의 인물 이름을 영화 데이터에 저장된 정확한 이름으로 맞춥니다.
질문 이름과 아래 이름 쌍을 비교해 같은 사람으로 확실히 판단될 때만 stored_name 을 반환합니다.
확신할 수 없으면 stored_name 은 null, confidence 는 0 으로 둡니다.
저장된 이름 후보(표시 이름 | 원어 이름):
{name_pairs}
""",
        ),
        ("human", "이름: {name}"),
    ]
)


def _load_environment() -> None:
    env_paths = [ASSIGNMENT_DIR.parent / ".env", ASSIGNMENT_DIR.parents[1] / ".env"]
    for env_path in env_paths:
        if env_path.is_file():
            load_dotenv(env_path)


@lru_cache(maxsize=1)
def _movie_catalog():
    documents = build_movie_documents()
    genres = sorted({genre for doc in documents for genre in doc.metadata["genres"]})
    languages = sorted({doc.metadata["original_language"] for doc in documents})
    release_dates = sorted({doc.metadata["release_date"] for doc in documents})
    people = {
        "director": [],
        "cast": [],
    }
    for document in documents:
        metadata = document.metadata
        for role, name_key, original_key in [
            ("director", "directors", "directors_original"),
            ("cast", "cast", "cast_original"),
        ]:
            people[role].extend(
                zip(metadata[name_key], metadata[original_key], strict=True)
            )
    people = {
        role: sorted(set(name_pairs)) for role, name_pairs in people.items()
    }
    return documents, genres, languages, release_dates, people


def _normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", name.casefold())).strip()


def _resolve_person_names(
    names: list[str], role: Literal["director", "cast"], model
) -> tuple[list[str], list[str]]:
    if not names:
        return [], []

    _documents, _genres, _languages, _release_dates, people = _movie_catalog()
    name_pairs = people[role]
    aliases = {}
    stored_names = set()
    for stored_name, original_name in name_pairs:
        stored_names.add(stored_name)
        for alias in {stored_name, original_name}:
            aliases.setdefault(_normalize_name(alias), set()).add(stored_name)

    resolved = []
    unresolved = []
    for name in names:
        direct_matches = aliases.get(_normalize_name(name), set())
        if len(direct_matches) == 1:
            resolved.extend(direct_matches)
            continue
        if len(direct_matches) > 1:
            unresolved.append(name)
            continue

        prompt = PERSON_PROMPT | model.with_structured_output(PersonNameResolution)
        name_pair_text = "\n".join(
            f"- {stored} | {original}" for stored, original in name_pairs
        )
        candidate = prompt.invoke({"name": name, "name_pairs": name_pair_text})
        if (
            candidate.stored_name in stored_names
            and candidate.confidence >= NAME_CONFIDENCE_THRESHOLD
        ):
            resolved.append(candidate.stored_name)
        else:
            unresolved.append(name)

    return sorted(set(resolved)), unresolved


def _parse_question(question: str, model) -> MovieFilterRequest:
    _documents, genres, languages, release_dates, _people = _movie_catalog()
    chain = FILTER_PROMPT | model.with_structured_output(MovieFilterRequest)
    parsed = chain.invoke(
        {
            "question": question,
            "genres": ", ".join(genres),
            "languages": ", ".join(languages),
        }
    )
    valid_months = {int(date[5:7]) for date in release_dates}
    parsed.genres = [genre for genre in parsed.genres if genre in genres]
    parsed.original_languages = [
        language for language in parsed.original_languages if language in languages
    ]
    parsed.release_months = [
        month for month in parsed.release_months if month in valid_months
    ]
    return parsed


def build_movie_filter(question: str) -> tuple[dict | None, dict]:
    """질문에서 Chroma 필터와 사람이 확인할 정규화 조건을 만듭니다."""
    _load_environment()
    model = ChatUpstage(model=FILTER_MODEL, temperature=0)
    parsed = _parse_question(question, model)
    directors, unresolved_directors = _resolve_person_names(
        parsed.director_names, "director", model
    )
    cast, unresolved_cast = _resolve_person_names(parsed.cast_names, "cast", model)
    _documents, genres, languages, release_dates, _people = _movie_catalog()

    conditions = []
    genre_conditions = [
        {"genres": {"$contains": genre}} for genre in parsed.genres
    ]
    if len(genre_conditions) > 1 and parsed.genre_match_any:
        conditions.append({"$or": genre_conditions})
    else:
        conditions.extend(genre_conditions)

    for role, names, match_any in [
        ("directors", directors, parsed.director_match_any),
        ("cast", cast, parsed.cast_match_any),
    ]:
        name_conditions = [{role: {"$contains": name}} for name in names]
        if len(name_conditions) > 1 and match_any:
            conditions.append({"$or": name_conditions})
        else:
            conditions.extend(name_conditions)

    if parsed.original_languages:
        if len(parsed.original_languages) == 1:
            conditions.append({"original_language": parsed.original_languages[0]})
        else:
            conditions.append(
                {"original_language": {"$in": parsed.original_languages}}
            )

    if parsed.release_months:
        month_dates = [
            date
            for date in release_dates
            if int(date[5:7]) in parsed.release_months
        ]
        if month_dates:
            conditions.append({"release_date": {"$in": month_dates}})

    numeric_filters = [
        ("runtime", "$gte", parsed.runtime_min),
        ("runtime", "$lte", parsed.runtime_max),
        ("vote_average", "$gte", parsed.vote_average_min),
        ("vote_average", "$lte", parsed.vote_average_max),
        ("vote_count", "$gte", parsed.vote_count_min),
        ("vote_count", "$lte", parsed.vote_count_max),
    ]
    conditions.extend(
        {field: {operator: value}}
        for field, operator, value in numeric_filters
        if value is not None
    )

    normalized = {
        "directors": directors,
        "cast": cast,
        "genres": parsed.genres,
        "release_months": parsed.release_months,
        "original_languages": parsed.original_languages,
        "runtime_min": parsed.runtime_min,
        "runtime_max": parsed.runtime_max,
        "vote_average_min": parsed.vote_average_min,
        "vote_average_max": parsed.vote_average_max,
        "vote_count_min": parsed.vote_count_min,
        "vote_count_max": parsed.vote_count_max,
        "unresolved_names": unresolved_directors + unresolved_cast,
    }
    where = None if not conditions else conditions[0] if len(conditions) == 1 else {"$and": conditions}
    return where, normalized


def search_movies_with_metadata_filter(
    question: str, k: int = 3
) -> FilteredMovieSearchResult:
    """메타데이터 조건 안에서 의미 검색하고, 조건에 맞는 영화가 없으면 전체 검색합니다."""
    where, normalized = build_movie_filter(question)
    results = search_similar_movies(question, k=k, filter=where)
    used_fallback = bool(where) and not results
    applied_filter = where
    if used_fallback:
        results = search_similar_movies(question, k=k)
        applied_filter = None
    return {
        "conditions": normalized,
        "requested_filter": where,
        "applied_filter": applied_filter,
        "used_unfiltered_fallback": used_fallback,
        "results": results,
    }
