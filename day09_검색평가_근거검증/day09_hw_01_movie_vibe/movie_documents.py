import json
import re
from pathlib import Path

from langchain_core.documents import Document


DATA_PATH = Path(__file__).parent / "data" / "movies_2026.jsonl"
HANGUL_PATTERN = re.compile(r"[\uac00-\ud7a3]")


def _format_people(names: list[str], original_names: list[str]) -> str:
    formatted_names = []

    for name, original_name in zip(names, original_names, strict=True):
        if HANGUL_PATTERN.search(name):
            if name == original_name:
                formatted_names.append(name)
            else:
                formatted_names.append(f"{name} ({original_name})")
        else:
            formatted_names.append(original_name or name)

    return ", ".join(formatted_names)


def build_movie_documents() -> list[Document]:
    """영화 JSONL의 영화 한 편을 LangChain Document 하나로 변환합니다."""
    documents = []

    with DATA_PATH.open(encoding="utf-8") as movie_file:
        for line in movie_file:
            if not line.strip():
                continue

            movie = json.loads(line)
            page_content = "\n".join(
                [
                    f"제목: {movie['title']} ({movie['original_title']})",
                    f"개봉일: {movie['release_date']}",
                    f"장르: {', '.join(movie['genres'])}",
                    "감독: "
                    + _format_people(
                        movie["directors"], movie["directors_original"]
                    ),
                    "출연: "
                    + _format_people(movie["cast"], movie["cast_original"]),
                    f"원어: {movie['original_language']}",
                    f"줄거리: {movie['overview']}",
                ]
            )

            metadata = {
                "id": movie["id"],
                "title": movie["title"],
                "original_title": movie["original_title"],
                "release_date": movie["release_date"],
                "genres": movie["genres"],
                "runtime": movie["runtime"],
                "vote_average": movie["vote_average"],
                "vote_count": movie["vote_count"],
                "original_language": movie["original_language"],
                "directors": movie["directors"],
                "directors_original": movie["directors_original"],
                "cast": movie["cast"],
                "cast_original": movie["cast_original"],
                "poster_path": movie["poster_path"],
            }

            documents.append(
                Document(
                    id=str(movie["id"]),
                    page_content=page_content,
                    metadata=metadata,
                )
            )

    return documents
