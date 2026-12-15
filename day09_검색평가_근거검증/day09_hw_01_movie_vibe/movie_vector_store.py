from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_upstage import UpstageEmbeddings

from movie_documents import build_movie_documents


ASSIGNMENT_DIR = Path(__file__).parent
CHROMA_DIR = ASSIGNMENT_DIR / "chroma_db"
COLLECTION_NAME = "movies_2026"
EMBEDDING_MODEL = "solar-embedding-2"


def _load_environment() -> None:
    """과제 폴더 상위의 .env에서 API 키를 읽습니다."""
    env_paths = [ASSIGNMENT_DIR.parent / ".env", ASSIGNMENT_DIR.parents[1] / ".env"]
    for env_path in env_paths:
        if env_path.is_file():
            load_dotenv(env_path)


def _get_vector_store() -> Chroma:
    _load_environment()
    embeddings = UpstageEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


def load_movies_into_chroma() -> int:
    """영화 Document를 TMDB ID로 Chroma에 적재하고 현재 영화 수를 반환합니다."""
    documents = build_movie_documents()
    ids = [str(document.metadata["id"]) for document in documents]
    vector_store = _get_vector_store()
    vector_store.add_documents(documents=documents, ids=ids)

    return len(vector_store.get()["ids"])


def search_similar_movies(
    query: str, k: int = 3, filter: dict | None = None
) -> list[tuple[Document, float]]:
    """질문과 의미가 가까운 영화 k편을 필터 안에서 찾아 유사도와 함께 반환합니다."""
    vector_store = _get_vector_store()
    return vector_store.similarity_search_with_relevance_scores(
        query=query, k=k, filter=filter
    )
