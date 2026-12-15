from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from movie_vector_store import search_similar_movies


ASSIGNMENT_DIR = Path(__file__).parent

SYSTEM_PROMPT = """당신은 영화 정보를 안내하는 도우미입니다.
검색된 영화 정보만 근거로 사용하고, 다른 지식이나 추측은 사용하지 마세요.
사실을 말하는 각 문장 끝에는 해당 자료의 번호와 영화 제목을 [번호: 영화 제목] 형식으로 붙이세요.
검색 자료에 질문의 답이 없거나 답하기에 충분하지 않으면 정확히 "찾은 영화 정보로는 답할 수 없어요."라고만 답하세요.
검색 자료의 번호와 제목을 그대로 사용하고 새 번호를 만들지 마세요.
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "검색된 영화 자료:\n{sources}\n\n질문: {question}",
        ),
    ]
)


def _load_environment() -> None:
    env_paths = [ASSIGNMENT_DIR.parent / ".env", ASSIGNMENT_DIR.parents[1] / ".env"]
    for env_path in env_paths:
        if env_path.is_file():
            load_dotenv(env_path)


def answer_with_evidence(
    question: str, search_results: list[tuple[Document, float]]
) -> str:
    """검색된 영화 정보만 사용해 근거 번호가 붙은 답변을 만듭니다."""
    _load_environment()
    sources = "\n\n".join(
        f"[{index}: {document.metadata['title']}]\n{document.page_content}"
        for index, (document, _score) in enumerate(search_results, start=1)
    )
    chain = PROMPT | ChatUpstage(model="solar-mini-4-5", temperature=0)
    response = chain.invoke({"sources": sources, "question": question})
    return response.content


def answer_movie_question(
    question: str,
) -> tuple[str, list[tuple[Document, float]]]:
    """의미 검색 상위 3편으로 답하고, 답변에 쓴 영화와 유사도를 함께 반환합니다."""
    search_results = search_similar_movies(question, k=3)
    answer = answer_with_evidence(question, search_results)
    return answer, search_results
