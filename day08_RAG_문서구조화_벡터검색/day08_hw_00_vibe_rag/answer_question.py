"""Answer a question using only retrieved Chroma chunks as evidence."""

from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from load_vectors import make_vector_store as create_vector_store
from search_chunks import TOP_K, search_chunks


QUESTION = "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?"

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """너는 청년 복지서비스 안내서에 근거해 답하는 도우미다.
질문에 답할 때 아래에 제공된 검색 근거만 사용한다. 근거에 없는 정보를 추측하거나 외부 지식으로 보충하지 않는다.
답변 문장에는 쪽 번호를 넣지 말고, 답변 마지막에 근거 쪽을 별도 줄로 표시한다.
형식:
답변 내용

근거 쪽: 원본 20쪽, 21쪽
근거가 충분하지 않으면 안내서에서 확인할 수 없다고 답하고, 근거 쪽: 없음 으로 표시한다.
한국어로 간결하게 답한다.""",
        ),
        (
            "human",
            "질문:\n{question}\n\n검색된 근거:\n{context}",
        ),
    ]
)


@st.cache_resource
def get_vector_store() -> Chroma:
    """Reuse the persistent Chroma collection across Streamlit reruns."""
    return create_vector_store()


@st.cache_resource
def get_chat_model() -> ChatUpstage:
    """Create and reuse the Solar chat model across Streamlit reruns."""
    load_dotenv()
    return ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")


def _format_context(search_results: list[dict]) -> str:
    """Add source page and section labels to each retrieved chunk."""
    return "\n\n".join(
        (
            f"[근거 {index} | 원본 {result['metadata'].get('original_page')}쪽"
            f" | 절: {result['metadata'].get('section', '정보 없음')}]\n"
            f"{result['page_content']}"
        )
        for index, result in enumerate(search_results, start=1)
    )


def answer_question(question: str) -> str:
    """Search Chroma, answer from retrieved chunks, and include source pages."""
    search_results = search_chunks(
        get_vector_store(),
        question,
        metadata_filter=None,
        k=TOP_K,
    )
    if not search_results:
        return "안내서에서 관련 근거를 찾지 못했습니다.\n\n근거 쪽: 없음"

    messages = ANSWER_PROMPT.format_messages(
        question=question,
        context=_format_context(search_results),
    )
    return get_chat_model().invoke(messages).content


def main() -> None:
    print(answer_question(QUESTION))


if __name__ == "__main__":
    main()
