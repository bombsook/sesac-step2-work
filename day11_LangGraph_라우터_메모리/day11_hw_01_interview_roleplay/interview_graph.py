"""Jev로 입력을 분류하고 Solar로 면접 질문과 답변 채점을 합니다."""

import argparse
import os
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import dotenv_values
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_typesafe import Choice, TypeSafeClassifier
from langchain_upstage import ChatUpstage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent


class RoundResult(TypedDict):
    question: str
    answer: str
    score: int
    good_points: list[str]
    improve_points: list[str]


class InterviewGrade(BaseModel):
    score: int = Field(ge=1, le=5, description="질문에 대한 답변 평가 점수")
    good_points: list[str] = Field(description="답변에서 확인되는 잘한 점. 없으면 빈 목록")
    improve_points: list[str] = Field(description="답변 내용을 짚는 개선점")


class InterviewState(TypedDict):
    messages: Annotated[list, add_messages]
    company: str
    job: str
    interviewer: str | None
    input_type: str | None
    type_probabilities: dict[str, float]
    interviewer_probabilities: dict[str, float]
    current_question: str | None
    completed_rounds: int
    round_results: list[RoundResult]
    visited_nodes: list[str]


TYPE_QUESTION = {
    "utterance_type": Choice(
        instructions="면접 롤플레잉 앱에서 사용자의 말을 선택지의 정의에 따라 분류하라.",
        criteria={
            "면접관 선택": "기술,인성,압박 중 원하는 면접관을 선택하거나 바꾸려는 말",
            "면접 답변": "현재 면접 질문에 자신의 경험이나 생각을 답하는 말.모르겠다는 응답도 포함",
            "결과 요청": "현재까지의 점수, 패드백 또는 최종 리포트를 보여 달라는 말",
            "잡담": "면접관 선택, 면접 답변, 결과 요청에 해당하지 않는 일상 대화나 면접과 무관한 질문",
        },
    )
}

INTERVIEWER_QUESTION = {
    "interviewer": Choice(
        instructions="사용자가 선택하려는 면접관의 유형은 무엇인가?",
        criteria={
            "기술": "기술 지식과 실무 역량을 확인하는 기술 면접관",
            "인성": "성향, 태도, 협업 경험을 확인하는 인성 면접관",
            "압박": "날카롭게 되묻고 답변의 근거와 일관성을 검증하는 압박 면접관",
        },
    )
}


def load_env():
    """과제 폴더에서 위로 올라가 저장소의 환경 설정을 불러옵니다."""
    folders = [HERE, *HERE.parents]
    tops = [p for p in folders if (p / ".env").is_file() and (p / "pyproject.toml").is_file()]
    nearest = [p for p in folders if (p / ".env").is_file()]
    for folder in (tops or nearest)[:1]:
        for key, value in dotenv_values(folder / ".env").items():
            if value:
                os.environ[key] = value


def make_classifier():
    load_env()
    if not os.getenv("TIMELY_API_KEY"):
        raise RuntimeError("TIMELY_API_KEY가 설정되어 있지 않습니다.")
    return TypeSafeClassifier(
        model="jev",
        api_key=os.environ["TIMELY_API_KEY"],
        base_url="https://api.timelyrouter.ai",
        timeout=45.0,
    )


def make_solar():
    load_env()
    if not os.getenv("UPSTAGE_API_KEY"):
        raise RuntimeError("UPSTAGE_API_KEY가 설정되어 있지 않습니다.")
    return ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1", temperature=0)


def build_graph(classifier=None, solar=None):
    """입력 분류, 질문 생성, 채점 노드를 조립합니다."""
    if classifier is None:
        classifier = make_classifier()
    if solar is None:
        solar = make_solar()

    def classify_input(state: InterviewState):
        user_text = state["messages"][-1].content
        answer = classifier.invoke({"state": user_text, "questions": TYPE_QUESTION}).choices["utterance_type"]
        return {
            "input_type": answer.choice,
            "type_probabilities": dict(answer.probabilities),
            "visited_nodes": ["입력 유형 분류"],
        }

    def route_input(state: InterviewState):
        kind = state["input_type"]
        if kind == "면접관 선택":
            return "choose_interviewer" if state["interviewer"] is None else "guide"
        if kind == "면접 답변":
            if state["current_question"] and state["completed_rounds"] < 5:
                return "grade"
            return "guide"
        if kind == "결과 요청":
            return "result"
        if kind == "잡담":
            return "chat"
        raise ValueError(f"알 수 없는 입력 유형: {kind}")

    def choose_interviewer(state: InterviewState):
        user_text = state["messages"][-1].content
        answer = classifier.invoke({"state": user_text, "questions": INTERVIEWER_QUESTION}).choices["interviewer"]
        return {
            "interviewer": answer.choice,
            "interviewer_probabilities": dict(answer.probabilities),
            "visited_nodes": state["visited_nodes"] + ["면접관 고르기"],
        }

    def question(state: InterviewState):
        if state["completed_rounds"] >= 5:
            return {"current_question": None, "visited_nodes": state["visited_nodes"] + ["질문"]}

        perspectives = {
            "기술": "직무 지식과 실무 문제 해결 과정을 확인한다. 담백하고 구체적으로 묻는다.",
            "인성": "협업, 태도, 갈등 해결 경험을 확인한다. 정중하고 편안하게 묻는다.",
            "압박": "주장에 대한 근거와 논리의 일관성을 확인한다. 날카롭되 무례하지 않게 묻는다.",
        }
        previous = [item["question"] for item in state["round_results"]]
        previous_text = "\n".join(f"- {item}" for item in previous) or "없음"
        system = (
            f"[역할] 너는 {state['interviewer']} 면접관이다. {perspectives[state['interviewer']]}\n"
            f"[배경] 지원 회사는 {state['company']}, 직무는 {state['job']}이다. 이번은 {state['completed_rounds'] + 1}번째 질문이다.\n"
            "[규칙] 회사명과 직무를 질문 문장에 넣고, 그 회사의 업종과 직무에 맞는 역량 하나를 확인하라. "
            "회사에 관해 제공되지 않은 구체적 사실은 꾸며내지 마라. "
            "한 라운드에 질문 하나만 하라. 지난 질문과는 다른 핵심 역량을 물어라.\n"
            "[출력 형식] 한국어 면접 질문 한 문장만 출력하라. 인사, 해설, 답변 예시는 빼라."
        )
        prompt = f"지난 질문:\n{previous_text}\n\n새 질문 하나를 만들어 줘."
        new_question = solar.invoke([SystemMessage(content=system), HumanMessage(content=prompt)]).content.strip()
        if new_question in previous:
            retry_prompt = prompt + "\n방금 만든 질문은 지난 질문과 글자 그대로 같습니다. 다른 역량에 관한 질문 하나를 만들어 줘."
            new_question = solar.invoke([SystemMessage(content=system), HumanMessage(content=retry_prompt)]).content.strip()
        if new_question in previous:
            raise ValueError("이전 질문과 다른 질문을 만들지 못했습니다.")
        return {
            "current_question": new_question,
            "messages": [AIMessage(content=new_question)],
            "visited_nodes": state["visited_nodes"] + ["질문"],
        }

    def grade(state: InterviewState):
        user_answer = state["messages"][-1].content
        system = (
            "너는 면접 답변 평가자다. 주어진 회사, 직무, 질문과 지원자 답변만 근거로 평가하라. "
            "질문 관련성, 본인 역할과 경험의 구체성, 근거와 논리, 한계 인식을 살펴라. "
            "1점: 답하지 못했거나 질문과 무관함. 2점: 관련 언급은 있지만 구체적 근거가 거의 없음. "
            "3점: 일부 요구에 답했지만 중요한 설명이 부족함. 4점: 대부분을 구체적으로 답했지만 일부 보완이 필요함. "
            "5점: 질문에 충분히 구체적이고 논리적으로 답함. "
            "답변 길이 자체로 점수를 정하지 말고, 답변에 없는 수행이나 장점을 만들어내지 마라. "
            "가상 사례는 실제 발생 여부 대신 제시한 내용의 충실도와 논리를 평가하라. "
            "잘한 점은 답변에서 확인된 것만 적고, 없으면 빈 목록으로 두라. 고칠 점은 답변의 내용을 짚어 한국어로 적어라."
        )
        prompt = (
            f"회사: {state['company']}\n직무: {state['job']}\n면접관: {state['interviewer']}\n"
            f"질문: {state['current_question']}\n지원자 답변: {user_answer}"
        )
        evaluation = solar.with_structured_output(InterviewGrade).invoke(
            [SystemMessage(content=system), HumanMessage(content=prompt)]
        )
        result: RoundResult = {
            "question": state["current_question"],
            "answer": user_answer,
            "score": evaluation.score,
            "good_points": evaluation.good_points,
            "improve_points": evaluation.improve_points,
        }
        good = "\n".join(f"- {item}" for item in evaluation.good_points) or "- 없음"
        improve = "\n".join(f"- {item}" for item in evaluation.improve_points) or "- 없음"
        feedback = f"{state['completed_rounds'] + 1}라운드 채점: {evaluation.score}/5\n잘한 점:\n{good}\n고칠 점:\n{improve}"
        return {
            "messages": [AIMessage(content=feedback)],
            "round_results": state["round_results"] + [result],
            "completed_rounds": state["completed_rounds"] + 1,
            "current_question": None,
            "visited_nodes": state["visited_nodes"] + ["답변 채점"],
        }

    def result_placeholder(state: InterviewState):
        return {
            "messages": [AIMessage(content="결과 요청 처리 노드에 도착했습니다. 결과 표시는 이후 단계에서 만듭니다.")],
            "visited_nodes": state["visited_nodes"] + ["결과 요청 처리"],
        }

    def chat_placeholder(state: InterviewState):
        return {
            "messages": [AIMessage(content="잡담 응답 노드에 도착했습니다. 실제 응답은 이후 단계에서 만듭니다.")],
            "visited_nodes": state["visited_nodes"] + ["잡담 응답"],
        }

    def guide(state: InterviewState):
        if state["input_type"] == "면접관 선택":
            message = "면접관이 이미 정해졌습니다. 다른 면접관으로 연습하려면 새 세션을 열어 주세요."
        elif state["completed_rounds"] >= 5:
            message = "면접이 끝났습니다. 결과를 확인하거나 새 세션을 열어 주세요."
        else:
            message = "아직 답변할 질문이 없습니다. 먼저 면접관을 선택하고 질문을 받아 주세요."
        return {
            "messages": [AIMessage(content=message)],
            "visited_nodes": state["visited_nodes"] + ["진행 안내"],
        }

    builder = StateGraph(InterviewState)
    builder.add_node("classify_input", classify_input)
    builder.add_node("choose_interviewer", choose_interviewer)
    builder.add_node("question", question)
    builder.add_node("grade", grade)
    builder.add_node("result", result_placeholder)
    builder.add_node("chat", chat_placeholder)
    builder.add_node("guide", guide)

    builder.add_edge(START, "classify_input")
    builder.add_conditional_edges(
        "classify_input", route_input,
        {
            "choose_interviewer": "choose_interviewer",
            "guide": "guide",
            "grade": "grade",
            "result": "result",
            "chat": "chat",
        },
    )
    builder.add_edge("choose_interviewer", "question")
    builder.add_edge("grade", "question")
    for node in ("question", "result", "chat", "guide"):
        builder.add_edge(node, END)
    return builder.compile()


def new_state(company: str, job: str) -> InterviewState:
    return {
        "messages": [],
        "company": company,
        "job": job,
        "interviewer": None,
        "input_type": None,
        "type_probabilities": {},
        "interviewer_probabilities": {},
        "current_question": None,
        "completed_rounds": 0,
        "round_results": [],
        "visited_nodes": [],
    }


def run_demo():
    """면접관 선택부터 두 답변의 채점과 다음 질문까지 확인합니다."""
    graph = build_graph()
    state = new_state("A은행", "데이터 분석")
    examples = [
        ("면접관 선택", "압박 면접으로 할래"),
        ("성의 있는 답변", "고객 이탈 위험을 분석해 우선 상담 대상을 제안했습니다. 제 역할은 분석 설계와 결과 보고였습니다. 상담 대상과 비교 집단을 나눠 4주 이탈률을 비교했고, 다른 캠페인 노출도 살폈습니다. 다만 관찰 기간이 짧아 장기 효과는 추가 확인이 필요합니다."),
        ("짧은 답변", "잘 모르겠습니다"),
    ]
    print(f"회사: {state['company']} / 직무: {state['job']}")
    for name, text in examples:
        previous_message_count = len(state["messages"])
        state["messages"] = state["messages"] + [HumanMessage(content=text)]
        state = graph.invoke(state)
        print(f"\n[{name}] 입력: {text}")
        print(f"  말 유형: {state['input_type']}")
        print(f"  지난 노드: {' → '.join(state['visited_nodes'])}")
        print(f"  면접관: {state['interviewer']}")
        print(f"  완료 라운드: {state['completed_rounds']}")
        print(f"  라운드 점수: {[item['score'] for item in state['round_results']]}")
        for message in state["messages"][previous_message_count + 1:]:
            print(f"  새 메시지: {message.content}")

    output = HERE / "outputs"
    output.mkdir(exist_ok=True)
    mermaid = graph.get_graph().draw_mermaid()
    (output / "step2_graph.mmd").write_text(mermaid, encoding="utf-8")
    try:
        (output / "step2_graph.png").write_bytes(graph.get_graph().draw_mermaid_png())
        print("\n그래프 구조 그림: outputs/step2_graph.png")
    except Exception as exc:
        print(f"\nPNG 그림 생성 실패: {type(exc).__name__}; Mermaid 원본은 outputs/step2_graph.mmd에 저장했습니다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2단계 면접 질문과 채점 확인")
    parser.parse_args()
    run_demo()

