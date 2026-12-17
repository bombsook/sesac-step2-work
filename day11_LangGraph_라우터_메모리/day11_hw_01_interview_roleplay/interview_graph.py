"""1단계: Jev로 말과 면접관을 고르고 조건에 따라 노드를 연결합니다."""

import argparse
import os
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import dotenv_values
from langchain_core.messages import AIMessage, HumanMessage
from langchain_typesafe import Choice, TypeSafeClassifier
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

HERE = Path(__file__).resolve().parent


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


def build_graph(classifier=None):
    """1단계 그래프를 조립합니다. 이후 단계에서 자리 표시 노드를 교체합니다."""
    if classifier is None:
        classifier = make_classifier()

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

    def question_placeholder(state: InterviewState):
        return {
            "messages": [AIMessage(content="질문 노드에 도착했습니다. 실제 질문은 2단계에서 만듭니다.")],
            "visited_nodes": state["visited_nodes"] + ["질문"],
        }

    def grade_placeholder(state: InterviewState):
        return {
            "messages": [AIMessage(content="답변 채점 노드에 도착했습니다. 실제 채점은 2단계에서 만듭니다.")],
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
    builder.add_node("question", question_placeholder)
    builder.add_node("grade", grade_placeholder)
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
    for node in ("question", "grade", "result", "chat", "guide"):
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
        "visited_nodes": [],
    }


def run_demo():
    """유형별 입력과 면접 상태에 따른 경로를 화면에서 확인합니다."""
    graph = build_graph()
    state = new_state("예시은행", "데이터 분석")
    examples = [
        ("최초 선택", "압박 면접으로 할래", None, 0),
        ("질문 전 답변", "잘 모르겠습니다", None, 0),
        ("질문 후 답변", "잘 모르겠습니다", "협업 경험을 말씀해 주세요.", 0),
        ("결과 요청", "결과 보여 줘", "협업 경험을 말씀해 주세요.", 0),
        ("잡담", "오늘 날씨 어때", "협업 경험을 말씀해 주세요.", 0),
        ("면접관 변경", "인성 면접으로 바꿔줘", "협업 경험을 말씀해 주세요.", 0),
        ("면접 종료 후 답변", "잘 모르겠습니다", "협업 경험을 말씀해 주세요.", 5),
    ]
    print(f"회사: {state['company']} / 직무: {state['job']}")
    for name, text, question, rounds in examples:
        state["current_question"] = question
        state["completed_rounds"] = rounds
        state["messages"] = state["messages"] + [HumanMessage(content=text)]
        state = graph.invoke(state)
        print(f"\n[{name}] 입력: {text}")
        print(f"  말 유형: {state['input_type']}")
        print(f"  유형별 확률: {state['type_probabilities']}")
        print(f"  지난 노드: {' → '.join(state['visited_nodes'])}")
        print(f"  면접관: {state['interviewer']}")
        print(f"  면접관 선택 확률(최초 선택 결과): {state['interviewer_probabilities']}")
        print(f"  응답: {state['messages'][-1].content}")

    output = HERE / "outputs"
    output.mkdir(exist_ok=True)
    mermaid = graph.get_graph().draw_mermaid()
    (output / "step1_graph.mmd").write_text(mermaid, encoding="utf-8")
    try:
        (output / "step1_graph.png").write_bytes(graph.get_graph().draw_mermaid_png())
        print("\n그래프 구조 그림: outputs/step1_graph.png")
    except Exception as exc:
        print(f"\nPNG 그림 생성 실패: {type(exc).__name__}; Mermaid 원본은 outputs/step1_graph.mmd에 저장했습니다.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1단계 면접 그래프 경로 확인")
    parser.parse_args()
    run_demo()

