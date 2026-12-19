"""3단계 설계 전에 다섯 라운드 기록으로 Solar 리포트 출력을 확인합니다."""

import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from interview_graph import make_solar


class ReportProbe(BaseModel):
    strengths: list[str] = Field(description="답변 기록에서 확인되는 강점")
    weaknesses: list[str] = Field(description="답변 기록에서 확인되는 약점")
    next_practice: list[str] = Field(description="다음 면접에서 연습할 구체적인 내용")


rounds = [
    {
        "question": "A은행 데이터 분석 직무에서, 특정 고객 세그먼트의 이탈 위험을 예측해야 한다면 어떤 데이터 지표와 분석 방법을 선택하고 그 근거를 어떻게 설명하시겠습니까?",
        "answer": "고객 이탈 위험을 분석해 우선 상담 대상을 제안했습니다. 제 역할은 분석 설계와 결과 보고였습니다. 상담 대상과 비교 집단을 나눠 4주 이탈률을 비교했고, 다른 캠페인 노출도 살폈습니다. 다만 관찰 기간이 짧아 장기 효과는 추가 확인이 필요합니다.",
        "score": 2,
        "good_points": [
            "상담 대상과 비교 집단을 나눠 4주 이탈률을 비교하는 방식으로 이탈 위험을 실증적으로 확인하려 한 점이 드러남",
            "다른 캠페인 노출이라는 교란 요인을 고려하려 했고, 관찰 기간이 짧아 장기 효과는 추가 확인이 필요하다고 한계를 인식함",
            "본인 역할이 분석 설계와 결과 보고였음을 밝혀 참여 범위를 구분함",
        ],
        "improve_points": [
            "질문에서 요구한 특정 고객 세그먼트의 이탈 위험 예측을 위한 구체적 데이터 지표(예: 이용률, 거래·결제, 상담·불만, 채널 활동 등)를 제시하지 않음",
            "분석 방법(모델 유형, 변수 선택, 검증 방식, 위험 점수화·우선순위화 기준 등)을 구체적으로 설명하지 않음",
            "A은행 데이터 분석 직무 맥락과 세그먼트 정의, 예측 목적과 의사결정 활용 방식에 대한 설명이 부족함",
            "상담 대상 제안 경험이 예측 모델 설계인지 캠페인 효과 분석인지 관계가 불분명해 질문에 대한 직접 답변이 약함",
        ],
    },
    {
        "question": "A은행 데이터 분석 직무에서 이탈 위험 예측 모델을 실제 운영 환경에 적용할 때, 모델 성능이 시간이 지나며 저하될 가능성을 어떻게 감지하고 대응하시겠습니까?",
        "answer": "잘 모르겠습니다",
        "score": 1,
        "good_points": [],
        "improve_points": [
            "이탈 위험 예측 모델의 성능 저하 가능성을 어떻게 감지할지(예: 시간에 따른 성능 지표 모니터링, 데이터 분포 변화 확인 등)에 대한 설명이 전혀 없음",
            "운영 환경에서의 대응 방안(재학습, 임계값 조정, 모니터링 체계 등)에 대한 구체적 언급이 없음",
            "질문과 관련된 최소한의 개념이나 접근도 제시하지 못해 답변으로 보기 어려움",
        ],
    },
    {
        "question": "A은행 데이터 분석 직무에서 예측 결과를 고객 응대에 사용할 때, 현업이 결과를 오해하지 않도록 어떻게 설명하시겠습니까?",
        "answer": "위험 점수의 의미와 사용하면 안 되는 경우를 한 장짜리 안내문으로 정리하고, 현업 담당자와 적용 사례를 함께 확인하겠습니다.",
        "score": 3,
        "good_points": ["위험 점수의 의미와 사용 제한을 설명하려는 계획이 있음", "현업 담당자와 사례를 확인하겠다고 함"],
        "improve_points": ["예측 오차와 불확실성을 어떤 수치로 전달할지 빠져 있음", "오용 여부를 사후 점검하는 절차가 부족함"],
    },
    {
        "question": "A은행 데이터 분석 직무에서 고객 이탈 방지 조치의 효과를 어떻게 검증하시겠습니까?",
        "answer": "조치 전 4주 이탈률을 지표로 정하고 고객을 무작위로 두 집단에 배정하겠습니다. 우선 상담 집단과 기존 대응 집단의 이탈률을 같은 기간 비교하고, 다른 캠페인 노출과 집단 간 고객 특성도 확인하겠습니다. 단기 결과만으로 장기 효과를 단정하지 않겠습니다.",
        "score": 4,
        "good_points": ["지표를 먼저 정하고 무작위 배정과 동기간 비교를 제시함", "다른 캠페인과 고객 특성의 영향을 점검함", "단기 관찰의 한계를 인정함"],
        "improve_points": ["필요한 표본 크기와 이탈률 차이의 판단 기준을 설명하면 더 좋음"],
    },
    {
        "question": "A은행 데이터 분석 직무에서 고객 데이터가 누락되거나 편향된 사실을 발견하면 어떻게 대응하시겠습니까?",
        "answer": "누락된 값을 먼저 채우고 모델을 다시 돌리겠습니다. 그래도 결과가 안 좋으면 다른 모델을 써 보겠습니다.",
        "score": 2,
        "good_points": ["데이터 누락을 해결한 뒤 다시 평가하려는 방향은 제시함"],
        "improve_points": ["누락 원인과 특정 고객군의 편향 여부를 조사하지 않음", "값을 채우는 방식이 결과에 미치는 영향을 검증하지 않음"],
    },
]

payload = {"company": "A은행", "job": "데이터 분석", "round_results": rounds}
system = (
    "너는 면접 연습 결과를 정리하는 평가자다. 제공된 회사, 직무, 다섯 라운드의 질문, 답변, 점수, 피드백만 근거로 "
    "반복해서 드러나는 강점과 약점, 다음에 연습할 내용을 한국어로 작성하라. "
    "한 번만 나온 내용을 반복된 경향이라고 단정하지 마라. 제공되지 않은 경험이나 회사 사실을 만들어내지 마라. "
    "다음 연습은 약점과 연결된 구체적인 행동으로 적어라."
)
result = make_solar().with_structured_output(ReportProbe).invoke(
    [SystemMessage(content=system), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]
)
record = {
    "input": payload,
    "input_sources": {"rounds_1_2": "2단계 실제 그래프 실행 결과", "rounds_3_5": "이번 시험용 가상 예시"},
    "structured_output": result.model_dump(),
}
path = Path(__file__).resolve().parent / "outputs" / "step3_report_probe.json"
path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(record, ensure_ascii=False, indent=2))
