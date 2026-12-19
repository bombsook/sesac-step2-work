"""두 세션을 2라운드까지 진행하고 새 연결에서 하나만 이어 하는 시험."""

import json
from pathlib import Path

from session_store import SessionStore


def summary(thread_id, state):
    return {
        "thread_id": thread_id,
        "company": state["company"],
        "job": state["job"],
        "interviewer": state["interviewer"],
        "completed_rounds": state["completed_rounds"],
        "round_scores": [item["score"] for item in state["round_results"]],
    }


with SessionStore() as store:
    bank_id = store.create_session("A은행", "데이터 분석")
    game_id = store.create_session("B게임사", "서버 개발")
    store.send_message(bank_id, "압박 면접으로 할래")
    store.send_message(game_id, "기술 면접으로 할래")
    store.send_message(
        bank_id,
        "제 답변은 고객 이탈 위험을 분석할 때 거래 빈도와 상담 이력을 살피고, "
        "비교 집단을 두어 결과를 확인하겠다는 것입니다. 짧은 관찰 기간의 한계도 보고하겠습니다.",
    )
    store.send_message(
        game_id,
        "제 답변은 서버의 응답 시간과 오류율을 먼저 확인하고, 부하가 몰리는 지점을 찾은 뒤 "
        "변경 전후 지표를 비교해 개선 효과를 검증하겠다는 것입니다.",
    )
    store.send_message(bank_id, "잘 모르겠습니다")
    store.send_message(game_id, "잘 모르겠습니다")

with SessionStore() as store:
    all_sessions = store.list_sessions()
    bank_before = summary(bank_id, store.get_state(bank_id))
    game_before = summary(game_id, store.get_state(game_id))
    assert bank_before["completed_rounds"] == game_before["completed_rounds"] == 2

    store.send_message(
        bank_id,
        "제 답변은 먼저 핵심 지표와 비교 기준을 정하고, 다른 캠페인이나 고객군 차이의 영향을 "
        "확인한 다음 분석 결과와 한계를 현업 담당자에게 설명하겠다는 것입니다.",
    )
    bank_after = summary(bank_id, store.get_state(bank_id))
    game_after = summary(game_id, store.get_state(game_id))
    assert bank_after["completed_rounds"] == 3
    assert game_after == game_before

record = {
    "all_sessions_after_reopen": all_sessions,
    "new_session_ids": [bank_id, game_id],
    "after_reopen_before_extra_round": [bank_before, game_before],
    "after_extra_round_in_bank_session": [bank_after, game_after],
}
path = Path(__file__).resolve().parent / "outputs" / "step4_two_sessions_demo.json"
path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(record, ensure_ascii=False, indent=2))
