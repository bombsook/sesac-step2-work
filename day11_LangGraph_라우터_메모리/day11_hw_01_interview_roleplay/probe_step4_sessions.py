"""두 면접 세션을 만든 뒤 새 연결에서 한 세션만 이어지는지 확인합니다."""

import json
from pathlib import Path

from session_store import SessionStore


with SessionStore() as store:
    first_id = store.create_session("A은행", "데이터 분석")
    second_id = store.create_session("B게임사", "서버 개발")
    first_before_choice = store.get_state(first_id)
    assert first_before_choice["company"] == "A은행"
    assert first_before_choice["interviewer"] is None

    store.send_message(first_id, "압박 면접으로 할래")
    store.send_message(second_id, "기술 면접으로 할래")
    first_after_answer = store.send_message(
        first_id,
        "제 답변은 먼저 필요한 지표를 정하고 두 집단의 결과를 같은 기간에 비교하겠다는 것입니다. "
        "다른 요인의 영향과 관찰 기간의 한계도 확인하겠습니다.",
    )
    assert first_after_answer["completed_rounds"] == 1
    first_message_count = len(first_after_answer["messages"])

with SessionStore() as store:
    first_reopened = store.get_state(first_id)
    second_reopened = store.get_state(second_id)
    assert first_reopened["completed_rounds"] == 1
    assert len(first_reopened["messages"]) == first_message_count
    assert second_reopened["completed_rounds"] == 0
    first_continued = store.send_message(first_id, "잘 모르겠습니다")
    second_unchanged = store.get_state(second_id)
    assert first_continued["completed_rounds"] == 2
    assert second_unchanged["completed_rounds"] == 0
    assert first_continued["company"] == "A은행"
    assert first_continued["interviewer"] == "압박"
    rows = [row for row in store.list_sessions() if row["thread_id"] in {first_id, second_id}]

record = {
    "sessions": rows,
    "first_before_reopen": {
        "thread_id": first_id,
        "company": first_after_answer["company"],
        "job": first_after_answer["job"],
        "interviewer": first_after_answer["interviewer"],
        "completed_rounds": first_after_answer["completed_rounds"],
        "round_scores": [item["score"] for item in first_after_answer["round_results"]],
        "message_count": first_message_count,
    },
    "first_after_reopen_and_continue": {
        "thread_id": first_id,
        "company": first_continued["company"],
        "job": first_continued["job"],
        "interviewer": first_continued["interviewer"],
        "completed_rounds": first_continued["completed_rounds"],
        "round_scores": [item["score"] for item in first_continued["round_results"]],
        "message_count": len(first_continued["messages"]),
    },
    "second_unchanged": {
        "thread_id": second_id,
        "company": second_unchanged["company"],
        "job": second_unchanged["job"],
        "interviewer": second_unchanged["interviewer"],
        "completed_rounds": second_unchanged["completed_rounds"],
        "round_scores": [item["score"] for item in second_unchanged["round_results"]],
    },
}
path = Path(__file__).resolve().parent / "outputs" / "step4_sessions_demo.json"
path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(record, ensure_ascii=False, indent=2))
