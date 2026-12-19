"""기존 3단계 그래프에 SQLite 체크포인터를 붙여 저장과 새 연결 읽기를 시험합니다."""

import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from interview_graph import build_graph, new_state


here = Path(__file__).resolve().parent
database = here / "checkpoint.db"
thread_id = f"probe-{uuid4().hex}"
config = {"configurable": {"thread_id": thread_id}}

first_connection = sqlite3.connect(database, check_same_thread=False)
try:
    first_graph = build_graph().builder.compile(checkpointer=SqliteSaver(first_connection))
    state = new_state("A은행", "데이터 분석")
    state["messages"] = [HumanMessage(content="압박 면접으로 할래")]
    first_graph.invoke(state, config=config)
finally:
    first_connection.close()

second_connection = sqlite3.connect(database, check_same_thread=False)
try:
    tables = [
        row[0]
        for row in second_connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        )
    ]
    second_graph = build_graph().builder.compile(checkpointer=SqliteSaver(second_connection))
    saved = second_graph.get_state(config).values
finally:
    second_connection.close()

record = {
    "database": database.name,
    "thread_id": thread_id,
    "tables": tables,
    "saved_state": {
        "company": saved["company"],
        "job": saved["job"],
        "interviewer": saved["interviewer"],
        "completed_rounds": saved["completed_rounds"],
        "round_scores": [item["score"] for item in saved["round_results"]],
        "current_question": saved["current_question"],
    },
}
output = here / "outputs" / "step4_sqlite_probe.json"
output.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(record, ensure_ascii=False, indent=2))
