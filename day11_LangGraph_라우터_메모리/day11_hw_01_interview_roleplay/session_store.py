"""면접 세션 목록과 LangGraph 체크포인트를 같은 SQLite 파일에 보관합니다."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from interview_graph import build_graph, new_state


DATABASE = Path(__file__).resolve().parent / "checkpoint.db"


class SessionStore:
    def __init__(self):
        self.connection = sqlite3.connect(DATABASE, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                thread_id TEXT PRIMARY KEY,
                company TEXT NOT NULL,
                job TEXT NOT NULL,
                interviewer TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        self.connection.commit()
        self._graph = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.connection.close()

    @property
    def graph(self):
        if self._graph is None:
            self._graph = build_graph(checkpointer=SqliteSaver(self.connection))
        return self._graph

    def create_session(self, company: str, job: str) -> str:
        company, job = company.strip(), job.strip()
        if not company or not job:
            raise ValueError("회사와 직무를 모두 입력해 주세요.")
        thread_id = uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        self.connection.execute(
            "INSERT INTO sessions (thread_id, company, job, interviewer, created_at) VALUES (?, ?, ?, NULL, ?)",
            (thread_id, company, job, created_at),
        )
        self.connection.commit()
        return thread_id

    def list_sessions(self) -> list[dict]:
        rows = self.connection.execute(
            "SELECT thread_id, company, job, interviewer, created_at FROM sessions ORDER BY created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]

    def get_session(self, thread_id: str) -> dict:
        row = self.connection.execute(
            "SELECT thread_id, company, job, interviewer, created_at FROM sessions WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"세션을 찾을 수 없습니다: {thread_id}")
        return dict(row)

    def get_state(self, thread_id: str) -> dict:
        session = self.get_session(thread_id)
        config = {"configurable": {"thread_id": thread_id}}
        saved = self.graph.get_state(config).values
        return saved if saved else new_state(session["company"], session["job"])

    def send_message(self, thread_id: str, text: str) -> dict:
        session = self.get_session(thread_id)
        config = {"configurable": {"thread_id": thread_id}}
        saved = self.graph.get_state(config).values
        if saved:
            graph_input = {"messages": [HumanMessage(content=text)]}
        else:
            graph_input = new_state(session["company"], session["job"])
            graph_input["messages"] = [HumanMessage(content=text)]
        state = self.graph.invoke(graph_input, config=config)
        if session["interviewer"] is None and state["interviewer"] is not None:
            self.connection.execute(
                "UPDATE sessions SET interviewer = ? WHERE thread_id = ?",
                (state["interviewer"], thread_id),
            )
            self.connection.commit()
        return state
