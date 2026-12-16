"""할 일 등록 및 조회 도구."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field


_DB_PATH = Path(__file__).resolve().parent / "todos.db"


class AddTodoInput(BaseModel):
    """등록할 할 일의 내용과 날짜."""

    content: str = Field(description="할 일의 내용을 짧게 입력합니다.")
    due_date: str = Field(description="할 날짜를 YYYY-MM-DD 형식으로 입력합니다.")


class ListTodosInput(BaseModel):
    """할 일 조회 조건. 날짜를 생략하면 전체를 조회합니다."""

    due_date: str | None = Field(
        default=None,
        description="특정 날짜만 조회할 때 YYYY-MM-DD로 입력합니다. 생략하면 전체 조회입니다.",
    )


def _tool_json(**payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _parse_date(value: str) -> date | None:
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.isoformat() == value else None


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(_DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS todos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            due_date TEXT NOT NULL
        )
        """
    )
    return connection


@tool(args_schema=AddTodoInput)
def add_todo(content: str, due_date: str) -> str:
    """할 일을 날짜와 함께 등록합니다. 날짜는 YYYY-MM-DD 형식이어야 합니다."""
    content = content.strip()
    if not content:
        return _tool_json(
            status="invalid_input",
            message="할 일 내용을 입력해 주세요.",
        )

    if _parse_date(due_date) is None:
        return _tool_json(
            status="invalid_input",
            message="날짜를 YYYY-MM-DD 형식으로 입력해 주세요. 예: 2026-12-25",
        )

    connection: sqlite3.Connection | None = None
    try:
        connection = _connect()
        cursor = connection.execute(
            "INSERT INTO todos (content, due_date) VALUES (?, ?)",
            (content, due_date),
        )
        connection.commit()
        return _tool_json(
            status="ok",
            message="할 일을 등록했습니다.",
            todo={"id": cursor.lastrowid, "content": content, "due_date": due_date},
        )
    except sqlite3.Error:
        return _tool_json(
            status="error",
            message="할 일을 저장하지 못했습니다. 다시 시도해 주세요.",
        )
    finally:
        if connection is not None:
            connection.close()


@tool(args_schema=ListTodosInput)
def list_todos(due_date: str | None = None) -> str:
    """할 일을 조회합니다. 날짜를 주면 그날만, 생략하면 전체를 조회합니다."""
    if due_date is not None and _parse_date(due_date) is None:
        return _tool_json(
            status="invalid_input",
            message="조회 날짜를 YYYY-MM-DD 형식으로 입력해 주세요. 예: 2026-12-25",
        )

    connection: sqlite3.Connection | None = None
    try:
        connection = _connect()
        if due_date is None:
            rows = connection.execute(
                "SELECT id, content, due_date FROM todos ORDER BY due_date, id"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT id, content, due_date FROM todos WHERE due_date = ? ORDER BY id",
                (due_date,),
            ).fetchall()

        todos = [dict(row) for row in rows]
        if not todos:
            message = (
                "등록된 할 일이 없습니다."
                if due_date is None
                else f"{due_date}에 등록된 할 일이 없습니다."
            )
            return _tool_json(
                status="no_data",
                due_date=due_date,
                count=0,
                todos=[],
                message=message,
            )

        return _tool_json(
            status="ok",
            due_date=due_date,
            count=len(todos),
            todos=todos,
        )
    except sqlite3.Error:
        return _tool_json(
            status="error",
            message="할 일을 조회하지 못했습니다. 다시 시도해 주세요.",
        )
    finally:
        if connection is not None:
            connection.close()
