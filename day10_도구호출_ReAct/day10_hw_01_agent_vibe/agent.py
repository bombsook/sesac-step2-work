"""1~3단계 도구를 Solar와 묶는 일정·공부 도우미 에이전트."""

from __future__ import annotations

import json
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain_upstage import ChatUpstage

from date_tools import days_until, get_special_days
from todo_tools import add_todo, list_todos
from youtube_tools import get_youtube_video_details, search_youtube_videos


HERE = Path(__file__).resolve().parent

for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
    env_path = folder / ".env"
    if not env_path.exists():
        continue
    for key, value in dotenv_values(env_path).items():
        if value:
            os.environ[key] = value


SYSTEM_PROMPT_TEMPLATE = """[역할]
너는 사용자의 일정과 공부를 돕는 한국어 도우미다. 질문에 필요한 도구만 사용하고 간결하게 답한다.

[규칙]
- 오늘 날짜는 {today_kst}이며 시간대는 Asia/Seoul이다. '이번 달', '내년' 같은 표현은 이 날짜를 기준으로 해석한다.
- 공휴일이나 기념일을 물으면 get_special_days를 사용한다. 공휴일은 day_type='holiday', 기념일은 day_type='anniversary'로 지정한다.
- 특정 날짜까지 남은 날은 days_until에 YYYY-MM-DD로 전달한다. 도구 결과의 날짜와 일수를 임의로 바꾸거나 다시 계산하지 않는다.
- 할 일을 등록해 달라는 요청에는 add_todo를 사용한다. 등록 요청이 명확하지 않으면 임의로 등록하지 않는다.
- 할 일을 조회하면 list_todos를 사용한다. 날짜가 명시되면 due_date로 전달하고, 날짜가 없으면 인자 없이 전체 조회한다.
- 영상을 찾을 때는 search_youtube_videos를 사용한다. 조회수, 좋아요 수, 길이를 물으면 검색 결과의 video_id를 get_youtube_video_details에 전달한다.
- 도구 결과의 status와 반환된 데이터만 근거로 답한다. no_data, no_results, not_found, invalid_input, 오류를 성공 결과와 구분한다.
- 도구에 없는 날짜, 숫자, 영상 정보를 만들어내지 않는다. 필요한 도구 인자를 정할 수 없으면 사용자에게 물어본다.

[출력 형식]
- 한국어로 핵심 결과부터 짧게 답한다.
- 질문에 필요한 날짜와 남은 날 수, 할 일, 영상 제목과 주소를 포함한다.
- 조회 결과가 없거나 도구가 실패하면 반환된 안내를 쉽게 풀어 설명한다.
"""


TOOLS = [
    get_special_days,
    days_until,
    add_todo,
    list_todos,
    search_youtube_videos,
    get_youtube_video_details,
]


@lru_cache(maxsize=1)
def _load_llm() -> ChatUpstage:
    """에이전트가 사용할 Solar 모델을 한 번 만들어 재사용합니다."""
    return ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )


def build_agent():
    """현재 한국 날짜를 포함한 시스템 프롬프트로 에이전트를 만듭니다."""
    today_kst = datetime.now(ZoneInfo("Asia/Seoul")).date().isoformat()
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(today_kst=today_kst)
    return create_agent(
        model=_load_llm(),
        tools=TOOLS,
        system_prompt=system_prompt,
    )


def run_agent(question: str) -> dict[str, object]:
    """질문을 에이전트에 보내고 도구 호출을 포함한 전체 결과를 돌려줍니다."""
    return build_agent().invoke(
        {"messages": [{"role": "user", "content": question}]}
    )


if __name__ == "__main__":
    question = "이번 달 공휴일이 언제고, 그날까지 며칠 남았어?"
    result = run_agent(question)
    for message in result["messages"]:
        record = {
            "type": type(message).__name__,
            "name": getattr(message, "name", None),
            "tool_calls": getattr(message, "tool_calls", []),
            "content": message.content,
        }
        print(json.dumps(record, ensure_ascii=False, default=str))
