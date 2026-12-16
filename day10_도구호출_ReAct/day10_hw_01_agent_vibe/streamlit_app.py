"""Streamlit 대화 화면: 4단계 에이전트와 도구 실행 결과를 보여 줍니다."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st
from langchain_core.messages import HumanMessage

from agent import build_agent


def _message_text(content: Any) -> str:
    """LangChain 메시지 content를 화면에 표시할 문자열로 바꿉니다."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ]
        return "\n".join(parts)
    return str(content)


def _parse_tool_result(content: Any) -> dict[str, Any] | None:
    """JSON 형식 도구 결과면 딕셔너리로 읽습니다."""
    try:
        parsed = json.loads(_message_text(content))
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def make_reply(question: str, agent_history: list[Any]) -> dict[str, Any]:
    """에이전트에 질문을 보내고 답, 새 메시지, 도구 실행 내역을 돌려줍니다."""
    try:
        result = build_agent().invoke(
            {"messages": [*agent_history, HumanMessage(content=question)]}
        )
    except Exception as exc:
        return {
            "answer": f"에이전트를 실행하지 못했습니다: {exc}",
            "new_messages": [],
            "tools": [],
            "video": None,
        }

    all_messages = result.get("messages", [])
    new_messages = all_messages[len(agent_history) :]
    answer = "답을 받지 못했습니다. 질문을 조금 바꿔 다시 시도해 주세요."
    for message in reversed(new_messages):
        if getattr(message, "type", "") == "ai" and not getattr(message, "tool_calls", []):
            text = _message_text(getattr(message, "content", ""))
            if text:
                answer = text
                break

    tool_events: list[dict[str, Any]] = []
    events_by_id: dict[str, dict[str, Any]] = {}
    video: dict[str, Any] | None = None
    search_videos: list[dict[str, Any]] = []

    for message in new_messages:
        if getattr(message, "type", "") == "ai":
            for call in getattr(message, "tool_calls", []):
                event = {
                    "name": call.get("name", "알 수 없는 도구"),
                    "args": call.get("args", {}),
                    "result": None,
                }
                tool_events.append(event)
                call_id = call.get("id")
                if call_id:
                    events_by_id[call_id] = event
        elif getattr(message, "type", "") == "tool":
            tool_call_id = getattr(message, "tool_call_id", None)
            event = events_by_id.get(tool_call_id)
            if event is None:
                event = {
                    "name": getattr(message, "name", "알 수 없는 도구"),
                    "args": {},
                    "result": None,
                }
                tool_events.append(event)
            result_text = _message_text(getattr(message, "content", ""))
            event["result"] = result_text
            parsed = _parse_tool_result(result_text)
            if parsed and parsed.get("status") == "ok":
                if event["name"] == "get_youtube_video_details":
                    details = parsed.get("video")
                    if isinstance(details, dict) and details.get("video_id"):
                        video = {
                            **details,
                            "url": f"https://www.youtube.com/watch?v={details['video_id']}",
                        }
                elif event["name"] == "search_youtube_videos":
                    videos = parsed.get("videos")
                    if isinstance(videos, list):
                        search_videos.extend(
                            item for item in videos if isinstance(item, dict)
                        )

    if video is None and search_videos:
        # 모델이 답변에서 고른 제목을 검색 결과 중 찾아 같은 영상을 표시합니다.
        video = next(
            (
                item
                for item in search_videos
                if isinstance(item.get("title"), str)
                and item["title"] in answer
            ),
            search_videos[0],
        )

    return {
        "answer": answer,
        "new_messages": new_messages,
        "tools": tool_events,
        "video": video,
    }


def _render_message(message: dict[str, Any]) -> None:
    """저장된 대화 항목을 다시 표시합니다. 도구를 재호출하지 않습니다."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        video = message.get("video")
        candidates: list[dict[str, Any]] = []
        for event in message.get("tools", []):
            if event.get("name") != "search_youtube_videos":
                continue
            result = _parse_tool_result(event.get("result", ""))
            videos = result.get("videos", []) if result else []
            if isinstance(videos, list):
                candidates.extend(item for item in videos if isinstance(item, dict))
        selected = next(
            (
                item
                for item in candidates
                if isinstance(item.get("title"), str)
                and item["title"] in message["content"]
            ),
            None,
        )
        if selected:
            video = selected
        if isinstance(video, dict) and video.get("url"):
            title = video.get("title") or "찾은 YouTube 영상"
            st.video(video["url"], alt=f"YouTube 영상 플레이어: {title}")
            st.caption(title)
        tool_events = message.get("tools", [])
        if tool_events:
            with st.expander("사용한 도구와 결과"):
                for event in tool_events:
                    st.markdown(f"**{event['name']}**")
                    st.caption("입력 인자")
                    st.code(json.dumps(event.get("args", {}), ensure_ascii=False, indent=2), language="json")
                    st.caption("도구 응답")
                    st.code(event.get("result") or "응답 없음", language="json")


st.set_page_config(page_title="내 일정과 공부 도우미", page_icon=":material/event:")
st.title("내 일정과 공부 도우미")
st.caption("공휴일, 남은 날, 할 일과 YouTube 영상을 물어보세요.")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("agent_turns", [])

with st.chat_message("assistant"):
    st.markdown("공휴일, 할 일, 공부할 영상을 물으면 도구를 골라 답합니다.")

for saved_message in st.session_state.messages:
    _render_message(saved_message)

question = st.chat_input("예: 이번 달 공휴일에 볼 면접 준비 영상 하나 찾아 줘")
if question:
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    _render_message(user_message)

    recent_turns = st.session_state.agent_turns[-2:]
    agent_history = [message for turn in recent_turns for message in turn]
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            reply = make_reply(question, agent_history)
        st.markdown(reply["answer"])
        video = reply.get("video")
        if isinstance(video, dict) and video.get("url"):
            title = video.get("title") or "찾은 YouTube 영상"
            st.video(video["url"], alt=f"YouTube 영상 플레이어: {title}")
            st.caption(title)
        if reply["tools"]:
            with st.expander("사용한 도구와 결과"):
                for event in reply["tools"]:
                    st.markdown(f"**{event['name']}**")
                    st.caption("입력 인자")
                    st.code(json.dumps(event.get("args", {}), ensure_ascii=False, indent=2), language="json")
                    st.caption("도구 응답")
                    st.code(event.get("result") or "응답 없음", language="json")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply["answer"],
            "video": reply.get("video"),
            "tools": reply["tools"],
        }
    )
    if reply["new_messages"]:
        st.session_state.agent_turns.append(reply["new_messages"])
