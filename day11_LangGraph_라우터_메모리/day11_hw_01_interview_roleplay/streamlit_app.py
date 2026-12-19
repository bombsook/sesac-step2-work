"""저장된 면접 세션을 고르고 이어 하는 Streamlit 대화 화면.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import os
from datetime import datetime, timedelta, timezone

import streamlit as st
from langchain_core.messages import HumanMessage

from interview_graph import load_env
from session_store import SessionStore


load_env()
st.set_page_config(page_title="면접 롤플레잉", page_icon=":material/record_voice_over:")
st.title("면접 롤플레잉")

missing = [name for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY") if not os.getenv(name)]
if missing:
    st.warning(f"저장소 맨 위 .env에 {', '.join(missing)}를 적고 앱을 다시 켭니다.")
    st.stop()

st.session_state.setdefault("selected_thread_id", None)

with SessionStore() as store:
    with st.sidebar:
        st.header("새 면접")
        company = st.text_input("회사", key="new_company")
        job = st.text_input("직무", key="new_job")
        if st.button("새 세션", key="create_session", width="stretch"):
            try:
                st.session_state.selected_thread_id = store.create_session(company, job)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()

        st.subheader("세션 목록")
        sessions = store.list_sessions()
        if not sessions:
            st.caption("저장된 세션이 없습니다.")
        for session in sessions:
            thread_id = session["thread_id"]
            saved = store.get_state(thread_id)
            created = datetime.fromisoformat(session["created_at"]).astimezone(
                timezone(timedelta(hours=9))
            ).strftime("%Y-%m-%d %H:%M:%S")
            label = (
                f"{session['company']} · {session['job']} · "
                f"{session['interviewer'] or '면접관 미선택'} · "
                f"완료 {saved['completed_rounds']}/5 · {created}"
            )
            if st.button(
                label,
                key=f"session_{thread_id}",
                type="primary" if thread_id == st.session_state.selected_thread_id else "secondary",
                width="stretch",
                wrap=True,
            ):
                st.session_state.selected_thread_id = thread_id
                st.rerun()

    selected_thread_id = st.session_state.selected_thread_id
    if selected_thread_id is None:
        st.info("사이드바에서 회사와 직무를 입력해 새 세션을 열거나, 저장된 세션을 골라 주세요.")
    else:
        state = store.get_state(selected_thread_id)
        st.caption(f"{state['company']} · {state['job']} · {state['interviewer'] or '면접관 미선택'}")
        completed = state["completed_rounds"]
        score = sum(item["score"] for item in state["round_results"])
        if completed:
            st.write(f"완료 {completed}/5라운드 · 누적 점수 {score}/{completed * 5}점")
        else:
            st.write("완료 0/5라운드 · 아직 점수 없음")

        if not state["messages"]:
            st.info("기술, 인성, 압박 면접관 중 하나를 골라 말해 주세요. 예: 압박 면접으로 할래")
        for message in state["messages"]:
            role = "user" if isinstance(message, HumanMessage) else "assistant"
            with st.chat_message(role):
                st.markdown(message.content.replace("\n", "  \n"))

        prompt = st.chat_input("면접관을 고르거나 질문에 답해 주세요", key="chat_prompt")
        if prompt:
            with st.spinner("면접을 진행하고 있습니다"):
                store.send_message(selected_thread_id, prompt)
            st.rerun()
