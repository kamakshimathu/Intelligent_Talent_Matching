"""Lightweight Streamlit UI for the conversational matching agent."""

from __future__ import annotations

import streamlit as st

from matching_agent import MatchingAgent, available_agent_tools, call_filesystem_tool
from privacy import redact_text
from resource_limits import DEFAULT_LIMITS, query_error


st.set_page_config(page_title="AI Resume Matching Agent", layout="wide")


@st.cache_resource
def get_agent() -> MatchingAgent:
    return MatchingAgent()


agent = get_agent()
# Reset sessions from the old format, which retained unminimized results.
legacy_session = st.session_state.pop("chat_messages", None) is not None
if "agent_state" not in st.session_state or legacy_session:
    st.session_state["agent_state"] = agent.initial_state()

st.title("AI Resume Matching Agent")

with st.sidebar:
    st.subheader("Available Tools")
    st.caption("Filesystem tools and matching-agent tools")
    for tool_name in available_agent_tools():
        st.write(f"- `{tool_name}`")

    st.subheader("Filesystem Demo")
    if st.button("List resumes"):
        files = call_filesystem_tool("list_files", directory=".")
        if files and isinstance(files, list) and files[0].get("success") is False:
            st.error(files[0].get("error"))
        else:
            st.write(f"{len(files)} files found")
            st.dataframe(files, use_container_width=True)

    if st.button("Reset conversation"):
        st.session_state["agent_state"] = agent.initial_state()
        st.rerun()

for message in st.session_state["agent_state"]["messages"]:
    with st.chat_message(message["role"]):
        st.text(redact_text(message["content"]))

prompt = st.chat_input("Find candidates with React and 3+ years experience",
                       max_chars=DEFAULT_LIMITS.max_interactive_query_chars)
if prompt is not None and query_error(prompt):
    state = agent.invoke(prompt, st.session_state["agent_state"])
    st.session_state["agent_state"] = state
    st.error(state["report"])
elif prompt:
    with st.chat_message("user"):
        st.text(redact_text(prompt))

    with st.chat_message("assistant"):
        with st.spinner("Matching candidates..."):
            st.session_state["agent_state"] = agent.invoke(
                prompt, st.session_state["agent_state"]
            )
            report = st.session_state["agent_state"].get("report", "")
        st.text(report)
