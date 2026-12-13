"""Streamlit recruitment workspace backed by the existing matching agent."""

from __future__ import annotations

import streamlit as st

from interview_questions import MAX_INTERVIEW_QUESTIONS, build_interview
from matching_agent import MatchingAgent, compare_candidates
from requirements_model import Requirements
from resource_limits import DEFAULT_LIMITS
from ui import views
from ui.presentation import (
    GROUP_LABELS,
    candidate_groups,
    candidate_option,
    evaluation_summary,
    markdown,
    readable_ranking_explanation,
    shortlist_counts,
    transcript_text,
)

PAGES = ("Overview", "Search", "Shortlist", "Compare", "Interviews", "Assistant", "Evaluation")
EXAMPLES = (
    ("Python backend", "Python required. At least 72 months of overall experience. AWS optional."),
    ("Full-stack development", "React and PostgreSQL required. AWS optional."),
    ("Cloud platform", "AWS or Azure required. Docker optional."),
)
QUERY_LIMIT = DEFAULT_LIMITS.max_interactive_query_chars

st.set_page_config(page_title="Intelligent Talent Matching", layout="wide")


@st.cache_resource
def get_agent():
    return MatchingAgent()


@st.cache_data
def get_evaluation_summary():
    return evaluation_summary()


def go(page):
    st.session_state["_itm_page"] = page


def set_example(query):
    st.session_state["_itm_draft"] = query
    st.session_state["_itm_search_input"] = query
    go("Search")


def reset():
    for key in list(st.session_state):
        if key.startswith("_itm_") and key != "_itm_page":
            del st.session_state[key]
    st.session_state["agent_state"] = get_agent().initial_state()
    go("Overview")


def run_turn(prompt, label):
    with st.spinner(label):
        state = get_agent().invoke(prompt, st.session_state["agent_state"])
    st.session_state["agent_state"] = state
    if state.get("turn_outcome") in {"search_results", "search_empty"}:
        for key in ("_itm_interview_request", "_itm_selected", "_itm_compare_first", "_itm_compare_second",
                    "_itm_interview_candidate"):
            st.session_state.pop(key, None)
    return state


def outcome(state):
    current = state.get("turn_outcome")
    if current in {"invalid_request", "technical_failure"}:
        if state.get("error"):
            st.error(markdown(state["error"]))
        if state.get("last_successful_search"):
            st.caption("The last successful search remains active.")
        if current == "technical_failure":
            st.caption("Check the local synthetic index, then retry the search.")
    elif state.get("pending_requirements"):
        notice = "Candidate views use the previous successful search." if state.get("last_successful_search") else "Candidate views populate after a successful search."
        st.warning(f"Clarification pending. {notice}")
    elif current == "search_empty":
        st.info("The search returned no candidates. Try a different synthetic job description.")


def overview():
    st.title("Intelligent Talent Matching")
    st.subheader("Review candidate evidence against the job")
    st.write("Search the synthetic resume corpus, inspect source-linked evidence, and prepare focused interviews.")
    st.button("Start a search", type="primary", on_click=go, args=("Search",), icon=":material/search:")
    st.subheader("Example searches")
    for slot, (title, query) in zip(st.columns(3, gap="medium", wrap=True), EXAMPLES, strict=True):
        with slot, st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(query)
            st.button(f"Use {title} example", on_click=set_example, args=(query,), width="stretch", wrap=True)
    st.subheader("Reading the shortlist")
    left, right = st.columns(2, gap="medium", wrap=True)
    with left, st.container(border=True):
        views.group_badge("supported")
        st.write("The retrieved evidence supports the assessable mandatory requirements.")
    with right, st.container(border=True):
        views.group_badge("evidence_review")
        st.write("One or more mandatory criteria need review because evidence is missing, uncertain, conflicting, or below the threshold.")
    with st.expander("How matching works"):
        st.write("A local encoder and FAISS retrieve passages. The matcher assesses those passages, applies Policy 2.0, "
                 "and groups candidates before limiting the returned shortlist. A human reviewer retains hiring authority.")


def search():
    st.title("Search")
    st.caption("Use a synthetic job description with the skills and experience you want to review.")
    st.session_state.setdefault("_itm_search_input", st.session_state.get("_itm_draft", ""))
    query = st.text_area("Job description", key="_itm_search_input", height=155, max_chars=QUERY_LIMIT,
                         placeholder="Python required. 36 months overall experience preferred. AWS optional.")
    st.session_state["_itm_draft"] = query
    if st.button("Search synthetic resumes", type="primary", icon=":material/search:"):
        run_turn(query or "", "Retrieving and assessing synthetic evidence…")
    state = st.session_state["agent_state"]
    if state.get("last_successful_search") or state.get("pending_requirements"):
        with st.expander("Refine or clarify requirements", expanded=bool(state.get("pending_requirements"))):
            with st.form("_itm_refinement", clear_on_submit=True):
                feedback = st.text_input("Refinement or clarification", max_chars=QUERY_LIMIT,
                                         placeholder="Make AWS optional instead.")
                if st.form_submit_button("Apply refinement"):
                    state = run_turn(feedback, "Applying the requirement update…")
    outcome(state)
    if state.get("pending_requirements"):
        with st.container(border=True):
            views.requirements_section("Pending requirements", state["pending_requirements"], pending=True,
                                       details=state.get("unresolved_requirements", ()))
    if state.get("last_successful_search"):
        with st.container(border=True):
            views.requirements_section("Active requirements", state.get("requirements"))
        if state["last_successful_search"].get("candidates"):
            st.button("Review shortlist", on_click=go, args=("Shortlist",), icon=":material/arrow_forward:")
    elif not state.get("pending_requirements"):
        st.info("Your requirements and shortlist will appear after your first successful search.")


def _inspect(identifier):
    st.session_state["_itm_selected"] = identifier


def _select(label, rows, key, *, index=0):
    return st.selectbox(label, list(rows), index=index, format_func=lambda value: candidate_option(rows[value]),
                        key="_itm_" + key, persist_state="session")


def shortlist(state, groups):
    st.title("Shortlist")
    outcome(state)
    counts = shortlist_counts(state)
    if counts:
        for slot, (label, value) in zip(st.columns(len(counts), wrap=True), counts.items(), strict=True):
            slot.metric(label, value)
        st.caption("Assessed and group totals count the evaluated pool. Returned counts show how many candidates are available here.")
    rows = {row["candidate_id"]: row for group in groups.values() for row in group}
    if not rows:
        if not state.get("last_successful_search") and not state.get("pending_requirements"):
            st.info("Run a search to build a candidate shortlist.")
        st.button("Go to search", on_click=go, args=("Search",))
        return
    selected = st.session_state.get("_itm_selected")
    if selected in rows:
        st.button("Back to candidates", on_click=_inspect, args=(None,), icon=":material/arrow_back:")
        with st.container(border=True):
            views.candidate_detail(rows[selected])
        return
    if not groups["supported"] and groups["evidence_review"]:
        st.info("No candidates have supported mandatory evidence. The candidates below are available for evidence review.")
    available = [group for group, group_rows in groups.items() if group_rows]
    tabs = st.tabs([f"{GROUP_LABELS[group]} ({len(groups[group])})" for group in available])
    for tab, group in zip(tabs, available, strict=True):
        with tab:
            for row in groups[group]:
                with st.container(border=True, gap="xsmall"):
                    views.candidate_summary(row)
                    st.button("Inspect evidence", key=f"_itm_inspect_{row['candidate_id']}",
                              on_click=_inspect, args=(row["candidate_id"],))


def compare(state, rows):
    st.title("Compare")
    outcome(state)
    if len(rows) < 2:
        st.info("At least two returned candidates are needed for comparison. Run a search to populate the shortlist.")
        return
    st.caption("Compare two candidates from the current shortlist. Mandatory evidence groups take precedence in the displayed order.")
    slots = st.columns(2, gap="medium", wrap=True)
    with slots[0]:
        left = _select("First candidate", rows, "compare_first")
    with slots[1]:
        right = _select("Second candidate", rows, "compare_second", index=1)
    if left is None or right is None or left == right:
        st.info("Choose two distinct candidates.")
        return
    result = compare_candidates([left, right], state)
    if not result.get("success"):
        st.warning(markdown(result.get("message", "Comparison is unavailable.")))
        return
    st.subheader("Why this order")
    exact = result["explanation"]
    summary = readable_ranking_explanation(exact)
    st.text(summary, width="stretch")
    if summary != exact:
        with st.expander("Exact ranking details"):
            st.text(exact, width="stretch")
    stacked = st.toggle("Stack candidate details", key="_itm_compare_stack", persist_state="session")
    views.compare_components(rows[left], rows[right], stacked=stacked)
    panels = [st.container(border=True) for _ in range(2)] if stacked else st.columns(2, gap="medium", border=True, wrap=True)
    for panel, identifier in zip(panels, (left, right), strict=True):
        with panel:
            views.candidate_detail(rows[identifier], compact=True, show_components=False)


def interviews(state, rows):
    st.title("Interviews")
    outcome(state)
    if not rows:
        st.info("Run a search to select a candidate for interview preparation.")
        return
    st.caption("Generate questions from the current assessment, including gaps that need human review.")
    with st.form("_itm_interview_form"):
        identifier = _select("Interview candidate", rows, "interview_candidate")
        count = st.number_input("Requested question count", 1, MAX_INTERVIEW_QUESTIONS, value=5, step=1)
        topics = st.text_input("Focus topics (optional)", max_chars=QUERY_LIMIT, placeholder="Python and AWS")
        if st.form_submit_button("Generate questions", type="primary") and identifier in rows:
            st.session_state["_itm_interview_request"] = identifier, count, transcript_text(topics).strip() or None
    request = st.session_state.get("_itm_interview_request")
    if request and request[0] in rows:
        selected, count, topics = request
        requirements = Requirements.from_payload(state["requirements"])
        plan = build_interview(rows[selected], requirements, count=count, topics=topics)
        st.caption(f"Candidate · {markdown(candidate_option(rows[selected]))}")
        views.interview_plan(rows[selected], plan)


def assistant():
    st.title("Assistant")
    st.caption("Search or refine a job, compare returned candidates, explain a rank, or ask for interview questions.")
    prompt = st.chat_input("Ask about the synthetic shortlist", max_chars=QUERY_LIMIT)
    state = (run_turn(prompt, "Preparing the response…") if prompt is not None
             else st.session_state["agent_state"])
    outcome(state)
    if not state.get("messages"):
        st.info("Try “Python required,” “Compare the top two candidates,” or “Explain rank 1.”")
    for message in state.get("messages", ()):
        user_message = message.get("role") == "user"
        content = transcript_text(message.get("content"))
        with st.chat_message("user" if user_message else "assistant"):
            if not user_message and (len(content) > 750 or content.count("\n") >= 14):
                st.text(content.splitlines()[0][:160], width="stretch")
                with st.expander("Read full response"):
                    st.text(content, width="stretch")
            else:
                st.text(content, width="stretch")


def evaluation(state):
    st.title("Evaluation and methodology")
    st.caption("Published synthetic benchmark results. Live session activity appears separately below.")
    try:
        summary = get_evaluation_summary()
    except (OSError, ValueError, TypeError, KeyError):
        summary = None
        st.warning("Local benchmark evidence is unavailable. See the evaluation methodology in the repository.")
    if summary:
        st.subheader("Verification and performance")
        for slot, (label, value) in zip(st.columns(3, wrap=True), (
            ("Automated tests at M6 baseline", "387"),
            ("Warm identical-query reduction", f"{summary['warm_identical']:.1f}%"),
            ("Warm distinct-query reduction", f"{summary['warm_distinct']:.1f}%"),
        ), strict=True):
            slot.metric(label, value)
        st.caption("M5 measured warm median changes on one workstation using a fixed synthetic workload. Fresh-process improvement was not established.")
        st.subheader("Evidence and retrieval")
        for slot, (label, value) in zip(st.columns(2, wrap=True), (
            ("False mandatory support", summary["false_support"]), ("Supported-group contamination", summary["contamination"]),
        ), strict=True):
            slot.metric(label, value)
        for slot, (label, key) in zip(st.columns(2, wrap=True), (
            ("Historical combined Recall@10", "combined"), ("Historical supported Recall@10", "supported"),
        ), strict=True):
            slot.metric(label, f"{summary[key]:.2%}")
        st.caption(f"The original held-out conversation panel passed {summary['original']['numerator']}/{summary['original']['denominator']} tasks. "
                   f"The post-discovery correction replay passed {summary['post']['numerator']}/{summary['post']['denominator']}. "
                   f"M6 evaluated {summary['scenarios']} synthetic scenarios.")
        with st.expander("Benchmark provenance"):
            for label, key in (("M6 evaluated base", "revision"), ("Refinement source SHA-256", "source_sha"),
                               ("M5 base", "timing_revision"), ("Encoder", "model"),
                               ("Encoder revision", "model_revision"), ("Index generation", "generation")):
                st.caption(f"{label} · {markdown(summary[key])}")
    st.caption("These synthetic observations do not establish real-world hiring accuracy. Review the repository’s Evaluation methodology, "
               "Retrieval performance, and Engineering decisions documents for definitions, provenance, and limitations.")
    st.subheader("Current session")
    ranking = state.get("candidate_ranking", {})
    if not state.get("last_successful_search"):
        st.caption("No successful search is active.")
    if state.get("turn_outcome"):
        st.caption(f"Latest outcome · {markdown(state['turn_outcome'].replace('_', ' ').capitalize())}")
    if type(ranking.get("retrieved_chunks")) is int:
        st.caption(f"Discovery prefix · {ranking['retrieved_chunks']} retrieved chunks")
    if state.get("pending_requirements"):
        st.caption("A requirement proposal is pending clarification.")


def main():
    legacy = st.session_state.pop("chat_messages", None)
    if legacy is not None or "agent_state" not in st.session_state:
        st.session_state["agent_state"] = get_agent().initial_state()
    with st.sidebar:
        st.subheader("Intelligent Talent Matching")
        page = st.radio("Workspace", PAGES, key="_itm_page")
        st.divider()
        st.button("Reset workspace", on_click=reset, icon=":material/restart_alt:")
    st.caption("Synthetic-only demonstration")
    state = st.session_state["agent_state"]
    groups = candidate_groups(state)
    rows = {row["candidate_id"]: row for group in ("supported", "evidence_review") for row in groups[group]}
    if page == "Overview":
        overview()
    elif page == "Search":
        search()
    elif page == "Shortlist":
        shortlist(state, groups)
    elif page == "Compare":
        compare(state, rows)
    elif page == "Interviews":
        interviews(state, rows)
    elif page == "Assistant":
        assistant()
    else:
        evaluation(state)


if __name__ == "__main__":
    main()
