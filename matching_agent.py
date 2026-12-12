"""LangGraph-based conversational resume matching agent.

The agent reuses the deterministic RAG matcher in job_matcher.py and presents
resume evidence for human review.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

import fs_tools
from candidate_ranking import GROUPS
from conversation_requests import (
    ConversationRequest,
    Intent,
    SelectionError,
    parse_request,
    select_candidates,
)
from interview_questions import build_interview, format_interview
from job_matcher import (
    DEFAULT_TOP_K_CANDIDATES,
    match_job_description,
)
from privacy import bounded_excerpt, redact_text, source_reference
from ranking_explanations import (
    candidate_details,
    describe_rank,
    explain_order,
    ranking_changes,
    search_snapshot,
)
from requirements_model import Requirements, parse_requirements, refine_requirements
from resource_limits import (
    DEFAULT_LIMITS,
    QUERY_ERRORS,
    ResourceLimits,
    SafeArgumentParser,
    query_error,
)

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - optional convenience dependency
    pass

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:  # pragma: no cover - keeps deterministic tests runnable
    END = "__end__"
    START = "__start__"
    StateGraph = None
    LANGGRAPH_AVAILABLE = False


TurnOutcome = Literal["search_results", "search_empty", "clarification_required", "invalid_request",
                      "technical_failure", "completed"]


class AgentState(TypedDict, total=False):
    messages: list[dict[str, str]]
    raw_query: str
    job_description: str
    requirements: dict[str, Any]
    pending_requirements: dict[str, Any]
    requirements_for_clarification: list[str]
    unresolved_requirements: list[dict]
    candidate_ranking: dict[str, Any]
    candidate_shortlist: list[dict[str, Any]]
    previous_candidate_shortlist: list[dict[str, Any]]
    deep_analysis: list[dict[str, Any]]
    report: str
    human_feedback: str
    ranking_changes: list[str]
    last_successful_search: dict[str, Any]
    current_intent: Intent | None
    turn_outcome: TurnOutcome | None
    request: ConversationRequest
    comparison: dict[str, Any]
    interview_questions: list[str]
    interview_plan: dict[str, Any]
    ranking_explanation: str
    error: str | None


def extract_requirements(jd: str) -> dict[str, Any]:
    """Return a disclosure-safe requirements payload for the agent tool."""
    return parse_requirements(jd).redacted().to_payload()


def compare_candidates(candidate_ids: list[str], state: AgentState | None = None) -> dict[str, Any]:
    """Compare selected candidates from the current shortlist."""
    try:
        selected = select_candidates(_returned_candidates(state or {}), tuple(candidate_ids))
    except SelectionError as exc:
        return {"success": False, "message": str(exc)}
    return _compare_selected(selected)


def _compare_selected(selected: list[dict]) -> dict:
    comparison_rows = [_comparison_row(candidate) for candidate in selected]
    explanation = explain_order(selected) if len(selected) > 1 else "Only one candidate was selected."
    return {"success": True, "candidates": comparison_rows, "explanation": explanation}


def generate_interview_questions(
    candidate_id: str, state: AgentState | None = None
) -> list[str]:
    """Generate candidate-specific screening questions from actual evidence."""
    state = state or {}
    try:
        selected = select_candidates(_returned_candidates(state), (candidate_id,) if candidate_id else (),
                                     default_count=1)
    except SelectionError as exc:
        return [str(exc)]
    plan = build_interview(selected[0], _state_requirements(state))
    return [entry["text"] for entry in plan["questions"]]


AGENT_TOOLS = {
    **{name: getattr(fs_tools.ASSISTANT_FILES, name) for name in fs_tools.READ_TOOLS},
    "extract_requirements": extract_requirements,
    "compare_candidates": compare_candidates,
    "generate_interview_questions": generate_interview_questions,
}


def available_agent_tools() -> list[str]:
    """Return the filesystem, RAG, and agent tools explicitly available."""
    return sorted(AGENT_TOOLS)


def call_filesystem_tool(tool_name: str, **kwargs: Any) -> Any:
    """Dispatch to the recruiting assistant's read-only resume policy."""
    return fs_tools.ASSISTANT_FILES.dispatch(tool_name, kwargs)


class MatchingAgent:
    """Small conversational facade over a LangGraph state machine."""

    def __init__(self, *, limits: ResourceLimits = DEFAULT_LIMITS) -> None:
        self._limits = limits
        self.graph = _build_graph()

    def initial_state(self) -> AgentState:
        return {
            "messages": [],
            "job_description": "",
            "requirements": Requirements().to_payload(),
            "pending_requirements": {},
            "candidate_ranking": {},
            "candidate_shortlist": [],
            "previous_candidate_shortlist": [],
            "deep_analysis": [],
            "last_successful_search": {},
            **_turn_fields(),
        }

    def invoke(self, user_input: str, state: AgentState | None = None) -> AgentState:
        turn: AgentState = {**(state or self.initial_state()), **_turn_fields()}
        turn.pop("request", None)
        if error := query_error(user_input, self._limits):
            return _turn_failure(turn, QUERY_ERRORS[error], "invalid_request")
        turn["raw_query"] = user_input
        turn["human_feedback"] = user_input
        turn["messages"] = turn.get("messages", []) + [{"role": "user", "content": redact_text(user_input)}]
        try:
            response = _run_without_langgraph({**turn}) if self.graph is None else self.graph.invoke({**turn})
        except Exception:
            response = _turn_failure(turn, "The conversation could not be completed.", "technical_failure")
        response.pop("request", None)
        for field in ("raw_query", "human_feedback", "job_description", "report"):
            if field in response:
                response[field] = redact_text(response[field])
        response["messages"] = response.get("messages", []) + [
            {"role": "assistant", "content": response["report"]}]
        return response


def _turn_fields() -> AgentState:
    return {
        "raw_query": "", "human_feedback": "", "current_intent": None, "turn_outcome": None,
        "report": "", "error": None, "comparison": {}, "ranking_explanation": "",
        "interview_questions": [], "interview_plan": {}, "ranking_changes": [],
        "requirements_for_clarification": [], "unresolved_requirements": [],
    }


def _has_active_search(state: AgentState) -> bool:
    return bool(state.get("last_successful_search") or state.get("candidate_shortlist")
                or state.get("candidate_ranking", {}).get("status") in {"ranked", "empty"})


def _active_notice(state: AgentState) -> str:
    return "\nThe previous successful search results remain active." if _has_active_search(state) else ""


def _turn_failure(state: AgentState, message: str, outcome: TurnOutcome) -> AgentState:
    return {**state, "turn_outcome": outcome, "error": message, "report": message + _active_notice(state)}


def _selection_scope(state: AgentState) -> str:
    return ("\nThis uses the last successful search. The pending requirements still need clarification."
            if state.get("pending_requirements") else "")


def _build_graph():
    if not LANGGRAPH_AVAILABLE:
        return None

    graph = StateGraph(AgentState)
    graph.add_node("intent", _intent_node)
    graph.add_node("search_turn", _search_turn_node)
    graph.add_node("compare_candidates", _compare_node)
    graph.add_node("explain_ranking", _explain_ranking_node)
    graph.add_node("interview_questions", _interview_questions_node)
    graph.add_node("clarify_request", _clarify_request_node)
    graph.add_node("exit", _exit_node)

    graph.add_edge(START, "intent")
    graph.add_conditional_edges(
        "intent",
        _route_from_intent,
        {
            "search": "search_turn",
            "compare": "compare_candidates",
            "explain": "explain_ranking",
            "interview": "interview_questions",
            "clarify": "clarify_request",
            "end": "exit",
        },
    )
    graph.add_edge("search_turn", END)
    graph.add_edge("compare_candidates", END)
    graph.add_edge("explain_ranking", END)
    graph.add_edge("interview_questions", END)
    graph.add_edge("clarify_request", END)
    graph.add_edge("exit", END)
    return graph.compile()


def _run_without_langgraph(state: AgentState) -> AgentState:
    state = _intent_node(state)
    route = _route_from_intent(state)
    if route == "search":
        return _search_turn_node(state)
    if route == "compare":
        return _compare_node(state)
    if route == "explain":
        return _explain_ranking_node(state)
    if route == "interview":
        return _interview_questions_node(state)
    if route == "clarify":
        return _clarify_request_node(state)
    return _exit_node(state)


def _intent_node(state: AgentState) -> AgentState:
    request = parse_request(state.get("raw_query", ""))
    state["request"] = request
    state["current_intent"] = request.intent
    return state


def detect_intent(query: str) -> Intent:
    return parse_request(query).intent


def _route_from_intent(state: AgentState) -> str:
    if state["request"].issue:
        return "clarify"
    return {
        "SEARCH": "search",
        "REFINE_REQUIREMENTS": "search",
        "COMPARE": "compare",
        "EXPLAIN_RANKING": "explain",
        "INTERVIEW_QUESTIONS": "interview",
        "EXIT": "end",
    }[state.get("current_intent", "SEARCH")]


def _state_requirements(state: AgentState) -> Requirements:
    payload = state.get("requirements")
    if payload and "schema_version" in payload:
        return Requirements.from_payload(payload)
    # Sessions created before M3A retained the rendered search text.
    return parse_requirements(state.get("job_description", ""))


def _search_turn_node(state: AgentState) -> AgentState:
    """Stage the proposed search and commit only a complete, valid outcome."""
    try:
        return _stage_search(state)
    except Exception:
        return _turn_failure(state, "The search could not be completed.", "technical_failure")


def _stage_search(state: AgentState) -> AgentState:
    raw = state["raw_query"]
    refining = state["current_intent"] == "REFINE_REQUIREMENTS"
    if refining:
        pending = state.get("pending_requirements")
        current = Requirements.from_payload(pending) if pending else _state_requirements(state)
        requirements = (refine_requirements(current, raw) if current.items or current.original_text
                        else parse_requirements(raw, source="refinement"))
    else:
        requirements = parse_requirements(raw)
    query = (_requirements_to_query(requirements) or raw).strip()
    result = match_job_description(query, top_k_candidates=DEFAULT_TOP_K_CANDIDATES, retrieval_k=40,
                                   requirements=requirements)
    ranking = result.get("ranking", {})
    status = ranking.get("status")
    error = (result.get("error") or {}).get("code")
    # The matcher uses the same legacy error code for zero hits and unusable hits.
    empty = (error == "no_matching_candidates" and ranking.get("retrieved_chunks") == 0
             and status in {"empty", "clarification_required"})
    if (result.get("success") is not True or error) and not empty:
        if error in {"invalid_input", "empty_job_description", "resource_limit_exceeded"}:
            return _turn_failure(state, "The proposed search is invalid or exceeds the configured limits.", "invalid_request")
        message = {
            "missing_chroma_database": "The resume index is unavailable.",
            "retrieval_failure": "Resume evidence could not be retrieved.",
        }.get(error, "The search could not be completed.")
        return _turn_failure(state, message, "technical_failure")

    safe_requirements = requirements.redacted()
    labels = result.get("requirements_for_clarification", [])
    if status == "clarification_required" or labels:
        return _pending_search(state, safe_requirements, labels, result.get("unresolved_requirements", []))
    if status not in (None, "ranked", "empty"):
        return _turn_failure(state, "The search did not return a complete assessment.", "technical_failure")
    return _commit_search(state, safe_requirements, redact_text(query), ranking, result.get("top_matches", []))


def _pending_search(state: AgentState, requirements: Requirements, labels: list[str], unresolved: list[dict]) -> AgentState:
    payload = requirements.to_payload()
    labels = [bounded_excerpt(label, 160) for label in labels]
    details = [{
        **{key: bounded_excerpt(row[key], 400) for key in ("identifier", "label", "status", "wording", "explanation")
           if isinstance(row.get(key), str)},
        "interpretations": [bounded_excerpt(text, 240) for text in row.get("interpretations", ())],
    } for row in unresolved]
    preview = format_report({"requirements": payload, "requirements_for_clarification": labels,
                             "unresolved_requirements": details}) if labels else "Clarify the proposed requirements before scoring."
    heading = "Pending requirements. These criteria have no active assessment."
    return {**state, "pending_requirements": payload, "requirements_for_clarification": labels,
            "unresolved_requirements": details, "turn_outcome": "clarification_required",
            "report": heading + "\n" + preview + _active_notice(state)}


def _commit_search(state: AgentState, requirements: Requirements, query: str, ranking: dict, matches: list[dict]) -> AgentState:
    shortlist = [_enrich_candidate(row, index) for index, row in enumerate(matches, start=1)]
    next_state: AgentState = {
        **state, "job_description": query, "requirements": requirements.to_payload(), "pending_requirements": {},
        "candidate_ranking": ranking, "candidate_shortlist": shortlist,
        "previous_candidate_shortlist": state.get("candidate_shortlist", []),
        "deep_analysis": [_deep_analysis(row) for row in shortlist],
    }
    rows = _returned_candidates(next_state)
    status = ranking.get("status")
    if (status == "ranked" and (not rows or not shortlist)) or (status == "empty" and (rows or shortlist)):
        raise ValueError("Inconsistent search ranking and results.")
    snapshot = search_snapshot(rows, requirements)
    if (previous := state.get("last_successful_search")) and state["current_intent"] == "REFINE_REQUIREMENTS":
        next_state["ranking_changes"] = ranking_changes(previous, snapshot)
    next_state["last_successful_search"] = snapshot
    next_state["turn_outcome"] = "search_results" if rows else "search_empty"
    next_state["report"] = format_report(next_state)
    return next_state


def _returned_candidates(state: AgentState) -> list[dict[str, Any]]:
    groups = state.get("candidate_ranking", {}).get("groups")
    if groups is not None:
        return [_enrich_candidate(row, row["rank"]) for group in GROUPS for row in groups[group]]
    return state.get("candidate_shortlist", [])


def _compare_node(state: AgentState) -> AgentState:
    try:
        selected = _request_candidates(state, default_count=3)
        if len(selected) < 2:
            raise SelectionError("Choose at least two different candidates to compare.")
        state["comparison"] = _compare_selected(selected)
    except SelectionError as exc:
        return _turn_failure({**state, "comparison": {"success": False, "message": str(exc)}}, str(exc), "invalid_request")
    state["turn_outcome"] = "completed"
    state["report"] = format_comparison(state["comparison"]) + _selection_scope(state)
    return state


def _explain_ranking_node(state: AgentState) -> AgentState:
    try:
        selected = _request_candidates(state, default_count=2)
        if state["request"].comparative and len(selected) < 2:
            raise SelectionError("Choose two different candidates for a comparative ranking explanation.")
    except SelectionError as exc:
        return _turn_failure(state, str(exc), "invalid_request")
    state["ranking_explanation"] = _explain_selected(selected)
    state["turn_outcome"] = "completed"
    state["report"] = state["ranking_explanation"] + _selection_scope(state)
    return state


def _interview_questions_node(state: AgentState) -> AgentState:
    request = state["request"]
    try:
        selected = _request_candidates(state, default_count=1)
        if len(selected) != 1:
            raise SelectionError("Choose one candidate for the interview questions.")
    except SelectionError as exc:
        return _turn_failure(state, str(exc), "invalid_request")
    candidate = selected[0]
    plan = build_interview(candidate, _state_requirements(state), request.question_count, request.topics)
    state["interview_plan"] = plan
    state["interview_questions"] = [entry["text"] for entry in plan["questions"]]
    state["turn_outcome"] = "completed"
    state["report"] = format_interview(candidate, plan) + _selection_scope(state)
    return state


def _request_candidates(state: AgentState, *, default_count: int) -> list[dict]:
    request = state["request"]
    rows = _returned_candidates(state)
    if not rows and _has_active_search(state):
        raise SelectionError("The active search returned no candidates.")
    return select_candidates(rows, request.references, top_count=request.top_count,
                             default_count=default_count)


def _clarify_request_node(state: AgentState) -> AgentState:
    return _turn_failure(state, state["request"].issue or "Clarify your request.", "invalid_request")


def _exit_node(state: AgentState) -> AgentState:
    state["report"] = "Goodbye."
    state["turn_outcome"] = "completed"
    return state


def _enrich_candidate(candidate: dict[str, Any], rank: int) -> dict[str, Any]:
    enriched = {"rank": rank, **candidate}
    enriched["strengths"] = _strengths(enriched)
    enriched["gaps"] = _gaps(enriched)
    return enriched


def _deep_analysis(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate.get("candidate_id"),
        "group": candidate.get("group"),
        "candidate_name": candidate.get("candidate_name"),
        "strengths": candidate.get("strengths", []),
        "gaps": candidate.get("gaps", []),
        "matched_must_haves": candidate.get("matched_must_haves", []),
        "missing_must_haves": candidate.get("missing_must_haves", []),
        "matched_nice_to_haves": candidate.get("matched_nice_to_haves", []),
        "experience_summary": _experience_summary(candidate),
        "resume_path": candidate.get("resume_path"),
        "relevant_evidence": candidate.get("relevant_excerpts", []),
        "evidence_review": candidate.get("evidence_review"),
    }


def format_report(state: AgentState) -> str:
    requirements = _state_requirements(state)
    candidates = state.get("candidate_shortlist", [])
    lines = ["Requirements"]
    lines.append(f"- Role: {requirements.role or 'Unspecified'}")
    lines.append(
        "- Must-have skills: "
        + (_join(requirements.mandatory_skills) or "None detected")
    )
    lines.append(
        "- Nice-to-have skills: "
        + (_join(requirements.optional_skills) or "None detected")
    )
    minimum = requirements.overall_minimum
    lines.append(f"- Minimum experience: {minimum.duration_text}" if minimum else "- Minimum experience: Not specified")
    if non_required := requirements.not_required_skills:
        lines.append("- Explicitly not required: " + _join(non_required))
    if pending := state.get("requirements_for_clarification"):
        lines.append("- Clarify before applying: " + _join(pending))
        explanations = dict.fromkeys(
            f"{row['wording']} — {row['explanation']} " + " / ".join(row.get("interpretations", ()))
            for row in state.get("unresolved_requirements", []) if row.get("wording") and row.get("explanation")
        )
        lines.extend(f"  {message.rstrip()}" for message in explanations)
    if requirements.skill_experience:
        durations = [f"{item.skill}: {item.duration_text}" for item in requirements.skill_experience]
        lines.append("- Skill-specific experience for evidence review: " + _join(durations))

    changes = state.get("ranking_changes", [])
    if changes:
        lines.extend(["", "Ranking changes"])
        lines.extend(f"- {change}" for change in changes[:5])
        if len(changes) > 5:
            lines.append(f"- {len(changes) - 5} more changes in the returned results.")

    if not candidates:
        if not state.get("requirements_for_clarification"):
            lines.extend(["", "No candidates were returned for this search."])
        return "\n".join(lines)

    ranking = state.get("candidate_ranking", {})
    if ranking.get("groups") is not None:
        lines.extend(["", f"Assessed {ranking['assessed_candidates']} candidates from {ranking['retrieved_chunks']} retrieved chunks.",
                      ranking["coverage"]])
        labels = {"supported": "Mandatory requirements supported", "evidence_review": "Mandatory evidence review",
                  "clarification": "Evidence pending request clarification"}
        for group in GROUPS:
            counts = ranking["counts"][group]
            if counts["total"]:
                lines.extend(["", f"{labels[group]} ({counts['returned']} of {counts['total']} shown)"])
                lines.extend(_candidate_report_lines(ranking["groups"][group]))
    else:
        lines.extend(["", "Top candidates"])
        lines.extend(_candidate_report_lines(candidates))
    lines.append("Final hiring decisions require a human reviewer.")
    return "\n".join(lines)


def _candidate_report_lines(candidates: list[dict[str, Any]]) -> list[str]:
    lines = []
    for candidate in candidates:
        lines.append(
            f"{candidate['rank']}. {candidate['candidate_name']} - "
            f"{_score_text(candidate['match_score'])} - {candidate['evidence_review']['status']}"
        )
        lines.append(
            f"   Must: {_join(candidate.get('matched_must_haves', [])) or 'none'}; "
            f"Missing: {_join(candidate.get('missing_must_haves', [])) or 'none'}; "
            f"Nice: {_join(candidate.get('matched_nice_to_haves', [])) or 'none'}"
        )
        lines.append(f"   Experience: {_experience_summary(candidate)}")
        lines.append(f"   Source: {candidate['resume_path']}")
        lines.append(f"   Why: {candidate.get('reasoning', '')}")
        suggestions = _screening_suggestions(candidate)
        if suggestions:
            lines.append("   Screening: " + " ".join(suggestions))
    return lines


def format_comparison(comparison: dict[str, Any]) -> str:
    if not comparison.get("success"):
        return comparison.get("message", "Unable to compare candidates.")
    lines = ["Candidate comparison"]
    for row in comparison.get("candidates", []):
        lines.append(
            f"- {row['candidate_name']}: rank #{row['rank']}, {_score_text(row['score'])}"
        )
        lines.append(f"  Source: {row['resume_path']}")
        lines.extend(f"  {detail}" for detail in row.get("assessment_details", ()))
    lines.append("")
    lines.append(comparison.get("explanation", ""))
    return "\n".join(lines)


def explain_ranking(names: list[str], state: AgentState) -> str:
    try:
        return _explain_selected(select_candidates(_returned_candidates(state), tuple(names)))
    except SelectionError as exc:
        return str(exc)


def _explain_selected(selected: list[dict]) -> str:
    if len(selected) == 1:
        return describe_rank(selected[0])
    if len(selected) < 2:
        return "Choose two different candidates for a comparative ranking explanation."
    return explain_order(selected) + "\n\n" + "\n\n".join(describe_rank(row) for row in selected)


def _comparison_row(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate.get("candidate_id"),
        "group": candidate.get("group"),
        "candidate_name": candidate.get("candidate_name"),
        "resume_path": source_reference(candidate.get("resume_path") or ""),
        "evidence_review": candidate.get("evidence_review"),
        "rank": candidate.get("rank"),
        "score": candidate.get("match_score"),
        "experience": _experience_summary(candidate),
        "matched_skills": candidate.get("matched_skills", []),
        "missing_requirements": candidate.get("missing_must_haves", []),
        "eligibility": candidate.get("eligible", False),
        "strengths": candidate.get("strengths", []),
        "gaps": candidate.get("gaps", []),
        "assessment_details": candidate_details(candidate),
    }


def _requirements_to_query(requirements: Requirements) -> str:
    parts = []
    if requirements.role:
        parts.append(requirements.role)
    minimum = requirements.overall_minimum
    if minimum and minimum.minimum_months:
        parts.append(f"{minimum.duration_text} experience")
    if requirements.mandatory_skills:
        parts.append("required " + ", ".join(requirements.mandatory_skills))
    if requirements.optional_skills:
        parts.append("preferred " + ", ".join(requirements.optional_skills))
    groups = dict.fromkeys(item.original_text for item in requirements.items if item.alternative_priority)
    parts.extend(groups)
    parts.extend(item.original_text for item in requirements.active_items if item.subject)
    return ". ".join(parts) or ""


def _strengths(candidate: dict[str, Any]) -> list[str]:
    strengths = []
    if candidate.get("matched_must_haves"):
        strengths.append("Must-have evidence: " + _join(candidate["matched_must_haves"]))
    if candidate.get("matched_nice_to_haves"):
        strengths.append("Nice-to-have evidence: " + _join(candidate["matched_nice_to_haves"]))
    if candidate.get("eligible"):
        strengths.append("Mandatory requirements supported by available evidence")
    return strengths


def _gaps(candidate: dict[str, Any]) -> list[str]:
    review = candidate["evidence_review"]
    gaps = review["missing_evidence"] + review["recorded_failures"] + review["requires_verification"]
    if candidate.get("missing_nice_to_haves"):
        gaps.append("Missing nice-to-have evidence: " + _join(candidate["missing_nice_to_haves"]))
    return gaps


def _score_text(score: float | None) -> str:
    return "Score unavailable" if score is None else f"{score:.1f}/100 evidence score"


def _experience_summary(candidate: dict[str, Any]) -> str:
    years = candidate.get("experience_years")
    return f"{years:g} years in cited evidence" if years is not None else "Experience duration requires human verification"


def _screening_suggestions(candidate: dict[str, Any]) -> list[str]:
    suggestions = []
    for skill in candidate.get("missing_must_haves", [])[:2]:
        suggestions.append(f"Verify {skill} depth during screening.")
    if not candidate.get("experience_years"):
        suggestions.append("Confirm exact professional experience duration.")
    return suggestions


def _join(values: list[Any]) -> str:
    return ", ".join(str(value) for value in values if value)


def run_cli() -> None:
    print("AI Resume Matching Agent")
    print("Type 'exit' to quit.")
    print()
    agent = MatchingAgent()
    state = agent.initial_state()
    while True:
        user_input = input("You > ")
        state = agent.invoke(user_input, state)
        print()
        print("Agent >")
        print(state.get("report", ""))
        print()
        if state.get("current_intent") == "EXIT":
            break


def main() -> None:
    parser = SafeArgumentParser(description="Conversational resume matching agent.")
    parser.add_argument("query", nargs="*", help="Optional one-shot query.")
    args = parser.parse_args()
    if args.query:
        agent = MatchingAgent()
        state = agent.invoke(" ".join(args.query), agent.initial_state())
        print(state.get("report", ""))
        return
    run_cli()


if __name__ == "__main__":
    main()
