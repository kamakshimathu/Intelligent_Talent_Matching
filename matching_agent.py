"""LangGraph-based conversational resume matching agent.

The agent reuses the deterministic RAG matcher in job_matcher.py and presents
resume evidence for human review.
"""

from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

import fs_tools
from candidate_ranking import GROUPS
from job_matcher import (
    DEFAULT_TOP_K_CANDIDATES,
    match_job_description,
)
from privacy import redact_text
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


Intent = Literal[
    "SEARCH",
    "REFINE_REQUIREMENTS",
    "COMPARE",
    "EXPLAIN_RANKING",
    "INTERVIEW_QUESTIONS",
    "EXIT",
]


class AgentState(TypedDict, total=False):
    messages: list[dict[str, str]]
    raw_query: str
    job_description: str
    requirements: dict[str, Any]
    requirements_for_clarification: list[str]
    unresolved_requirements: list[dict]
    candidate_ranking: dict[str, Any]
    candidate_shortlist: list[dict[str, Any]]
    previous_candidate_shortlist: list[dict[str, Any]]
    deep_analysis: list[dict[str, Any]]
    report: str
    human_feedback: str
    ranking_changes: list[str]
    current_intent: Intent
    comparison: dict[str, Any]
    interview_questions: list[str]
    ranking_explanation: str
    error: str | None


def extract_requirements(jd: str) -> dict[str, Any]:
    """Return a disclosure-safe requirements payload for the agent tool."""
    return parse_requirements(jd).redacted().to_payload()


def compare_candidates(candidate_ids: list[str], state: AgentState | None = None) -> dict[str, Any]:
    """Compare selected candidates from the current shortlist."""
    shortlist = _returned_candidates(state or {})
    if not shortlist:
        return {"success": False, "message": "Run a search before comparing candidates."}

    selected = _resolve_candidates(candidate_ids, shortlist)
    if not selected:
        return {
            "success": False,
            "message": "No requested candidates were found in the current shortlist.",
        }

    comparison_rows = [_comparison_row(candidate) for candidate in selected]
    explanation = _compare_explanation(selected)
    return {"success": True, "candidates": comparison_rows, "explanation": explanation}


def generate_interview_questions(
    candidate_id: str, state: AgentState | None = None
) -> list[str]:
    """Generate candidate-specific screening questions from actual evidence."""
    shortlist = _returned_candidates(state or {})
    candidate = _resolve_candidate(candidate_id, shortlist)
    if not candidate:
        return ["Run a search first, or choose a candidate from the current shortlist."]

    questions = []
    for skill in candidate.get("matched_must_haves", [])[:3]:
        questions.append(
            f"Describe a recent project where you used {skill}. What was your specific contribution?"
        )
    for skill in candidate.get("missing_must_haves", [])[:3]:
        questions.append(
            f"The resume has limited evidence for {skill}. What hands-on experience do you have with it?"
        )
    if candidate.get("experience_years"):
        questions.append(
            "Walk through the dates and responsibilities of the roles cited as experience."
        )
    for skill in candidate.get("matched_nice_to_haves", [])[:2]:
        questions.append(
            f"How have you applied {skill}, and what tradeoffs did you handle?"
        )

    fallback_questions = [
        "Which resume project best demonstrates your fit for this role, and what measurable outcome did you deliver?",
        "Describe a technical decision from your recent work that you would make differently now.",
        "What part of the role requirements would require the most ramp-up for you?",
        "How do you validate quality when shipping changes in a production system?",
        "Tell me about a cross-functional collaboration where you clarified ambiguous requirements.",
    ]
    for question in fallback_questions:
        if len(questions) >= 5:
            break
        if question not in questions:
            questions.append(question)
    return questions[:7]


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
            "raw_query": "",
            "job_description": "",
            "requirements": Requirements().to_payload(),
            "requirements_for_clarification": [],
            "unresolved_requirements": [],
            "candidate_ranking": {},
            "candidate_shortlist": [],
            "previous_candidate_shortlist": [],
            "deep_analysis": [],
            "report": "",
            "human_feedback": "",
            "ranking_changes": [],
            "current_intent": "SEARCH",
            "error": None,
        }

    def invoke(self, user_input: str, state: AgentState | None = None) -> AgentState:
        state = state or self.initial_state()
        state = {**state}
        if error := query_error(user_input, self._limits):
            message = QUERY_ERRORS[error]
            return {**state, "error": message, "report": message}
        state["raw_query"] = user_input
        state["human_feedback"] = user_input
        state["messages"] = state.get("messages", []) + [
            {"role": "user", "content": redact_text(user_input)}
        ]
        if self.graph is None:
            state = _run_without_langgraph(state)
        else:
            state = self.graph.invoke(state)
        for field in ("raw_query", "human_feedback", "job_description", "report"):
            if field in state:
                state[field] = redact_text(state[field])
        state["requirements"] = _state_requirements(state).redacted().to_payload()
        state["messages"] = state.get("messages", []) + [
            {"role": "assistant", "content": state.get("report", "")}
        ]
        return state


def _build_graph():
    if not LANGGRAPH_AVAILABLE:
        return None

    graph = StateGraph(AgentState)
    graph.add_node("intent", _intent_node)
    graph.add_node("parse_jd", _parse_jd_node)
    graph.add_node("extract_requirements", _extract_requirements_node)
    graph.add_node("search_resumes", _search_resumes_node)
    graph.add_node("deep_analysis", _deep_analysis_node)
    graph.add_node("generate_report", _generate_report_node)
    graph.add_node("human_feedback", _human_feedback_node)
    graph.add_node("compare_candidates", _compare_node)
    graph.add_node("explain_ranking", _explain_ranking_node)
    graph.add_node("interview_questions", _interview_questions_node)
    graph.add_node("exit", _exit_node)

    graph.add_edge(START, "intent")
    graph.add_conditional_edges(
        "intent",
        _route_from_intent,
        {
            "search": "parse_jd",
            "refine": "extract_requirements",
            "compare": "compare_candidates",
            "explain": "explain_ranking",
            "interview": "interview_questions",
            "end": "exit",
        },
    )
    graph.add_edge("parse_jd", "extract_requirements")
    graph.add_edge("extract_requirements", "search_resumes")
    graph.add_edge("search_resumes", "deep_analysis")
    graph.add_edge("deep_analysis", "generate_report")
    graph.add_edge("generate_report", "human_feedback")
    graph.add_conditional_edges(
        "human_feedback",
        lambda state: "end" if state.get("current_intent") == "EXIT" else "end",
        {"end": END},
    )
    graph.add_edge("compare_candidates", END)
    graph.add_edge("explain_ranking", END)
    graph.add_edge("interview_questions", END)
    graph.add_edge("exit", END)
    return graph.compile()


def _run_without_langgraph(state: AgentState) -> AgentState:
    state = _intent_node(state)
    route = _route_from_intent(state)
    if route in {"search", "refine"}:
        if route == "search":
            state = _parse_jd_node(state)
        state = _extract_requirements_node(state)
        state = _search_resumes_node(state)
        state = _deep_analysis_node(state)
        state = _generate_report_node(state)
        return _human_feedback_node(state)
    if route == "compare":
        return _compare_node(state)
    if route == "explain":
        return _explain_ranking_node(state)
    if route == "interview":
        return _interview_questions_node(state)
    state["report"] = "Goodbye."
    return state


def _intent_node(state: AgentState) -> AgentState:
    query = state.get("raw_query", "")
    state["current_intent"] = detect_intent(query)
    return state


def detect_intent(query: str) -> Intent:
    text = (query or "").strip().lower()
    if text in {"exit", "quit", "done", "accept"}:
        return "EXIT"
    if re.search(r"\b(compare|side by side)\b", text):
        return "COMPARE"
    if re.search(r"\b(interview|screening question|questions)\b", text):
        return "INTERVIEW_QUESTIONS"
    if re.search(r"\bwhy\b.*\brank(?:ed)?\b|\brank higher\b", text):
        return "EXPLAIN_RANKING"
    if re.search(
        r"\b(mandatory|required|must have|optional|nice to have|preferred|actually|make|should be)\b",
        text,
    ) and not re.search(r"\b(find|search|candidates|looking for)\b", text):
        return "REFINE_REQUIREMENTS"
    return "SEARCH"


def _route_from_intent(state: AgentState) -> str:
    return {
        "SEARCH": "search",
        "REFINE_REQUIREMENTS": "refine",
        "COMPARE": "compare",
        "EXPLAIN_RANKING": "explain",
        "INTERVIEW_QUESTIONS": "interview",
        "EXIT": "end",
    }[state.get("current_intent", "SEARCH")]


def _parse_jd_node(state: AgentState) -> AgentState:
    state["job_description"] = state.get("raw_query", "")
    return state


def _state_requirements(state: AgentState) -> Requirements:
    payload = state.get("requirements")
    if payload and "schema_version" in payload:
        return Requirements.from_payload(payload)
    # Sessions created before M3A retained the rendered search text.
    return parse_requirements(state.get("job_description", ""))


def _extract_requirements_node(state: AgentState) -> AgentState:
    intent = state.get("current_intent", "SEARCH")
    query = state.get("raw_query", "")
    if intent == "REFINE_REQUIREMENTS":
        current = _state_requirements(state)
        requirements = refine_requirements(current, query) if current.original_text else parse_requirements(
            query, source="refinement"
        )
    else:
        requirements = parse_requirements(state.get("job_description", query))
    state["requirements"] = requirements.to_payload()
    state["job_description"] = _requirements_to_query(requirements)
    if not state["job_description"]:
        state["job_description"] = query
    return state


def _search_resumes_node(state: AgentState) -> AgentState:
    query = state.get("job_description", "").strip()
    state["previous_candidate_shortlist"] = state.get("candidate_shortlist", [])
    state["requirements_for_clarification"] = []
    state["unresolved_requirements"] = []
    state["candidate_ranking"] = {}
    state["ranking_changes"] = []
    if not query:
        state["error"] = "Enter a job description or refinement before searching."
        state["candidate_shortlist"] = []
        return state

    requirements = _state_requirements(state)
    result = match_job_description(
        query,
        top_k_candidates=DEFAULT_TOP_K_CANDIDATES,
        retrieval_k=40,
        requirements=requirements,
    )
    state["candidate_ranking"] = result.get("ranking", {})
    state["requirements_for_clarification"] = result.get("requirements_for_clarification", [])
    state["unresolved_requirements"] = result.get("unresolved_requirements", [])
    if not result.get("success"):
        state["error"] = result.get("message") or "Resume search failed."
        state["candidate_shortlist"] = []
        return state

    state["candidate_shortlist"] = [
        _enrich_candidate(candidate, index)
        for index, candidate in enumerate(result.get("top_matches", []), start=1)
    ]
    state["ranking_changes"] = _ranking_changes(state["previous_candidate_shortlist"], state["candidate_shortlist"])
    state["error"] = None
    return state


def _returned_candidates(state: AgentState) -> list[dict[str, Any]]:
    groups = state.get("candidate_ranking", {}).get("groups")
    if groups is not None:
        return [_enrich_candidate(row, row["rank"]) for group in GROUPS for row in groups[group]]
    return state.get("candidate_shortlist", [])


def _deep_analysis_node(state: AgentState) -> AgentState:
    state["deep_analysis"] = [
        _deep_analysis(candidate) for candidate in state.get("candidate_shortlist", [])
    ]
    return state


def _generate_report_node(state: AgentState) -> AgentState:
    if state.get("error"):
        state["report"] = state["error"] or "Unable to complete the request."
        return state
    state["report"] = format_report(state)
    return state


def _human_feedback_node(state: AgentState) -> AgentState:
    return state


def _compare_node(state: AgentState) -> AgentState:
    ids = _candidate_ids_from_query(state.get("raw_query", ""), state)
    state["comparison"] = compare_candidates(ids, state)
    state["report"] = format_comparison(state["comparison"])
    return state


def _explain_ranking_node(state: AgentState) -> AgentState:
    names = _names_from_ranking_query(state.get("raw_query", ""))
    state["ranking_explanation"] = explain_ranking(names, state)
    state["report"] = state["ranking_explanation"]
    return state


def _interview_questions_node(state: AgentState) -> AgentState:
    candidate_id = _candidate_id_for_questions(state.get("raw_query", ""), state)
    questions = generate_interview_questions(candidate_id, state)
    state["interview_questions"] = questions
    state["report"] = "Interview questions\n" + "\n".join(
        f"{index}. {question}" for index, question in enumerate(questions, start=1)
    )
    return state


def _exit_node(state: AgentState) -> AgentState:
    state["report"] = "Goodbye."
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

    if not candidates:
        if not state.get("requirements_for_clarification"):
            lines.extend(["", "No candidates matched the current search."])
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
        lines.append(f"  Evidence: {row['evidence_review']['status']} | Source: {row['resume_path']}")
        lines.append(f"  Strengths: {_join(row['strengths']) or 'none'}")
        lines.append(f"  Gaps: {_join(row['gaps']) or 'none'}")
    lines.append("")
    lines.append(comparison.get("explanation", ""))
    return "\n".join(lines)


def explain_ranking(names: list[str], state: AgentState) -> str:
    shortlist = _returned_candidates(state)
    if len(shortlist) < 2:
        return "Run a search first so I have candidates to explain."
    selected = _resolve_candidates(names, shortlist) if names else shortlist[:2]
    if len(selected) < 2:
        return "I could not find both candidates in the current shortlist."
    first, second = sorted(selected[:2], key=lambda item: item["rank"])
    parts = [
        f"{first['candidate_name']} ranks higher than {second['candidate_name']} because:"
    ]
    if first.get("eligible") != second.get("eligible"):
        parts.append(
            f"- Requirement checks differ: {first['candidate_name']} "
            f"{'passed' if first.get('eligible') else 'was flagged for review'}, while "
            f"{second['candidate_name']} {'passed' if second.get('eligible') else 'was flagged for review'}."
        )
    if first.get("match_score") != second.get("match_score"):
        parts.append(
            f"- Score: {first['candidate_name']} has {_score_text(first['match_score'])}, "
            f"and {second['candidate_name']} has {_score_text(second['match_score'])}."
        )
    elif first.get("group") and first.get("group") == second.get("group"):
        parts.append("- Stable candidate identifiers break score ties within this group.")
    if second.get("missing_must_haves"):
        parts.append(
            f"- {second['candidate_name']}'s resume is missing evidence for "
            f"{_join(second.get('missing_must_haves', []))}."
        )
    parts.append(f"- Evidence for {first['candidate_name']}: {first.get('reasoning', '')}")
    parts.append(f"- Evidence for {second['candidate_name']}: {second.get('reasoning', '')}")
    return "\n".join(parts)


def _comparison_row(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "candidate_id": candidate.get("candidate_id"),
        "group": candidate.get("group"),
        "candidate_name": candidate.get("candidate_name"),
        "resume_path": candidate.get("resume_path"),
        "evidence_review": candidate.get("evidence_review"),
        "rank": candidate.get("rank"),
        "score": candidate.get("match_score"),
        "experience": _experience_summary(candidate),
        "matched_skills": candidate.get("matched_skills", []),
        "missing_requirements": candidate.get("missing_must_haves", []),
        "eligibility": candidate.get("eligible", False),
        "strengths": candidate.get("strengths", []),
        "gaps": candidate.get("gaps", []),
    }


def _compare_explanation(candidates: list[dict[str, Any]]) -> str:
    ordered = sorted(candidates, key=lambda item: item.get("rank", 999))
    if len(ordered) < 2:
        return "Only one candidate was selected."
    first, second = ordered[0], ordered[1]
    return (
        f"{first['candidate_name']} ranks ahead of {second['candidate_name']} due to "
        f"rank #{first['rank']} vs #{second['rank']}, {_score_text(first['match_score'])} vs "
        f"{_score_text(second['match_score'])}."
    )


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


def _resolve_candidates(ids: list[str], shortlist: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not ids:
        return shortlist[:2]
    selected = []
    for candidate_id in ids:
        candidate = _resolve_candidate(candidate_id, shortlist)
        if candidate and candidate not in selected:
            selected.append(candidate)
    return selected


def _resolve_candidate(candidate_id: str, shortlist: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not shortlist:
        return None
    text = (candidate_id or "").strip().lower()
    if text in {"", "top", "top candidate", "first"}:
        return shortlist[0]
    for candidate in shortlist:
        if text == candidate.get("candidate_id"):
            return candidate
    rank_match = re.search(r"\b(?:#|rank\s*)?(\d+)\b", text)
    if rank_match:
        index = _bounded_count(rank_match.group(1), len(shortlist) + 1) - 1
        if 0 <= index < len(shortlist):
            return shortlist[index]
    matches = [candidate for candidate in shortlist
               if text in candidate.get("candidate_name", "").lower() or text in candidate.get("resume_path", "").lower()]
    return matches[0] if len(matches) == 1 else None


def _bounded_count(digits: str, cap: int) -> int:
    value = 0
    for digit in digits:
        value = value * 10 + int(digit)
        if value >= cap:
            return cap
    return value


def _candidate_ids_from_query(query: str, state: AgentState) -> list[str]:
    match = re.search(r"\btop\s+(\d+)\b", query or "", re.IGNORECASE)
    if match:
        count = _bounded_count(match.group(1), len(state.get("candidate_shortlist", [])))
        return [str(index) for index in range(1, count + 1)]
    names = _names_from_ranking_query(query)
    return names or [str(index) for index in range(1, min(3, len(state.get("candidate_shortlist", []))) + 1)]


def _candidate_id_for_questions(query: str, state: AgentState) -> str:
    if re.search(r"\btop\b|\bfirst\b", query or "", re.IGNORECASE):
        return "top"
    names = _names_from_ranking_query(query)
    return names[0] if names else "top"


def _names_from_ranking_query(query: str) -> list[str]:
    ranking_match = re.search(
        r"why\s+did\s+(.+?)\s+rank(?:ed)?\s+higher\s+than\s+(.+?)\??$",
        query or "",
        flags=re.IGNORECASE,
    )
    if ranking_match:
        return [
            ranking_match.group(1).strip(" ?.,"),
            ranking_match.group(2).strip(" ?.,"),
        ]
    clean = re.sub(r"\bwhy\b|\bdid\b|\brank(?:ed)?\b|\bhigher\b|\bthan\b|\bcompare\b", " ", query or "", flags=re.IGNORECASE)
    candidates = [part.strip(" ?.,") for part in re.split(r"\band\b|,| vs | versus ", clean, flags=re.IGNORECASE)]
    return [candidate for candidate in candidates if len(candidate.split()) >= 2]


def _ranking_changes(previous: list[dict[str, Any]], current: list[dict[str, Any]]) -> list[str]:
    if not previous:
        return []
    old_ranks = {candidate["candidate_id"]: candidate.get("rank", index)
                 for index, candidate in enumerate(previous, start=1) if candidate.get("candidate_id")}
    changes = []
    for candidate in current:
        name = candidate["candidate_name"]
        identifier = candidate.get("candidate_id")
        if identifier not in old_ranks:
            continue
        old_rank = old_ranks[identifier]
        new_rank = candidate["rank"]
        if old_rank == new_rank:
            continue
        direction = "moved up" if new_rank < old_rank else "moved down"
        reason = _movement_reason(candidate)
        changes.append(f"{name} {direction} from #{old_rank} to #{new_rank} because {reason}.")
    return changes


def _movement_reason(candidate: dict[str, Any]) -> str:
    if candidate.get("missing_must_haves"):
        return "missing must-have evidence for " + _join(candidate["missing_must_haves"])
    if candidate.get("matched_must_haves"):
        return "the updated must-have evidence includes " + _join(candidate["matched_must_haves"])
    return "the deterministic score and eligibility changed relative to the updated requirements"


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
