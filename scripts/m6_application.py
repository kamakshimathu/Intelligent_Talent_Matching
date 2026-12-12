"""Collect evaluations at production matcher and agent boundaries."""

from contextlib import ExitStack
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import job_matcher
import matching_agent
from requirements_model import Requirements
from scripts.evaluate_m3 import digest
from skill_mentions import normalized_skill
from vector_store import IndexUnavailableError


def _chunk(document_id, source, name, passage, ordinal, rank):
    return {"text": passage["text"], "relevance": 1 / rank, "metadata": {
        "document_id": document_id, "chunk_id": passage["id"], "candidate_name": name,
        "resume_path": source, "section": passage["section"], "chunk_index": ordinal,
        "experience_years": 0, "skills": "",
    }}


def fixture_rows(case, fixtures):
    """Materialize private temporary copies, then prepare the explicit ranked stream."""
    is_conversation = case["layer"] == "conversation"
    docs = case["fixture_documents"] if is_conversation else case["documents"]
    positions = {}
    with TemporaryDirectory(prefix="itm-m6-fixture-") as directory:
        for document_id in docs:
            doc = fixtures["documents"][document_id]
            path = Path(directory) / doc["source"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("\n\n".join(p["text"] for p in doc["passages"]), encoding="utf-8")
            for ordinal, (passage, text) in enumerate(zip(doc["passages"],
                    path.read_text(encoding="utf-8").split("\n\n"), strict=True)):
                rank = len(positions) + 1 if is_conversation else case["placements"][passage["id"]]["rank"]
                positions[rank] = _chunk(document_id, doc["source"], doc["candidate_name"],
                                         {**passage, "text": text}, ordinal, rank)
    filler_source = f"m6/padding/{case['id']}.txt"
    filler_doc = digest(filler_source)
    fillers = []
    for rank in range(1, max(positions, default=0)):
        if rank not in positions:
            identifier = digest(f"{filler_doc}:{rank}")
            fillers.append(identifier)
            positions[rank] = _chunk(filler_doc, filler_source, "Synthetic Unrelated Padding", {
                "id": identifier, "section": "experience", "text": f"Catalogued hand-drawn maps, batch {rank}."
            }, rank, rank)
    return [positions[rank] for rank in sorted(positions)], {filler_doc: fillers} if fillers else {}


def _sources(evidence):
    for row in evidence.requirements:
        for item in row.observations:
            yield row.requirement_id, item, item.source
        for item in row.duration.observations:
            yield row.requirement_id, item, item.source
            if item.skill_source:
                yield row.requirement_id, item, item.skill_source
    for item in evidence.overall_experience.observations:
        yield "overall_experience", item, item.source


def _attribution(items):
    kinds = set()
    for item in items:
        if item.category in {"third_party", "indirect", "team", "organization"}:
            kinds.add("third_party")
        elif item.category == "education_or_training":
            kinds.add("training")
        elif getattr(item, "strength", None) == "direct" and item.status == "supported":
            kinds.add("direct")
    if len(kinds) > 1:
        return "mixed"
    return next(iter(kinds), None)


def _assessment(row, group):
    sources = list(_sources(row.evidence))
    criteria = {}
    for item in (*row.assessment.mandatory, *row.assessment.optional):
        relevant = [(observation, source) for key, observation, source in sources if key in item.criterion.evidence_ids]
        criteria[item.criterion.identifier] = {
            "priority": item.criterion.priority, "status": item.status, "scope": item.criterion.scope,
            "minimum_months": item.criterion.minimum_months, "supported_months": item.supported_months,
            "duration_basis": item.duration_basis, "attribution": _attribution([observation for observation, _ in relevant]),
            "citations": sorted({source.chunk_id for _, source in relevant if source.chunk_id}),
        }
    return {"group": group, "score": row.assessment.score, "semantic": row.assessment.component_scores["semantic"],
            "criteria": criteria,
            "sources": [{"criterion_id": key, "document_id": source.document_id, "passage_id": source.chunk_id,
                         "category": item.category, "span": list(source.span)} for key, item, source in sources]}


def observe_match(query, *, rows=None, reference_date=None, match_options=None):
    """Observe one match. With fixture rows, replace only the I/O retrieval boundary."""
    ranked, assessed, initial, supplemental = [], {}, {}, {}
    rank, assess, retrieve = job_matcher.rank_candidates, job_matcher.assess_candidate_evidence, job_matcher._retrieve_chunks
    retrieval_ms = []

    def record_retrieval(store, text, limit):
        start = perf_counter()
        retrieved = retrieve(store, text, limit) if rows is None else rows[:limit]
        retrieval_ms.append((perf_counter() - start) * 1000)
        ranked.extend(retrieved)
        return retrieved

    def record_assessment(chunks, requirements, **kwargs):
        doc = chunks[0]["metadata"].get("document_id")
        ids = [row["metadata"].get("chunk_id") for row in chunks]
        if doc in initial:
            supplemental[doc] = [key for key in ids if key not in initial[doc]]
        else:
            initial[doc] = ids
        if reference_date is not None:
            kwargs["reference_date"] = reference_date
        return assess(chunks, requirements, **kwargs)

    def record_ranking(pool):
        groups = rank(pool)
        for group, candidates in groups.items():
            for row in candidates:
                assessed[row.candidate.candidate_id] = _assessment(row, group)
        return groups

    with ExitStack() as stack:
        stack.enter_context(patch.object(job_matcher, "_retrieve_chunks", side_effect=record_retrieval))
        stack.enter_context(patch.object(job_matcher, "rank_candidates", side_effect=record_ranking))
        stack.enter_context(patch.object(job_matcher, "assess_candidate_evidence", side_effect=record_assessment))
        plan_spy = stack.enter_context(patch.object(job_matcher, "build_scoring_plan", wraps=job_matcher.build_scoring_plan))
        if rows is not None:
            stack.enter_context(patch.object(job_matcher, "_load_vector_store", return_value=None))
        start = perf_counter()
        result = job_matcher.match_job_description(query, **(match_options or {}))
        elapsed = (perf_counter() - start) * 1000
    ranking = result.get("ranking", {})
    views = {group if group != "clarification" else "clarification_preview": [row["candidate_id"] for row in candidates]
             for group, candidates in ranking.get("groups", {}).items()}
    views["combined"] = [row["candidate_id"] for row in result.get("top_matches", [])]
    metadata = [row["metadata"] for row in ranked]
    error = (result.get("error") or {}).get("code")
    requirements = plan_spy.call_args.args[0] if plan_spy.called else None
    plan = job_matcher.build_scoring_plan(requirements) if requirements is not None else None
    return {
        "retrieval": {"documents": list(dict.fromkeys(row["document_id"] for row in metadata)),
                      "passages": [row["chunk_id"] for row in metadata],
                      "passage_documents": {row["chunk_id"]: row["document_id"] for row in metadata},
                      "discovered": list(initial),
                      "assessed_passages": list(dict.fromkeys(p for chunks in (*initial.values(), *supplemental.values()) for p in chunks))},
        "initial": initial, "supplemental": supplemental, "assessed": assessed,
        "expansion": result.get("evidence_expansion"), "ranking": views, "ranking_counts": ranking.get("counts"),
        "ranking_status": ranking.get("status"),
        "requirements": requirements.to_payload() if requirements is not None else None,
        "criteria": {item.identifier: {"priority": item.priority, **(
            {"minimum_months": item.minimum_months} if item.minimum_months is not None else {})}
                     for item in plan.criteria} if plan is not None else {},
        "clarification": [item["identifier"] for item in result.get("unresolved_requirements", ())],
        "failure": error if error != "no_matching_candidates" else None,
        "timing_ms": {"match": elapsed, "retrieval": sum(retrieval_ms)},
    }, result


def _requirements_snapshot(state):
    active = Requirements.from_payload(state["requirements"])
    pending = state["pending_requirements"]
    statuses = {item.identifier: {"priority": item.priority, **(
        {"minimum_months": item.minimum_months} if item.minimum_months is not None else {})}
                for item in active.items}
    unresolved = Requirements.from_payload(pending).clarification_items if pending else ()
    return {**statuses, "active": True if active.items else None,
            "pending": ("ambiguous_experience" if any("experience" in item.kind for item in unresolved)
                        else "unresolved" if pending else None)}


def _grounded(selected, report):
    citations = []
    for row in selected:
        scores = row["score_assessment"]
        evidence = {item["requirement_id"]: item for item in row["candidate_evidence"]["requirements"]}
        for assess in (*scores["mandatory"], *scores["optional"]):
            criterion = assess["criterion"]
            for key in criterion["evidence_ids"]:
                entry = evidence.get(key, {})
                sources = (*entry.get("observations", ()), *entry.get("duration", {}).get("observations", ()))
                if key == "overall_experience":
                    sources = row["candidate_evidence"]["overall_experience"]["observations"]
                for item in sources:
                    source = item["source"]
                    passage = source["chunk_id"]
                    if passage and source["document_id"] == row["candidate_id"] and f"chunk {passage}" in report:
                        ref = {"document_id": row["candidate_id"], "passage_id": passage, "criterion_id": criterion["identifier"]}
                        if ref not in citations:
                            citations.append(ref)
    return citations


def observe_conversation(case, rows, *, graph, reference_date):
    with ExitStack() as stack:
        if not graph:
            stack.enter_context(patch.object(matching_agent, "LANGGRAPH_AVAILABLE", False))
        agent = matching_agent.MatchingAgent()
        if (agent.graph is not None) != graph:
            raise RuntimeError("Requested conversation execution mode is unavailable")
    states = {name: agent.initial_state() for name in ("primary", "secondary")}
    recorded, assessments = [], []
    select = matching_agent._request_candidates
    start = perf_counter()
    for turn in case["turns"]:
        session, response = turn["session"], turn["fixture_response"]
        before = deepcopy(states)
        selected = []
        searches = []

        def capture_selection(*args, captured=selected, **kwargs):
            result = select(*args, **kwargs)
            captured[:] = result
            return result

        def search(query, *, fixture_response=response, captured=searches, **options):
            if fixture_response == "index_unavailable":
                with patch.object(job_matcher, "_load_vector_store", side_effect=IndexUnavailableError("fixture")):
                    result = job_matcher.match_job_description(query, **options)
                captured.append({"failure": (result["error"] or {}).get("code")})
                return result
            observed, result = observe_match(query, rows=rows if fixture_response == "pool" else [],
                                             reference_date=reference_date, match_options=options)
            observed.pop("timing_ms")
            captured.append(observed)
            return result

        if turn["action"] == "reset":
            state = agent.initial_state()
            outcome = "session_reset"
        else:
            with (patch.object(matching_agent, "match_job_description", side_effect=search),
                  patch.object(matching_agent, "_request_candidates", side_effect=capture_selection)):
                state = agent.invoke(turn["prompt"], states[session])
            outcome = state["turn_outcome"]
        states[session] = state
        saved = before[session]
        plan = state["interview_plan"]
        stability = []
        if saved["last_successful_search"] and all(saved[key] == state[key] for key in (
                "last_successful_search", "requirements", "candidate_ranking", "candidate_shortlist")):
            stability.append("active_snapshot")
        if saved["pending_requirements"] and saved["pending_requirements"] == state["pending_requirements"]:
            stability.append("pending_proposal")
        other = "secondary" if session == "primary" else "primary"
        if before[other]["last_successful_search"] and states[other] == before[other]:
            stability.append("other_session")
        recorded.append({"intent": state["current_intent"], "outcome": outcome,
                         "candidate_resolution": [row["candidate_id"] for row in selected],
                         "grounded_explanation": _grounded(selected, state["ranking_explanation"]) if state["ranking_explanation"] else [],
                         "interview_topics": sorted({f"skill:{normalized_skill(item['topic'])}" for item in plan.get("questions", ())
                                                     if item["topic"]}),
                         "mandatory_question_coverage": plan.get("covered_mandatory", []),
                         "requirement_update": _requirements_snapshot(state), "state_preservation": stability})
        assessments.append({"searches": searches, "report": state["report"], "active_requirements": state["requirements"],
                            "pending_requirements": state["pending_requirements"],
                            "active_candidates": [row["candidate_id"] for row in state["candidate_shortlist"]],
                            "message_count": len(state["messages"])})
    return {"turns": recorded, "transitions": assessments, "timing_ms": {"conversation": (perf_counter() - start) * 1000}}


def observe_case(case, fixtures, configuration, *, graph_available):
    rows, filler = fixture_rows(case, fixtures)
    reference = date.fromisoformat(configuration["assessment_reference_date"])
    if case["layer"] == "conversation":
        modes = {"fallback": observe_conversation(case, rows, graph=False, reference_date=reference)}
        if graph_available:
            modes["graph"] = observe_conversation(case, rows, graph=True, reference_date=reference)
        primary = modes.get("graph", modes["fallback"])
        equal = (modes["graph"]["turns"] == modes["fallback"]["turns"]
                 and modes["graph"]["transitions"] == modes["fallback"]["transitions"]) if graph_available else None
        timings = {mode: observation["timing_ms"] for mode, observation in modes.items()}
        return {**primary, "timing_ms": timings, "mode_parity": equal,
                "modes_observed": sorted(modes), "fallback_difference": modes["fallback"] if equal is False else None}
    observation, _ = observe_match(case["query"], rows=rows, reference_date=reference, match_options={
        "top_k_candidates": configuration["shortlist_limit"], "retrieval_k": configuration["retrieval_depth"]})
    return {**observation, "neutral_filler": filler}
