"""Match a job description to indexed resume candidates.

This module loads the active resume index created by resume_rag.py and
returns candidate-level matches. It does not rebuild the index and does not use
an LLM; scoring and reasoning are deterministic heuristics intended for
transparent ranking and notebook-driven tuning.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date

from candidate_evidence import CandidateEvidence, assess_candidate_evidence
from candidate_ranking import (
    GROUPS,
    RANKING_SCHEMA_VERSION,
    AssessedCandidate,
    Candidate,
    Group,
    aggregate_candidates,
    rank_candidates,
)
from evidence_expansion import LOOKAHEAD, MAX_SUPPLEMENTAL, select_supplements
from privacy import bounded_excerpt, redact_text, source_reference
from requirements_model import Requirements, clarification_details, parse_requirements
from resource_limits import (
    DEFAULT_LIMITS,
    QUERY_ERRORS,
    ResourceLimits,
    SafeArgumentParser,
    query_error,
)
from resume_rag import DEFAULT_PERSIST_DIR
from scoring_policy import (
    POLICY_VERSION,
    CriterionAssessment,
    ScoreAssessment,
    build_scoring_plan,
    score_candidate,
)
from vector_store import IndexUnavailableError, open_vector_store
from vector_store import load_query_embeddings as load_embeddings

DEFAULT_TOP_K_CANDIDATES = 10
DEFAULT_RETRIEVAL_K = 40
MAX_EXCERPTS_PER_CANDIDATE = 3

def match_job_description(
    job_description: str,
    top_k_candidates: int = DEFAULT_TOP_K_CANDIDATES,
    retrieval_k: int = DEFAULT_RETRIEVAL_K,
    persist_dir: str = DEFAULT_PERSIST_DIR,
    *,
    limits: ResourceLimits = DEFAULT_LIMITS,
    requirements: Requirements | None = None,
    expand_evidence: bool = True,
) -> dict:
    """Rank the retrieved candidate pool, returning up to top-k rows per group."""
    if error := query_error(job_description, limits):
        if error == "empty_input":
            return _error("empty_job_description", "Job description must not be empty.")
        return _error(error, QUERY_ERRORS[error])
    if any(type(value) is not int or value < 1 for value in (top_k_candidates, retrieval_k)):
        return _error("invalid_input", "Candidate and retrieval counts must be positive integers.")
    retrieval_k = max(retrieval_k, top_k_candidates)
    if retrieval_k > limits.max_retrieval_chunks:
        return _error("resource_limit_exceeded", "The requested result count exceeds the retrieval limit.")

    if requirements is not None:
        if not isinstance(requirements, Requirements):
            return _error("invalid_input", "Invalid structured requirements.")
        if not requirements.fits(limits):
            return _error("resource_limit_exceeded", QUERY_ERRORS["resource_limit_exceeded"])
    job_requirements = requirements or parse_requirements(job_description)
    job_description = job_description.strip()
    plan = build_scoring_plan(job_requirements)
    explanations = {redact_text(item.identifier): clarification_details(item) for item in job_requirements.clarification_items}
    result = {
        "success": True, "error": None,
        "message": "Clarify the job requirements before scoring." if plan.clarification else "Job matching completed successfully.",
        "job_description": redact_text(job_description), "scoring_policy_version": POLICY_VERSION,
        "requirements_for_clarification": list(plan.clarification),
        "unresolved_requirements": [{**asdict(item), **explanations.get(item.identifier, {})}
                                    for item in plan.unresolved_requirements],
        "top_matches": [],
    }
    ranking = _ranking_payload(
        rank_candidates([]), status="clarification_required" if plan.clarification else "unavailable",
        limit=top_k_candidates, retrieval_k=retrieval_k, retrieved_chunks=0,
    )
    result["ranking"] = ranking
    if not plan.criteria:
        return result

    lookahead = min(LOOKAHEAD, limits.max_retrieval_chunks - retrieval_k) if expand_evidence and not plan.clarification else 0
    try:
        vector_store = _load_vector_store(persist_dir)
        ranked_chunks = _retrieve_chunks(vector_store, job_description, retrieval_k + lookahead)
    except IndexUnavailableError:
        # Retain the historical error code for callers.
        return {**result, **_error("missing_chroma_database", "The resume index is unavailable.")}
    except Exception:
        return {**result, **_error(
            "retrieval_failure",
            "Resume evidence could not be retrieved.",
        )}

    retrieved_chunks = ranked_chunks[:retrieval_k] if lookahead else ranked_chunks
    candidates = aggregate_candidates(retrieved_chunks)
    if not candidates:
        message = ("Retrieved chunks did not contain candidate metadata." if retrieved_chunks
                   else "No matching resume chunks were found.")
        ranking["status"] = "clarification_required" if plan.clarification else "empty"
        ranking["retrieved_chunks"] = len(retrieved_chunks)
        return {**result, **_error("no_matching_candidates", message)}

    reference_date = date.today()
    scored_candidates = []
    for candidate in candidates:
        evidence = assess_candidate_evidence(candidate.chunks, job_requirements, reference_date=reference_date)
        assessment = score_candidate(plan, evidence, candidate.chunks)
        scored_candidates.append(AssessedCandidate(candidate, assessment, evidence))

    if expand_evidence:
        tail = ranked_chunks[retrieval_k:retrieval_k + lookahead]
        supplemental, diagnostics = select_supplements(scored_candidates, tail, capacity=lookahead)
        result["evidence_expansion"] = {**diagnostics, "lookahead_limit": LOOKAHEAD,
                                        "requested_lookahead_chunks": lookahead, "received_lookahead_chunks": len(tail),
                                        "lookahead_limited_by_resource_budget": not plan.clarification and lookahead < LOOKAHEAD,
                                        "max_evidence_chunks": min(limits.max_retrieval_chunks, retrieval_k + MAX_SUPPLEMENTAL),
                                        "skipped_for_clarification": bool(plan.clarification)}
        for index, row in enumerate(scored_candidates):
            if extra := supplemental.get(row.candidate.candidate_id):
                evidence = assess_candidate_evidence(row.candidate.chunks + extra, job_requirements,
                                                     reference_date=reference_date)
                score = score_candidate(plan, evidence, row.candidate.chunks)
                scored_candidates[index] = AssessedCandidate(row.candidate, score, evidence)

    ranking = _ranking_payload(
        rank_candidates(scored_candidates), status="clarification_required" if plan.clarification else "ranked",
        limit=top_k_candidates, retrieval_k=retrieval_k, retrieved_chunks=len(retrieved_chunks),
    )
    result["ranking"] = ranking
    result["top_matches"] = [row for group in GROUPS for row in ranking["groups"][group]][:top_k_candidates]
    return result


def extract_job_requirements(job_description: str) -> dict:
    """Project the shared model onto the existing notebook result shape."""
    model = parse_requirements(job_description)
    return {
        "skills": model.skills,
        "required_skills": model.mandatory_skills,
        "min_experience_years": model.minimum_overall_years,
    }


def _load_vector_store(persist_dir: str):
    return open_vector_store(persist_dir)


def _retrieve_chunks(vector_store, query: str, retrieval_k: int) -> list[dict]:
    embedding, _ = load_embeddings(vector_store.manifest["model_revision"])
    return vector_store.search(embedding.embed_query(query), retrieval_k)


def _ranking_payload(
    groups: dict[Group, list[AssessedCandidate]], *, status: str, limit: int,
    retrieval_k: int, retrieved_chunks: int,
) -> dict:
    returned, counts = {}, {}
    rank = 0
    for group in GROUPS:
        rows = groups[group]
        displayed = []
        for group_rank, row in enumerate(rows[:limit], start=1):
            rank += 1
            displayed.append({**_public_candidate(row.candidate, row.assessment, row.evidence),
                              "rank": rank, "group": group, "group_rank": group_rank})
        returned[group] = displayed
        counts[group] = {"total": len(rows), "returned": len(displayed),
                         "truncated": len(rows) > len(displayed)}
    return {
        "schema_version": RANKING_SCHEMA_VERSION,
        "status": status,
        "retrieval_depth": retrieval_k,
        "retrieved_chunks": retrieved_chunks,
        "assessed_candidates": sum(len(rows) for rows in groups.values()),
        "limit_per_group": limit,
        "groups": returned,
        "counts": counts,
        "coverage": "Only candidates represented in the retrieved chunks were assessed.",
    }


def _review(assessment: ScoreAssessment) -> dict:
    missing, failures, verification = [], [], []
    for item in assessment.mandatory:
        if item.status == "not_found" and item.criterion.minimum_months is None:
            missing.append(item.criterion.label)
        elif item.status in ("insufficient", "contradicted"):
            failures.append(_criterion_message(item))
        elif item.status != "supported":
            verification.append(_criterion_message(item))
    status = "Requirements matched"
    if assessment.clarification:
        status = "Requirements need clarification"
    elif failures:
        status = "Recorded evidence below requirement"
    elif verification:
        status = "Evidence requires review"
    elif missing:
        status = "Mandatory evidence missing"
    elif assessment.score is None:
        status = "Score unavailable"
    return {"status": status, "missing_evidence": missing, "recorded_failures": failures,
            "requires_verification": verification}


def _criterion_message(item: CriterionAssessment) -> str:
    label = item.criterion.label
    if item.status == "supported":
        return label
    detail = "requires human verification" if item.status in ("not_found", "uncertain") else item.status
    if item.supported_months is not None:
        detail += f", {item.supported_months} months in cited evidence"
    return f"{label} ({detail})"


def _skill_labels(items: tuple[CriterionAssessment, ...], *, supported: bool) -> list[str]:
    return [item.criterion.label.removeprefix("Skill: ") for item in items
            if item.criterion.kind in ("skill", "alternative") and (item.status == "supported") == supported]


def _public_candidate(candidate: Candidate, assessment: ScoreAssessment, evidence: CandidateEvidence) -> dict:
    passed = [item.criterion.label for item in assessment.mandatory if item.status == "supported"]
    failed = [_criterion_message(item) for item in assessment.mandatory if item.status != "supported"]
    excerpts = [chunk for chunk in candidate.chunks if chunk.get("metadata", {}).get("section") != "header"]
    overall = evidence.overall_experience
    reported, dated = overall.reported_months, overall.dated_months
    years = None
    if overall.status == "supported" and not (reported is not None and dated is not None and dated > reported):
        months = reported if reported is not None else dated
        if months is not None:
            years = months // 12 if months % 12 == 0 else round(months / 12, 4)
    matched_must = _skill_labels(assessment.mandatory, supported=True)
    matched_nice = _skill_labels(assessment.optional, supported=True)
    review = _review(assessment)
    return {
        "candidate_id": candidate.candidate_id,
        "document_id": candidate.document_id,
        "candidate_name": redact_text(candidate.name),
        "resume_path": source_reference(candidate.source),
        "match_score": assessment.score,
        "score_assessment": assessment.to_payload(),
        "matched_skills": list(dict.fromkeys(matched_must + matched_nice)),
        "matched_must_haves": matched_must,
        "missing_must_haves": _skill_labels(assessment.mandatory, supported=False),
        "matched_nice_to_haves": matched_nice,
        "missing_nice_to_haves": _skill_labels(assessment.optional, supported=False),
        "relevant_excerpts": [bounded_excerpt(chunk["text"], 500) for chunk in excerpts[:MAX_EXCERPTS_PER_CANDIDATE]],
        "reasoning": ". ".join([review["status"], *failed]) + ".",
        "eligible": assessment.evidence_review_status == "requirements_supported",
        "experience_years": years,
        "evidence_review": review,
        "candidate_evidence": evidence.to_payload(),
        "passed_requirements": passed,
        "failed_requirements": failed,
    }


def _error(code: str, message: str) -> dict:
    return {
        "success": False,
        "error": {"code": code, "message": message},
        "message": message,
        "job_description": "",
        "top_matches": [],
    }


def main() -> None:
    parser = SafeArgumentParser(description="Match a job description to resumes.")
    parser.add_argument("job_description", help="Job description text to search for.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K_CANDIDATES,
        help="Maximum candidates per ranked group and in the flat compatibility view.",
    )
    parser.add_argument(
        "--retrieval-k",
        type=int,
        default=DEFAULT_RETRIEVAL_K,
        help="Number of FAISS chunks to retrieve before candidate aggregation.",
    )
    args = parser.parse_args()

    result = match_job_description(
        args.job_description,
        top_k_candidates=args.top_k,
        retrieval_k=args.retrieval_k,
    )
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["success"] else 1)


if __name__ == "__main__":
    main()
