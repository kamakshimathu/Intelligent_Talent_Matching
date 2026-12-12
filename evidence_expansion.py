"""Select a bounded, same-document evidence supplement from one ranked search."""

import re
from collections import defaultdict

from candidate_ranking import AssessedCandidate
from professional_requirements import ACTIVITIES, CAPABILITIES
from skill_mentions import normalized_skill, skill_mentions

LOOKAHEAD = 40
MAX_CANDIDATES = 32
PER_CANDIDATE = 2
MAX_SUPPLEMENTAL = 24
_DURATION = re.compile(r"\b(?:\d{1,3}\+?\s*(?:years?|yrs?|months?|mos?)|(?:19|20)\d{2})\b", re.I)
_CHUNK_ID = re.compile(r"[a-f0-9]{64}")


def _content(row):
    return row["metadata"].get("section"), normalized_skill(row["text"])


def _relevance(row, unresolved):
    text = row["text"]
    skills = {normalized_skill(item.skill) for item in skill_mentions(text)}
    count = 0
    for criterion in unresolved:
        if criterion.kind == "overall_experience":
            count += row["metadata"].get("section") in {"summary", "experience"} and bool(_DURATION.search(text))
            continue
        for key in criterion.evidence_ids:
            kind, _, name = key.partition(":")
            if kind in {"skill", "skill_experience"}:
                matches = name in skills
            else:
                pattern = (CAPABILITIES if kind == "capability" else ACTIVITIES).get(name)
                matches = bool(pattern and pattern.search(text))
            if matches:
                count += 1
                break
    return count


def select_supplements(pool: list[AssessedCandidate], tail: list[dict], *, capacity: int,
                       single_gap: bool = True) -> tuple[dict, dict]:
    """Prefer criterion matches, retaining ranked tail order as the tie-breaker."""
    budget = max(0, min(capacity, MAX_SUPPLEMENTAL))
    applicable = []
    for row in pool:
        gaps = tuple(item for item in row.assessment.mandatory if item.status != "supported")
        if single_gap and len(gaps) != 1:
            continue
        criteria = tuple(item.criterion for item in gaps if item.status != "unassessable")
        if row.candidate.document_id and criteria:
            applicable.append((row.candidate, criteria))

    tails = defaultdict(list)
    for row in tail[:LOOKAHEAD]:
        metadata = row["metadata"]
        tails[(metadata.get("document_id"), metadata.get("resume_path"))].append(row)

    selected = {}
    eligible = 0
    remaining = budget
    truncated = len(applicable) > MAX_CANDIDATES
    considered = applicable[:MAX_CANDIDATES] if budget else []
    if not budget and applicable:
        truncated = True
    for candidate, criteria in considered:
        ids = {row["metadata"].get("chunk_id") for row in candidate.chunks}
        contents = {_content(row) for row in candidate.chunks}
        relevant = []
        for row in tails[(candidate.document_id, candidate.source)]:
            identifier = row["metadata"].get("chunk_id") or ""
            if not _CHUNK_ID.fullmatch(identifier) or identifier in ids or row["metadata"].get("section") == "header":
                continue
            content = _content(row)
            if content in contents:
                continue
            if count := _relevance(row, criteria):
                relevant.append((count, row))
                ids.add(identifier)
                contents.add(content)
        eligible += len(relevant)
        relevant.sort(key=lambda item: -item[0])
        take = min(len(relevant), PER_CANDIDATE, remaining)
        if take:
            selected[candidate.candidate_id] = [row for _, row in relevant[:take]]
            remaining -= take
        truncated |= take < len(relevant)
    return selected, {"candidate_limit": MAX_CANDIDATES, "eligible_candidates": len(applicable),
                      "considered_candidates": len(considered), "per_candidate_limit": PER_CANDIDATE,
                      "requested_supplements": MAX_SUPPLEMENTAL, "supplement_budget": budget,
                      "relevant_supplements_seen": eligible, "supplemental_chunks": budget - remaining,
                      "expanded_candidates": len(selected), "truncated": truncated}
