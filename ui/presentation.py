"""Read-only projections of existing matcher and session payloads."""

import json
import math
import re
import string
from pathlib import Path

from candidate_ranking import GROUPS
from privacy import bounded_excerpt, redact_text, source_reference
from requirements_model import Requirements
from scoring_policy import build_scoring_plan

GROUP_LABELS = {"supported": "Supported evidence", "evidence_review": "Evidence review", "clarification": "Clarification preview"}
GROUP_COLORS = {"supported": "green", "evidence_review": "yellow", "clarification": "gray"}
STATUS_LABELS = {
    "supported": "Supported", "uncertain": "Uncertain", "not_found": "Evidence not found",
    "contradicted": "Contradicted", "conflicting": "Conflicting", "unassessable": "Unassessable",
    "insufficient": "Below threshold",
}
COMPONENTS = (
    ("mandatory_skills", "Mandatory alignment"), ("optional_skills", "Optional alignment"),
    ("experience", "Experience"), ("semantic", "Semantic relevance"),
)
_MARKDOWN = re.compile(f"[{re.escape(string.punctuation)}]")
_IDENTIFIER = re.compile(r"[a-f0-9]{64}")
_EVIDENCE = Path(__file__).resolve().parents[1] / "docs" / "evidence"
_DECIMAL = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_ORDER_SCORES = re.compile(rf"(Score ordering within this group uses the recorded values) {_DECIMAL} and {_DECIMAL}\.")
_EXACT_TIE = re.compile(rf"The unrounded scores tie exactly at {_DECIMAL}\.")
_POINTS = re.compile(rf"({_DECIMAL}) points(?=,|\.|$)")


def plain(value, limit=500):
    return bounded_excerpt(str(value), limit) if value is not None else ""


def markdown(value, limit=500):
    """Quote display strings as text, including Markdown URLs, images and directives."""
    return _MARKDOWN.sub(lambda match: "\\" + match[0], plain(value, limit))


def transcript_text(value):
    return redact_text(value) if isinstance(value, str) else ""


def format_number(value, *, scale=1, digits=1):
    if type(value) not in (int, float) or not math.isfinite(value):
        return "Unavailable"
    return f"{value * scale:.{digits}f}"


def readable_ranking_explanation(explanation):
    """Shorten numeric clauses from the authoritative comparison without choosing an order."""
    text = _ORDER_SCORES.sub("Score ordering within this group uses the unrounded alignment scores.", explanation)
    text = _EXACT_TIE.sub("The unrounded scores tie exactly.", text)
    marker = " Weighted differences for the higher-ranked row: "
    reason, separator, differences = text.partition(marker)

    def format_points(match):
        value = float(match[1])
        if value != 0 and abs(value) < 0.005:
            return f"{'+' if value > 0 else '−'}<0.01 points"
        return f"{value:+.2f} points"

    return reason + separator + _POINTS.sub(format_points, differences)


def group_label(group):
    return GROUP_LABELS.get(group, "Group unavailable")


def status_label(status):
    return STATUS_LABELS.get(status, "Unavailable")


def candidate_groups(state):
    """Maintain the returned group order and keep the bounded view separate."""
    groups = state.get("candidate_ranking", {}).get("groups", {})
    return {group: [row for row in groups.get(group, ()) if row.get("candidate_id")] for group in GROUPS}


def candidate_option(row):
    identifier = plain(row["candidate_id"], 64)
    name = plain(row.get("candidate_name") or "Candidate", 100)
    rank = row.get("rank")
    prefix = f"#{rank} · " if type(rank) is int else ""
    return f"{prefix}{name} · {identifier[:8]}"


def shortlist_counts(state):
    ranking = state.get("candidate_ranking", {})
    counts = ranking.get("counts", {})
    result = {}
    for name, key in (("Discovered", "discovered_candidates"), ("Assessed", "assessed_candidates")):
        if type(ranking.get(key)) is int:
            result[name] = ranking[key]
    totals = [counts.get(group, {}).get("returned") for group in GROUPS]
    if all(type(value) is int for value in totals):
        result["Returned"] = sum(totals)
    for group in GROUPS:
        value = counts.get(group, {}).get("total")
        if type(value) is int and (group != "clarification" or value):
            result[group_label(group)] = value
    return result


def requirements_plan(payload):
    if not payload:
        return None
    try:
        requirements = Requirements.from_payload(payload)
    except (TypeError, ValueError):
        return None
    if not requirements.items and not requirements.original_text:
        return None
    return build_scoring_plan(requirements)


def assessment_components(row):
    scored = row.get("score_assessment") or {}
    weights = scored.get("effective_weights") or {}
    scores = scored.get("component_scores") or {}
    contributions = scored.get("contributions") or {}
    return [(name, scores.get(key), weights.get(key), contributions.get(key)) for key, name in COMPONENTS]


def source_details(row, source):
    """Project only documented, bounded fields; source paths become labels."""
    document = source.get("document_id")
    candidate = row.get("document_id")
    if document and candidate and document != candidate:
        return None
    chunk = source.get("chunk_id")
    span = source.get("span")
    return {
        "label": source_reference(str(source.get("label") or row.get("resume_path") or "")),
        "chunk": chunk if isinstance(chunk, str) and _IDENTIFIER.fullmatch(chunk) else None,
        "span": tuple(span) if isinstance(span, (list, tuple)) and len(span) == 2
        and all(type(position) is int for position in span) and 0 <= span[0] < span[1] else None,
        "section": plain(source.get("section"), 60),
        "excerpt": plain(source.get("excerpt"), 300),
    }


def evaluation_summary():
    """Read allowlisted local published evidence and return the display fields only."""
    reuse = json.loads((_EVIDENCE / "m5b-performance.json").read_bytes())
    correction = json.loads((_EVIDENCE / "m6c-post-correction.json").read_bytes())
    timing = reuse["timings"]["median_matcher_changes"]
    replay = correction["live_replay"]
    controls = correction["historical_controls"]["counts"]
    split = correction["partitions"]
    return {
        "warm_identical": timing["same_query_repeat"]["reduction_percent"],
        "warm_distinct": timing["distinct_query"]["reduction_percent"],
        "false_support": f"{controls['false_mandatory_support']}/{controls['negative_assessments']}",
        "contamination": f"{controls['supported_group_contamination']}/{controls['supported_assessments']}",
        "combined": replay["mean_recall_at_10"]["combined"],
        "supported": replay["mean_recall_at_10"]["supported"],
        "scenarios": sum(partition["case_count"] for partition in split.values()),
        "original": split["held_out"]["multi_turn_success"]["before"],
        "post": split["held_out"]["multi_turn_success"]["after"],
        "revision": correction["post_correction_protocol"]["source_commit"],
        "source_sha": correction["post_correction_protocol"]["source_sha256_lf"]["requirements_model.py"],
        "timing_revision": reuse["source_commit"],
        "model": replay["model"], "model_revision": replay["revision"], "generation": replay["index"]["generation_id"],
    }
