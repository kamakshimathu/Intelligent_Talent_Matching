"""Present authoritative matching decisions and differences between returned snapshots."""

import re
from itertools import pairwise

from candidate_ranking import GROUPS
from privacy import bounded_excerpt, redact_text, source_reference
from requirements_model import Requirements, evidence_scope

GROUP_LABELS = {
    "supported": "mandatory requirements supported",
    "evidence_review": "mandatory evidence review",
    "clarification": "requirements clarification",
}
_COMPONENTS = {
    "mandatory_skills": "mandatory alignment",
    "optional_skills": "optional alignment",
    "experience": "experience",
    "semantic": "semantic relevance",
}
_STATUSES = {
    "not_found": "missing from retrieved evidence",
    "insufficient": "below the requirement threshold",
}
_CHUNK_ID = re.compile(r"[0-9a-f]{64}")


def _text(value: str, size: int = 120) -> str:
    return bounded_excerpt(" ".join(value.split()), size)


def _name(row: dict) -> str:
    return _text(row["candidate_name"])


def _group(row: dict) -> str:
    return GROUP_LABELS.get(row.get("group"), "group unavailable")


def _score(row: dict) -> str:
    value = row.get("match_score")
    return "Score unavailable" if value is None else f"{value:.1f}/100 evidence score"


def _brief(values: list[str], limit: int = 4) -> str:
    shown = ", ".join(values[:limit])
    return f"{shown} (+{len(values) - limit} more)" if len(values) > limit else shown


def _details(item: dict) -> str:
    status = item["status"]
    label = _text(item["criterion"]["label"])
    detail = _STATUSES.get(status, status)
    if (months := item.get("supported_months")) is not None:
        basis = {"self_reported": "self-reported", "observed_coverage": "observed coverage"}.get(item.get("duration_basis"), "recorded")
        detail += f", {months} months {basis}"
    return f"{label} ({detail})"


def _sources(row: dict, criteria: list[dict]) -> list[str]:
    evidence = row.get("candidate_evidence") or {}
    by_id = {item["requirement_id"]: item for item in evidence.get("requirements", ())}
    citations = {}
    for assessment in criteria:
        criterion = assessment["criterion"]
        entries = [by_id[key] for key in criterion.get("evidence_ids", ()) if key in by_id]
        if criterion["kind"] == "overall_experience":
            entries = [{"duration": evidence.get("overall_experience") or {}}]
        for entry in entries:
            observations = entry.get("observations", ())
            if criterion.get("minimum_months") is not None:
                observations = (*entry.get("duration", {}).get("observations", ()), *observations)
            for observation in observations:
                source = observation.get("source") or {}
                chunk = source.get("chunk_id")
                excerpt = _text(source.get("excerpt") or "", 160)
                if not excerpt or not chunk or not _CHUNK_ID.fullmatch(chunk):
                    continue
                span = source.get("span") or ()
                locator = f"chunk {chunk}"
                if len(span) == 2 and all(type(part) is int for part in span):
                    locator += f", chars {span[0]}–{span[1]}"
                label = _text(criterion["label"])
                status = observation.get("status")
                if status:
                    label += f", {_STATUSES.get(status, status)}"
                citations.setdefault((chunk, tuple(span)),
                                     f"{label} — {source_reference(row.get('resume_path') or '')}, {locator}: “{excerpt}”")
            if len(citations) >= 3:
                return list(citations.values())[:3]
    return list(citations.values())


def candidate_details(row: dict) -> list[str]:
    group_rank = row.get("group_rank")
    position = f"Group rank #{group_rank}, {_group(row)}" if group_rank is not None else _group(row).capitalize()
    review = (row.get("evidence_review") or {}).get("status")
    details = [position + (f". {_text(review)}." if review else ".")]
    assessment = row.get("score_assessment") or {}
    if not assessment:
        return [*details, "Detailed score and evidence assessments are unavailable in this saved result."]
    mandatory = list(assessment.get("mandatory", ()))
    optional = list(assessment.get("optional", ()))
    gaps = [item for item in mandatory if item["status"] != "supported"]
    supported = [item for item in mandatory if item["status"] == "supported"]
    if supported:
        details.append("Supported mandatory criteria: " + _brief([_details(item) for item in supported]))
    if gaps:
        details.append("Mandatory review: " + _brief([_details(item) for item in gaps]))
    if optional:
        details.append("Optional criteria: " + _brief([_details(item) for item in optional]))
    contributions = assessment.get("contributions") or {}
    component_scores = assessment.get("component_scores") or {}
    if contributions:
        values = [f"{label} {contributions[key]:.2f} points" for key, label in _COMPONENTS.items()
                  if key in contributions and (key not in component_scores or component_scores[key] is not None)]
        if values:
            details.append("Recorded weighted contributions: " + ", ".join(values))
    evidence = row.get("candidate_evidence") or {}
    duration = evidence.get("overall_experience") or {}
    if duration.get("reported_months") is not None:
        details.append(f"Overall experience: {duration['reported_months']} months self-reported.")
    if duration.get("dated_months") is not None:
        details.append(f"Overall dated employment coverage: {duration['dated_months']} months.")
    for source in _sources(row, [*gaps, *supported, *optional]):
        details.append("Evidence: " + source)
    limits = dict.fromkeys([*assessment.get("limitations", ()), *evidence.get("limitations", ())])
    if limits:
        details.append("Assessment limitations: " + _brief([_text(text) for text in limits], 2))
    details.append("Only retrieved evidence was assessed. Scores measure heuristic alignment.")
    return details


def _ordered_pair(first: dict, second: dict) -> str:
    first_group, second_group = first.get("group"), second.get("group")
    left, right = first.get("match_score"), second.get("match_score")
    if first_group not in GROUPS or second_group not in GROUPS:
        return f"Score values: {_score(first)} and {_score(second)}. Group details are unavailable in this saved result."
    if first_group != second_group:
        return f"Mandatory group precedence places {_group(first)} ahead of {_group(second)}."
    if (left is None) != (right is None):
        return "Score availability decides the order within this group. A recorded score precedes an unavailable score."
    if left != right:
        higher = f"Score ordering within this group uses the recorded values {left!r} and {right!r}."
        if f"{left:.1f}" == f"{right:.1f}":
            higher += " Both round to the same display score."
        return higher
    if not first.get("candidate_id") or not second.get("candidate_id"):
        return "The scores match, and the saved result lacks stable IDs to verify the tie-break."
    tie = "Both scores are unavailable." if left is None else f"The unrounded scores tie exactly at {left!r}."
    return f"{tie} Ascending stable candidate ID breaks this tie within the group. The ID is only an ordering key."


def _component_difference(first: dict, second: dict) -> str:
    left = (first.get("score_assessment") or {}).get("contributions")
    right = (second.get("score_assessment") or {}).get("contributions")
    if left is None or right is None:
        return ""
    differences = [f"{label} {left[key] - right[key]:+.6g} points" for key, label in _COMPONENTS.items()
                   if key in left and key in right and left[key] != right[key]]
    return " Weighted differences for the higher-ranked row: " + ", ".join(differences) + "." if differences else ""


def explain_order(selected: list[dict]) -> str:
    ordered = sorted(selected, key=lambda row: row["rank"])
    lines = []
    for first, second in pairwise(ordered):
        left, right = _name(first), _name(second)
        if left == right:
            left, right = f"{left} (#{first['rank']})", f"{right} (#{second['rank']})"
        lines.append(f"{left} ranks higher than {right}. {_ordered_pair(first, second)}{_component_difference(first, second)}")
    return "\n".join(lines)


def describe_rank(row: dict) -> str:
    return "\n".join([
        f"{_name(row)} is ranked #{row['rank']} in the current shortlist with {_score(row)}.",
        *candidate_details(row),
    ])


def search_snapshot(rows: list[dict], requirements: Requirements) -> dict:
    criteria = {}
    for item in requirements.items:
        label = _text(item.subject or item.skill or "Overall experience")
        scope = "general" if item.subject else evidence_scope(item.original_text)
        priority = item.priority.replace("_", " ")
        description = [priority, item.duration_text, scope if scope != "general" else ""]
        if item.alternatives:
            description.append(f"{item.alternative_priority or 'unresolved'} alternatives")
        criteria.setdefault(redact_text(item.identifier), set()).add((label, " ".join(filter(None, description))))
    reqs = {key: sorted(map(list, values)) for key, values in criteria.items()}
    candidates = {}
    for row in rows:
        if not (identifier := row.get("candidate_id")):
            continue
        score = row.get("score_assessment") or {}
        assessments = {item["criterion"]["identifier"]: [_text(item["criterion"]["label"]), item["status"],
                       item.get("supported_months"), item.get("credit"), list(map(list, item.get("options", ())))]
                       for key in ("mandatory", "optional") for item in score.get(key, ())}
        candidates[identifier] = {"name": _name(row), "rank": row["rank"], "group": row.get("group"),
                                  "score": row.get("match_score"), "criteria": assessments,
                                  "component_scores": score.get("component_scores") or {},
                                  "components": score.get("contributions") or {}}
    return {"requirements": reqs, "candidates": candidates}


def ranking_changes(previous: dict, current: dict) -> list[str]:
    changes = []
    old_reqs, new_reqs = previous["requirements"], current["requirements"]
    changed_requirements = []
    for key in sorted(old_reqs.keys() | new_reqs.keys()):
        before, after = old_reqs.get(key, []), new_reqs.get(key, [])
        if before != after:
            left = "/".join(details for _, details in before) or "absent"
            right = "/".join(details for _, details in after) or "absent"
            changed_requirements.append(f"{(after or before)[0][0]} ({left} → {right})")
    if changed_requirements:
        changes.append("Requirements changed: " + _brief(list(dict.fromkeys(changed_requirements))) + ".")
    old_rows, new_rows = previous["candidates"], current["candidates"]
    names = {}
    for key, row in (*old_rows.items(), *new_rows.items()):
        names.setdefault(row["name"], set()).add(key)

    def display(key: str, row: dict) -> str:
        name = row["name"]
        return f"{name} [ID {key[:8]}]" if len(names[name]) > 1 and _CHUNK_ID.fullmatch(key) else name

    for label, included, excluded in (("Newly returned", new_rows, old_rows), ("No longer returned", old_rows, new_rows)):
        changed_rows = [f"{display(key, row)} (#{row['rank']})" for key, row in included.items() if key not in excluded]
        if changed_rows:
            changes.append(f"{label}: {_brief(changed_rows)}.")
    moved, updated = [], []
    for key, row in new_rows.items():
        if key in old_rows and (change := _candidate_change(old_rows[key], row)):
            destination = moved if old_rows[key]["rank"] != row["rank"] else updated
            destination.append(f"{display(key, row)}: {change}")
    return changes + moved + updated


def _candidate_change(old: dict, new: dict) -> str:
    parts = []
    if old["rank"] != new["rank"]:
        parts.append(f"rank #{old['rank']} → #{new['rank']}")
    if old["group"] != new["group"]:
        parts.append(f"group {_group(old)} → {_group(new)}")
    before, after = old["criteria"], new["criteria"]
    criteria = []
    for key in sorted(before.keys() | after.keys()):
        left, right = before.get(key), after.get(key)
        if left == right:
            continue
        left_status = left[1] if left else "not assessed"
        right_status = right[1] if right else "not assessed"
        detail = ("assessment details changed" if left_status == right_status else
                  f"{_STATUSES.get(left_status, left_status)} → {_STATUSES.get(right_status, right_status)}")
        criteria.append(f"{(right or left)[0]} ({detail})")
    if criteria:
        parts.append("criterion assessments changed: " + _brief(criteria))
    weighted, raw = [], []
    for key, label in _COMPONENTS.items():
        left, right = old["components"].get(key), new["components"].get(key)
        if left != right:
            weighted.append(f"{label} {_points(left)} → {_points(right)}")
        elif old["component_scores"].get(key) != new["component_scores"].get(key):
            raw.append(label)
    if weighted:
        parts.append("weighted contributions changed: " + ", ".join(weighted))
    if raw:
        parts.append("component scores changed: " + ", ".join(raw))
    old_score, new_score = old["score"], new["score"]
    if old_score != new_score:
        parts.append(f"score {old_score if old_score is not None else 'unavailable'} → {new_score if new_score is not None else 'unavailable'}")
    elif old["rank"] != new["rank"]:
        parts.append("score stayed unavailable" if new_score is None else f"score stayed at {new_score}")
    if not parts:
        return ""
    result = ". ".join(parts) + "."
    if old["rank"] != new["rank"]:
        result += " The returned snapshots cannot isolate the cause of the rank change."
    return result


def _points(score: float | None) -> str:
    return "unavailable" if score is None else f"{score:.6g} points"
