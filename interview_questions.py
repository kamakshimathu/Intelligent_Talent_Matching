"""Build bounded interview prompts from the matcher's recorded assessments."""

import re

from conversation_requests import MAX_INTERVIEW_QUESTIONS
from privacy import bounded_excerpt, redact_text, source_reference
from professional_requirements import ACTIVITIES, CAPABILITIES
from requirements_model import Requirements
from scoring_policy import build_scoring_plan
from skill_mentions import SKILL_ALIASES, canonical_skill, normalized_skill

DEFAULT_QUESTION_COUNT = 5
_TOPIC_ALIASES = {
    "production ml": "taking machine learning models to production",
    "production machine learning": "taking machine learning models to production",
    "production ml deployment": "taking machine learning models to production",
}
_CHUNK = re.compile(r"[0-9a-f]{64}")
_SENSITIVE = re.compile(
    r"\b(?:age|birth|religion|race|ethnicity|nationality|citizenship|disability|health|medical|pregnancy|family|"
    r"marital|gender|sexual|political|address|salary history)\b", re.I,
)
_GAPS = {"not_found", "contradicted", "unassessable", "insufficient"}


def _safe_label(value: str) -> str:
    return bounded_excerpt(" ".join(value.split()), 120)


def _topics(raw: str, requirements: Requirements) -> tuple[dict[str, str], bool]:
    labels = {normalized_skill(label): label for item in requirements.items if (label := item.subject or item.skill)}
    recognized = {}
    unsupported = False
    parts = [raw] if normalized_skill(raw) in labels else re.split(r"\s*(?:,\s*(?:and\s+)?|\band\b|&)\s*", raw, flags=re.I)
    for part in parts:
        if redact_text(part) != part:
            unsupported = True
            continue
        topic = normalized_skill(part.strip(" .\""))
        topic = re.sub(r"^(?:the candidate['’]s|his|her|their)\s+", "", topic)
        topic = re.sub(r"^(?:experience (?:with|in)|working with)\s+", "", topic)
        topic = re.sub(r"\s+experience$", "", topic)
        canonical = canonical_skill(topic)
        subject = _TOPIC_ALIASES.get(topic, topic)
        if canonical in SKILL_ALIASES:
            recognized.setdefault(normalized_skill(canonical), canonical)
        elif (subject in ACTIVITIES or subject in CAPABILITIES or subject in labels) and not _SENSITIVE.search(subject):
            label = _safe_label(labels.get(subject, subject))
            if "[redacted]" in label:
                unsupported = True
            else:
                recognized.setdefault(subject, label)
        else:
            unsupported = True
    return recognized, unsupported


def _assessments(candidate: dict, requirements: Requirements) -> list[dict]:
    recorded = candidate.get("score_assessment")
    if recorded is not None:
        return [item for priority in ("mandatory", "optional") for item in recorded.get(priority, ())]
    plan = build_scoring_plan(requirements)
    return [{"criterion": {
        "identifier": item.identifier, "kind": item.kind, "priority": item.priority,
        "label": item.label, "minimum_months": item.minimum_months, "evidence_ids": item.evidence_ids,
    }, "status": "not_assessed"} for item in plan.criteria]


def _priority(assessment: dict) -> int:
    criterion, status = assessment["criterion"], assessment["status"]
    if criterion["priority"] == "optional":
        return 4
    if status == "conflicting":
        return 1
    if criterion.get("minimum_months") is not None:
        return 2
    if status in _GAPS:
        return 0
    return 3 if status == "supported" else 1


def _subject(criterion: dict) -> str:
    kind = criterion["kind"]
    if kind == "overall_experience":
        return "overall professional work"
    if kind in {"activity", "activity_experience", "capability", "skill_experience", "skill"}:
        subject = criterion["identifier"].partition(":")[2]
        return canonical_skill(subject) if kind.startswith("skill") else subject
    return criterion["label"]


def _sources(candidate: dict, evidence: list[dict], *, duration: bool, status: str) -> list[dict]:
    records = []
    for entry in evidence:
        if duration:
            records.extend(entry.get("duration", {}).get("observations", ()))
        records.extend(entry.get("observations", ()))
    if status != "conflicting":
        records.sort(key=lambda item: item.get("status") not in (status, None))
    references = {}
    for observation in records:
        source = observation.get("source") or {}
        chunk = source.get("chunk_id")
        span = source.get("span") or ()
        if (chunk and _CHUNK.fullmatch(chunk) and len(span) == 2
                and all(type(offset) is int for offset in span) and 0 <= span[0] < span[1]):
            references.setdefault((chunk, *span), {
                "label": _safe_label(source_reference(candidate.get("resume_path") or "")),
                "chunk_id": chunk, "span": list(span),
            })
    return list(references.values())[:2 if status == "conflicting" else 1]


def _duration_prompt(assessment: dict, subject: str, evidence: list[dict]) -> str:
    status = assessment["status"]
    threshold = assessment["criterion"]["minimum_months"]
    recorded = assessment.get("supported_months")
    if status == "conflicting":
        return f"The available duration observations for {subject} differ. Which dates and responsibilities account for the difference?"
    if status == "contradicted":
        return f"The available evidence records a limitation for {subject}. What periods of relevant work, if any, can you clarify?"
    if status == "insufficient" and recorded is not None:
        return (f"The assessment records {recorded} months for {subject} against a {threshold}-month requirement. "
                "Which dates and responsibilities should the reviewer use to verify the total?")
    if status == "supported" and recorded is not None:
        return f"Which dates and responsibilities account for the recorded {recorded} months of {subject}?"
    upper_bounds = [item["duration"]["possible_upper_bound_months"] for item in evidence
                    if item.get("duration", {}).get("possible_upper_bound_months") is not None]
    context = "The available role dates provide an upper bound only. " if upper_bounds else ""
    return context + f"What dates or duration, if any, can you attribute directly to {subject}?"


def _criterion_prompt(assessment: dict, subject: str, evidence: list[dict], status: str) -> str:
    criterion = assessment["criterion"]
    if criterion.get("minimum_months") is not None:
        return _duration_prompt(assessment, subject, evidence)
    prompts = {
        "not_found": "What hands-on experience, if any, do you have with {subject}, and what did you do in one example?",
        "not_assessed": "What job-related work, if any, can you describe involving {subject}?",
        "uncertain": "In what practical or professional context, if any, did you use or demonstrate {subject}, and what was your role?",
        "contradicted": "The available evidence records a limitation concerning {subject}. How would you describe your current experience, if any?",
        "conflicting": "The available observations about {subject} differ. Can you clarify the contexts and your own contribution?",
        "supported": "For the recorded evidence about {subject}, what did you personally implement or decide, and how did you verify it?",
        "unassessable": "What job-related technical example involving {subject} could a reviewer evaluate, and what was your contribution?",
    }
    return prompts.get(status, prompts["not_assessed"]).format(subject=subject)


def _followups(subject: str) -> list[str]:
    return [
        f"In a hypothetical task involving {subject}, how would you choose an implementation approach and explain the trade-offs?",
        f"What tests or checks would you use to validate a solution involving {subject}?",
        f"How would you diagnose a failure in a system that uses {subject}?",
        f"What would you monitor after releasing a change involving {subject}, and what would prompt a rollback?",
    ]


def build_interview(candidate: dict, requirements: Requirements, count: int | None = None, topics: str | None = None) -> dict:
    """Return questions, citations and criterion coverage without accessing the index."""
    target = DEFAULT_QUESTION_COUNT if count is None else count
    if type(target) is not int or not 1 <= target <= MAX_INTERVIEW_QUESTIONS:
        raise ValueError("Invalid interview question count.")
    assessments = sorted(_assessments(candidate, requirements), key=_priority)
    mandatory = [item["criterion"] for item in assessments if item["criterion"]["priority"] == "mandatory"]
    labels = {item["identifier"]: _safe_label(item["label"]) for item in mandatory}
    evidence = candidate.get("candidate_evidence") or {}
    by_id = {item["requirement_id"]: item for item in evidence.get("requirements", ())}
    if overall := evidence.get("overall_experience"):
        by_id["overall_experience"] = {"duration": overall}
    focus, unsupported = _topics(topics, requirements) if topics is not None else ({}, False)
    limitations = []
    entries = []

    if candidate.get("score_assessment") is None:
        limitations.append("The saved result has no authoritative criterion assessments. Questions use the current structured requirements.")
    if unsupported:
        limitations.append("Some requested topics are unsupported or ambiguous. Specify recognized technical topics for those parts.")

    def primary(item: dict, topic: str | None = None) -> None:
        criterion = item["criterion"]
        raw_subject = focus[topic] if topic and criterion["kind"] == "alternative" else _subject(criterion)
        subject = _safe_label(raw_subject)
        if not subject or _SENSITIVE.search(raw_subject) or "[redacted]" in subject:
            return
        keys = tuple(criterion.get("evidence_ids", ()))
        status = item["status"]
        if topic and criterion["kind"] == "alternative":
            keys = tuple(key for key in keys if key.partition(":")[2] == topic)
            status = dict(item.get("options", ())).get(keys[0], "not_assessed") if keys else "not_assessed"
        associated = [by_id[key] for key in keys if key in by_id]
        if status == "unassessable" and criterion.get("minimum_months") is not None:
            prompt = f"What job-related example and attributable dates for {subject} could a reviewer examine?"
        else:
            prompt = _criterion_prompt(item, subject, associated, status)
        entries.append({"text": redact_text(prompt), "criterion_id": criterion["identifier"], "topic": focus.get(topic),
                        "kind": "criterion", "sources": _sources(candidate, associated,
                            duration=criterion.get("minimum_months") is not None, status=status)})

    def general(topic: str, prompt: str) -> dict:
        return {"text": prompt, "criterion_id": None, "topic": focus[topic], "kind": "general", "sources": []}

    if topics is None:
        for item in assessments:
            primary(item)
    else:
        matches = {
            topic: [item for item in assessments if any(key.partition(":")[2] == topic
                     for key in (*item["criterion"].get("evidence_ids", ()), item["criterion"]["identifier"]))]
            for topic in focus
        }
        chosen = set()
        deferred = []
        for topic, items in matches.items():
            if first := next((item for item in items if item["criterion"]["identifier"] not in chosen), None):
                primary(first, topic)
                chosen.add(first["criterion"]["identifier"])
            elif items:
                deferred.append((topic, items[0]))
            else:
                entries.append(general(topic, f"What problem would justify using {focus[topic]} in a hypothetical project, and when would you avoid it?"))
        for topic, items in matches.items():
            for item in items:
                if item["criterion"]["identifier"] not in chosen:
                    primary(item, topic)
                    chosen.add(item["criterion"]["identifier"])
        for topic, item in deferred:
            primary(item, topic)
        technical = {key: label for key, label in focus.items()
                     if label in SKILL_ALIASES or key in ACTIVITIES or key in CAPABILITIES}
        for prompts in zip(*[_followups(label) for label in technical.values()], strict=True):
            entries.extend(general(topic, text) for topic, text in zip(technical, prompts, strict=True))

    unique = {}
    for entry in entries:
        unique.setdefault(entry["text"], entry)
    questions = list(unique.values())[:target]
    covered = {entry["criterion_id"] for entry in questions}
    if len(questions) < target:
        limitations.append("The available scope yielded fewer distinct, relevant questions than requested.")
    if focus and any(entry["kind"] == "general" for entry in questions):
        limitations.append("General technical questions use hypothetical scenarios and establish no candidate experience.")
    asked_topics = {entry["topic"] for entry in questions}
    if skipped := [label for label in focus.values() if label not in asked_topics]:
        shown = ", ".join(skipped[:8])
        limitations.append(f"Requested topics without a question: {shown}." if len(skipped) <= 8
                           else f"Requested topics without a question: {shown} (+{len(skipped) - 8} more).")
    return {"candidate_id": candidate.get("candidate_id"), "displayed_rank": candidate.get("rank"),
            "requested_count": count, "target_count": target, "actual_count": len(questions),
            "topic_restricted": topics is not None, "topics": list(focus.values()), "questions": questions,
            "covered_mandatory": [key for key in labels if key in covered],
            "uncovered_mandatory": [key for key in labels if key not in covered],
            "criterion_labels": labels, "limitations": limitations}


def format_interview(candidate: dict, plan: dict) -> str:
    count_label = "Requested" if plan["requested_count"] is not None else "Default target"
    lines = [f"Interview questions for {_safe_label(candidate['candidate_name'])}",
             f"{count_label}: {plan['target_count']}. Returned: {plan['actual_count']}."]
    if plan["topic_restricted"]:
        topics = plan["topics"]
        shown = ", ".join(topics[:8]) or "clarification needed"
        lines.append("Topic restriction: " + shown + (f" (+{len(topics) - 8} more)" if len(topics) > 8 else ""))
    for index, entry in enumerate(plan["questions"], 1):
        category = "General technical question — " if entry["kind"] == "general" else ""
        lines.append(f"{index}. {category}{entry['text']}")
        for source in entry["sources"]:
            start, end = source["span"]
            lines.append(f"   Evidence: {source['label']}, chunk {source['chunk_id']}, chars {start}–{end}.")
    labels = plan["criterion_labels"]
    for key, title in (("covered_mandatory", "Covered mandatory criteria"), ("uncovered_mandatory", "Uncovered mandatory criteria")):
        selected = plan[key]
        shown = ", ".join(labels[identifier] for identifier in selected[:8]) or "none"
        lines.append(f"{title} ({len(selected)}): {shown}" + (f" (+{len(selected) - 8} more)" if len(selected) > 8 else ""))
    lines.extend(plan["limitations"])
    lines.append("Coverage records what the questions address. Evidence still requires human review.")
    return "\n".join(lines)
