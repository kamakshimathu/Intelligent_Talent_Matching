"""Pure measures for the layered synthetic evaluation. Historical metrics stay versioned."""

from math import isfinite, log2

from scripts.m3_metrics import measure

RELEVANT_GRADE = 2
CONVERSATION_CHECKS = (
    "intent", "candidate_resolution", "requirement_update", "grounded_explanation",
    "interview_topics", "mandatory_question_coverage", "state_preservation", "outcome",
)


def _prefix(ranked, k):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if any(not isinstance(identifier, str) or not identifier for identifier in ranked):
        raise ValueError("Results must have nonempty stable identifiers")
    return list(dict.fromkeys(ranked))[:k]


def _coverage(observed, expected):
    if observed is None or expected is None:
        return measure(0, 0)
    return measure(len(set(observed) & set(expected)), len(set(expected)))


def ranking_metrics(grades, ranked, k):
    """Rank-order metrics at k, except reciprocal rank over the full returned view."""
    if any(grade is not None and (type(grade) is not int or not 0 <= grade <= 3)
           for grade in grades.values()):
        raise ValueError("Expected relevance grades of 0–3 or null")
    names = (f"precision@{k}", f"recall@{k}", f"hit@{k}", "reciprocal_rank", f"ndcg@{k}")
    prefix = _prefix([] if ranked is None else ranked, k)
    if ranked is None:
        return {name: measure(0, 0) for name in names}

    targets = {key for key, grade in grades.items() if grade is not None and grade >= RELEVANT_GRADE}
    hits = len(targets.intersection(prefix))
    first = next((index for index, key in enumerate(dict.fromkeys(ranked), 1) if key in targets), None)
    judged_prefix = all(grades.get(key) is not None for key in prefix)
    fully_graded = judged_prefix and all(grade is not None for grade in grades.values())

    def dcg(values):
        return sum((2**grade - 1) / log2(index + 2) for index, grade in enumerate(values))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k]) if fully_graded else 0
    values = (
        measure(hits, len(prefix)) if judged_prefix else measure(0, 0),
        measure(hits, len(targets)),
        measure(int(hits > 0), int(bool(targets))),
        measure(1 / first if first else 0, int(bool(targets))),
        measure(dcg([grades[key] for key in prefix]) / ideal, 1) if ideal else measure(0, 0),
    )
    return dict(zip(names, values, strict=True))


def retrieval_metrics(document_grades, passage_grades, qualifying, observation, k):
    """Separate ranked retrieval from initial discovery and usable evidence coverage."""
    documents = ranking_metrics(document_grades, observation.get("documents"), k)
    passages = ranking_metrics(passage_grades, observation.get("passages"), k)
    targets = [key for key, grade in document_grades.items() if grade in (2, 3)]
    return {
        f"document_recall@{k}": documents[f"recall@{k}"],
        f"passage_recall@{k}": passages[f"recall@{k}"],
        f"passage_precision@{k}": passages[f"precision@{k}"],
        "candidate_discovery_coverage": _coverage(observation.get("discovered"), targets),
        "qualifying_evidence_coverage": _coverage(observation.get("assessed_passages"), qualifying),
    }


def eligibility_metrics(judgments, assessed, assessed_passages):
    """Evaluate known criteria on assessed documents. An observed missing criterion is wrong."""
    counts = {name: [0, 0] for name in (
        "mandatory_accuracy", "optional_accuracy", "false_mandatory_support", "false_unsupported",
        "supported_contamination", "uncertainty_accuracy", "contradiction_accuracy",
        "attribution_accuracy", "assessed_judgment_coverage",
    )}
    available = None if assessed_passages is None else set(assessed_passages)

    def count(name, success):
        counts[name][0] += bool(success)
        counts[name][1] += 1

    for identifier, judgment in judgments.items():
        if assessed is None or judgment["group"] == "clarification":
            continue
        row = assessed.get(identifier)
        count("assessed_judgment_coverage", row is not None)
        if row is None:
            continue
        if row["group"] == "supported":
            count("supported_contamination", judgment["group"] != "supported")
        for criterion, label in judgment["evidence"].items():
            expected = label["status"]
            if expected == "unknown":
                continue
            observed = row["criteria"].get(criterion, {})
            status = observed.get("status")
            mandatory = label["priority"] == "mandatory"
            count("mandatory_accuracy" if mandatory else "optional_accuracy", status == expected)
            if mandatory and expected != "supported":
                count("false_mandatory_support", status == "supported")
            sources = {citation["passage_id"] for citation in label["citations"]}
            if mandatory and expected == "supported" and sources and available is not None and sources <= available:
                count("false_unsupported", status != "supported")
            if expected in {"uncertain", "not_found", "unassessable"}:
                count("uncertainty_accuracy", status == expected)
            if expected in {"contradicted", "conflicting"}:
                count("contradiction_accuracy", status == expected)
            if label.get("attribution") is not None:
                count("attribution_accuracy", observed.get("attribution") == label["attribution"])
    return {name: measure(*value) for name, value in counts.items()}


def conversation_metrics(expected, observed):
    """Compare structured observations retained at each turn, including injected failures."""
    counts = {name: [0, 0] for name in CONVERSATION_CHECKS}
    if observed is None:
        return {name: measure(0, 0) for name in (*counts, "multi_turn_success")}
    for index, checks in enumerate(expected):
        actual = observed[index] if index < len(observed) else {}
        for name, value in checks.items():
            if name == "mandatory_question_coverage":
                covered = actual.get(name, [])
                counts[name][0] += len(set(value) & set(covered))
                counts[name][1] += len(value)
            else:
                counts[name][0] += name in actual and _turn_check(name, value, actual[name])
                counts[name][1] += 1
    complete = bool(expected) and len(expected) == len(observed)
    passed = complete and all(hits == total for hits, total in counts.values())
    return {**{name: measure(*value) for name, value in counts.items()},
            "multi_turn_success": measure(int(passed), int(bool(expected)))}


def _turn_check(name, expected, actual):
    if name == "requirement_update":
        return all(key in actual and actual[key] == value for key, value in expected.items())
    if name in {"grounded_explanation", "state_preservation"}:
        return all(item in actual for item in expected)
    if name == "interview_topics":
        return set(expected) == set(actual)
    return expected == actual


def macro(rows):
    """One vote per defined case and explicit count of cases excluded per metric."""
    result = {}
    for name in sorted({key for row in rows for key in row}):
        values = [row[name]["value"] for row in rows if name in row and row[name]["value"] is not None]
        if any(not isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError("Metric outside [0, 1]")
        result[name] = {**measure(sum(values), len(values)), "excluded_cases": len(rows) - len(values)}
    return result
