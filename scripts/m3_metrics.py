"""Evaluation metrics for frozen synthetic matching judgments."""

from math import log2

CUTOFFS = (1, 3, 5, 10)


def measure(numerator: int | float, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def ranking_metrics(labels: list[dict], ranked: list[str], view: str) -> dict:
    judged = {}
    grades = {}
    for label in labels:
        identifier = label["document_id"]
        if view == "evidence_review":
            if label["group"] is not None and label["group"] != "clarification":
                judged[identifier] = label["group"] == "evidence_review"
        elif label["relevant"] is not None:
            applies = view != "supported" or label["group"] in (None, "supported")
            judged[identifier] = label["relevant"] and applies
            if "grade" in label:
                grades[identifier] = label["grade"] if applies else 0

    relevant = {key for key, is_relevant in judged.items() if is_relevant}
    ranked = list(dict.fromkeys(ranked))
    first = next((i for i, key in enumerate(ranked, start=1) if key in relevant), None)
    result = {"mrr": measure(1 / first if first else 0, int(bool(relevant)))}

    def dcg(values):
        return sum((2**grade - 1) / log2(i + 2) for i, grade in enumerate(values))

    for k in CUTOFFS:
        prefix = ranked[:k]
        hits = len(relevant.intersection(prefix))
        ideal = dcg(sorted(grades.values(), reverse=True)[:k])
        complete = bool(grades) and grades.keys() == judged.keys() and all(key in grades for key in prefix)
        result[f"hit@{k}"] = measure(int(bool(hits)), int(bool(relevant)))
        result[f"precision@{k}"] = measure(hits, len(prefix)) if all(key in judged for key in prefix) else measure(0, 0)
        result[f"recall@{k}"] = measure(hits / len(relevant) if relevant else 0, int(bool(relevant)))
        result[f"relevant_documents@{k}"] = measure(hits, len(relevant))
        result[f"ndcg@{k}"] = measure(dcg([grades[key] for key in prefix]) / ideal, 1) if complete and ideal else measure(0, 0)
    return result


def quality_metrics(scenario: dict, actual: dict) -> tuple[dict, list[dict]]:
    """Evaluate criterion and group decisions on labeled retrieved documents."""
    findings = []
    category = scenario["category"]
    structure = (actual["criteria"] == sorted(scenario["criteria"], key=lambda row: row["id"])
                 and actual["unresolved"] == set(scenario["unresolved"]))
    clarify = scenario["clarification"] == actual["clarification"]
    if not structure:
        kind = "qualifier_or_alternative" if category in ("priorities", "alternatives", "clarification") else "requirements_extraction"
        findings.append({"cause": kind, "check": "structured_requirements"})
    if not clarify:
        findings.append({"cause": "qualifier_or_alternative", "check": "clarification"})
    if not actual["deterministic"]:
        findings.append({"cause": "ranking_or_tie_handling", "check": "reversed_input"})
    assessed = actual["assessed"]
    returned = actual["views"]
    counts = {name: [0, 0] for name in (
        "mandatory_correct", "false_mandatory_support", "group_correct", "supported_contamination", "evidence_review_recall",
    )}
    for label in scenario["labels"]:
        doc = label["document_id"]
        row = assessed.get(doc)
        if label["relevant"] and doc not in actual["retrieved"]:
            findings.append({"cause": "retrieval_coverage", "check": "relevant_document_absent", "document_id": doc})
        if label["group"] == "evidence_review":
            counts["evidence_review_recall"][1] += 1
            counts["evidence_review_recall"][0] += doc in returned["evidence_review"]
        if doc not in actual["retrieved"]:
            continue
        if row is None:
            findings.append({"cause": "candidate_aggregation", "check": "retrieved_document_unassessed", "document_id": doc})
            continue
        wrong = []
        for key, expected in label["statuses"].items():
            observed = row["mandatory"].get(key)
            counts["mandatory_correct"][1] += 1
            counts["mandatory_correct"][0] += observed == expected
            if expected != "supported":
                counts["false_mandatory_support"][1] += 1
                counts["false_mandatory_support"][0] += observed == "supported"
            if observed == expected:
                continue
            cause = "experience_assessment" if "experience" in key else "candidate_evidence_assessment"
            if not structure and observed is None:
                cause = "qualifier_or_alternative" if category == "alternatives" else "requirements_extraction"
            elif scenario["kind"] == "corpus" and not actual["retrieved"][doc]["all_label_excerpts_present"]:
                cause = "retrieval_coverage"
            wrong.append(cause)
            findings.append({"cause": cause, "check": "mandatory_criterion", "document_id": doc,
                             "criterion": key, "expected": expected, "observed": observed})
        counts["group_correct"][1] += 1
        counts["group_correct"][0] += row["group"] == label["group"]
        if row["group"] == "supported":
            counts["supported_contamination"][1] += 1
            counts["supported_contamination"][0] += label["group"] != "supported"
        if row["group"] != label["group"]:
            findings.append({"cause": wrong[0] if wrong else "result_grouping", "check": "group",
                             "document_id": doc, "expected": label["group"], "observed": row["group"]})

    order = scenario.get("order") or {}
    for group, expected_order in order.items():
        ids = [label["document_id"] for label in scenario["labels"] if label["group"] == group]
        expected_ids = (sorted(ids) if expected_order == "stable_id" else
                        [scenario["labels"][i]["document_id"] for i in expected_order])
        if returned[group] != expected_ids[:scenario["limit"]]:
            cause = "scoring_policy" if category == "priorities" else "ranking_or_tie_handling"
            findings.append({"cause": cause, "check": "rank_order", "group": group,
                             "expected": expected_ids[:scenario["limit"]], "observed": returned[group]})
    metrics = {name: measure(*count) for name, count in counts.items()}
    metrics.update({"requirements_exact": measure(int(structure), 1),
                    "clarification_correct": measure(int(clarify), 1),
                    "ranking_determinism": measure(int(actual["deterministic"]), 1),
                    "scenario_pass": measure(int(not findings), 1)})
    return metrics, findings


def combine(rows: list[dict]) -> dict:
    keys = sorted({key for row in rows for key in row})
    return {key: measure(sum(row[key]["numerator"] for row in rows if key in row),
                         sum(row[key]["denominator"] for row in rows if key in row)) for key in keys}
