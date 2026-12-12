"""Deterministic M6B hard gates and read-only historical replay."""

import json
from datetime import date
from math import isclose, isfinite
from pathlib import Path
from unittest.mock import patch

import matching_agent
import vector_store
from requirements_model import Requirements
from scripts.benchmark_retrieval import index_bytes
from scripts.evaluate_m3 import _controlled_chunks, _historical_cases, _load_frozen
from scripts.m3_metrics import ranking_metrics
from scripts.m6_application import observe_match

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/evidence/m5c-retrieval-coverage.json"

HARD_GATES = (
    "dataset_integrity", "metric_denominators", "adapter_execution", "frozen_false_support",
    "frozen_supported_contamination", "new_false_support", "new_supported_contamination",
    "source_ownership", "fixture_determinism", "resource_bounds", "conversation_state",
)


def _counts_valid(row):
    denominator, numerator, value = row["denominator"], row["numerator"], row["value"]
    return (type(denominator) is int and denominator >= 0 and type(numerator) in (float, int)
            and isfinite(numerator) and 0 <= numerator <= denominator
            and (value is None if denominator == 0
                 else type(value) in (float, int) and isfinite(value)
                 and 0 <= value <= 1 and isclose(value, numerator / denominator, abs_tol=1e-12)))


def invalid_metrics(tree):
    if isinstance(tree, dict):
        if {"numerator", "denominator", "value"} <= tree.keys():
            return int(not _counts_valid(tree))
        return sum(invalid_metrics(value) for value in tree.values())
    if isinstance(tree, list):
        return sum(invalid_metrics(value) for value in tree)
    return 0


def ownership_violations(observation):
    issues = []
    owners = observation.get("retrieval", {}).get("passage_documents", {})
    for doc, row in observation.get("assessed", {}).items():
        supplied = set(observation.get("initial", {}).get(doc, ())) | set(observation.get("supplemental", {}).get(doc, ()))
        for citation in row["sources"]:
            passage = citation["passage_id"]
            if passage and (citation["document_id"] != doc or owners.get(passage) != doc or passage not in supplied):
                issues.append({"document_id": doc, "citation": citation})
    return issues


def resource_violations(observation, configuration):
    supplemental = observation.get("supplemental", {})
    total = sum(map(len, supplemental.values()))
    expansion = observation.get("expansion") or {}
    depth = configuration["retrieval_depth"]
    lookahead = configuration["lookahead"]
    return bool(
        len(observation.get("retrieval", {}).get("passages", ())) > depth + lookahead
        or total > configuration["max_supplements"]
        or len(supplemental) > configuration["max_expansion_candidates"]
        or any(len(chunks) > configuration["max_supplements_per_candidate"] for chunks in supplemental.values())
        or expansion.get("considered_candidates", 0) > configuration["max_expansion_candidates"]
        or expansion.get("requested_lookahead_chunks", 0) > lookahead
    )


def partition_gates(report):
    """Hard-gate violations are separate from measured quality shortfalls."""
    failures = {}
    for row in report["cases"]:
        identifier = row["scenario_id"]
        observation = row["observation"] or {}
        eligibility = row["metrics"].get("eligibility", {})
        state = row["metrics"].get("conversation", {}).get("state_preservation", {})
        searches = [observation, *(search for turn in observation.get("transitions", ())
                                   for search in turn["searches"])]
        checks = {
            "metric_denominators": invalid_metrics(row["metrics"]) > 0,
            "adapter_execution": row["observation"] is None or bool(row["adapter_failure"]),
            "new_false_support": eligibility.get("false_mandatory_support", {}).get("numerator", 0) > 0,
            "new_supported_contamination": eligibility.get("supported_contamination", {}).get("numerator", 0) > 0,
            "source_ownership": any(ownership_violations(search) for search in searches),
            "resource_bounds": any(resource_violations(search, report["configuration"]) for search in searches),
            "conversation_state": state.get("denominator", 0) != state.get("numerator", 0) or observation.get("mode_parity") is False,
        }
        failed = [key for key, value in checks.items() if value]
        if failed:
            failures[identifier] = failed
    if invalid_metrics(report["macro_aggregates"]):
        failures["aggregate"] = ["metric_denominators"]
    return failures


def quality_regressions(before, after):
    """Detect paired quality drops. No perfect-score release targets are implied."""
    return [f"{layer}.{name}" for layer, metrics in before.items() for name, item in metrics.items()
            if (layer == "retrieval" or layer.startswith("ranking."))
            and item["value"] is not None and after[layer][name]["value"] is not None
            and after[layer][name]["value"] < item["value"]]


def frozen_controls(reference_date):
    frozen, checksum = _load_frozen()
    expected = json.loads(ARCHIVE.read_bytes())["gates"]["frozen_expansion"]
    counts = dict.fromkeys(expected, 0)
    clarification_checks = []
    nondeterministic = []
    ownership = []
    cases = [case for case in frozen["scenarios"] if case["kind"] == "controlled"]
    for case in cases:
        rows = _controlled_chunks(case)
        actual, _ = observe_match(case["query"], rows=rows, reference_date=reference_date)
        reversed_observation, _ = observe_match(case["query"], rows=rows[::-1], reference_date=reference_date)
        if any(actual[key] != reversed_observation[key] for key in ("assessed", "ranking", "criteria", "clarification")):
            nondeterministic.append(case["id"])
        if violations := ownership_violations(actual):
            ownership.append({"case": case["id"], "violations": violations})
        if case["clarification"] or actual["clarification"]:
            clarification_checks.append({"id": case["id"], "expected": sorted(case["unresolved"]),
                                              "observed": sorted(actual["clarification"], key=lambda value: value or "")})
        for label in case["labels"]:
            row = actual["assessed"].get(label["document_id"], {})
            for criterion, status in label["statuses"].items():
                observed = row.get("criteria", {}).get(criterion, {}).get("status")
                counts["mandatory_mismatches"] += observed != status
                if status != "supported":
                    counts["negative_assessments"] += 1
                    counts["false_mandatory_support"] += observed == "supported"
            counts["group_mismatches"] += row.get("group") != label["group"]
            if row.get("group") == "supported":
                counts["supported_assessments"] += 1
                counts["supported_group_contamination"] += label["group"] != "supported"
    return {"frozen_sha256_lf": checksum, "case_count": len(cases), "counts": counts,
            "archive_matches": counts == expected, "clarification": clarification_checks,
            "nondeterministic_cases": nondeterministic, "ownership_violations": ownership}


def frozen_pass(result):
    return (result["archive_matches"] and not result["nondeterministic_cases"] and not result["ownership_violations"]
            and result["counts"]["false_mandatory_support"] == result["counts"]["supported_group_contamination"] == 0
            and all(item["expected"] == item["observed"] for item in result["clarification"]))


def live_replay():
    """Actual offline FAISS and embedding calls, with no substitution at retrieval."""
    archive = json.loads(ARCHIVE.read_bytes())
    before = index_bytes()
    if before != archive["index_sha256_before_and_after"]:
        raise ValueError("Active FAISS artifacts differ from the M5 archive")
    store = vector_store.open_vector_store()
    historical, _ = _historical_cases(store._rows)
    jobs = {}
    with patch.object(vector_store, "_construct_embeddings", wraps=vector_store._construct_embeddings) as constructions:
        for case in historical:
            result, _ = observe_match(case["query"])
            if result["failure"]:
                raise ValueError(f"Historical retrieval failed: {case['id']}")
            metrics = {view: ranking_metrics(case["labels"], result["ranking"][view], view)["recall@10"]["value"]
                       for view in ("combined", "supported")}
            prior = archive["live_cases"][case["id"]]["expansion"]["metrics"]
            jobs[case["id"]] = {"recall_at_10": metrics,
                                "archive_match": all(value == prior[view]["recall@10"]["value"] for view, value in metrics.items()),
                                "ranking_status": result["ranking_status"], "timing_ms": result["timing_ms"]}
        c11 = archive["c11"]
        criteria = Requirements.from_payload(c11["requirements"])
        baseline, _ = observe_match(c11["query"], match_options={"requirements": criteria, "expand_evidence": False})
        current, _ = observe_match(c11["query"], match_options={"requirements": criteria})
    doc, passage = c11["document_id"], c11["qualifying_chunk_id"]
    draft, expanded = baseline["assessed"][doc], current["assessed"][doc]
    position = current["retrieval"]["passages"].index(passage) + 1
    recovered = (position == c11["rank"] and draft["group"] == "evidence_review" and expanded["group"] == "supported"
                 and draft["criteria"]["skill:python"]["status"] == "uncertain"
                 and expanded["criteria"]["skill:python"]["status"] == "supported"
                 and passage in expanded["criteria"]["skill:python"]["citations"]
                 and draft["semantic"] == expanded["semantic"]
                 and baseline["retrieval"]["discovered"] == current["retrieval"]["discovered"])
    if index_bytes() != before:
        raise ValueError("Active FAISS artifacts changed")
    return {"mode": "cached_encoder_and_active_faiss", "reference_date": date.today().isoformat(),
            "model": store.manifest["embedding_model"], "revision": store.manifest["model_revision"],
            "index": store.manifest, "index_sha256_before_and_after": before, "historical_jobs": jobs,
            "mean_recall_at_10": {view: sum(job["recall_at_10"][view] for job in jobs.values()) / len(jobs)
                                  for view in ("combined", "supported")},
            "encoder_constructions": constructions.call_count, "queries": len(jobs) + 2,
            "c11": {"recovered": recovered, "passage_id": passage, "retrieval_rank": position,
                    "semantic": expanded["semantic"], "baseline": draft["criteria"]["skill:python"]["status"],
                    "expanded": expanded["criteria"]["skill:python"]["status"],
                    "supported_rank": current["ranking"]["supported"].index(doc) + 1}}


def graph_available():
    return matching_agent.LANGGRAPH_AVAILABLE
