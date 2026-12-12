"""Rerun the frozen evaluation and record the separate M3G review evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from scripts import evaluate_m3 as frozen

FIXTURES = frozen.ROOT / "evaluation_data/m3g_regressions.json"
ORIGINAL_REPORT = frozen.ROOT / "docs/evidence/m3f-evaluation.json"
REPORT = frozen.ROOT / "docs/evidence/m3g-evaluation.json"
CAPTURE_MATCH = frozen._capture_m3


def independent_cases() -> tuple[dict, str]:
    raw = FIXTURES.read_bytes().replace(b"\r\n", b"\n")
    data = json.loads(raw)
    if data["schema_version"] != 1 or len({case["id"] for case in data["scenarios"]}) != len(data["scenarios"]):
        raise ValueError("Invalid independent fixture set")
    for case in data["scenarios"]:
        if any(label["document_id"] != frozen.digest(label["source"]) for label in case["labels"]):
            raise ValueError("Invalid independent fixture identity")
    return data, hashlib.sha256(raw).hexdigest()


def run_independent(case: dict) -> dict:
    chunks = frozen._controlled_chunks(case)
    actual, _ = frozen._capture_m3(case, None, lambda _query, limit: chunks[:limit])
    return frozen._assess_case(case, actual, None)


def _timed_capture(case, store, retrieve):
    import candidate_ranking
    import job_matcher

    assess = job_matcher.assess_candidate_evidence
    rank = candidate_ranking.rank_candidates
    phases = {"evidence_seconds": 0.0, "ranking_seconds": 0.0, "ranking_measured": False}

    def timed_assessment(*args, **kwargs):
        start = perf_counter()
        result = assess(*args, **kwargs)
        if not phases["ranking_measured"]:
            phases["evidence_seconds"] += perf_counter() - start
        return result

    def timed_ranking(pool):
        start = perf_counter()
        result = rank(pool)
        if pool and not phases["ranking_measured"]:
            phases["ranking_seconds"] = perf_counter() - start
            phases["ranking_measured"] = True
        return result

    with (patch.object(job_matcher, "assess_candidate_evidence", side_effect=timed_assessment),
          patch.object(candidate_ranking, "rank_candidates", side_effect=timed_ranking)):
        result, chunks = CAPTURE_MATCH(case, store, retrieve)
    result["phases"] = {"evidence_seconds": phases["evidence_seconds"], "ranking_seconds": phases["ranking_seconds"]}
    return result, chunks


def _excluded_at(document_id: str, observed: dict) -> str | None:
    if document_id in observed["views"]["combined"]:
        return None
    if document_id not in observed["retrieved"]:
        return "retrieval_cutoff"
    if document_id not in observed["assessed"]:
        return "candidate_aggregation"
    group = observed["assessed"][document_id]["group"]
    if document_id not in observed["views"][group]:
        return "clarification_preview_cutoff" if group == "clarification" else f"{group}_cutoff"
    return "combined_cutoff"


def _document_trace(before: dict, after: dict, index_rows: list[dict]) -> dict:
    from privacy import bounded_excerpt

    previous = {case["expected"]["id"]: case for case in before["cases"]}
    by_chunk = {row["metadata"]["chunk_id"]: row for row in index_rows}
    snippets = {}
    traces = []
    for case in after["cases"]:
        expected, observed = case["expected"], case["m3"]
        if expected["kind"] != "historical":
            continue
        old = previous[expected["id"]]["m3"]
        old_m2 = {row["document_id"]: {"legacy_rank": index, **row}
                  for index, row in enumerate(case["m2"]["rows"], start=1)} if case["m2"] else {}
        for label in expected["labels"]:
            identifier = label["document_id"]
            entry = {"job": expected["id"], "document_id": identifier,
                     "source": after["corpus_documents"][identifier], "legacy": old_m2.get(identifier)}
            for key, outcome in (("before", old), ("after", observed)):
                ranks = {view: ids.index(identifier) + 1 if identifier in ids else None for view, ids in outcome["views"].items()}
                assessment = outcome["assessed"].get(identifier)
                group = assessment["group"] if assessment else None
                group_ids = [doc for doc, row in outcome["assessed"].items() if row["group"] == group]
                localized = outcome["retrieved"].get(identifier, {})
                for chunk in localized.get("chunk_ids", []):
                    indexed = by_chunk.get(chunk)
                    if indexed and indexed["metadata"]["section"] != "header" and chunk not in snippets:
                        snippets[chunk] = {"section": indexed["metadata"]["section"],
                                           "excerpt": bounded_excerpt(indexed["text"], 240)}
                entry[key] = {"retrieved_chunk_ids": localized.get("chunk_ids", []),
                              "identity_resolved": assessment is not None, "assessment": assessment,
                              "request_clarification": outcome["clarification"], "ranks": ranks,
                              "full_group_rank": group_ids.index(identifier) + 1 if assessment else None,
                              "combined_excluded_at": _excluded_at(identifier, outcome)}
            traces.append(entry)
    affected = next(case for case in after["cases"] if case["expected"]["id"] == "C11")
    source = next(label for label in affected["expected"]["labels"] if label["source"] == "resume_emma_wilson.txt")
    identifier = source["document_id"]
    passage = " ".join(source["excerpt"].split(" | ")[-1].split())
    locations = [row["metadata"]["chunk_id"] for row in index_rows if row["metadata"]["document_id"] == identifier
                 and passage in " ".join(row["text"].split())]
    retrieved = affected["m3"]["retrieved"].get(identifier, {}).get("chunk_ids", [])
    return {"historical_documents": traces, "citation_excerpt_by_chunk_id": snippets,
            "missing_python_excerpt": {"scenario": "C11", "source": source["source"], "document_id": identifier,
                                       "passage": passage, "indexed_chunk_ids": locations, "retrieved_chunk_ids": retrieved,
                                       "retrieved_qualifying_chunks": [chunk for chunk in locations if chunk in retrieved],
                                       "retrieval_depth": affected["m3"]["retrieval_depth"]}}


def main() -> None:
    from vector_store import load_embeddings, open_vector_store

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, default=ORIGINAL_REPORT)
    args = parser.parse_args()
    original_bytes = ORIGINAL_REPORT.read_bytes()
    before = json.loads(args.baseline_report.read_bytes())
    archive = json.loads(original_bytes)
    if ([(case["expected"], case["findings"], case["m3_quality_metrics"], case["m3_ranking_metrics"]) for case in before["cases"]]
            != [(case["expected"], case["findings"], case["m3_quality_metrics"], case["m3_ranking_metrics"]) for case in archive["cases"]]):
        raise ValueError("The reproduced baseline differs from the frozen M3F evidence")
    data, fixture_checksum = independent_cases()
    timings = {}
    index_rows = []

    def timed_open(*args, **kwargs):
        start = perf_counter()
        store = open_vector_store(*args, **kwargs)
        timings["index_opening_seconds"] = perf_counter() - start
        index_rows.extend(store._rows)
        return store

    def timed_load(*args, **kwargs):
        start = perf_counter()
        model = load_embeddings(*args, **kwargs)
        timings["model_loading_seconds"] = perf_counter() - start
        return model

    with TemporaryDirectory(prefix=".itm-m3g-", dir=frozen.ROOT) as folder:
        captured = Path(folder) / "evaluation.json"
        with (patch.object(frozen, "REPORT", captured),
              patch.object(frozen, "_capture_m3", side_effect=_timed_capture),
              patch("vector_store.open_vector_store", side_effect=timed_open),
              patch("vector_store.load_embeddings", side_effect=timed_load)):
            frozen.main()
        after = json.loads(captured.read_bytes())
    if after["baseline_error"] or after["dataset_sha256"] != archive["dataset_sha256"] or ORIGINAL_REPORT.read_bytes() != original_bytes:
        raise ValueError("Evaluation provenance or frozen evidence does not match")
    regressions = [run_independent(case) for case in data["scenarios"]]
    historical = [row["m3"] for row in after["cases"] if row["expected"]["kind"] == "historical"]
    timings["warm_historical_means_seconds"] = {
        "retrieval": mean(row["retrieval_seconds"] for row in historical),
        "evidence_interpretation": mean(row["phases"]["evidence_seconds"] for row in historical),
        "ranking": mean(row["phases"]["ranking_seconds"] for row in historical),
        "complete_request": mean(row["matcher_seconds"] for row in historical),
        "before_complete_request": before["summary"]["historical"]["latency"]["m3_matcher_mean_seconds"],
    }
    report = {"schema_version": 1, "publication_readiness": "FAIL", "owner_decision_status": "pending",
              "before": {"frozen_m3f_report_sha256": hashlib.sha256(original_bytes).hexdigest(),
                         "reproduced_baseline_sha256": hashlib.sha256(args.baseline_report.read_bytes()).hexdigest(),
                         "summary": before["summary"], "controlled_acceptance_gates": before["controlled_acceptance_gates"]},
              "after": {key: value for key, value in after.items() if key != "cases"},
              "independent": {"dataset_version": data["dataset_version"], "dataset_sha256": fixture_checksum,
                              "summary": frozen._aggregate(regressions), "gates": frozen._simulated_case_gates(regressions),
                              "cases": regressions},
              "timings": timings, **_document_trace(before, after, index_rows), "frozen_cases": after["cases"]}
    REPORT.write_bytes((json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode())
    print("M3G frozen gates:", after["controlled_acceptance_gates"])
    print("M3G independent gates:", report["independent"]["gates"])


if __name__ == "__main__":
    main()
