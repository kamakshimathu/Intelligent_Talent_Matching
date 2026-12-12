"""Reproduce the historical clarification review with the cached FAISS generation."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from requirements_model import Requirement, Requirements
from scripts import evaluate_m3 as frozen
from scripts.evaluate_m3g import _excluded_at

SCENARIOS = frozen.ROOT / "evaluation_data/m3g_clarified_historical.json"
REPORT = frozen.ROOT / "docs/evidence/m3g-historical-followup.json"


def project(scenario: dict) -> Requirements:
    duration = scenario["duration"]
    items = [Requirement("skill", "mandatory", skill, skill=skill) for skill in scenario["supported_mandatory_skills"]]
    items.append(Requirement("skill_experience", "clarification", duration["activity"],
                             skill=duration["activity"], minimum_months=duration["minimum_months"]))
    items.extend(Requirement("skill", "clarification", skill, skill=skill)
                 for skill in scenario["unmodeled_mandatory_capabilities"])
    return Requirements(original_text=scenario["query"], items=tuple(items))


def compare(case, requirements, store, chunks, depth):
    import job_matcher
    from candidate_ranking import rank_candidates

    expected = {label["document_id"] for label in case["labels"]}
    assessed = {}

    def capture(pool):
        groups = rank_candidates(pool)
        for group, rows in groups.items():
            for rank, row in enumerate(rows, start=1):
                candidate_id = row.candidate.candidate_id
                if candidate_id in expected:
                    assessed[candidate_id] = {"group": group, "full_group_rank": rank, "score": row.assessment.score,
                                              "mandatory": [asdict(item) for item in row.assessment.mandatory],
                                              "evidence": row.evidence.to_payload()}
        return groups

    with (patch.object(job_matcher, "_load_vector_store", return_value=store),
          patch.object(job_matcher, "_retrieve_chunks", return_value=chunks),
          patch.object(job_matcher, "rank_candidates", side_effect=capture)):
        result = job_matcher.match_job_description(case["query"], retrieval_k=depth, top_k_candidates=case["limit"],
                                                  requirements=requirements)
    groups = result["ranking"]["groups"]
    views = {name: [row["candidate_id"] for row in values] for name, values in groups.items()}
    views["combined"] = [row["candidate_id"] for row in result["top_matches"]]
    for identifier, row in assessed.items():
        row["view_positions"] = {name: values.index(identifier) + 1 if identifier in values else None
                                 for name, values in views.items()}
    return {"status": result["ranking"]["status"], "unresolved": result["unresolved_requirements"],
            "retrieved_document_ids": sorted({row["metadata"]["document_id"] for row in chunks}),
            "views": views, "counts": result["ranking"]["counts"], "expected_documents": assessed}


def main():
    import vector_store

    resources = {}
    captured = {}
    original_capture = frozen._capture_m3

    def save_resource(name, load):
        def invoke(*args):
            value = load(*args)
            resources[name] = value
            return value
        return invoke

    def capture_case(case, store, retrieve):
        outcome, chunks = original_capture(case, store, retrieve)
        if case["kind"] == "historical" or case["id"] == "C11":
            captured[case["id"]] = (case, chunks)
        return outcome, chunks

    with TemporaryDirectory(prefix=".m3g-history-", dir=frozen.ROOT) as temp:
        scratch = Path(temp) / "report.json"
        with (patch.object(frozen, "REPORT", scratch), patch.object(frozen, "_capture_m3", side_effect=capture_case),
              patch.object(vector_store, "open_vector_store", side_effect=save_resource("store", vector_store.open_vector_store)),
              patch.object(vector_store, "load_embeddings", side_effect=save_resource("model", vector_store.load_embeddings))):
            frozen.main()
        replay = json.loads(scratch.read_bytes())
    archive = json.loads((frozen.ROOT / "docs/evidence/m3g-evaluation.json").read_bytes())
    if replay["dataset_sha256"] != archive["after"]["dataset_sha256"] or replay["baseline_error"] is not None:
        raise ValueError("Frozen dataset or isolated M2 replay differs from the archived run")
    for actual, previous in zip(replay["cases"], archive["frozen_cases"], strict=True):
        for key in ("expected", "m3_ranking_metrics", "m3_quality_metrics", "findings"):
            if actual[key] != previous[key]:
                raise ValueError(f"Frozen replay differs for {actual['expected']['id']}, field {key}")

    store, (encoder, _) = resources["store"], resources["model"]
    raw_scenarios = SCENARIOS.read_bytes()
    clarified = []
    for scenario in json.loads(raw_scenarios)["scenarios"]:
        original, original_chunks = captured[scenario["original_id"]]
        verified = frozen._git("show", f"{frozen.BASE}:{scenario['source']}").decode().strip()
        if verified != original["query"]:
            raise ValueError(f"Historical source text differs for {scenario['original_id']}")
        case = {**original, "query": scenario["query"]}
        requirements = project(scenario)
        clarified.append({"scenario": scenario, "original_query": verified, "requirements": requirements.to_payload(),
                          "original": compare(original, None, store, original_chunks, 50),
                          "clarified_same_chunks": compare(case, requirements, store, original_chunks, 50),
                          "clarified_live": compare(case, requirements, store, store.search(encoder.embed_query(case["query"]), 50), 50)})

    python, python_chunks = captured["python_backend"]
    python_result = compare(python, None, store, python_chunks, 50)
    cutoff = {"limits": {"retrieval_chunks": 50, "top_k_per_view": python["limit"]}, **python_result}

    case, retrieved = captured["C11"]
    trace = archive["missing_python_excerpt"]
    chunk_id, = trace["indexed_chunk_ids"]
    depth = min(200, store.manifest["chunk_count"])
    diagnostic = store.search(encoder.embed_query(case["query"]), depth)
    position = next((i for i, chunk in enumerate(diagnostic, start=1) if chunk["metadata"]["chunk_id"] == chunk_id), None)
    if [row["metadata"]["chunk_id"] for row in diagnostic[:40]] != [row["metadata"]["chunk_id"] for row in retrieved]:
        raise ValueError("C11 diagnostic does not reproduce the top-40 prefix")
    if position is None or position <= 40:
        raise ValueError("C11 diagnostic did not reproduce the expected passage cutoff")
    missing = {**trace, "diagnostic_depth": depth, "retrieval_position": position,
               "baseline": compare(case, None, store, retrieved, 40),
               "expanded_diagnostic": compare(case, None, store, diagnostic[:position], position)}
    omissions = [{"job": row["expected"]["id"], "document_id": label["document_id"],
                  "stage": _excluded_at(label["document_id"], row["m3"])}
                 for row in replay["cases"] if row["expected"]["kind"] == "historical"
                 for label in row["expected"]["labels"] if label["document_id"] not in row["m3"]["views"]["combined"]]
    report = {"schema_version": 1, "publication_readiness": "FAIL",
              "scenario_sha256": hashlib.sha256(raw_scenarios).hexdigest(),
              "replay_metadata": {key: replay[key] for key in ("started_at_utc", "source_head", "source_dirty", "source_sha256",
                                  "dataset_sha256", "index", "runtime", "policy_version", "initialization_seconds")},
              "frozen_gates": replay["controlled_acceptance_gates"], "frozen_summary": replay["summary"],
              "historical_deltas": replay["historical_deltas"], "historical_omissions": omissions,
              "clarified_scenarios": clarified, "python_cutoff": cutoff, "c11": missing}
    REPORT.write_bytes((json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode())
    print(f"Recorded {len(clarified)} clarified scenarios, {len(omissions)} historical omissions, and C11 chunk rank {position}.")


if __name__ == "__main__":
    main()
