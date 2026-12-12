"""Compare fixed discovery depths and bounded evidence expansion offline."""

import hashlib
import json
import os
import statistics
from datetime import UTC, date, datetime
from functools import partial
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from scripts import benchmark_retrieval as m5a
from scripts.evaluate_m3 import (
    _controlled_chunks,
    _git,
    _historical_cases,
    _load_frozen,
    digest,
)
from scripts.evaluate_m3g1 import project_approved
from scripts.m3_metrics import ranking_metrics

REPORT = m5a.ROOT / "docs/evidence/m5c-retrieval-coverage.json"
VARIANTS = {"depth40": (40, False), "depth60": (60, False), "expansion": (40, True), "expansion_all_gaps": (40, True)}
METRICS = ("hit@1", "recall@10", "relevant_documents@10", "mrr")


def fixture_chunk(source, ordinal, text, section="experience"):
    return {"text": text, "relevance": 1 / (1 + ordinal), "metadata": {
        "resume_path": source, "candidate_name": source.removesuffix(".txt"),
        "document_id": digest(source), "chunk_id": digest(f"{source}:{ordinal}"),
        "section": section, "chunk_index": ordinal, "skills": "", "experience_years": 0,
    }}


def targeted_cases():
    source = "Synthetic Candidate.txt"
    for label, initial, tail, query, statuses, group in (
        ("split", "Currently learning Python.", [("Built Python services.", "experience")],
         "Python required.", {"skill:python": "supported"}, "supported"),
        ("contradiction", "Built Python services.", [("Never used Python. Deployed AWS resources.", "experience")],
         "Python and AWS required.", {"skill:python": "conflicting", "skill:aws": "supported"}, "evidence_review"),
        ("indirect", "Currently learning Python.", [("Our team built Python services.", "experience"),
                                                      ("Completed Python training.", "education")],
         "Python required.", {"skill:python": "uncertain"}, "evidence_review"),
    ):
        rows = [fixture_chunk(source, 0, initial)]
        rows.extend(fixture_chunk(source, i, "Synthetic unrelated background.") for i in range(1, 40))
        rows.extend(fixture_chunk(source, i, text, section) for i, (text, section) in enumerate(tail, 40))
        rows.append(fixture_chunk("Undiscovered.txt", 45, "Built Python services."))
        yield {"id": label, "query": query, "limit": 10, "labels": [
            {"document_id": digest(source), "group": group, "relevant": True, "statuses": statuses},
        ]}, rows


def observation(case, requirements, store, ranked, variant, *, depth_override=None):
    import job_matcher

    depth, expand = VARIANTS[variant]
    depth = depth_override or depth
    assessed = {}
    initial = {}
    rank = job_matcher.rank_candidates

    def capture(pool):
        groups = rank(pool)
        for group, candidates in groups.items():
            for i, row in enumerate(candidates, 1):
                key = row.candidate.candidate_id
                initial[key] = [item["metadata"]["chunk_id"] for item in row.candidate.chunks]
                score = row.assessment
                assessed[key] = {"group": group, "group_rank": i, "score": score.score,
                                 "semantic": score.component_scores["semantic"], "contributions": score.contributions,
                                 "mandatory": {x.criterion.identifier: x.status for x in score.mandatory},
                                 "citations": {ev.requirement_id: sorted({o.source.chunk_id for o in
                                              (*ev.observations, *ev.duration.observations) if o.source.chunk_id})
                                               for ev in row.evidence.requirements}}
        return groups

    with (patch.object(job_matcher, "_load_vector_store", return_value=store),
          patch.object(job_matcher, "_retrieve_chunks", side_effect=lambda store, query, k: ranked[:k]),
          patch.object(job_matcher, "select_supplements", partial(job_matcher.select_supplements,
                                                                  single_gap=variant != "expansion_all_gaps")),
          patch.object(job_matcher, "rank_candidates", side_effect=capture)):
        result = job_matcher.match_job_description(case["query"], retrieval_k=depth, top_k_candidates=case["limit"],
                                                   requirements=requirements, expand_evidence=expand)
    if not result["success"]:
        raise ValueError(f"Diagnostic query failed: {case['id']}, {variant}")
    views = {group: [item["candidate_id"] for item in rows] for group, rows in result["ranking"]["groups"].items()}
    views["combined"] = [item["candidate_id"] for item in result["top_matches"]]
    by_chunk = {row["metadata"]["chunk_id"]: row["metadata"]["document_id"] for row in ranked}
    linked = all(by_chunk.get(chunk) == key for key, row in assessed.items()
                 for ids in row["citations"].values() for chunk in ids)
    return {"chunks": result["ranking"]["retrieved_chunks"], "discovered": initial, "assessed": assessed,
            "views": views, "source_isolation": linked, "expansion": result.get("evidence_expansion"),
            "metrics": {key: {name: values[name] for name in METRICS}
                        for key in ("combined", "supported")
                        for values in [ranking_metrics(case["labels"], views[key], key)]}}


def comparisons(case, requirements, store, chunks):
    outcomes = {mode: observation(case, requirements, store, chunks, mode) for mode in VARIANTS}
    if not all(row["source_isolation"] for row in outcomes.values()):
        raise ValueError(f"Source isolation failed in {case['id']}")
    baseline = outcomes["depth40"]
    for mode in ("expansion", "expansion_all_gaps"):
        expanded = outcomes[mode]
        if baseline["discovered"] != expanded["discovered"]:
            raise ValueError(f"Discovery changed in {case['id']} ({mode})")
        if any(baseline["assessed"][key]["semantic"] != row["semantic"] for key, row in expanded["assessed"].items()):
            raise ValueError(f"Semantic scoring changed in {case['id']} ({mode})")
        if expanded != observation(case, requirements, store, chunks, mode):
            raise ValueError(f"Expansion was nondeterministic in {case['id']} ({mode})")
        bounds = expanded["expansion"]
        if bounds and (bounds["supplemental_chunks"] > bounds["supplement_budget"]
                       or bounds["considered_candidates"] > bounds["candidate_limit"]
                       or bounds["received_lookahead_chunks"] > bounds["requested_lookahead_chunks"]
                       or expanded["chunks"] + bounds["supplemental_chunks"] > bounds["max_evidence_chunks"]):
            raise ValueError(f"Expansion exceeded its budget in {case['id']} ({mode})")
    return outcomes


def count_correctness(cases, reports, *, key="expansion"):
    false = negatives = contaminated = supported = status_mismatches = group_mismatches = 0
    for case in cases:
        assessed = reports[case["id"]][key]["assessed"]
        for label in case["labels"]:
            row = assessed.get(label["document_id"], {})
            for criterion, expected in label["statuses"].items():
                observed = row.get("mandatory", {}).get(criterion)
                if expected != "supported":
                    negatives += 1
                    false += observed == "supported"
                status_mismatches += observed != expected
            group_mismatches += row.get("group") != label["group"]
            if row.get("group") == "supported":
                supported += 1
                contaminated += label["group"] != "supported"
    return {"false_mandatory_support": false, "negative_assessments": negatives,
            "supported_group_contamination": contaminated, "supported_assessments": supported,
            "mandatory_mismatches": status_mismatches, "group_mismatches": group_mismatches}


def time_searches(cases):
    import job_matcher
    from requirements_model import parse_requirements

    load = job_matcher.load_embeddings
    results = {variant: [] for variant in VARIANTS}
    for i, case in enumerate(cases):
        requirements = case.get("requirements") or parse_requirements(case["query"])
        order = list(VARIANTS)
        for variant in order[i % len(order):] + order[:i % len(order)]:
            depth, expand = VARIANTS[variant]
            calls = 0

            def measured_load(revision):
                encoder, resolved = load(revision)

                def embed_query(text):
                    nonlocal calls
                    calls += 1
                    return encoder.embed_query(text)

                return SimpleNamespace(embed_query=embed_query), resolved

            with (patch.object(job_matcher, "load_embeddings", measured_load),
                  patch.object(job_matcher, "select_supplements", partial(job_matcher.select_supplements,
                                                                          single_gap=variant != "expansion_all_gaps"))):
                start = perf_counter_ns()
                result = job_matcher.match_job_description(case["query"], retrieval_k=depth,
                                                           requirements=requirements, expand_evidence=expand)
                elapsed = perf_counter_ns() - start
            if not result["success"] or calls != 1:
                raise ValueError("Unexpected timed matcher failure or inference count")
            results[variant].append({"case": case["id"], "elapsed_ms": elapsed / 1_000_000, "inference_calls": calls,
                                     "initial_chunks": result["ranking"]["retrieved_chunks"],
                                     "supplemental_chunks": result.get("evidence_expansion", {}).get("supplemental_chunks", 0)})
    return {variant: {"observations": rows, "n": len(rows),
                      "median_ms": statistics.median(row["elapsed_ms"] for row in rows),
                      "min_ms": min(row["elapsed_ms"] for row in rows), "max_ms": max(row["elapsed_ms"] for row in rows)}
            for variant, rows in results.items()}


def main():
    os.environ.update(m5a.OFFLINE)
    from requirements_model import Requirements, parse_requirements
    from vector_store import load_query_embeddings, open_vector_store

    started = datetime.now(UTC).isoformat()
    evidence_paths = (m5a.REPORT, m5a.ROOT / "docs/evidence/m5b-performance.json", m5a.PREVIOUS)
    inputs = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in evidence_paths}
    before = m5a.index_bytes()
    baseline_artifact = json.loads(m5a.REPORT.read_bytes())
    if before != baseline_artifact["index_sha256_before_and_after"]:
        raise ValueError("Active generation artifacts differ from M5A")
    store = open_vector_store()
    encoder, revision = load_query_embeddings(store.manifest["model_revision"])
    frozen, frozen_sha = _load_frozen()
    historical, _ = _historical_cases(store._rows)
    c11, = (case for case in frozen["scenarios"] if case["id"] == "C11")
    clarification = json.loads((m5a.ROOT / "evaluation_data/m3g_clarified_historical.json").read_bytes())["scenarios"]
    clarified = [{"id": case["id"], "query": case["query"], "limit": 10, "requirements": project_approved(case),
                  "labels": next(row["labels"] for row in historical if row["id"] == case["original_id"])}
                 for case in clarification]
    live = {}
    for case in [*historical, c11, *clarified]:
        requirements = case.get("requirements") or parse_requirements(case["query"])
        if case is c11 and requirements != Requirements.from_payload(baseline_artifact["coverage"]["c11"]["requirements"]):
            raise ValueError("Frozen C11 requirements differ from M5A")
        chunks = store.search(encoder.embed_query(case["query"]), store.manifest["chunk_count"] if case is c11 else 80)
        live[case["id"]] = comparisons(case, requirements, store, chunks)
        if case is c11:
            archive = json.loads(m5a.PREVIOUS.read_bytes())["c11"]
            target = archive["document_id"]
            passage, = archive["indexed_chunk_ids"]
            position, = (i for i, row in enumerate(chunks, 1) if row["metadata"]["chunk_id"] == passage
                         and row["metadata"]["document_id"] == target and archive["passage"] in row["text"])
            first = observation(case, requirements, store, chunks, "depth40")["assessed"][target]
            at_51 = observation(case, requirements, store, chunks, "depth60", depth_override=position)["assessed"][target]
            final = live["C11"]["expansion"]["assessed"][target]
            old = archive["baseline"]["expected_documents"][target]
            if (position != archive["retrieval_position"] or first["mandatory"]["skill:python"] != "uncertain"
                    or (first["group"], first["group_rank"]) != (old["group"], old["full_group_rank"])
                    or at_51["mandatory"]["skill:python"] != "supported"
                    or passage not in at_51["citations"]["skill:python"]):
                raise ValueError("C11 depth-40 evidence or passage rank differs from the archive")
            c11_report = {"document_id": target, "qualifying_chunk_id": passage, "rank": position,
                          "query": case["query"], "requirements": requirements.to_payload(),
                          "at_40": first, "at_first_qualifying_depth": at_51, "expanded": final,
                          "expanded_all_gaps": live["C11"]["expansion_all_gaps"]["assessed"][target],
                          "recovered": final["mandatory"]["skill:python"] == "supported"
                          and passage in final["citations"]["skill:python"]}

    controlled_cases = [case for case in frozen["scenarios"] if case["kind"] == "controlled"]
    controls = {case["id"]: comparisons(case, parse_requirements(case["query"]), store, _controlled_chunks(case))
                for case in controlled_cases}
    fixtures = list(targeted_cases())
    targeted = {case["id"]: comparisons(case, parse_requirements(case["query"]), store, chunks)
                for case, chunks in fixtures}
    gates = {"frozen_baseline": count_correctness(controlled_cases, controls, key="depth40"),
             "frozen_expansion": count_correctness(controlled_cases, controls),
             "frozen_expansion_all_gaps": count_correctness(controlled_cases, controls, key="expansion_all_gaps"),
             "targeted_expansion": count_correctness([case for case, _ in fixtures], targeted),
             "targeted_expansion_all_gaps": count_correctness([case for case, _ in fixtures], targeted,
                                                            key="expansion_all_gaps"),
             "determinism_discovery_isolation_semantics_and_budgets": True}
    historical_metrics = {mode: {view: statistics.mean(live[row["id"]][mode]["metrics"][view]["recall@10"]["value"]
                                                       for row in historical)
                                 for view in ("combined", "supported")} for mode in VARIANTS}
    targeted_gate = gates["targeted_expansion"]
    prior_gates = json.loads(m5a.PREVIOUS.read_bytes())["frozen_gates"]
    preserved = all(gates["frozen_expansion"][key] == prior_gates[archived]["numerator"]
                    and gates["frozen_expansion"][denominator] == prior_gates[archived]["denominator"]
                    for key, archived, denominator in (
                        ("false_mandatory_support", "false_mandatory_support", "negative_assessments"),
                        ("supported_group_contamination", "supported_contamination", "supported_assessments")))
    correctness = (c11_report["recovered"] and preserved and gates["frozen_baseline"] == gates["frozen_expansion"]
                   and all(targeted_gate[key] == 0 for key in ("false_mandatory_support", "supported_group_contamination",
                                                              "mandatory_mismatches", "group_mismatches")))
    relevance = all(live[row["id"]]["expansion"]["metrics"][view]["recall@10"]["value"]
                    >= live[row["id"]]["depth40"]["metrics"][view]["recall@10"]["value"]
                    for row in historical for view in ("combined", "supported"))
    timings = time_searches([c11, historical[0], historical[2], clarified[1]])
    if before != m5a.index_bytes() or any(hashlib.sha256(path.read_bytes()).hexdigest() != inputs[path.name]
                                         for path in evidence_paths):
        raise ValueError("Index or earlier evidence changed")
    source = ("scripts/evaluate_m5c.py", "evidence_expansion.py", "job_matcher.py", "vector_store.py",
              "requirements_model.py", "candidate_evidence.py", "scoring_policy.py", "candidate_ranking.py",
              "evaluation_data/m3g_clarified_historical.json", "evaluation_data/golden_dataset.json")
    result = {"schema_version": 1, "started_utc": started, "assessment_reference_date": date.today().isoformat(),
              "source_commit": _git("rev-parse", "HEAD").decode().strip(),
              "environment": m5a.environment(), "frozen_sha256_lf": frozen_sha, "prior_artifact_sha256": inputs,
              "source_sha256_lf": {name: hashlib.sha256((m5a.ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                                   for name in source},
              "model_revision": revision, "index": store.manifest, "index_sha256_before_and_after": before,
              "historical_macro_recall_at_10": historical_metrics, "c11": c11_report, "live_cases": live,
              "frozen_controlled_cases": controls, "targeted_cases": targeted, "gates": gates,
              "correctness_gates_pass": correctness, "historical_recall_nonregression": relevance,
              "case_expected_ids": {case["id"]: [label["document_id"] for label in case["labels"]]
                                    for case in [*historical, c11, *clarified]},
              "warm_latency": timings,
              "methodology": "Single cached vector per correctness query. Independent warmed end-to-end matcher measurements, one embedding per timed request. Historical relevance labels are not eligibility judgments."}
    REPORT.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                      encoding="utf-8", newline="\n")
    print(f"C11 passage at {c11_report['rank']}, recovered={c11_report['recovered']}. Correctness gates passed={correctness}.")


if __name__ == "__main__":
    main()
