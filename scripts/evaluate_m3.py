"""Run the frozen M3F evaluation against the active read-only synthetic index."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

from scripts.m3_metrics import combine, measure, quality_metrics, ranking_metrics

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation_data/m3f_scenarios.json"
REPORT = ROOT / "docs/evidence/m3f-evaluation.json"
BASE = "7ade27829f822c8c595b8f1c12b701a5d97fac56"
VIEWS = ("supported", "evidence_review", "combined")
SOURCE_FILES = ("job_matcher.py", "requirements_model.py", "skill_mentions.py", "candidate_evidence.py",
                "scoring_policy.py", "candidate_ranking.py", "vector_store.py", "evaluation.py",
                "scripts/evaluate_m3.py", "scripts/m3_metrics.py")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git(*args: str) -> bytes:
    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError("Git is required to identify the source tree")
    return subprocess.check_output([git, *args], cwd=ROOT)  # noqa: S603 - Local Git and fixed repository queries.


def _load_frozen() -> tuple[dict, str]:
    raw = DATASET.read_bytes().replace(b"\r\n", b"\n")
    dataset = json.loads(raw)
    scenarios = dataset["scenarios"]
    if (dataset["schema_version"] != 1 or len(scenarios) < 60
            or len({row["id"] for row in scenarios}) != len(scenarios)):
        raise ValueError("Invalid M3F scenario set")
    for case in scenarios:
        labels = case["labels"]
        if len({row["document_id"] for row in labels}) != len(labels):
            raise ValueError("Duplicate document judgment")
        for label in labels:
            source = Path(label["source"])
            if source.is_absolute() or source.drive or ".." in source.parts or label["document_id"] != digest(label["source"]):
                raise ValueError("Invalid frozen source identity")
            if case["kind"] == "corpus":
                text = (ROOT / "resumes" / source).read_text(encoding="utf-8")
                if not all(quote in text for quote in label["excerpt"].split(" | ")):
                    raise ValueError("Frozen excerpt does not resolve to the synthetic source")
    return dataset, hashlib.sha256(raw).hexdigest()


def _controlled_chunks(case: dict) -> list[dict]:
    result = []
    for item in case["chunks"]:
        source, section, ordinal = item["source"], item["section"], item["ordinal"]
        doc = digest(source)
        result.append({"text": item["text"], "relevance": item["relevance"],
                       "metadata": {"document_id": doc, "chunk_id": digest(json.dumps([doc, section, ordinal])),
                                    "resume_path": source, "chunk_index": ordinal, "section": section,
                                    "candidate_name": item["name"], "experience_years": item["years"], "skills": ""}})
    return result


def _historical_cases(catalog: list[dict]) -> tuple[list[dict], dict]:
    from evaluation import load_golden_dataset, load_job_description

    names = {}
    for row in catalog:
        entry = row["metadata"]
        names.setdefault(entry["candidate_name"], set()).add(entry["document_id"])

    def lookup(name):
        identifier, = names[name]
        return identifier

    inputs = load_golden_dataset()
    cases = [{"id": item["job_id"], "category": "historical", "kind": "historical", "limit": 10,
              "query": load_job_description(item["job_description_file"]),
              "labels": [{"document_id": lookup(name), "group": None, "relevant": True, "statuses": {}}
                         for name in item["expected_candidates"]]} for item in inputs]
    saved = (ROOT / "docs/evidence/baseline/evaluation.txt").read_text(encoding="utf-16")
    chroma = {job: {"top_5": [lookup(name) for name in order.split(", ")], "latency_seconds": float(seconds)}
              for job, seconds, order in re.findall(r"- (\w+) \(ok, ([\d.]+)s\)\n  expected: .*\n  retrieved top 5: (.*)", saved)}
    faiss = json.loads((ROOT / "docs/evidence/faiss-evaluation.json").read_bytes())
    archived = {"chroma_metrics": {name: float(value) for name, value in re.findall(
        r"^- (Top-1 hit rate|Top-3 hit rate|Top-5 recall|Top-10 recall|Average matching latency): ([\d.]+)", saved, re.M)},
        "chroma": chroma, "faiss": {}}
    for key in ("first_pass", "repeat_pass"):
        archive = faiss[key]
        archived["faiss"][key] = {"metrics": {k: v for k, v in archive.items() if k != "per_job_results"},
                                    "jobs": {row["job_id"]: {"combined": [lookup(name) for name in row["retrieved_candidates"]],
                                                             "latency_seconds": row["latency_seconds"]}
                                             for row in archive["per_job_results"]}}
    return cases, archived


def _capture_m3(case: dict, source, retrieve) -> tuple[dict, list[dict]]:
    import job_matcher
    from candidate_ranking import rank_candidates
    from requirements_model import parse_requirements
    from scoring_policy import build_scoring_plan

    query = case["query"]
    depth = 50 if case["kind"] == "historical" else job_matcher.DEFAULT_RETRIEVAL_K
    collected = []
    retrieval_seconds = 0.0

    def capture_chunks(store, text, limit):
        nonlocal retrieval_seconds
        start = perf_counter()
        collected.extend(retrieve(text, limit))
        retrieval_seconds = perf_counter() - start
        return collected

    def match(retriever):
        rows = {}

        def capture_groups(pool):
            groups = rank_candidates(pool)
            for group, candidates in groups.items():
                for item in candidates:
                    candidate = item.candidate
                    cited = sorted({observation.source.chunk_id
                                    for requirement in item.evidence.requirements
                                    for observation in (*requirement.observations, *requirement.duration.observations)
                                    if observation.source.chunk_id})
                    rows[candidate.candidate_id] = {
                        "group": group, "score": item.assessment.score, "citation_chunk_ids": cited,
                        "mandatory": {record.criterion.identifier: record.status for record in item.assessment.mandatory},
                    }
            return groups

        with (patch.object(job_matcher, "_load_vector_store", return_value=source),
              patch.object(job_matcher, "_retrieve_chunks", side_effect=retriever),
              patch.object(job_matcher, "rank_candidates", side_effect=capture_groups)):
            result = job_matcher.match_job_description(query, top_k_candidates=case["limit"], retrieval_k=depth)
        return result, rows

    start = perf_counter()
    result, assessed = match(capture_chunks)
    seconds = perf_counter() - start
    repeated, repeated_assessed = match(lambda *_: list(reversed(collected)))
    plan = build_scoring_plan(parse_requirements(query))
    criteria = sorted(({"id": item.identifier, "priority": item.priority, "minimum_months": item.minimum_months,
                        "scope": item.scope} for item in plan.criteria), key=lambda row: row["id"])
    labels = {item["document_id"]: item for item in case["labels"]}
    documents = {}
    for chunk in collected:
        meta = chunk["metadata"]
        documents.setdefault(meta["document_id"], []).append(chunk)
    retrieved = {}
    for identifier, chunks in documents.items():
        passages = [" ".join(chunk["text"].split()) for chunk in chunks]
        label = labels.get(identifier, {})
        excerpts = label.get("excerpt", "").split(" | ") if "excerpt" in label else []
        retrieved[identifier] = {"chunk_ids": [chunk["metadata"]["chunk_id"] for chunk in chunks],
                                 "all_label_excerpts_present": all(any(" ".join(e.split()) in p for p in passages)
                                                                   for e in excerpts) if excerpts else None}
    ranking = result.get("ranking", {})
    views = {group: [row["candidate_id"] for row in ranking.get("groups", {}).get(group, [])]
             for group in ("supported", "evidence_review", "clarification")}
    views["combined"] = [row["candidate_id"] for row in result["top_matches"]]
    return {"criteria": criteria, "unresolved": {item.identifier for item in plan.unresolved_requirements},
            "clarification": bool(result.get("requirements_for_clarification")),
            "deterministic": result == repeated and assessed == repeated_assessed,
            "views": views, "counts": ranking.get("counts"), "retrieval_depth": depth,
            "retrieved_chunks": len(collected), "retrieved": retrieved, "assessed": assessed,
            "ranking_status": ranking.get("status"), "error": (result.get("error") or {}).get("code"),
            "matcher_seconds": seconds, "retrieval_seconds": retrieval_seconds,
            "matching_without_retrieval_seconds": max(0.0, seconds - retrieval_seconds)}, collected


def _m2_worker(requests: list[dict]) -> dict:
    """Runs in a clean subprocess with only the archive's source on its import path."""
    import job_matcher

    answered = {}
    original_public = job_matcher._public_candidate

    def identify(candidate, requirements):
        row = original_public(candidate, requirements)
        return {"document_id": digest(candidate["resume_path"]), "legacy_eligible": row["eligible"],
                "score": row["match_score"], "legacy_passed": row["passed_requirements"],
                "legacy_failed": row["failed_requirements"]}

    for item in requests:
        with (patch.object(job_matcher, "_load_vector_store", return_value=None),
              patch.object(job_matcher, "_retrieve_chunks", return_value=item["chunks"]),
              patch.object(job_matcher, "_public_candidate", side_effect=identify)):
            start = perf_counter()
            result = job_matcher.match_job_description(item["query"], top_k_candidates=item["limit"], retrieval_k=item["depth"])
            seconds = perf_counter() - start
        answered[item["id"]] = {"rows": result["top_matches"], "replay_seconds": seconds,
                                "legacy_requirements": job_matcher.extract_job_requirements(item["query"]),
                                "structured_requirements": None, "structured_assessment": None,
                                "supported_group": None, "evidence_review_group": None, "clarification": None,
                                "error": (result.get("error") or {}).get("code")}
    return answered


def _run_m2(requests: list[dict]) -> tuple[dict, str | None]:
    try:
        paths = [name for name in _git("ls-tree", "--name-only", BASE).decode().splitlines() if name.endswith(".py")]
        archive = _git("archive", "--format=zip", BASE, "--", *paths)
        with (TemporaryDirectory(prefix="itm-m3f-m2-") as folder, ZipFile(io.BytesIO(archive)) as sources):
            for name in paths:
                (Path(folder) / name).write_bytes(sources.read(name))
            # The evaluation helpers are copied; application module resolution is local to the M2 archive.
            scripts = Path(folder) / "scripts"
            scripts.mkdir()
            for name in ("evaluate_m3.py", "m3_metrics.py"):
                (scripts / name).write_bytes((ROOT / "scripts" / name).read_bytes())
            worker = ("import json,sys; sys.path.insert(0, '.'); from scripts.evaluate_m3 import _m2_worker; "
                      "print(json.dumps(_m2_worker(json.load(sys.stdin))))")
            proc = subprocess.run([sys.executable, "-I", "-B", "-c", worker], cwd=folder,  # noqa: S603 - Fixed worker code and trusted local Python.
                                  input=json.dumps(requests).encode(), capture_output=True, check=False, timeout=180)
            if proc.returncode:
                return {}, f"Isolated M2 subprocess exited with code {proc.returncode}."
            return json.loads(proc.stdout), None
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}, "Could not prepare or execute the isolated M2 source archive."


def _assess_case(case: dict, observed: dict, legacy: dict | None) -> dict:
    labels = case["labels"]
    relevant = {label["document_id"] for label in labels if label["relevant"]}
    counts, findings = ({}, []) if case["kind"] == "historical" else quality_metrics(case, observed)
    if observed["error"]:
        findings.append({"cause": "retrieval_coverage", "check": "matcher_error", "code": observed["error"]})
        if counts:
            counts["scenario_pass"] = measure(0, 1)
    views = {name: ranking_metrics(labels, observed["views"][name], name) for name in VIEWS}
    if legacy is not None:
        old_ids = [row["document_id"] for row in legacy["rows"]]
        legacy["combined_metrics"] = ranking_metrics(labels, old_ids, "combined")
        judged_review = {label["document_id"] for label in labels if label["group"] == "evidence_review"}
        observed_review = judged_review.intersection(old_ids)
        legacy["legacy_eligible_among_expected_review"] = measure(
            sum(row["legacy_eligible"] for row in legacy["rows"] if row["document_id"] in observed_review), len(observed_review),
        )
    observed["unresolved"] = sorted(observed["unresolved"], key=lambda value: value or "")
    observed["expected_relevant_present"] = sorted(relevant.intersection(observed["retrieved"]))
    observed["expected_relevant_missing"] = sorted(relevant.difference(observed["retrieved"]))
    expected = {key: val for key, val in case.items() if key != "chunks"}
    return {"expected": expected, "m3": observed, "m2": legacy,
            "m3_ranking_metrics": views, "m3_quality_metrics": counts, "findings": findings}


def _aggregate(cases: list[dict]) -> dict:
    times = [row["m3"]["matcher_seconds"] for row in cases]
    legacy = [row["m2"] for row in cases if row["m2"] is not None]
    return {"scenario_count": len(cases), "m3_views": {view: combine([row["m3_ranking_metrics"][view] for row in cases]) for view in VIEWS},
            "m3_quality": combine([row["m3_quality_metrics"] for row in cases]),
            "m2_combined": combine([row["combined_metrics"] for row in legacy]) if legacy else None,
            "m2_quality": combine([{"legacy_eligible_among_expected_review": row["legacy_eligible_among_expected_review"]}
                                   for row in legacy]) if legacy else None,
            "latency": {"m3_matcher_mean_seconds": mean(times), "m3_matcher_median_seconds": median(times),
                        "m3_matcher_worst_seconds": max(times),
                        "m3_without_retrieval_mean_seconds": mean(row["m3"]["matching_without_retrieval_seconds"] for row in cases),
                        "m2_replay_mean_seconds": mean(row["replay_seconds"] for row in legacy) if legacy else None}}


def _historical_deltas(cases: list[dict], archives: dict) -> dict:
    comparison = {}
    for case in cases:
        expected, current, baseline = case["expected"], case["m3"], case["m2"]
        if expected["kind"] != "historical":
            continue
        job = expected["id"]
        relevant = {label["document_id"] for label in expected["labels"]}
        old_ids = [row["document_id"] for row in baseline["rows"]] if baseline else None
        comparison[job] = {
            "relevant_retrieved": len(relevant.intersection(current["retrieved"])),
            "relevant_total": len(relevant),
            "relevant_missing_from_combined": sorted(relevant.difference(current["views"]["combined"])),
            "m2_matches_archived_faiss_top_10": (old_ids == archives["faiss"]["repeat_pass"]["jobs"][job]["combined"]
                                               if old_ids is not None else None),
            "m3_matches_archived_chroma_top_5": current["views"]["combined"][:5] == archives["chroma"][job]["top_5"],
        }
    return comparison


def _simulated_case_gates(cases: list[dict]) -> dict:
    controlled = [row for row in cases if row["expected"]["kind"] == "controlled"]
    quality = combine([row["m3_quality_metrics"] for row in controlled])
    ranking = [row for row in controlled if row["expected"]["category"] == "ranking"]
    clarity = [row for row in controlled if row["expected"]["category"] == "clarification"]
    ranking_pass = combine([row["m3_quality_metrics"] for row in ranking])["scenario_pass"]
    clarity_pass = combine([row["m3_quality_metrics"] for row in clarity])["clarification_correct"]
    return {"false_mandatory_support": {"passed": quality["false_mandatory_support"]["value"] == 0,
                                       **quality["false_mandatory_support"]},
            "supported_contamination": {"passed": quality["supported_contamination"]["value"] == 0,
                                        **quality["supported_contamination"]},
            "ranking_and_identity": {"passed": ranking_pass["value"] == 1, **ranking_pass},
            "explicit_clarification": {"passed": clarity_pass["value"] == 1, **clarity_pass}}


def main() -> None:
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      PYTHON_DOTENV_DISABLED="1", TOKENIZERS_PARALLELISM="false")
    from vector_store import load_embeddings, open_vector_store

    dataset, checksum = _load_frozen()
    started = datetime.now(UTC).isoformat()
    start = perf_counter()
    store = open_vector_store(ROOT / "faiss_index")
    revision = store.manifest["model_revision"]
    if not revision:
        raise ValueError("A pinned cached model revision is required for comparison")
    embedder, resolved_revision = load_embeddings(revision)
    if resolved_revision != revision:
        raise ValueError("Cached model revision differs from the FAISS generation")
    initialization_seconds = perf_counter() - start
    # Metadata is the validated catalog for the historical name-to-ID mapping, not a retrieval result.
    historical, archived = _historical_cases(store._rows)
    observed, baseline_inputs = {}, []
    for scenario in [*dataset["scenarios"], *historical]:
        if scenario["kind"] == "controlled":
            frozen_chunks = _controlled_chunks(scenario)

            def retrieve(_query, k, chunks=frozen_chunks):
                return chunks[:k]
        else:
            def retrieve(query, k):
                return store.search(embedder.embed_query(query), k)

        result, chunks = _capture_m3(scenario, store, retrieve)
        observed[scenario["id"]] = result
        baseline_inputs.append({"id": scenario["id"], "query": scenario["query"], "limit": scenario["limit"],
                                "depth": result["retrieval_depth"], "chunks": chunks})
    baseline, baseline_error = _run_m2(baseline_inputs)
    cases = [_assess_case(scenario, observed[scenario["id"]], baseline.get(scenario["id"]))
             for scenario in [*dataset["scenarios"], *historical]]
    report = {"schema_version": 1, "started_at_utc": started,
              "source_head": _git("rev-parse", "HEAD").decode().strip(),
              "source_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
              "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_FILES},
              "dataset_version": dataset["dataset_version"], "dataset_sha256": checksum,
              "label_method": dataset["label_method"], "policy_version": "2.0",
              "baseline_commit": BASE, "baseline_error": baseline_error,
              "baseline_method": "Isolated committed M2 source with byte-equivalent captured synthetic retrieval payloads; no index or encoder access in the subprocess.",
              "index": store.manifest, "initialization_seconds": initialization_seconds,
              "runtime": {"python": platform.python_version(), "os": platform.system(), "os_version": platform.version(),
                          "architecture": platform.machine(), "sqlite": sqlite3.sqlite_version,
                          "packages": {name: importlib.metadata.version(name) for name in (
                              "faiss-cpu", "numpy", "torch", "transformers", "sentence-transformers", "langchain-huggingface",
                          )}},
              "retrieval_config": {"corpus_chunks": 40, "historical_chunks": 50, "historical_top_k": 10,
                                   "controlled_chunks": "Frozen fixture ranks and relevance; no embedding search"},
              "limitations": ["Synthetic cases and partial corpus judgments cannot establish general hiring accuracy.",
                              "M3 timings share a loaded, offline model and index; M2 replay timings exclude retrieval and process startup.",
                              "Reversal determinism checks matching for fixed chunks, independent of embedding or FAISS reproducibility.",
                              "Unjudged corpus results are not negative labels. Archived historical labels contain positives only."],
              "corpus_documents": {chunk["metadata"]["document_id"]: chunk["metadata"]["resume_path"] for chunk in store._rows},
              "metric_definitions": "docs/m3f-evaluation.md", "historical_archive_comparison": archived,
              "historical_deltas": _historical_deltas(cases, archived),
              "controlled_acceptance_gates": _simulated_case_gates(cases),
              "summary": {kind: _aggregate([case for case in cases if case["expected"]["kind"] == kind])
                          for kind in ("corpus", "controlled", "historical")},
              "categories": {
                  kind: {name: _aggregate([row for row in cases if row["expected"]["kind"] == kind
                                           and row["expected"]["category"] == name])
                         for name in sorted({row["category"] for row in dataset["scenarios"] if row["kind"] == kind})}
                  for kind in ("corpus", "controlled")
              },
              "cases": []}
    head = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False).removesuffix("[]\n}")
    case_lines = ",\n".join("    " + json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) for row in cases)
    REPORT.write_bytes((head + "[\n" + case_lines + "\n  ]\n}\n").encode("utf-8"))
    print(f"Evaluated {len(cases)} scenarios and wrote {REPORT.relative_to(ROOT)}")
    print("Finding checks:", dict(Counter(item["cause"] for case in cases for item in case["findings"])))
    print("M2 results:", len(baseline), baseline_error or "complete")


if __name__ == "__main__":
    main()
