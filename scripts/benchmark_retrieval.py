"""Measure the offline matcher and retrieval coverage without changing the active index."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import statistics
import subprocess
import sys
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import UTC, date, datetime
from functools import wraps
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from scripts.evaluate_m3 import ROOT, _git, _historical_cases, _load_frozen
from scripts.m3_metrics import ranking_metrics

REPORT = ROOT / "docs/evidence/m5a-baseline.json"
PREVIOUS = ROOT / "docs/evidence/m3g1-evaluation.json"
DEPTHS = (20, 40, 50, 60, 80, 100)
ANCHOR = "python_backend"
DISTINCT = ("full_stack", "devops_platform", "data_engineer")
BOOTSTRAPS = 3
METRICS = ("hit@1", "hit@10", "recall@10", "relevant_documents@10", "mrr")
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}


class Timer:
    """Track nested wall time, including repeated calls to the same phase."""

    def __init__(self, clock=perf_counter_ns):
        self.clock = clock
        self.stack = []
        self.phases = defaultdict(lambda: {"calls": 0, "inclusive_ns": 0, "exclusive_ns": 0})

    @contextmanager
    def phase(self, name):
        self.stack.append(0)
        start = self.clock()
        try:
            yield
        finally:
            elapsed = self.clock() - start
            children = self.stack.pop()
            if self.stack:
                self.stack[-1] += elapsed
            totals = self.phases[name]
            totals["calls"] += 1
            totals["inclusive_ns"] += elapsed
            totals["exclusive_ns"] += elapsed - children

    def wrap(self, name, function):
        @wraps(function)
        def measured(*args, **kwargs):
            with self.phase(name):
                return function(*args, **kwargs)
        return measured


def _windows_memory(*, process):
    import ctypes as ct
    from ctypes import wintypes as wt

    if process:
        class Counters(ct.Structure):
            _fields_ = [("size", wt.DWORD), ("faults", wt.DWORD), ("peak", ct.c_size_t),
                        ("rss", ct.c_size_t), ("other", ct.c_size_t * 6)]

        data = Counters(size=ct.sizeof(Counters))
        current = ct.windll.kernel32.GetCurrentProcess
        current.restype = wt.HANDLE
        info = ct.windll.psapi.GetProcessMemoryInfo
        info.argtypes = (wt.HANDLE, ct.POINTER(Counters), wt.DWORD)
        return int(data.peak) if info(current(), ct.byref(data), data.size) else None

    class Memory(ct.Structure):
        _fields_ = [("size", wt.DWORD), ("load", wt.DWORD), ("total", ct.c_uint64),
                    ("available", ct.c_uint64), ("other", ct.c_uint64 * 5)]

    data = Memory(size=ct.sizeof(Memory))
    status = ct.windll.kernel32.GlobalMemoryStatusEx
    status.argtypes = (ct.POINTER(Memory),)
    return (int(data.total), int(data.available)) if status(ct.byref(data)) else (None, None)


def _peak_rss() -> int | None:
    if sys.platform == "win32":
        return _windows_memory(process=True)
    if sys.platform == "linux" or sys.platform == "darwin":
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss * (1 if sys.platform == "darwin" else 1024))
    return None


def environment() -> dict:
    cpu = platform.processor() or None
    total = available = None
    if sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        except OSError:
            pass
        total, available = _windows_memory(process=False)
    elif sys.platform == "linux":
        cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
        memory = {k: int(v.split()[0]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                  for k, _, v in [line.partition(":")] if k in {"MemTotal", "MemAvailable"}}
        total, available = memory.get("MemTotal"), memory.get("MemAvailable")
    packages = ("faiss-cpu", "numpy", "torch", "sentence-transformers", "transformers", "huggingface-hub",
                "langchain-huggingface", "langgraph", "streamlit")
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"os": platform.system(), "os_release": platform.release(), "os_version": platform.version(),
            "architecture": platform.machine(), "python": platform.python_version(), "cpu": cpu.strip() if cpu else None,
            "logical_cores": os.cpu_count(), "ram_total_bytes": total, "ram_available_bytes": available,
            "sqlite": sqlite3.sqlite_version, "packages": versions, "execution": "CPU", "offline": True}


def measure_match(query, query_id, sample_type):
    import job_matcher as matcher
    import vector_store as store

    timer = Timer()
    load = timer.wrap("embedding_initialization", matcher.load_embeddings)
    read = Path.read_bytes
    metadata = {}

    def load_embeddings(*args, **kwargs):
        encoder, revision = load(*args, **kwargs)
        metadata["model_revision"] = revision
        return SimpleNamespace(embed_query=timer.wrap("query_embedding", encoder.embed_query)), revision

    def read_bytes(path):
        if path.name == store.VECTORS:
            with timer.phase("vector_bytes_read"):
                return read(path)
        return read(path)

    open_store = timer.wrap("index_open", matcher._load_vector_store)

    def load_store(path):
        opened = open_store(path)
        metadata["generation_id"] = opened.manifest["generation_id"]
        return opened

    targets = (
        (store, "_validate", "generation_validation"),
        (store, "_digest", "artifact_hashing"),
        (store, "_read_metadata", "sqlite_metadata"),
        (store.VectorStore, "__init__", "faiss_construction"),
        (store.VectorStore, "search", "vector_search"),
        (matcher, "_retrieve_chunks", "retrieval"),
        (matcher, "aggregate_candidates", "candidate_aggregation"),
        (matcher, "assess_candidate_evidence", "evidence_assessment"),
        (matcher, "score_candidate", "scoring"),
        (matcher, "rank_candidates", "ranking"),
        (matcher, "_ranking_payload", "ranking_payload"),
    )
    with ExitStack() as stack:
        for owner, attr, phase in targets:
            stack.enter_context(patch.object(owner, attr, timer.wrap(phase, getattr(owner, attr))))
        stack.enter_context(patch.object(matcher, "_load_vector_store", load_store))
        stack.enter_context(patch.object(matcher, "load_embeddings", load_embeddings))
        stack.enter_context(patch.object(Path, "read_bytes", read_bytes))
        with timer.phase("matcher"):
            result = matcher.match_job_description(query)
    if not result["success"]:
        raise RuntimeError("Valid synthetic query failed during measured production call")
    ranking = result["ranking"]
    return {"query_id": query_id, "sample_type": sample_type, **metadata, "ranking_status": ranking["status"],
            "chunks": ranking["retrieved_chunks"], "candidates": ranking["assessed_candidates"],
            "process_peak_rss_bytes": _peak_rss(), "phases": dict(timer.phases)}


def worker(mode):
    from evaluation import load_golden_dataset, load_job_description

    queries = {row["job_id"]: load_job_description(row["job_description_file"]) for row in load_golden_dataset()}
    requests = ([(ANCHOR, "fresh_process_first_match")] if mode == "fresh" else
                [(ANCHOR, "panel_first_match"), *[(ANCHOR, "same_query_repeat")] * 3,
                 *((name, "distinct_query") for name in DISTINCT)])
    return [measure_match(queries[name], name, kind) for name, kind in requests]


def run_worker(mode):
    start = perf_counter_ns()
    result = subprocess.run(  # noqa: S603 - Same interpreter and fixed local module.
        [sys.executable, "-B", "-m", "scripts.benchmark_retrieval", "--worker", mode],
        cwd=ROOT, env={**os.environ, **OFFLINE}, capture_output=True, check=False, timeout=240,
    )
    total = perf_counter_ns() - start
    if result.returncode:
        raise RuntimeError(f"The offline {mode} worker failed. Verify the runtime and local model cache.") from None
    return {"mode": mode, "process_wall_ns": total, "observations": json.loads(result.stdout)}


def summarize(workers):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for worker_result in workers:
        for row in worker_result["observations"]:
            for phase, values in row["phases"].items():
                for kind in ("inclusive_ns", "exclusive_ns"):
                    grouped[row["sample_type"]][phase][kind].append(values[kind] / 1_000_000)
    return {name: {phase: {kind.removesuffix("_ns") + "_ms":
                            {"n": len(values), "min": min(values), "median": statistics.median(values), "max": max(values)}
                            for kind, values in sections.items()} for phase, sections in phases.items()}
            for name, phases in grouped.items()}


def depth_observation(query, requirements, labels, store, chunks, depth, limit):
    import job_matcher
    from candidate_ranking import rank_candidates

    ids = {label["document_id"] for label in labels}
    retrieved = defaultdict(list)
    for chunk in chunks:
        retrieved[chunk["metadata"]["document_id"]].append(chunk)
    assessed, members = {}, {}

    def capture(pool):
        groups = rank_candidates(pool)
        for group, rows in groups.items():
            members[group] = [row.candidate.candidate_id for row in rows]
            for rank, row in enumerate(rows, 1):
                key = row.candidate.candidate_id
                if key in ids:
                    assessed[key] = {"group": group, "full_group_rank": rank, "score": row.assessment.score,
                                     "mandatory": {a.criterion.identifier: a.status for a in row.assessment.mandatory},
                                     "cited_chunk_ids": sorted({o.source.chunk_id for e in row.evidence.requirements
                                                                for o in (*e.observations, *e.duration.observations)
                                                                if o.source.chunk_id})}
        return groups

    with (patch.object(job_matcher, "_load_vector_store", return_value=store),
          patch.object(job_matcher, "_retrieve_chunks", return_value=chunks),
          patch.object(job_matcher, "rank_candidates", side_effect=capture)):
        result = job_matcher.match_job_description(query, requirements=requirements, retrieval_k=depth,
                                                  top_k_candidates=limit)
    if not result["success"] or result["ranking"]["retrieved_chunks"] != len(chunks):
        raise ValueError("Diagnostic prefix was not assessed as expected")
    groups = result["ranking"]["groups"]
    views = {key: [row["candidate_id"] for row in rows] for key, rows in groups.items()}
    views["combined"] = [row["candidate_id"] for row in result["top_matches"]]
    evidence = {}
    for label in labels:
        key = label["document_id"]
        snippets = label.get("excerpt")
        evidence[key] = (None if not snippets else all(any(
            " ".join(part.split()) in " ".join(chunk["text"].split()) for chunk in retrieved.get(key, ())
        ) for part in snippets.split(" | ")))
    metrics = {key: ranking_metrics(labels, views[key], key) for key in ("combined", "supported")}
    return {"depth": depth, "chunks": len(chunks), "unique_documents": len(retrieved),
            "expected_documents": len(ids), "expected_documents_retrieved": sorted(ids.intersection(retrieved)),
            "known_passage_coverage": evidence, "ranking_status": result["ranking"]["status"],
            "full_groups": members, "returned_views": views, "expected_assessments": assessed,
            "metrics": {name: {key: values[key] for key in METRICS} for name, values in metrics.items()}}


def ranking_changes(previous, current):
    """Describe observed changes between adjacent diagnostic prefixes."""
    before = {key: (group, rank) for group, rows in previous["full_groups"].items() for rank, key in enumerate(rows, 1)}
    after = {key: (group, rank) for group, rows in current["full_groups"].items() for rank, key in enumerate(rows, 1)}
    return {"from_depth": previous["depth"], "newly_assessed": sorted(after.keys() - before.keys()),
            "moved": [{"document_id": key, "before": before[key], "after": after[key]}
                      for key in sorted(after.keys() & before.keys()) if before[key] != after[key]]}


def depth_panel(case, requirements, store, ranked, depths=DEPTHS):
    previous = None
    rows = []
    for depth in depths:
        row = depth_observation(case["query"], requirements, case["labels"], store, ranked[:depth], depth, case["limit"])
        if previous:
            row["changes_from_previous"] = ranking_changes(previous, row)
        rows.append(row)
        previous = row
    return rows


def coverage(store, encoder, archive):
    from matching_agent import _requirements_to_query
    from requirements_model import parse_requirements
    from resource_limits import DEFAULT_LIMITS
    from scoring_policy import build_scoring_plan

    historical, _ = _historical_cases(store._rows)
    reports = {}
    for case in historical:
        query = case["query"]
        requirements = parse_requirements(query)
        ranked = store.search(encoder.embed_query(query), max(DEPTHS))
        panel = depth_panel(case, requirements, store, ranked)
        rendered = _requirements_to_query(requirements) or query
        rendered_result = None
        if rendered != query:
            prefix = store.search(encoder.embed_query(rendered), 40)
            rendered_result = depth_observation(rendered, requirements, case["labels"], store, prefix, 40, case["limit"])
        reports[case["id"]] = {"query": query, "depths": panel, "agent_rendered_query": rendered,
                               "agent_rendered_depth_40": rendered_result}

    dataset, digest = _load_frozen()
    case, = (row for row in dataset["scenarios"] if row["id"] == "C11")
    prior = archive["c11"]
    requirements = parse_requirements(case["query"])
    criteria = [{"id": row.identifier, "priority": row.priority, "minimum_months": row.minimum_months,
                 "scope": row.scope} for row in build_scoring_plan(requirements).criteria]
    if criteria != case["criteria"] or digest != archive["replay_metadata"]["dataset_sha256"]:
        raise ValueError("Frozen C11 query or structured criterion provenance differs")
    query = encoder.embed_query(case["query"])
    ranked = store.search(query, min(store.manifest["chunk_count"], DEFAULT_LIMITS.max_retrieval_chunks))
    qualifying = set(prior["indexed_chunk_ids"])
    ranks = [i for i, row in enumerate(ranked, 1)
             if row["metadata"]["document_id"] == prior["document_id"] and prior["passage"] in row["text"]]
    chunk_ids = {ranked[i - 1]["metadata"]["chunk_id"] for i in ranks}
    if chunk_ids != qualifying:
        raise ValueError("Qualifying C11 passage identity differs from the archived generation")
    if store.search(query, 40) != ranked[:40]:
        raise ValueError("C11 depth-40 query differs from the diagnostic prefix")
    first = min(ranks)
    depths = tuple(sorted(set((*DEPTHS, first))))
    panel = depth_panel(case, requirements, store, ranked, depths)
    target = prior["document_id"]
    old_row = prior["baseline"]["expected_documents"][target]
    restored = prior["expanded_diagnostic"]["expected_documents"][target]
    return {"historical": reports, "c11": {
        "query": case["query"], "dataset_sha256_lf": digest, "requirements": requirements.to_payload(),
        "criteria": criteria, "target_document_id": target, "qualifying_passage": prior["passage"],
        "qualifying_chunk_ids": sorted(qualifying), "observed_passage_ranks": ranks,
        "archived_passage_rank": prior["retrieval_position"], "archived_generation_matches": store.manifest == archive["replay_metadata"]["index"],
        "archived_target": {name: {"group": row["group"], "rank": row["full_group_rank"],
                                  "mandatory": {a["criterion"]["identifier"]: a["status"] for a in row["mandatory"]}}
                            for name, row in (("depth_40", old_row), ("qualifying_depth", restored))},
        "depths": panel}}


def index_bytes():
    from vector_store import (
        CURRENT,
        DEFAULT_INDEX,
        MANIFEST,
        METADATA,
        VECTORS,
        _generation_path,
        _local_path,
    )

    pointer = _local_path(DEFAULT_INDEX, CURRENT).read_bytes()
    folder = _generation_path(DEFAULT_INDEX, pointer.decode("ascii").strip())
    return {CURRENT: hashlib.sha256(pointer).hexdigest(),
            **{name: hashlib.sha256(_local_path(folder, name).read_bytes()).hexdigest() for name in (MANIFEST, METADATA, VECTORS)}}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--worker", choices=("fresh", "panel"), help=argparse.SUPPRESS)
    mode = args.parse_args().worker
    os.environ.update(OFFLINE)
    if mode:
        print(json.dumps(worker(mode), allow_nan=False))
        return

    import job_matcher
    import vector_store
    from resource_limits import DEFAULT_LIMITS
    from scoring_policy import POLICY_VERSION

    if max(DEPTHS) > DEFAULT_LIMITS.max_retrieval_chunks:
        raise ValueError("Depth panel exceeds the active resource policy")
    started = datetime.now(UTC).isoformat()
    host = environment()
    before = index_bytes()
    workers = [run_worker("fresh") for _ in range(BOOTSTRAPS)] + [run_worker("panel")]
    store = vector_store.open_vector_store()
    encoder, revision = vector_store.load_embeddings(store.manifest["model_revision"])
    if any((row["generation_id"], row["model_revision"]) != (store.manifest["generation_id"], revision)
           for run in workers for row in run["observations"]):
        raise ValueError("Generation or encoder changed between benchmark workers")
    archive = json.loads(PREVIOUS.read_bytes())
    diagnostic = coverage(store, encoder, archive)
    if before != index_bytes():
        raise ValueError("Active FAISS generation changed during measurement")
    sources = ("job_matcher.py", "vector_store.py", "candidate_evidence.py", "candidate_ranking.py",
               "scoring_policy.py", "requirements_model.py", "matching_agent.py", "scripts/benchmark_retrieval.py")
    datasets = ("evaluation_data/golden_dataset.json", "evaluation_data/m3f_scenarios.json", str(PREVIOUS.relative_to(ROOT).as_posix()))
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for name in (*sources, *datasets)}
    result = {"schema_version": 1, "started_utc": started, "assessment_reference_date": date.today().isoformat(),
              "source_commit": _git("rev-parse", "HEAD").decode().strip(), "source_sha256_lf": hashes,
              "environment": host, "index": store.manifest, "index_sha256_before_and_after": before,
              "model_cache_verified": True, "policy": POLICY_VERSION,
              "configuration": {"retrieval_default": job_matcher.DEFAULT_RETRIEVAL_K,
                                "candidate_default": job_matcher.DEFAULT_TOP_K_CANDIDATES,
                                "max_retrieval_chunks": DEFAULT_LIMITS.max_retrieval_chunks, "depths": DEPTHS},
              "methodology": {
                  "timings": "Serial current matcher calls. Nested wall-time phases report inclusive and exclusive nanoseconds. Worker wall includes interpreter and output handling.",
                  "coverage": "Each diagnosis embeds each historical query once and reuses ranked prefixes with matcher calls at each depth. Rendered agent queries are measured separately at depth 40.",
                  "scope": "Cached model, uncontrolled OS cache, synthetic corpus, no concurrency or latency target. Process peak RSS is a high-water mark.",
              },
              "timings": {"workers": workers, "summary": summarize(workers)}, "coverage": diagnostic}
    if REPORT.resolve() != REPORT:
        raise ValueError("Unexpected benchmark report path")
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Recorded {sum(len(run['observations']) for run in workers)} matcher timings, {len(diagnostic['historical'])} historical panels and C11.")


if __name__ == "__main__":
    main()
