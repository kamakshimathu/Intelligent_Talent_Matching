"""Compare uncached and reusable query encoders using the M5A offline protocol."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from scripts import benchmark_retrieval as m5a

REPORT = m5a.ROOT / "docs/evidence/m5b-performance.json"
MODES = ("uncached", "encoder_reuse")


def worker(mode, panel):
    import job_matcher
    import vector_store

    measure_match = m5a.measure_match
    construct = vector_store._construct_embeddings
    load = vector_store.load_embeddings if mode == "uncached" else vector_store.load_query_embeddings

    def measure(*args):
        construction = m5a.Timer()
        with patch.object(vector_store, "_construct_embeddings", construction.wrap("encoder_construction", construct)):
            result = measure_match(*args)
        phases = result["phases"]
        acquire = phases.pop("embedding_initialization")
        created = construction.phases["encoder_construction"]
        acquire["exclusive_ns"] -= created["inclusive_ns"]
        phases.update(encoder_acquire=acquire, encoder_construction=created)
        return result

    with (patch.object(job_matcher, "load_embeddings", load),
          patch.object(m5a, "measure_match", measure)):
        return m5a.worker(panel)


def run_worker(mode, panel):
    start = perf_counter_ns()
    result = subprocess.run(  # noqa: S603 - Same local interpreter and fixed benchmark module.
        [sys.executable, "-B", "-m", "scripts.benchmark_resource_reuse", "--worker", mode, panel],
        cwd=m5a.ROOT, env={**os.environ, **m5a.OFFLINE}, capture_output=True, check=False, timeout=240,
    )
    elapsed = perf_counter_ns() - start
    if result.returncode:
        raise RuntimeError(f"The {mode} {panel} worker failed. Verify the Python runtime and cached model.")
    return {"configuration": mode, "mode": panel, "process_wall_ns": elapsed,
            "observations": json.loads(result.stdout)}


def compare_timings(runs):
    summaries = {mode: m5a.summarize([run for run in runs if run["configuration"] == mode]) for mode in MODES}
    baseline, reused = (summaries[mode] for mode in MODES)
    changes = {}
    for sample, phases in baseline.items():
        before = phases["matcher"]["inclusive_ms"]["median"]
        after = reused[sample]["matcher"]["inclusive_ms"]["median"]
        changes[sample] = {"uncached_median_ms": before, "reused_median_ms": after,
                           "reduction_ms": before - after,
                           "reduction_percent": (before - after) * 100 / before}
    return {"workers": runs, "summary": summaries, "median_matcher_changes": changes}


def capture_match(query, load):
    import job_matcher

    embed, chunks = [], []
    assessed = {}
    rank = job_matcher.rank_candidates
    retrieve = job_matcher._retrieve_chunks

    def capture_embedding(*args):
        encoder, revision = load(*args)

        def query_vector(text):
            vector = encoder.embed_query(text)
            embed.append(vector)
            return vector

        return SimpleNamespace(embed_query=query_vector), revision

    def capture_chunks(*args):
        rows = retrieve(*args)
        chunks.extend((row["metadata"]["document_id"], row["metadata"]["chunk_id"], row["distance"], row["relevance"])
                      for row in rows)
        return rows

    def capture_group(pool):
        groups = rank(pool)
        for name, rows in groups.items():
            assessed[name] = [(row.candidate.candidate_id, row.assessment.to_payload(), row.evidence.to_payload())
                              for row in rows]
        return groups

    with (patch.object(job_matcher, "load_embeddings", capture_embedding),
          patch.object(job_matcher, "_retrieve_chunks", capture_chunks),
          patch.object(job_matcher, "rank_candidates", capture_group)):
        result = job_matcher.match_job_description(query)
    if not result["success"] or len(embed) != 1 or not chunks:
        raise ValueError("Correctness query did not complete retrieval")
    return {"embedding": embed[0], "ranked_chunks": chunks, "all_assessed_groups": assessed, "public_result": result}


def verify_correctness():
    from evaluation import load_golden_dataset, load_job_description
    from vector_store import load_embeddings, load_query_embeddings

    results = []
    for case in load_golden_dataset():
        query = load_job_description(case["job_description_file"])
        baseline = capture_match(query, load_embeddings)
        reused = capture_match(query, load_query_embeddings)
        for field, expected in baseline.items():
            if reused[field] != expected:
                raise ValueError(f"Correctness mismatch for {case['job_id']}: {field}")
        canonical = json.dumps(baseline, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
        results.append({"job_id": case["job_id"], "exact_fields": list(baseline), "chunks": len(baseline["ranked_chunks"]),
                        "assessed_candidates": sum(map(len, baseline["all_assessed_groups"].values())),
                        "sha256_equal_observation": hashlib.sha256(canonical).hexdigest()})
    return {"query_embedding_atol": 0, "query_embedding_rtol": 0, "historical_queries": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.update(m5a.OFFLINE)
    if args.worker:
        mode, panel = args.worker
        if mode not in MODES or panel not in {"fresh", "panel"}:
            parser.error("Invalid benchmark worker configuration")
        print(json.dumps(worker(mode, panel), allow_nan=False))
        return

    started = datetime.now(UTC).isoformat()
    host = m5a.environment()
    baseline = m5a.REPORT.read_bytes()
    recorded = json.loads(baseline)
    before = m5a.index_bytes()
    if before != recorded["index_sha256_before_and_after"]:
        raise ValueError("Active generation artifacts differ from the recorded M5A baseline")
    revision, generation = (recorded["index"][key] for key in ("model_revision", "generation_id"))
    runs = [run_worker(mode, panel) for panel in ("fresh",) * m5a.BOOTSTRAPS + ("panel",) for mode in MODES]
    for run in runs:
        observations = run["observations"]
        expected = [1] * len(observations) if run["configuration"] == "uncached" else [1] + [0] * (len(observations) - 1)
        for row, count in zip(observations, expected, strict=True):
            phases = row["phases"]
            if ((row["model_revision"], row["generation_id"]) != (revision, generation)
                    or phases["index_open"]["calls"] != 1 or phases["faiss_construction"]["calls"] != 1
                    or phases["encoder_construction"]["calls"] != count):
                raise ValueError("Unexpected model, generation or resource initialization count")
    parity = verify_correctness()
    if before != m5a.index_bytes() or baseline != m5a.REPORT.read_bytes():
        raise ValueError("Active index or M5A evidence changed during benchmarking")
    source_paths = ("vector_store.py", "job_matcher.py", "scripts/benchmark_retrieval.py",
                    "scripts/benchmark_resource_reuse.py")
    hashes = {name: hashlib.sha256((m5a.ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for name in source_paths}
    comparable = ("os", "os_release", "os_version", "architecture", "python", "cpu", "logical_cores", "packages", "sqlite")
    result = {"schema_version": 1, "started_utc": started, "assessment_reference_date": date.today().isoformat(),
              "source_commit": m5a._git("rev-parse", "HEAD").decode().strip(), "source_sha256_lf": hashes,
              "environment": host, "m5a_baseline_sha256": hashlib.sha256(baseline).hexdigest(),
              "m5a_environment_differences": {key: [recorded["environment"][key], host[key]] for key in comparable
                                              if recorded["environment"][key] != host[key]},
              "index": recorded["index"], "index_sha256_before_and_after": before,
              "policy": recorded["policy"], "configuration": recorded["configuration"],
              "methodology": "Serial M5A matcher boundaries, controlled uncached and encoder-reuse subprocesses, same fixed query sequence per mode. Encoder acquisition includes construction when it occurs. Index validation and construction are per search in both paths.",
              "timings": compare_timings(runs), "correctness": parity}
    if REPORT.resolve() != REPORT:
        raise ValueError("Unexpected performance report path")
    REPORT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Recorded {sum(len(run['observations']) for run in runs)} matches and exact parity on {len(parity['historical_queries'])} historical queries.")


if __name__ == "__main__":
    main()
