"""Run the M6 application panel and enforce its frozen evaluation protocol."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
from collections import Counter
from datetime import date
from importlib.metadata import distributions
from pathlib import Path

from scoring_policy import POLICY_VERSION
from scripts.benchmark_retrieval import index_bytes
from scripts.evaluate_m6 import make_report
from scripts.m6_application import observe_case
from scripts.m6_dataset import load_dataset
from scripts.m6_regression import (
    HARD_GATES,
    frozen_controls,
    frozen_pass,
    graph_available,
    live_replay,
    partition_gates,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence"
ADAPTER_VERSION = 1
EVALUATOR_FILES = ("evaluation_metrics.py", "scripts/evaluate_m6.py", "scripts/evaluate_m6b.py",
                   "scripts/m6_application.py", "scripts/m6_dataset.py", "scripts/m6_regression.py",
                   "tests/test_m6_quality_gates.py")
REFERENCE_DATE = date(2026, 12, 12)
OFFLINE = {"PYTHON_DOTENV_DISABLED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "HF_DATASETS_OFFLINE": "1", "LANGCHAIN_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
           "LANGSMITH_TRACING": "false", "LANGSMITH_TRACING_V2": "false"}


def _git(*arguments):
    executable = shutil.which("git")
    if executable is None:
        raise RuntimeError("Git is required for source and baseline provenance")
    return subprocess.check_output([executable, *arguments], cwd=ROOT)  # noqa: S603


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def stable_digest(value):
    """Hash observations and metrics without elapsed times."""
    def strip(node):
        if isinstance(node, dict):
            return {key: strip(value) for key, value in node.items() if key != "timing_ms"}
        if isinstance(node, list):
            return [strip(item) for item in node]
        return node

    return _sha(json.dumps(strip(value), sort_keys=True, ensure_ascii=True, allow_nan=False,
                           separators=(",", ":")).encode())


def _runtime():
    return {"python": platform.python_version(), "os": platform.system(),
            "dependencies": {dist.metadata["Name"].casefold(): dist.version for dist in distributions() if dist.metadata["Name"]}}


def protocol(dataset, manifest):
    production = [path.decode() for path in _git("ls-files", "-z", "--", "*.py").split(b"\0")
                  if path and b"/" not in path]
    sources = sorted(set(production) | set(EVALUATOR_FILES))
    archive = json.loads((EVIDENCE / "m5c-retrieval-coverage.json").read_bytes())
    index = archive["index"]
    archives = ("evaluation_data/m3f_scenarios.json", "evaluation_data/m3g_clarified_historical.json",
                "evaluation_data/golden_dataset.json", "docs/evidence/m5c-retrieval-coverage.json",
                "scripts/evaluate_m3.py", "scripts/m3_metrics.py", "scripts/benchmark_retrieval.py")
    return {"schema_version": 1, "adapter_version": ADAPTER_VERSION, "dataset": manifest,
            "source_commit": _git("rev-parse", "HEAD").decode().strip(),
            "source_sha256_lf": {name: _sha((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
                                 for name in sorted(set(sources) | set(archives))},
            "runtime": _runtime(),
            "configuration": dataset["configuration"], "scoring_policy": POLICY_VERSION,
            "fixture_reference_date": REFERENCE_DATE.isoformat(),
            "boundaries": {"controlled": "fixture ranked stream; production matching and assessment",
                           "conversations": ["fallback", "graph"],
                           "live": {"embedding_model": index["embedding_model"], "model_revision": index["model_revision"],
                                    "generation_id": index["generation_id"], "chunk_count": index["chunk_count"],
                                    "document_count": index["document_count"],
                                    "index_sha256": archive["index_sha256_before_and_after"]}},
            "metric_rules": {"binary_grade_floor": 2, "undefined": None, "case_aggregator": "defined-case macro",
                             "positive_evidence_error": "all gold citations supplied to an assessed document",
                             "frozen_controls": {"false_support": 0, "negative_criteria": 41,
                                                 "supported_contamination": 0, "supported_assignments": 44},
                             "hard_gates": list(HARD_GATES),
                             "quality_regressions": "report paired per-layer drops without perfect recall thresholds"}}


def _environment(frozen):
    return {"mode": "application_with_ranked_fixtures", "source_commit": frozen["source_commit"],
            "working_tree_dirty": bool(_git("status", "--porcelain", "--untracked-files=normal")),
            "protocol_sha256": stable_digest(frozen), "scoring_policy": POLICY_VERSION,
            **frozen["runtime"],
            "embedding_model": None, "model_revision": None, "generation": None,
            "corpus": {"kind": "controlled_fixtures", "sha256_lf": frozen["dataset"]["fixtures_sha256_lf"]}}


def classify(case, result, configuration):
    """Record the first known evidence boundary, separately from score/answer deviations."""
    obs = result["observation"]
    if case["layer"] == "conversation":
        issues = {name for name in result["failure_classes"] if name.startswith("conversation.")}
        classes = set()
        if issues & {"conversation.intent", "conversation.candidate_resolution", "conversation.outcome"}:
            classes.add("conversation_routing_or_outcome")
        if issues & {"conversation.state_preservation", "conversation.requirement_update"}:
            classes.add("state_or_requirement_update")
        if issues & {"conversation.grounded_explanation", "conversation.mandatory_question_coverage", "conversation.interview_topics"}:
            classes.add("grounding_or_interview_coverage")
        return {"classes": sorted(classes), "criterion_differences": []}
    expected = {key: row for key, row in case["criteria"].items() if row["priority"] != "clarification"}
    resolved = {key for key, row in case["criteria"].items() if row["priority"] == "clarification"}
    actual = obs["criteria"]
    classes = set()
    if expected != actual or resolved != set(obs["clarification"]):
        classes.add("requirement_interpretation")
    if any(flag.startswith("ranking.") for flag in result["failure_classes"]):
        classes.add("ranking_or_bounded_output")
    if "retrieval.candidate_discovery_coverage" in result["failure_classes"]:
        classes.add("candidate_discovery")
    if obs["failure"]:
        classes.add("application_failure")
    differences = []
    retrieved = set(obs["retrieval"]["passages"])
    assessed = set(obs["retrieval"]["assessed_passages"])
    for doc, label in case["documents"].items():
        candidate = obs["assessed"].get(doc, {})
        observed = candidate.get("criteria", {})
        for criterion, judgment in label["evidence"].items():
            status = observed.get(criterion, {}).get("status")
            attribution = judgment.get("attribution")
            attribution_wrong = attribution is not None and observed.get(criterion, {}).get("attribution") != attribution
            if status == judgment["status"] and not attribution_wrong:
                continue
            passages = {citation["passage_id"] for citation in judgment["citations"]}
            if criterion not in actual or actual.get(criterion) != expected.get(criterion):
                cause = "requirement_interpretation"
            elif not candidate:
                cause = "candidate_discovery"
            elif passages - retrieved:
                upper_rank = configuration["retrieval_depth"] + configuration["lookahead"]
                cause = "lookahead_limit" if max(case["placements"][key]["rank"] for key in passages) > upper_rank else "passage_retrieval"
            elif passages - assessed:
                cause = "bounded_evidence_expansion"
            elif attribution_wrong:
                cause = "evidence_attribution"
            elif "minimum_months" in expected.get(criterion, {}):
                cause = "duration_assessment"
            else:
                cause = "mandatory_support_assessment" if expected[criterion]["priority"] == "mandatory" else "optional_assessment"
            classes.add(cause)
            differences.append({"document_id": doc, "criterion_id": criterion, "expected": judgment["status"],
                                "observed": status, "cause": cause, "judged_passages": sorted(passages),
                                "expected_attribution": attribution,
                                "observed_attribution": observed.get(criterion, {}).get("attribution")})
    return {"classes": sorted(classes), "criterion_differences": differences}


def evaluate_partition(dataset, fixtures, manifest, partition, frozen):
    if not graph_available():
        raise RuntimeError("Install the supported CI environment before collecting both conversation modes")
    observations = {case["id"]: observe_case(case, fixtures, dataset["configuration"], graph_available=True)
                    for case in dataset["scenarios"] if case["partition"] == partition}
    report = make_report(dataset, manifest, partition, observations, _environment(frozen))
    labels = {case["id"]: case for case in dataset["scenarios"]}
    classifications = Counter()
    for result in report["cases"]:
        case = labels[result["scenario_id"]]
        result["expected"] = case
        result["diagnostics"] = classify(case, result, dataset["configuration"])
        classifications.update(result["diagnostics"]["classes"])
    report["failure_class_counts"] = dict(sorted(classifications.items()))
    report["hard_gate_violations"] = partition_gates(report)
    report["observation_sha256_without_timings"] = stable_digest(report["cases"])
    return report


def _write(path, report):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def _read(name):
    return json.loads((EVIDENCE / name).read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("development", "freeze", "held-out", "regression"))
    parser.add_argument("--output", type=Path, help="New JSON path outside or inside the repository")
    args = parser.parse_args()
    os.environ.update(OFFLINE)
    dataset, fixtures, manifest = load_dataset()
    # Check source, dataset and index identity before collecting held-out results.
    frozen = protocol(dataset, manifest)
    if args.command in {"held-out", "regression"} and _read("m6b-protocol.json") != frozen:
        raise ValueError("Frozen M6B protocol no longer matches the checkout")
    outputs = {"development": "m6b-development.json", "freeze": "m6b-protocol.json",
               "held-out": "m6b-held-out.json", "regression": "m6b-regression-gates.json"}
    target = args.output or EVIDENCE / outputs[args.command]
    if target.exists():
        raise FileExistsError(target)
    if args.command == "freeze":
        reviewed = _read("m6b-development.json")
        if reviewed["execution"]["protocol_sha256"] != stable_digest(frozen):
            raise ValueError("Development evidence belongs to a different implementation/protocol")
        result = frozen
    elif args.command == "regression":
        panels = [_read(outputs[command]) for command in ("development", "held-out")]
        if any(panel["execution"]["protocol_sha256"] != stable_digest(frozen) for panel in panels):
            raise ValueError("Partition evidence belongs to a different implementation/protocol")
        if index_bytes() != frozen["boundaries"]["live"]["index_sha256"]:
            raise ValueError("Active index differs from the frozen protocol")
        controls = frozen_controls(REFERENCE_DATE)
        live = live_replay()
        violations = {panel["partition"]: partition_gates(panel) for panel in panels}
        result = {"schema_version": 1, "protocol_sha256": stable_digest(frozen), "dataset_integrity": True,
                  "frozen_controls": controls, "partitions": violations,
                  "development_reproducibility": panels[0]["deterministic_repeat"], "live_replay": live,
                  "pass": frozen_pass(controls) and not any(violations.values()) and panels[0]["deterministic_repeat"]
                  and all(row["archive_match"] for row in live["historical_jobs"].values()) and live["c11"]["recovered"]
                  and live["encoder_constructions"] == 1}
    else:
        partition = args.command.replace("-", "_")
        result = evaluate_partition(dataset, fixtures, manifest, partition, frozen)
        if partition == "development":
            repeat = evaluate_partition(dataset, fixtures, manifest, partition, frozen)
            result["deterministic_repeat"] = (result["observation_sha256_without_timings"] ==
                                              repeat["observation_sha256_without_timings"])
    _write(target, result)
    print(f"Wrote {target.name}")
    if args.command == "regression" and not result["pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
