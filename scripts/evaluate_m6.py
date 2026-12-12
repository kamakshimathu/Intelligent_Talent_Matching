"""Validate M6 and score structured observations without invoking the application."""

import argparse
import json
import platform
import shutil
import subprocess
from importlib.metadata import distributions

from evaluation_metrics import (
    conversation_metrics,
    eligibility_metrics,
    macro,
    ranking_metrics,
    retrieval_metrics,
)
from scripts.m3_metrics import combine, measure
from scripts.m6_dataset import DATA, LAYERS, PARTITIONS, load_dataset

RANKED_VIEWS = ("combined", "supported", "evidence_review")


def _ranking_views(documents):
    grades = {key: row["grade"] for key, row in documents.items()}
    if all(row["group"] == "clarification" for row in documents.values()):
        return {"clarification_preview": grades}
    return {"combined": grades, **{
        group: {key: grades[key] if row["group"] == group else 0 for key, row in documents.items()}
        for group in RANKED_VIEWS[1:]
    }}


def _judgments(case):
    return {key: {**row, "evidence": {criterion: {**label, "priority": case["criteria"][criterion]["priority"]}
                                     for criterion, label in row["evidence"].items()}}
            for key, row in case["documents"].items()}


def score_case(case, observation, configuration):
    """Convert an observation adapter's output into per-layer metrics and diagnostic classes."""
    missing = observation is None
    observation = observation or {}
    error = observation.get("failure")
    failures = ["adapter_failure"] if error else ["observation_unavailable"] if missing else []
    no_relevant = None
    metrics = {}
    if case["layer"] == "conversation":
        metrics["conversation"] = conversation_metrics([turn["checks"] for turn in case["turns"]], observation.get("turns"))
        for name, row in metrics["conversation"].items():
            if row["value"] is not None and row["value"] < 1:
                failures.append(f"conversation.{name}")
    else:
        documents = case["documents"]
        grades = {key: row["grade"] for key, row in documents.items()}
        no_relevant = not any(grade >= 2 for grade in grades.values())
        passage_grades = {key: row["grade"] for key, row in case["placements"].items()}
        filler = observation.get("neutral_filler", {})
        grades.update(dict.fromkeys(filler, 0))
        passage_grades.update(dict.fromkeys((passage for ids in filler.values() for passage in ids), 0))
        qualifying = {citation["passage_id"] for row in documents.values() for label in row["evidence"].values()
                      if label["status"] == "supported" for citation in label["citations"]}
        retrieval = observation.get("retrieval", {})
        for k in configuration["cutoffs"]:
            metrics.setdefault("retrieval", {}).update(retrieval_metrics(grades, passage_grades, qualifying, retrieval, k))
        assessed = observation.get("assessed")
        eligibility = eligibility_metrics(_judgments(case), assessed, retrieval.get("assessed_passages"))
        metrics["eligibility"] = eligibility
        observed_clarification = observation.get("clarification")
        expected = {key for key, row in case["criteria"].items() if row["priority"] == "clarification"}
        eligibility["clarification_accuracy"] = (measure(int(set(observed_clarification) == expected), 1)
                                                if observed_clarification is not None else measure(0, 0))
        views = observation.get("ranking", {})
        for view, view_grades in _ranking_views(documents).items():
            view_grades.update(dict.fromkeys(filler, 0))
            metrics[f"ranking.{view}"] = {}
            limit = configuration["shortlist_limit"]
            for k in sorted(set(configuration["cutoffs"]) | {limit}):
                metrics[f"ranking.{view}"].update(ranking_metrics(view_grades, views.get(view), k))
            for name in (f"recall@{limit}", f"ndcg@{limit}"):
                value = metrics[f"ranking.{view}"][name]["value"]
                if value is not None and value < 1:
                    failures.append(f"ranking.{view}.{name}")
        for name in ("candidate_discovery_coverage", "qualifying_evidence_coverage"):
            value = metrics["retrieval"][name]["value"]
            if value is not None and value < 1:
                failures.append(f"retrieval.{name}")
        for name in ("false_mandatory_support", "false_unsupported", "supported_contamination"):
            if eligibility[name]["numerator"] > 0:
                failures.append(f"eligibility.{name}")
        for name in ("mandatory_accuracy", "optional_accuracy", "uncertainty_accuracy", "contradiction_accuracy",
                     "attribution_accuracy", "clarification_accuracy"):
            value = eligibility.get(name, {}).get("value")
            if value is not None and value < 1:
                failures.append(f"eligibility.{name}")
    return {"scenario_id": case["id"], "layer": case["layer"], "partition": case["partition"],
            "no_relevant_documents": no_relevant, "metrics": metrics, "failure_classes": failures,
            "adapter_failure": error, "timing_ms": observation.get("timing_ms"),
            "observation": observation if not missing else None}


def make_report(dataset, manifest, partition, observations, execution):
    """Score one partition. Observation collection remains a separate runner adapter."""
    if partition not in PARTITIONS:
        raise ValueError("Unknown evaluation partition")
    cases = [case for case in dataset["scenarios"] if case["partition"] == partition]
    if not observations.keys() <= {case["id"] for case in cases}:
        raise ValueError("Observations contain scenarios outside the selected partition")
    results = [score_case(case, observations.get(case["id"]), dataset["configuration"]) for case in cases]
    aggregates = {}
    for layer in LAYERS:
        rows = [row for row in results if row["layer"] == layer]
        sections = sorted({name for row in rows for name in row["metrics"]})
        by_section = {name: [row["metrics"][name] for row in rows if name in row["metrics"]] for name in sections}
        aggregates[layer] = {"case_count": len(rows), "no_relevance_cases": sum(row["no_relevant_documents"] is True for row in rows),
                             "metrics": {name: macro(metrics) for name, metrics in by_section.items()},
                             "pooled_counts": {name: combine(metrics) for name, metrics in by_section.items()
                                               if name in {"eligibility", "conversation"}}}
    return {"schema_version": 1, "dataset": manifest, "partition": partition, "execution": execution,
            "configuration": dataset["configuration"], "cases": results, "macro_aggregates": aggregates}


def environment(manifest, fixture_count):
    root = DATA.parent
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required for evaluation provenance")
    # Only fixed, read-only Git commands use the executable resolved from the local environment.
    commit = subprocess.check_output([git, "rev-parse", "HEAD"], cwd=root, text=True).strip()  # noqa: S603
    dirty = bool(subprocess.check_output(  # noqa: S603
        [git, "status", "--porcelain", "--untracked-files=normal"], cwd=root))
    packages = {dist.metadata["Name"].casefold(): dist.version for dist in distributions() if dist.metadata["Name"]}
    return {"mode": "oracle_fixture_smoke", "source_commit": commit, "working_tree_dirty": dirty,
            "python": platform.python_version(), "dependencies": dict(sorted(packages.items())),
            "embedding_model": None, "model_revision": None, "generation": None,
            "retrieval_overrides": None, "scoring_policy": None,
            "corpus": {"kind": "controlled_fixtures", "fixture_count": fixture_count,
                       "sha256_lf": manifest["fixtures_sha256_lf"]}}


def smoke_observations(dataset):
    """Use the development oracle to test scoring wiring, never matcher correctness."""
    observations = {}
    for case in dataset["scenarios"]:
        if case["partition"] != "development":
            continue
        if case["layer"] == "conversation":
            observations[case["id"]] = {"turns": [turn["checks"] for turn in case["turns"]]}
            continue
        docs = case["documents"]
        # Idealized observations deliberately remove retrieval and ranking errors.
        passages = sorted(case["placements"], key=lambda key: (-case["placements"][key]["grade"], key))
        ranked = sorted(docs, key=lambda key: (-docs[key]["grade"], key))
        observations[case["id"]] = {
            "retrieval": {"documents": ranked, "passages": passages, "discovered": ranked, "assessed_passages": passages},
            "ranking": {view: sorted((key for key in grades if view == "combined"
                                      or docs[key]["group"] == ("clarification" if view == "clarification_preview" else view)),
                                     key=lambda key: (-grades[key], key))
                        for view, grades in _ranking_views(docs).items()},
            "assessed": {key: {"group": label["group"], "criteria": label["evidence"]} for key, label in docs.items()},
            "clarification": [key for key, row in case["criteria"].items() if row["priority"] == "clarification"],
        }
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "smoke"))
    args = parser.parse_args()
    dataset, fixtures, manifest = load_dataset()
    if args.mode == "validate":
        counts = {part: {layer: sum(case["layer"] == layer and case["partition"] == part for case in dataset["scenarios"])
                         for layer in LAYERS} for part in PARTITIONS}
        summary = {"dataset": manifest, "partition_counts": counts, "fixture_documents": len(fixtures["documents"])}
    else:
        summary = make_report(dataset, manifest, "development", smoke_observations(dataset),
                              environment(manifest, len(fixtures["documents"])))
        if any(case["failure_classes"] for case in summary["cases"]):
            raise ValueError("Oracle fixture smoke found a scoring or fixture inconsistency")
    print(json.dumps(summary, ensure_ascii=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
