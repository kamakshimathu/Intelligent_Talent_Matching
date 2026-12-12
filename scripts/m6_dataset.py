"""Load and validate the frozen M6 synthetic scenarios and their local fixtures."""

import hashlib
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

from evaluation_metrics import CONVERSATION_CHECKS
from skill_mentions import SKILL_ALIASES, normalized_skill

DATA = Path(__file__).resolve().parents[1] / "evaluation_data"
LAYERS = ("passage", "ranking", "conversation")
PARTITIONS = ("development", "held_out")
STATUSES = {"supported", "contradicted", "conflicting", "uncertain", "not_found",
            "insufficient", "unassessable", "unknown"}
GROUPS = {"supported", "evidence_review", "clarification"}
INTENTS = {"SEARCH", "REFINE_REQUIREMENTS", "COMPARE", "EXPLAIN_RANKING", "INTERVIEW_QUESTIONS", None}
OUTCOMES = {"search_results", "search_empty", "clarification_required", "completed",
            "invalid_request", "technical_failure", "session_reset"}
ATTRIBUTIONS = {"direct", "third_party", "training", "mixed"}
_SKILLS = {normalized_skill(name) for name in SKILL_ALIASES}
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SOURCE = re.compile(r"m6/[a-z0-9-]+/[a-z0-9-]+\.txt")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _unique_object(pairs):
    result = dict(pairs)
    _require(len(pairs) == len(result), "Duplicate JSON field")
    return result


def _read(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object), _sha(raw)


def partition_cases(cases):
    families = defaultdict(set)
    owners = {}
    for case in cases:
        layer, family = case["layer"], case["family"]
        _require(owners.setdefault(family, layer) == layer, "Family spans evaluation layers")
        families[layer].add(family)
    result = {}
    for layer_families in families.values():
        ordered = sorted(layer_families, key=lambda family: (_sha(f"itm-m6-v1:{family}".encode()), family))
        boundary = (len(ordered) + 2) // 3
        result.update({family: PARTITIONS[index < boundary] for index, family in enumerate(ordered)})
    return result


def _criterion(key):
    if key == "overall_experience":
        return True
    kind, _, subject = key.partition(":")
    if kind in {"skill", "skill_experience"}:
        return subject in _SKILLS
    if kind == "alternative":
        branches = subject.split("|")
        return (branches == sorted(set(branches)) and len(branches) >= 2
                and all(branch.startswith("skill:") and branch[6:] in _SKILLS for branch in branches))
    return kind in {"activity", "capability", "activity_experience"} and bool(
        re.fullmatch(r"[a-z0-9]+(?:[ -][a-z0-9]+)*", subject))


def _grade(value):
    return type(value) is int and 0 <= value <= 3


def _fixture_catalog(fixtures):
    _require(fixtures["provenance"] == "machine-authored synthetic fixture passages", "Invalid fixture provenance")
    catalog = {}
    for document, fixture in fixtures["documents"].items():
        source = fixture["source"]
        _require(_SOURCE.fullmatch(source) and document == _sha(source.encode()), "Invalid fixture source/document ID")
        _require(fixture["candidate_name"].startswith("Synthetic ") and fixture["passages"], "Invalid synthetic fixture")
        for ordinal, passage in enumerate(fixture["passages"]):
            identifier, section, text = passage["id"], passage["section"], passage["text"]
            expected = _sha(json.dumps([document, section, ordinal], ensure_ascii=False).encode())
            _require(identifier == expected and identifier not in catalog and bool(text.strip()), "Invalid fixture passage")
            _require(section in {"experience", "summary", "education", "skills", "projects"}, "Invalid fixture section")
            catalog[identifier] = (document, passage)
    return catalog


def _citation(citation, document, catalog):
    owner, passage = catalog[citation["passage_id"]]
    _require(document == owner, "Cross-document citation")
    if "span" in citation:
        start, end = citation["span"]
        _require(type(start) is type(end) is int and 0 <= start < end <= len(passage["text"]), "Invalid citation span")


def _matching(case, fixtures, catalog):
    _require(bool(case["query"].strip()) and bool(case["criteria"]), "Missing matching input")
    for key, criterion in case["criteria"].items():
        priority = criterion["priority"]
        _require(_criterion(key) and priority in {"mandatory", "optional", "clarification"}, f"Invalid criterion {key}")
        months = criterion.get("minimum_months")
        duration = "experience" in key.partition(":")[0]
        if duration and priority != "clarification":
            _require(type(months) is int and months >= 0, "Missing or invalid duration threshold")
        else:
            _require(months is None, "Unexpected duration threshold")

    active = {key: row["priority"] for key, row in case["criteria"].items() if row["priority"] != "clarification"}
    clarification = len(active) != len(case["criteria"])
    documents = case["documents"]
    placements = case["placements"]
    _require(bool(documents), "Missing document judgments")
    all_passages = {p["id"] for doc in documents for p in fixtures[doc]["passages"]}
    _require(set(placements) == all_passages, "Missing or broken passage placement")
    ranks = set()
    for info in placements.values():
        rank = info["rank"]
        _require(type(rank) is int and rank > 0 and rank not in ranks and _grade(info["grade"]), "Invalid passage rank or grade")
        ranks.add(rank)
    for document, label in documents.items():
        group = label["group"]
        evidence = label["evidence"]
        _require(_grade(label["grade"]) and group in GROUPS, "Invalid document grade or group")
        _require(evidence.keys() == active.keys(), "Missing expected criterion labels")
        all_supported = all(evidence[key]["status"] == "supported" for key, priority in active.items() if priority == "mandatory")
        expected_group = "clarification" if clarification else "supported" if all_supported else "evidence_review"
        _require(group == expected_group, "Inconsistent evidence group")
        for key, row in evidence.items():
            status, citations = row["status"], row["citations"]
            _require(status in STATUSES and row.get("attribution") in ATTRIBUTIONS | {None}, "Invalid evidence label")
            if status in {"supported", "contradicted", "insufficient", "conflicting"}:
                _require(bool(citations), "Decisive evidence needs a source citation")
            if status == "insufficient":
                _require("minimum_months" in case["criteria"][key], "Insufficiency label requires duration criterion")
            if status in {"not_found", "unassessable", "unknown"}:
                _require(not citations and row.get("attribution") is None, "Coverage-only label must have no citation")
            if row.get("attribution") in {"third_party", "training"}:
                _require(status != "supported" and bool(citations), "Indirect attribution cannot establish support")
            for citation in citations:
                _citation(citation, document, catalog)
    return tuple(documents)


def _conversation(case, catalog):
    docs = case["fixture_documents"]
    _require(bool(case["role"].strip()) and bool(docs) and len(set(docs)) == len(docs), "Invalid conversation fixture")
    _require(len(case["turns"]) >= 2, "Expected a multi-turn scenario")
    for turn in case["turns"]:
        checks = turn["checks"]
        _require(set(checks) <= set(CONVERSATION_CHECKS) and "intent" in checks and "outcome" in checks
                 and checks["intent"] in INTENTS and checks["outcome"] in OUTCOMES, "Invalid conversation checks")
        _require(turn["session"] in {"primary", "secondary"}, "Invalid conversation session")
        if turn["action"] == "reset":
            _require(turn["prompt"] is None and checks["intent"] is None and checks["outcome"] == "session_reset"
                     and turn["fixture_response"] is None, "Invalid reset action")
        else:
            _require(turn["action"] == "invoke" and bool(turn["prompt"].strip()) and checks["intent"] is not None
                     and turn["fixture_response"] in {None, "pool", "empty", "index_unavailable"}, "Invalid invoke action")
        _require(set(checks.get("candidate_resolution", [])) <= set(docs), "Unknown resolved candidate")
        for name in ("interview_topics", "mandatory_question_coverage"):
            if name in checks:
                _require(isinstance(checks[name], list) and bool(checks[name]) and len(checks[name]) == len(set(checks[name]))
                         and all(_criterion(key) for key in checks[name]), "Invalid question criterion")
        for citation in checks.get("grounded_explanation", []):
            doc = citation["document_id"]
            _require(doc in docs and _criterion(citation["criterion_id"]), "Invalid explanation citation")
            _citation(citation, doc, catalog)
        if "requirement_update" in checks:
            update = checks["requirement_update"]
            _require(isinstance(update, dict) and bool(update), "Invalid requirement update")
            for key, value in update.items():
                if key in {"active", "pending"}:
                    _require(value in {None, "ambiguous_experience"}, "Invalid requirement state")
                else:
                    _require(_criterion(key) and isinstance(value, dict)
                             and value["priority"] in {"mandatory", "optional"}
                             and ("minimum_months" not in value or type(value["minimum_months"]) is int
                                  and value["minimum_months"] >= 0), "Invalid requirement update")
        if "state_preservation" in checks:
            _require(isinstance(checks["state_preservation"], list) and bool(checks["state_preservation"])
                     and set(checks["state_preservation"]) <= {"active_snapshot", "pending_proposal", "other_session"},
                     "Invalid state invariant")
    return docs


def validate_dataset(dataset, fixtures):
    """Reject incomplete, inconsistent, or leaking fixture judgments independently of hashes."""
    try:
        for document in (dataset, fixtures):
            _require(type(document["schema_version"]) is int and document["schema_version"] == 1,
                     "Unsupported schema version")
        _require(dataset["dataset_version"] == "m6-1.0.0" and dataset["independent_human_review"] is False
                 and dataset["judgment_provenance"] == "machine-authored synthetic judgments", "Invalid judgment provenance")
        config = dataset["configuration"]
        date.fromisoformat(config["assessment_reference_date"])
        cutoffs = config["cutoffs"]
        _require(cutoffs == sorted(set(cutoffs)) and bool(cutoffs) and all(type(k) is int and k > 0 for k in cutoffs),
                 "Invalid evaluation cutoffs")
        for key in ("retrieval_depth", "lookahead", "max_expansion_candidates", "max_supplements_per_candidate",
                    "max_supplements", "shortlist_limit"):
            _require(type(config[key]) is int and config[key] > 0, "Invalid evaluation bounds")
        _require(config["scoring_policy"] == "2.0", "Unsupported reference scoring policy")
        cases = dataset["scenarios"]
        _require({case["layer"] for case in cases} == set(LAYERS), "Missing or invalid evaluation layer")
        partitions = partition_cases(cases)
        catalog = _fixture_catalog(fixtures)
        sources = fixtures["documents"]
        ids, used, signatures = set(), {}, set()
        for case in cases:
            identifier, family, partition = case["id"], case["family"], case["partition"]
            layer = case["layer"]
            _require(_SLUG.fullmatch(identifier) and _SLUG.fullmatch(family) and identifier.startswith(f"{layer}-{family}-")
                     and identifier not in ids and bool(case["description"].strip()), "Invalid or duplicate scenario ID")
            _require(partition in PARTITIONS and partitions[family] == partition, "Invalid partition assignment")
            ids.add(identifier)
            docs = _conversation(case, catalog) if layer == "conversation" else _matching(case, sources, catalog)
            for doc in docs:
                _require(doc in sources and used.setdefault(doc, partition) == partition, "Fixture shared across partitions")
            inputs = [(t["action"], t["prompt"], t["session"], t["fixture_response"]) for t in case["turns"]
                      ] if layer == "conversation" else case["query"]
            texts = sorted(tuple(sorted(" ".join(p["text"].casefold().split()) for p in sources[doc]["passages"]))
                           for doc in docs)
            placement = (sorted((sources[catalog[p][0]]["passages"].index(catalog[p][1]), catalog[p][1]["text"], row["rank"])
                                for p, row in case["placements"].items()) if layer != "conversation" else None)
            signature = _sha(_canonical([layer, inputs, texts, placement]))
            _require(signature not in signatures, "Duplicate scenario content")
            signatures.add(signature)
        _require(set(used) == set(sources), "Unreferenced fixture document")
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Missing or invalid dataset field or source reference") from error


def load_dataset(directory=DATA):
    dataset, dataset_hash = _read(directory / "m6_scenarios.json")
    fixtures, fixtures_hash = _read(directory / "synthetic" / "m6_fixtures.json")
    manifest, _ = _read(directory / "m6_manifest.json")
    validate_dataset(dataset, fixtures)
    partition_hash = _sha(_canonical(sorted((case["id"], case["partition"]) for case in dataset["scenarios"])))
    expected = {"schema_version": 1, "dataset_version": dataset["dataset_version"],
                "hash_convention": "SHA-256 UTF-8 LF bytes", "dataset_sha256_lf": dataset_hash,
                "fixtures_sha256_lf": fixtures_hash, "partitions_sha256": partition_hash}
    _require(manifest == expected, "Dataset, fixture or partition hash mismatch")
    return dataset, fixtures, manifest
