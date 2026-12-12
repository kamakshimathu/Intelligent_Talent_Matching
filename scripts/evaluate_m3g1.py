"""Evaluate approved scoped requirements without changing the historical reports."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from requirements_model import Requirement, Requirements
from scripts import review_m3g_history as history

REPORT = history.frozen.ROOT / "docs/evidence/m3g1-evaluation.json"
JAVA = "building Java services"
ML = "taking machine learning models to production"
API = "reliable API design"


def controlled_panel():
    from job_matcher import match_job_description

    fixtures = (
        ("java-direct", "activity", JAVA, None, "Built Java services.", "supported"),
        ("java-indirect", "activity", JAVA, None, "Our team built Java services.", "uncertain"),
        ("java-unscoped-duration", "activity_experience", JAVA, 60,
         "8 years of experience. Built Java services.", "uncertain"),
        ("ml-exact-duration", "activity_experience", ML, 48,
         "Spent 48 months taking ML models to production.", "supported"),
        ("ml-experimental", "activity", ML, None, "Trained ML models in a sandbox.", "not_found"),
        ("ml-conflict", "activity", ML, None,
         "Deployed models to production. Never deployed models to production.", "conflicting"),
        ("api-reliability", "capability", API, None, "Implemented idempotent HTTP endpoints.", "supported"),
        ("api-generic", "capability", API, None, "Designed REST APIs.", "not_found"),
        ("unsupported", "capability", "incident leadership", None, "Built Java services.", "unassessable"),
    )
    rows = []
    for identifier, kind, subject, months, evidence, expected in fixtures:
        item = Requirement(kind, "mandatory", subject, subject=subject, minimum_months=months)
        requirements = Requirements(items=(item,))
        hits = [{"text": evidence, "relevance": 0.6, "metadata": {
            "section": "experience", "resume_path": "fixture.txt", "candidate_name": "Synthetic Candidate"}}]
        with (patch("job_matcher._load_vector_store"),
              patch("job_matcher._retrieve_chunks", return_value=hits)):
            result = match_job_description(subject, requirements=requirements)
        group, candidates = next((name, candidates) for name, candidates in result["ranking"]["groups"].items()
                                 if candidates)
        candidate, = candidates
        assessment, = candidate["score_assessment"]["mandatory"]
        rows.append({"id": identifier, "kind": kind, "expected_status": expected,
                     "status": assessment["status"], "group": group})
    negatives = [row for row in rows if row["expected_status"] != "supported"]
    return {"fixtures": rows, "correct_status": sum(row["expected_status"] == row["status"] for row in rows),
            "correct_group": sum(row["group"] == ("supported" if row["expected_status"] == "supported" else
                                                  "evidence_review") for row in rows),
            "false_mandatory_support": sum(row["status"] == "supported" for row in negatives),
            "supported_group_contamination": sum(row["group"] == "supported" for row in negatives),
            "negative_fixtures": len(negatives)}


def project_approved(scenario: dict) -> Requirements:
    duration = scenario["duration"]
    items = [Requirement("skill", "mandatory", skill, skill=skill) for skill in scenario["supported_mandatory_skills"]]
    items.append(Requirement("activity_experience", "mandatory", duration["activity"], subject=duration["activity"],
                             minimum_months=duration["minimum_months"]))
    for priority in ("mandatory", "optional"):
        items.extend(Requirement("capability", priority, name, subject=name)
                     for name in scenario[f"unmodeled_{priority}_capabilities"])
    return Requirements(original_text=scenario["query"], items=tuple(items))


def main():
    with TemporaryDirectory(prefix=".m3g1-", dir=history.frozen.ROOT) as temp:
        scratch = Path(temp) / "report.json"
        with patch.object(history, "project", project_approved), patch.object(history, "REPORT", scratch):
            history.main()
        result = json.loads(scratch.read_bytes())
    result["clarified_interpretations"] = "approved_for_assessment"
    for scenario in result["clarified_scenarios"]:
        scenario["scenario"]["decision_status"] = "approved_for_assessment"
    result.pop("publication_readiness")  # The prior evaluator's verdict describes its withheld projection.
    result["scoped_controlled_panel"] = controlled_panel()
    for path in ("professional_requirements.py", "scripts/evaluate_m3g1.py"):
        result["replay_metadata"]["source_sha256"][path] = hashlib.sha256(
            (history.frozen.ROOT / path).read_bytes()).hexdigest()
    REPORT.write_bytes((json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
