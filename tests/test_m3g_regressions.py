import unittest
from datetime import date
from unittest.mock import patch

import job_matcher
import matching_agent
from candidate_evidence import assess_candidate_evidence
from requirements_model import parse_requirements
from scripts.evaluate_m3g import independent_cases, run_independent


class M3GRegressionTests(unittest.TestCase):
    def test_independent_fixture_decisions_on_the_full_matcher(self):
        fixture, _ = independent_cases()
        self.assertEqual(fixture["dataset_version"], "m3g-independent-1.0.0")
        self.assertEqual(len(fixture["scenarios"]), 21)
        for case in fixture["scenarios"]:
            with self.subTest(case=case["id"]):
                result = run_independent(case)
                self.assertEqual(result["findings"], [])
                self.assertTrue(result["m3"]["deterministic"])

    def test_mixed_scope_exposes_both_readings_and_prevents_retrieval(self):
        query = "Either Django and PostgreSQL or Flask."
        with patch.object(job_matcher, "_load_vector_store") as load_store:
            result = job_matcher.match_job_description(query)
            agent = matching_agent.MatchingAgent().invoke(query)
        load_store.assert_not_called()
        self.assertEqual(result["ranking"]["status"], "clarification_required")
        self.assertEqual(result["top_matches"], [])
        notice = result["unresolved_requirements"][0]
        self.assertEqual(notice["interpretations"], ["(Django and PostgreSQL) or Flask", "Django and (PostgreSQL or Flask)"])
        self.assertIn(notice["interpretations"][0], agent["report"])

    def test_candidate_action_and_scope_are_preserved_in_citations(self):
        report = assess_candidate_evidence(
            [{"text": "I maintained Kafka alongside a vendor. Reviewed Python deployment code.",
              "metadata": {"section": "experience"}}],
            parse_requirements("Kafka required. Python code review required."), reference_date=date(2026, 1, 1),
        )
        rows = {row.requirement_id: row for row in report.requirements}
        kafka, = rows["skill:kafka"].observations
        python, = rows["skill:python"].observations
        self.assertEqual((kafka.status, kafka.activity), ("supported", "maintenance"))
        self.assertEqual((python.status, python.scope), ("supported", "technical_review"))

    def test_coordination_limits_passive_denial_to_its_named_subjects(self):
        report = assess_candidate_evidence(
            [{"text": "Kafka and Redis were never deployed; implemented a PostgreSQL migration.",
              "metadata": {"section": "experience"}}],
            parse_requirements("Kafka, Redis and PostgreSQL required."), reference_date=date(2026, 1, 1),
        )
        self.assertEqual({row.requirement_id: row.skill_status for row in report.requirements},
                         {"skill:kafka": "contradicted", "skill:redis": "contradicted", "skill:postgresql": "supported"})

    def test_explicit_technical_oversight_retains_scoped_evidence(self):
        report = assess_candidate_evidence(
            [{"text": "Oversaw Redis rollout for the data platform.", "metadata": {"section": "experience"}}],
            parse_requirements("Redis technical oversight required."), reference_date=date(2026, 1, 1),
        )
        row, = report.requirements
        self.assertEqual(row.skill_status, "supported")
        self.assertEqual(row.observations[0].scope, "leadership")
