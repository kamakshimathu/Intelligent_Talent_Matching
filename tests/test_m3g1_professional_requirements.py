import json
import unittest
from datetime import date
from unittest.mock import patch

from candidate_evidence import assess_candidate_evidence
from job_matcher import match_job_description
from requirements_model import Requirement, Requirements, parse_requirements
from scoring_policy import build_scoring_plan, score_candidate
from scripts.evaluate_m3g1 import project_approved
from scripts.review_m3g_history import SCENARIOS

JAVA = "building Java services"
MODELS = "taking machine learning models to production"
RELIABILITY = "reliable API design"


def criterion(kind, subject, *, priority="mandatory", months=None):
    return Requirement(kind, priority, subject, source="refinement", subject=subject, minimum_months=months)


def chunk(text, *, section="experience", relevance=0.7, name="synthetic"):
    return {"text": text, "metadata": {"section": section, "resume_path": f"{name}.txt", "candidate_name": name},
            "relevance": relevance}


def assess(text, *items, section="experience"):
    requirements = Requirements(items=items)
    chunks = [chunk(text, section=section)]
    evidence = assess_candidate_evidence(chunks, requirements, reference_date=date(2026, 1, 1))
    return evidence, score_candidate(build_scoring_plan(requirements), evidence, chunks)


class ProfessionalRequirementsTests(unittest.TestCase):
    def test_contract_roundtrip_preserves_kind_source_priority_and_floor(self):
        items = (Requirement("skill", "mandatory", "Java required", skill="Java"), criterion("activity", JAVA),
                 criterion("activity_experience", MODELS, months=48), criterion("capability", RELIABILITY, priority="optional"))
        requirements = Requirements(original_text="Original query", items=items)
        payload = requirements.to_payload()
        self.assertEqual(payload["schema_version"], 3)
        self.assertEqual(Requirements.from_payload(json.loads(json.dumps(payload))), requirements)
        self.assertEqual(len({item.identifier for item in items}), 4)
        self.assertEqual(items[-1].source, "refinement")

    def test_legacy_schema_roundtrip_and_mixed_schema_validation(self):
        legacy = parse_requirements("Java is required")
        payload = legacy.to_payload()
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(Requirements.from_payload(payload), legacy)
        newer = Requirements(items=(criterion("activity", JAVA),)).to_payload()
        with self.assertRaises(ValueError):
            Requirements.from_payload({**newer, "schema_version": 2})

    def test_java_activity_requires_attributable_building(self):
        for clause, section, expected in (
            ("Built backend services in Java.", "experience", "supported"),
            ("Developed Java microservices.", "experience", "supported"),
            ("Java, Spring Boot and Linux", "skills", "not_found"),
            ("Built dashboards consuming Java services.", "experience", "not_found"),
            ("Built Java services for a university assignment.", "experience", "uncertain"),
            ("Our team built Java services.", "experience", "uncertain"),
            ("Never built Java services.", "experience", "contradicted"),
        ):
            with self.subTest(clause=clause):
                _, score = assess(clause, criterion("activity", JAVA), section=section)
                self.assertEqual(score.mandatory[0].status, expected)

    def test_ml_activity_requires_deployment_of_models_to_production(self):
        for clause, expected in (
            ("Deployed trained ML models into production.", "supported"),
            ("Deployed monitoring dashboards for models to production.", "not_found"),
            ("Deployed models to staging and sent reports to production.", "not_found"),
            ("Deployed models to a production-like environment.", "not_found"),
            ("Deployed models to production-like infrastructure.", "uncertain"),
            ("Deployed ML models into production for an academic demo.", "uncertain"),
            ("Trained PyTorch models in a sandbox.", "not_found"),
            ("Never deployed models to production.", "contradicted"),
        ):
            with self.subTest(clause=clause):
                _, score = assess(clause, criterion("activity", MODELS))
                self.assertEqual(score.mandatory[0].status, expected)

    def test_activity_duration_exact_approximate_unknown_and_career_separation(self):
        item = criterion("activity_experience", JAVA, months=60)
        for clause, expected, months in (
            ("Spent 60 months building Java services.", "supported", 60),
            ("Built Java services for 72 months.", "supported", 72),
            ("Built Java services for about 72 months.", "uncertain", None),
            ("Built Java services.", "uncertain", None),
            ("8 years of experience. Built Java services.", "uncertain", None),
        ):
            with self.subTest(clause=clause):
                evidence, score = assess(clause, item)
                self.assertEqual(score.mandatory[0].status, expected)
                self.assertEqual(evidence.requirements[0].duration.reported_months, months)

        evidence, score = assess("Machine learning engineer with 6 years of experience productionizing models.",
                                 criterion("activity_experience", MODELS, months=48), section="summary")
        self.assertEqual(evidence.requirements[0].duration.reported_months, 72)
        self.assertEqual(score.mandatory[0].status, "supported")

    def test_overlapping_role_windows_are_only_a_deduplicated_upper_bound(self):
        evidence, score = assess("Engineer: Jan 2018 to Dec 2022\nBuilt Java services.\n"
                                 "Consultant: Jan 2020 to Dec 2023\nDeveloped Java services.",
                                 criterion("activity_experience", JAVA, months=60))
        duration = evidence.requirements[0].duration
        self.assertEqual(duration.possible_upper_bound_months, 72)
        self.assertIsNone(duration.dated_months)
        self.assertEqual(score.mandatory[0].status, "uncertain")

    def test_negation_and_conflicting_durations_remain_in_review(self):
        item = criterion("activity_experience", MODELS, months=48)
        for clause in ("Deployed models to production for 48 months. Never deployed models to production.",
                       "Spent 48 months taking ML models to production. Spent 60 months taking ML models to production."):
            with self.subTest(clause=clause):
                _, score = assess(clause, item)
                self.assertEqual(score.mandatory[0].status, "conflicting")
                self.assertEqual(score.evidence_review_status, "review_required")

    def test_reliability_requires_action_and_api_context(self):
        for clause, expected in (("Implemented idempotent HTTP endpoints with contract validation.", "supported"),
                                 ("Implemented idempotent HTTP endpoints.", "supported"),
                                 ("Designed REST APIs.", "not_found"),
                                 ("Implemented retries for batch jobs behind HTTP endpoints.", "not_found"),
                                 ("Added retries to batch jobs.", "not_found"),
                                 ("Our team implemented idempotent APIs.", "uncertain")):
            with self.subTest(clause=clause):
                _, score = assess(clause, criterion("capability", RELIABILITY))
                self.assertEqual(score.mandatory[0].status, expected)

    def test_missing_unassessable_and_ambiguity_are_distinct(self):
        _, score = assess("Built Java services.", criterion("activity", JAVA), criterion("capability", "disaster readiness"),
                          criterion("capability", RELIABILITY))
        self.assertEqual([row.status for row in score.mandatory], ["supported", "unassessable", "not_found"])
        self.assertFalse(score.clarification)
        self.assertEqual(score.evidence_review_status, "review_required")
        self.assertAlmostEqual(score.component_scores["mandatory_skills"], 100 / 3)
        self.assertTrue(build_scoring_plan(parse_requirements("Either Java and AWS or Azure")).clarification)

    def test_optional_limit_and_duplicate_presence_dont_change_mandatory_support(self):
        _, score = assess("Spent 60 months building Java services.", criterion("activity", JAVA),
                          criterion("activity_experience", JAVA, months=60),
                          criterion("capability", "cloud operations", priority="optional"))
        self.assertEqual(len(score.mandatory), 1)
        self.assertIsNone(score.component_scores["mandatory_skills"])
        self.assertEqual(score.component_scores["optional_skills"], 0)
        self.assertEqual(score.evidence_review_status, "requirements_supported")

    def test_matcher_routes_partial_assessment_and_retains_citation_privacy(self):
        requirements = Requirements(items=(criterion("activity", JAVA), criterion("capability", "disaster readiness")))
        hits = [chunk("Built Java services for ana@example.com.", name=name) for name in ("beta", "alpha")]
        with patch("job_matcher._load_vector_store"), patch("job_matcher._retrieve_chunks", return_value=hits):
            forward = match_job_description("Find an engineer", requirements=requirements)
        with patch("job_matcher._load_vector_store"), patch("job_matcher._retrieve_chunks", return_value=hits[::-1]):
            backward = match_job_description("Find an engineer", requirements=requirements)
        self.assertEqual(forward, backward)
        self.assertFalse(forward["ranking"]["groups"]["supported"])
        self.assertEqual(len(forward["ranking"]["groups"]["evidence_review"]), 2)
        self.assertNotIn("ana@example.com", json.dumps(forward))

    def test_approved_projections_preserve_optional_capabilities_and_exact_scope(self):
        for scenario in json.loads(SCENARIOS.read_bytes())["scenarios"]:
            with self.subTest(scenario=scenario["id"]):
                plan = build_scoring_plan(project_approved(scenario))
                self.assertFalse(plan.clarification)
                duration, = (item for item in plan.criteria if item.minimum_months is not None)
                self.assertEqual(duration.kind, "activity_experience")
                self.assertIsNone(duration.assessment_limitation)
                self.assertEqual(duration.minimum_months, scenario["duration"]["minimum_months"])
                self.assertEqual(sum(item.priority == "optional" for item in plan.criteria), 3)
