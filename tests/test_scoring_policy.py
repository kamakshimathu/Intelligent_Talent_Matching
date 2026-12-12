import json
import unittest
from datetime import date
from hashlib import sha256
from unittest.mock import patch

import evaluation
import job_matcher
import matching_agent
from candidate_evidence import assess_candidate_evidence
from requirements_model import Requirement, Requirements, parse_requirements
from resource_limits import DEFAULT_LIMITS
from scoring_policy import (
    DEFAULT_WEIGHTS,
    ScoringWeights,
    build_scoring_plan,
    score_candidate,
    semantic_alignment,
)


def chunk(text, relevance=0.8, ordinal=1, section="experience"):
    source = "C:/private/example/synthetic.txt"
    return {"text": text, "relevance": relevance, "metadata": {
        "candidate_name": "Synthetic Candidate", "resume_path": source,
        "section": section, "document_id": sha256(source.encode()).hexdigest(), "chunk_id": f"{ordinal:064x}",
        "skills": "AWS, JavaScript, Python", "experience_years": 20,
    }}


def assess(query, text="", *, chunks=None, weights=DEFAULT_WEIGHTS):
    requirements = parse_requirements(query) if isinstance(query, str) else query
    chunks = [chunk(text)] if chunks is None else chunks
    evidence = assess_candidate_evidence(chunks, requirements, reference_date=date(2024, 6, 15))
    return score_candidate(build_scoring_plan(requirements), evidence, chunks, weights)


class SkillAlignmentTests(unittest.TestCase):
    def test_supported_mandatory(self):
        result = assess("Python required", "Built tools with Python.")
        self.assertEqual(result.mandatory[0].status, "supported")
        self.assertEqual(result.component_scores["mandatory_skills"], 100)
        self.assertEqual(result.evidence_review_status, "requirements_supported")

    def test_explicit_denial(self):
        result = assess("AWS required", "Never used AWS.")
        self.assertEqual((result.mandatory[0].status, result.mandatory[0].credit), ("contradicted", 0))
        self.assertEqual(result.evidence_review_status, "review_required")

    def test_learning_is_uncertain(self):
        result = assess("Python required", "Currently learning Python.")
        self.assertEqual((result.mandatory[0].status, result.component_scores["mandatory_skills"]), ("uncertain", 0))

    def test_missing_is_not_contradiction(self):
        result = assess("AWS required", "Built tools with Python.")
        self.assertEqual(result.mandatory[0].status, "not_found")

    def test_conflicting_claims_require_review(self):
        result = assess("AWS required", "Never used AWS. Built applications using AWS.")
        self.assertEqual((result.mandatory[0].status, result.mandatory[0].credit), ("conflicting", 0))

    def test_optional_gap_does_not_block(self):
        result = assess("React required. AWS preferred.", "Built interfaces with React.")
        self.assertEqual(result.optional[0].status, "not_found")
        self.assertEqual(result.evidence_review_status, "requirements_supported")

    def test_supported_optional_contributes(self):
        result = assess("React required. AWS preferred.", "Built interfaces using React. Used AWS to deploy them.")
        self.assertEqual(result.optional[0].status, "supported")
        self.assertAlmostEqual(result.contributions["optional_skills"], 15 / 0.8)

    def test_related_technologies_get_no_credit(self):
        result = assess("JavaScript and React required", "Built tools using Node.js and React Native.")
        self.assertEqual([row.status for row in result.mandatory], ["not_found", "not_found"])

    def test_practical_use_supports_general_presence_only(self):
        chunks = [chunk("Built a demo with AWS.", section="projects")]
        general = assess("AWS required", chunks=chunks)
        professional = assess("Professional AWS experience required", chunks=chunks)
        proficient = assess("AWS proficiency required", chunks=chunks)
        self.assertEqual([result.mandatory[0].status for result in (general, professional, proficient)],
                         ["supported", "uncertain", "uncertain"])

    def test_commercial_negation_preserves_scope(self):
        text = "No commercial experience with AWS. Built a hobby demo with AWS."
        general = assess("AWS required", text)
        commercial = assess("Commercial AWS experience required", text)
        self.assertEqual((general.mandatory[0].status, commercial.mandatory[0].status), ("supported", "contradicted"))

    def test_high_score_cannot_override_mandatory_gap(self):
        result = assess("Python and AWS required. Docker preferred. 2 years overall.",
                        chunks=[chunk("Built applications using Python and Docker. 4 years overall experience.", 1)])
        self.assertEqual(result.score, 75)
        self.assertEqual(result.evidence_review_status, "review_required")


class DurationAlignmentTests(unittest.TestCase):
    def test_supported_overall_claim(self):
        row, = assess("36 months overall", "Four years of professional experience.").mandatory
        self.assertEqual((row.status, row.supported_months, row.duration_basis, row.credit), ("supported", 48, "self_reported", 1))

    def test_overall_report_below_threshold(self):
        result = assess("36 months overall", "Two years overall experience.")
        row, = result.mandatory
        self.assertEqual((row.status, row.supported_months), ("insufficient", 24))
        self.assertAlmostEqual(row.credit, 2 / 3)
        self.assertAlmostEqual(result.score, (20 * (2 / 3) + 12) / 0.35)

    def test_unknown_overall_duration_remains_unknown(self):
        row, = assess("36 months overall", "Built tools with Python.").mandatory
        self.assertEqual((row.status, row.supported_months, row.credit), ("not_found", None, 0))

    def test_attributable_skill_duration(self):
        row, = assess("18 months with Python", "Two years with Python.").mandatory
        self.assertEqual((row.criterion.kind, row.status, row.supported_months), ("skill_experience", "supported", 24))

    def test_skill_presence_does_not_establish_duration(self):
        row, = assess("18 months with Python", "Built tools with Python.").mandatory
        self.assertEqual((row.status, row.supported_months, row.credit), ("uncertain", None, 0))

    def test_overall_months_not_reused_for_skill(self):
        result = assess("18 months with Python. 36 months overall.", "Built tools with Python. Four years overall experience.")
        rows = {row.criterion.kind: (row.status, row.supported_months) for row in result.mandatory}
        self.assertEqual(rows, {"overall_experience": ("supported", 48), "skill_experience": ("uncertain", None)})

    def test_commercial_threshold_has_scope_in_parser_and_evidence(self):
        query = "2 years of commercial experience with AWS"
        for text, status in (("Three years with AWS.", "uncertain"),
                             ("Three years of commercial experience with AWS.", "supported"),
                             ("Three years of AWS commercial experience.", "supported"),
                             ("Commercial AWS experience: 36 months.", "supported"),
                             ("No commercial experience with AWS.", "contradicted")):
            with self.subTest(status=status):
                row, = assess(query, text).mandatory
                self.assertEqual((row.criterion.kind, row.criterion.scope, row.status), ("skill_experience", "commercial", status))

    def test_upper_bound_never_satisfies_threshold(self):
        row, = assess("18 months with React", "Engineer: 2020–2023\nBuilt interfaces with React.").mandatory
        self.assertEqual((row.status, row.supported_months, row.credit), ("uncertain", None, 0))

    def test_conflicting_duration_values_get_no_credit(self):
        row, = assess("18 months with Python", "Two years with Python. Three years with Python.").mandatory
        self.assertEqual((row.status, row.supported_months, row.credit), ("conflicting", None, 0))

    def test_overlapping_roles_are_counted_once(self):
        text = "First role: Jan 2020 to Dec 2022\nSecond role: Jan 2021 to Dec 2023"
        row, = assess("60 months overall", text).mandatory
        self.assertEqual((row.status, row.supported_months, row.duration_basis, row.credit), ("uncertain", 48, "observed_coverage", 0.8))

    def test_no_double_penalty_for_implied_presence(self):
        result = assess("36 months with Python. AWS required.", "Two years with Python. Built AWS tools.")
        self.assertEqual(result.component_scores["mandatory_skills"], 100)
        self.assertAlmostEqual(result.component_scores["experience"], 200 / 3)
        self.assertEqual({row.criterion.identifier for row in result.mandatory}, {"skill:aws", "skill_experience:python"})


class AlternativesAndWeightsTests(unittest.TestCase):
    def test_first_option_satisfies_group(self):
        row, = assess("React or Angular", "Built React sites.").mandatory
        self.assertEqual((row.criterion.kind, row.status, row.credit), ("alternative", "supported", 1))
        self.assertIn(("skill:react", "supported"), row.options)

    def test_second_option_satisfies_group(self):
        row, = assess("Either AWS or Azure is required", "Deployed services with Azure.").mandatory
        self.assertEqual(row.status, "supported")
        self.assertIn(("skill:azure", "supported"), row.options)

    def test_conversational_prefix_keeps_the_flat_alternative(self):
        row, = assess("Find candidates with either AWS or Azure", "Deployed services with Azure.").mandatory
        self.assertEqual((row.criterion.kind, row.status), ("alternative", "supported"))

    def test_alternative_group_without_evidence_is_not_found(self):
        result = assess("React or Angular", "Built Python tools.")
        self.assertEqual((result.mandatory[0].status, result.evidence_review_status), ("not_found", "review_required"))

    def test_group_is_one_criterion_even_with_both_options_supported(self):
        result = assess("React or Angular. Python required.", "Built React and Angular sites.")
        self.assertEqual(len(result.mandatory), 2)
        self.assertEqual(result.component_scores["mandatory_skills"], 50)

    def test_mixed_and_unknown_alternatives_require_clarification(self):
        for query in ("React or a similar framework. Python required.", "React and Angular or Vue. Python required.",
                      "React or Angular. React optional."):
            with self.subTest(query=query):
                result = assess(query, "Built Python and React sites.")
                self.assertIsNone(result.score)
                self.assertEqual(result.evidence_review_status, "clarification_required")
                self.assertTrue(all(item.status == "ambiguous" for item in result.unresolved_requirements))

    def test_alternative_intent_survives_version_2_session_serialization(self):
        model = parse_requirements("Either AWS or Azure is preferred.")
        restored = Requirements.from_payload(json.loads(json.dumps(model.to_payload())))
        result = assess(restored, "Built tools with Azure.")
        self.assertEqual(result.mandatory, ())
        self.assertEqual((result.optional[0].criterion.kind, result.optional[0].status), ("alternative", "supported"))

    def test_legacy_v2_group_without_resolved_priority_stays_ambiguous(self):
        items = tuple(Requirement("skill", "clarification", "An unspecified relationship", skill=skill,
                                  alternatives=("react", "angular")) for skill in ("React", "Angular"))
        result = assess(Requirements.from_payload(Requirements(items=items).to_payload()), "Built React sites.")
        self.assertIsNone(result.score)
        self.assertCountEqual(result.clarification, ["React", "Angular"])

    def test_no_optional_criteria_redistributes_weight(self):
        result = assess("React required. 12 months overall.", "Built React apps. Two years overall experience.")
        self.assertIsNone(result.component_scores["optional_skills"])
        self.assertEqual(result.effective_weights["optional_skills"], 0)
        self.assertAlmostEqual(result.effective_weights["mandatory_skills"], 0.5 / 0.85)

    def test_no_duration_criteria_redistributes_weight(self):
        result = assess("React required", "Built React sites.")
        self.assertIsNone(result.component_scores["experience"])
        self.assertAlmostEqual(result.score, (50 + 12) / 0.65)

    def test_optional_only_has_no_mandatory_weight(self):
        result = assess("React optional", "Built React sites.")
        self.assertIsNone(result.component_scores["mandatory_skills"])
        self.assertAlmostEqual(result.effective_weights["optional_skills"], 0.5)
        self.assertAlmostEqual(result.score, 90)

    def test_zero_applicable_weight_only_withholds_score(self):
        result = assess("Python required", "Built Python tools.", weights=ScoringWeights(0, 1, 0, 0))
        self.assertIsNone(result.score)
        self.assertIsNone(result.contributions)
        self.assertEqual(result.evidence_review_status, "requirements_supported")
        self.assertEqual(sum(result.effective_weights.values()), 0)

    def test_invalid_weight_configurations_are_rejected(self):
        for value in (-1, float("nan"), float("inf"), 1.1, True, "0.5", 0.6):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ScoringWeights(mandatory_skills=value)

    def test_score_bounds_and_component_sum(self):
        query = "Python required. AWS preferred. 24 months overall."
        maximum = assess(query, chunks=[chunk("Built tools with Python and AWS. 60 months overall experience.", 1)])
        minimum = assess(query, chunks=[chunk("Never used Python.", 0)])
        self.assertEqual((minimum.score, maximum.score), (0, 100))
        mixed = assess(query, "Built Python tools. 12 months overall experience.")
        self.assertAlmostEqual(mixed.score, sum(mixed.contributions.values()))
        self.assertAlmostEqual(sum(mixed.effective_weights.values()), 1)

    def test_duplicate_chunks_do_not_raise_semantic_alignment(self):
        chunks = [chunk("Built Python tools", 0.95), chunk("Other work", 0.2, 2)]
        duplicate = chunk(" BUILT python  tools\n", 0.95, 3)
        duplicate_id = chunk("Conflicting text for the same ID", 0.84)
        self.assertAlmostEqual(semantic_alignment(chunks), 83.75)
        self.assertEqual(semantic_alignment(chunks + [chunks[0], duplicate, duplicate_id]), semantic_alignment(chunks))

    def test_deterministic_repeated_execution(self):
        chunks = [chunk("Used Python. 2 years overall experience."), chunk("Used AWS.", 0.4, 2)]
        first = assess("Python required. AWS preferred. 36 months overall.", chunks=chunks)
        second = assess("Python required. AWS preferred. 36 months overall.", chunks=chunks)
        self.assertEqual(first, second)


class ScoringIntegrationTests(unittest.TestCase):
    def test_agent_and_matcher_publish_the_same_scoring_result(self):
        query = "React required"
        with (patch.object(job_matcher, "_load_vector_store"),
              patch.object(job_matcher, "_retrieve_chunks", return_value=[chunk("Built React sites.")])):
            direct, = job_matcher.match_job_description(query)["top_matches"]
            agent, = matching_agent.MatchingAgent().invoke(query)["candidate_shortlist"]
        for field in ("match_score", "score_assessment", "candidate_evidence", "eligible", "evidence_review"):
            self.assertEqual(direct[field], agent[field])

    def test_redacted_sources_and_stable_ids_follow_criterion(self):
        with (patch.object(job_matcher, "_load_vector_store"),
              patch.object(job_matcher, "_retrieve_chunks", return_value=[
                  chunk("Built Python tools for fixture@example.test in C:/private/example/data.txt.")])):
            row, = job_matcher.match_job_description("Python required")["top_matches"]
        serialized = json.dumps(row)
        self.assertNotIn("fixture@example.test", serialized)
        self.assertNotIn("C:/private", serialized)
        criterion, = row["score_assessment"]["mandatory"]
        evidence, = row["candidate_evidence"]["requirements"]
        self.assertEqual(criterion["criterion"]["evidence_ids"], (evidence["requirement_id"],))
        self.assertEqual(evidence["observations"][0]["source"]["document_id"], row["document_id"])

    def test_invalid_input_and_insufficient_requirements_bypass_retrieval(self):
        with patch.object(job_matcher, "_load_vector_store") as load:
            oversized = job_matcher.match_job_description("x" * (DEFAULT_LIMITS.max_interactive_query_chars + 1))
            pending = job_matcher.match_job_description("Someone with relevant skills")
        load.assert_not_called()
        self.assertEqual(oversized["error"]["code"], "resource_limit_exceeded")
        self.assertTrue(pending["requirements_for_clarification"])
        self.assertEqual(pending["unresolved_requirements"][0]["status"], "insufficient_requirements")
        self.assertEqual(pending["top_matches"], [])

    def test_evaluator_records_policy_metadata_on_controlled_job(self):
        items = [{"job_description_file": "synthetic.txt", "expected_candidates": ["Synthetic Candidate"], "job_id": "fixture"}]
        with (patch.object(evaluation, "load_golden_dataset", return_value=items),
              patch.object(evaluation, "load_job_description", return_value="Python required"),
              patch.object(job_matcher, "_load_vector_store"),
              patch.object(job_matcher, "_retrieve_chunks", return_value=[chunk("Built Python tools.")])):
            metrics = evaluation.evaluate()
        job, = metrics["per_job_results"]
        self.assertEqual((job["scoring_policy_version"], job["scored_candidates"], job["top_1_hit"]), ("2.0", 1, True))
