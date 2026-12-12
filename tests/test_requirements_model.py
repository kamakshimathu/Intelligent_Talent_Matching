import json
import unittest
from dataclasses import replace
from unittest.mock import patch

import job_matcher
import matching_agent
from requirements_model import (
    Requirement,
    Requirements,
    parse_requirements,
    refine_requirements,
)
from resource_limits import DEFAULT_LIMITS


def _skill(label, priority="mandatory"):
    return Requirement("skill", priority, label, skill=label)


def _chunk(name, text, relevance, years=0):
    return {
        "text": text,
        "metadata": {
            "candidate_name": name, "resume_path": name + ".txt", "section": "experience",
            "experience_years": years,
        },
        "relevance": relevance,
    }


class RequirementsModelTests(unittest.TestCase):
    def test_valid_model_round_trips_the_versioned_contract(self):
        items = (_skill("React"), _skill("AWS", "optional"),
                 Requirement("overall_experience", "mandatory", "At least 5 years", minimum_years=5))
        model = Requirements("Original description", "Engineer", items)
        self.assertEqual(model.mandatory_skills, ["React"])
        self.assertEqual(model.optional_skills, ["AWS"])
        self.assertEqual(model.minimum_overall_years, 5)
        self.assertEqual(Requirements.from_payload(json.loads(json.dumps(model.to_payload()))), model)

    def test_separates_explicit_priorities_in_coordinated_text_and_headings(self):
        for text in (
            "React required and AWS preferred. Docker optional.",
            "Required skills:\nReact\nOptional skills:\nAWS and Docker",
        ):
            with self.subTest(text=text):
                model = parse_requirements(text)
                self.assertEqual(model.mandatory_skills, ["React"])
                self.assertEqual(model.optional_skills, ["AWS", "Docker"])

    def test_deduplicates_normalized_skills_without_losing_source_phrases(self):
        original = _skill(" ReactJS ")
        model = Requirements(items=(original, original, _skill("React.js")))
        self.assertEqual(model.mandatory_skills, ["React"])
        self.assertEqual([item.identifier for item in model.items], ["skill:react", "skill:react"])
        self.assertEqual([item.original_text for item in model.items], [" ReactJS ", "React.js"])

    def test_opposing_priorities_and_different_minima_require_clarification(self):
        model = parse_requirements("AWS required. Amazon Web Services optional. 3 years experience. 5 years experience.")
        self.assertEqual(set(model.conflicts), {"skill:aws", "overall_experience"})
        self.assertEqual(set(model.clarification_labels()), {"AWS", "Overall experience"})
        self.assertEqual(model.skills, [])
        self.assertIsNone(model.minimum_overall_years)

    def test_invalid_experience_thresholds_are_rejected(self):
        for value in (-1, True, 1.5, "5", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Requirement("overall_experience", "mandatory", "Synthetic threshold", minimum_years=value)
        for text in ("-5 years experience", "2.5 years experience"):
            self.assertIsNone(parse_requirements(text).minimum_overall_years)

    def test_skill_specific_duration_is_separate_from_overall_minimum(self):
        model = parse_requirements("3 years of Python experience and at least 5 years overall")
        tenure, = model.skill_experience
        self.assertEqual((tenure.identifier, tenure.minimum_years), ("skill_experience:python", 3))
        self.assertEqual(model.minimum_overall_years, 5)
        self.assertIsNone(parse_requirements("3 years of experience with Python").minimum_overall_years)

    def test_alternatives_remain_unresolved_and_negation_stays_non_required(self):
        model = parse_requirements("Python or Java required. AWS not required.")
        self.assertCountEqual(model.clarification_labels(), ["Python", "Java"])
        self.assertEqual(model.not_required_skills, ["AWS"])
        self.assertEqual(model.mandatory_skills, [])
        self.assertEqual(model.optional_skills, [])

    def test_empty_requirements_can_be_represented(self):
        self.assertEqual(parse_requirements(""), Requirements())
        self.assertEqual(Requirements().skills, [])
        self.assertIsNone(Requirements().minimum_overall_years)

    def test_invalid_field_types_and_payloads_are_rejected(self):
        valid = Requirements(items=(_skill("Python"),)).to_payload()
        item = valid["items"][0]
        for invalid in (
            {**valid, "items": [None]}, {**valid, "role": 7}, {**valid, "schema_version": True},
            {**valid, "items": [{**item, "priority": "unknown"}]},
            {**valid, "items": [{**item, "skill": 1}]},
            {**valid, "items": [{**item, "source": []}]},
            {**valid, "items": [{k: v for k, v in item.items() if k != "source"}]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Requirements.from_payload(invalid)

    def test_refinement_records_provenance_and_preserves_unchanged_source(self):
        initial = parse_requirements("  React required. AWS optional.  ")
        updated = refine_requirements(initial, "Make AWS mandatory")
        self.assertEqual(updated.original_text, initial.original_text)
        self.assertEqual(updated.mandatory_skills, ["React", "AWS"])
        react, aws = updated.items
        self.assertEqual((react.source, react.original_text), ("job_description", "React required"))
        self.assertEqual((aws.source, aws.original_text), ("refinement", "Make AWS mandatory"))

    def test_scope_correction_retains_explicit_preference_and_refinement_provenance(self):
        original = "Experience with Python and AWS, 3 years preferred. Docker optional."
        pending = parse_requirements(original)
        self.assertEqual(pending.clarification_labels(), ["Overall experience"])
        feedback = "Change to 36 months of overall experience."
        revised = refine_requirements(Requirements.from_payload(pending.redacted().to_payload()), feedback)
        self.assertEqual(revised.clarification_labels(), [])
        self.assertEqual(revised.original_text, original)
        self.assertEqual([item for item in revised.items if item.skill], [item for item in pending.items if item.skill])
        duration, = [item for item in revised.active_items if item.kind == "overall_experience"]
        self.assertEqual((duration.priority, duration.minimum_months, duration.source), ("optional", 36, "refinement"))
        self.assertTrue(duration.explicit_priority)
        self.assertEqual(feedback[slice(*duration.span)], "36 months")

    def test_scope_correction_keeps_priority_pending_when_unspecified_or_conflicting(self):
        for original in (
            "Experience with Python and AWS, 3 years.",
            "Experience with Python and AWS, 3 years mandatory optional.",
            "Experience with Python and AWS, 2 to 3 years preferred.",
            "Experience with Python and AWS, 3 years preferred. Experience with SQL, 4 years required.",
        ):
            with self.subTest(original=original):
                revised = refine_requirements(parse_requirements(original), "Change to 36 months of overall experience.")
                duration = next(item for item in revised.clarification_items if item.kind == "overall_experience")
                self.assertEqual(duration.priority, "clarification")
                self.assertEqual(duration.minimum_months, 36)

    def test_scope_correction_leaves_unrelated_ambiguity_and_provenance_unchanged(self):
        pending = parse_requirements("Java required. Java optional. Experience with Python and AWS, 3 years preferred.")
        revised = refine_requirements(pending, "Change to 36 months of overall experience.")
        self.assertEqual(set(pending.clarification_labels()), {"Java", "Overall experience"})
        self.assertEqual(revised.clarification_labels(), ["Java"])
        self.assertEqual([item for item in revised.items if item.skill], [item for item in pending.items if item.skill])

    def test_unqualified_duplicate_or_refinement_cannot_promote_optional_skill(self):
        original = parse_requirements("AWS optional. AWS.")
        self.assertEqual(original.optional_skills, ["AWS"])
        self.assertEqual(refine_requirements(original, "Actually AWS").optional_skills, ["AWS"])


class RequirementsIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(job_matcher, "_load_vector_store"))
        self.retrieval = self.enterContext(patch.object(job_matcher, "_retrieve_chunks", return_value=[
            _chunk("Synthetic React", "Built interfaces using React.", 1.0),
            _chunk("Synthetic Both", "Built tools with React and AWS.", 0.0, 7),
        ]))

    def test_optional_skill_does_not_block_the_best_candidate_before_shortlist(self):
        query = "Find candidates with React required. AWS preferred."
        direct = job_matcher.match_job_description(query, top_k_candidates=1)
        candidate, = direct["top_matches"]
        self.assertEqual(candidate["candidate_name"], "Synthetic React")
        self.assertTrue(candidate["eligible"])
        self.assertEqual(candidate["failed_requirements"], [])

    def test_agent_passes_its_contract_to_matcher_without_reparsing_retrieval_text(self):
        query = "Find candidates with React required. AWS preferred."
        with patch.object(matching_agent, "match_job_description", wraps=job_matcher.match_job_description) as matcher:
            state = matching_agent.MatchingAgent().invoke(query)
        handed_off = matcher.call_args.kwargs["requirements"]
        self.assertEqual(Requirements.from_payload(state["requirements"]), handed_off)
        self.assertEqual(handed_off, parse_requirements(query))
        # The retrieval string can contain extra terms that are not eligibility requirements.
        result = job_matcher.match_job_description("React, AWS, Java", requirements=handed_off)
        self.assertTrue(result["top_matches"][0]["eligible"])
        self.assertEqual([row["candidate_id"] for row in state["candidate_shortlist"]],
                         [row["candidate_id"] for row in result["top_matches"]])
        by_name = {row["candidate_name"]: row["score_assessment"] for row in result["top_matches"]}
        for row in state["candidate_shortlist"]:
            self.assertEqual(row["score_assessment"], by_name[row["candidate_name"]])

    def test_equivalent_inputs_preserve_scoring_and_order(self):
        query = "React required. AWS required."
        via_text = job_matcher.match_job_description(query)
        via_model = job_matcher.match_job_description(query, requirements=parse_requirements(query))
        self.assertEqual(via_text, via_model)
        either, react = via_text["top_matches"]
        self.assertEqual([(row["candidate_name"], row["eligible"]) for row in (either, react)],
                         [("Synthetic Both", True), ("Synthetic React", False)])
        self.assertAlmostEqual(either["match_score"], 50 / 0.65)
        self.assertAlmostEqual(react["match_score"], 40 / 0.65)

    def test_unresolved_requirements_withhold_scores_and_duration_requires_review(self):
        result = job_matcher.match_job_description("React required. AWS required. AWS optional. 4 years of React experience.")
        self.assertEqual(result["requirements_for_clarification"], ["AWS"])
        row = result["top_matches"][0]
        self.assertFalse(row["eligible"])
        self.assertIsNone(row["match_score"])
        duration, = row["score_assessment"]["mandatory"]
        self.assertEqual((duration["criterion"]["kind"], duration["status"]), ("skill_experience", "uncertain"))

    def test_missing_duration_is_a_review_gap_without_a_reported_zero(self):
        result = job_matcher.match_job_description("React required. 5 years experience.")
        candidate = next(row for row in result["top_matches"] if row["candidate_name"] == "Synthetic React")
        self.assertIsNone(candidate["experience_years"])
        self.assertFalse(candidate["eligible"])
        self.assertEqual(candidate["evidence_review"]["recorded_failures"], [])
        self.assertTrue(candidate["evidence_review"]["requires_verification"])
        self.assertIn("requires human verification", candidate["failed_requirements"][0])

    def test_zero_minimum_keeps_a_candidate_with_unknown_duration_eligible(self):
        query = "Find candidates with React required. Minimum 0 years experience."
        direct = job_matcher.match_job_description(query)["top_matches"]
        agent = matching_agent.MatchingAgent().invoke(query)["candidate_shortlist"]
        for candidates in (direct, agent):
            row = next(candidate for candidate in candidates if candidate["candidate_name"] == "Synthetic React")
            self.assertIsNone(row["experience_years"])
            self.assertTrue(row["eligible"])

    def test_limits_and_redaction_apply_to_the_new_contract_boundary(self):
        limits = replace(DEFAULT_LIMITS, max_interactive_query_chars=25)
        oversized = Requirements("x" * 26)
        error = job_matcher.match_job_description("React", requirements=oversized, limits=limits)
        self.assertEqual(error["error"]["code"], "resource_limit_exceeded")
        invalid = job_matcher.match_job_description("React", requirements={})
        self.assertEqual(invalid["error"]["code"], "invalid_input")
        self.retrieval.assert_not_called()
        state = matching_agent.MatchingAgent().invoke("Find candidates with React. Contact fixture@example.test")
        self.assertNotIn("fixture@example.test", json.dumps(state))
        self.assertIn("[redacted]", state["requirements"]["original_text"])


if __name__ == "__main__":
    unittest.main()
