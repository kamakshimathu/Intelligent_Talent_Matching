import json
import unittest
from hashlib import sha256
from unittest.mock import patch

from matching_agent import MatchingAgent
from requirements_model import Requirements
from scripts.m6_dataset import load_dataset


def chunk(name, text, relevance=0.8):
    filename = name + ".txt"
    return {"text": text, "relevance": relevance, "metadata": {
        "candidate_name": name, "resume_path": filename, "section": "experience",
        "document_id": sha256(filename.encode()).hexdigest(), "chunk_id": sha256(text.encode()).hexdigest(),
    }}


class ConversationStateTests(unittest.TestCase):
    def setUp(self):
        self.agent = MatchingAgent()
        self.rows = [
            chunk("Emma", "Built Python and Java services. Deployed AWS resources.", 0.9),
            chunk("John", "Built Python and Java services. Used Docker.", 0.7),
        ]

    def search(self, query="Python and AWS required.", state=None, *, rows=None):
        with patch("job_matcher._load_vector_store"), patch(
            "job_matcher._retrieve_chunks", return_value=self.rows if rows is None else rows,
        ):
            return self.agent.invoke(query, state)

    def fail(self, query, state=None):
        with patch("job_matcher._load_vector_store", side_effect=OSError("synthetic failed dependency")):
            return self.agent.invoke(query, state)

    def assert_active_unchanged(self, previous, current):
        for field in ("requirements", "job_description", "candidate_ranking", "candidate_shortlist",
                      "deep_analysis", "last_successful_search", "previous_candidate_shortlist"):
            with self.subTest(field=field):
                self.assertEqual(current[field], previous[field])

    def test_initial_success_commits_requirements_ranking_and_evidence_together(self):
        state = self.search()
        self.assertEqual(state["turn_outcome"], "search_results")
        self.assertEqual(Requirements.from_payload(state["requirements"]).mandatory_skills, ["Python", "AWS"])
        self.assertTrue(state["job_description"])
        self.assertTrue(state["candidate_shortlist"][0]["candidate_evidence"]["requirements"])
        self.assertEqual(len(state["deep_analysis"]), 2)
        self.assertEqual(len(state["last_successful_search"]["candidates"]), 2)
        self.assertIsNone(state["error"])

    def test_failed_initial_search_leaves_no_active_results_and_can_recover(self):
        failure = self.fail("Java required.")
        self.assert_active_unchanged(self.agent.initial_state(), failure)
        self.assertEqual(failure["turn_outcome"], "technical_failure")
        self.assertNotIn("remain active", failure["report"])
        recovered = self.search("Python required.", failure)
        self.assertEqual(recovered["turn_outcome"], "search_results")
        self.assertEqual(Requirements.from_payload(recovered["requirements"]).mandatory_skills, ["Python"])
        self.assertIsNone(recovered["error"])

    def test_failed_refinements_and_new_search_keep_the_last_successful_result(self):
        state = self.search()
        before = json.dumps(state)
        failed = self.fail("Make AWS optional instead.", state)
        for query in ("Make Docker mandatory.", "Java required."):
            failed = self.fail(query, failed)
            self.assert_active_unchanged(state, failed)
            self.assertEqual(failed["turn_outcome"], "technical_failure")
            self.assertIn("previous successful search results remain active", failed["report"])
            self.assertFalse(failed["ranking_changes"])
            self.assertFalse(failed["pending_requirements"])
        self.assertEqual(json.dumps(state), before)
        compared = self.agent.invoke("Compare Emma and John.", failed)
        self.assertTrue(compared["comparison"]["success"])
        self.assertIsNone(compared["error"])
        self.assert_active_unchanged(state, compared)
        refined = self.search("Make AWS optional instead.", compared)
        self.assertEqual(Requirements.from_payload(refined["requirements"]).optional_skills, ["AWS"])
        self.assertFalse(any("Docker" in line for line in refined["ranking_changes"]))
        self.assertTrue(any("AWS (mandatory → optional)" in line for line in refined["ranking_changes"]))
        self.assertEqual(refined["previous_candidate_shortlist"], state["candidate_shortlist"])

    def test_duration_refinement_keeps_other_requirements_and_provenance(self):
        initial = self.search("Python required. At least 60 months overall experience.")
        before = Requirements.from_payload(initial["requirements"])
        revised = self.search("Change to 36 months of overall experience.", initial)
        after = Requirements.from_payload(revised["requirements"])
        self.assertEqual(revised["current_intent"], "REFINE_REQUIREMENTS")
        self.assertEqual(after.overall_minimum.minimum_months, 36)
        self.assertEqual(after.overall_minimum.source, "refinement")
        self.assertEqual(next(item for item in before.items if item.skill == "Python"),
                         next(item for item in after.items if item.skill == "Python"))
        self.assertIn("minimum experience", revised["report"].casefold())

    def test_valid_empty_search_clears_previous_results_and_malformed_hits_do_not(self):
        initial = self.search()
        malformed = self.search("Java required.", initial, rows=[{"text": "Synthetic", "metadata": {}, "relevance": 0.8}])
        self.assertEqual(malformed["turn_outcome"], "technical_failure")
        self.assert_active_unchanged(initial, malformed)
        empty = self.search("Java required.", malformed, rows=[])
        self.assertEqual(empty["turn_outcome"], "search_empty")
        self.assertEqual(empty["candidate_ranking"]["status"], "empty")
        self.assertEqual(empty["candidate_ranking"]["retrieved_chunks"], 0)
        self.assertEqual(Requirements.from_payload(empty["requirements"]).mandatory_skills, ["Java"])
        self.assertFalse(empty["candidate_shortlist"])
        self.assertFalse(empty["last_successful_search"]["candidates"])
        self.assertFalse(empty["deep_analysis"])
        self.assertIsNone(empty["error"])
        comparison = self.agent.invoke("Compare Emma and John.", empty)
        self.assertIn("active search returned no candidates", comparison["report"])

    def test_pending_clarification_stays_separate_and_uses_last_successful_snapshot(self):
        active = self.search("Java required.")
        proposed = "Python required. AWS mandatory. AWS not required."
        pending = self.search(proposed, active)
        self.assertEqual(pending["turn_outcome"], "clarification_required")
        self.assert_active_unchanged(active, pending)
        self.assertEqual(Requirements.from_payload(pending["pending_requirements"]).clarification_labels(), ["AWS"])
        self.assertIn("Pending requirements", pending["report"])
        self.assertNotIn("Emma", pending["report"])
        self.assertFalse(pending["ranking_changes"])
        comparison = self.agent.invoke("Compare Emma and John.", pending)
        self.assertIn("pending requirements still need clarification", comparison["report"])
        self.assertFalse(comparison["requirements_for_clarification"])
        self.assertEqual(comparison["pending_requirements"], pending["pending_requirements"])
        failure = self.fail("Make AWS mandatory.", comparison)
        self.assertEqual(failure["pending_requirements"], pending["pending_requirements"])
        self.assert_active_unchanged(active, failure)
        corrected = self.search("Make AWS optional instead.", failure)
        model = Requirements.from_payload(corrected["requirements"])
        self.assertEqual(model.mandatory_skills, ["Python"])
        self.assertEqual(model.optional_skills, ["AWS"])
        self.assertFalse(corrected["pending_requirements"])
        self.assertFalse(corrected["unresolved_requirements"])
        self.assertEqual(corrected["previous_candidate_shortlist"], active["candidate_shortlist"])
        self.assertTrue(any("Java" in line and "Python" in line for line in corrected["ranking_changes"]))

    def test_frozen_scope_correction_preserves_active_search_until_retry_succeeds(self):
        dataset, _, _ = load_dataset()
        case, = [row for row in dataset["scenarios"] if row["id"] == "conversation-clarification-state-resolve-scope"]
        initial, proposal, correction = (turn["prompt"] for turn in case["turns"])
        active = self.search(initial)
        pending = self.search(proposal, active)
        self.assertEqual(pending["turn_outcome"], "clarification_required")
        self.assert_active_unchanged(active, pending)
        failed = self.fail(correction, pending)
        self.assertEqual(failed["turn_outcome"], "technical_failure")
        self.assert_active_unchanged(active, failed)
        self.assertEqual(failed["pending_requirements"], pending["pending_requirements"])
        corrected = self.search(correction, failed)
        self.assertEqual(corrected["turn_outcome"], "search_results")
        self.assertFalse(corrected["pending_requirements"])
        self.assertEqual(corrected["previous_candidate_shortlist"], active["candidate_shortlist"])
        contract = Requirements.from_payload(corrected["requirements"])
        duration, = [item for item in contract.active_items if item.kind == "overall_experience"]
        self.assertEqual((duration.priority, duration.minimum_months), ("optional", 36))

    def test_scope_correction_variant_retains_mandatory_duration(self):
        active = self.search("Python required.")
        pending = self.search("Familiarity with Go and Docker, 18 months required.", active)
        self.assertEqual(pending["turn_outcome"], "clarification_required")
        corrected = self.search("Change to 24 months of total experience.", pending)
        self.assertEqual(corrected["turn_outcome"], "search_results")
        self.assertFalse(corrected["pending_requirements"])
        duration = Requirements.from_payload(corrected["requirements"]).overall_minimum
        self.assertEqual((duration.priority, duration.minimum_months), ("mandatory", 24))

    def test_scope_correction_without_priority_asks_for_priority_and_keeps_active_search(self):
        active = self.search("Python required.")
        pending = self.search("Experience with Python and AWS, 3 years.", active)
        self.assertEqual(pending["turn_outcome"], "clarification_required")
        unresolved = self.search("Change to 36 months of overall experience.", pending)
        self.assertEqual(unresolved["turn_outcome"], "clarification_required")
        self.assertIn("whether it is mandatory or optional", unresolved["report"])
        self.assert_active_unchanged(active, unresolved)

    def test_technical_failure_while_considering_ambiguous_text_is_not_clarification(self):
        active = self.search()
        failed = self.fail("Python required. AWS mandatory. AWS not required.", active)
        self.assertEqual(failed["turn_outcome"], "technical_failure")
        self.assertFalse(failed["pending_requirements"])
        self.assert_active_unchanged(active, failed)
        pending_initial = self.search("AWS mandatory. AWS not required.", rows=[])
        self.assertEqual(pending_initial["turn_outcome"], "clarification_required")
        self.assertFalse(pending_initial["candidate_ranking"])
        self.assertFalse(pending_initial["last_successful_search"])
        self.assertTrue(pending_initial["pending_requirements"])
        fresh = self.search("Java required.", pending_initial)
        self.assertEqual(fresh["turn_outcome"], "search_results")
        self.assertFalse(fresh["pending_requirements"])
        self.assertFalse(fresh["requirements_for_clarification"])

    def test_read_only_turns_clear_stale_output_and_preserve_transcript(self):
        initial = self.search()
        compared = self.agent.invoke("Compare Emma and John.", initial)
        self.assertTrue(compared["comparison"]["success"])
        failed_comparison = self.agent.invoke("Compare Emma and nobody.", compared)
        self.assertEqual(failed_comparison["turn_outcome"], "invalid_request")
        self.assertFalse(failed_comparison["comparison"]["success"])
        self.assertNotIn("candidates", failed_comparison["comparison"])
        explained = self.agent.invoke("Explain rank 1.", failed_comparison)
        self.assertTrue(explained["ranking_explanation"])
        self.assertFalse(explained["comparison"])
        self.assertIsNone(explained["error"])
        interview = self.agent.invoke("Generate one interview question for Emma.", explained)
        self.assertTrue(interview["interview_questions"])
        self.assertFalse(interview["ranking_explanation"])
        failed = self.agent.invoke("Generate one interview question for nobody.", interview)
        self.assertFalse(failed["interview_plan"])
        self.assertFalse(failed["interview_questions"])
        invalid = self.agent.invoke("rejected\0input", interview)
        self.assertFalse(invalid["interview_questions"])
        self.assertEqual(invalid["turn_outcome"], "invalid_request")
        self.assertEqual(invalid["messages"], interview["messages"])
        self.assertNotIn("rejected", json.dumps(invalid))
        self.assertNotIn("request", invalid)
        self.assert_active_unchanged(initial, failed)
        self.assert_active_unchanged(initial, invalid)

    def test_processing_exception_and_untrusted_error_response_cannot_leak_or_partially_commit(self):
        initial = self.search()
        path = r"C:\Users\synthetic\private\fixture.txt"
        unsafe = "synthetic unsafe diagnostic " + path
        with patch("matching_agent.format_report", side_effect=ValueError(unsafe)):
            renderer_failure = self.search("Make AWS optional instead.", initial)
        with patch("matching_agent.match_job_description", return_value={
            "success": False, "message": unsafe * 100, "error": {"code": "synthetic_error", "message": unsafe},
        }):
            matcher_failure = self.agent.invoke("Make AWS optional instead.", initial)
        with patch("matching_agent.format_interview", side_effect=ValueError(unsafe)):
            interview_failure = self.agent.invoke("Generate one interview question for Emma.", initial)
        self.assertFalse(interview_failure["interview_plan"])
        self.assertFalse(interview_failure["interview_questions"])
        for failure in (renderer_failure, matcher_failure, interview_failure):
            self.assert_active_unchanged(initial, failure)
            self.assertEqual(failure["turn_outcome"], "technical_failure")
            self.assertNotIn("fixture.txt", json.dumps(failure))
            self.assertNotIn("diagnostic", json.dumps(failure))
            self.assertLess(len(failure["report"]), 200)

    def test_independent_sessions_reset_and_execution_mode_parity(self):
        active = self.search()
        other = MatchingAgent().initial_state()
        pending = self.search("Python required. AWS mandatory. AWS not required.", active)
        failure = self.fail("Make AWS optional.", pending)
        self.agent.graph = None
        self.assertEqual(failure, self.fail("Make AWS optional.", pending))
        self.assertEqual(pending, self.search("Python required. AWS mandatory. AWS not required.", active))
        reset = self.agent.initial_state()
        self.assertEqual(reset, other)
        self.assertFalse(reset["messages"])
        self.assertFalse(reset["pending_requirements"])
        self.assertFalse(reset["candidate_ranking"])
        self.assertTrue(pending["pending_requirements"])
        self.assertTrue(active["candidate_ranking"])
