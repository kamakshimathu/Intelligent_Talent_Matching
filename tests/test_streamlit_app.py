import unittest
from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


def chunk(source, text, relevance):
    return {"text": text, "relevance": relevance, "metadata": {
        "candidate_name": "Synthetic Alex", "resume_path": source, "section": "experience",
        "document_id": sha256(source.encode()).hexdigest(), "chunk_id": sha256(text.encode()).hexdigest(),
    }}


@unittest.skipUnless(find_spec("streamlit"), "Streamlit is available in the pinned runtime environment")
class StreamlitWorkspaceTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest

        self.app_test = AppTest
        self.store = self.enterContext(patch("job_matcher._load_vector_store"))
        rows = [chunk("alpha.txt", "Built Python services. Deployed AWS resources.", 0.9),
                chunk("beta.txt", "Maintained Java services.", 0.8)]
        self.retrieve = self.enterContext(patch("job_matcher._retrieve_chunks", return_value=rows))
        self.app = self.new_session()

    def new_session(self):
        app = self.app_test.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        return app

    def state(self):
        return self.app.session_state["agent_state"]

    def navigate(self, page):
        self.app.radio(key="_itm_page").set_value(page).run()
        self.assertFalse(self.app.exception)

    def click(self, label):
        next(button for button in self.app.button if button.label == label).click().run()
        self.assertFalse(self.app.exception)

    def search(self, query="Python required. AWS optional."):
        self.navigate("Search")
        self.app.text_area(key="_itm_search_input").set_value(query)
        self.click("Search synthetic resumes")

    def refine(self, query):
        next(widget for widget in self.app.text_input if widget.label == "Refinement or clarification").set_value(query)
        self.click("Apply refinement")

    def test_empty_overview_example_and_reruns_do_not_search(self):
        self.assertEqual(self.app.title[0].value, "Intelligent Talent Matching")
        self.assertFalse(self.state()["last_successful_search"])
        self.click("Use Python backend example")
        self.assertIn("72 months", self.app.text_area(key="_itm_search_input").value)
        self.navigate("Shortlist")
        self.assertIn("Run a search", self.app.info[0].value)
        self.navigate("Search")
        self.app.run()
        self.assertIn("72 months", self.app.text_area(key="_itm_search_input").value)
        self.retrieve.assert_not_called()

    def test_shortlist_groups_detail_components_unavailable_score_and_no_extra_retrieval(self):
        self.search()
        groups = self.state()["candidate_ranking"]["groups"]
        supported, = groups["supported"]
        review, = groups["evidence_review"]
        self.assertEqual(supported["candidate_name"], review["candidate_name"])
        self.assertNotEqual(supported["candidate_id"], review["candidate_id"])
        self.navigate("Shortlist")
        self.assertEqual([tab.label for tab in self.app.tabs], ["Supported evidence (1)", "Evidence review (1)"])
        self.app.button(key="_itm_inspect_" + supported["candidate_id"]).click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("Score breakdown", " ".join(item.value for item in self.app.markdown))
        self.assertTrue(any("Contribution" in item.value for item in self.app.caption))
        self.assertTrue(any(item.label == "Technical source details" for item in self.app.expander))
        self.assertTrue(any(len(item.value.removeprefix("Chunk ID ")) == 64 for item in self.app.text
                            if item.value.startswith("Chunk ID ")))
        self.assertTrue(any("Characters " in item.value for item in self.app.caption))
        self.click("Back to candidates")
        self.state()["candidate_ranking"]["groups"]["evidence_review"][0]["match_score"] = None
        self.app.button(key="_itm_inspect_" + review["candidate_id"]).click().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("Alignment** · Unavailable" in item.value for item in self.app.markdown))
        self.assertEqual(self.retrieve.call_count, 1)

    def test_duplicate_name_comparison_starts_distinct_and_supports_stacked_details(self):
        self.search()
        self.navigate("Compare")
        left = self.app.selectbox(key="_itm_compare_first")
        right = self.app.selectbox(key="_itm_compare_second")
        self.assertNotEqual(left.value, right.value)
        self.assertTrue(any("precedence" in text.value for text in self.app.text))
        self.app.toggle(key="_itm_compare_stack").set_value(True).run()
        self.assertFalse(self.app.exception)
        self.app.selectbox(key="_itm_compare_second").set_value(left.value).run()
        self.assertIn("Choose two distinct candidates", self.app.info[0].value)
        self.navigate("Evaluation")
        self.navigate("Compare")
        self.assertEqual(self.app.selectbox(key="_itm_compare_second").value, left.value)
        self.assertIn("Choose two distinct candidates", self.app.info[0].value)
        self.assertEqual(self.retrieve.call_count, 1)

    def test_same_group_comparison_keeps_the_authoritative_numeric_explanation(self):
        self.retrieve.return_value[1] = chunk("beta.txt", "Built Python and AWS services for exports.", 0.899999999997)
        self.search()
        from matching_agent import compare_candidates

        self.navigate("Compare")
        selected = [self.app.selectbox(key=key).value for key in ("_itm_compare_first", "_itm_compare_second")]
        exact = compare_candidates(selected, self.state())["explanation"]
        summary = next(item.value for item in self.app.text if "unrounded alignment scores" in item.value)
        self.assertIn("Both round to the same display score.", summary)
        self.assertNotIn("[redacted]", exact)
        expander = next(item for item in self.app.expander if item.label == "Exact ranking details")
        self.assertEqual(expander.text[0].value, exact)
        self.assertEqual(self.retrieve.call_count, 1)

    def test_focused_interview_and_conversational_explanation_reuse_active_results(self):
        self.search()
        self.navigate("Interviews")
        self.app.number_input[0].set_value(2)
        next(widget for widget in self.app.text_input if widget.label == "Focus topics (optional)").set_value("Python")
        self.click("Generate questions")
        self.assertTrue(any("Generated 2 of 2 questions" in item.value for item in self.app.markdown))
        self.assertTrue(any("Hypothetical follow" in item.value for item in self.app.caption))
        self.assertTrue(any("Mandatory criteria covered" in item.value for item in self.app.caption))
        self.navigate("Assistant")
        self.app.chat_input[0].set_value("Explain rank 1.").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.state()["ranking_explanation"])
        before = len(self.state()["messages"])
        self.app.run()
        self.assertEqual(len(self.state()["messages"]), before)
        self.assertEqual(self.retrieve.call_count, 1)

    def test_pending_clarification_failed_refinement_and_recovery_preserve_state(self):
        self.search("Python required for billing work.")
        initial = deepcopy(self.state()["last_successful_search"])
        self.search("Experience with Python and AWS, 3 years preferred.")
        self.assertIn("Pending requirements", [item.value for item in self.app.subheader])
        self.assertIn("Active requirements", [item.value for item in self.app.subheader])
        self.assertEqual(self.state()["last_successful_search"], initial)
        self.store.side_effect = OSError("Private location C:\\private\\index")
        self.refine("Change to 36 months of overall experience.")
        self.assertTrue(self.app.error)
        self.assertNotIn("private", self.app.error[0].value)
        self.assertEqual(self.state()["last_successful_search"], initial)
        self.assertTrue(self.state()["pending_requirements"])
        self.store.side_effect = None
        self.refine("Change to 36 months of overall experience.")
        self.assertFalse(self.state()["pending_requirements"])
        self.assertEqual(self.state()["turn_outcome"], "search_results")
        self.assertTrue(any("Minimum 36 months" in item.value for item in self.app.markdown))

    def test_long_history_retains_the_complete_redacted_report_after_rerun(self):
        self.navigate("Assistant")
        self.state()["messages"] = [{"role": "assistant", "content": "Candidate findings\n"
                                      + ("Review the source before scoring.\n" * 25)
                                      + "Final note. Contact analyst@example.test."}]
        for _ in range(2):
            self.app.run()
            expander = next(item for item in self.app.expander if item.label == "Read full response")
            self.assertIn("Final note.", expander.text[0].value)
            self.assertNotIn("analyst@example.test", expander.text[0].value)
        self.retrieve.assert_not_called()

    def test_valid_empty_and_insufficient_candidate_messages(self):
        self.search()
        self.retrieve.return_value = []
        self.search()
        self.assertEqual(self.state()["turn_outcome"], "search_empty")
        self.assertFalse(self.state()["last_successful_search"]["candidates"])
        self.navigate("Shortlist")
        self.assertIn("returned no candidates", self.app.info[0].value)
        self.navigate("Compare")
        self.assertTrue(any("At least two" in item.value for item in self.app.info))

    def test_invalid_input_and_evidence_review_only_are_visible(self):
        self.search("")
        self.assertTrue(self.app.error)
        self.retrieve.assert_not_called()
        self.retrieve.return_value = self.retrieve.return_value[1:]
        self.search("Python required.")
        self.navigate("Shortlist")
        self.assertIn("No candidates have supported mandatory evidence", self.app.info[0].value)
        self.assertEqual([tab.label for tab in self.app.tabs], ["Evidence review (1)"])

    def test_independent_sessions_and_reset_clear_only_the_active_workspace(self):
        self.search()
        other = self.new_session()
        self.assertFalse(other.session_state["agent_state"]["messages"])
        self.assertTrue(self.state()["last_successful_search"])
        reset = next(button for button in self.app.sidebar.button if button.label == "Reset workspace")
        reset.click().run()
        self.assertFalse(self.state()["messages"])
        self.assertFalse(self.state()["last_successful_search"])
        self.assertEqual(self.app.title[0].value, "Intelligent Talent Matching")
        self.navigate("Search")
        self.assertEqual(self.app.text_area(key="_itm_search_input").value, "")
        self.assertEqual(self.retrieve.call_count, 1)

    def test_evaluation_distinguishes_benchmarks_from_live_session(self):
        self.navigate("Evaluation")
        self.assertIn("Historical supported Recall@10", [item.label for item in self.app.metric])
        self.assertIn("Current session", [item.value for item in self.app.subheader])
        self.assertTrue(any("post-discovery" in item.value for item in self.app.caption))
        self.retrieve.assert_not_called()
