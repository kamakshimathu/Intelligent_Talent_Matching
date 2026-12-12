import json
import os
import runpy
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import Mock, patch

import fs_tools
import job_matcher
import ui
from matching_agent import MatchingAgent

_EMAIL = "fixture.contact@example.test"
_PHONE = "+1 (202) 555-0107"
_KEY = "synthetic-credential-fixture"
_QUERY = "Find candidates with Python and 5+ years of experience"


def _chunk(name, path, text, years, relevance, section="experience"):
    return {
        "text": text,
        "metadata": {"candidate_name": name, "resume_path": path, "experience_years": years, "section": section},
        "relevance": relevance,
    }


def _retrieval_fixture():
    path = r"E:\Private directory\corpus\strong.txt"
    return [
        _chunk("Synthetic Strong", path, f"Synthetic Strong\nEmail: {_EMAIL}", 7, 0.75, "header"),
        _chunk("Synthetic Strong", path, f"Built Python tools. Seven years overall experience. {_EMAIL} • {_PHONE}", 7, 0.75),
        _chunk("Synthetic Short", "/home/private/synthetic/short.txt", "Built Python tools. Two years overall experience.", 2, 1),
        _chunk("Synthetic Unknown", "/home/private/synthetic/unknown.txt", "Built Python tools.", 0, 0.9),
        _chunk("Synthetic Gap", "/home/private/synthetic/gap.txt", "Built Java tools. Eight years overall experience.", 8, 0.8),
    ]


class PrivacyAndHumanReviewTests(unittest.TestCase):
    def _mock_retrieval(self):
        self.enterContext(patch.object(job_matcher, "_load_vector_store"))
        return self.enterContext(patch.object(job_matcher, "_retrieve_chunks", return_value=_retrieval_fixture()))

    def test_matcher_keeps_scores_order_and_source_after_minimizing_output(self):
        self._mock_retrieval()
        result = job_matcher.match_job_description(_QUERY)
        candidates = result["top_matches"]
        self.assertEqual([(c["candidate_name"], round(c["match_score"], 2), c["eligible"]) for c in candidates], [
            ("Synthetic Strong", 95.59, True), ("Synthetic Short", 85.88, False),
            ("Synthetic Unknown", 74.71, False), ("Synthetic Gap", 37.65, False),
        ])
        self.assertEqual([c["resume_path"] for c in candidates], ["strong.txt", "short.txt", "unknown.txt", "gap.txt"])
        self.assertEqual(len(candidates[0]["relevant_excerpts"]), 1)
        self.assertIn("Built Python tools", candidates[0]["relevant_excerpts"][0])
        for private in (_EMAIL, _PHONE, "Private directory", "/home/private"):
            self.assertNotIn(private, json.dumps(result))

    def test_error_responses_do_not_expose_index_locations_or_exceptions(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": _KEY}):
            with patch.object(job_matcher, "_load_vector_store", side_effect=job_matcher.IndexUnavailableError):
                missing = job_matcher.match_job_description(_QUERY + " " + _KEY, persist_dir="/home/private/index")
            with (
                patch.object(job_matcher, "_load_vector_store",
                             side_effect=RuntimeError(f"private /home/private/index {_KEY}")),
            ):
                failed = job_matcher.match_job_description(_QUERY)
        self.assertEqual(missing["error"]["code"], "missing_chroma_database")
        self.assertEqual(failed["error"]["code"], "retrieval_failure")
        for value in (missing, failed):
            self.assertNotIn(_KEY, json.dumps(value))
            self.assertNotIn("/home/private", json.dumps(value))

    def test_agent_uses_review_labels_without_changing_rank_or_score(self):
        self._mock_retrieval()
        agent = MatchingAgent()
        state = agent.invoke(_QUERY)
        shortlist = state["candidate_shortlist"]
        self.assertEqual([(c["rank"], round(c["match_score"], 2), c["eligible"]) for c in shortlist],
                         [(1, 95.59, True), (2, 85.88, False), (3, 74.71, False), (4, 37.65, False)])
        reviews = [c["evidence_review"] for c in shortlist]
        self.assertEqual([r["status"] for r in reviews], [
            "Requirements matched", "Recorded evidence below requirement",
            "Evidence requires review", "Mandatory evidence missing",
        ])
        self.assertTrue(reviews[1]["recorded_failures"])
        self.assertFalse(reviews[2]["recorded_failures"])
        self.assertTrue(reviews[2]["requires_verification"])
        self.assertTrue(reviews[3]["missing_evidence"])
        self.assertIn("Final hiring decisions require a human reviewer.", state["report"])
        self.assertEqual(state["deep_analysis"][0]["resume_path"], "strong.txt")
        for text in ("hire_recommendation", "no_hire", "Strong Interview", "Do Not Progress", _EMAIL):
            self.assertNotIn(text, json.dumps(state))
        compared = agent.invoke("Compare the top 3 candidates", state)
        self.assertIn("Recorded evidence below requirement", compared["report"])
        self.assertIn("strong.txt", compared["report"])

    def test_independent_agent_states_keep_separate_minimized_histories(self):
        retrieval = self._mock_retrieval()
        agent = MatchingAgent()
        first = agent.invoke(_QUERY + " Contact: " + _EMAIL)
        second = agent.invoke("Compare the top 3 candidates")
        self.assertEqual(retrieval.call_count, 1)
        self.assertTrue(first["candidate_shortlist"])
        self.assertEqual(second["candidate_shortlist"], [])
        self.assertNotIn("Synthetic Strong", json.dumps(second))
        self.assertNotIn(_EMAIL, json.dumps(first["messages"]))
        self.assertIsNot(first["messages"], second["messages"])
        self.assertIsNot(first["candidate_shortlist"], second["candidate_shortlist"])

    def test_recruiting_tools_redact_before_preview_and_search_context(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            fixture = root / "candidate.txt"
            fixture.write_text(f"{_EMAIL} {_PHONE} Python\n" + "Long evidence. " * 90, encoding="utf-8")
            filesystem = fs_tools.ReadOnlyFilesystem(root, public_preview=True)
            preview = filesystem.read_file("candidate.txt")
            search = filesystem.search_in_file("candidate.txt", "Python", context_chars=1000)
            raw = fs_tools.ReadOnlyFilesystem(root).read_file("candidate.txt")
        self.assertIn(_EMAIL, raw["content"])
        self.assertLessEqual(len(preview["content"]), 500)
        self.assertEqual(preview["filepath"], "candidate.txt")
        self.assertIn("Python", search["matches"][0]["context"])
        for private in (_EMAIL, _PHONE):
            self.assertNotIn(private, json.dumps([preview, search]))

    def test_streamlit_reset_clears_shortlist_and_only_its_session_history(self):
        self._mock_retrieval()
        agent = MatchingAgent()
        original = agent.invoke(_QUERY)
        isolated = agent.invoke(_QUERY)
        streamlit = ModuleType("streamlit")
        streamlit.cache_resource = streamlit.cache_data = lambda function: function
        streamlit.set_page_config = Mock()
        streamlit.session_state = {"agent_state": original}
        streamlit.sidebar = nullcontext()
        streamlit.title = streamlit.subheader = streamlit.caption = streamlit.text = Mock()
        streamlit.divider = Mock()
        streamlit.button = Mock()
        streamlit.radio = Mock(return_value="Assistant")
        streamlit.chat_message = Mock(side_effect=lambda *_: nullcontext())
        streamlit.expander = Mock(side_effect=lambda *_: nullcontext())
        streamlit.chat_input = Mock(return_value=None)
        with (patch.dict(sys.modules, {"streamlit": streamlit}),
              patch.object(ui, "views", ModuleType("ui.views"), create=True)):
            runpy.run_module("app", run_name="__main__")
        reset = next(call.kwargs["on_click"] for call in streamlit.button.call_args_list if call.args[0] == "Reset workspace")
        reset()
        self.assertEqual(streamlit.session_state["agent_state"], agent.initial_state())
        self.assertEqual(streamlit.session_state["_itm_page"], "Overview")
        self.assertTrue(isolated["candidate_shortlist"])
        self.assertTrue(isolated["messages"])
