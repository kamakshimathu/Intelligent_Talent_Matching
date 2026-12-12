import json
import unittest
from hashlib import sha256
from unittest.mock import patch

from conversation_requests import parse_request
from matching_agent import MatchingAgent
from requirements_model import Requirements, parse_requirements
from resource_limits import ResourceLimits


def synthetic_candidate(rank, name, skill, *, supported=True):
    return {
        "candidate_id": sha256(f"fixture-{rank}".encode()).hexdigest(),
        "rank": rank,
        "candidate_name": name,
        "match_score": 90 - rank,
        "eligible": supported,
        "group": "supported" if supported else "evidence_review",
        "resume_path": rf"C:\Users\sample\private\resume-{rank}.txt",
        "evidence_review": {"status": "Requirements matched" if supported else "Evidence requires review",
                            "missing_evidence": [], "recorded_failures": [], "requires_verification": []},
        "reasoning": "Synthetic fixture evidence.",
        "matched_must_haves": [skill],
    }


class ConversationRoutingTests(unittest.TestCase):
    def setUp(self):
        self.agent = MatchingAgent()
        self.state = self.agent.initial_state()
        self.rows = [
            synthetic_candidate(1, "Alex North", "Java"),
            synthetic_candidate(2, "Emma Wilson", "AWS"),
            synthetic_candidate(4, "John Doe", "Python", supported=False),
            synthetic_candidate(5, "Pilot 2", "Docker", supported=False),
        ]
        self.state["candidate_ranking"] = {
            "groups": {"supported": self.rows[:2], "evidence_review": self.rows[2:], "clarification": []}
        }
        self.state["candidate_shortlist"] = self.rows[:2]

    def compare(self, query):
        result = self.agent.invoke(query, self.state)
        self.assertTrue(result["comparison"]["success"], result["report"])
        return result["comparison"]["candidates"]

    def test_written_and_numeric_top_counts_use_authoritative_groups(self):
        written = self.compare("Compare the top three candidates.")
        numeric = self.compare("Could you compare the top 3 candidates, please?")
        self.assertEqual(written, numeric)
        self.assertEqual([row["rank"] for row in written], [1, 2, 4])

    def test_multiple_ranks_ordinals_and_repeated_references(self):
        for query, expected in (
            ("Compare candidate 2 with candidate 4.", [2, 4]),
            ("Compare the first and the second candidate, and candidate one.", [1, 2]),
            ("Compare candidate four versus #2.", [4, 2]),
        ):
            with self.subTest(query=query):
                self.assertEqual([row["rank"] for row in self.compare(query)], expected)

    def test_names_stable_ids_and_digits_inside_names(self):
        identifier = self.rows[2]["candidate_id"]
        self.assertEqual([row["rank"] for row in self.compare(f'Compare "{self.rows[0]["candidate_name"]}" and Emma')], [1, 2])
        self.assertEqual([row["rank"] for row in self.compare(f"Compare Pilot 2 and {identifier}")], [5, 4])

    def test_duplicate_names_require_disambiguation(self):
        self.rows[2]["candidate_name"] = self.rows[0]["candidate_name"]
        compared = self.agent.invoke("Compare Alex North and Emma", self.state)
        self.assertFalse(compared["comparison"]["success"])
        self.assertIn("ambiguous", compared["report"])
        self.assertEqual([row["rank"] for row in self.compare(f"Compare {self.rows[2]['candidate_id']} and Emma")], [4, 2])

    def test_invalid_references_do_not_fall_back_or_partially_compare(self):
        for query, message in (
            ("Compare Emma and Unknown 2", "not found"),
            ("Compare candidate 3 with Emma", "outside"),
            ("Compare top 999999999999999999999999", "outside"),
            ("Compare top zero", "outside"),
            ("Compare Emma and Emma Wilson", "at least two"),
            ("Why did Emma rank above?", "Specify the two candidates"),
            ("Make it optional", "Which requirement"),
        ):
            with self.subTest(query=query), patch("matching_agent.match_job_description") as matcher:
                self.assertIn(message, self.agent.invoke(query, self.state)["report"])
                matcher.assert_not_called()

    def test_single_and_comparative_ranking_explanation_route_correctly(self):
        for query in ("Why is Emma ranked second?", "Explain why Emma is ranked second", "Explain rank 2"):
            with self.subTest(query=query):
                explained = self.agent.invoke(query, self.state)
                self.assertIn("Emma Wilson is ranked #2", explained["report"])
                self.assertNotIn("Alex North", explained["report"])
        comparative = self.agent.invoke("Why did candidate 1 rank above candidate 2?", self.state)
        self.assertIn("Alex North ranks higher than Emma Wilson", comparative["report"])
        self.assertIn("Score", comparative["report"])
        single = {**self.state, "candidate_ranking": {}, "candidate_shortlist": [self.rows[1]]}
        self.assertIn("ranked #2", self.agent.invoke("Why is Emma ranked second?", single)["report"])

    def test_named_interview_count_and_topic(self):
        query = "Generate five interview questions for John Doe focusing on Python and AWS."
        request = parse_request(query)
        self.assertEqual(request.references, ("John Doe",))
        self.assertEqual(request.question_count, 5)
        self.assertEqual(request.topics, "Python and AWS")
        result = self.agent.invoke(query, self.state)
        self.assertEqual(len(result["interview_questions"]), 5)
        self.assertIn("Python", result["interview_questions"][0])
        self.assertIn("for John Doe", result["report"])
        self.assertEqual(result["interview_plan"]["topics"], ["Python", "AWS"])
        self.assertNotIn("request", result)
        unclear = self.agent.invoke("Generate interview questions about Python for John Doe.", self.state)
        self.assertIn("Put the candidate before the requested topic", unclear["report"])
        self.assertFalse(unclear["interview_questions"])

    def test_interview_bounds_defaults_and_empty_shortlist(self):
        for count in ("zero", "eight", "-1"):
            query = f"Generate {count} interview questions for Emma."
            with self.subTest(query=query):
                invalid = self.agent.invoke(query, self.state)
                self.assertIn("between 1 and 7", invalid["report"])
                self.assertFalse(invalid["interview_questions"])
        unknown = self.agent.invoke("Generate interview questions for someone else", self.state)
        self.assertIn("not found", unknown["report"])
        self.assertFalse(unknown["interview_questions"])
        default = self.agent.invoke("Generate interview questions.", self.state)
        self.assertIn("for Alex North", default["report"])
        self.state["requirements"] = parse_requirements("AWS required.").to_payload()
        seven = self.agent.invoke("Generate 7 interview questions for the second candidate.", self.state)
        self.assertEqual(seven["interview_plan"]["requested_count"], 7)
        self.assertEqual(len(seven["interview_questions"]), 1)
        self.assertIn("fewer distinct, relevant questions", seven["report"])
        self.assertIn("for Emma Wilson", seven["report"])
        unavailable = self.agent.invoke("Compare top two candidates")
        self.assertIn("shortlist has no candidates", unavailable["report"])

    def test_refinement_and_descriptive_search_route_separately(self):
        previous = parse_requirements("Python and AWS required.")
        self.state["requirements"] = previous.to_payload()
        with patch("matching_agent.match_job_description", return_value={"success": True}):
            refined = self.agent.invoke("Make AWS optional instead.", self.state)
            fresh = self.agent.invoke("Engineer with Java required. Compare proposals and prepare interview questions.", self.state)
        self.assertEqual(refined["current_intent"], "REFINE_REQUIREMENTS")
        self.assertEqual(Requirements.from_payload(refined["requirements"]).mandatory_skills, ["Python"])
        self.assertEqual(Requirements.from_payload(refined["requirements"]).optional_skills, ["AWS"])
        self.assertEqual(fresh["current_intent"], "SEARCH")
        self.assertEqual(Requirements.from_payload(fresh["requirements"]).mandatory_skills, ["Java"])
        self.assertEqual(parse_request("The role prepares technical interview questions.").intent, "SEARCH")
        self.assertEqual(parse_request("Prepare interview questions and conduct candidate interviews.").intent, "SEARCH")
        self.assertEqual(parse_request("Ask customers about their onboarding experience.").intent, "SEARCH")
        self.assertEqual(parse_request("We are now hiring a backend engineer. Python required.").intent, "SEARCH")

    def test_bounds_and_privacy_in_both_execution_modes(self):
        query = "Compare Emma and Pilot 2"
        first = self.agent.invoke(query, self.state)
        self.agent.graph = None
        self.assertEqual(first, self.agent.invoke(query, self.state))
        self.assertIn("resume-5.txt", first["report"])
        self.assertNotIn("private", json.dumps(first["comparison"]))
        with patch("matching_agent.match_job_description") as matcher:
            blocked = MatchingAgent(limits=ResourceLimits(max_interactive_query_chars=10)).invoke(query, self.state)
        self.assertIn("length limit", blocked["report"])
        matcher.assert_not_called()
