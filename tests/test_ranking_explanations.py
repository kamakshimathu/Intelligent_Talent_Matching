import json
import unittest
from hashlib import sha256
from unittest.mock import patch

from matching_agent import MatchingAgent


def hit(name, text, relevance=0.6, *, source=None):
    filename = (source or name) + ".txt"
    return {"text": text, "relevance": relevance, "metadata": {
        "section": "experience", "resume_path": filename, "candidate_name": name,
        "document_id": sha256(filename.encode()).hexdigest(), "chunk_id": sha256(text.encode()).hexdigest(),
    }}


def ranked_row(name, rank, score, *, group="supported", contributions=None, identifier=None):
    return {
        "candidate_name": name, "candidate_id": identifier or f"{rank:064x}",
        "rank": rank, "group_rank": rank, "group": group, "match_score": score,
        "eligible": group == "supported", "resume_path": "synthetic.txt",
        "evidence_review": {"status": "Fixture review", "missing_evidence": [], "recorded_failures": [],
                            "requires_verification": []},
        "score_assessment": {"contributions": contributions},
    }


class RankingExplanationTests(unittest.TestCase):
    def setUp(self):
        self.agent = MatchingAgent()

    def search(self, query, hits, state=None):
        with patch("job_matcher._load_vector_store"), patch("job_matcher._retrieve_chunks", return_value=hits):
            return self.agent.invoke(query, state)

    def compare(self, rows):
        state = self.agent.initial_state()
        state["candidate_shortlist"] = rows
        return self.agent.invoke("Compare the top " + str(len(rows)) + " candidates", state)

    def test_individual_explanation_for_single_candidate_has_authoritative_details(self):
        evidence = hit("Emma Example", "Python services were built elsewhere. Built Python services for internal reporting.")
        state = self.search("Python required.", [evidence])
        result = self.agent.invoke("Why is Emma ranked first?", state)
        for detail in ("Emma Example is ranked #1", "Group rank #1", "mandatory requirements supported",
                       "Skill: Python (supported)", "Recorded weighted contributions", "internal reporting",
                       evidence["metadata"]["chunk_id"], "Only retrieved evidence was assessed"):
            with self.subTest(detail=detail):
                self.assertIn(detail, result["report"])
        self.assertNotIn("ranks higher than", result["report"])

    def test_named_evidence_review_displays_conflicting_contradicted_and_missing(self):
        john = hit("John Example", "Built Python services for sample@example.com. Never used Python. Never used AWS.")
        emma = hit("Emma Example", "Built Python and PostgreSQL services. Deployed AWS resources.")
        state = self.search("Python, AWS and PostgreSQL required.", [john, emma])
        report = self.agent.invoke("Why does John require evidence review?", state)["report"]
        self.assertIn("John Example is ranked #2", report)
        self.assertIn("Python (conflicting)", report)
        self.assertIn("AWS (contradicted)", report)
        self.assertIn("PostgreSQL (missing from retrieved evidence)", report)
        self.assertIn(john["metadata"]["chunk_id"], report)
        self.assertNotIn("sample@example.com", report)
        self.assertNotIn("Emma Example", report)
        self.assertIn("John Example", self.agent.invoke("Explain candidate 2's ranking.", state)["report"])

    def test_higher_review_score_does_not_decide_cross_group_order(self):
        supported = ranked_row("Supported Example", 1, 62.0, contributions={"mandatory_skills": 50, "semantic": 12})
        review = ranked_row("Review Example", 2, 90.0, group="evidence_review",
                            contributions={"mandatory_skills": 40, "semantic": 15})
        ranked = self.compare([supported, review])
        decision = ranked["comparison"]["explanation"]
        self.assertIn("Mandatory group precedence", decision)
        self.assertIn("mandatory alignment +10 points", decision)
        self.assertNotIn("Score ordering", decision)
        self.assertEqual([r["score"] for r in ranked["comparison"]["candidates"]], [62.0, 90.0])

    def test_unrounded_scores_and_weighted_contributions_for_multiple_candidates(self):
        rows = [ranked_row("Alpha", 1, 80.041, contributions={"optional_skills": 10.041, "experience": 20, "semantic": 0}),
                ranked_row("Beta", 2, 80.039, contributions={"optional_skills": 10.039, "experience": 20, "semantic": 0}),
                ranked_row("Gamma", 3, 70.0, contributions={"optional_skills": 10, "experience": 10, "semantic": 0})]
        ranked = self.compare(rows)
        text = ranked["comparison"]["explanation"]
        self.assertIn("80.041 and 80.039", text)
        self.assertIn("round to the same display score", text)
        self.assertIn("optional alignment +0.002 points", text)
        self.assertIn("Beta ranks higher than Gamma", text)
        self.assertIn("experience +10 points", text)
        self.assertNotIn("breaks this tie", text)
        state = {**self.agent.initial_state(), "candidate_shortlist": rows}
        self.assertIn("Beta ranks higher than Gamma", self.agent.invoke("Explain the ranking of Alpha, Beta and Gamma", state)["report"])

    def test_exact_ties_and_unavailable_scores_follow_distinct_ordering_rules(self):
        rows = [ranked_row("Same Name", 1, 50.0), ranked_row("Same Name", 2, 50.0),
                ranked_row("No Score A", 3, None), ranked_row("No Score B", 4, None)]
        explanation = self.compare(rows)["comparison"]["explanation"]
        self.assertIn("Same Name (#1) ranks higher than Same Name (#2)", explanation)
        self.assertIn("unrounded scores tie exactly at 50.0", explanation)
        self.assertIn("Ascending stable candidate ID", explanation)
        self.assertIn("Score availability decides the order", explanation)
        self.assertIn("Both scores are unavailable", explanation)

    def test_citations_redact_paths_and_bound_excerpt(self):
        row = ranked_row("Synthetic", 1, 80.0)
        row["resume_path"] = r"C:\Users\sample\private\synthetic.txt"
        row["score_assessment"]["mandatory"] = [{
            "criterion": {"identifier": "skill:python", "label": "Python", "kind": "skill",
                          "evidence_ids": ["skill:python"]}, "status": "uncertain",
        }]
        chunk_id = "a" * 64
        row["candidate_evidence"] = {"requirements": [{
            "requirement_id": "skill:python", "observations": [{"status": "uncertain", "source": {
                "chunk_id": chunk_id, "span": [0, 6], "excerpt": "Python sample@example.com " + "word " * 90 + "END",
            }}],
        }]}
        state = {**self.agent.initial_state(), "candidate_shortlist": [row]}
        line = self.agent.invoke("Explain rank 1", state)["report"]
        self.assertIn(f"synthetic.txt, chunk {chunk_id}, chars 0–6", line)
        for value in ("sample@example.com", r"C:\Users", "END"):
            self.assertNotIn(value, line)

    def test_movement_identifies_returned_set_changes_and_matches_duplicate_names_by_id(self):
        old_first = hit("Same Name", "Built Python services.", 0.9, source="old-first")
        retained = hit("Same Name", "Built Python integrations.", 0.8, source="retained")
        new = hit("New Example", "Built Python tools.", 0.7, source="new")
        initial = self.search("Python required.", [old_first, retained])
        second = self.search("Make Python mandatory.", [retained, new], json.loads(json.dumps(initial)))
        movement = "\n".join(second["ranking_changes"])
        self.assertIn("Newly returned: New Example (#2)", movement)
        self.assertIn("No longer returned: Same Name [ID ", movement)
        self.assertIn("rank #2 → #1", movement)
        self.assertIn("score stayed at", movement)
        self.assertIn("cannot isolate the cause", movement)
        self.assertNotIn("rejected", movement)
        self.assertEqual(len(second["last_successful_search"]["candidates"]), 2)

    def test_refinement_reports_observed_requirements_group_criteria_and_score_changes(self):
        before = hit("Emma Example", "Built Python services. Never used AWS.", 0.9)
        after = hit("Emma Example", "Built Python services. Deployed AWS resources.", 0.9)
        state = self.search("Python and AWS required.", [before])
        result = self.search("Make AWS optional instead.", [after], state)
        report = "\n".join(result["ranking_changes"])
        for text in ("Requirements changed: AWS (mandatory → optional)",
                     "mandatory evidence review → mandatory requirements supported",
                     "criterion assessments changed: Skill: AWS (contradicted → supported)",
                     "weighted contributions changed", "score "):
            with self.subTest(text=text):
                self.assertIn(text, report)
        self.assertNotIn("because", report)
        self.assertEqual(result["candidate_shortlist"][0]["group"], "supported")

    def test_graph_and_fallback_use_same_explanation(self):
        state = self.search("Python required.", [hit("Emma Example", "Built Python services.")])
        graph = self.agent.invoke("Explain candidate 1's ranking.", state)
        self.agent.graph = None
        self.assertEqual(graph, self.agent.invoke("Explain candidate 1's ranking.", state))
