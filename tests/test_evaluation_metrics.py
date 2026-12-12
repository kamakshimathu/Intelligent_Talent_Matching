import math
import unittest

from evaluation_metrics import (
    conversation_metrics,
    eligibility_metrics,
    macro,
    ranking_metrics,
    retrieval_metrics,
)
from scripts.m3_metrics import measure


class RankingMetricTests(unittest.TestCase):
    grades = {"direct": 3, "adjacent": 2, "partial": 1, "irrelevant": 0}

    def test_perfect_ranking(self):
        result = ranking_metrics(self.grades, list(self.grades), 2)
        self.assertEqual(result["precision@2"], measure(2, 2))
        self.assertEqual(result["recall@2"], measure(2, 2))
        self.assertEqual(result["hit@2"], measure(1, 1))
        self.assertEqual(result["reciprocal_rank"], measure(1, 1))
        self.assertEqual(result["ndcg@2"], measure(1, 1))

    def test_reversed_ranking_has_zero_binary_credit_at_two_but_partial_graded_gain(self):
        result = ranking_metrics(self.grades, list(reversed(self.grades)), 2)
        self.assertEqual(result["precision@2"], measure(0, 2))
        self.assertEqual(result["recall@2"], measure(0, 2))
        self.assertEqual(result["hit@2"], measure(0, 1))
        self.assertAlmostEqual(result["reciprocal_rank"]["value"], 1 / 3)
        self.assertAlmostEqual(result["ndcg@2"]["value"], (1 / math.log2(3)) / (7 + 3 / math.log2(3)))

    def test_partial_retrieval_and_duplicate_identity_use_first_unique_rank(self):
        result = ranking_metrics(self.grades, ["adjacent", "adjacent", "partial"], 2)
        self.assertEqual(result["precision@2"], measure(1, 2))
        self.assertEqual(result["recall@2"], measure(1, 2))
        self.assertAlmostEqual(result["ndcg@2"]["value"], (3 + 1 / math.log2(3)) / (7 + 3 / math.log2(3)))
        self.assertEqual(result, ranking_metrics(self.grades, ["adjacent", "partial"], 2))

    def test_missing_relevant_documents_and_empty_run_score_zeros(self):
        result = ranking_metrics(self.grades, [], 3)
        self.assertIsNone(result["precision@3"]["value"])
        self.assertEqual(result["recall@3"], measure(0, 2))
        self.assertEqual(result["ndcg@3"], measure(0, 1))
        self.assertEqual(result["reciprocal_rank"], measure(0, 1))

    def test_no_relevant_jobs_keep_precision_when_nonempty_and_fully_judged(self):
        result = ranking_metrics({"irrelevant": 0}, ["irrelevant"], 1)
        self.assertEqual(result["precision@1"], measure(0, 1))
        self.assertTrue(all(result[key]["value"] is None for key in result if key != "precision@1"))
        partial_only = ranking_metrics({"partial": 1}, ["partial"], 1)
        self.assertEqual(partial_only["ndcg@1"], measure(1, 1))
        self.assertIsNone(partial_only["recall@1"]["value"])

    def test_unjudged_prefix_and_unavailable_run_remain_distinct(self):
        result = ranking_metrics({"direct": 3, "unknown": None}, ["unknown", "direct"], 2)
        self.assertEqual(result["recall@2"], measure(1, 1))
        self.assertEqual(result["reciprocal_rank"], measure(1 / 2, 1))
        self.assertIsNone(result["precision@2"]["value"])
        self.assertIsNone(result["ndcg@2"]["value"])
        self.assertTrue(all(metric["value"] is None for metric in ranking_metrics(self.grades, None, 2).values()))

    def test_invalid_grade_cutoff_and_identifier_rejected(self):
        for grades, ranked, cutoff in (({"x": 4}, ["x"], 1), ({"x": True}, ["x"], 1),
                                       ({"x": 3}, ["x"], 0), ({"x": 3}, ["x"], True),
                                       ({"x": 3}, [None], 1), ({"x": 3}, [""], 1)):
            with self.subTest(grades=grades, ranked=ranked, cutoff=cutoff), self.assertRaises(ValueError):
                ranking_metrics(grades, ranked, cutoff)

    def test_macro_gives_one_vote_per_defined_case(self):
        rows = [{"x": measure(1, 1)}, {"x": measure(1, 4)}, {"x": measure(0, 0)}, {}]
        self.assertEqual(macro(rows)["x"], {**measure(1.25, 2), "excluded_cases": 2})
        for invalid in (-0.1, 1.1, math.inf, math.nan):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                macro([{"x": measure(invalid, 1)}])

    def test_retrieval_units_and_pipeline_stages_stay_separate(self):
        result = retrieval_metrics({"doc1": 3, "doc2": 2}, {"chunk1": 3, "chunk2": 0, "chunk3": 2},
                                   {"chunk1", "chunk3"}, {
            "documents": ["doc1", "doc1"], "passages": ["chunk1", "chunk2", "chunk3"],
            "discovered": ["doc1"], "assessed_passages": ["chunk3"],
        }, 2)
        self.assertEqual(result, {key: measure(1, 2) for key in result})


class EvidenceAndConversationMetricTests(unittest.TestCase):
    def test_false_support_and_contamination_have_distinct_denominators(self):
        judgments = {
            "review": {"group": "evidence_review", "evidence": {
                "skill:aws": {"status": "uncertain", "priority": "mandatory", "attribution": "third_party", "citations": []},
                "skill:python": {"status": "contradicted", "priority": "mandatory", "citations": []}}},
            "positive": {"group": "supported", "evidence": {
                "skill:aws": {"status": "supported", "priority": "mandatory", "citations": [{"passage_id": "q"}]}}},
            "unknown": {"group": "evidence_review", "evidence": {
                "skill:aws": {"status": "unknown", "priority": "mandatory", "citations": []}}},
        }
        actual = {
            "review": {"group": "supported", "criteria": {"skill:aws": {"status": "supported", "attribution": "direct"}}},
            "positive": {"group": "evidence_review", "criteria": {}},
        }
        result = eligibility_metrics(judgments, actual, {"q"})
        self.assertEqual(result["mandatory_accuracy"], measure(0, 3))
        self.assertEqual(result["false_mandatory_support"], measure(1, 2))
        self.assertEqual(result["false_unsupported"], measure(1, 1))
        self.assertEqual(result["supported_contamination"], measure(1, 1))
        self.assertEqual(result["uncertainty_accuracy"], measure(0, 1))
        self.assertEqual(result["contradiction_accuracy"], measure(0, 1))
        self.assertEqual(result["attribution_accuracy"], measure(0, 1))
        self.assertEqual(result["assessed_judgment_coverage"], measure(2, 3))
        self.assertIsNone(eligibility_metrics(judgments, actual, [])["false_unsupported"]["value"])
        self.assertIsNone(eligibility_metrics(judgments, None, [])["mandatory_accuracy"]["value"])

    def test_multi_turn_success_requires_all_turns_and_mandatory_topics(self):
        expected = [{"intent": "SEARCH", "outcome": "search_results"}, {
            "intent": "INTERVIEW_QUESTIONS", "candidate_resolution": ["candidate"],
            "mandatory_question_coverage": ["skill:aws", "skill:python"],
        }]
        result = conversation_metrics(expected, expected)
        self.assertEqual(result["multi_turn_success"], measure(1, 1))
        self.assertIsNone(result["state_preservation"]["value"])
        missing_topic = [expected[0], {**expected[1], "mandatory_question_coverage": ["skill:python", "skill:python"]}]
        result = conversation_metrics(expected, missing_topic)
        self.assertEqual(result["mandatory_question_coverage"], measure(1, 2))
        self.assertEqual(result["multi_turn_success"], measure(0, 1))
        self.assertEqual(conversation_metrics(expected, [])["intent"], measure(0, 2))
        self.assertEqual(conversation_metrics(expected, [*expected, {}])["multi_turn_success"], measure(0, 1))
        self.assertIsNone(conversation_metrics(expected, None)["multi_turn_success"]["value"])
