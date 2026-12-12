import unittest

from scripts.evaluate_m3 import (
    _assess_case,
    _capture_m3,
    _controlled_chunks,
    _load_frozen,
)
from scripts.m3_metrics import combine, measure, quality_metrics, ranking_metrics


def label(key, *, relevant=True, group="supported", grade=None, statuses=None):
    result = {"document_id": key, "relevant": relevant, "group": group, "statuses": statuses or {}}
    if grade is not None:
        result["grade"] = grade
    return result


class RankingMetricTests(unittest.TestCase):
    def test_empty_or_inapplicable_denominators_are_null(self):
        empty = ranking_metrics([], [], "combined")
        self.assertTrue(all(item["value"] is None and item["denominator"] == 0 for item in empty.values()))
        missing = ranking_metrics([label("a")], [], "supported")
        self.assertEqual(missing["hit@1"], measure(0, 1))
        self.assertEqual(missing["recall@10"], measure(0, 1))
        self.assertEqual(missing["precision@10"], measure(0, 0))

    def test_hits_recall_precision_and_mrr_have_distinct_denominators(self):
        labels = [label("a"), label("b"), label("c", relevant=False, group="evidence_review")]
        actual = ranking_metrics(labels, ["c", "a", "a"], "combined")
        self.assertEqual(actual["hit@1"], measure(0, 1))
        self.assertEqual(actual["hit@3"], measure(1, 1))
        self.assertEqual(actual["recall@3"], measure(0.5, 1))
        self.assertEqual(actual["relevant_documents@3"], measure(1, 2))
        self.assertEqual(actual["precision@3"], measure(1, 2))
        self.assertEqual(actual["mrr"], measure(0.5, 1))

    def test_partial_judgments_do_not_treat_unjudged_as_negative_precision(self):
        metric = ranking_metrics([label("a")], ["unjudged", "a"], "supported")
        self.assertEqual(metric["precision@3"], measure(0, 0))
        self.assertEqual(metric["recall@3"], measure(1, 1))

    def test_graded_ranking_uses_discount_and_ideal_top_k(self):
        labels = [label("a", grade=2), label("b", grade=1)]
        ideal = ranking_metrics(labels, ["a", "b"], "combined")
        swapped = ranking_metrics(labels, ["b", "a"], "combined")
        self.assertEqual(ideal["ndcg@3"], measure(1, 1))
        self.assertAlmostEqual(swapped["ndcg@1"]["value"], 1 / 3)
        self.assertLess(swapped["ndcg@3"]["value"], 1)

    def test_review_ranks_review_judgments_and_never_counts_as_supported(self):
        labels = [label("a"), label("b", group="evidence_review")]
        self.assertEqual(ranking_metrics(labels, ["b"], "supported")["hit@1"], measure(0, 1))
        self.assertEqual(ranking_metrics(labels, ["b"], "evidence_review")["hit@1"], measure(1, 1))
        self.assertEqual(ranking_metrics(labels, ["b"], "combined")["hit@1"], measure(1, 1))

    def test_macro_aggregation_excludes_inapplicable_and_preserves_raw_counts(self):
        result = combine([{"m": measure(1, 2)}, {"m": measure(0, 0)}, {"m": measure(1, 1)}])
        self.assertEqual(result["m"], measure(2, 3))


class EvidenceEvaluationTests(unittest.TestCase):
    def test_separate_retrieval_and_false_support_findings(self):
        scenario = {"category": "evidence", "kind": "controlled", "criteria": [], "unresolved": [], "clarification": False,
                    "labels": [label("a", relevant=False, group="evidence_review", statuses={"skill:x": "uncertain"}), label("b")]}
        actual = {"criteria": [], "unresolved": set(), "clarification": False, "deterministic": True,
                  "retrieved": {"a": {}}, "assessed": {"a": {"group": "supported", "mandatory": {"skill:x": "supported"}}},
                  "views": {"supported": ["a"], "evidence_review": []}}
        metrics, findings = quality_metrics(scenario, actual)
        self.assertEqual(metrics["false_mandatory_support"], measure(1, 1))
        self.assertEqual(metrics["supported_contamination"], measure(1, 1))
        self.assertEqual(metrics["evidence_review_recall"], measure(0, 1))
        self.assertEqual({item["cause"] for item in findings}, {"candidate_evidence_assessment", "retrieval_coverage"})

    def test_frozen_dataset_and_real_matcher_capture_bounded_review(self):
        dataset, checksum = _load_frozen()
        self.assertEqual(checksum, "f63687d19ccce23cdffef201d156061ba4d065880cfbc05b2342b7c3c04533fb")
        self.assertEqual(len(dataset["scenarios"]), 60)
        case = next(item for item in dataset["scenarios"] if item["id"] == "R04")
        chunks = _controlled_chunks(case)
        actual, captured = _capture_m3(case, None, lambda _query, limit: chunks[:limit])
        self.assertEqual(captured, chunks)
        report = _assess_case(case, actual, None)
        self.assertEqual(report["findings"], [])
        self.assertEqual(len(report["m3"]["assessed"]), 2)
        self.assertEqual(len(report["m3"]["views"]["combined"]), 1)
        self.assertEqual(report["m3_quality_metrics"]["evidence_review_recall"], measure(1, 1))
        self.assertIsNone(report["m2"])

    def test_clarification_with_no_criteria_does_not_fake_review_or_retrieval(self):
        dataset, _ = _load_frozen()
        case = next(item for item in dataset["scenarios"] if item["id"] == "Q01")

        def unexpected(*_):
            self.fail("Clarification-only requests must not retrieve chunks")

        observed, captured = _capture_m3(case, None, unexpected)
        report = _assess_case(case, observed, None)
        self.assertEqual(captured, [])
        self.assertEqual(report["m3"]["ranking_status"], "clarification_required")
        self.assertEqual(report["m3_quality_metrics"]["clarification_correct"], measure(1, 1))
        self.assertEqual(report["m3_quality_metrics"]["evidence_review_recall"], measure(0, 0))
