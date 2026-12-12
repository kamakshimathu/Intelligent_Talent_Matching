import unittest
from copy import deepcopy
from datetime import date

from scripts.evaluate_m6 import make_report, score_case
from scripts.evaluate_m6b import stable_digest
from scripts.m6_application import observe_case
from scripts.m6_dataset import load_dataset
from scripts.m6_regression import (
    frozen_controls,
    frozen_pass,
    graph_available,
    invalid_metrics,
    partition_gates,
    quality_regressions,
)


class M6QualityGatesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset, fixtures, cls.manifest = load_dataset()
        cls.dataset = dataset
        cls.fixtures = fixtures
        cls.config = dataset["configuration"]
        cls.cases = {case["id"]: case for case in dataset["scenarios"] if case["partition"] == "development"}
        cls.observations = {key: observe_case(case, fixtures, cls.config, graph_available=graph_available())
                            for key, case in cls.cases.items()}

    def report(self, observations):
        return make_report(self.dataset, self.manifest, "development", observations, {"mode": "CI controlled fixtures"})

    def test_frozen_historical_hard_gates(self):
        result = frozen_controls(date.fromisoformat(self.config["assessment_reference_date"]))
        self.assertTrue(frozen_pass(result), result)
        self.assertEqual(len(result["clarification"]), 5)

    def test_clean_development_passes_hard_gates_with_repeatable_fixture(self):
        self.assertEqual(partition_gates(self.report(self.observations)), {})
        case = self.cases["passage-lookahead-boundary-last-in-window"]
        repeated = observe_case(case, self.fixtures, self.config, graph_available=graph_available())
        self.assertEqual(stable_digest(repeated), stable_digest(self.observations[case["id"]]))

    def test_seeded_false_mandatory_support_and_contamination_fail_hard_gates(self):
        key = "ranking-flat-alternative-neither-member"
        document, = self.cases[key]["documents"]
        mutated = deepcopy(self.observations)
        assessment = mutated[key]["assessed"][document]
        criterion, = assessment["criteria"].values()
        criterion["status"] = "supported"
        self.assertEqual(partition_gates(self.report(mutated))[key], ["new_false_support"])
        assessment["group"] = "supported"
        self.assertEqual(partition_gates(self.report(mutated))[key], ["new_false_support", "new_supported_contamination"])

    def test_cross_document_source_mutation_fails_hard_gate(self):
        key = "passage-lookahead-boundary-last-in-window"
        document, = self.cases[key]["documents"]
        mutated = deepcopy(self.observations)
        mutated[key]["assessed"][document]["sources"][0]["document_id"] = "wrong-document"
        self.assertEqual(partition_gates(self.report(mutated))[key], ["source_ownership"])

    def test_missing_passage_is_a_quality_regression(self):
        key = "passage-lookahead-boundary-last-in-window"
        case = self.cases[key]
        actual = self.observations[key]
        baseline = score_case(case, actual, self.config)["metrics"]
        changed = deepcopy(actual)
        changed["retrieval"]["assessed_passages"] = changed["retrieval"]["passages"][:40]
        result = score_case(case, changed, self.config)
        self.assertIn("retrieval.qualifying_evidence_coverage", quality_regressions(baseline, result["metrics"]))

    def test_reordered_results_report_a_ranking_regression(self):
        key = "passage-lookahead-boundary-last-in-window"
        case = self.cases[key]
        original = self.observations[key]
        altered = deepcopy(original)
        altered["ranking"]["combined"].reverse()
        before = score_case(case, original, self.config)["metrics"]
        after = score_case(case, altered, self.config)["metrics"]
        drops = quality_regressions(before, after)
        self.assertIn("ranking.combined.reciprocal_rank", drops)
        self.assertTrue(all(drop.startswith("ranking.") for drop in drops))

    def test_lost_session_state_fails_hard_gate(self):
        key = "conversation-empty-and-session-reset-isolated-reset"
        mutated = deepcopy(self.observations)
        reset = next(turn for turn in mutated[key]["turns"] if turn["outcome"] == "session_reset")
        reset["state_preservation"].remove("other_session")
        self.assertEqual(partition_gates(self.report(mutated))[key], ["conversation_state"])

    def test_invalid_denominator_and_excess_supplements_fail_hard_gates(self):
        key = "passage-lookahead-boundary-last-in-window"
        mutated = deepcopy(self.observations)
        document, = self.cases[key]["documents"]
        mutated[key]["supplemental"][document].extend(["extra-one", "extra-two"])
        report = self.report(mutated)
        result = next(case for case in report["cases"] if case["scenario_id"] == key)
        result["metrics"]["retrieval"]["document_recall@10"]["denominator"] = 0
        self.assertEqual(invalid_metrics(result), 1)
        self.assertEqual(partition_gates(report)[key], ["metric_denominators", "resource_bounds"])
