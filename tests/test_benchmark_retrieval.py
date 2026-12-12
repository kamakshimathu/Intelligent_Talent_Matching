import unittest
from hashlib import sha256
from unittest.mock import patch

from requirements_model import parse_requirements
from scripts import benchmark_retrieval as benchmark


class RetrievalBenchmarkTests(unittest.TestCase):
    def test_exclusive_times_subtract_nested_phases_only_once(self):
        ticks = iter((0, 1, 2, 4, 6, 10, 12, 15))
        timer = benchmark.Timer(clock=lambda: next(ticks))
        with timer.phase("matcher"):
            with timer.phase("retrieve"):
                with timer.phase("encode"):
                    pass
                with timer.phase("encode"):
                    pass
        self.assertEqual(timer.phases["encode"], {"calls": 2, "inclusive_ns": 6, "exclusive_ns": 6})
        self.assertEqual(timer.phases["retrieve"], {"calls": 1, "inclusive_ns": 11, "exclusive_ns": 5})
        self.assertEqual(timer.phases["matcher"], {"calls": 1, "inclusive_ns": 15, "exclusive_ns": 4})

    def test_summary_keeps_fresh_repeat_and_distinct_samples_separate(self):
        def example(kind, span):
            return {"sample_type": kind, "phases": {
                "matcher": {"calls": 1, "inclusive_ns": span * 1_000_000, "exclusive_ns": span * 500_000},
            }}

        stats = benchmark.summarize([{"observations": [
            example("fresh", 11), example("fresh", 7), example("fresh", 9), example("repeat", 3),
        ]}])
        self.assertEqual(stats["fresh"]["matcher"]["inclusive_ms"], {"n": 3, "min": 7, "median": 9, "max": 11})
        self.assertEqual(stats["repeat"]["matcher"]["exclusive_ms"], {"n": 1, "min": 1.5, "median": 1.5, "max": 1.5})

    def test_worker_uses_three_same_and_three_distinct_warm_calls(self):
        with patch.object(benchmark, "measure_match", side_effect=lambda _, job, kind: (job, kind)):
            fresh = benchmark.worker("fresh")
            panel = benchmark.worker("panel")
        self.assertEqual(fresh, [(benchmark.ANCHOR, "fresh_process_first_match")])
        self.assertEqual(panel[:4], [(benchmark.ANCHOR, "panel_first_match")] + [(benchmark.ANCHOR, "same_query_repeat")] * 3)
        self.assertEqual(panel[4:], [(job, "distinct_query") for job in benchmark.DISTINCT])

    def test_depth_prefix_can_recover_evidence_for_an_already_discovered_document(self):
        source = "synthetic.txt"
        doc = sha256(source.encode()).hexdigest()
        passage = "Built Python services."
        case = {"query": "Python required.", "limit": 1, "labels": [
            {"document_id": doc, "group": "supported", "relevant": True, "excerpt": passage},
        ]}
        chunks = [{"text": text, "relevance": score, "metadata": {
            "resume_path": source, "document_id": doc, "chunk_id": sha256(text.encode()).hexdigest(),
            "candidate_name": "Synthetic", "section": section,
        }} for text, score, section in (("Python", 0.9, "skills"), (passage, 0.8, "experience"))]
        shallow, deep = benchmark.depth_panel(case, parse_requirements(case["query"]), object(), chunks, (1, 2))
        self.assertEqual(shallow["expected_documents_retrieved"], [doc])
        self.assertTrue(deep["known_passage_coverage"][doc])
        self.assertFalse(shallow["known_passage_coverage"][doc])
        self.assertEqual(shallow["full_groups"]["evidence_review"], [doc])
        self.assertEqual(deep["full_groups"]["supported"], [doc])
        self.assertFalse(deep["changes_from_previous"]["newly_assessed"])
        self.assertEqual(deep["changes_from_previous"]["moved"], [
            {"document_id": doc, "before": ("evidence_review", 1), "after": ("supported", 1)},
        ])
        self.assertEqual(shallow["metrics"]["supported"]["hit@1"]["value"], 0)
        self.assertEqual(deep["metrics"]["supported"]["hit@1"]["value"], 1)
