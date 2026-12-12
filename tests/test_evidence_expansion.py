import json
import unittest
from unittest.mock import patch

import job_matcher
from resource_limits import DEFAULT_LIMITS, ResourceLimits
from scripts.evaluate_m5c import comparisons, fixture_chunk, targeted_cases


class EvidenceExpansionTests(unittest.TestCase):
    def run_query(self, rows, *, depth=2, limits=DEFAULT_LIMITS):
        with (patch.object(job_matcher, "_load_vector_store"),
              patch.object(job_matcher, "_retrieve_chunks", side_effect=lambda _, __, k: rows[:k]) as search):
            result = job_matcher.match_job_description("Python required.", retrieval_k=depth, top_k_candidates=1,
                                                       limits=limits)
        return result, search.call_args.args[-1]

    def test_same_document_recovers_split_evidence_with_original_semantics(self):
        case, chunks = next(targeted_cases())
        result = comparisons(case, None, object(), chunks)
        baseline, expanded = result["depth40"], result["expansion"]
        key = case["labels"][0]["document_id"]
        self.assertEqual(baseline["assessed"][key]["group"], "evidence_review")
        self.assertEqual(expanded["assessed"][key]["group"], "supported")
        self.assertEqual(expanded["discovered"], baseline["discovered"])
        self.assertEqual(expanded["assessed"][key]["semantic"], baseline["assessed"][key]["semantic"])
        self.assertIn(chunks[40]["metadata"]["chunk_id"], expanded["assessed"][key]["citations"]["skill:python"])
        self.assertTrue(expanded["source_isolation"])

    def test_single_gap_policy_leaves_multi_gap_candidates_for_review(self):
        initial = fixture_chunk("Candidate.txt", 0, "Currently learning Python.")
        supplemental = fixture_chunk("Candidate.txt", 40, "Built Python services. Deployed AWS resources.")
        case = {"id": "two-gaps", "query": "Python and AWS required.", "labels": [], "limit": 1}
        rows = [initial] + [fixture_chunk("Candidate.txt", i, "Unrelated entry.") for i in range(1, 40)] + [supplemental]
        result = comparisons(case, None, object(), rows)
        self.assertEqual(result["expansion"]["expansion"]["supplemental_chunks"], 0)
        self.assertEqual(result["expansion_all_gaps"]["expansion"]["supplemental_chunks"], 1)

    def test_supplement_can_add_conflict_and_indirect_evidence_is_not_promoted(self):
        for case, rows in list(targeted_cases())[1:]:
            with self.subTest(case=case["id"]):
                view = comparisons(case, None, object(), rows)["expansion"]
                label, = case["labels"]
                actual = view["assessed"][label["document_id"]]
                self.assertEqual(actual["mandatory"], label["statuses"])
                self.assertEqual(actual["group"], label["group"])

    def test_duplicates_and_source_mismatch_are_excluded_and_citations_remain_redacted(self):
        initial = fixture_chunk("Candidate.txt", 0, "Currently learning Python.")
        copy = fixture_chunk("Candidate.txt", 1, "Currently learning Python.")
        leaked = fixture_chunk("Other.txt", 2, "Built Python services.")
        leaked["metadata"]["document_id"] = initial["metadata"]["document_id"]
        support = fixture_chunk("Candidate.txt", 3, "Built Python services for synthetic@example.com.")
        result, requests = self.run_query([initial, copy, leaked, support, support])
        self.assertEqual(requests, 42)
        self.assertEqual(result["evidence_expansion"]["supplemental_chunks"], 1)
        candidate, = result["top_matches"]
        self.assertTrue(candidate["eligible"])
        self.assertIn(support["metadata"]["chunk_id"], json.dumps(candidate["candidate_evidence"]))
        self.assertNotIn(leaked["metadata"]["chunk_id"], json.dumps(candidate))
        self.assertNotIn("synthetic@example.com", json.dumps(result))

    def test_deterministic_allocation_and_global_budget(self):
        names = [f"Synthetic-{i:02d}.txt" for i in range(40)]
        initial = [fixture_chunk(name, 0, "Currently learning Python.") for name in names]
        tail = [fixture_chunk(name, 1, "Built Python services.") for name in names]
        result, k = self.run_query(initial + tail, depth=40, limits=ResourceLimits(max_retrieval_chunks=42))
        self.assertEqual(k, 42)
        diagnostic = result["evidence_expansion"]
        self.assertEqual(diagnostic["considered_candidates"], 32)
        self.assertEqual(diagnostic["supplemental_chunks"], 2)
        self.assertEqual(diagnostic["max_evidence_chunks"], 42)
        self.assertTrue(diagnostic["truncated"])
        self.assertEqual(result, self.run_query(initial + tail, depth=40, limits=ResourceLimits(max_retrieval_chunks=42))[0])
        zero, k = self.run_query(initial + tail, depth=40, limits=ResourceLimits(max_retrieval_chunks=40))
        self.assertEqual(k, 40)
        self.assertEqual(zero["evidence_expansion"]["supplemental_chunks"], 0)
