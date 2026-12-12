import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.evaluate_m6 import make_report, score_case, smoke_observations
from scripts.m6_dataset import DATA, load_dataset, partition_cases, validate_dataset


class EvaluationDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.fixtures, cls.manifest = load_dataset()

    def setUp(self):
        self.data = deepcopy(self.dataset)
        self.source = deepcopy(self.fixtures)
        self.case = self.data["scenarios"][0]
        self.doc, self.label = next(iter(self.case["documents"].items()))
        self.evidence = self.label["evidence"]["skill:python"]

    def test_frozen_cohort_and_partition_counts(self):
        cases = self.data["scenarios"]
        self.assertEqual(Counter(case["layer"] for case in cases), {"passage": 20, "ranking": 16, "conversation": 12})
        self.assertEqual(Counter(case["partition"] for case in cases), {"development": 30, "held_out": 18})
        self.assertEqual(partition_cases(cases), partition_cases(reversed(cases)))
        self.assertEqual(len(self.source["documents"]), 58)

    def test_invalid_schema_or_missing_field_rejected(self):
        self.data["schema_version"] = True
        with self.assertRaisesRegex(ValueError, "schema version"):
            validate_dataset(self.data, self.source)
        self.data["schema_version"] = 1
        del self.case["partition"]
        with self.assertRaisesRegex(ValueError, "dataset field"):
            validate_dataset(self.data, self.source)

    def test_duplicate_ids_and_content_rejected(self):
        self.data["scenarios"].append(deepcopy(self.case))
        with self.assertRaisesRegex(ValueError, "duplicate scenario ID"):
            validate_dataset(self.data, self.source)
        self.data["scenarios"][-1]["id"] += "-duplicate"
        with self.assertRaisesRegex(ValueError, "Duplicate scenario content"):
            validate_dataset(self.data, self.source)

    def test_duplicate_input_cannot_move_to_another_family_and_partition(self):
        original = next(case for case in self.data["scenarios"] if case["layer"] == "passage" and case["partition"] == "development")
        copy = deepcopy(original)
        copy["family"] = "shadow-family"
        copy["id"] = "passage-shadow-family-copy"
        self.data["scenarios"].append(copy)
        assignments = partition_cases(self.data["scenarios"])
        for case in self.data["scenarios"]:
            case["partition"] = assignments[case["family"]]
        with self.assertRaisesRegex(ValueError, "Duplicate scenario content|Fixture shared across partitions"):
            validate_dataset(self.data, self.source)

    def test_invalid_grades_rejected(self):
        self.label["grade"] = 4
        with self.assertRaisesRegex(ValueError, "grade"):
            validate_dataset(self.data, self.source)
        self.label["grade"] = 3
        next(iter(self.case["placements"].values()))["grade"] = False
        with self.assertRaisesRegex(ValueError, "grade"):
            validate_dataset(self.data, self.source)

    def test_broken_and_cross_document_citations_rejected(self):
        citation = self.evidence["citations"][0]
        correct = citation["passage_id"]
        citation["passage_id"] = "absent"
        with self.assertRaisesRegex(ValueError, "source reference"):
            validate_dataset(self.data, self.source)
        citation["passage_id"] = next(f["passages"][0]["id"] for d, f in self.source["documents"].items() if d != self.doc)
        with self.assertRaisesRegex(ValueError, "Cross-document"):
            validate_dataset(self.data, self.source)
        citation.update(passage_id=correct, span=[0, 10_000])
        with self.assertRaisesRegex(ValueError, "citation span"):
            validate_dataset(self.data, self.source)

    def test_invalid_fixture_identity_and_missing_passage_rejected(self):
        fixture = self.source["documents"][self.doc]
        source = fixture["source"]
        fixture["source"] = "../outside.txt"
        with self.assertRaisesRegex(ValueError, "fixture source"):
            validate_dataset(self.data, self.source)
        fixture["source"] = source
        self.case["placements"].pop(next(iter(self.case["placements"])))
        with self.assertRaisesRegex(ValueError, "passage placement"):
            validate_dataset(self.data, self.source)

    def test_invalid_criterion_and_inconsistent_support_rejected(self):
        self.case["criteria"]["skill:imaginary"] = {"priority": "mandatory"}
        with self.assertRaisesRegex(ValueError, "Invalid criterion"):
            validate_dataset(self.data, self.source)
        del self.case["criteria"]["skill:imaginary"]
        self.evidence["status"] = "not_found"
        with self.assertRaisesRegex(ValueError, "Inconsistent evidence group"):
            validate_dataset(self.data, self.source)
        self.evidence.update(status="supported", citations=[])
        with self.assertRaisesRegex(ValueError, "needs a source citation"):
            validate_dataset(self.data, self.source)

    def test_partition_assignments_are_frozen(self):
        self.case["partition"] = "development" if self.case["partition"] == "held_out" else "held_out"
        with self.assertRaisesRegex(ValueError, "Invalid partition assignment"):
            validate_dataset(self.data, self.source)

    def test_unavailable_or_unknown_conversation_fields_rejected(self):
        case = next(row for row in self.data["scenarios"] if row["layer"] == "conversation")
        case["turns"][0]["checks"]["candidate_resolution"] = ["other-candidate"]
        with self.assertRaisesRegex(ValueError, "Unknown resolved candidate"):
            validate_dataset(self.data, self.source)

    def test_frozen_hash_verifies_lf_and_crlf_and_detects_tampering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "synthetic").mkdir()
            for filename in ("m6_scenarios.json", "m6_manifest.json", "synthetic/m6_fixtures.json"):
                (root / filename).write_bytes((DATA / filename).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            self.assertEqual(load_dataset(root)[2], self.manifest)
            path = root / "m6_scenarios.json"
            self.data["scenarios"][0]["description"] += " Tampered."
            path.write_text(json.dumps(self.data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_dataset(root)


class EvaluationRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, _, cls.manifest = load_dataset()

    def test_development_oracle_is_deterministic_and_held_out_excluded(self):
        observations = smoke_observations(self.dataset)
        result = make_report(self.dataset, self.manifest, "development", observations, {"mode": "unit_fixture"})
        self.assertEqual(result, make_report(self.dataset, self.manifest, "development",
                                            smoke_observations(self.dataset), {"mode": "unit_fixture"}))
        self.assertEqual(len(result["cases"]), 30)
        self.assertTrue(all(not case["failure_classes"] and case["partition"] == "development" for case in result["cases"]))
        with self.assertRaisesRegex(ValueError, "outside the selected partition"):
            make_report(self.dataset, self.manifest, "held_out", observations, {"mode": "unit_fixture"})

    def test_seeded_retrieval_ranking_and_false_support_failures_are_separate(self):
        case = {"id": "unit-seeded", "layer": "ranking", "partition": "development",
                "criteria": {"skill:python": {"priority": "mandatory"}},
                "documents": {"review": {"grade": 3, "group": "evidence_review",
                                         "evidence": {"skill:python": {"status": "uncertain", "citations": []}}}},
                "placements": {"passage": {"grade": 2}}}
        actual = {"retrieval": {"discovered": [], "assessed_passages": []}, "ranking": {"combined": []},
                  "assessed": {"review": {"group": "supported", "criteria": {"skill:python": {"status": "supported"}}}}}
        result = score_case(case, actual, self.dataset["configuration"])
        self.assertIn("retrieval.candidate_discovery_coverage", result["failure_classes"])
        self.assertIn("ranking.combined.recall@10", result["failure_classes"])
        self.assertIn("eligibility.false_mandatory_support", result["failure_classes"])
        self.assertIn("eligibility.supported_contamination", result["failure_classes"])

    def test_clarification_view_and_unavailable_observation_stay_distinct(self):
        case = next(row for row in self.dataset["scenarios"] if "clarification-in-ranking" in row["id"])
        preview = next(iter(case["documents"]))
        result = score_case(case, {"ranking": {"clarification_preview": [preview]}}, self.dataset["configuration"])
        self.assertEqual(result["metrics"]["ranking.clarification_preview"]["recall@10"]["value"], 1)
        self.assertNotIn("ranking.supported", result["metrics"])
        absent = score_case(case, None, self.dataset["configuration"])
        self.assertIsNone(absent["metrics"]["ranking.clarification_preview"]["recall@10"]["value"])
        self.assertEqual(absent["failure_classes"], ["observation_unavailable"])
