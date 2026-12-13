import unittest

from requirements_model import parse_requirements
from ui.presentation import (
    assessment_components,
    candidate_groups,
    candidate_option,
    evaluation_summary,
    format_number,
    markdown,
    readable_ranking_explanation,
    requirements_plan,
    shortlist_counts,
    source_details,
)


class PresentationTests(unittest.TestCase):
    def test_groups_keep_authoritative_order_and_separate_returned_counts(self):
        ordered = [{"candidate_id": "later-identifier", "match_score": 10},
                   {"candidate_id": "earlier-identifier", "match_score": 98}]
        state = {"candidate_ranking": {"groups": {"supported": ordered}, "assessed_candidates": 18,
                                       "counts": {"supported": {"total": 12, "returned": 2},
                                                  "evidence_review": {"total": 6, "returned": 0},
                                                  "clarification": {"total": 0, "returned": 0}}}}
        self.assertEqual(candidate_groups(state)["supported"], ordered)
        self.assertEqual(shortlist_counts(state), {"Assessed": 18, "Returned": 2, "Supported evidence": 12,
                                                  "Evidence review": 6})
        self.assertEqual(shortlist_counts({}), {})

    def test_duplicate_names_keep_distinct_stable_identity(self):
        rows = [{"candidate_name": "Synthetic Ada", "rank": rank, "candidate_id": identifier * 64}
                for rank, identifier in ((1, "a"), (2, "b"))]
        labels = [candidate_option(row) for row in rows]
        self.assertNotEqual(*labels)
        self.assertTrue(all("Synthetic Ada" in label for label in labels))

    def test_unavailable_and_zero_scores_with_independent_weights_and_points(self):
        self.assertEqual(format_number(None), "Unavailable")
        self.assertEqual(format_number(float("nan")), "Unavailable")
        self.assertEqual(format_number(0), "0.0")
        row = {"score_assessment": {"component_scores": {"mandatory_skills": 75},
                                    "effective_weights": {"mandatory_skills": 0.5},
                                    "contributions": {"mandatory_skills": 37.5}}}
        self.assertEqual(assessment_components(row)[0], ("Mandatory alignment", 75, 0.5, 37.5))
        self.assertEqual(assessment_components(row)[1], ("Optional alignment", None, None, None))

    def test_comparison_rounds_weighted_points_without_claiming_a_tie(self):
        exact = ("Alex ranks higher than Jo. Score ordering within this group uses the recorded values "
                 "93.43423880278192 and 93.43256678188688. Both round to the same display score. "
                 "Weighted differences for the higher-ranked row: semantic +0.00167202 points, "
                 "experience -0.291672 points.")
        summary = readable_ranking_explanation(exact)
        self.assertIn("Alex ranks higher than Jo", summary)
        self.assertIn("uses the unrounded alignment scores", summary)
        self.assertIn("Both round to the same display score", summary)
        self.assertIn("+<0.01 points", summary)
        self.assertIn("-0.29 points", summary)
        self.assertNotIn("93.43423880278192", summary)

    def test_comparison_preserves_precedence_unavailable_logic_and_exact_tie_break(self):
        for reason in ("Mandatory group precedence places Supported ahead of Evidence review.",
                       "Score availability decides the order within this group. A recorded score precedes an unavailable score."):
            self.assertEqual(readable_ranking_explanation(reason), reason)
        tie = "The unrounded scores tie exactly at 93.43423880278192. Ascending stable candidate ID breaks this tie."
        self.assertEqual(readable_ranking_explanation(tie),
                         "The unrounded scores tie exactly. Ascending stable candidate ID breaks this tie.")

    def test_source_projection_redacts_and_rejects_foreign_document(self):
        row = {"resume_path": r"C:\private\resume.txt", "document_id": "a" * 64}
        source = {"document_id": "a" * 64, "chunk_id": "b" * 64, "section": "experience", "span": [1, 16],
                  "excerpt": "Built Python services. Contact synthetic@example.test."}
        ref = source_details(row, source)
        self.assertEqual(ref["label"], "resume.txt")
        self.assertEqual(ref["chunk"], "b" * 64)
        self.assertEqual(ref["span"], (1, 16))
        self.assertNotIn("example.test", ref["excerpt"])
        self.assertIn("[redacted]", ref["excerpt"])
        self.assertIsNone(source_details(row, {**source, "document_id": "c" * 64}))

    def test_dynamic_markdown_cannot_create_images_links_or_html(self):
        literal = markdown("![data](https://example.test/pixel) <img>")
        self.assertNotIn("![", literal)
        self.assertNotIn("(https://", literal)
        self.assertIn(r"\<img\>", literal)

    def test_requirements_summary_consumes_the_shared_alternative_plan(self):
        plan = requirements_plan(parse_requirements("AWS or Azure required. Docker optional.").to_payload())
        self.assertIn(("alternative:skill:aws|skill:azure", "mandatory"), [(c.identifier, c.priority) for c in plan.criteria])
        self.assertIn(("skill:docker", "optional"), [(c.identifier, c.priority) for c in plan.criteria])
        self.assertIsNone(requirements_plan({"schema_version": 0}))

    def test_evaluation_summary_uses_published_evidence(self):
        result = evaluation_summary()
        self.assertEqual(result["scenarios"], 48)
        self.assertEqual(result["original"]["numerator"], 3)
        self.assertEqual(result["post"]["numerator"], 4)
        self.assertEqual(result["false_support"], "0/41")
        self.assertLess(result["supported"], result["combined"])
