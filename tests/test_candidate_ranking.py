import json
import unittest
from dataclasses import replace
from datetime import date
from hashlib import sha256
from unittest.mock import patch

import evaluation
import job_matcher
import matching_agent
from candidate_evidence import assess_candidate_evidence
from candidate_ranking import AssessedCandidate, aggregate_candidates, rank_candidates
from requirements_model import parse_requirements
from resource_limits import DEFAULT_LIMITS
from scoring_policy import ScoringWeights, build_scoring_plan, score_candidate


def source_id(source):
    return sha256(source.encode()).hexdigest()


def chunk(source, text="Built Python tools.", *, relevance=0.8, name=None, ordinal=0, section="experience"):
    document_id = source_id(source)
    chunk_id = source_id(json.dumps([document_id, section, ordinal]))
    return {"text": text, "relevance": relevance, "metadata": {
        "resume_path": source, "document_id": document_id, "chunk_id": chunk_id, "chunk_index": ordinal,
        "section": section, "candidate_name": name or f"Synthetic {source}",
    }}


def match(rows, query="Python required", k=10, **kwargs):
    with (patch.object(job_matcher, "_load_vector_store"),
          patch.object(job_matcher, "_retrieve_chunks", return_value=rows)):
        return job_matcher.match_job_description(query, top_k_candidates=k, **kwargs)


def fixture_group(paths, text="Built Python tools."):
    return [chunk(path, text, name="Synthetic Candidate") for path in paths]


class PoolAndGroupingTests(unittest.TestCase):
    def test_every_candidate_assessed_once_before_output_limit(self):
        rows = fixture_group(["one.txt", "two.txt", "three.txt", "four.txt"])
        with (patch.object(job_matcher, "score_candidate", wraps=score_candidate) as score,
              patch.object(job_matcher, "assess_candidate_evidence", wraps=assess_candidate_evidence) as evidence):
            result = match([*rows, rows[0]], k=1)
        self.assertEqual((evidence.call_count, score.call_count), (4, 4))
        self.assertEqual(len(result["ranking"]["groups"]["supported"]), 1)

    def test_authoritative_tie_break_runs_before_the_legacy_cutoff(self):
        first = chunk("team-b/site.txt", "Built React sites.", relevance=1, name="Synthetic React")
        second = chunk("team-a/site.txt", "Built React sites using AWS.", relevance=0, name="Synthetic Both")
        query = "React required. AWS optional."
        discovered = [first, second]
        full = match(discovered, query)["ranking"]["groups"]["supported"]
        by_id = {row["candidate_id"]: row for row in full}
        old_pool = [by_id[row["metadata"]["document_id"]] for row in discovered]
        old_top_one = sorted(old_pool, key=lambda row: (row["eligible"], row["match_score"]), reverse=True)[:1]
        old_agent_choice = max(old_pool, key=lambda row: (row["eligible"], len(row["matched_must_haves"]),
                                                         row["match_score"], len(row["matched_nice_to_haves"])))
        self.assertEqual([row["match_score"] for row in old_pool], [81.25, 81.25])
        self.assertEqual(old_top_one[0]["candidate_name"], "Synthetic React")
        chosen, = match(discovered, query, k=1)["top_matches"]
        self.assertEqual(chosen["candidate_id"], old_agent_choice["candidate_id"])
        self.assertEqual(chosen["candidate_name"], "Synthetic Both")

    def test_higher_score_stays_in_review_for_a_duration_gap(self):
        rows = [chunk("supported.txt", "Built Python tools. Five years overall experience.", relevance=0),
                chunk("review.txt", "Built Python tools. 59 months overall experience.", relevance=1)]
        result = match(rows, "Python required. 60 months overall.", k=1)
        supported, = result["ranking"]["groups"]["supported"]
        review, = result["ranking"]["groups"]["evidence_review"]
        self.assertGreater(review["match_score"], supported["match_score"])
        self.assertEqual(review["score_assessment"]["mandatory"][1]["status"], "insufficient")
        self.assertTrue(supported["eligible"])
        self.assertFalse(review["eligible"])
        self.assertEqual(result["top_matches"], [supported])

    def test_groups_hold_distinct_candidate_ids(self):
        result = match([chunk("supported.txt"), chunk("review.txt", "Built React sites.")])["ranking"]
        supported, = result["groups"]["supported"]
        review, = result["groups"]["evidence_review"]
        self.assertNotEqual(supported["candidate_id"], review["candidate_id"])
        self.assertEqual((supported["group"], review["group"], review["group_rank"]), ("supported", "evidence_review", 1))
        self.assertEqual(review["score_assessment"]["mandatory"][0]["status"], "not_found")

    def test_optional_gap_leaves_candidate_supported(self):
        ranking = match([chunk("one.txt")], "Python required. AWS optional.")["ranking"]
        supported, = ranking["groups"]["supported"]
        self.assertEqual(supported["score_assessment"]["optional"][0]["status"], "not_found")
        self.assertEqual(ranking["groups"]["evidence_review"], [])

    def test_duration_without_source_is_reviewed(self):
        row, = match([chunk("one.txt")], "Python required. 36 months overall.")["ranking"]["groups"]["evidence_review"]
        self.assertIsNone(row["experience_years"])
        self.assertEqual(row["score_assessment"]["mandatory"][1]["status"], "not_found")

    def test_explicit_denial_is_reviewed(self):
        row, = match([chunk("one.txt", "Never used Python.")])["ranking"]["groups"]["evidence_review"]
        self.assertEqual(row["score_assessment"]["mandatory"][0]["status"], "contradicted")

    def test_conflicting_claims_are_reviewed(self):
        row, = match([chunk("one.txt", "Never used Python. Built Python tools.")])["ranking"]["groups"]["evidence_review"]
        self.assertEqual(row["score_assessment"]["mandatory"][0]["status"], "conflicting")

    def test_either_alternative_option_in_support_group(self):
        rows = [chunk("react.txt", "Built React sites."), chunk("angular.txt", "Built Angular sites.")]
        ranking = match(rows, "React or Angular")["ranking"]
        self.assertEqual(ranking["counts"]["supported"]["total"], 2)
        for row in ranking["groups"]["supported"]:
            self.assertEqual(len(row["score_assessment"]["mandatory"]), 1)

    def test_ambiguous_request_has_neither_mandatory_group(self):
        result = match([chunk("one.txt")], "Python required. React or a similar framework.")
        ranking = result["ranking"]
        self.assertEqual(ranking["status"], "clarification_required")
        self.assertEqual(ranking["groups"]["supported"], [])
        self.assertEqual(ranking["groups"]["evidence_review"], [])
        pending, = ranking["groups"]["clarification"]
        self.assertIsNone(pending["match_score"])
        self.assertEqual(pending["score_assessment"]["mandatory"][0]["status"], "supported")
        self.assertTrue(result["requirements_for_clarification"])

    def test_insufficient_requirements_do_not_retrieve_candidates(self):
        with patch.object(job_matcher, "_load_vector_store") as store:
            result = job_matcher.match_job_description("Find someone qualified")
        store.assert_not_called()
        self.assertEqual(result["ranking"]["status"], "clarification_required")
        self.assertEqual(result["ranking"]["assessed_candidates"], 0)

    def test_empty_retrieval_pool_reports_zero(self):
        result = match([])
        self.assertEqual(result["error"]["code"], "no_matching_candidates")
        self.assertEqual(result["ranking"]["status"], "empty")
        self.assertEqual(result["ranking"]["assessed_candidates"], 0)
        self.assertEqual(result["top_matches"], [])

    def test_absent_usable_metadata_reports_retrieved_chunks(self):
        row = chunk("one.txt")
        del row["metadata"]["resume_path"]
        ranking = match([row])["ranking"]
        self.assertEqual((ranking["status"], ranking["retrieved_chunks"], ranking["assessed_candidates"]), ("empty", 1, 0))

    def test_no_supported_candidates_keeps_review_flat_view(self):
        result = match([chunk("review.txt", "Built Rust tools.")])
        self.assertEqual(result["top_matches"], result["ranking"]["groups"]["evidence_review"])
        self.assertFalse(result["ranking"]["groups"]["supported"])

    def test_no_review_candidates_returns_supported_only(self):
        result = match([chunk("supported.txt")])
        self.assertEqual(result["top_matches"], result["ranking"]["groups"]["supported"])
        self.assertFalse(result["ranking"]["groups"]["evidence_review"])

    def test_group_limits_after_complete_pool_assessment(self):
        rows = [*fixture_group(["one.txt", "two.txt", "three.txt"]),
                *fixture_group(["four.txt", "five.txt", "six.txt", "seven.txt"], "Built Rust tools.")]
        result = match([*rows, rows[0]], k=2, retrieval_k=10)
        ranking = result["ranking"]
        self.assertEqual(ranking["limit_per_group"], 2)
        self.assertEqual(ranking["retrieval_depth"], 10)
        self.assertEqual(ranking["retrieved_chunks"], 8)
        self.assertEqual(ranking["assessed_candidates"], 7)
        self.assertEqual(ranking["counts"]["supported"], {"total": 3, "returned": 2, "truncated": True})
        self.assertEqual(ranking["counts"]["evidence_review"], {"total": 4, "returned": 2, "truncated": True})
        self.assertEqual(ranking["counts"]["clarification"], {"total": 0, "returned": 0, "truncated": False})
        self.assertEqual([row["rank"] for row in ranking["groups"]["evidence_review"]], [3, 4])
        self.assertEqual(result["top_matches"], ranking["groups"]["supported"])

    def test_flat_view_is_supported_then_review_up_to_top_k(self):
        rows = [chunk("supported.txt"), *fixture_group(["one.txt", "two.txt"], "Built Rust tools.")]
        result = match(rows, k=2)
        groups = result["ranking"]["groups"]
        self.assertEqual(result["top_matches"], [groups["supported"][0], groups["evidence_review"][0]])
        self.assertFalse(result["ranking"]["counts"]["evidence_review"]["truncated"])


class IdentityAndRankingTests(unittest.TestCase):
    def test_same_display_name_keeps_two_candidates(self):
        candidates = match(fixture_group(["candidate-a.txt", "candidate-b.txt"]))["top_matches"]
        self.assertEqual({row["candidate_name"] for row in candidates}, {"Synthetic Candidate"})
        self.assertEqual(len({row["candidate_id"] for row in candidates}), 2)

    def test_same_basename_keeps_two_documents(self):
        candidates = match(fixture_group(["a/resume.txt", "b/resume.txt"]))["top_matches"]
        self.assertEqual([row["resume_path"] for row in candidates], ["resume.txt", "resume.txt"])
        self.assertEqual({row["document_id"] for row in candidates}, {source_id("a/resume.txt"), source_id("b/resume.txt")})

    def test_backend_document_identity_is_reused_and_links_evidence(self):
        source = "team/resume.txt"
        row, = match([chunk(source), chunk(source, "Deployed Python tasks.", ordinal=1)])["top_matches"]
        self.assertEqual(row["candidate_id"], source_id(source))
        self.assertEqual(row["candidate_id"], row["document_id"])
        sources = row["candidate_evidence"]["requirements"][0]["observations"]
        self.assertEqual({item["source"]["document_id"] for item in sources}, {row["document_id"]})

    def test_bad_or_missing_document_identity_never_merges_sources(self):
        first, second = fixture_group(["a/one.txt", "b/one.txt"])
        del first["metadata"]["document_id"]
        second["metadata"]["document_id"] = source_id("a/one.txt")
        result = match([first, second])["top_matches"]
        self.assertEqual({row["candidate_id"] for row in result}, {source_id("a/one.txt"), source_id("b/one.txt")})
        self.assertTrue(all(row["document_id"] is None for row in result))

    def test_duplicate_chunks_leave_evidence_and_score_unchanged(self):
        a = chunk("one.txt", relevance=0.95)
        b = chunk("one.txt", "Other work", relevance=0.2, ordinal=1)
        duplicate_content = chunk("one.txt", relevance=0.9, ordinal=2)
        before, = match([a, b])["top_matches"]
        after, = match([a, b, a, duplicate_content])["top_matches"]
        self.assertEqual(before, after)

    def test_evidence_with_same_text_in_different_sections_is_retained(self):
        source = "same.txt"
        rows = [chunk(source, section="experience"), chunk(source, section="education")]
        row, = match(rows)["top_matches"]
        evidence, = row["candidate_evidence"]["requirements"]
        self.assertEqual({item["source"]["section"] for item in evidence["observations"]}, {"experience", "education"})

    def test_equal_scores_use_candidate_id_and_ignore_names(self):
        paths = sorted(["candidate-a.txt", "candidate-b.txt"], key=source_id, reverse=True)
        rows = [chunk(paths[0], name="AAA Synthetic"), chunk(paths[1], name="ZZZ Synthetic")]
        first, second = match(rows)["top_matches"]
        self.assertEqual((first["candidate_name"], second["candidate_name"]), ("ZZZ Synthetic", "AAA Synthetic"))
        self.assertEqual(first["match_score"], second["match_score"])

    def test_rank_uses_unrounded_score(self):
        lower, higher = sorted(["candidate-a.txt", "candidate-b.txt"], key=source_id)
        rows = [chunk(lower, relevance=0.80000), chunk(higher, relevance=0.80001)]
        first, second = match(rows)["top_matches"]
        self.assertEqual(first["candidate_id"], source_id(higher))
        self.assertGreater(first["match_score"], second["match_score"])
        self.assertEqual(round(first["match_score"], 1), round(second["match_score"], 1))

    def test_reversing_chunk_order_preserves_entire_result(self):
        rows = [chunk("one.txt"), chunk("one.txt", "Deployed Python jobs.", ordinal=1), chunk("two.txt"),
                chunk("three.txt", "Never used Python.")]
        self.assertEqual(match(rows), match(list(reversed(rows))))

    def test_unavailable_score_sorts_after_zero_in_same_group(self):
        paths = sorted(["unknown.txt", "scored.txt"], key=source_id)
        requirements = parse_requirements("Python required")
        plan = build_scoring_plan(requirements)
        pool = []
        for path, weights in zip(paths, (ScoringWeights(0, 1, 0, 0), ScoringWeights(0, 0, 0, 1)), strict=True):
            candidate, = aggregate_candidates([chunk(path, relevance=0)])
            evidence = assess_candidate_evidence(candidate.chunks, requirements, reference_date=date(2024, 1, 1))
            pool.append(AssessedCandidate(candidate, score_candidate(plan, evidence, candidate.chunks, weights), evidence))
        ranked = rank_candidates(pool)["supported"]
        self.assertEqual([row.assessment.score for row in ranked], [0, None])
        self.assertEqual([row.candidate.candidate_id for row in ranked], [source_id(paths[1]), source_id(paths[0])])


class RankingIntegrationTests(unittest.TestCase):
    def test_matcher_and_agent_order_and_groups_match(self):
        rows = [*fixture_group(["one.txt", "two.txt"]), chunk("three.txt", "Never used Python.")]
        with (patch.object(job_matcher, "_load_vector_store"),
              patch.object(job_matcher, "_retrieve_chunks", return_value=rows)):
            result = job_matcher.match_job_description("Python required")
            state = matching_agent.MatchingAgent().invoke("Python required")
        self.assertEqual(state["candidate_ranking"], result["ranking"])
        self.assertEqual([row["candidate_id"] for row in state["candidate_shortlist"]],
                         [row["candidate_id"] for row in result["top_matches"]])
        self.assertIn("Mandatory requirements supported", state["report"])
        self.assertIn("Mandatory evidence review", state["report"])

    def test_agent_can_reference_review_rows_outside_flat_top_k(self):
        rows = [chunk("one.txt", name="Synthetic Supported"), chunk("two.txt", "Never used Python.", name="Synthetic Review")]
        result = match(rows, k=1)
        with patch.object(matching_agent, "match_job_description", return_value=result):
            state = matching_agent.MatchingAgent().invoke("Python required")
        self.assertEqual(len(state["candidate_shortlist"]), 1)
        compared = matching_agent.compare_candidates(["2"], state)
        self.assertEqual(compared["candidates"][0]["candidate_id"], source_id("two.txt"))
        self.assertEqual(compared["candidates"][0]["group"], "evidence_review")

    def test_ambiguous_display_label_can_be_disambiguated_by_stable_identity(self):
        result = match(fixture_group(["a/resume.txt", "b/resume.txt"]))
        state = {"candidate_ranking": result["ranking"]}
        self.assertFalse(matching_agent.compare_candidates(["Synthetic Candidate"], state)["success"])
        selected = matching_agent.compare_candidates([source_id("b/resume.txt")], state)
        self.assertEqual(selected["candidates"][0]["candidate_id"], source_id("b/resume.txt"))

    def test_evaluation_separates_supported_and_compatibility_metrics(self):
        rows = [chunk("review.txt", "Never used Python.", name="Synthetic Expected"),
                chunk("supported.txt", name="Synthetic Other")]
        item = {"job_id": "controlled", "job_description_file": "unused.txt", "expected_candidates": ["Synthetic Expected"]}
        with (patch.object(evaluation, "load_golden_dataset", return_value=[item]),
              patch.object(evaluation, "load_job_description", return_value="Python required"),
              patch.object(job_matcher, "_load_vector_store"),
              patch.object(job_matcher, "_retrieve_chunks", return_value=rows)):
            metrics = evaluation.evaluate()
        job, = metrics["per_job_results"]
        self.assertEqual(job["retrieved_candidates"], ["Synthetic Other", "Synthetic Expected"])
        self.assertTrue(job["top_3_hit"])
        self.assertFalse(job["supported_top_3_hit"])
        self.assertEqual(metrics["supported_top_5_recall"], 0)
        self.assertEqual(job["ranked_groups"]["evidence_review"][0]["candidate_id"], source_id("review.txt"))

    def test_weights_and_retrieval_defaults_are_unchanged(self):
        with (patch.object(job_matcher, "_load_vector_store"),
              patch.object(job_matcher, "_retrieve_chunks", return_value=[chunk("one.txt")]) as retrieve):
            result = job_matcher.match_job_description("Python required")
            baseline = job_matcher.match_job_description("Python required", expand_evidence=False)
        self.assertEqual(result["ranking"]["retrieval_depth"], 40)
        self.assertEqual(retrieve.call_args_list[0].args[-1],
                         40 + result["evidence_expansion"]["requested_lookahead_chunks"])
        self.assertEqual(retrieve.call_args_list[1].args[-1], 40)
        self.assertEqual(baseline["ranking"], result["ranking"])
        self.assertEqual(result["top_matches"][0]["score_assessment"]["configured_weights"],
                         {"mandatory_skills": 0.5, "optional_skills": 0.15, "experience": 0.2, "semantic": 0.15})

    def test_limits_still_prevent_retrieval_before_assessment(self):
        limits = replace(DEFAULT_LIMITS, max_retrieval_chunks=5)
        with patch.object(job_matcher, "_load_vector_store") as load:
            result = job_matcher.match_job_description("Python required", top_k_candidates=6, retrieval_k=5, limits=limits)
        load.assert_not_called()
        self.assertEqual(result["error"]["code"], "resource_limit_exceeded")

    def test_group_output_retains_privacy_boundaries(self):
        path = "C:/synthetic/private/resume.txt"
        email = "synthetic@example.test"
        result = match([chunk(path, f"Never used Python. {email}", name="Synthetic Candidate")])
        serialized = json.dumps(result)
        self.assertNotIn(path, serialized)
        self.assertNotIn(email, serialized)
        row, = result["ranking"]["groups"]["evidence_review"]
        self.assertEqual((row["candidate_id"], row["resume_path"]), (source_id(path), "resume.txt"))
