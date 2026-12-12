import json
import unittest
from datetime import date
from unittest.mock import patch

import job_matcher
import matching_agent
from candidate_evidence import MAX_EXCERPT, MAX_OBSERVATIONS, assess_candidate_evidence
from requirements_model import parse_requirements
from resource_limits import DEFAULT_LIMITS

REFERENCE = date(2024, 6, 15)
DOCUMENT_ID = "a" * 64


def chunk(text, section="experience", ordinal=1, name="Synthetic One", relevance=0.8):
    return {
        "text": text,
        "metadata": {
            "document_id": DOCUMENT_ID, "chunk_id": f"{ordinal:064x}", "section": section,
            "resume_path": f"C:/synthetic/{name}.txt", "candidate_name": name,
            "skills": "Python, AWS", "experience_years": 5,
        },
        "relevance": relevance,
    }


class CandidateEvidenceTests(unittest.TestCase):
    def assess(self, text="", jd="Python", section="experience", chunks=None):
        return assess_candidate_evidence(
            chunks if chunks is not None else [chunk(text, section)], parse_requirements(jd), reference_date=REFERENCE,
        )

    def skill(self, text, jd="Python", section="experience"):
        return self.assess(text, jd, section).requirements[0]

    def test_explicit_professional_usage(self):
        item = self.skill("Built REST APIs using Node.js.", "Node.js")
        self.assertEqual((item.status, item.observations[0].category, item.observations[0].strength),
                         ("supported", "professional", "direct"))

    def test_projects_support_practical_usage(self):
        item = self.skill("Built a local service with Docker.", "Docker", "projects")
        self.assertEqual((item.status, item.observations[0].category), ("supported", "practical"))
        self.assertEqual(item.duration.status, "not_found")

    def test_skills_list_is_self_reported(self):
        item = self.skill("Skills include React and AWS.", "AWS", "skills")
        self.assertEqual((item.status, item.observations[0].category), ("uncertain", "self_reported_skill"))
        self.assertIsNone(item.duration.reported_months)

    def test_certification_and_training_are_not_employment(self):
        for text, section in (("Completed an Azure certification.", "certifications"),
                              ("Used Azure for 5 years in classroom training (Jan 2018 to Jan 2023).", "experience")):
            result = self.assess(text, "Azure", section)
            item = result.requirements[0]
            self.assertEqual((item.status, item.observations[0].category), ("uncertain", "education_or_training"))
            self.assertEqual(item.duration.status, "not_found")
            self.assertEqual(result.overall_experience.status, "not_found")

    def test_learning_only(self):
        item = self.skill("Currently learning Kubernetes.", "Kubernetes")
        self.assertEqual((item.status, item.observations[0].category), ("uncertain", "learning"))

    def test_indirect_team_level_exposure(self):
        item = self.skill("Worked with a team responsible for Java services.", "Java")
        self.assertEqual((item.status, item.observations[0].category), ("uncertain", "indirect"))

    def test_negated_skill_and_scoped_positive(self):
        result = self.assess("No commercial experience with AWS, but built services with Python.", "AWS and Python")
        items = {row.requirement_id: row for row in result.requirements}
        self.assertEqual({key: row.status for key, row in items.items()}, {"skill:aws": "contradicted", "skill:python": "supported"})
        self.assertEqual(items["skill:aws"].observations[0].category, "negated")

    def test_technology_specific_denials(self):
        for text in ("No Python experience.", "Python: no experience.", "I do not have production experience with Python.",
                     "Built the pipelines without using Python."):
            with self.subTest(text=text):
                self.assertEqual(self.skill(text).status, "contradicted")

    def test_conflicting_positive_and_negative_evidence(self):
        item = self.skill("No commercial experience with AWS. Deployed applications with AWS.", "AWS")
        self.assertEqual(item.status, "uncertain")
        self.assertEqual({entry.category for entry in item.observations}, {"professional", "negated"})
        self.assertTrue(item.limitations)

    def test_ambiguous_mention(self):
        item = self.skill("Python came up in planning.")
        self.assertEqual((item.status, item.observations[0].category), ("uncertain", "ambiguous"))

    def test_related_technologies_stay_distinct(self):
        result = self.assess("Built services in Node.js and interfaces in React Native.", "JavaScript and React")
        self.assertEqual([row.status for row in result.requirements], ["not_found", "not_found"])

    def test_equivalent_aliases_deduplicate(self):
        item = self.skill("Deployed to AWS (Amazon Web Services). Deployed to AWS (AWS).", "AWS")
        self.assertEqual(len(item.observations), 1)

    def test_overlapping_and_repeated_chunks_do_not_inflate_evidence(self):
        first = chunk("Summary\nBuilt an app using Python.")
        second = chunk("Built an app using Python.\nMaintained runbooks.", ordinal=2)
        item = self.assess(chunks=[first, first, second]).requirements[0]
        self.assertEqual(len(item.observations), 1)
        self.assertEqual(item.observations[0].source.chunk_id, first["metadata"]["chunk_id"])

    def test_source_ids_section_and_chunk_relative_span(self):
        text = "Other line.\nBuilt jobs with Python."
        source = self.skill(text).observations[0].source
        self.assertEqual((source.document_id, source.chunk_id, source.section), (DOCUMENT_ID, f"{1:064x}", "experience"))
        self.assertEqual(text[slice(*source.span)], "Python")
        self.assertEqual(source.excerpt, "Built jobs with Python.")

    def test_redacted_bounded_citations_and_header_omission(self):
        text = "Built tools with Python using C:/synthetic/private.txt, /work/private/file and synthetic@example.invalid " + "pad " * 100
        result = self.assess(chunks=[chunk(text), chunk("Used Python for 8 years.", "header", 2)])
        item = result.requirements[0]
        excerpt = item.observations[0].source.excerpt
        self.assertTrue(len(excerpt) <= MAX_EXCERPT and "Python" in excerpt and "[redacted]" in excerpt)
        self.assertNotIn("synthetic@example.invalid", json.dumps(result.to_payload()))
        self.assertNotIn("C:/synthetic", json.dumps(result.to_payload()))
        self.assertNotIn("/work/private", json.dumps(result.to_payload()))
        self.assertIsNone(item.duration.reported_months)

    def test_public_observations_are_bounded_and_include_conflict(self):
        text = "\n".join([f"Built tool {n} with Python." for n in range(10)] + ["Never used Python."])
        item = self.skill(text)
        self.assertEqual(len(item.observations), MAX_OBSERVATIONS)
        self.assertIn("negated", [row.category for row in item.observations])

    def test_explicit_overall_experience_claim(self):
        overall = self.assess("5 years of professional experience.", section="summary").overall_experience
        self.assertEqual((overall.status, overall.reported_months, overall.dated_months), ("supported", 60, None))
        self.assertEqual(overall.observations[0].category, "self_reported")

    def test_dated_employment_duration(self):
        result = self.assess("Engineer: January 2020 to January 2023.").overall_experience
        self.assertEqual(result.dated_months, 37)
        self.assertEqual(result.observations[0].end_month_exclusive, "2023-02")

    def test_multiple_dated_roles_keep_gaps(self):
        text = "Junior: Jan 2020 to Dec 2020\nAnalyst: Jan 2023 to Dec 2023"
        self.assertEqual(self.assess(text).overall_experience.dated_months, 24)

    def test_overlapping_roles_contribute_unique_calendar_months(self):
        text = "Analyst: Jan 2020 \u2013 Dec 2022\nEngineer: Jan 2021 \u2013 Dec 2023"
        self.assertEqual(self.assess(text).overall_experience.dated_months, 48)

    def test_ongoing_role_uses_fixed_date(self):
        result = self.assess("Engineer: February 2022 to Present")
        self.assertEqual((result.reference_date, result.overall_experience.dated_months), ("2024-06-15", 28))

    def test_year_only_evidence_is_qualified(self):
        overall = self.assess("Engineer: 2020\u20132023").overall_experience
        self.assertEqual((overall.status, overall.dated_months, overall.possible_upper_bound_months), ("uncertain", None, 48))
        self.assertEqual(overall.observations[0].precision, "year")

    def test_reversed_invalid_and_future_intervals_are_unresolved(self):
        for dates in ("Dec 2023 to Jan 2021", "2022-13 to 2023-12", "Jul 2024 to Present", "2021-04 to 2025-04"):
            with self.subTest(dates=dates):
                overall = self.assess(f"Engineer: {dates}").overall_experience
                self.assertEqual((overall.status, overall.dated_months), ("uncertain", None))

    def test_missing_and_ambiguous_dates_remain_unknown(self):
        missing = self.assess("Engineer at Synthetic Labs").overall_experience
        ambiguous = self.assess("Engineer since 2022 or earlier").overall_experience
        self.assertEqual((missing.status, missing.dated_months), ("not_found", None))
        self.assertEqual((ambiguous.status, ambiguous.dated_months), ("uncertain", None))

    def test_explicit_skill_duration_is_independent_of_overall(self):
        result = self.assess("Five years overall experience and two years with Python.", "3+ years of Python experience")
        self.assertEqual(result.overall_experience.reported_months, 60)
        item = next(row for row in result.requirements if row.requirement_id == "skill_experience:python")
        self.assertEqual((item.requirement_id, item.status, item.duration.reported_months), ("skill_experience:python", "supported", 24))
        self.assertEqual(item.duration.observations[0].source.section, "experience")

    def test_role_association_has_two_sources_and_a_bound(self):
        item = self.skill("Engineer: Jan 2020 to Dec 2022\n- Built interfaces with React.", "React")
        self.assertEqual((item.status, item.duration.status, item.duration.dated_months), ("supported", "uncertain", None))
        self.assertEqual(item.duration.possible_upper_bound_months, 36)
        observation = item.duration.observations[0]
        self.assertEqual(observation.category, "role_associated")
        self.assertIn("Jan 2020", observation.source.excerpt)
        self.assertIn("React", observation.skill_source.excerpt)

    def test_role_associations_union_overlap_and_ignore_unrelated_blocks(self):
        item = self.skill("Engineer: Jan 2020 to Dec 2022\n- Built APIs with Node.js.\n"
                          "Lead: Jan 2021 to Dec 2023\n- Deployed services using Node.js.\n"
                          "Engineer: Jan 2010 to Dec 2018\n\nBuilt other apps with Node.js.", "Node.js")
        self.assertEqual(item.duration.possible_upper_bound_months, 48)
        self.assertEqual(len(item.duration.observations), 2)

    def test_skill_presence_does_not_establish_duration_or_use_overall_metadata(self):
        result = self.assess("Five years of professional experience. Built tools with Python.")
        self.assertEqual(result.overall_experience.reported_months, 60)
        self.assertEqual(result.requirements[0].skill_status, "supported")
        self.assertEqual(result.requirements[0].duration.status, "not_found")

    def test_duplicate_dated_role_evidence_is_not_repeated(self):
        first = chunk("Engineer: Jan 2020 to Dec 2022\nBuilt tools with Python.")
        second = chunk("Experience\nEngineer: Jan 2020 to Dec 2022\nBuilt tools with Python.", ordinal=2)
        result = self.assess(chunks=[first, second])
        self.assertEqual(result.overall_experience.dated_months, 36)
        self.assertEqual(len(result.overall_experience.observations), 1)
        self.assertEqual(len(result.requirements[0].duration.observations), 1)

    def test_conflicting_attributed_claims_are_retained(self):
        item = self.skill("Python: 18 months. Two years with Python.")
        self.assertEqual((item.duration.status, item.duration.reported_months), ("uncertain", None))
        self.assertEqual({row.months for row in item.duration.observations}, {18, 24})

    def test_shared_skill_duration_is_not_assigned_to_each_skill(self):
        result = self.assess("Five years overall experience and two years with Python and AWS.", "Python and AWS")
        self.assertEqual(result.overall_experience.reported_months, 60)
        self.assertEqual({row.duration.status for row in result.requirements}, {"not_found"})

    def test_approximate_and_bounded_claims_are_qualified(self):
        for text, precision in (("About 5 years professional experience.", "approximate"),
                                ("At least 5 years professional experience.", "minimum"),
                                ("No more than 5 years professional experience.", "maximum")):
            overall = self.assess(text).overall_experience
            self.assertEqual((overall.status, overall.reported_months), ("uncertain", None))
            self.assertEqual((overall.observations[0].precision, overall.observations[0].months), (precision, 60))

    def test_missing_retrieved_evidence_is_distinct_from_negation(self):
        self.assertEqual(self.skill("Built AWS services.").status, "not_found")
        self.assertEqual(self.skill("Never used Python.").status, "contradicted")
        self.assertEqual(self.assess(chunks=[]).overall_experience.reported_months, None)

    def test_matching_and_agent_share_evidence_and_authoritative_score(self):
        jd = "AWS required"
        chunks = [chunk("No commercial experience with AWS.", relevance=0.9),
                  chunk("Deployed applications with AWS.", name="Synthetic Two", ordinal=2, relevance=0.6)]
        agent = matching_agent.MatchingAgent()
        with patch.object(job_matcher, "_load_vector_store"), patch.object(job_matcher, "_retrieve_chunks", return_value=chunks):
            result = job_matcher.match_job_description(jd)
            shortlist = agent.invoke(jd, agent.initial_state())["candidate_shortlist"]
        top, second = result["top_matches"]
        self.assertAlmostEqual(top["match_score"], 59 / 0.65)
        self.assertAlmostEqual(second["match_score"], 13.5 / 0.65)
        self.assertEqual([top["candidate_name"], second["candidate_name"]], ["Synthetic Two", "Synthetic One"])
        self.assertEqual(top["matched_skills"], ["AWS"])
        self.assertTrue(top["eligible"])
        self.assertEqual(second["candidate_evidence"]["requirements"][0]["status"], "contradicted")
        self.assertFalse(second["eligible"])
        self.assertEqual(shortlist[0]["candidate_evidence"], top["candidate_evidence"])
        self.assertEqual(shortlist[0]["score_assessment"], top["score_assessment"])
        json.dumps(shortlist)

    def test_matcher_rejects_over_limit_input_before_retrieval(self):
        with patch.object(job_matcher, "_load_vector_store") as store:
            result = job_matcher.match_job_description("x" * (DEFAULT_LIMITS.max_interactive_query_chars + 1))
        self.assertFalse(result["success"])
        store.assert_not_called()
