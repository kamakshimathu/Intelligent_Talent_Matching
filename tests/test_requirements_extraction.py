import json
import unittest
from unittest.mock import patch

import job_matcher
import matching_agent
from requirements_model import (
    Requirement,
    Requirements,
    parse_requirements,
    refine_requirements,
)
from resource_limits import DEFAULT_LIMITS
from skill_mentions import skill_mentions


class SkillSpanTests(unittest.TestCase):
    def test_distinct_and_overlapping_technologies(self):
        cases = (
            ("Node.js required", ("Node.js",)),
            ("Node JS required", ("Node.js",)),
            ("Node.js and JavaScript", ("Node.js", "JavaScript")),
            ("JavaScript required", ("JavaScript",)),
            ("Java and JavaScript", ("Java", "JavaScript")),
            ("TypeScript and JavaScript", ("TypeScript", "JavaScript")),
            ("React Native required", ("React Native",)),
            ("react-native required", ("React Native",)),
            ("React and React Native", ("React", "React Native")),
            ("C, C++ and C# are required", ("C", "C++", "C#")),
            ("ASP.NET required", ("ASP.NET",)),
            (".NET and ASP.NET", (".NET", "ASP.NET")),
            ("SQL and PostgreSQL", ("SQL", "PostgreSQL")),
            ("AWS, Azure and GCP", ("AWS", "Azure", "GCP")),
            ("Docker and Kubernetes", ("Docker", "Kubernetes")),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(tuple(item.skill for item in skill_mentions(text)), expected)
                self.assertCountEqual(parse_requirements(text).mandatory_skills, expected)

    def test_case_aliases_spans_and_deduplication(self):
        text = "  NODE.js, nodejs, PoStGrEs, PostgreSQL and REACT   NATIVE required."
        extracted = parse_requirements(text)
        expected = {"NODE.js": "Node.js", "nodejs": "Node.js", "PoStGrEs": "PostgreSQL",
                    "PostgreSQL": "PostgreSQL", "REACT   NATIVE": "React Native"}
        observed = {}
        for item in extracted.items:
            start, end = item.span
            observed[text[start:end]] = item.skill
            self.assertEqual(item.source, "job_description")
            self.assertIn(text[start:end], item.original_text)
        self.assertEqual(observed, expected)
        self.assertCountEqual(extracted.mandatory_skills, ["Node.js", "React Native", "PostgreSQL"])
        self.assertEqual(extracted.original_text, text)

    def test_punctuation_and_negative_substring_cases(self):
        for text in ("index.js and maybe styles.ts", "JavaBeans, Reactivity, and KubernetesAdapter",
                     "C:\\temp and company.net", "Experience with collaborative work"):
            with self.subTest(text=text):
                self.assertEqual(parse_requirements(text).items, ())
        model = parse_requirements("(C#); CI/CD required; [React.js]")
        self.assertCountEqual(model.mandatory_skills, ["React", "C#", "CI/CD"])

    def test_unqualified_ordinary_word_alias_remains_a_known_limit(self):
        self.assertEqual(parse_requirements("Go through the overview").skills, ["Go"])


class QualifierAndRelationshipTests(unittest.TestCase):
    def test_prefix_suffix_and_mixed_qualifiers(self):
        cases = (
            ("Required: Python, SQL and PostgreSQL", {"Python", "SQL", "PostgreSQL"}, set()),
            ("React and TypeScript are required", {"React", "TypeScript"}, set()),
            ("Preferred: AWS and Docker", set(), {"AWS", "Docker"}),
            ("AWS and Docker are preferred", set(), {"AWS", "Docker"}),
            ("React required; AWS optional", {"React"}, {"AWS"}),
            ("React required, AWS and Docker preferred", {"React"}, {"AWS", "Docker"}),
            ("React and TypeScript required, AWS and Docker preferred", {"React", "TypeScript"}, {"AWS", "Docker"}),
            ("Kubernetes would be a bonus. Python is a must-have.", {"Python"}, {"Kubernetes"}),
            ("Optional skills:\nDocker, K8S\nRequired skills:\nPython", {"Python"}, {"Docker", "Kubernetes"}),
            ("React required. Experience in AWS and Docker is nice-to-have.", {"React"}, {"AWS", "Docker"}),
        )
        for text, required, optional in cases:
            with self.subTest(text=text):
                model = parse_requirements(text)
                self.assertEqual(set(model.mandatory_skills), required)
                self.assertEqual(set(model.optional_skills), optional)
                self.assertEqual(model.clarification_items, ())

    def test_mixed_cues_leave_indeterminate_scope_for_clarification(self):
        model = parse_requirements("Required: React, Angular, Docker preferred")
        self.assertEqual(model.mandatory_skills, ["React"])
        self.assertEqual(model.optional_skills, ["Docker"])
        self.assertEqual(model.clarification_labels(), ["Angular"])

    def test_negation_is_separate_from_preference_and_exclusion(self):
        cases = (
            ("AWS experience is not required", ["AWS"], [], []),
            ("No Kubernetes experience is necessary", ["Kubernetes"], [], []),
            ("Docker is optional, not mandatory", [], ["Docker"], []),
            ("Exclude candidates with Azure", [], [], ["Azure"]),
            ("Candidates without Python", [], [], ["Python"]),
            ("React mandatory. React not required.", [], [], ["React"]),
        )
        for text, not_required, optional, clarification in cases:
            with self.subTest(text=text):
                model = parse_requirements(text)
                self.assertEqual(model.not_required_skills, not_required)
                self.assertEqual(model.optional_skills, optional)
                self.assertEqual(model.clarification_labels(), clarification)
                self.assertEqual(model.mandatory_skills, [])

    def test_conflicting_priority_survives_alias_normalization(self):
        model = parse_requirements("Postgres preferred, PostgreSQL mandatory")
        self.assertEqual(model.conflicts, ("skill:postgresql",))
        self.assertEqual(model.skills, [])
        self.assertEqual([item.priority for item in model.items], ["optional", "mandatory"])

    def test_alternatives_preserve_groups_without_making_members_mandatory(self):
        cases = (
            ("React or Angular", ("react", "angular")),
            ("Either AWS or Azure is required", ("aws", "azure")),
            ("AWS and/or Azure", ("aws", "azure")),
            ("AWS, Azure or GCP", ("aws", "azure", "gcp")),
        )
        for text, group in cases:
            with self.subTest(text=text):
                model = parse_requirements(text)
                self.assertEqual(model.skills, [])
                self.assertEqual(len(model.clarification_items), len(group))
                self.assertTrue(all(item.alternatives == group for item in model.clarification_items))
                self.assertTrue(all(item.original_text == text for item in model.clarification_items))

    def test_unknown_alternative_and_independent_requirement_keep_their_scope(self):
        text = "Python is required, React or a similar framework"
        model = parse_requirements(text)
        self.assertEqual(model.mandatory_skills, ["Python"])
        item, = model.clarification_items
        self.assertEqual(item.skill, "React")
        self.assertEqual(item.alternatives, ())
        self.assertEqual(item.original_text, "React or a similar framework")
        mixed = parse_requirements("Either AWS or Azure or another cloud platform")
        self.assertCountEqual(mixed.clarification_labels(), ["AWS", "Azure"])
        self.assertTrue(all(not item.alternatives and "another cloud platform" in item.original_text
                            for item in mixed.clarification_items))

    def test_two_explicit_either_groups_do_not_merge(self):
        model = parse_requirements("Either AWS or Azure, either Docker or Kubernetes")
        self.assertEqual(
            {item.skill: item.alternatives for item in model.clarification_items},
            {"AWS": ("aws", "azure"), "Azure": ("aws", "azure"),
             "Docker": ("docker", "kubernetes"), "Kubernetes": ("docker", "kubernetes")},
        )


class DurationAndIntegrationTests(unittest.TestCase):
    def test_overall_and_skill_duration_patterns(self):
        cases = (
            ("At least 5 years of professional experience", 60, {}),
            ("3+ years of Python", None, {"Python": 36}),
            ("5 years overall, including 2 years of React", 60, {"React": 24}),
            ("3 years of React and 2 years of Node.js", None, {"React": 36, "Node.js": 24}),
            ("At least 18 months of TypeScript experience", None, {"TypeScript": 18}),
            ("3 years of Python and SQL", None, {"Python": 36, "SQL": 36}),
            ("React and TypeScript: 2 years", None, {"React": 24, "TypeScript": 24}),
            ("React: 18 months, SQL: 2 years", None, {"React": 18, "SQL": 24}),
            ("At least 18 months of overall experience", 18, {}),
        )
        for text, overall, specific in cases:
            with self.subTest(text=text):
                model = parse_requirements(text)
                item = model.overall_minimum
                self.assertEqual(item.minimum_months if item else None, overall)
                self.assertEqual({item.skill: item.minimum_months for item in model.skill_experience}, specific)

    def test_conflicting_durations_normalize_units_and_preserve_distinct_thresholds(self):
        equivalent = parse_requirements("1 year of Python. 12 months of Python.")
        self.assertEqual(len(equivalent.skill_experience), 1)
        self.assertEqual(equivalent.skill_experience[0].minimum_years, 1)
        conflicting = parse_requirements("1 year of Python. 18 months of Python.")
        self.assertEqual(conflicting.skill_experience, ())
        self.assertEqual(conflicting.conflicts, ("skill_experience:python",))

    def test_ambiguous_duration_is_preserved_without_guessing_scope(self):
        text = "Experience with Python and SQL, 3 years preferred"
        model = parse_requirements(text)
        item, = model.clarification_items
        self.assertIsNone(item.skill)
        self.assertEqual(item.minimum_months, 36)
        self.assertEqual(text[slice(*item.span)], "3 years")
        self.assertIsNone(model.minimum_overall_years)
        self.assertEqual(model.skill_experience, ())
        equivalent = parse_requirements("At least 5 years of experience or equivalent work.")
        self.assertIsNone(equivalent.minimum_overall_years)
        self.assertEqual(equivalent.clarification_items[0].minimum_months, 60)
        self.assertIn("or equivalent work", equivalent.clarification_items[0].original_text)
        for text in ("3 to 5 years of experience", "3–5 years of experience"):
            self.assertIsNone(parse_requirements(text).minimum_overall_years)

    def test_refinement_spans_and_schema_round_trip(self):
        original = parse_requirements("Find candidates with 3+ years of React experience")
        feedback = "Make Node.js optional with 18 months of Node.js experience"
        updated = refine_requirements(original, feedback)
        node_items = [item for item in updated.items if item.skill == "Node.js"]
        self.assertTrue(node_items)
        for item in node_items:
            self.assertEqual(item.source, "refinement")
            self.assertIn(feedback[slice(*item.span)], item.original_text)
        node_experience = next(item for item in node_items if item.kind == "skill_experience")
        self.assertEqual(node_experience.duration_text, "18+ months")
        self.assertEqual(Requirements.from_payload(json.loads(json.dumps(updated.to_payload()))), updated)

    def test_legacy_payload_can_be_loaded_without_span_or_relationship_fields(self):
        payload = Requirements(items=(Requirement(
            "skill_experience", "mandatory", "2 years of SQL", skill="SQL", minimum_years=2,
        ),)).to_payload()
        payload["schema_version"] = 1
        for item in payload["items"]:
            for key in ("span", "minimum_months", "alternatives"):
                del item[key]
        decoded, = Requirements.from_payload(payload).skill_experience
        self.assertEqual(decoded.minimum_months, 24)
        self.assertIsNone(decoded.span)

    def test_agent_and_matcher_share_extraction_and_optional_alternative(self):
        text = "Find candidates with Node.js required. Either AWS or Azure is preferred."
        candidates = [{
            "text": "Maintained a Node.js service.",
            "metadata": {"candidate_name": "Synthetic Engineer", "resume_path": "safe.txt", "section": "experience"},
            "relevance": 0.9,
        }]
        with (
            patch.object(job_matcher, "_load_vector_store"),
            patch.object(job_matcher, "_retrieve_chunks", return_value=candidates),
            patch.object(matching_agent, "match_job_description", wraps=job_matcher.match_job_description) as call,
        ):
            direct = job_matcher.match_job_description(text)
            agent = matching_agent.MatchingAgent().invoke(text)
        model = Requirements.from_payload(agent["requirements"])
        self.assertEqual(model, call.call_args.kwargs["requirements"])
        self.assertEqual(model, parse_requirements(text))
        self.assertEqual(direct["requirements_for_clarification"], [])
        optional, = direct["top_matches"][0]["score_assessment"]["optional"]
        self.assertEqual((optional["criterion"]["kind"], optional["status"]), ("alternative", "not_found"))
        self.assertEqual(direct["top_matches"][0]["passed_requirements"], ["Skill: Node.js"])
        self.assertTrue(agent["candidate_shortlist"][0]["eligible"])

    def test_month_threshold_compares_source_linked_claims(self):
        rows = [
            {"text": f"Built tools with Python. {years} years overall experience.", "metadata": {
                "candidate_name": f"Synthetic {years}", "resume_path": f"{years}.txt",
                "section": "experience", "experience_years": 12,
            }, "relevance": 1.0} for years in (1, 2)
        ]
        with patch.object(job_matcher, "_load_vector_store"), patch.object(job_matcher, "_retrieve_chunks", return_value=rows):
            matches = job_matcher.match_job_description("18 months overall. Python required.")["top_matches"]
        self.assertEqual([(row["experience_years"], row["eligible"]) for row in matches], [(2, True), (1, False)])
        self.assertIn("18+ months", matches[1]["failed_requirements"][0])

    def test_oversized_input_rejected_before_index_access(self):
        text = "React " * DEFAULT_LIMITS.max_interactive_query_chars
        with patch.object(job_matcher, "_load_vector_store") as open_index:
            result = job_matcher.match_job_description(text)
            response = matching_agent.MatchingAgent().invoke(text)
        self.assertEqual(result["error"]["code"], "resource_limit_exceeded")
        self.assertTrue(response["error"])
        open_index.assert_not_called()


if __name__ == "__main__":
    unittest.main()
