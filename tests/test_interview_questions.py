import json
import unittest
from hashlib import sha256
from unittest.mock import patch

from job_matcher import match_job_description
from matching_agent import MatchingAgent, generate_interview_questions
from requirements_model import Requirement, Requirements, parse_requirements


def hit(name, text, *, source=None, section="experience", relevance=0.7):
    filename = source or name + ".txt"
    return {"text": text, "relevance": relevance, "metadata": {
        "section": section, "resume_path": filename, "candidate_name": name,
        "document_id": sha256(filename.encode()).hexdigest(), "chunk_id": sha256(text.encode()).hexdigest(),
    }}


def skill(name, priority="mandatory"):
    return Requirement("skill", priority, name, skill=name)


class InterviewQuestionsTests(unittest.TestCase):
    def setUp(self):
        self.agent = MatchingAgent()

    def search(self, requirements, *hits):
        if isinstance(requirements, str):
            requirements = parse_requirements(requirements)
        with patch("job_matcher._load_vector_store"), patch("job_matcher._retrieve_chunks", return_value=hits):
            result = match_job_description("Synthetic engineering role", requirements=requirements)
        return {**self.agent.initial_state(), "candidate_ranking": result["ranking"],
                "candidate_shortlist": result["top_matches"], "requirements": requirements.to_payload()}

    def ask(self, query, state):
        with patch("matching_agent.match_job_description") as matcher:
            result = self.agent.invoke(query, state)
        matcher.assert_not_called()
        self.assertEqual(result["current_intent"], "INTERVIEW_QUESTIONS")
        self.assertEqual(result["candidate_ranking"], state["candidate_ranking"])
        self.assertEqual(result["requirements"], state["requirements"])
        return result

    def test_named_topic_honors_written_and_numeric_counts_without_unrelated_questions(self):
        john = hit("John Doe", "Built Python services. Deployed AWS resources.")
        state = self.search("Python and AWS required.", john)
        written = self.ask("Generate five interview questions for John Doe focusing on Python.", state)
        numeric = self.ask("Generate 5 interview questions for John Doe focusing on Python.", state)
        plan = written["interview_plan"]
        self.assertEqual(plan, numeric["interview_plan"])
        self.assertEqual(plan["topics"], ["Python"])
        self.assertEqual((plan["requested_count"], plan["actual_count"]), (5, 5))
        self.assertEqual(plan["covered_mandatory"], ["skill:python"])
        self.assertEqual(plan["uncovered_mandatory"], ["skill:aws"])
        self.assertTrue(all("Python" in question and "AWS" not in question for question in written["interview_questions"]))
        self.assertIn("what did you personally implement", written["interview_questions"][0])
        self.assertIn(john["metadata"]["chunk_id"], written["report"])

    def test_numbered_candidate_multiple_topics_and_general_questions(self):
        state = self.search("AWS required.", hit("Alex", "Deployed AWS resources.", relevance=0.9),
                            hit("Emma", "Designed internal tools.", relevance=0.6))
        result = self.ask("Give me three technical questions for candidate 2 about AWS and Docker.", state)
        plan = result["interview_plan"]
        self.assertEqual(plan["displayed_rank"], 2)
        self.assertIn("for Emma", result["report"])
        self.assertEqual(plan["topics"], ["AWS", "Docker"])
        self.assertEqual(plan["actual_count"], 3)
        aws, docker, _ = plan["questions"]
        self.assertIn("if any", aws["text"])
        self.assertEqual(aws["criterion_id"], "skill:aws")
        self.assertEqual((docker["topic"], docker["kind"], docker["sources"]), ("Docker", "general", []))
        self.assertIn("hypothetical", docker["text"])

    def test_unsupported_and_mixed_topic_restrictions_are_reported(self):
        state = self.search("Python and AWS required.", hit("Emma", "Built Python services."))
        unknown = self.ask("Ask Emma about her religion.", state)
        plan = unknown["interview_plan"]
        self.assertEqual(plan["actual_count"], 0)
        self.assertEqual(set(plan["uncovered_mandatory"]), {"skill:aws", "skill:python"})
        self.assertIn("unsupported or ambiguous", unknown["report"])
        mixed = self.ask("Generate two interview questions for Emma about AWS and unknown topic.", state)
        self.assertEqual(mixed["interview_plan"]["topics"], ["AWS"])
        self.assertIn("unsupported or ambiguous", mixed["report"])
        self.assertTrue(all("AWS" in question for question in mixed["interview_questions"]))

    def test_mandatory_priority_and_coverage_beyond_three_supported_skills(self):
        requirements = Requirements(items=tuple(skill(name) for name in ("Java", "Python", "AWS", "Docker", "Redis"))
                                    + (skill("Terraform", "optional"),))
        state = self.search(requirements, hit("Emma", "Built Java services. Built Python tools. Deployed AWS resources. Used Docker."))
        limited = self.ask("Generate two interview questions for Emma.", state)["interview_plan"]
        self.assertEqual(limited["covered_mandatory"], ["skill:redis", "skill:java"])
        self.assertEqual(set(limited["uncovered_mandatory"]), {"skill:python", "skill:aws", "skill:docker"})
        complete = self.ask("Generate 7 interview questions for Emma.", state)["interview_plan"]
        self.assertEqual((complete["requested_count"], complete["actual_count"]), (7, 6))
        self.assertEqual(len(complete["covered_mandatory"]), 5)
        self.assertFalse(complete["uncovered_mandatory"])
        self.assertEqual(complete["questions"][-1]["criterion_id"], "skill:terraform")
        self.assertEqual(len({item["text"] for item in complete["questions"]}), 6)

    def test_conflicting_and_contradicted_evidence_have_distinct_prompts(self):
        state = self.search("Python, AWS, and PostgreSQL required.",
                            hit("Emma", "Built Python services. Never used Python. Never used AWS."))
        result = self.ask("Generate interview questions for Emma.", state)
        prompts = {item["criterion_id"]: item for item in result["interview_plan"]["questions"]}
        self.assertIn("observations about Python differ", prompts["skill:python"]["text"])
        self.assertEqual(len(prompts["skill:python"]["sources"]), 2)
        self.assertIn("records a limitation concerning AWS", prompts["skill:aws"]["text"])
        self.assertIn("if any", prompts["skill:postgresql"]["text"])
        postgres = self.ask("Ask Emma about her PostgreSQL experience.", state)
        self.assertEqual(postgres["interview_plan"]["topics"], ["PostgreSQL"])
        self.assertTrue(all("PostgreSQL" in question for question in postgres["interview_questions"]))

    def test_unknown_and_below_threshold_durations_keep_the_exact_scope(self):
        requirements = Requirements(items=(
            Requirement("overall_experience", "mandatory", "5 years overall", minimum_months=60),
            Requirement("skill_experience", "mandatory", "4 years of AWS", skill="AWS", minimum_months=48),
        ))
        state = self.search(requirements, hit("Emma", "2 years of overall experience. Deployed AWS resources."))
        result = self.ask("Generate interview questions for Emma.", state)
        text = "\n".join(result["interview_questions"])
        self.assertIn("24 months for overall professional work against a 60-month requirement", text)
        self.assertIn("duration, if any, can you attribute directly to AWS", text)
        self.assertEqual(result["interview_plan"]["actual_count"], 2)

    def test_production_activity_and_unassessable_capability_prompts(self):
        activity = "taking machine learning models to production"
        requirements = Requirements(items=(
            Requirement("activity_experience", "mandatory", activity, subject=activity, minimum_months=48),
            Requirement("capability", "mandatory", "incident leadership", subject="incident leadership"),
        ))
        state = self.search(requirements, hit("Emma", "Deployed machine learning models to production."))
        general = self.ask("Generate two interview questions for Emma.", state)
        self.assertIn("job-related technical example involving incident leadership", general["interview_questions"][0])
        self.assertIn(f"duration, if any, can you attribute directly to {activity}", general["interview_questions"][1])
        focused = self.ask("Generate questions about the candidate's production ML experience.", state)["interview_plan"]
        self.assertEqual(focused["topics"], [activity])
        self.assertEqual(focused["covered_mandatory"], [f"activity_experience:{activity}"])
        self.assertEqual(focused["uncovered_mandatory"], ["capability:incident leadership"])

    def test_alternative_is_one_criterion_and_focused_branch_uses_its_own_status(self):
        state = self.search("Python or Java required.", hit("Emma", "Built Java services."))
        whole = self.ask("Generate interview questions for Emma.", state)["interview_plan"]
        self.assertEqual(whole["actual_count"], 1)
        self.assertEqual(whole["covered_mandatory"], ["alternative:skill:java|skill:python"])
        focused = self.ask("Generate one interview question for Emma about Python.", state)["interview_plan"]
        self.assertEqual(focused["covered_mandatory"], whole["covered_mandatory"])
        self.assertIn("if any", focused["questions"][0]["text"])
        self.assertNotIn("Java", focused["questions"][0]["text"])
        self.assertFalse(focused["questions"][0]["sources"])
        multi = self.search("Python or Java required. Docker required.", hit("Emma", "Built Java services. Used Docker."))
        plan = self.ask("Generate two interview questions for Emma about Python, Java and Docker.", multi)["interview_plan"]
        self.assertEqual(set(plan["covered_mandatory"]), {"alternative:skill:java|skill:python", "skill:docker"})
        self.assertIn("Requested topics without a question: Java.", plan["limitations"])

    def test_source_privacy_state_immutability_and_execution_parity(self):
        state = self.search("Python required.", hit("Emma", "Built Python services for sample@example.com.",
                                                  source=r"C:\Users\sample\private\emma.txt"))
        original = json.dumps(state)
        query = "Generate two interview questions for Emma focusing on Python."
        graph = self.ask(query, state)
        self.agent.graph = None
        self.assertEqual(graph, self.ask(query, state))
        self.assertEqual(json.dumps(state), original)
        disclosed = json.dumps(graph["interview_plan"]) + graph["report"]
        self.assertIn("emma.txt", disclosed)
        self.assertNotIn("sample@example.com", disclosed)
        self.assertNotIn("private", disclosed)
        self.assertIn("Python", generate_interview_questions("Emma", state)[0])
