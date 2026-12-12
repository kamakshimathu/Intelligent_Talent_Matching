import json
import unittest

from scoring_policy import build_scoring_plan
from scripts.review_m3g_history import SCENARIOS, project


class HistoricalProjectionTests(unittest.TestCase):
    def test_scoped_floors_and_unmodeled_capabilities_are_withheld(self):
        for scenario in json.loads(SCENARIOS.read_bytes())["scenarios"]:
            with self.subTest(scenario=scenario["id"]):
                requirements = project(scenario)
                duration, = (item for item in requirements.items if item.minimum_months is not None)
                self.assertEqual(duration.kind, "skill_experience")
                self.assertEqual(duration.minimum_months, scenario["duration"]["minimum_months"])
                self.assertEqual(duration.original_text, scenario["duration"]["activity"])
                plan = build_scoring_plan(requirements)
                self.assertEqual({item.identifier for item in plan.criteria},
                                 {f"skill:{skill.casefold()}" for skill in scenario["supported_mandatory_skills"]})
                self.assertEqual({item.identifier for item in plan.unresolved_requirements},
                                 {duration.identifier, *(f"skill:{name.casefold()}" for name in scenario["unmodeled_mandatory_capabilities"])})
