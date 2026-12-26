import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app_builder import (build_app, evaluate, generate_html, parse_prompt,
                         validate_html)


class TestParsing(unittest.TestCase):
    def test_expense_template_and_features(self):
        s = parse_prompt("Build an expense tracker with search and export")
        self.assertEqual(s["status"], "ok")
        self.assertEqual(s["template"], "expense")
        self.assertIn("export", s["features"])
        self.assertIn("crud", s["features"])

    def test_specific_template_beats_generic_tracker(self):
        s = parse_prompt("I need a purple habit tracker with stats")
        self.assertEqual(s["template"], "habit")
        self.assertEqual(s["theme"], "purple")

    def test_short_specific_prompt_not_vague(self):
        s = parse_prompt("Notes journal with sort")
        self.assertEqual(s["status"], "ok")
        self.assertEqual(s["template"], "notes")

    def test_vague_prompt_asks_clarification(self):
        s = parse_prompt("Make an app")
        self.assertEqual(s["status"], "needs_clarification")
        self.assertTrue(s["questions"])

    def test_login_refused(self):
        s = parse_prompt("Expense tracker with user login")
        self.assertEqual(s["status"], "unsupported")
        self.assertIn("accounts / login", s["unsupported"])

    def test_payments_refused(self):
        s = parse_prompt("Shop app that accepts payment by card")
        self.assertEqual(s["status"], "unsupported")

    def test_sync_refused(self):
        s = parse_prompt("Inventory app with cloud sync across devices")
        self.assertEqual(s["status"], "unsupported")

    def test_feature_opt_out(self):
        s = parse_prompt("Inventory manager, no export")
        self.assertNotIn("export", s["features"])

    def test_dark_mode_feature_and_theme(self):
        s = parse_prompt("Expense tracker, orange, with dark mode")
        self.assertEqual(s["theme"], "orange")
        self.assertIn("dark_mode", s["features"])

    def test_custom_fields_with_types(self):
        s = parse_prompt(
            "Build a tracker with fields name, email, age, visit date, "
            "notes")
        types = {f["name"]: f["type"] for f in s["fields"]}
        self.assertEqual(types["email"], "email")
        self.assertEqual(types["age"], "number")
        self.assertEqual(types["visit_date"], "date")
        self.assertEqual(types["notes"], "textarea")

    def test_quoted_title(self):
        s = parse_prompt('Build a habit tracker called "Morning Wins"')
        self.assertEqual(s["title"], "Morning Wins")


class TestGeneration(unittest.TestCase):
    def test_generated_html_validates(self):
        schema, page = build_app(
            "Build a purple expense tracker with search, filter, stats "
            "and export to CSV")
        checks = validate_html(page, schema)
        self.assertTrue(all(checks.values()), checks)

    def test_no_innerhtml_anywhere(self):
        _, page = build_app("Create a notes app with search")
        self.assertNotIn("innerHTML", page)
        self.assertIn("textContent", page)

    def test_hostile_title_escaped(self):
        schema = parse_prompt(
            'Build an expense tracker called "<script>alert(1)</script>"')
        page = generate_html(schema)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;", page)

    def test_labels_match_fields(self):
        schema, page = build_app("Inventory manager for shop stock")
        for field in schema["fields"]:
            self.assertIn(f'<label for="field-{field["name"]}">', page)

    def test_no_external_resources(self):
        _, page = build_app("Habit tracker with stats")
        self.assertNotIn('src="http', page)
        self.assertNotIn('href="http', page)

    def test_refusal_generates_nothing(self):
        schema, page = build_app("Task app with user login and payments")
        self.assertEqual(schema["status"], "unsupported")
        self.assertIsNone(page)
        with self.assertRaises(ValueError):
            generate_html(schema)

    def test_localstorage_key_from_title(self):
        schema, page = build_app('Build a habit tracker called "Wins"')
        self.assertEqual(schema["storage_key"], "zero-code-wins")
        self.assertIn("localStorage", page)


class TestEvaluation(unittest.TestCase):
    def test_evaluation_shape(self):
        metrics, examples, samples = evaluate()
        self.assertEqual(metrics["labelled_prompts"], 20)
        self.assertEqual(metrics["unsupported_refusal"], "5/5")
        self.assertEqual(metrics["vague_clarification"], "3/3")
        self.assertTrue(metrics["sample_html_all_pass"])
        self.assertTrue(all(metrics["security_checks"].values()))
        self.assertEqual(len(samples), 3)
        json.dumps(metrics)
        json.dumps(examples)


if __name__ == "__main__":
    unittest.main()
