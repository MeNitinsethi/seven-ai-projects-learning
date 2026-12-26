"""Tests for Project 1: Writing Style Assistant."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from writing_style_assistant import (  # noqa: E402
    AUTHORS,
    evaluate,
    identify_author,
    learn_profile,
    rewrite_in_style,
    score_draft,
    suggest_edits,
)


class TestProfileLearning(unittest.TestCase):
    def test_profile_captures_surface_habits(self):
        profile = learn_profile("casual", AUTHORS["casual_creator"]["train"])
        self.assertGreater(profile.contraction_rate, 1.5)
        self.assertEqual(profile.tone_label, "casual / conversational")
        self.assertGreater(profile.second_person_rate, 1.0)

    def test_formal_profile_has_no_contractions(self):
        profile = learn_profile("formal", AUTHORS["formal_analyst"]["train"])
        self.assertLess(profile.contraction_rate, 0.5)
        self.assertEqual(profile.tone_label, "formal / analytical")
        self.assertGreater(profile.punctuation_per_100[";"], 0.5)

    def test_too_short_samples_rejected(self):
        with self.assertRaises(ValueError):
            learn_profile("tiny", ["Hello world."])
        with self.assertRaises(ValueError):
            learn_profile("empty", [])


class TestScoringAndIdentification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = {name: learn_profile(name, data["train"])
                        for name, data in AUTHORS.items()}

    def test_own_style_scores_higher_than_other_style(self):
        text = AUTHORS["warm_teacher"]["held_out"][0]
        own = score_draft(self.profiles["warm_teacher"], text)["score"]
        other = score_draft(self.profiles["terse_engineer"], text)["score"]
        self.assertGreater(own, other)

    def test_identification_picks_closest_profile(self):
        result = identify_author(
            list(self.profiles.values()),
            "Build failed again. Cause unknown. Check logs first. "
            "Fix, test, deploy. Monitor for one hour.")
        self.assertEqual(result["best_match"], "terse_engineer")
        self.assertEqual(len(result["all_scores"]), 4)

    def test_score_breakdown_is_complete_and_bounded(self):
        result = score_draft(self.profiles["formal_analyst"],
                             AUTHORS["formal_analyst"]["held_out"][0])
        self.assertGreaterEqual(result["score"], 0)
        self.assertLessEqual(result["score"], 100)
        self.assertEqual(len(result["components"]), 8)
        for value in result["components"].values():
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 1)


class TestSuggestionsAndRewrite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = {name: learn_profile(name, data["train"])
                        for name, data in AUTHORS.items()}

    def test_mismatched_draft_gets_concrete_suggestions(self):
        suggestions = suggest_edits(
            self.profiles["formal_analyst"],
            "Hey guys, it's honestly pretty awesome! You don't need to "
            "worry, we're gonna fix the stuff really fast!")
        categories = [s["category"] for s in suggestions]
        self.assertIn("contractions", categories)
        for s in suggestions:
            self.assertTrue(s["advice"])
            self.assertTrue(s["evidence"])

    def test_rewrite_expands_contractions_for_formal_profile(self):
        result = rewrite_in_style(
            self.profiles["formal_analyst"],
            "The results don't support the claim, and it's clear that "
            "we're not ready. The team can't proceed yet!")
        self.assertIn("do not", result["rewritten"])
        self.assertIn("it is", result["rewritten"])
        self.assertNotIn("!", result["rewritten"])
        self.assertTrue(result["changes"])

    def test_rewrite_contracts_for_casual_profile(self):
        result = rewrite_in_style(
            self.profiles["casual_creator"],
            "You do not need fancy tools. It is fine to start small, "
            "and we are going to learn as we go.")
        self.assertIn("don't", result["rewritten"].lower())
        self.assertIn("it's", result["rewritten"].lower())

    def test_rewrite_splits_overlong_sentence_for_terse_profile(self):
        result = rewrite_in_style(
            self.profiles["terse_engineer"],
            "The deployment finished after several careful checks across "
            "the whole system and the team kept monitoring every "
            "dashboard for the rest of the evening without any issues.")
        self.assertGreater(result["rewritten"].count("."), 1)


class TestEvaluation(unittest.TestCase):
    def test_evaluation_reports_honest_metrics(self):
        metrics = evaluate()
        ident = metrics["identification"]
        self.assertEqual(ident["held_out_texts"], 16)
        self.assertGreaterEqual(ident["accuracy"], 0.75)
        self.assertGreater(ident["separation_points"], 0)
        self.assertEqual(len(metrics["suggestion_cases"]), 4)
        self.assertTrue(metrics["honest_limits"])


if __name__ == "__main__":
    unittest.main()
