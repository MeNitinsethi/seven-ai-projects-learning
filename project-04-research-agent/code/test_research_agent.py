import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_agent as ra


class TestPlanner(unittest.TestCase):
    def test_aspects_detected(self):
        subqs = ra.plan("What will it cost, when does it start, "
                        "and who can join?")
        self.assertEqual({s["aspect"] for s in subqs},
                         {"cost", "timeline", "eligibility"})

    def test_fallback_plan(self):
        subqs = ra.plan("Tell me about the Riverton cooperative")
        self.assertEqual([s["aspect"] for s in subqs],
                         ["overview", "evidence", "gaps"])
        self.assertIn("fallback", subqs[0]["triggered_by"][0])


class TestSearchAndEvidence(unittest.TestCase):
    def test_search_finds_solar_sources(self):
        hits = [sid for sid, _ in ra.INDEX.search(
            "Riverton solar cooperative capacity", top_k=3)]
        self.assertIn("S1", hits)

    def test_evidence_sentences_are_verbatim(self):
        result = ra.run_research(
            "What will the Riverton solar cooperative cost and "
            "when will construction start?")
        self.assertTrue(result["evidence"])
        for e in result["evidence"]:
            self.assertIn(e["sentence"],
                          ra.SOURCE_BY_ID[e["source_id"]].text)
            self.assertEqual(e["citation"], f"[{e['source_id']}]")


class TestConflicts(unittest.TestCase):
    def test_numeric_and_date_conflict_found(self):
        result = ra.run_research(
            "What will the Riverton solar cooperative cost and "
            "when will construction start?")
        kinds = {c["type"] for c in result["conflicts"]}
        self.assertIn("numeric", kinds)   # 1.8 vs 2.3 million dollars
        self.assertIn("date", kinds)      # March vs June 2027

    def test_no_conflict_within_one_source(self):
        ev = [{"aspect": "cost", "source_id": "S1",
               "sentence": "The project cost is 1.8 million dollars."},
              {"aspect": "cost", "source_id": "S1",
               "sentence": "The budget is 2.0 million dollars."}]
        self.assertEqual(ra.detect_conflicts(ev), [])


class TestClaimVerification(unittest.TestCase):
    def test_supported_numeric(self):
        v = ra.verify_claim("The Riverton solar array capacity is 2.4 MW")
        self.assertEqual(v["verdict"], "supported")

    def test_conflicting_numeric(self):
        v = ra.verify_claim("The Riverton solar array capacity is 5.0 MW")
        self.assertEqual(v["verdict"], "conflicting")

    def test_unsupported(self):
        v = ra.verify_claim("Remote work doubles company revenue")
        self.assertEqual(v["verdict"], "unsupported")

    def test_paraphrase_opposition_not_supported(self):
        # Coverage threshold must not let topical words alone support
        # a claim whose key word (oppose) appears nowhere.
        v = ra.verify_claim(
            "Residents strongly oppose the solar cooperative")
        self.assertEqual(v["verdict"], "unsupported")


class TestReportAndEvaluation(unittest.TestCase):
    def test_report_sections_and_trace(self):
        result = ra.run_research(
            "What are the benefits and risks of the Riverton "
            "solar cooperative?",
            claims=["A cooperative share costs 250 dollars"])
        report = result["report_markdown"]
        for section in ("Executive summary", "Findings by sub-question",
                        "Evidence table", "Conflicts between sources",
                        "Claim verification", "Gaps and limits", "Sources"):
            self.assertIn(section, report)
        self.assertIn("synthetic", report.lower())
        self.assertEqual([t["step"] for t in result["trace"]],
                         ["plan", "search+extract", "conflict-check",
                          "claim-verification", "gaps"])

    def test_evaluation_metrics_are_sane(self):
        m = ra.evaluate()
        self.assertEqual(m["tasks"], 8)
        self.assertEqual(m["claims"], 18)
        for key in ("subquestion_coverage", "source_recall",
                    "citation_correctness", "claim_verdict_accuracy",
                    "claim_support_precision"):
            self.assertGreaterEqual(m[key], 0.0)
            self.assertLessEqual(m[key], 1.0)
        self.assertEqual(m["citation_correctness"], 1.0)


if __name__ == "__main__":
    unittest.main()
