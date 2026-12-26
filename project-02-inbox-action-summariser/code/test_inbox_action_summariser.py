import unittest
from datetime import date

from inbox_action_summariser import (
    daily_digest,
    evaluate,
    parse_deadline,
    parse_email_text,
    render_digest,
    summarise_email,
    thread_key,
)

REF = date(2026, 12, 28)  # Monday


class TestInboxActionSummariser(unittest.TestCase):
    def test_parse_email_text(self):
        email = parse_email_text(
            "From: Maya Chen <maya@example.com>\n"
            "To: You\nSubject: Launch\n\nPriya to send the report by Friday.")
        self.assertEqual(email.subject, "Launch")
        self.assertIn("Priya", email.body)

    def test_security_urgent_action(self):
        summary = summarise_email({
            "from": "Security <security@example.com>",
            "subject": "Security alert: suspicious login",
            "body": "Please reset your password today.",
        }, REF)
        self.assertEqual(summary.category, "security")
        self.assertEqual(summary.priority, "urgent")
        self.assertEqual(summary.action_items[0].owner, "You")
        self.assertEqual(summary.action_items[0].deadline, "2026-12-28")

    def test_named_owner_and_weekday_deadline(self):
        summary = summarise_email({
            "from": "Arjun <arjun@example.com>",
            "subject": "Project launch",
            "body": "Priya to send the launch report by Friday.",
        }, REF)
        self.assertEqual(summary.action_items[0].owner, "Priya")
        self.assertEqual(summary.action_items[0].deadline, "2027-01-01")

    def test_sender_commitment_owner(self):
        summary = summarise_email({
            "from": "Lena Park <lena@example.com>",
            "subject": "Project update",
            "body": "I will share the project notes by tomorrow.",
        }, REF)
        self.assertEqual(summary.action_items[0].owner, "Lena Park")

    def test_no_action_fyi(self):
        summary = summarise_email({
            "from": "People <hr@example.com>",
            "subject": "Holiday calendar",
            "body": "The employee holiday calendar is published. "
                    "No action needed.",
        }, REF)
        self.assertEqual(summary.action_items, [])
        self.assertEqual(summary.priority, "low")
        self.assertFalse(summary.reply_needed)

    def test_reply_needed(self):
        summary = summarise_email({
            "from": "Sara <sara@example.com>",
            "subject": "Meeting invite",
            "body": "Please confirm your attendance at the meeting.",
        }, REF)
        self.assertTrue(summary.reply_needed)

    def test_summary_is_extractive(self):
        body = ("The invoice payment is due tomorrow. "
                "Please pay the amount due by tomorrow. "
                "Thank you for your business.")
        summary = summarise_email({
            "from": "Billing <billing@example.com>",
            "subject": "Invoice payment due", "body": body,
        }, REF)
        for source in summary.summary_sources:
            self.assertIn(source, body)

    def test_deadline_formats(self):
        self.assertEqual(parse_deadline("by 30 December 2026", REF),
                         date(2026, 12, 30))
        self.assertEqual(parse_deadline("within three days", REF),
                         date(2026, 12, 31))
        self.assertEqual(parse_deadline("by end of week", REF),
                         date(2027, 1, 1))
        self.assertIsNone(parse_deadline("sometime soon", REF))

    def test_thread_key_strips_reply_prefixes(self):
        self.assertEqual(thread_key("Re: Fwd: Launch plan"),
                         thread_key("Launch plan"))

    def test_digest_groups_and_deduplicates(self):
        invoice = {
            "id": "a", "from": "Billing <billing@example.com>",
            "subject": "Invoice payment due",
            "body": "Please pay the invoice amount due by tomorrow.",
        }
        duplicate = dict(invoice, id="b",
                         subject="Re: Invoice payment due")
        newsletter = {
            "id": "c", "from": "News <newsletter@example.com>",
            "subject": "Weekly digest",
            "body": "This week in data. Unsubscribe at any time.",
        }
        digest = daily_digest([invoice, duplicate, newsletter], REF)
        self.assertEqual(digest["duplicates_removed"], 1)
        self.assertEqual(len(digest["action"]), 1)
        self.assertEqual(len(digest["fyi"]), 1)
        self.assertIn("ACTION", render_digest(digest))

    def test_evaluation_metrics_are_reported(self):
        metrics = evaluate(REF)
        self.assertEqual(metrics["emails"], 26)
        self.assertGreaterEqual(metrics["category_accuracy"], 0.9)
        self.assertGreaterEqual(metrics["action_recall"], 0.9)
        self.assertTrue(metrics["failures"])  # hard cases stay visible


if __name__ == "__main__":
    unittest.main()
