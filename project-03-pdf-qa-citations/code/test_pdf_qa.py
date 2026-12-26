#!/usr/bin/env python3
"""Tests for Project 3 — PDF Question Answering with Citations."""

import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pdf_qa import (  # noqa: E402
    SAMPLE_PAGES, PdfQA, chunk_pages, evaluate, extract_pdf_text,
    write_pdf,
)


def handcrafted_pdf(content: bytes, compress: bool = False) -> bytes:
    """One-page PDF with a caller-supplied content stream."""
    if compress:
        data = zlib.compress(content)
        filter_part = " /Filter /FlateDecode"
    else:
        data = content
        filter_part = ""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
         b"/Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>"),
        f"<< /Length {len(data)}{filter_part} >>\nstream\n".encode()
        + data + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


class WriterExtractorTests(unittest.TestCase):
    def test_roundtrip_uncompressed(self):
        pages = extract_pdf_text(write_pdf(SAMPLE_PAGES, compress=False))
        self.assertEqual(len(pages), 6)
        self.assertIn("Membership is free", pages[0].text)
        self.assertIn("486,000", pages[4].text)

    def test_roundtrip_flate(self):
        pages = extract_pdf_text(write_pdf(SAMPLE_PAGES, compress=True))
        self.assertEqual([p.page for p in pages], [1, 2, 3, 4, 5, 6])
        self.assertIn("car park", pages[5].text)

    def test_tj_array_kerning_becomes_space(self):
        content = b"BT /F1 11 Tf 56 756 Td [(Hel) -300 (lo) 40 (world)] TJ ET"
        pages = extract_pdf_text(handcrafted_pdf(content))
        self.assertEqual(pages[0].text, "Hel loworld")

    def test_hex_string_and_escapes(self):
        content = (b"BT /F1 11 Tf 56 756 Td <48656c6c6f> Tj T* "
                   b"(cost \\(2 dollars\\)) Tj ET")
        pages = extract_pdf_text(handcrafted_pdf(content, compress=True))
        self.assertIn("Hello", pages[0].text)
        self.assertIn("cost (2 dollars)", pages[0].text)

    def test_quote_operator_starts_new_line(self):
        content = b"BT /F1 11 Tf 56 756 Td (first) Tj (second) ' ET"
        pages = extract_pdf_text(handcrafted_pdf(content))
        self.assertEqual(pages[0].lines, ["first", "second"])

    def test_no_text_layer_yields_empty_page(self):
        # A scanned/image page: drawing operators, no text operators.
        content = b"q 612 0 0 792 0 0 cm /Im1 Do Q"
        pages = extract_pdf_text(handcrafted_pdf(content))
        self.assertEqual(pages[0].text, "")

    def test_not_a_pdf_raises(self):
        with self.assertRaises(ValueError):
            extract_pdf_text(b"plain text, not a pdf")


class ChunkingTests(unittest.TestCase):
    def test_chunks_keep_page_numbers_and_table_rows(self):
        pages = extract_pdf_text(write_pdf(SAMPLE_PAGES))
        chunks = chunk_pages(pages)
        self.assertTrue(all(1 <= c.page <= 6 for c in chunks))
        table = [c for c in chunks if c.is_table]
        self.assertTrue(any("Reading room |" in c.text for c in table))
        self.assertTrue(all(c.units for c in chunks))

    def test_wrapped_lines_reflow_into_sentences(self):
        pages = extract_pdf_text(write_pdf(SAMPLE_PAGES))
        chunks = chunk_pages(pages)
        units = [u for c in chunks for u in c.units]
        self.assertIn(
            "Membership is free for every resident aged five years "
            "or older.", units)


class AnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = PdfQA.from_pdf_bytes(write_pdf(SAMPLE_PAGES))

    def test_cited_answer(self):
        result = self.qa.answer(
            "How many books may a member borrow at one time?")
        self.assertFalse(result["refused"])
        self.assertIn("8 books", result["answer"])
        self.assertIn("[p. 3]", result["answer"])
        self.assertEqual(result["citations"], [3])

    def test_table_number_question(self):
        result = self.qa.answer(
            "What time does the reading room open in summer break?")
        self.assertFalse(result["refused"])
        self.assertIn("09:00-18:00", result["answer"])
        self.assertIn(2, result["citations"])

    def test_refusal_out_of_scope(self):
        for question in ("What is the wifi password for visitors?",
                         "What is the library manager's salary?"):
            result = self.qa.answer(question)
            self.assertTrue(result["refused"], question)
            self.assertEqual(result["citations"], [])

    def test_evaluation_metrics(self):
        metrics = evaluate(self.qa)
        self.assertEqual(metrics["in_scope_questions"], 20)
        self.assertGreaterEqual(metrics["page_recall_at_3"], 0.9)
        self.assertGreaterEqual(metrics["answer_hit_rate"], 0.85)
        self.assertGreaterEqual(metrics["citation_correctness"], 0.9)
        self.assertEqual(metrics["refusal_accuracy"], 1.0)
        # The paraphrase failure stays visible, not tuned away.
        failed = [f["question"] for f in metrics["failures"]]
        self.assertIn("Can I keep a novel longer if nobody else "
                      "wants it?", failed)


if __name__ == "__main__":
    unittest.main()
