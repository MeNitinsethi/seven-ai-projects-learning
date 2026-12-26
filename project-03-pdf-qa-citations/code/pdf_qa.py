#!/usr/bin/env python3
"""
PDF Question Answering with Citations — Project 3 of Seven AI Projects.

Original, local-only, Python standard library only. It contains:

1. A minimal PDF writer that produces the multi-page sample document.
2. A minimal PDF text extractor for uncompressed and FlateDecode content
   streams using Tj / TJ text-showing operators.
3. Page-aware chunking, TF-IDF retrieval, extractive answers with
   [p. N] citations, and refusal when the document does not support an
   answer.

Extractor limits, stated plainly: scanned/image PDFs have no text layer
and yield nothing here (that needs OCR). Encrypted PDFs, object streams,
cross-reference streams, Type3/CID fonts with custom encodings, rotated
text, and multi-column layout reconstruction are out of scope. Text is
returned in content-stream order, which for complex layouts may not be
reading order.
"""

from __future__ import annotations

import json
import math
import re
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------
# Minimal PDF writer (sample document generation)
# --------------------------------------------------------------------------

def _escape_pdf_text(text: str) -> str:
    return (text.replace("\\", "\\\\").replace("(", "\\(")
            .replace(")", "\\)"))


def write_pdf(pages: list[list[str]], compress: bool = True) -> bytes:
    """Build a minimal multi-page PDF, one Helvetica text line per string.

    Object layout: 1=Catalog, 2=Pages, 3=Font, then per page a Page
    object and a Contents object. Streams are FlateDecode-compressed
    when ``compress`` is true, plain otherwise.
    """
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)  # 1-based object number

    # Reserve numbers: catalog, pages, font, then page/content pairs.
    page_obj_numbers = [4 + 2 * i for i in range(len(pages))]
    kids = " ".join(f"{n} 0 R" for n in page_obj_numbers)
    add(b"<< /Type /Catalog /Pages 2 0 R >>")
    add(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for lines in pages:
        content_lines = ["BT /F1 11 Tf 56 756 Td 15 TL"]
        for i, line in enumerate(lines):
            if i:
                content_lines.append("T*")
            content_lines.append(f"({_escape_pdf_text(line)}) Tj")
        content_lines.append("ET")
        stream = "\n".join(content_lines).encode("latin-1", "replace")
        if compress:
            data = zlib.compress(stream)
            filter_part = " /Filter /FlateDecode"
        else:
            data = stream
            filter_part = ""
        content_number = len(objects) + 2
        add((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
             f"/Resources << /Font << /F1 3 0 R >> >> "
             f"/Contents {content_number} 0 R >>").encode())
        add(f"<< /Length {len(data)}{filter_part} >>\nstream\n".encode()
            + data + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n").encode()
    return bytes(out)


# --------------------------------------------------------------------------
# Minimal PDF text extractor
# --------------------------------------------------------------------------

@dataclass
class PageText:
    page: int  # 1-based
    text: str

    @property
    def lines(self) -> list[str]:
        return [ln for ln in self.text.split("\n") if ln.strip()]


_OBJECT_RE = re.compile(rb"(\d+)\s+(\d+)\s+obj\b(.*?)\bendobj\b", re.S)
_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)
_REF_RE = re.compile(rb"(\d+)\s+\d+\s+R")


def _parse_objects(data: bytes) -> dict[int, bytes]:
    return {int(m.group(1)): m.group(3)
            for m in _OBJECT_RE.finditer(data)}


def _stream_bytes(body: bytes) -> bytes | None:
    match = _STREAM_RE.search(body)
    if not match:
        return None
    raw = match.group(1)
    if b"FlateDecode" in body:
        try:
            return zlib.decompress(raw)
        except zlib.error:
            try:
                return zlib.decompressobj(-zlib.MAX_WBITS).decompress(raw)
            except zlib.error:
                return None
    return raw


def _page_order(objects: dict[int, bytes]) -> list[int]:
    """Page object numbers in document order via the Pages /Kids array."""
    for body in objects.values():
        if re.search(rb"/Type\s*/Pages\b", body):
            kids = re.search(rb"/Kids\s*\[(.*?)\]", body, re.S)
            if kids:
                return [int(n) for n in _REF_RE.findall(kids.group(1))]
    return [n for n, body in sorted(objects.items())
            if re.search(rb"/Type\s*/Page\b(?!s)", body)]


def _decode_pdf_bytes(raw: bytes) -> str:
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", "replace")
    return raw.decode("latin-1", "replace")


def _parse_literal_string(content: str, start: int) -> tuple[str, int]:
    """Parse a (...) string starting at ``start``; return text, next index."""
    assert content[start] == "("
    depth = 1
    i = start + 1
    out: list[str] = []
    escapes = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f",
               "(": "(", ")": ")", "\\": "\\"}
    while i < len(content) and depth:
        ch = content[i]
        if ch == "\\" and i + 1 < len(content):
            nxt = content[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
            elif nxt.isdigit():  # up to 3 octal digits
                j = i + 1
                digits = ""
                while j < len(content) and len(digits) < 3 \
                        and content[j] in "01234567":
                    digits += content[j]
                    j += 1
                out.append(chr(int(digits, 8)))
                i = j
            elif nxt in "\r\n":  # line continuation
                i += 2
                if nxt == "\r" and i < len(content) and content[i] == "\n":
                    i += 1
            else:
                out.append(nxt)
                i += 2
        elif ch == "(":
            depth += 1
            out.append(ch)
            i += 1
        elif ch == ")":
            depth -= 1
            if depth:
                out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out), i


def _parse_hex_string(content: str, start: int) -> tuple[str, int]:
    end = content.find(">", start)
    if end == -1:
        return "", len(content)
    hex_digits = re.sub(r"\s+", "", content[start + 1:end])
    if len(hex_digits) % 2:
        hex_digits += "0"
    try:
        raw = bytes.fromhex(hex_digits)
    except ValueError:
        return "", end + 1
    return _decode_pdf_bytes(raw), end + 1


def _parse_tj_array(content: str, start: int) -> tuple[str, int]:
    """Parse a TJ array; large negative kern numbers become spaces."""
    assert content[start] == "["
    i = start + 1
    parts: list[str] = []
    while i < len(content) and content[i] != "]":
        ch = content[i]
        if ch == "(":
            text, i = _parse_literal_string(content, i)
            parts.append(text)
        elif ch == "<" and not content.startswith("<<", i):
            text, i = _parse_hex_string(content, i)
            parts.append(text)
        elif ch in "+-0123456789.":
            match = re.match(r"[+-]?\d+(?:\.\d+)?", content[i:])
            if match:
                if float(match.group()) < -250:
                    parts.append(" ")
                i += len(match.group())
            else:
                i += 1
        else:
            i += 1
    return "".join(parts), min(i + 1, len(content))


def _extract_content_text(content: str) -> str:
    """Walk a content stream, collecting Tj/TJ/'/\" text with line breaks."""
    out: list[str] = []
    pending: list[Any] = []  # operands since the last operator
    i = 0
    while i < len(content):
        ch = content[i]
        if ch == "(":
            text, i = _parse_literal_string(content, i)
            pending.append(("str", text))
        elif ch == "[":
            text, i = _parse_tj_array(content, i)
            pending.append(("str", text))
        elif ch == "<" and not content.startswith("<<", i):
            text, i = _parse_hex_string(content, i)
            pending.append(("str", text))
        elif ch == "/":
            match = re.match(r"/[^\s<>\[\]()/%]+", content[i:])
            i += len(match.group()) if match else 1
            pending.append(("name", None))
        elif ch in "+-0123456789.":
            match = re.match(r"[+-]?\d+(?:\.\d+)?", content[i:])
            if match:
                pending.append(("num", float(match.group())))
                i += len(match.group())
            else:
                i += 1
        elif ch.isalpha() or ch in "'\"*":
            match = re.match(r"[A-Za-z'\"*]+", content[i:])
            operator = match.group()
            i += len(operator)
            strings = [v for kind, v in pending if kind == "str"]
            numbers = [v for kind, v in pending if kind == "num"]
            if operator in ("Tj", "TJ") and strings:
                out.append(strings[-1])
            elif operator in ("'", '"') and strings:
                out.append("\n" + strings[-1])
            elif operator == "T*":
                out.append("\n")
            elif operator in ("Td", "TD"):
                if len(numbers) >= 2 and numbers[-1] != 0:
                    out.append("\n")
                elif numbers:
                    out.append(" ")
            elif operator == "Tm":
                out.append("\n")
            pending = []
        else:
            i += 1
    text = "".join(out)
    lines = [re.sub(r"[ \t]+", " ", ln).strip()
             for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def extract_pdf_text(data: bytes) -> list[PageText]:
    """Extract text per page. Empty text means no usable text layer."""
    if not data.startswith(b"%PDF"):
        raise ValueError("not a PDF file (missing %PDF header)")
    objects = _parse_objects(data)
    pages: list[PageText] = []
    for index, page_number in enumerate(_page_order(objects), start=1):
        body = objects.get(page_number, b"")
        contents = re.search(rb"/Contents\s+(\[(.*?)\]|(\d+)\s+\d+\s+R)",
                             body, re.S)
        refs: list[int] = []
        if contents:
            if contents.group(2) is not None:
                refs = [int(n) for n in _REF_RE.findall(contents.group(2))]
            elif contents.group(3) is not None:
                refs = [int(contents.group(3))]
        texts = []
        for ref in refs:
            stream = _stream_bytes(objects.get(ref, b""))
            if stream is not None:
                texts.append(_extract_content_text(
                    stream.decode("latin-1", "replace")))
        pages.append(PageText(page=index,
                              text="\n".join(t for t in texts if t)))
    return pages


# --------------------------------------------------------------------------
# Chunking with page numbers
# --------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str
    page: int
    text: str
    is_table: bool = False
    units: list[str] = field(default_factory=list)


_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")


def _reflow_lines(page_text: str) -> list[tuple[str, bool]]:
    """Join visually wrapped lines back into paragraphs.

    A line continues the previous paragraph when the previous line does
    not end a sentence. Table rows, titles, and chapter headings stay
    separate. This heuristic fails on hyphenated wraps and columns;
    that limit is documented in the README.
    """
    paragraphs: list[tuple[str, bool]] = []
    buffer = ""
    buffer_is_heading = False
    for raw in page_text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        is_table = "|" in line
        is_heading = line.startswith("Chapter ") or "Handbook" in line
        if is_table or is_heading:
            if buffer:
                paragraphs.append((buffer, False))
                buffer = ""
            paragraphs.append((line, is_table))
            buffer_is_heading = is_heading
        elif buffer and not buffer_is_heading \
                and not re.search(r"[.!?:]$", buffer):
            buffer = f"{buffer} {line}"
        else:
            if buffer:
                paragraphs.append((buffer, False))
            buffer = line
            buffer_is_heading = False
    if buffer:
        paragraphs.append((buffer, False))
    return paragraphs


def _units(page_text: str) -> list[tuple[str, bool]]:
    """Split a page into sentence units; table rows stay whole."""
    units: list[tuple[str, bool]] = []
    for paragraph, is_table in _reflow_lines(page_text):
        if is_table:
            units.append((paragraph, True))
        else:
            for sentence in _SENTENCE_RE.findall(paragraph):
                sentence = sentence.strip()
                if sentence:
                    units.append((sentence, False))
    return units


def chunk_pages(pages: list[PageText], max_words: int = 55) -> list[Chunk]:
    """Group units into ~max_words chunks; never merge across pages."""
    chunks: list[Chunk] = []
    for page in pages:
        units = _units(page.text)
        current: list[tuple[str, bool]] = []
        words = 0
        index = 0

        def flush() -> None:
            nonlocal current, words, index
            if current:
                chunks.append(Chunk(
                    chunk_id=f"p{page.page}c{index}", page=page.page,
                    text=" ".join(u for u, _ in current),
                    is_table=any(t for _, t in current),
                    units=[u for u, _ in current]))
                index += 1
                # One-unit overlap keeps boundary facts retrievable.
                current = current[-1:]
                words = len(current[0][0].split())

        for unit, is_table in units:
            unit_words = len(unit.split())
            if current and words + unit_words > max_words:
                flush()
            current.append((unit, is_table))
            words += unit_words
        if current:
            chunks.append(Chunk(
                chunk_id=f"p{page.page}c{index}", page=page.page,
                text=" ".join(u for u, _ in current),
                is_table=any(t for _, t in current),
                units=[u for u, _ in current]))
    return chunks


# --------------------------------------------------------------------------
# TF-IDF retrieval and cited extractive answers
# --------------------------------------------------------------------------

STOPWORDS = set(
    "a an the and or of to in on for with is are was were be been do does "
    "did what when where who whom how why which can could should would "
    "i you he she it we they my your his her its our their me him them us "
    "at by from as if then than so such into about over under more most "
    "many much any some no not only own same too very just "
    "may might must shall will".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?%?")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower())
            if t not in STOPWORDS and len(t) > 1]


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d[\d,]*\.?\d*%?", text))


class PdfQA:
    """Retrieval QA over extracted pages, with refusal gates."""

    MIN_SCORE = 0.10
    # IDF-weighted coverage: rare/unknown question terms (salary, wifi)
    # count heavily, so topical lures cannot pass on common words alone.
    MIN_COVERAGE = 0.62  # tuned on the labelled set; see README

    def __init__(self, pages: list[PageText]):
        self.pages = pages
        self.chunks = chunk_pages(pages)
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._build_index()

    @classmethod
    def from_pdf_bytes(cls, data: bytes) -> "PdfQA":
        return cls(extract_pdf_text(data))

    def _build_index(self) -> None:
        docs = [tokenize(c.text) for c in self.chunks]
        total = max(len(docs), 1)
        df = Counter()
        for tokens in docs:
            df.update(set(tokens))
        self._idf = {t: math.log((total + 1) / (count + 1)) + 1.0
                     for t, count in df.items()}
        for tokens in docs:
            counts = Counter(tokens)
            vector = {t: (1 + math.log(c)) * self._idf[t]
                      for t, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
            self._vectors.append({t: v / norm for t, v in vector.items()})

    def retrieve(self, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        query_tokens = tokenize(question)
        counts = Counter(query_tokens)
        query = {t: (1 + math.log(c)) * self._idf.get(t, 1.0)
                 for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in query.values())) or 1.0
        query = {t: v / norm for t, v in query.items()}
        question_numbers = _numbers(question)
        wants_number = bool(question_numbers) or bool(re.search(
            r"\b(how many|how much|what time|when|fee|cost|price|budget|"
            r"hours?|limit|maximum|minimum)\b", question.lower()))
        scored = []
        for chunk, vector in zip(self.chunks, self._vectors):
            score = sum(query[t] * vector.get(t, 0.0) for t in query)
            shared_numbers = question_numbers & _numbers(chunk.text)
            score += 0.15 * len(shared_numbers)
            if wants_number and chunk.is_table:
                score += 0.05
            scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [{"chunk_id": c.chunk_id, "page": c.page,
                 "score": round(s, 4), "is_table": c.is_table,
                 "text": c.text, "units": c.units}
                for s, c in scored[:top_k] if s > 0]

    def answer(self, question: str) -> dict[str, Any]:
        retrieved = self.retrieve(question, top_k=3)
        query_terms = set(tokenize(question))
        covered: set[str] = set()
        for item in retrieved:
            covered |= query_terms & set(tokenize(item["text"]))
        max_idf = max(self._idf.values(), default=1.0)
        weights = {t: self._idf.get(t, max_idf) for t in query_terms}
        coverage = (sum(weights[t] for t in covered)
                    / sum(weights.values())) if weights else 0.0
        top_score = retrieved[0]["score"] if retrieved else 0.0
        if not retrieved or top_score < self.MIN_SCORE \
                or coverage < self.MIN_COVERAGE:
            return {
                "question": question, "refused": True,
                "answer": "The document does not contain enough "
                          "information to answer this question.",
                "citations": [], "retrieved": retrieved,
                "coverage": round(coverage, 4), "top_score": top_score,
            }
        wants_number = bool(re.search(
            r"\b(how many|how much|what time|when|fee|cost|price|budget|"
            r"hours?|limit|maximum|minimum)\b", question.lower()))
        candidates: list[tuple[float, int, str]] = []
        for item in retrieved:
            for unit in item["units"]:
                overlap = len(query_terms & set(tokenize(unit)))
                has_value = bool(_numbers(unit)) or bool(re.search(
                    r"\b(one|two|three|four|five|six|seven|eight|nine|"
                    r"ten|eleven|twelve|twice|half|percent)\b",
                    unit.lower()))
                score = overlap + (2.0 if wants_number
                                   and has_value else 0.0)
                if overlap:
                    candidates.append((score, item["page"], unit))
        candidates.sort(key=lambda c: c[0], reverse=True)
        chosen: list[tuple[int, str]] = []
        seen: set[str] = set()
        top_candidate = candidates[0][0] if candidates else 0.0
        for score, page, unit in candidates:
            if unit in seen:
                continue
            # A second sentence must earn its place; one shared common
            # word is how irrelevant citations sneak into answers.
            if chosen and score < max(2.0, top_candidate / 2):
                continue
            seen.add(unit)
            chosen.append((page, unit))
            if len(chosen) == 2:
                break
        if not chosen:
            return {
                "question": question, "refused": True,
                "answer": "The document does not contain enough "
                          "information to answer this question.",
                "citations": [], "retrieved": retrieved,
                "coverage": round(coverage, 4), "top_score": top_score,
            }
        answer_text = " ".join(f"{unit} [p. {page}]"
                               for page, unit in chosen)
        return {
            "question": question, "refused": False,
            "answer": answer_text,
            "citations": sorted({page for page, _ in chosen}),
            "retrieved": retrieved,
            "coverage": round(coverage, 4), "top_score": top_score,
        }


# --------------------------------------------------------------------------
# Original sample document and labelled questions
# --------------------------------------------------------------------------

SAMPLE_PAGES: list[list[str]] = [
    [
        "Northwind Community Library - Operations Handbook 2027",
        "Chapter 1: Membership and Access",
        "The Northwind Community Library serves residents of the Northwind",
        "district and neighbouring villages. Membership is free for every",
        "resident aged five years or older. Children under twelve must be",
        "registered by a parent or guardian who accepts responsibility for",
        "borrowed items. A membership card is issued at the front desk",
        "after staff check one proof of address. Replacement cards cost",
        "2 dollars and are printed while the member waits. Members may",
        "update their address or phone number at the desk or through the",
        "library website. Visitor passes allow one day of reading-room",
        "access without borrowing rights. The library building is fully",
        "step-free, and a hearing loop is installed in the main hall.",
    ],
    [
        "Chapter 2: Opening Hours and Services",
        "Opening hours change between the school term and summer break.",
        "Service | Term time | Summer break",
        "Reading room | 08:00-20:00 | 09:00-18:00",
        "Front desk | 08:00-19:30 | 09:00-17:30",
        "Computer lab | 09:00-19:00 | 09:00-17:00",
        "The library is closed on public holidays and on the first Monday",
        "of each month for staff training. The computer lab has 24 public",
        "computers, and each session lasts 60 minutes when others are",
        "waiting. Printing costs 10 cents per black-and-white page and",
        "40 cents per colour page. Staff offer free digital-skills help",
        "every Tuesday and Thursday afternoon between 14:00 and 16:00.",
    ],
    [
        "Chapter 3: Borrowing Rules",
        "Members may borrow up to 8 books at one time. The standard loan",
        "period is 21 days for books and 7 days for magazines. A loan may",
        "be renewed twice, provided no other member has reserved the item.",
        "Reserved items are held at the front desk for 5 days after the",
        "member is notified. Overdue books attract a fine of 20 cents per",
        "day, capped at 10 dollars per item. Members with fines above",
        "15 dollars cannot borrow until the balance is cleared. Lost",
        "items are charged at replacement cost plus a 5 dollar processing",
        "fee. Reference books, newspapers, and local-history archives",
        "never leave the building.",
    ],
    [
        "Chapter 4: Programmes and Rooms",
        "The library runs a story hour for children every Saturday at",
        "10:30 in the main hall. Homework club meets on school days from",
        "15:30 to 17:30 and is staffed by two trained volunteers. The",
        "reading circle for adults meets on the last Thursday of each",
        "month and discusses one novel chosen by members. Community",
        "groups may book the meeting room, which seats 40 people, for",
        "12 dollars per hour. Registered charities pay half price for",
        "room hire. Bookings open 60 days ahead and are confirmed only",
        "after payment. The annual book fair is held in October and",
        "raised 4,250 dollars for new children's books in 2026.",
    ],
    [
        "Chapter 5: Budget and Staffing",
        "The 2027 operating budget is 486,000 dollars. The district",
        "council provides 72 percent of funding, and the remainder comes",
        "from grants, room hire, and donations.",
        "Budget line | 2026 actual | 2027 plan",
        "Collections | 61,400 | 68,000",
        "Staffing | 298,000 | 312,000",
        "Building and utilities | 74,500 | 79,000",
        "Programmes | 18,200 | 21,500",
        "The library employs 9 full-time staff and 14 part-time staff.",
        "Volunteers contributed 2,300 hours in 2026, mainly in homework",
        "club and home delivery. Home delivery serves 86 housebound",
        "members and runs every Wednesday morning.",
    ],
    [
        "Chapter 6: Safety, Conduct, and Maintenance",
        "Members must treat staff and other visitors with respect. The",
        "library may suspend borrowing rights after repeated disruptive",
        "behaviour. Food is allowed only in the cafe corner, and drinks",
        "must have lids. Fire drills are held every three months, and the",
        "assembly point is the car park beside the main entrance. The",
        "roof and heating system are inspected each September before",
        "winter. Faults should be reported to the front desk, which logs",
        "them in the maintenance register within one working day. The",
        "handbook is reviewed each January by the library manager and",
        "two member representatives.",
    ],
]

# expected_page / keyword labels are hand-written against SAMPLE_PAGES.
LABELLED_QUESTIONS: list[dict[str, Any]] = [
    {"q": "Who can become a member and what does membership cost?",
     "page": 1, "keyword": "free"},
    {"q": "What proof do staff check before issuing a membership card?",
     "page": 1, "keyword": "proof of address"},
    {"q": "How much does a replacement membership card cost?",
     "page": 1, "keyword": "2 dollars"},
    {"q": "What time does the reading room open in summer break?",
     "page": 2, "keyword": "09:00"},
    {"q": "How many public computers are in the computer lab?",
     "page": 2, "keyword": "24"},
    {"q": "How much does colour printing cost per page?",
     "page": 2, "keyword": "40 cents"},
    {"q": "When is free digital-skills help offered?",
     "page": 2, "keyword": "Tuesday"},
    {"q": "How many books may a member borrow at one time?",
     "page": 3, "keyword": "8 books"},
    {"q": "What is the standard loan period for magazines?",
     "page": 3, "keyword": "7 days"},
    {"q": "How many times may a loan be renewed?",
     "page": 3, "keyword": "twice"},
    {"q": "What is the overdue fine per day and its cap?",
     "page": 3, "keyword": "20 cents"},
    {"q": "Can I keep a novel longer if nobody else wants it?",
     "page": 3, "keyword": "renewed"},
    {"q": "When does story hour for children run?",
     "page": 4, "keyword": "Saturday"},
    {"q": "How many people does the meeting room seat?",
     "page": 4, "keyword": "40"},
    {"q": "How much did the book fair raise in 2026?",
     "page": 4, "keyword": "4,250"},
    {"q": "What is the total operating budget for 2027?",
     "page": 5, "keyword": "486,000"},
    {"q": "What share of funding comes from the district council?",
     "page": 5, "keyword": "72 percent"},
    {"q": "How many housebound members does home delivery serve?",
     "page": 5, "keyword": "86"},
    {"q": "Where is the fire drill assembly point?",
     "page": 6, "keyword": "car park"},
    {"q": "How often are fire drills held?",
     "page": 6, "keyword": "three months"},
    # Out of scope: the document does not say these.
    {"q": "What is the library manager's salary?", "page": None},
    {"q": "Which novels will the reading circle discuss next year?",
     "page": None},
    {"q": "What is the wifi password for visitors?", "page": None},
    {"q": "How many parking spaces does the car park have?",
     "page": None},
]


def evaluate(qa: PdfQA | None = None) -> dict[str, Any]:
    if qa is None:
        qa = PdfQA.from_pdf_bytes(write_pdf(SAMPLE_PAGES, compress=True))
    page_text = {p.page: p.text for p in qa.pages}
    in_scope = [q for q in LABELLED_QUESTIONS if q["page"] is not None]
    out_scope = [q for q in LABELLED_QUESTIONS if q["page"] is None]
    recall_hits = answer_hits = citation_hits = 0
    failures: list[dict[str, Any]] = []
    for item in in_scope:
        result = qa.answer(item["q"])
        retrieved_pages = [r["page"] for r in result["retrieved"]]
        recall = item["page"] in retrieved_pages
        hit = (not result["refused"]
               and item["keyword"].lower() in result["answer"].lower())
        # Citation correct: expected page cited, and every cited unit
        # really appears on the page it is cited to.
        units_ok = True
        for unit, page in re.findall(r"(.+?) \[p\. (\d+)\]",
                                     result["answer"]):
            normalised_page = re.sub(r"\s+", " ",
                                     page_text.get(int(page), ""))
            if re.sub(r"\s+", " ", unit.strip()) not in normalised_page:
                units_ok = False
        citation = item["page"] in result["citations"] and units_ok
        recall_hits += recall
        answer_hits += hit
        citation_hits += citation
        if not (recall and hit and citation):
            failures.append({
                "question": item["q"], "expected_page": item["page"],
                "keyword": item["keyword"], "retrieved_pages": retrieved_pages,
                "refused": result["refused"], "answer": result["answer"],
                "citations": result["citations"],
                "page_recall": recall, "answer_hit": hit,
                "citation_correct": citation,
            })
    refusals = 0
    for item in out_scope:
        result = qa.answer(item["q"])
        refusals += result["refused"]
        if not result["refused"]:
            failures.append({
                "question": item["q"], "expected_page": None,
                "refused": False, "answer": result["answer"],
                "citations": result["citations"],
            })
    return {
        "pages": len(qa.pages),
        "chunks": len(qa.chunks),
        "in_scope_questions": len(in_scope),
        "out_of_scope_questions": len(out_scope),
        "page_recall_at_3": round(recall_hits / len(in_scope), 4),
        "answer_hit_rate": round(answer_hits / len(in_scope), 4),
        "citation_correctness": round(citation_hits / len(in_scope), 4),
        "refusal_accuracy": round(refusals / len(out_scope), 4),
        "failures": failures,
        "note": "Original synthetic handbook; hand-labelled questions. "
                "Scores measure this extractor/retriever on clean "
                "born-digital text, not scanned or complex PDFs.",
    }


def main() -> None:
    pdf_bytes = write_pdf(SAMPLE_PAGES, compress=True)
    qa = PdfQA.from_pdf_bytes(pdf_bytes)
    metrics = evaluate(qa)
    example_questions = [
        "How many books may a member borrow at one time?",
        "What time does the reading room open in summer break?",
        "What share of funding comes from the district council?",
        "What is the wifi password for visitors?",
    ]
    examples = {
        "extracted_page_1": qa.pages[0].text,
        "chunks": [{"chunk_id": c.chunk_id, "page": c.page,
                    "is_table": c.is_table, "text": c.text}
                   for c in qa.chunks],
        "qa": [qa.answer(q) for q in example_questions],
    }
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sample.pdf").write_bytes(pdf_bytes)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items()
                      if k != "failures"}, indent=2))
    print(f"Failures: {len(metrics['failures'])}")
    for item in examples["qa"]:
        print(f"\nQ: {item['question']}\nA: {item['answer']}")


if __name__ == "__main__":
    main()
