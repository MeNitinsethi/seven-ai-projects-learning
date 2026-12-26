"""Project 4 — Research Agent (local corpus simulation).

A deterministic research pipeline in pure Python standard library:

    plan -> search -> extract evidence -> verify claims
         -> detect conflicts -> write report, with a full trace.

IMPORTANT SCOPE NOTE: this is a *local corpus simulation*, not web
research. There is no network access, no live search engine, and no
real-world source. The corpus below is original, invented, synthetic
material written for this project and labelled as such in every
output. The point is to make the *mechanics* of a research agent —
planning, retrieval, evidence grading, conflict detection, cited
reporting — inspectable and measurable without paid APIs.

Run:  python3 code/research_agent.py
Writes outputs/metrics.json, outputs/examples.json, outputs/report.md
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Synthetic source corpus (original, invented, clearly labelled)
# ---------------------------------------------------------------------------
# Every source is fictional. Numbers and dates were invented for this
# exercise, including deliberate disagreements between sources so that
# conflict detection has something real (within the fiction) to find.

@dataclass(frozen=True)
class Source:
    id: str
    title: str
    kind: str          # report / press release / survey / minutes / blog
    date: str          # publication date of the (fictional) source
    text: str


CORPUS: list[Source] = [
    Source("S1", "Riverton Solar Cooperative — feasibility report", "report", "2026-03-14",
           "The Riverton Solar Cooperative plans a solar array with a capacity of 2.4 MW on the old depot roof. "
           "The feasibility report estimates the project cost at 1.8 million dollars. "
           "Construction is scheduled to start in March 2027. "
           "The array is expected to supply electricity to 620 households. "
           "Membership is open to any Riverton resident who buys at least one share. "
           "The main risks are roof repairs and delays in grid connection approval."),
    Source("S2", "Riverton council press release on community solar", "press release", "2026-06-02",
           "The council announced that the Riverton Solar Cooperative array will have a capacity of 3.1 MW. "
           "The press release puts the total project cost at 2.3 million dollars, including roof reinforcement. "
           "Construction will start in June 2027 after the roof survey is complete. "
           "The cooperative says the array will cut local carbon emissions by 1400 tonnes per year. "
           "Residents can join the cooperative by buying a share for 250 dollars."),
    Source("S3", "Riverton residents survey on community energy", "survey", "2026-05-20",
           "A survey of 480 Riverton residents found that 68 percent support the solar cooperative. "
           "The most common concern was the upfront share price of 250 dollars. "
           "Younger residents were more likely to join than retired residents. "
           "Only 19 percent of respondents said they understood how cooperative dividends work."),
    Source("S4", "Cooperative board minutes, September 2026", "minutes", "2026-09-11",
           "The board confirmed the capacity figure of 2.4 MW from the feasibility report and called the 3.1 MW press figure an error. "
           "The board approved a budget of 2.0 million dollars for the project. "
           "Grid connection approval is now expected in January 2027. "
           "The board agreed that low-income households can join with a reduced share of 50 dollars."),
    Source("S5", "Northfield Library makerspace annual review", "report", "2026-02-08",
           "The Northfield Library makerspace recorded 9400 visits in its first year. "
           "The makerspace cost 180000 dollars to set up, funded by a regional grant. "
           "The most used equipment was the laser cutter, booked 61 percent of available hours. "
           "Membership is free for library card holders. "
           "Staff reported that equipment maintenance is the largest ongoing cost and risk."),
    Source("S6", "Northfield Gazette: makerspace opens its doors", "news", "2025-03-03",
           "The Northfield Library makerspace opened in March 2025 with 3D printers and a laser cutter. "
           "Library staff expect 6000 visits in the first year. "
           "The makerspace is open to all library members at no charge. "
           "A second makerspace is planned for the Eastfield branch in 2027."),
    Source("S7", "Eastfield branch update", "minutes", "2026-08-19",
           "The Eastfield makerspace opening has slipped to September 2027 because of building repairs. "
           "The Eastfield makerspace budget is 240000 dollars. "
           "Northfield makerspace visits reached 9400 in year one, above the 6000 forecast."),
    Source("S8", "City electric bus pilot — interim results", "report", "2026-07-25",
           "The city electric bus pilot ran 12 electric buses on three routes for six months. "
           "Electric buses cost 0.42 dollars per kilometre to run, compared with 0.71 dollars for diesel buses. "
           "Battery range fell by 18 percent on the coldest winter days. "
           "Passenger satisfaction rose to 84 percent during the pilot. "
           "The pilot saved an estimated 210 tonnes of carbon emissions."),
    Source("S9", "Transport committee briefing on bus electrification", "briefing", "2026-10-05",
           "The committee briefing states electric buses cost 0.55 dollars per kilometre including charger maintenance. "
           "Full fleet electrification would cost 46 million dollars over five years. "
           "The committee recommends expanding the pilot to 40 buses in 2027. "
           "Winter battery range loss is the main operational risk for longer routes."),
    Source("S10", "Bus drivers union statement on the pilot", "statement", "2026-08-30",
           "Drivers reported that electric buses were quieter and smoother than diesel buses. "
           "Drivers asked for more charging points at the northern depot. "
           "The union supports expansion if winter range problems are fixed first."),
    Source("S11", "Remote work productivity study — summary", "study", "2026-04-16",
           "A study of 1200 office workers found remote workers completed 9 percent more tasks per week. "
           "Remote workers reported 22 percent fewer interruptions than office workers. "
           "New joiners working remotely took longer to reach full productivity. "
           "The study found no difference in promotion rates between remote and office workers."),
    Source("S12", "HR magazine: the case against full remote work", "magazine", "2026-05-28",
           "An HR magazine survey of 300 managers found 57 percent believed remote work reduced team creativity. "
           "Managers reported weaker mentoring for junior staff in fully remote teams. "
           "The magazine recommends hybrid work with two office days per week."),
    Source("S13", "Riverton Solar Cooperative dividend explainer", "explainer", "2026-07-07",
           "Cooperative members receive dividends only after the project loan is repaid. "
           "The explainer estimates the loan will be repaid in year six of operation. "
           "A single share costs 250 dollars, or 50 dollars for low-income households. "
           "Members vote on cooperative decisions at the annual meeting."),
    Source("S14", "Grid operator note on community solar connections", "briefing", "2026-09-02",
           "The grid operator confirmed connection capacity for the Riverton array in January 2027. "
           "Connection delays are the most common cause of community solar project slippage. "
           "The operator requires a protection relay upgrade costing 90000 dollars."),
    Source("S15", "Northfield makerspace equipment log", "log", "2026-06-15",
           "The laser cutter was booked 61 percent of available hours in the first year. "
           "3D printer downtime reached 14 percent because of blocked nozzles. "
           "Maintenance spending was 12000 dollars in the first year."),
    Source("S16", "Electric bus battery supplier datasheet summary", "datasheet", "2026-01-20",
           "The battery supplier rates the bus battery range at 320 kilometres per charge. "
           "The supplier guarantees battery capacity above 80 percent for eight years. "
           "Fast charging takes 45 minutes from empty to 80 percent."),
    Source("S17", "Riverton cooperative membership leaflet", "leaflet", "2026-06-20",
           "Any Riverton resident can join the solar cooperative. "
           "A standard share costs 250 dollars and low-income households pay 50 dollars. "
           "Members receive dividends after the loan is repaid and vote at the annual meeting."),
    Source("S18", "City budget note on transport spending", "briefing", "2026-11-12",
           "The city budget allocates 9 million dollars for bus electrification in 2027. "
           "The full programme cost is estimated at 46 million dollars over five years. "
           "Diesel bus replacement is scheduled to finish in 2030."),
]

SOURCE_BY_ID = {s.id: s for s in CORPUS}

# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "for", "and", "or", "with", "by", "at",
    "from", "as", "it", "its", "this", "that", "these", "those",
    "what", "which", "who", "whom", "when", "where", "why", "how",
    "does", "do", "did", "can", "could", "should", "would", "will",
    "about", "into", "over", "under", "than", "then", "there", "their",
    "they", "them", "he", "she", "we", "you", "i", "per", "each",
}


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS and len(t) > 1]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# TF-IDF index over sources
# ---------------------------------------------------------------------------

class TfidfIndex:
    def __init__(self, sources: list[Source]):
        self.sources = sources
        self.doc_tokens = {s.id: tokens(s.title + " " + s.text) for s in sources}
        df: Counter[str] = Counter()
        for toks in self.doc_tokens.values():
            df.update(set(toks))
        n = len(sources)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vectors = {sid: self._vector(toks)
                        for sid, toks in self.doc_tokens.items()}

    def _vector(self, toks: list[str]) -> dict[str, float]:
        counts = Counter(toks)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0)
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        qvec = self._vector(tokens(query))
        scored = []
        for sid, vec in self.vectors.items():
            score = sum(qvec.get(t, 0.0) * v for t, v in vec.items())
            if score > 0:
                scored.append((sid, round(score, 4)))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]


INDEX = TfidfIndex(CORPUS)

# ---------------------------------------------------------------------------
# Planner: research question -> sub-questions by aspect
# ---------------------------------------------------------------------------

ASPECTS: dict[str, dict] = {
    "cost": {
        "keywords": ["cost", "price", "budget", "funding", "expensive",
                     "spend", "spending", "money", "pay", "fee", "charge"],
        "template": "What does it cost, and how is it funded? ({topic})",
    },
    "timeline": {
        "keywords": ["when", "timeline", "launch", "start", "deadline",
                     "schedule", "date", "open", "opening", "finish"],
        "template": "What is the timeline and key dates? ({topic})",
    },
    "capacity": {
        "keywords": ["capacity", "output", "size", "scale", "generation",
                     "range", "visits", "how many", "how much"],
        "template": "What is the capacity, scale, or output? ({topic})",
    },
    "benefits": {
        "keywords": ["benefit", "advantage", "impact", "emission", "save",
                     "saving", "savings", "improve", "gain"],
        "template": "What are the benefits and measurable impact? ({topic})",
    },
    "risks": {
        "keywords": ["risk", "challenge", "downside", "problem", "concern",
                     "delay", "failure", "issue"],
        "template": "What are the risks, problems, and concerns? ({topic})",
    },
    "eligibility": {
        "keywords": ["eligible", "join", "membership", "qualify", "who can",
                     "resident", "member"],
        "template": "Who can take part, and what are the eligibility rules? ({topic})",
    },
    "comparison": {
        "keywords": ["compare", "comparison", "versus", "vs", "difference",
                     "better", "cheaper"],
        "template": "How does it compare with the alternatives? ({topic})",
    },
    "performance": {
        "keywords": ["performance", "result", "results", "efficiency",
                     "reliable", "satisfaction", "productivity", "work"],
        "template": "What do measured results say about performance? ({topic})",
    },
}


def topic_phrase(question: str) -> str:
    """Crude topic label: the question's content words, capped."""
    words = tokens(question)
    return " ".join(words[:8]) if words else question


def plan(question: str) -> list[dict]:
    """Decompose a research question into aspect sub-questions.

    Deterministic and explainable: an aspect fires when one of its
    keywords appears in the question. If no aspect fires, the planner
    falls back to overview + evidence + gaps, and says so in the trace.
    """
    q = " " + question.lower() + " "
    topic = topic_phrase(question)
    subqs: list[dict] = []
    for aspect, spec in ASPECTS.items():
        hits = [k for k in spec["keywords"] if k in q]
        if hits:
            subqs.append({
                "aspect": aspect,
                "question": spec["template"].format(topic=topic),
                "triggered_by": hits,
                "search_query": topic + " " + " ".join(spec["keywords"]),
            })
    if not subqs:
        subqs = [
            {"aspect": "overview",
             "question": f"What is it and what is its current status? ({topic})",
             "triggered_by": ["fallback: no aspect keyword matched"],
             "search_query": question},
            {"aspect": "evidence",
             "question": f"What evidence exists, and from which sources? ({topic})",
             "triggered_by": ["fallback"],
             "search_query": question + " report results"},
            {"aspect": "gaps",
             "question": f"What is unknown or disputed? ({topic})",
             "triggered_by": ["fallback"],
             "search_query": question + " risk concern delay"},
        ]
    return subqs


# ---------------------------------------------------------------------------
# Evidence extraction
# ---------------------------------------------------------------------------

def best_sentence(source: Source, query: str) -> tuple[str, float]:
    q = Counter(tokens(query))          # repeated words weigh more
    best, best_score = "", 0.0
    for sent in sentences(source.text):
        st = set(tokens(sent))
        if not st:
            continue
        score = (sum(q[t] for t in st)
                 / math.sqrt(sum(q.values()) * len(st))) if q else 0.0
        if score > best_score:
            best, best_score = sent, score
    return best, round(best_score, 4)


def gather_evidence(subqs: list[dict], top_k: int = 3) -> list[dict]:
    evidence: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for sub in subqs:
        for sid, score in INDEX.search(sub["search_query"], top_k=top_k):
            aspect_words = " ".join(
                ASPECTS.get(sub["aspect"], {}).get("keywords", []))
            sent, sent_score = best_sentence(
                SOURCE_BY_ID[sid],
                (aspect_words + " ") * 3 + sub["search_query"])
            key = (sid, sent)
            if not sent or key in seen:
                continue
            seen.add(key)
            evidence.append({
                "aspect": sub["aspect"],
                "source_id": sid,
                "source_title": SOURCE_BY_ID[sid].title,
                "sentence": sent,
                "doc_score": score,
                "sentence_score": sent_score,
                "citation": f"[{sid}]",
            })
    return evidence


# ---------------------------------------------------------------------------
# Numbers, dates, and conflict detection
# ---------------------------------------------------------------------------

NUMBER_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(million dollars|dollars per kilometre|dollars|"
    r"mw|percent|households|tonnes|kilometres|visits|buses|residents|"
    r"workers|managers|minutes|years|days)?",
    re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\s+(20\d\d)\b", re.IGNORECASE)
MONTHS = {m: i + 1 for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"])}


def extract_numbers(text: str) -> list[dict]:
    out = []
    for m in NUMBER_RE.finditer(text):
        unit = (m.group(2) or "").lower()
        if not unit:      # bare numbers (years, counts without unit) skipped
            continue
        out.append({"value": float(m.group(1)), "unit": unit,
                    "raw": m.group(0).strip()})
    return out


def extract_dates(text: str) -> list[dict]:
    return [{"month": MONTHS[m.group(1).lower()], "year": int(m.group(2)),
             "raw": m.group(0)} for m in DATE_RE.finditer(text)]


def detect_conflicts(evidence: list[dict]) -> list[dict]:
    """Flag evidence pairs that disagree on a number or a date.

    A pair counts as a conflict only when the sentences share context
    (at least two content words, or the same aspect) AND carry the
    same unit with different values, or both carry month-year dates
    in a start/open/launch context with different values.
    """
    conflicts: list[dict] = []
    seen_pairs: set[tuple] = set()
    for i, a in enumerate(evidence):
        for b in evidence[i + 1:]:
            if a["source_id"] == b["source_id"]:
                continue
            shared = set(tokens(a["sentence"])) & set(tokens(b["sentence"]))
            same_context = len(shared) >= 2 or a["aspect"] == b["aspect"]
            if not same_context:
                continue
            # numeric conflicts
            for na in extract_numbers(a["sentence"]):
                for nb in extract_numbers(b["sentence"]):
                    if na["unit"] == nb["unit"] and na["value"] != nb["value"]:
                        key = tuple(sorted([
                            (a["source_id"], na["raw"]),
                            (b["source_id"], nb["raw"])]))
                        if key in seen_pairs:
                            continue
                        seen_pairs.add(key)
                        conflicts.append({
                            "type": "numeric",
                            "unit": na["unit"],
                            "a": {"source_id": a["source_id"], "value": na["raw"],
                                  "sentence": a["sentence"]},
                            "b": {"source_id": b["source_id"], "value": nb["raw"],
                                  "sentence": b["sentence"]},
                            "shared_context": sorted(shared)[:6],
                        })
            # date conflicts in a start/open context
            ctx = ("start", "open", "launch", "begin", "slipped")
            if any(c in a["sentence"].lower() for c in ctx) and \
               any(c in b["sentence"].lower() for c in ctx):
                for da in extract_dates(a["sentence"]):
                    for db in extract_dates(b["sentence"]):
                        if (da["month"], da["year"]) != (db["month"], db["year"]):
                            key = tuple(sorted([
                                (a["source_id"], da["raw"]),
                                (b["source_id"], db["raw"])]))
                            if key in seen_pairs:
                                continue
                            seen_pairs.add(key)
                            conflicts.append({
                                "type": "date",
                                "unit": "month-year",
                                "a": {"source_id": a["source_id"], "value": da["raw"],
                                      "sentence": a["sentence"]},
                                "b": {"source_id": b["source_id"], "value": db["raw"],
                                      "sentence": b["sentence"]},
                                "shared_context": sorted(shared)[:6],
                            })
    return conflicts


# ---------------------------------------------------------------------------
# Claim verification: supported / unsupported / conflicting
# ---------------------------------------------------------------------------

def verify_claim(claim: str, top_k: int = 4) -> dict:
    """Grade one claim against the corpus.

    Rules, in order:
    1. Retrieve candidate sources; score every sentence by content-word
       coverage of the claim.
    2. If the claim carries numbers: a high-coverage sentence with the
       same number+unit supports it; a high-coverage sentence with a
       different number in the same unit conflicts with it; otherwise
       it is unsupported.
    3. Without numbers: coverage >= 0.7 supports; a negation flip on
       a high-coverage sentence conflicts; otherwise unsupported.
    """
    claim_tokens = set(tokens(claim))
    claim_numbers = extract_numbers(claim)
    candidates: list[dict] = []
    for sid, _ in INDEX.search(claim, top_k=top_k):
        for sent in sentences(SOURCE_BY_ID[sid].text):
            st = set(tokens(sent))
            coverage = (len(claim_tokens & st) / len(claim_tokens)
                        if claim_tokens else 0.0)
            candidates.append({"source_id": sid, "sentence": sent,
                               "coverage": round(coverage, 4)})
    candidates.sort(key=lambda c: -c["coverage"])
    best = candidates[0] if candidates else None

    verdict, reason = "unsupported", "no sentence covers the claim"
    evidence = best
    if claim_numbers:
        for cand in candidates:
            if cand["coverage"] < 0.35:
                continue
            sent_numbers = extract_numbers(cand["sentence"])
            for cn in claim_numbers:
                same = [n for n in sent_numbers
                        if n["unit"] == cn["unit"] and n["value"] == cn["value"]]
                diff = [n for n in sent_numbers
                        if n["unit"] == cn["unit"] and n["value"] != cn["value"]]
                if same:
                    verdict, evidence = "supported", cand
                    reason = f"number {cn['raw']} matches [{cand['source_id']}]"
                    break
                if diff:
                    verdict, evidence = "conflicting", cand
                    reason = (f"claim says {cn['raw']} but "
                              f"[{cand['source_id']}] says {diff[0]['raw']}")
            if verdict != "unsupported":
                break
    elif best and best["coverage"] >= 0.7:
        neg_claim = bool(re.search(r"\b(not|no|never|free)\b", claim.lower()))
        neg_sent = bool(re.search(r"\b(not|no|never|free)\b",
                                  best["sentence"].lower()))
        if neg_claim != neg_sent and best["coverage"] >= 0.7:
            verdict = "conflicting"
            reason = "negation differs from best evidence sentence"
        else:
            verdict = "supported"
            reason = f"coverage {best['coverage']} from [{best['source_id']}]"
    return {"claim": claim, "verdict": verdict, "reason": reason,
            "evidence": evidence,
            "best_coverage": best["coverage"] if best else 0.0}


# ---------------------------------------------------------------------------
# Report generator + full agent run with trace
# ---------------------------------------------------------------------------

def run_research(question: str, claims: list[str] | None = None) -> dict:
    trace: list[dict] = []
    subqs = plan(question)
    trace.append({"step": "plan",
                  "detail": [f"{s['aspect']}: {s['question']} "
                             f"(triggered by {s['triggered_by']})"
                             for s in subqs]})
    evidence = gather_evidence(subqs)
    trace.append({"step": "search+extract",
                  "detail": [f"{e['aspect']} <- {e['citation']} "
                             f"doc={e['doc_score']} sent={e['sentence_score']}: "
                             f"{e['sentence']}" for e in evidence]})
    conflicts = detect_conflicts(evidence)
    trace.append({"step": "conflict-check",
                  "detail": [f"{c['type']} conflict on {c['unit']}: "
                             f"{c['a']['value']} [{c['a']['source_id']}] vs "
                             f"{c['b']['value']} [{c['b']['source_id']}]"
                             for c in conflicts] or ["no conflicts found"]})
    verdicts = [verify_claim(c) for c in (claims or [])]
    if verdicts:
        trace.append({"step": "claim-verification",
                      "detail": [f"{v['verdict']}: {v['claim']} — {v['reason']}"
                                 for v in verdicts]})
    weak = [s["aspect"] for s in subqs
            if not any(e["aspect"] == s["aspect"] and e["doc_score"] >= 0.15
                       for e in evidence)]
    gaps = [f"No strong source evidence found for aspect '{a}'."
            for a in weak]
    if conflicts:
        gaps.append(f"{len(conflicts)} conflicting figure(s) need a "
                    "primary-source check before quoting.")
    gaps.append("Corpus is a local synthetic simulation; no live web "
                "sources were consulted.")
    trace.append({"step": "gaps", "detail": gaps})

    report = build_report(question, subqs, evidence, conflicts,
                          verdicts, gaps)
    return {"question": question, "sub_questions": subqs,
            "evidence": evidence, "conflicts": conflicts,
            "claim_verdicts": verdicts, "gaps": gaps,
            "trace": trace, "report_markdown": report}


def build_report(question, subqs, evidence, conflicts, verdicts, gaps) -> str:
    sources_used = sorted({e["source_id"] for e in evidence})
    lines = [
        f"# Research report: {question}",
        "",
        "> Local synthetic corpus simulation — invented sources, no live "
        "web research. Citations refer to corpus source IDs.",
        "",
        "## Executive summary",
        "",
        f"Planned {len(subqs)} sub-question(s) "
        f"({', '.join(s['aspect'] for s in subqs)}), gathered "
        f"{len(evidence)} cited evidence sentence(s) from "
        f"{len(sources_used)} source(s), and found "
        f"{len(conflicts)} conflict(s) between sources. "
        "Findings below quote sources verbatim; anything not quoted "
        "is not claimed.",
        "",
        "## Findings by sub-question",
        "",
    ]
    for sub in subqs:
        lines.append(f"### {sub['aspect']}: {sub['question']}")
        ev = [e for e in evidence if e["aspect"] == sub["aspect"]]
        if not ev:
            lines.append("- No evidence found in the corpus.")
        for e in ev:
            lines.append(f"- {e['sentence']} {e['citation']}")
        lines.append("")
    lines += ["## Evidence table", "",
              "| Aspect | Source | Evidence | Doc score |",
              "|---|---|---|---|"]
    for e in evidence:
        lines.append(f"| {e['aspect']} | {e['citation']} "
                     f"{e['source_title']} | {e['sentence']} | "
                     f"{e['doc_score']} |")
    lines += ["", "## Conflicts between sources", ""]
    if not conflicts:
        lines.append("No numeric or date conflicts detected in the "
                     "gathered evidence.")
    for c in conflicts:
        lines.append(f"- **{c['type']} ({c['unit']})**: {c['a']['value']} "
                     f"[{c['a']['source_id']}] vs {c['b']['value']} "
                     f"[{c['b']['source_id']}]")
    if verdicts:
        lines += ["", "## Claim verification", ""]
        for v in verdicts:
            lines.append(f"- **{v['verdict']}** — {v['claim']} "
                         f"({v['reason']})")
    lines += ["", "## Gaps and limits", ""]
    lines += [f"- {g}" for g in gaps]
    lines += ["", "## Sources", ""]
    for sid in sources_used:
        s = SOURCE_BY_ID[sid]
        lines.append(f"- [{sid}] {s.title} ({s.kind}, {s.date}) — "
                     "synthetic source invented for this project")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Labelled evaluation
# ---------------------------------------------------------------------------

TASKS: list[dict] = [
    {"question": "What will the Riverton solar cooperative cost, when "
                 "will construction start, and who can join?",
     "expected_aspects": ["cost", "timeline", "eligibility"],
     "expected_sources": ["S1", "S2", "S4", "S17"],
     "expect_conflict": True},
    {"question": "What are the benefits and risks of the Riverton "
                 "solar cooperative?",
     "expected_aspects": ["benefits", "risks"],
     "expected_sources": ["S1", "S2", "S3"],
     "expect_conflict": False},
    {"question": "How many visits did the Northfield makerspace get, "
                 "and what did it cost to set up?",
     "expected_aspects": ["capacity", "cost"],
     "expected_sources": ["S5", "S7"],
     "expect_conflict": True},
    {"question": "When does the Eastfield makerspace open and what "
                 "is its budget?",
     "expected_aspects": ["timeline", "cost"],
     "expected_sources": ["S6", "S7"],
     "expect_conflict": False},
    {"question": "How do electric buses compare with diesel buses "
                 "on running cost and emissions benefit?",
     "expected_aspects": ["comparison", "cost", "benefits"],
     "expected_sources": ["S8", "S9"],
     "expect_conflict": True},
    {"question": "What are the risks and performance results of the "
                 "electric bus pilot?",
     "expected_aspects": ["risks", "performance"],
     "expected_sources": ["S8", "S9", "S10"],
     "expect_conflict": False},
    {"question": "Does remote work improve productivity performance, "
                 "and what are the risks for junior staff?",
     "expected_aspects": ["performance", "risks"],
     "expected_sources": ["S11", "S12"],
     "expect_conflict": False},
    {"question": "What capacity will the Riverton solar array have "
                 "and how many households will it supply?",
     "expected_aspects": ["capacity"],
     "expected_sources": ["S1", "S2", "S4"],
     "expect_conflict": True},
]

CLAIMS: list[dict] = [
    {"claim": "The Riverton solar array capacity is 2.4 MW",
     "expected": "supported"},
    {"claim": "The Riverton solar array capacity is 5.0 MW",
     "expected": "conflicting"},
    {"claim": "A cooperative share costs 250 dollars",
     "expected": "supported"},
    {"claim": "A cooperative share costs 500 dollars",
     "expected": "conflicting"},
    {"claim": "The makerspace recorded 9400 visits in its first year",
     "expected": "supported"},
    {"claim": "The makerspace recorded 20000 visits in its first year",
     "expected": "conflicting"},
    {"claim": "Electric buses cost 0.42 dollars per kilometre to run",
     "expected": "supported"},
    {"claim": "The city will buy 200 electric buses next year",
     "expected": "unsupported"},
    {"claim": "Remote workers completed 9 percent more tasks per week",
     "expected": "supported"},
    {"claim": "Remote work doubles company revenue",
     "expected": "unsupported"},
    {"claim": "The solar cooperative will pay dividends in the first year",
     "expected": "unsupported"},
    {"claim": "Membership is free for library card holders",
     "expected": "supported"},
    {"claim": "The Eastfield makerspace budget is 240000 dollars",
     "expected": "supported"},
    {"claim": "The battery range is 320 kilometres per charge",
     "expected": "supported"},
    {"claim": "The battery range is 900 kilometres per charge",
     "expected": "conflicting"},
    {"claim": "The cooperative array will supply 620 households",
     "expected": "supported"},
    {"claim": "The cooperative array will supply 5000 households",
     "expected": "conflicting"},
    {"claim": "Residents strongly oppose the solar cooperative",
     "expected": "unsupported"},
]


def evaluate() -> dict:
    aspect_hit = aspect_total = 0
    source_hit = source_total = 0
    conflict_tp = conflict_fp = conflict_fn = 0
    citation_ok = citation_total = 0
    task_rows = []
    for task in TASKS:
        result = run_research(task["question"])
        planned = {s["aspect"] for s in result["sub_questions"]}
        found_sources = {e["source_id"] for e in result["evidence"]}
        a_hit = len(planned & set(task["expected_aspects"]))
        s_hit = len(found_sources & set(task["expected_sources"]))
        aspect_hit += a_hit
        aspect_total += len(task["expected_aspects"])
        source_hit += s_hit
        source_total += len(task["expected_sources"])
        found_conflict = bool(result["conflicts"])
        if found_conflict and task["expect_conflict"]:
            conflict_tp += 1
        elif found_conflict and not task["expect_conflict"]:
            conflict_fp += 1
        elif not found_conflict and task["expect_conflict"]:
            conflict_fn += 1
        for e in result["evidence"]:
            citation_total += 1
            if e["sentence"] in SOURCE_BY_ID[e["source_id"]].text:
                citation_ok += 1
        task_rows.append({
            "question": task["question"],
            "planned_aspects": sorted(planned),
            "expected_aspects": task["expected_aspects"],
            "sources_found": sorted(found_sources),
            "expected_sources": task["expected_sources"],
            "conflicts_found": len(result["conflicts"]),
            "expect_conflict": task["expect_conflict"],
        })

    claim_rows = []
    claim_correct = 0
    supported_predicted = supported_correct = 0
    for item in CLAIMS:
        v = verify_claim(item["claim"])
        ok = v["verdict"] == item["expected"]
        claim_correct += ok
        if v["verdict"] == "supported":
            supported_predicted += 1
            supported_correct += item["expected"] == "supported"
        claim_rows.append({**item, "predicted": v["verdict"],
                           "reason": v["reason"], "correct": ok})

    def ratio(a, b):
        return round(a / b, 4) if b else 0.0

    return {
        "corpus": {"sources": len(CORPUS),
                   "note": "original synthetic corpus, local simulation, "
                           "no live web"},
        "tasks": len(TASKS),
        "subquestion_coverage": ratio(aspect_hit, aspect_total),
        "source_recall": ratio(source_hit, source_total),
        "conflict_detection": {
            "precision": ratio(conflict_tp, conflict_tp + conflict_fp),
            "recall": ratio(conflict_tp, conflict_tp + conflict_fn),
            "tp": conflict_tp, "fp": conflict_fp, "fn": conflict_fn,
        },
        "citation_correctness": ratio(citation_ok, citation_total),
        "claims": len(CLAIMS),
        "claim_verdict_accuracy": ratio(claim_correct, len(CLAIMS)),
        "claim_support_precision": ratio(supported_correct,
                                         supported_predicted),
        "task_rows": task_rows,
        "claim_rows": claim_rows,
    }


def main() -> None:
    metrics = evaluate()
    example = run_research(
        TASKS[0]["question"],
        claims=["The Riverton solar array capacity is 2.4 MW",
                "The Riverton solar array capacity is 5.0 MW",
                "Residents strongly oppose the solar cooperative"])
    print("=== Research Agent (local synthetic corpus, no live web) ===")
    print(f"Sub-question coverage : {metrics['subquestion_coverage']}")
    print(f"Source recall         : {metrics['source_recall']}")
    print(f"Conflict precision    : "
          f"{metrics['conflict_detection']['precision']}  "
          f"recall {metrics['conflict_detection']['recall']}")
    print(f"Citation correctness  : {metrics['citation_correctness']}")
    print(f"Claim verdict accuracy: {metrics['claim_verdict_accuracy']}")
    print(f"Claim support precision: {metrics['claim_support_precision']}")
    print()
    print(example["report_markdown"])

    out = Path(__file__).resolve().parent.parent / "outputs"
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out / "examples.json").write_text(
        json.dumps({"example_run": example}, indent=2) + "\n",
        encoding="utf-8")
    (out / "report.md").write_text(example["report_markdown"],
                                   encoding="utf-8")
    print(f"Wrote {out}/metrics.json, examples.json, report.md")


if __name__ == "__main__":
    main()
