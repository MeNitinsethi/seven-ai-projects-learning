# Project 4 — Research Agent

A research agent you can audit: it plans sub-questions, searches
sources, extracts cited evidence, verifies claims, flags conflicts
between sources, and writes a report — with a trace of every step.
Pure Python standard library. No paid APIs, no API keys, no network.

**Scope, stated plainly:** this is a *local corpus simulation*, not
web research. The 18 sources are original, invented, synthetic
documents (a fictional solar cooperative, library makerspace, bus
pilot, and remote-work study), including deliberate disagreements
between sources. Nothing here is a real-world fact. The mechanics —
planning, retrieval, evidence grading, conflict detection, cited
reporting — are the project; a production version would swap the
corpus for a real search index and keep the same trace discipline.

## What it does

- **Plans**: decomposes a research question into aspect sub-questions
  (cost, timeline, capacity, benefits, risks, eligibility, comparison,
  performance) using explainable keyword triggers. If no aspect
  fires, it falls back to overview / evidence / gaps and says so.
- **Searches**: TF-IDF cosine over the corpus, one search per
  sub-question, with aspect keywords weighted into sentence choice.
- **Extracts evidence**: the best verbatim sentence per source, each
  carrying a `[S#]` citation that can be checked character for
  character against the source text.
- **Verifies claims**: grades a claim **supported**, **unsupported**,
  or **conflicting**. Numeric claims must match a number+unit in a
  covering sentence; a different number in the same unit is a
  conflict, not a shrug.
- **Detects conflicts**: evidence pairs from different sources that
  share context but disagree on a number (same unit, different
  value) or on a start/open date.
- **Reports**: executive summary, findings by sub-question, evidence
  table, conflicts, claim verdicts, gaps and limits, source list —
  generated as Markdown (`outputs/report.md`).
- **Traces**: plan triggers, per-aspect evidence scores, conflict
  decisions, claim reasons, and gaps are logged step by step.

## Run it

```bash
cd project-04-research-agent
python3 code/research_agent.py
python3 -m unittest discover -s code -v
```

The demo evaluates the labelled tasks and claims, prints an example
report, and writes `outputs/metrics.json`, `outputs/examples.json`,
and `outputs/report.md`.

Example (abridged from `outputs/report.md`):

```text
Q: What will the Riverton solar cooperative cost, when will
   construction start, and who can join?

cost:        2.3 million dollars [S2] vs 1.8 million dollars [S1]
timeline:    start March 2027 [S1] vs start June 2027 [S2]
eligibility: Membership is open to any Riverton resident... [S1]

Conflicts: numeric (million dollars) and date (month-year),
both flagged instead of silently picking one figure.
```

## Evaluation (measured, not claimed)

8 hand-labelled research tasks (expected aspects, expected sources,
whether a conflict exists in the evidence) and 18 hand-labelled
claims (supported / unsupported / conflicting) against the synthetic
corpus.

| Metric | Result |
|---|---|
| Sub-question coverage | **1.0000** (all expected aspects planned) |
| Source recall | **0.9048** (19/21 expected sources in evidence) |
| Conflict detection precision | **0.8000** (4 TP, 1 FP) |
| Conflict detection recall | **1.0000** (4/4 conflict tasks flagged) |
| Citation correctness | **1.0000** (every cited sentence verbatim in its source) |
| Claim verdict accuracy | **1.0000** (18/18) |
| Claim support precision | **1.0000** (no false "supported") |

Read the perfect numbers as ceilings: the corpus, tasks, and claims
were written together, thresholds were tuned while building (the
non-numeric support threshold moved from 0.55 to 0.70 after a false
"supported" — see below), and synthetic sources use consistent
vocabulary that real web text does not.

## What failed

- **A false "supported" verdict.** "Residents strongly oppose the
  solar cooperative" initially graded *supported* at 0.60 coverage
  because *residents / solar / cooperative* matched the survey
  sentence, although *oppose* appears nowhere. Raising the
  non-numeric threshold to 0.70 fixed this case; a paraphrased true
  claim with fresh vocabulary would now be graded *unsupported* —
  the trade-off is documented, not solved.
- **One conflict false positive.** On the benefits/risks task the
  detector flags a numeric disagreement that is not a real
  contradiction in context (different quantities, same unit).
  Same-unit + shared-context is necessary but not sufficient;
  entity-level matching would be the next step.
- **Source recall is not perfect.** Two expected sources (the board
  minutes S4 in both solar tasks) never enter the top-3 evidence,
  so the agent reports the 3.1 MW press figure and the 2.4 MW
  feasibility figure as an unresolved conflict without surfacing
  the source that resolves it. Retrieval depth is a real limit.
- **The planner only sees its eight aspects.** A question about
  governance, history, or ethics gets the generic fallback plan.
  Keyword triggers are auditable, but they are not understanding.
- **No source-quality grading yet.** A press release and a board
  minute weigh the same in conflict reporting; the report flags
  disagreement but cannot adjudicate it.

## Honest limits

- Local synthetic corpus only — **not web research**. No browsing,
  no real sources, no freshness, no source credibility model.
- Extractive findings: the agent quotes, it does not synthesise.
  That prevents fabricated citations and also prevents real
  analysis across sources.
- Conflict detection covers numbers with units and month-year dates
  in start/open contexts. Qualitative contradictions ("residents
  support" vs "residents oppose") are not detected.
- Claim verification is coverage + number matching, not entailment.
  It will miss paraphrases and can be fooled by sentences that share
  words but assert something else.

## Interview angle

- *How do you stop a research agent hallucinating citations?*
  Extractive evidence with verbatim checks, a citation-correctness
  metric, and gaps stated instead of filled.
- *How do you handle sources that disagree?* Detect numeric/date
  conflicts explicitly, report both figures with citations, and
  mark resolution as a gap — never silently average or pick one.
- *Why a trace?* Every plan trigger, score, and verdict reason is
  logged, so a wrong report can be debugged to the exact step.
- *What breaks first on the real web?* Vocabulary mismatch in
  planning and claim coverage, source-quality differences, and
  qualitative contradictions — in that order.
