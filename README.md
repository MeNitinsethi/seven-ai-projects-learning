# Seven AI Projects — A Learning Series

Seven practical AI projects, built one by one in a single repository by
Nitin Sethi / Unwrapping AI. The purpose is learning by building: each
project is small enough to read end to end, uses original code and original
sample data, and is measured — including what failed — before the next
project starts.

Rules for the whole series:

- **Python end to end, standard library first.** No paid APIs and no API
  keys are required. If a later project ever needs an optional external
  service, the free local path stays the default and the cost is stated.
- **Real metrics, honest limits.** Every project ships an evaluation with
  held-out or deliberately hard cases, and its README states what the
  numbers do *not* prove.
- **Original work only.** Code, sample data, and explanations are written
  for this series. Nothing is copied from tutorials, carousels, or guides.
- **Privacy by design.** Projects that touch personal data (writing
  samples, inbox text, voice, camera) run locally on the user's own data,
  with consent, and say so plainly.
- **Interview angle.** Each project ends with the questions an interviewer
  would ask about it, and how the built system answers them.

## Roadmap

| # | Project | What it teaches | Status |
|---|---|---|---|
| 1 | [Writing Style Assistant](project-01-writing-style-assistant/) | Style profiles from your own samples, explainable scoring, concrete edit suggestions, rule-based rewrite, held-out author identification | Built |
| 2 | [Inbox Action Summariser](project-02-inbox-action-summariser/) | Turning message threads into decisions, owners, and deadlines; extraction evaluation; privacy boundaries | Built |
| 3 | PDF Question Answering with Citations | PDF text extraction, chunking, retrieval, cited answers, refusal when the document does not say | Planned |
| 4 | Research Agent | Planning, tool choice, source grading, step budgets, and a trace you can audit | Planned |
| 5 | Voice Command Assistant | Speech in, intent routing, spoken replies, latency and failure handling | Planned |
| 6 | Gesture Classifier | Collecting your own labelled examples, training a small classifier, confusion-matrix honesty | Planned |
| 7 | Zero-Code App Builder | Generating a working app from a plain-language spec, then testing what was generated | Planned |

See [ROADMAP.md](ROADMAP.md) for the build order logic and the comparison
rules that keep the series honest.

## Project 1 results (measured, not claimed)

Four invented writers with deliberately different surface habits
(formal analyst, casual creator, terse engineer, warm teacher), five
training samples and four held-out texts each:

- Held-out author identification: **16/16 correct** — a ceiling result on
  synthetic, deliberately distinct styles, not a promise about real writers.
- Mean style-match score: **71.5** for a writer's own held-out text vs
  **43.2** against other writers' profiles (28.2-point separation).
- On four deliberately mismatched drafts, the expected suggestion category
  was raised **4/4**, and the rule-based rewrite improved the score
  **4/4** — but only by +1.4 to +7.6 points where the gap was structural.
  Surface rules cannot fix sentence architecture; the project README
  shows the weak rewrites instead of hiding them.

## Project 2 results (measured, not claimed)

26 invented, deliberately legible emails with hand labels; reference
date fixed at 2026-12-28. No real inbox was accessed.

- Category accuracy **0.9615** (25/26), priority accuracy **1.0000**
  (26/26, after tuning deadline weights on this same set — a ceiling,
  not a promise).
- Action extraction precision **0.8095**, recall **0.9444**: explicit
  requests are caught, other people's commitments become false
  positives, and the one implicit request (“it would be great if
  someone could…”) is missed entirely.
- Deadline accuracy **14/14** on dated actions; summary key-sentence
  hit rate **25/26**. Summaries are extractive, with source sentences
  returned, so they cannot hallucinate — they can only select badly,
  and once they did.

## Run Project 2

```bash
cd project-02-inbox-action-summariser
python3 code/inbox_action_summariser.py
python3 -m unittest discover -s code -v
```

## Run Project 1

```bash
cd project-01-writing-style-assistant
python3 code/writing_style_assistant.py
python3 -m unittest discover -s code -v
```

Python 3 standard library only. The demo learns the four profiles, runs
the held-out evaluation, checks one mismatched draft, and writes
`outputs/metrics.json` and `outputs/examples.json` inside the project.
