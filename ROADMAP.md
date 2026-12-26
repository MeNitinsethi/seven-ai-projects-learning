# Roadmap — Seven AI Projects

## Why this order

The order moves from text you own, to documents, to agents, to senses,
to generation — each project reuses a skill from an earlier one:

1. **Writing Style Assistant** — measurement first: profiles, scoring,
   evaluation design. Everything later depends on being able to measure.
2. **Inbox Action Summariser** — extraction under privacy constraints:
   decisions, owners, deadlines, and what must never leave the machine.
3. **PDF Question Answering with Citations** — retrieval and grounded
   answers over a real document format, with refusal when evidence is weak.
4. **Research Agent** — planning and tool choice on top of the retrieval
   and grading skills from Projects 2–3, with an auditable trace.
5. **Voice Command Assistant** — a new input/output channel: intent
   routing, latency, and graceful failure when speech is misheard.
6. **Gesture Classifier** — a new data type: collect and label your own
   examples, train a small model, report the confusion matrix honestly.
7. **Zero-Code App Builder** — generation plus verification: produce an
   app from a spec, then test what was actually produced.

## Rules every project follows

- One project at a time. A project is "Built" only when its code, tests,
  metrics, examples, README, and learning notes are in the repository.
- Python end to end, standard library first, zero paid APIs by default.
  Any optional external service must be labelled with its cost and must
  not be required to run the demo or the tests.
- Original code and original sample data. Inspiration is fine; copying
  text, design, order, or guides from other creators is not.
- Every project reports: what was built, the evaluation design, the
  measured results, **what failed**, the honest limits, and the interview
  angle.
- Personal-data projects (1, 2, 5, 6) run locally on the user's own data
  with consent. No sample data from real people is committed.
- Perfect scores on synthetic data are labelled as ceilings of the test,
  never as production claims.

## Status

| # | Project | Status |
|---|---|---|
| 1 | Writing Style Assistant | Built |
| 2 | Inbox Action Summariser | Built |
| 3 | PDF Question Answering with Citations | Built |
| 4 | Research Agent | Built |
| 5 | Voice Command Assistant | Built |
| 6 | Gesture Classifier | Built |
| 7 | Zero-Code App Builder | Built |

All seven projects are built. Series complete.
