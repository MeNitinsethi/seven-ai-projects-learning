# Learning notes — Inbox Action Summariser

## The core lesson

An inbox assistant is an extraction problem wearing a summarisation
costume. The summary is the easy part; the value is in the structured
fields — category, priority, owner, deadline, reply-needed — and each
field needs its own evaluation. A fluent paragraph that drops the
deadline is worse than an ugly list that keeps it.

## Design choices and why

- **Rules before models.** Weighted keywords and sentence patterns make
  every decision inspectable: category scores and priority reasons are
  returned with each result. When the system is wrong, you can point at
  the exact word that caused it.
- **Extractive summary with sources.** Summary sentences are copied from
  the email and returned as `summary_sources`. Hallucination is
  impossible by construction; the failure mode moves to *selection*,
  which the key-sentence hit rate measures.
- **Owner inference is a ladder.** Explicit “Owner:” first, then named
  subject (“Priya to send…”), then “I will” → sender, “we need to” →
  Team, “please…” / imperative → You. The first version missed the
  “please” rung and left most actions Unassigned; the evaluation caught
  it immediately, which is what the evaluation is for.
- **Deadlines need a reference date.** “By Friday” is meaningless
  without one. Fixing the reference date in the demo makes every result
  reproducible and every test stable.
- **Duplicates before digest.** Thread grouping by normalised subject
  plus body-similarity deduplication stops the same invoice appearing
  three times in the morning digest.

## What the numbers taught

- Priority accuracy hit 1.0000 only after deadline weights were tuned
  (today must outrank tomorrow; “within 3 days” alone should not make
  mail high priority). A perfect score after tuning on the same set is
  a warning, not a trophy — the set is now partly memorised by the
  rules.
- Precision (0.81) lagged recall (0.94): the extractor would rather
  surface a commitment than miss a request. For a digest that trade-off
  is defensible; for auto-creating tasks it would not be.
- The two summary/category failures came from one email. Small sets
  concentrate failure; report per-email failures, not just averages.

## Failure modes to carry forward

1. Implicit requests (“it would be great if someone could…”) — the
   biggest real-world gap, and the honest argument for adding a model
   later, behind the privacy boundary.
2. Quoted history in replies being re-extracted as fresh actions.
3. Deadline grammar gaps (“before the client call”, “EOD Friday”,
   time zones).
4. Category hijack by a single strong keyword (“workshop”).

## Reuse in later projects

Project 3 (PDF Q&A) reuses the extractive-with-sources discipline.
Project 4 (Research Agent) reuses the grading-with-reasons pattern:
every judgement ships with the evidence that produced it.
