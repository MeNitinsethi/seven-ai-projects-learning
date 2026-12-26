# Project 2 — Inbox Action Summariser

Turn a pile of emails into a short daily digest: what is urgent, what
needs action, and what is only for your information — with owners and
deadlines extracted, not invented.

Python standard library only. No paid APIs, no API keys, and **no real
inbox access**: the demo runs on original synthetic emails invented for
this project. The same code accepts your own email text or dictionaries
and runs entirely on your machine.

## What it does

- **Parses** email dictionaries or simple `From:/Subject:` header text.
- **Classifies** each email into security, finance, meeting, hr, support,
  project, newsletter, or general, using weighted keyword evidence from
  the subject, body, and sender — with the scores exposed.
- **Grades priority** (urgent / high / normal / low) from urgency
  language, deadline distance, category, and whether the action is
  yours. Every grade lists its reasons.
- **Extracts action items** with owner and deadline:
  “Priya to send the launch report by Friday” →
  owner `Priya`, deadline `2027-01-01` (reference date 2026-12-28).
  “Please pay…” and bare imperatives are owned by `You`; “I will…”
  is owned by the sender.
- **Parses deadlines**: today, tomorrow, weekdays, `30 December 2026`,
  ISO dates, “within three days”, “end of week”.
- **Summarises extractively**: the summary is built from the email's own
  sentences, and the source sentences are returned alongside it, so
  nothing in the summary can be a hallucination.
- **Flags reply-needed** (confirm / respond / RSVP / direct questions),
  while respecting “no reply needed”.
- **Groups threads** by normalised subject and **removes near-duplicates**
  by body similarity before building the digest.
- **Renders a daily digest** grouped Urgent / Action / FYI.

## Run it

```bash
cd project-02-inbox-action-summariser
python3 code/inbox_action_summariser.py
python3 -m unittest discover -s code -v
```

The demo evaluates the labelled synthetic set, prints the metrics and a
sample digest, and writes `outputs/metrics.json` and
`outputs/examples.json`.

## Evaluation (measured, not claimed)

26 invented, deliberately legible emails with hand labels for category,
priority, action items (keyword + owner + deadline), and a key sentence
the summary should contain. Reference date fixed at Monday 2026-12-28.

| Metric | Result |
|---|---|
| Category accuracy | **0.9615** (25/26) |
| Priority accuracy | **1.0000** (26/26) |
| Action extraction precision | **0.8095** |
| Action extraction recall | **0.9444** |
| Action extraction F1 | **0.8718** |
| Deadline accuracy | **1.0000** (14/14 dated actions) |
| Summary key-sentence hit rate | **0.9615** (25/26) |

These numbers measure transparent rules on clean synthetic mail. They do
**not** prove performance on a real inbox, where shorthand, forwarded
threads, quoted history, and organisation-specific vocabulary dominate.

## What failed

- **Implicit requests are missed.** “It would be great if someone could
  look at the project notes…” contains a real action with no owner, and
  the extractor returns nothing. This is the single recall failure, and
  it is the most common shape of real workplace requests.
- **Other people's commitments become false positives.** Sentences like
  “Recruitment will confirm the start date…” and “We must reschedule…”
  are extracted as action items although the labels did not ask for
  them. Precision (0.81) is the price of catching explicit requests.
- **One word can hijack the category.** A thank-you note mentioning
  “workshop notes” is classified as a meeting, and the summary scorer's
  thank-you penalty then drops the key sentence. Both failures are the
  same email, kept in the set on purpose.
- **Vague deadlines stay vague.** “Sometime soon” correctly yields no
  deadline — honest, but a real assistant would need to ask.
- **“Next Friday” is ambiguous.** The parser chooses the nearer Friday
  and documents the choice; writers do not all mean the same thing.

## Privacy boundary

Email is among the most sensitive data a person has. This project never
connects to a mailbox, never sends text anywhere, and ships only
invented sample mail. If you adapt it, keep it local: the moment inbox
text leaves the machine, consent, retention, and access control become
the project.

## Interview angle

- *Why extractive summaries?* Because every summary sentence can be
  traced to a source sentence. For action extraction, auditability
  beats fluency.
- *How do you evaluate extraction?* Labelled actions matched on keyword
  and owner, reported as precision/recall — a single accuracy number
  would hide the false-positive cost.
- *What breaks first in production?* Implicit requests, quoted thread
  history being re-extracted as new actions, and deadline expressions
  outside the grammar. Each needs either a model or a clarification
  step, and both need the privacy design first.
