# Project 7 — Zero-Code App Builder

Describe an app in one sentence; get back one self-contained HTML file
that actually works — add, edit, delete, search, filter, sort, totals,
CSV export — with data stored in your browser. Pure Python standard
library generator, no APIs, no network, no build step.

**Scope, stated plainly:** this is a deterministic template-and-rules
generator, not a language model and not a hosting platform. Generated
apps are single-user and single-browser (`localStorage`). Requests for
login/accounts, payments, cloud sync, multi-user, deployment, or app
stores are **refused with an explanation**, not faked with a login form
that stores passwords in the browser.

```text
prompt -> parse (template, fields, features, theme)
       -> app schema (JSON you can inspect)
       -> single-file HTML/CSS/JS (localStorage, no external resources)
       -> validate the generated file (labels, features, escaping)
```

## What it does

- **12 templates** inferred from prompt keywords: expense, habit,
  inventory, notes, task, workout, book, contact, recipe, job
  applications, plant care, subscriptions — plus a generic tracker
  fallback for unseen domains.
- **Custom fields**: "with fields name, email, age, visit date, notes"
  parses the list and infers types (email/number/date/textarea/select/
  checkbox) from field names.
- **Features** from keywords or template defaults: CRUD always;
  search, filter, sort, stats (count + numeric totals), CSV export,
  dark-mode toggle. Opt-outs work: "no export" removes it.
- **Themes**: blue/green/purple/orange/teal/pink/red/dark from colour
  words in the prompt.
- **Generated app**: accessible labels on every field, `aria-live`
  status announcements, required/number/email validation, edit and
  delete per record, one seed sample record, responsive layout.
- **XSS-safe by construction**: the generated JavaScript contains no
  `innerHTML` at all; every user value is rendered with `textContent`.
  Titles and schema JSON are escaped before embedding.

## Run it

```bash
python3 code/app_builder.py          # evaluation + 3 sample apps
python3 -m unittest discover -s code -v
```

Open any file in `outputs/sample-apps/` in a browser — it works
offline, with no server.

```python
from app_builder import build_app
schema, page = build_app(
    "Build a purple expense tracker with search, stats and export")
open("my-app.html", "w").write(page)
```

## Measured results

20 labelled prompts, 5 unsupported prompts, 3 vague prompts, 6 harder
probe prompts, 3 generated sample apps:

- Template accuracy **1.0000**, theme accuracy **1.0000**, feature
  precision/recall **1.0000** on the labelled set — a ceiling: the
  routing rules were fixed against this set (see below), so treat it
  as "the rules now cover these phrasings", not generalisation.
- Harder probes (not tuned against): **0.8333** (5/6). "Track my
  water intake every day" routes to the generic tracker, not habit —
  keyword routing has no notion of intent. Unseen domains (clinic
  appointments, fishing trips, rental properties) all land on the
  generic tracker with generic fields: usable, not tailored.
- Unsupported requests refused **5/5**; vague prompts clarified
  **3/3** ("Make an app" gets questions, not a random tracker).
- Generated-HTML checks **all pass** on 3/3 sample apps: doctype,
  escaped title, no external resources, no `innerHTML`, labels for
  every field, aria-live status, every requested feature present,
  CRUD controls present. The generated JavaScript also passes
  `node --check`.
- Security probe: a prompt titled `<script>alert(1)</script>` produces
  a page where that string appears only escaped (`&lt;script&gt;` in
  HTML, `\u003cscript\u003e` in the embedded schema JSON).

## What failed, and the fix

First evaluation run scored template accuracy **0.7500**. Three real
bugs, all in routing:

1. The generic template's keyword "tracker" (7 chars) outvoted
   specific keywords like "habit" (5) and "task" (4) under
   longest-match scoring. Fix: the generic tracker is a fallback
   only, never a competitor.
2. "Subscription tracker showing totals" and "Notes journal with
   sort" were classified *vague* by a ≤4-words rule. Fix: short is
   only vague when nothing trackable is named.
3. "Expense tracker, orange, with dark mode" lost its theme because
   the colour matcher required spaces around the word and the prompt
   had commas. Fix: word-boundary matching.

After the fixes the labelled set is 20/20 — which is exactly why the
harder probe set exists and is reported separately.

## Honest limits

- Keyword routing, not understanding. Synonyms outside the keyword
  lists fall back to the generic tracker.
- Custom fields only parse from explicit "with fields a, b, c" lists;
  fields described in prose are ignored.
- "Stats" means counts and totals. There are no charts, despite
  prompts saying "dashboard".
- Data lives in one browser's `localStorage`. Clearing site data
  deletes it; CSV export is the only backup. No sync, no sharing,
  no accounts — by refusal, not by omission.
- One entity per app. No relations, no multi-screen flows, no file
  uploads.

## Interview angle

- *How do you test generated code?* Validate the artifact, not the
  generator's intentions: structural checks on the HTML, feature
  presence, label coverage, syntax check, and a hostile-input probe.
- *Where is the XSS boundary?* User data never becomes markup:
  `textContent`-only rendering, escaped titles, escaped embedded
  JSON. The absence of `innerHTML` is grep-able.
- *What do you refuse to generate, and why?* Anything whose honest
  version needs a server. A fake login form is worse than a refusal.
- *Template vs LLM generation?* Templates are predictable, testable,
  and free; they cap out at known shapes. The schema layer is where
  an LLM could later slot in — generating a schema, not raw code,
  keeps the validation story intact.
