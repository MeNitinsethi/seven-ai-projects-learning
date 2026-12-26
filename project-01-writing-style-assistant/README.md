# Project 1 — Writing Style Assistant

Learn a measurable style profile from a writer's own sample texts, score
how closely a new draft matches it, get concrete edit suggestions, and
produce a transparent rule-based rewrite. Python standard library only,
no API keys, everything runs locally.

## What this is — and is not

This is a **style assistant**, not a writing clone. It measures surface
habits — sentence length, punctuation, contractions, pronouns, function
words, repeated phrases, tone markers — and nudges a draft toward those
habits with rules you can read. It does not understand meaning, it does
not guarantee anyone would mistake the output for the original writer,
and it must only be used on the writer's own samples, with their consent.
Your samples never leave your machine.

## How it works

1. **Learn a profile** (`learn_profile`): from a few sample texts, compute
   average sentence length and spread, average word length, type-token
   ratio, punctuation per 100 words, contraction rate, first/second
   person rates, question/exclamation rates, formal/casual/warm marker
   rates, function-word frequencies, and repeated signature phrases.
   Samples under 30 words are rejected as too thin to learn from.
2. **Score a draft** (`score_draft`): eight weighted components
   (sentence length 18%, function words 16%, punctuation 12%,
   contractions 12%, pronouns 12%, tone markers 12%, signature phrases
   10%, word length 8%), each 0–1, combined into an explainable 0–100
   score with the full breakdown shown.
3. **Suggest edits** (`suggest_edits`): every suggestion names the
   measured gap behind it — for example, "draft 8.6 contractions/100
   words, profile 0.0" — so you can disagree with it intelligently.
4. **Rewrite** (`rewrite_in_style`): transparent surface rules only —
   contract or expand phrases, replace exclamations the profile never
   uses, swap register markers (therefore → so, stuff → material), split
   over-long sentences, and optionally add a warm teaching frame. Every
   change is listed, the draft is re-scored, and the rewrite never
   invents new claims. Read it before using it.
5. **Identify** (`identify_author`): score a text against several
   profiles and report the closest match with its margin.

## Evaluation (measured)

Four invented writers with deliberately different habits — formal
analyst, casual creator, terse engineer, warm teacher — five training
samples and four held-out texts each. All sample text is original and
synthetic; no real person's writing is used.

| Check | Result |
|---|---|
| Held-out author identification | **16/16 correct (accuracy 1.00)** |
| Mean own-style score | **71.5 / 100** |
| Mean other-style score | **43.2 / 100** |
| Separation | **28.2 points** |
| Expected suggestion raised on mismatched drafts | **4/4** |
| Rewrite improved the score | **4/4** |

Rewrite gains by case: formal analyst 40.7 → 48.3, casual creator
30.0 → 32.6, terse engineer 61.0 → 62.4, warm teacher 46.3 → 72.4.

## What failed — read this before the numbers impress you

- **The perfect identification score is a ceiling, not a result.**
  Synthetic writers with opposite habits (0 vs 8.6 contractions per 100
  words; 3-word vs 12-word sentences) are trivially separable. Real
  writers overlap, drift by topic, and imitate each other. Expect far
  lower accuracy and thin margins on real text.
- **Surface rules cannot fix structure.** The casual-creator rewrite
  gained only +2.6 points: swapping "therefore" for "so" does not create
  short sentences, direct address, or energy. The rewritten text still
  reads like a report wearing casual words.
- **The warm-teacher jump (+26.1) is partly score-gaming.** Adding a
  template opening/closing frame injects exactly the markers the scorer
  rewards. It is reported as a change you may delete — and it proves the
  score can be gamed, which is itself the lesson.
- **Tone lexicons are crude.** Marker rates are inflated because common
  words (results, example, step) count as tone evidence. A production
  version needs larger, validated lexicons or learned embeddings.
- **Short drafts score noisily.** A 25-word draft has unstable rates;
  profiles need a few hundred words of samples to stabilise.

## Run it

```bash
python3 code/writing_style_assistant.py
python3 -m unittest discover -s code -v
```

The demo prints the four learned profiles, the held-out results, and one
full draft check, then writes `outputs/metrics.json` and
`outputs/examples.json`. 11 tests cover profile learning, scoring,
identification, suggestions, rewrite rules, and the evaluation itself.

## Interview angle

- *"How would you personalise writing assistance without an LLM?"* —
  Profile measurable habits, score with an explainable weighted model,
  and show the breakdown; this project is the working answer.
- *"How do you evaluate a style system?"* — Held-out identification,
  own-vs-other score separation, suggestion hit rate on deliberately
  mismatched drafts, and rewrite delta — plus naming where each metric
  can be gamed.
- *"What are the privacy and consent boundaries?"* — Local-only, own
  samples, consent, no impersonation guarantee, and suggestions that
  show their evidence so the writer stays in control.
- *"Where does this break?"* — Overlapping real styles, topic drift,
  short samples, crude lexicons, and structural gaps no surface rule
  can repair. Each failure above maps to a concrete next step
  (embeddings, larger corpora, learned reranking).
