# Learning Notes — Project 1: Writing Style Assistant

## The core idea

"Write like me" sounds like a generation problem, but the measurable part
is a **profiling and scoring** problem. Before any model writes a word,
you can describe a writer's habits as numbers, score a draft against
them, and explain every point of the score. That explanation is what
makes the tool trustworthy — and what an interviewer will probe.

## Concepts practised

- **Stylometry basics.** Function-word frequencies, sentence-length
  distribution, punctuation rates, and contraction habits are classic
  authorship signals because writers control them least consciously.
- **Explainable scoring.** Eight weighted components with documented
  weights beat one opaque number. When the score is wrong, the breakdown
  shows which component lied.
- **Evaluation design.** Held-out texts the profile never saw,
  own-vs-other separation instead of a single accuracy, deliberately
  mismatched drafts with an expected suggestion category, and rewrite
  delta measured before/after. Each metric answers a different question.
- **Honest ceilings.** 16/16 identification on synthetic opposite styles
  proves the pipeline works; it says almost nothing about real writers.
  Labelling that distinction is a skill, not modesty.
- **Metric gaming.** The warm-teacher template frame raised the score by
  injecting rewarded markers. Any score you optimise will be gamed —
  including by your own rewrite rules. Design for it.
- **Consent and privacy.** Style tools sit next to impersonation. The
  safe shape is: your own samples, local processing, suggestions with
  evidence, no clone guarantee.

## What surprised me while building

- Contraction rate alone nearly separates formal from casual writers
  (0.0 vs 8.6 per 100 words here). The simplest feature did the most work.
- Lexical swaps (therefore → so) barely moved the casual score (+2.6):
  register lives in sentence structure and pronoun choice more than in
  individual words.
- Splitting a long sentence at the conjunction nearest the middle
  produced grammatical halves; splitting at the first conjunction did
  not. Small rule, visible quality difference.

## Limits to carry into later projects

- Surface habits are not voice. Ideas, rhythm, and word choice that make
  writing recognisable are only partly captured.
- Marker lexicons inflate tone rates; validated lexicons or embeddings
  are the upgrade path.
- Profiles drift: the same writer writes differently by topic and
  audience. A real system re-learns and reports profile age.

## Try it yourself

1. Paste three of your own posts as samples, learn your profile, and
   score a draft you wrote quickly. Which component disagrees most?
2. Score the same draft against a colleague's profile (with consent).
   How large is the margin, honestly?
3. Break it: write a short text imitating another profile and see which
   components you can fool and which you cannot.
