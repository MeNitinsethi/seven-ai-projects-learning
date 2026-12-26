# Learning notes — Research Agent

## The core lesson

A research agent is not a search box with a summary on top. It is a
chain of decisions — what to ask, where to look, what counts as
evidence, what to do when sources disagree — and each decision can
be wrong in a different way. Building it on a small synthetic corpus
with *planted* disagreements made every stage measurable separately:
planner coverage, source recall, conflict precision/recall, citation
correctness, claim verdicts. On the live web those numbers would be
unmeasurable; here they are exact, which is the point of the
simulation and also its limit.

## Design choices and why

- **Synthetic corpus, labelled everywhere.** Invented sources with
  deliberate conflicts (2.4 vs 3.1 MW, March vs June 2027, 0.42 vs
  0.55 dollars per kilometre) give ground truth for conflict
  detection. Every output repeats that this is not web research, so
  the demo can never be mistaken for real findings.
- **Aspect planner with visible triggers.** Eight aspects, keyword
  triggers recorded in the trace. When no aspect fires, the fallback
  plan (overview/evidence/gaps) is used and labelled as fallback —
  a silent generic plan would hide planner failure.
- **Aspect-weighted sentence choice.** The first version picked
  evidence sentences using the whole question, so the "cost"
  sub-question quoted capacity sentences. Weighting aspect keywords
  into sentence scoring fixed the findings and, as a side effect,
  raised conflict recall from 0.75 to 1.00 — better evidence
  selection is upstream of every later stage.
- **Extractive evidence, verbatim citations.** Findings quote source
  sentences with `[S#]` citations; the evaluator checks each quoted
  sentence exists verbatim in its cited source. Selection can be
  wrong, attribution cannot be fabricated.
- **Conflicts reported, never resolved silently.** When sources
  disagree on a number or date, the report shows both figures and
  lists resolution as a gap. Picking the newer or larger figure
  would be an editorial decision disguised as retrieval.
- **Three-way claim verdicts.** Supported / unsupported /
  conflicting are different failures. A claim contradicted by a
  source (5.0 MW) needs a different response from a claim no source
  mentions (revenue doubling), so the verifier separates them.
- **Full trace.** Plan triggers, doc/sentence scores, conflict
  pairs, claim reasons, and gaps are logged. Debugging the false
  "supported" verdict took one look at the trace: coverage 0.60,
  key word absent.

## What the numbers taught

- Sub-question coverage 1.00 is the planner grading its own homework
  — tasks were written around the eight aspects. The fallback path
  is the honest signal for out-of-aspect questions.
- Source recall 0.9048 with top-3 retrieval: the board minutes that
  *resolve* the capacity conflict never made the evidence set.
  Depth of retrieval decides whether conflicts look unresolved.
- Conflict precision 0.80: same unit + shared context still flags
  different quantities as contradictions. Precision needs entity
  matching, not just unit matching.
- Claim accuracy 1.00 after threshold tuning on the same 18 claims
  is a ceiling. The interesting datum is the failure that forced
  the tuning: topical word overlap is not support.

## What I would do next

1. Source-quality weights (minutes/report > press release > blog)
   so conflicts can be adjudicated with stated reasoning.
2. Entity-aware conflict detection: same quantity, not just same
   unit.
3. A second retrieval pass targeted at resolving detected
   conflicts, with the extra step shown in the trace.
4. Swap the corpus for a real index behind the same interfaces,
   and re-measure — expecting every number to drop.
