# Learning notes — PDF Question Answering with Citations

## The core lesson

“Chat with your PDF” is three problems stacked: getting text out of a
format that was designed for printing, retrieving the right page, and
attributing the answer. The demo makes each layer measurable
separately — extraction round-trips, page recall@3, answer hit,
citation correctness, refusal — because a fluent answer with a wrong
citation is worse than a refusal.

## Design choices and why

- **Write the sample PDF with our own writer.** Generating the
  document in code means the extractor is tested against known ground
  truth, and the PDF object model (catalog, pages, kids, content
  streams, xref) stops being magic. It also keeps the sample original.
- **Page-aware chunks, never merged across pages.** A chunk that
  straddles a page break cannot carry one honest citation. The
  one-unit overlap is kept inside the page for the same reason.
- **Reflow before sentence splitting.** PDF text is lines, not
  sentences. Joining wrapped lines first (unless a heading or table
  row intervenes) turned fragment answers into quotable sentences —
  the first version answered with half-sentences and citation
  correctness measured 0.0 because cited text did not exist verbatim
  on any page.
- **Extractive answers with verbatim citations.** Selection can be
  wrong, but attribution cannot be fabricated; the evaluator checks
  each cited unit against its page mechanically.
- **IDF-weighted coverage for refusal.** Plain term coverage let
  “library manager's salary” pass on *library* + *manager*. Weighting
  by rarity makes the missing word (*salary*) dominate, which is the
  actual signal that the document does not answer the question.
- **Second sentences must earn their place.** One shared common word
  pulled irrelevant cited sentences into answers. A second unit now
  needs at least half the top unit's score.

## What the numbers taught

- The refusal threshold separates this set cleanly (in-scope ≥ 0.636,
  lures ≤ 0.610) precisely because it was tuned on it. Report the
  margin, not just the perfect score.
- Page recall (0.95) beat answer hit (0.90): retrieval usually finds
  the page, sentence selection is where compound questions lose half
  their answer.
- The modal verb “may” plus a digit boost tied the wrong sentence
  with the right one. Stopword lists and numeric boosts are ranking
  decisions, not preprocessing trivia.

## Failure modes to carry forward

1. Vocabulary-gap paraphrase (“keep a novel longer” vs the renewal
   rule) — needs embeddings or expansion, measured against this
   baseline.
2. Compound questions needing two facts from different sentences or
   pages — needs decomposition, which Project 4's planner will reuse.
3. Real-world PDFs: scans, object streams, columns, borderless
   tables. The parser is the fragile layer; swap it before scaling
   the retriever.
4. Table structure: header rows, merged cells, and units in column
   headings are flattened to pipe text here.

## Reuse in later projects

Project 4 (Research Agent) reuses the coverage/refusal gate and the
cite-verbatim discipline for web sources. The chunk-with-provenance
pattern (every unit knows where it came from) is the same one Project
2 used for summary source sentences.
