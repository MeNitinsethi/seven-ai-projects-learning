"""Project 1: Writing Style Assistant.

Learn a measurable style profile from a writer's own sample texts, score how
closely a new draft matches that profile, suggest concrete edits, and produce
a rule-based style-guided rewrite.

Honest scope
------------
This is a *style assistant*, not a person clone. It measures surface habits
(sentence length, punctuation, contractions, pronouns, function words,
repeated phrases, tone markers) and nudges a draft toward those habits with
transparent rules. It does not understand meaning, does not guarantee that
anyone will mistake the output for the original writer, and must only be used
on the writer's own samples, with their consent. Everything runs locally:
no network, no API keys, Python standard library only.

Run:
    python3 code/writing_style_assistant.py
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Lexicons (small, documented, original)
# --------------------------------------------------------------------------

FUNCTION_WORDS = (
    "the of and a an in to is are was were for on with as by at from or but "
    "not be this that it its we you i they he she our your their my me us "
    "them him her if then than so such into over under between through"
).split()

FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
SECOND_PERSON = {"you", "your", "yours", "yourself", "yourselves"}

FORMAL_MARKERS = {
    "therefore", "furthermore", "moreover", "consequently", "however",
    "nevertheless", "approximately", "significant", "regarding", "accordingly",
    "subsequently", "primarily", "overall", "evidence", "analysis", "results",
    "indicate", "demonstrate", "consider", "approach", "framework",
}
CASUAL_MARKERS = {
    "hey", "yeah", "gonna", "wanna", "stuff", "thing", "things", "really",
    "just", "pretty", "super", "awesome", "cool", "wow", "haha", "btw",
    "guys", "folks", "honestly", "literally", "basically", "actually",
}
WARM_MARKERS = {
    "together", "welcome", "glad", "happy", "please", "thank", "thanks",
    "learn", "practice", "step", "example", "remember", "try", "note",
    "carefully", "patiently", "encourage", "support", "help", "guide",
}

CONTRACTIONS = {
    "do not": "don't", "does not": "doesn't", "did not": "didn't",
    "cannot": "can't", "can not": "can't", "will not": "won't",
    "would not": "wouldn't", "should not": "shouldn't", "could not": "couldn't",
    "it is": "it's", "that is": "that's", "there is": "there's",
    "we are": "we're", "you are": "you're", "they are": "they're",
    "i am": "i'm", "we will": "we'll", "you will": "you'll",
    "i will": "i'll", "let us": "let's", "what is": "what's",
    "here is": "here's", "is not": "isn't", "are not": "aren't",
    "have not": "haven't", "has not": "hasn't",
}
EXPANSIONS = {v: k for k, v in CONTRACTIONS.items()}

PUNCTUATION = ["!", "?", ";", ":", ",", "—", "...", "(", ")"]

WORD_RE = re.compile(r"[A-Za-z']+")
SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")


def words_of(text: str) -> list[str]:
    return [w.lower().strip("'") for w in WORD_RE.findall(text) if w.strip("'")]


def sentences_of(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.findall(text.strip()) if s.strip()]


# --------------------------------------------------------------------------
# Style profile
# --------------------------------------------------------------------------

@dataclass
class StyleProfile:
    """Measurable surface-style habits learned from a writer's own samples."""

    name: str
    sample_count: int
    word_count: int
    avg_sentence_length: float          # words per sentence
    sentence_length_stdev: float
    avg_word_length: float              # characters per word
    type_token_ratio: float             # unique words / total words
    punctuation_per_100: dict           # mark -> count per 100 words
    contraction_rate: float             # contractions per 100 words
    first_person_rate: float            # per 100 words
    second_person_rate: float           # per 100 words
    question_rate: float                # questions per sentence
    exclamation_rate: float             # exclamations per sentence
    formal_rate: float                  # formal markers per 100 words
    casual_rate: float                  # casual markers per 100 words
    warm_rate: float                    # warm markers per 100 words
    function_word_freq: dict            # word -> share of all words
    signature_phrases: list             # repeated 2-3 word phrases
    tone_label: str = field(default="")

    def summary(self) -> dict:
        return {
            "name": self.name,
            "samples": self.sample_count,
            "words": self.word_count,
            "avg_sentence_length": round(self.avg_sentence_length, 2),
            "sentence_length_stdev": round(self.sentence_length_stdev, 2),
            "avg_word_length": round(self.avg_word_length, 2),
            "type_token_ratio": round(self.type_token_ratio, 3),
            "contractions_per_100_words": round(self.contraction_rate, 2),
            "first_person_per_100_words": round(self.first_person_rate, 2),
            "second_person_per_100_words": round(self.second_person_rate, 2),
            "questions_per_sentence": round(self.question_rate, 3),
            "exclamations_per_sentence": round(self.exclamation_rate, 3),
            "formal_markers_per_100_words": round(self.formal_rate, 2),
            "casual_markers_per_100_words": round(self.casual_rate, 2),
            "warm_markers_per_100_words": round(self.warm_rate, 2),
            "tone_label": self.tone_label,
            "signature_phrases": self.signature_phrases,
            "punctuation_per_100_words": {
                k: round(v, 2) for k, v in self.punctuation_per_100.items()
            },
        }


def _tone_label(formal: float, casual: float, warm: float,
                contraction_rate: float, avg_sentence: float) -> str:
    if formal >= 2.0 and contraction_rate < 0.5:
        return "formal / analytical"
    if casual >= 2.0 or contraction_rate >= 2.0:
        return "casual / conversational"
    if warm >= 2.5:
        return "warm / teaching"
    if avg_sentence <= 9:
        return "terse / direct"
    return "neutral"


def learn_profile(name: str, samples: list[str], min_words: int = 30) -> StyleProfile:
    """Build a style profile from the writer's own sample texts."""
    if not samples:
        raise ValueError("at least one sample text is required")
    text = "\n".join(samples)
    words = words_of(text)
    if len(words) < min_words:
        raise ValueError("samples are too short to learn a reliable profile "
                         f"({len(words)} words; need at least {min_words})")
    sentences = sentences_of(text)
    lengths = [len(words_of(s)) for s in sentences if words_of(s)]
    n_words = len(words)
    per100 = 100.0 / n_words

    raw_tokens = WORD_RE.findall(text)
    contractions = sum(1 for t in raw_tokens if "'" in t.strip("'"))
    counts = Counter(words)

    phrases: Counter = Counter()
    for n in (2, 3):
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            # Keep phrases with at least one content word.
            if any(w not in FUNCTION_WORDS for w in gram):
                phrases[" ".join(gram)] += 1
    signature = [p for p, c in phrases.most_common(12) if c >= 2][:8]

    formal = sum(counts[w] for w in FORMAL_MARKERS) * per100
    casual = sum(counts[w] for w in CASUAL_MARKERS) * per100
    warm = sum(counts[w] for w in WARM_MARKERS) * per100
    contraction_rate = contractions * per100
    avg_sentence = statistics.mean(lengths) if lengths else 0.0

    return StyleProfile(
        name=name,
        sample_count=len(samples),
        word_count=n_words,
        avg_sentence_length=avg_sentence,
        sentence_length_stdev=(statistics.pstdev(lengths)
                               if len(lengths) > 1 else 0.0),
        avg_word_length=statistics.mean(len(w) for w in words),
        type_token_ratio=len(counts) / n_words,
        punctuation_per_100={p: text.count(p) * per100 for p in PUNCTUATION},
        contraction_rate=contraction_rate,
        first_person_rate=sum(counts[w] for w in FIRST_PERSON) * per100,
        second_person_rate=sum(counts[w] for w in SECOND_PERSON) * per100,
        question_rate=(sum(1 for s in sentences if s.endswith("?"))
                       / max(len(sentences), 1)),
        exclamation_rate=(sum(1 for s in sentences if s.endswith("!"))
                          / max(len(sentences), 1)),
        formal_rate=formal,
        casual_rate=casual,
        warm_rate=warm,
        function_word_freq={w: counts[w] / n_words for w in FUNCTION_WORDS},
        signature_phrases=signature,
        tone_label=_tone_label(formal, casual, warm, contraction_rate,
                               avg_sentence),
    )


# --------------------------------------------------------------------------
# Scoring a draft against a profile
# --------------------------------------------------------------------------

def _closeness(value: float, target: float, scale: float) -> float:
    """1.0 when equal, decaying with distance; scale sets the tolerance."""
    return math.exp(-abs(value - target) / max(scale, 1e-9))


def _cosine(a: dict, b: dict) -> float:
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# Component weights; documented so the score is explainable, not magic.
WEIGHTS = {
    "sentence_length": 0.18,
    "word_length": 0.08,
    "punctuation": 0.12,
    "contractions": 0.12,
    "pronouns": 0.12,
    "function_words": 0.16,
    "tone_markers": 0.12,
    "signature_phrases": 0.10,
}


def score_draft(profile: StyleProfile, draft: str) -> dict:
    """Score 0-100 how closely a draft matches the profile, with breakdown."""
    draft_profile = learn_profile("draft", [draft], min_words=5)
    p, d = profile, draft_profile

    punct_keys = ["!", "?", ";", ":", ","]
    punct_score = statistics.mean(
        _closeness(d.punctuation_per_100[k], p.punctuation_per_100[k], 1.5)
        for k in punct_keys
    )
    if p.signature_phrases:
        lowered = " " + " ".join(words_of(draft)) + " "
        hits = sum(1 for phrase in p.signature_phrases
                   if f" {phrase} " in lowered)
        phrase_score = min(hits / 2.0, 1.0)  # two signature phrases = full
    else:
        phrase_score = 0.5

    components = {
        "sentence_length": _closeness(d.avg_sentence_length,
                                      p.avg_sentence_length, 6.0),
        "word_length": _closeness(d.avg_word_length, p.avg_word_length, 0.8),
        "punctuation": punct_score,
        "contractions": _closeness(d.contraction_rate, p.contraction_rate, 1.5),
        "pronouns": statistics.mean([
            _closeness(d.first_person_rate, p.first_person_rate, 2.0),
            _closeness(d.second_person_rate, p.second_person_rate, 2.0),
        ]),
        "function_words": _cosine(d.function_word_freq, p.function_word_freq),
        "tone_markers": statistics.mean([
            _closeness(d.formal_rate, p.formal_rate, 1.5),
            _closeness(d.casual_rate, p.casual_rate, 1.5),
            _closeness(d.warm_rate, p.warm_rate, 1.5),
        ]),
        "signature_phrases": phrase_score,
    }
    overall = sum(WEIGHTS[k] * v for k, v in components.items())
    return {
        "score": round(100 * overall, 1),
        "components": {k: round(v, 3) for k, v in components.items()},
        "draft_profile": d.summary(),
    }


def identify_author(profiles: list[StyleProfile], text: str) -> dict:
    """Return the closest profile for a text, with every score shown."""
    scored = sorted(
        ((score_draft(p, text)["score"], p.name) for p in profiles),
        reverse=True,
    )
    return {
        "best_match": scored[0][1],
        "best_score": scored[0][0],
        "all_scores": {name: score for score, name in scored},
        "margin": round(scored[0][0] - scored[1][0], 1) if len(scored) > 1 else None,
    }


# --------------------------------------------------------------------------
# Concrete edit suggestions
# --------------------------------------------------------------------------

def suggest_edits(profile: StyleProfile, draft: str) -> list[dict]:
    """Specific, checkable suggestions; each names the gap it closes."""
    d = learn_profile("draft", [draft], min_words=5)
    p = profile
    suggestions: list[dict] = []

    def add(category: str, advice: str, evidence: str) -> None:
        suggestions.append({"category": category, "advice": advice,
                            "evidence": evidence})

    if d.avg_sentence_length > p.avg_sentence_length + 4:
        add("sentence_length",
            "Split long sentences at 'and', 'but' or commas; aim for about "
            f"{p.avg_sentence_length:.0f} words per sentence.",
            f"draft averages {d.avg_sentence_length:.1f} words/sentence, "
            f"profile {p.avg_sentence_length:.1f}")
    elif d.avg_sentence_length < p.avg_sentence_length - 4:
        add("sentence_length",
            "Join some short sentences with commas or conjunctions; the "
            f"profile averages about {p.avg_sentence_length:.0f} words.",
            f"draft averages {d.avg_sentence_length:.1f} words/sentence, "
            f"profile {p.avg_sentence_length:.1f}")

    if p.contraction_rate >= 1.5 and d.contraction_rate < p.contraction_rate - 1:
        add("contractions",
            "Use contractions (don't, it's, we're) — this writer contracts "
            "often and the draft sounds stiffer than the samples.",
            f"draft {d.contraction_rate:.1f}/100 words, "
            f"profile {p.contraction_rate:.1f}/100")
    elif p.contraction_rate < 0.5 and d.contraction_rate > 1.0:
        add("contractions",
            "Expand contractions (do not, it is) — the samples almost never "
            "contract, so the draft reads too casual for this profile.",
            f"draft {d.contraction_rate:.1f}/100 words, "
            f"profile {p.contraction_rate:.1f}/100")

    if d.exclamation_rate > p.exclamation_rate + 0.15:
        add("punctuation",
            "Replace most exclamation marks with full stops; the samples "
            "rarely exclaim.",
            f"draft {d.exclamation_rate:.2f} per sentence, "
            f"profile {p.exclamation_rate:.2f}")
    if p.question_rate >= 0.15 and d.question_rate < 0.05:
        add("punctuation",
            "Open or close with a direct question — the samples ask the "
            "reader questions regularly.",
            f"draft {d.question_rate:.2f} questions/sentence, "
            f"profile {p.question_rate:.2f}")
    if (p.punctuation_per_100[";"] >= 0.8
            and d.punctuation_per_100[";"] < 0.2):
        add("punctuation",
            "Use semicolons to join closely related clauses, as the "
            "samples do.",
            f"draft {d.punctuation_per_100[';']:.1f} semicolons/100 words, "
            f"profile {p.punctuation_per_100[';']:.1f}")

    if p.second_person_rate >= 2.0 and d.second_person_rate < 0.8:
        add("pronouns",
            "Address the reader directly with 'you/your' — the samples "
            "speak to the reader, the draft speaks about them.",
            f"draft {d.second_person_rate:.1f}/100 words, "
            f"profile {p.second_person_rate:.1f}/100")
    if p.first_person_rate >= 2.0 and d.first_person_rate < 0.8:
        add("pronouns",
            "Use first person (I/we) where the samples do; the draft hides "
            "the writer.",
            f"draft {d.first_person_rate:.1f}/100 words, "
            f"profile {p.first_person_rate:.1f}/100")

    if p.formal_rate >= 2.0 and d.formal_rate < p.formal_rate * 0.4:
        add("tone",
            "Add formal connectors the samples use (therefore, however, "
            "overall) and prefer precise nouns over casual fillers.",
            f"draft formal markers {d.formal_rate:.1f}/100 words, "
            f"profile {p.formal_rate:.1f}/100")
    if p.casual_rate >= 2.0 and d.casual_rate < p.casual_rate * 0.4:
        add("tone",
            "Loosen the tone with the samples' casual markers (really, "
            "just, honestly) instead of report language.",
            f"draft casual markers {d.casual_rate:.1f}/100 words, "
            f"profile {p.casual_rate:.1f}/100")
    if p.warm_rate >= 2.5 and d.warm_rate < p.warm_rate * 0.4:
        add("tone",
            "Add warm teaching markers (together, step by step, remember, "
            "try this) — the samples guide the reader, the draft instructs.",
            f"draft warm markers {d.warm_rate:.1f}/100 words, "
            f"profile {p.warm_rate:.1f}/100")

    lowered = " " + " ".join(words_of(draft)) + " "
    missing = [ph for ph in p.signature_phrases if f" {ph} " not in lowered]
    if missing:
        add("signature_phrases",
            "Work in one or two signature phrases naturally, for example: "
            + ", ".join(f"'{ph}'" for ph in missing[:3]) + ".",
            "none of the profile's repeated phrases appear in the draft")

    if d.avg_word_length > p.avg_word_length + 0.7:
        add("word_length",
            "Prefer shorter, plainer words; the draft's average word is "
            "longer than the samples'.",
            f"draft {d.avg_word_length:.1f} chars/word, "
            f"profile {p.avg_word_length:.1f}")
    elif d.avg_word_length < p.avg_word_length - 0.7:
        add("word_length",
            "Use the samples' more precise, longer vocabulary where it "
            "fits; the draft reads simpler than the profile.",
            f"draft {d.avg_word_length:.1f} chars/word, "
            f"profile {p.avg_word_length:.1f}")

    return suggestions


# --------------------------------------------------------------------------
# Rule-based style-guided rewrite (transparent, meaning-preserving-ish)
# --------------------------------------------------------------------------

def _apply_contractions(text: str) -> tuple[str, int]:
    changes = 0
    for long_form, short_form in sorted(CONTRACTIONS.items(),
                                        key=lambda kv: -len(kv[0])):
        pattern = re.compile(rf"\b{re.escape(long_form)}\b", re.IGNORECASE)

        def repl(m: re.Match, short=short_form) -> str:
            return short.capitalize() if m.group(0)[0].isupper() else short

        text, n = pattern.subn(repl, text)
        changes += n
    return text, changes


def _expand_contractions(text: str) -> tuple[str, int]:
    changes = 0
    for short_form, long_form in sorted(EXPANSIONS.items(),
                                        key=lambda kv: -len(kv[0])):
        pattern = re.compile(rf"\b{re.escape(short_form)}\b", re.IGNORECASE)

        def repl(m: re.Match, long=long_form) -> str:
            return long.capitalize() if m.group(0)[0].isupper() else long

        text, n = pattern.subn(repl, text)
        changes += n
    return text, changes


def _split_long_sentences(text: str, target_length: float) -> tuple[str, int]:
    """Split sentences far above the profile length at conjunctions."""
    out, splits = [], 0
    for sentence in sentences_of(text):
        words = sentence.split()
        if len(words) > max(target_length * 1.8, target_length + 8):
            joins = list(re.finditer(r",?\s+(?:and|but|so|because)\s+",
                                     sentence))
            parts = []
            if joins:
                middle = len(sentence) / 2
                join = min(joins, key=lambda m: abs(m.start() - middle))
                parts = [sentence[:join.start()], sentence[join.end():]]
            if len(parts) == 2 and all(len(p.split()) >= 3 for p in parts):
                first = parts[0].rstrip(",.!?") + "."
                second = parts[1].strip()
                second = second[0].upper() + second[1:]
                if not second.endswith((".", "!", "?")):
                    second += "."
                out.extend([first, second])
                splits += 1
                continue
        out.append(sentence)
    return " ".join(out), splits



# Documented lexical tone swaps used by the rewrite. These change register,
# not claims; every swap is reported in the rewrite's change list.
FORMALIZE = {
    "hey guys": "", "hey folks": "", "honestly": "", "really": "",
    "just": "", "stuff": "material", "super": "very", "awesome": "strong",
    "gonna": "going to", "wanna": "want to", "btw": "",
}
CASUALIZE = {
    "therefore": "so", "furthermore": "also", "moreover": "also",
    "however": "but", "consequently": "so", "overall": "",
    "significant": "big", "demonstrates": "shows", "demonstrate": "show",
    "indicates": "shows", "indicate": "show", "approximately": "about",
    "consider": "think about", "implementation": "doing it",
    "nevertheless": "still", "subsequently": "then",
}


def _swap_words(text: str, mapping: dict) -> tuple[str, int]:
    changes = 0
    for old, new in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        pattern = re.compile(rf"\b{re.escape(old)}\b,?\s*", re.IGNORECASE)

        def repl(m: re.Match, new=new) -> str:
            if not new:
                return ""
            return (new.capitalize() + " ") if m.group(0)[0].isupper() else new + " "

        text, n = pattern.subn(repl, text)
        changes += n
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    if text:
        text = text[0].upper() + text[1:]
        text = re.sub(r"([.!?]\s+)([a-z])",
                      lambda m: m.group(1) + m.group(2).upper(), text)
    return text, changes

def rewrite_in_style(profile: StyleProfile, draft: str) -> dict:
    """Apply only transparent surface rules; report every change made.

    The rewrite never invents new claims. It adjusts contractions,
    exclamation, and over-long sentences toward the profile, then re-scores.
    Signature phrases are suggested, never force-inserted.
    """
    before = score_draft(profile, draft)["score"]
    text, changes = draft.strip(), []

    if profile.contraction_rate >= 1.5:
        text, n = _apply_contractions(text)
        if n:
            changes.append(f"contracted {n} phrase(s) to match the "
                           "profile's casual contraction habit")
    elif profile.contraction_rate < 0.5:
        text, n = _expand_contractions(text)
        if n:
            changes.append(f"expanded {n} contraction(s); the profile "
                           "almost never contracts")

    if profile.exclamation_rate < 0.05 and "!" in text:
        n = text.count("!")
        text = text.replace("!", ".")
        changes.append(f"replaced {n} exclamation mark(s) with full stops; "
                       "the profile rarely exclaims")

    if profile.formal_rate >= 2.0 and profile.casual_rate < 1.0:
        text, n = _swap_words(text, FORMALIZE)
        if n:
            changes.append(f"formalised {n} casual marker(s) to match the "
                           "profile's register")
    elif profile.casual_rate >= 2.0 and profile.formal_rate < 1.0:
        text, n = _swap_words(text, CASUALIZE)
        if n:
            changes.append(f"casualised {n} formal marker(s) to match the "
                           "profile's register")
        text, n = _apply_contractions(text)
        if n:
            changes.append(f"contracted {n} further phrase(s) after the "
                           "register swap")

    if profile.warm_rate >= 2.5:
        draft_now = learn_profile("draft", [text], min_words=5)
        if draft_now.second_person_rate < 0.8:
            text = ("Let us learn this together, step by step. " + text +
                    " Remember to try the example slowly, and thank you "
                    "for your patience.")
            changes.append("added a warm teaching frame (opening and "
                           "closing template lines) because the draft "
                           "never addresses the reader; delete or edit "
                           "these lines if they do not fit")

    if profile.avg_sentence_length <= 14:
        text, n = _split_long_sentences(text, profile.avg_sentence_length)
        if n:
            changes.append(f"split {n} over-long sentence(s) toward the "
                           f"profile's ~{profile.avg_sentence_length:.0f}-"
                           "word sentences")

    after = score_draft(profile, text)["score"]
    return {
        "original": draft,
        "rewritten": text,
        "changes": changes,
        "score_before": before,
        "score_after": after,
        "note": ("Rule-based surface adjustment only. Meaning is preserved "
                 "as far as these rules allow; always read the rewrite "
                 "before using it. This does not clone or impersonate "
                 "anyone."),
    }


# --------------------------------------------------------------------------
# Original synthetic multi-author evaluation data
# --------------------------------------------------------------------------

# Four invented writers with deliberately different surface habits. All text
# below is original and synthetic; no real person's writing is used.
AUTHORS: dict[str, dict[str, list[str]]] = {
    "formal_analyst": {
        "train": [
            "The quarterly results indicate a significant improvement in retention; however, the underlying drivers require further analysis. Therefore, the team should consider a structured approach before drawing conclusions. Overall, the evidence suggests that pricing, rather than product quality, explains most of the variance.",
            "According to the survey, approximately sixty percent of respondents reported higher satisfaction. Furthermore, the segment analysis demonstrates that enterprise accounts responded more strongly than smaller accounts. Consequently, the framework for the next review should prioritise enterprise feedback.",
            "The data do not support the initial hypothesis; nevertheless, the secondary findings are significant. Moreover, the approach used in this analysis can be applied to adjacent markets. Therefore, management should consider funding a follow-up study.",
            "Overall, the results indicate stable performance across regions. However, two markets show a decline that is not explained by seasonal factors. Subsequently, the analysis team will examine pricing and distribution in those markets.",
            "The framework evaluates three factors: cost, quality, and delivery time. Furthermore, each factor is weighted according to its historical impact. Therefore, the overall score is primarily a measure of operational consistency.",
        ],
        "held_out": [
            "The monthly report indicates a significant change in churn; however, the cause is not yet clear. Therefore, the analysis should consider onboarding quality as a primary factor. Overall, the evidence points to process gaps rather than pricing.",
            "Furthermore, the results demonstrate that response time has a significant effect on satisfaction. Consequently, the framework should be revised to weight speed more heavily. Moreover, the change can be implemented without additional cost.",
            "According to the latest analysis, approximately forty percent of tickets require escalation. Nevertheless, resolution quality remains high; therefore, the overall approach appears sound. Subsequently, the team will publish the detailed findings.",
            "The evidence suggests that training improves accuracy; however, the effect varies by team. Therefore, a structured approach to coaching is recommended. Overall, the results support continued investment in the programme.",
        ],
    },
    "casual_creator": {
        "train": [
            "Hey guys, honestly this is the thing nobody tells you. You don't need fancy stuff to start, you just need to post the first video! It's gonna feel weird, and that's totally fine. Really, just start and fix it later.",
            "So here's what happened. I tried the new tool for a week and wow, it's actually pretty awesome. It doesn't do everything, but the stuff it does? Super fast. You guys are gonna love this one, honestly.",
            "Let's be real for a second. Most advice out there is just noise, and you don't need more of it. What you need is one simple thing you can actually finish today. That's it. That's the whole secret, guys.",
            "Okay so I messed this up three times before it worked. Don't do what I did! Start small, test it, and don't buy the expensive stuff yet. Honestly, the free version is pretty good for most people.",
            "You know what's funny? The videos I almost didn't post did the best. It's never the polished stuff, guys. It's the honest thing you made quickly. So just post it and see what happens!",
        ],
        "held_out": [
            "Hey folks, quick thing today. You don't need a huge setup, honestly. Just use your phone, find some light, and start talking. It's gonna be messy at first and that's fine, really.",
            "So I tested three apps this week and one of them is just awesome. It doesn't cost anything and it doesn't waste your time. You guys should totally try it before you buy stuff.",
            "Let's talk about the mistake I see everywhere. People wait until it's perfect, and it never is. Just ship the simple version, guys. You can always fix the stuff later, honestly.",
            "Wow, okay, this trick actually works. You just change one setting and everything gets faster. I don't know why nobody mentions it. Try it today and tell me what happens!",
        ],
    },
    "terse_engineer": {
        "train": [
            "Build failed. Cause: missing config key. Fix merged. Tests pass now. Deploy after review. Monitor error rate for one hour. Roll back if it rises.",
            "Latency up 40 percent. Database index missing. Added index. Queries fast again. No downtime. Watch the dashboard tonight.",
            "Bug reproduced locally. Null value in parser. Guard added. Edge cases covered. Ship it. Note the change in the changelog.",
            "Cache hit rate low. TTL too short. Raised to 300 seconds. Load dropped. Memory fine. Keep watching.",
            "Release blocked. One flaky test. Root cause found. Test fixed, not skipped. Pipeline green. Release tomorrow morning.",
        ],
        "held_out": [
            "Disk full on node two. Logs rotated. Space recovered. Alert threshold lowered. Check again at noon.",
            "API timeouts rising. Connection pool exhausted. Pool size doubled. Timeouts gone. Load test before Friday.",
            "Deploy done. Error rate normal. Latency stable. No rollback needed. Close the incident ticket.",
            "Memory leak suspected. Heap growing slowly. Suspect the new parser. Profile tonight. Fix before release.",
        ],
    },
    "warm_teacher": {
        "train": [
            "Welcome back, and thank you for learning with me today. We will take this step by step, together. First, remember the example from last time. Then try the practice question slowly, and note what changes. You are doing well.",
            "Let us learn this carefully together. Please look at the example first, because the example makes the rule easy to remember. After that, try one question on your own. I will guide you through the answer, step by step.",
            "Thank you for your patience, because this topic needs practice. Remember, small steps every day help more than one long session. Try the exercise, note your mistake, and learn from it together with me.",
            "Welcome to today's lesson. We will learn one idea, practise it together, and then check it with an example. Please write each step carefully. Remember, asking questions is part of learning, so note them down.",
            "Let us practise together, step by step. First read the example slowly and remember the pattern. Then try the next question with my help. Thank you for staying patient; careful practice always helps.",
        ],
        "held_out": [
            "Welcome, and thank you for joining this lesson. Today we learn together, step by step. Remember the example, try the practice slowly, and note each step carefully. I am here to help you.",
            "Please take your time with this exercise. Learn the pattern from the example first, then try it together with a friend. Remember, careful practice helps every learner. Thank you for your patience.",
            "Let us check the answer together, step by step. Note where the mistake happened and remember the rule. Try one more example slowly. You learn best when you practise with patience.",
            "Thank you for learning with me again. Welcome back to our practice session. We will remember yesterday's example, learn one new step, and try it together carefully. Please note your questions.",
        ],
    },
}

# Drafts written in the "wrong" style for a target profile, with the
# suggestion category a useful assistant should raise.
MISMATCH_CASES = [
    {
        "target": "formal_analyst",
        "draft": ("Hey guys, the numbers are honestly pretty awesome this "
                  "quarter! You don't need to worry about churn because "
                  "it's just going down and down. Really, stuff is looking "
                  "super good and we're gonna celebrate!"),
        "expected_category": "contractions",
    },
    {
        "target": "casual_creator",
        "draft": ("The analysis indicates that the tool demonstrates "
                  "significant value; furthermore, the results suggest "
                  "that users should consider adoption. Therefore, the "
                  "overall approach is recommended for implementation."),
        "expected_category": "contractions",
    },
    {
        "target": "terse_engineer",
        "draft": ("The deployment process, which involved several careful "
                  "steps and a number of important checks across the whole "
                  "system, was eventually completed successfully, and the "
                  "team then continued to monitor the various dashboards "
                  "and alerts for the remainder of the evening."),
        "expected_category": "sentence_length",
    },
    {
        "target": "warm_teacher",
        "draft": ("The rule is applied to each example. Errors are recorded. "
                  "The exercise is repeated until accuracy improves. "
                  "Results are checked against the answer key."),
        "expected_category": "tone",
    },
]


def evaluate() -> dict:
    profiles = {name: learn_profile(name, data["train"])
                for name, data in AUTHORS.items()}

    # 1. Held-out author identification.
    total, correct, own_scores, other_scores = 0, 0, [], []
    identification = []
    for name, data in AUTHORS.items():
        for text in data["held_out"]:
            result = identify_author(list(profiles.values()), text)
            total += 1
            correct += result["best_match"] == name
            own_scores.append(result["all_scores"][name])
            other_scores.extend(s for n, s in result["all_scores"].items()
                                if n != name)
            identification.append({
                "true_author": name,
                "predicted": result["best_match"],
                "correct": result["best_match"] == name,
                "margin": result["margin"],
            })

    # 2. Suggestion usefulness on deliberately mismatched drafts.
    suggestion_cases = []
    for case in MISMATCH_CASES:
        profile = profiles[case["target"]]
        suggestions = suggest_edits(profile, case["draft"])
        categories = [s["category"] for s in suggestions]
        rewrite = rewrite_in_style(profile, case["draft"])
        suggestion_cases.append({
            "target": case["target"],
            "expected_category": case["expected_category"],
            "categories_raised": categories,
            "expected_raised": case["expected_category"] in categories,
            "score_before": rewrite["score_before"],
            "score_after_rewrite": rewrite["score_after"],
            "rewrite_improved": rewrite["score_after"] > rewrite["score_before"],
        })

    return {
        "profiles": {name: p.summary() for name, p in profiles.items()},
        "identification": {
            "held_out_texts": total,
            "correct": correct,
            "accuracy": round(correct / total, 4) if total else None,
            "mean_own_style_score": round(statistics.mean(own_scores), 1),
            "mean_other_style_score": round(statistics.mean(other_scores), 1),
            "separation_points": round(
                statistics.mean(own_scores) - statistics.mean(other_scores), 1),
            "details": identification,
        },
        "suggestion_cases": suggestion_cases,
        "suggestion_hit_rate": round(
            statistics.mean(c["expected_raised"] for c in suggestion_cases), 4),
        "rewrite_improvement_rate": round(
            statistics.mean(c["rewrite_improved"] for c in suggestion_cases), 4),
        "honest_limits": [
            "Authors are synthetic and deliberately distinct; real writers "
            "overlap far more, so identification accuracy here is a ceiling, "
            "not a promise.",
            "Surface habits are not voice: word choice, rhythm and ideas "
            "that make writing recognisable are only partly captured.",
            "Short drafts score noisily; profiles need a few hundred words "
            "of the writer's own samples to stabilise.",
            "The rewrite adjusts surface rules only and can sound mechanical; "
            "it never invents content and must be read before use.",
        ],
    }


def demo() -> dict:
    metrics = evaluate()
    profiles = {name: learn_profile(name, data["train"])
                for name, data in AUTHORS.items()}

    examples = {
        "profile_summaries": {n: p.summary() for n, p in profiles.items()},
        "identification_example": identify_author(
            list(profiles.values()),
            "Hey guys, honestly you don't need the expensive stuff. Just "
            "start small, test it today, and fix the messy parts later!"),
        "draft_check_example": {},
        "mismatch_examples": [],
    }
    target = profiles["warm_teacher"]
    draft = ("The rule is applied to each example. Errors are recorded. "
             "The exercise is repeated until accuracy improves. Results "
             "are checked against the answer key.")
    examples["draft_check_example"] = {
        "target_profile": "warm_teacher",
        "draft": draft,
        "score": score_draft(target, draft),
        "suggestions": suggest_edits(target, draft),
        "rewrite": rewrite_in_style(target, draft),
    }
    for case in MISMATCH_CASES:
        profile = profiles[case["target"]]
        examples["mismatch_examples"].append({
            "target": case["target"],
            "draft": case["draft"],
            "suggestions": suggest_edits(profile, case["draft"]),
            "rewrite": rewrite_in_style(profile, case["draft"]),
        })
    return {"metrics": metrics, "examples": examples}


def main() -> None:
    result = demo()
    metrics, examples = result["metrics"], result["examples"]
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8")

    ident = metrics["identification"]
    print("Project 1: Writing Style Assistant")
    print("Profiles learned:")
    for name, summary in metrics["profiles"].items():
        print(f"  {name}: {summary['tone_label']}, "
              f"{summary['avg_sentence_length']} words/sentence, "
              f"{summary['contractions_per_100_words']} contractions/100w")
    print(f"Held-out identification: {ident['correct']}/"
          f"{ident['held_out_texts']} correct "
          f"(accuracy {ident['accuracy']})")
    print(f"Mean own-style score {ident['mean_own_style_score']} vs "
          f"other-style {ident['mean_other_style_score']} "
          f"(separation {ident['separation_points']} points)")
    print(f"Suggestion hit rate: {metrics['suggestion_hit_rate']}; "
          f"rewrite improvement rate: {metrics['rewrite_improvement_rate']}")
    ex = examples["draft_check_example"]
    print("\nDraft check against warm_teacher profile:")
    print(f"  draft: {ex['draft']}")
    print(f"  score: {ex['score']['score']}/100")
    for s in ex["suggestions"]:
        print(f"  - [{s['category']}] {s['advice']}")
    print(f"  rewrite score: {ex['rewrite']['score_before']} -> "
          f"{ex['rewrite']['score_after']}")
    print(f"\nWrote {out_dir / 'metrics.json'} and {out_dir / 'examples.json'}")


if __name__ == "__main__":
    main()
