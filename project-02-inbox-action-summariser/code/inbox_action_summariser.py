#!/usr/bin/env python3
"""
Inbox Action Summariser — Project 2 of Seven AI Projects.

Original, local-only, Python standard library only. It parses synthetic or
user-supplied email text/dictionaries, classifies category and priority,
extracts action items with owners and deadlines, builds an extractive
summary from source sentences, flags whether a reply is needed, groups
threads/duplicates, and renders a daily digest.

No real inbox is accessed and no network call is made. The rules are
transparent on purpose: every label can be traced to words in the email.
That also means implicit requests, sarcasm, and organisation-specific
shorthand will be missed; the evaluation reports those failures.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

REFERENCE_DATE = date(2026, 12, 28)  # Monday; fixed for reproducible demo.

CATEGORIES = (
    "security",
    "finance",
    "meeting",
    "hr",
    "support",
    "project",
    "newsletter",
    "general",
)

CATEGORY_KEYWORDS: dict[str, dict[str, int]] = {
    "security": {
        "password": 4, "suspicious login": 6, "security alert": 6,
        "multi-factor": 5, "mfa": 5, "phishing": 6, "breach": 6,
        "unauthorised": 5, "unauthorized": 5, "reset your password": 6,
        "sign-in": 3, "login attempt": 5,
    },
    "finance": {
        "invoice": 5, "payment": 4, "billing": 5, "receipt": 4,
        "expense": 4, "budget": 3, "refund": 4, "purchase order": 5,
        "overdue": 3, "amount due": 5, "salary": 3, "payroll": 5,
    },
    "meeting": {
        "meeting": 5, "calendar invite": 6, "agenda": 4, "reschedule": 5,
        "call at": 3, "join the call": 5, "minutes": 3, "rsvp": 5,
        "board meeting": 6, "stand-up": 4, "workshop": 3,
    },
    "hr": {
        "interview": 5, "candidate": 4, "offer letter": 6, "holiday": 4,
        "leave policy": 6, "onboarding": 5, "recruitment": 5,
        "employee": 3, "hr policy": 6, "performance review": 5,
    },
    "support": {
        "ticket": 5, "outage": 5, "support case": 6, "printer": 4,
        "help desk": 5, "incident": 4, "not working": 4, "error code": 4,
        "service desk": 5,
    },
    "project": {
        "project": 4, "launch": 4, "deployment": 5, "release": 4,
        "sprint": 4, "checklist": 3, "milestone": 4, "bug": 4,
        "deliverable": 4, "roadmap": 4, "status update": 4,
    },
    "newsletter": {
        "newsletter": 6, "weekly digest": 6, "unsubscribe": 6,
        "webinar": 3, "read more": 3, "this week in": 4,
        "product updates": 4, "community news": 5,
    },
}

SENDER_HINTS = {
    "security": "security", "billing": "finance", "finance": "finance",
    "hr": "hr", "people": "hr", "support": "support",
    "newsletter": "newsletter", "no-reply": "newsletter",
    "noreply": "newsletter",
}

ACTION_VERBS = {
    "approve", "book", "call", "check", "complete", "confirm", "enrol",
    "enroll", "fix", "pay", "prepare", "register", "reply", "reset",
    "respond", "review", "schedule", "send", "share", "sign", "submit",
    "update", "upload",
}

WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3,
    "march": 3, "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9,
    "sept": 9, "september": 9, "oct": 10, "october": 10, "nov": 11,
    "november": 11, "dec": 12, "december": 12,
}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "this", "to", "we",
    "with", "you", "your",
}


@dataclass
class Email:
    sender: str
    subject: str
    body: str
    recipient: str = "You"
    date: str = ""
    message_id: str = ""

    @classmethod
    def from_any(cls, value: "Email | dict[str, Any] | str") -> "Email":
        if isinstance(value, Email):
            return value
        if isinstance(value, dict):
            return cls(
                sender=str(value.get("from", value.get("sender", ""))),
                subject=str(value.get("subject", "")),
                body=str(value.get("body", "")),
                recipient=str(value.get("to", value.get("recipient", "You"))),
                date=str(value.get("date", "")),
                message_id=str(value.get("id", value.get("message_id", ""))),
            )
        return parse_email_text(str(value))


@dataclass
class ActionItem:
    text: str
    owner: str
    deadline: str | None
    source_sentence: str
    confidence: float


@dataclass
class EmailSummary:
    message_id: str
    sender: str
    subject: str
    category: str
    category_scores: dict[str, int]
    priority: str
    priority_reasons: list[str]
    summary: str
    summary_sources: list[str]
    action_items: list[ActionItem]
    reply_needed: bool
    thread_key: str
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_email_text(text: str) -> Email:
    """Parse a simple RFC-style header block followed by a blank line."""
    headers: dict[str, str] = {}
    lines = text.strip().splitlines()
    body_start = 0
    for i, line in enumerate(lines):
        if not line.strip():
            body_start = i + 1
            break
        match = re.match(r"^(From|To|Subject|Date|Message-ID)\s*:\s*(.*)$",
                         line, re.I)
        if not match:
            body_start = i
            break
        headers[match.group(1).lower()] = match.group(2).strip()
    else:
        body_start = len(lines)
    return Email(
        sender=headers.get("from", ""),
        recipient=headers.get("to", "You"),
        subject=headers.get("subject", ""),
        body="\n".join(lines[body_start:]).strip(),
        date=headers.get("date", ""),
        message_id=headers.get("message-id", ""),
    )


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", cleaned)
    return [p.strip() for p in parts if p.strip()]


def sender_name(sender: str) -> str:
    match = re.match(r"\s*([^<]+?)\s*<", sender)
    if match:
        return match.group(1).strip().strip('"')
    local = sender.split("@")[0].strip()
    words = re.split(r"[._-]+", local)
    return " ".join(w.capitalize() for w in words if w) or "Sender"


def classify(email: Email) -> tuple[str, dict[str, int]]:
    subject = email.subject.lower()
    body = email.body.lower()
    scores: Counter[str] = Counter()
    for category, keywords in CATEGORY_KEYWORDS.items():
        for phrase, weight in keywords.items():
            if phrase in subject:
                scores[category] += weight * 2
            if phrase in body:
                scores[category] += weight
    sender_lower = email.sender.lower()
    for hint, category in SENDER_HINTS.items():
        if hint in sender_lower:
            scores[category] += 5
            break
    if not scores:
        return "general", {}
    # Deterministic tie-break by declared category order.
    best = max(CATEGORIES, key=lambda c: (scores[c], -CATEGORIES.index(c)))
    return best, dict(scores)


def parse_deadline(text: str, reference: date = REFERENCE_DATE) -> date | None:
    lower = text.lower()
    iso = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", lower)
    if iso:
        try:
            return date(int(iso.group(1)), int(iso.group(2)),
                        int(iso.group(3)))
        except ValueError:
            return None
    if re.search(r"\b(today|eod|end of day|by tonight)\b", lower):
        return reference
    if "tomorrow" in lower:
        return reference + timedelta(days=1)
    within = re.search(
        r"\b(?:within|in)\s+(\d+|one|two|three|four|five|six|seven)"
        r"\s+days?\b", lower)
    if within:
        raw = within.group(1)
        return reference + timedelta(
            days=int(raw) if raw.isdigit() else NUMBER_WORDS[raw])
    month_day = re.search(
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})"
        r"(?:st|nd|rd|th)?(?:,?\s+(20\d{2}))?\b", lower)
    if month_day:
        return date(int(month_day.group(3) or reference.year),
                    MONTHS[month_day.group(1)], int(month_day.group(2)))
    day_month = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+"
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
        r"(?:\s+(20\d{2}))?\b", lower)
    if day_month:
        return date(int(day_month.group(3) or reference.year),
                    MONTHS[day_month.group(2)], int(day_month.group(1)))
    if "end of next week" in lower:
        days = (4 - reference.weekday()) % 7
        return reference + timedelta(days=days + 7)
    if "end of week" in lower or "end of the week" in lower:
        return reference + timedelta(days=(4 - reference.weekday()) % 7)
    weekday = re.search(
        r"\b(next|this)?\s*(monday|tuesday|wednesday|thursday|friday|"
        r"saturday|sunday)\b", lower)
    if weekday:
        target = WEEKDAYS[weekday.group(2)]
        delta = (target - reference.weekday()) % 7
        if weekday.group(1) == "next" and delta == 0:
            delta = 7
        elif weekday.group(1) == "next" and delta < 7:
            # "next Friday" from Monday is normally the Friday of next
            # week in business usage, but many writers mean this Friday.
            # We choose the nearer date and document the ambiguity.
            pass
        return reference + timedelta(days=delta)
    return None


def _owner_from_sentence(sentence: str, email: Email) -> str | None:
    explicit = re.search(
        r"\b(?:owner|assigned to)\s*:\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        sentence)
    if explicit:
        return explicit.group(1)
    named = re.match(
        r"\s*([A-Z][a-z]+)\s+(?:will|to|should|must|needs to)\b", sentence)
    if named and named.group(1).lower() not in {
            "please", "the", "this", "we", "you", "action"}:
        return named.group(1)
    if re.search(r"\bI will\b", sentence):
        return sender_name(email.sender)
    if re.search(r"\bwe (?:need|should|must) to\b", sentence, re.I):
        return "Team"
    if re.search(r"\b(?:you|your)\b", sentence, re.I):
        return "You"
    if re.search(r"\bplease\s+\w+", sentence, re.I):
        return "You"
    first = re.match(r"\s*([A-Za-z]+)\b", sentence)
    if first and first.group(1).lower() in ACTION_VERBS:
        return "You"
    return None


def _is_action_sentence(sentence: str) -> tuple[bool, float]:
    lower = sentence.lower().strip()
    if any(p in lower for p in (
            "no action needed", "no action is needed", "for your information",
            "no need to reply", "no reply needed", "was sent", "has been sent",
            "was completed", "has been completed", "is complete")):
        return False, 0.0
    if re.search(r"\baction(?: item)?\s*:", lower):
        return True, 0.95
    if re.search(r"\bplease\s+\w+", lower):
        return True, 0.9
    if re.search(r"\b(?:could|can|would) you\s+\w+", lower):
        return True, 0.9
    if re.search(r"\byou (?:need|must|should) to\s+\w+", lower):
        return True, 0.9
    if re.match(r"\s*[A-Z][a-z]+\s+(?:will|to|should|must|needs to)\s+\w+",
                sentence):
        return True, 0.85
    if re.search(r"\bI will\s+\w+", sentence):
        return True, 0.85
    if re.search(r"\bwe (?:need|should|must) to\s+\w+", lower):
        return True, 0.8
    first = re.match(r"\s*([A-Za-z]+)\b", sentence)
    if first and first.group(1).lower() in ACTION_VERBS:
        return True, 0.8
    return False, 0.0


def _clean_action_text(sentence: str) -> str:
    text = sentence.strip().rstrip(".")
    text = re.sub(r"^\s*action(?: item)?\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\bplease\s+", "", text, flags=re.I)
    return text[:1].upper() + text[1:] if text else text


def extract_actions(email: Email,
                    reference: date = REFERENCE_DATE) -> list[ActionItem]:
    sentences = split_sentences(email.body)
    email_deadline = None
    for sentence in sentences:
        if re.search(r"\b(deadline|due|by)\b", sentence, re.I):
            email_deadline = parse_deadline(sentence, reference)
            if email_deadline:
                break
    actions: list[ActionItem] = []
    seen: set[str] = set()
    for sentence in sentences:
        is_action, confidence = _is_action_sentence(sentence)
        if not is_action:
            continue
        owner = _owner_from_sentence(sentence, email) or "Unassigned"
        deadline = parse_deadline(sentence, reference) or email_deadline
        text = _clean_action_text(sentence)
        key = re.sub(r"\W+", " ", text.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        actions.append(ActionItem(
            text=text,
            owner=owner,
            deadline=deadline.isoformat() if deadline else None,
            source_sentence=sentence,
            confidence=confidence,
        ))
    return actions


def reply_needed(email: Email, actions: list[ActionItem]) -> bool:
    text = f"{email.subject}\n{email.body}".lower()
    if any(p in text for p in ("no need to reply", "no reply needed",
                               "do not reply", "no-reply", "noreply")):
        return False
    if any(p in text for p in (
            "please reply", "please respond", "please confirm", "rsvp",
            "let me know", "your approval", "approve this", "could you",
            "can you", "would you")):
        return True
    if "?" in email.body and any(a.owner == "You" for a in actions):
        return True
    return bool("?" in email.body and "you" in text)


def priority(email: Email, category: str, actions: list[ActionItem],
             reference: date = REFERENCE_DATE) -> tuple[str, list[str]]:
    text = f"{email.subject}\n{email.body}".lower()
    reasons: list[str] = []
    score = 0
    if any(p in text for p in ("urgent", "asap", "immediately",
                               "critical", "outage", "suspicious login",
                               "overdue", "production incident")):
        score += 4
        reasons.append("urgency language")
    deadlines = [date.fromisoformat(a.deadline) for a in actions
                 if a.deadline]
    if deadlines:
        nearest = min(deadlines)
        if nearest <= reference:
            score += 5
            reasons.append("deadline today or past")
        elif nearest == reference + timedelta(days=1):
            score += 3
            reasons.append("deadline tomorrow")
        elif nearest <= reference + timedelta(days=3):
            score += 1
            reasons.append("deadline within 3 days")
    if category == "security":
        score += 2
        reasons.append("security category")
    if actions and any(a.owner == "You" for a in actions):
        score += 1
        reasons.append("action owned by you")
    if category == "newsletter" or "for your information" in text \
            or "no action needed" in text:
        score -= 4
        reasons.append("informational")
    if "thank you" in text and not actions:
        score -= 2
        reasons.append("thank-you note")
    if score >= 6:
        return "urgent", reasons
    if score >= 3:
        return "high", reasons
    if score <= -2:
        return "low", reasons
    return "normal", reasons or ["no urgency signal"]


def extractive_summary(email: Email, category: str,
                       actions: list[ActionItem],
                       max_sentences: int = 2) -> tuple[str, list[str]]:
    sentences = split_sentences(email.body)
    if not sentences:
        return email.subject, []
    subject_words = {w for w in re.findall(r"[a-z]+", email.subject.lower())
                     if w not in STOPWORDS}
    action_sources = {a.source_sentence for a in actions}
    scored: list[tuple[float, int, str]] = []
    for i, sentence in enumerate(sentences):
        lower = sentence.lower()
        words = set(re.findall(r"[a-z]+", lower))
        score = len(words & subject_words) * 1.5
        score += sum(weight for phrase, weight in
                     CATEGORY_KEYWORDS.get(category, {}).items()
                     if phrase in lower) * 0.4
        if sentence in action_sources:
            score += 4
        if re.search(r"\b(deadline|due|today|tomorrow|urgent|please)\b",
                     lower):
            score += 2
        if re.search(r"\d", sentence):
            score += 1
        if i == 0:
            score += 1
        if any(p in lower for p in ("thank you", "best regards", "regards",
                                    "unsubscribe")):
            score -= 5
        scored.append((score, i, sentence))
    chosen = sorted(scored, reverse=True)[:max_sentences]
    chosen.sort(key=lambda item: item[1])
    sources = [s for _, _, s in chosen]
    return " ".join(sources), sources


def thread_key(subject: str) -> str:
    cleaned = re.sub(r"^\s*((re|fwd?|fw)\s*:\s*)+", "", subject,
                     flags=re.I)
    cleaned = re.sub(r"\[[^\]]+\]", " ", cleaned)
    return re.sub(r"\W+", " ", cleaned.lower()).strip()


def _word_set(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOPWORDS}


def summarise_email(value: Email | dict[str, Any] | str,
                    reference: date = REFERENCE_DATE) -> EmailSummary:
    email = Email.from_any(value)
    category, scores = classify(email)
    actions = extract_actions(email, reference)
    prio, reasons = priority(email, category, actions, reference)
    summary, sources = extractive_summary(email, category, actions)
    return EmailSummary(
        message_id=email.message_id,
        sender=email.sender,
        subject=email.subject,
        category=category,
        category_scores=scores,
        priority=prio,
        priority_reasons=reasons,
        summary=summary,
        summary_sources=sources,
        action_items=actions,
        reply_needed=reply_needed(email, actions),
        thread_key=thread_key(email.subject),
    )


def group_threads(summaries: list[EmailSummary]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for summary in summaries:
        groups[summary.thread_key].append(
            summary.message_id or summary.subject)
    return dict(groups)


def mark_duplicates(emails: list[Email],
                    summaries: list[EmailSummary]) -> None:
    """Mark near-duplicates by subject + body Jaccard similarity."""
    for i in range(len(emails)):
        for j in range(i):
            if summaries[i].thread_key != summaries[j].thread_key:
                continue
            a, b = _word_set(emails[i].body), _word_set(emails[j].body)
            similarity = len(a & b) / len(a | b) if a | b else 1.0
            if similarity >= 0.85:
                summaries[i].duplicate_of = (
                    summaries[j].message_id or summaries[j].subject)
                break


def daily_digest(values: Iterable[Email | dict[str, Any] | str],
                 reference: date = REFERENCE_DATE) -> dict[str, Any]:
    emails = [Email.from_any(v) for v in values]
    summaries = [summarise_email(e, reference) for e in emails]
    mark_duplicates(emails, summaries)
    active = [s for s in summaries if not s.duplicate_of]
    urgent = [s for s in active if s.priority == "urgent"]
    action = [s for s in active if s not in urgent and
              (s.action_items or s.reply_needed or s.priority == "high")]
    fyi = [s for s in active if s not in urgent and s not in action]
    return {
        "reference_date": reference.isoformat(),
        "total": len(summaries),
        "duplicates_removed": len(summaries) - len(active),
        "threads": group_threads(summaries),
        "urgent": [s.to_dict() for s in urgent],
        "action": [s.to_dict() for s in action],
        "fyi": [s.to_dict() for s in fyi],
    }


def render_digest(digest: dict[str, Any]) -> str:
    lines = [f"Daily inbox digest — {digest['reference_date']}",
             f"{digest['total']} emails, "
             f"{digest['duplicates_removed']} duplicate(s) removed", ""]
    for title, key in (("URGENT", "urgent"), ("ACTION", "action"),
                       ("FYI", "fyi")):
        lines.append(f"## {title} ({len(digest[key])})")
        for item in digest[key]:
            lines.append(
                f"- [{item['priority']}/{item['category']}] "
                f"{item['subject']} — {item['summary']}")
            for action in item["action_items"]:
                due = f", due {action['deadline']}" if action["deadline"] \
                    else ""
                lines.append(f"  * {action['owner']}: {action['text']}{due}")
            if item["reply_needed"]:
                lines.append("  * Reply needed")
        lines.append("")
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Original synthetic labelled evaluation set. Every person, company, and
# message below was invented for this project.
# ---------------------------------------------------------------------------

def _e(mid: str, sender: str, subject: str, body: str, category: str,
       prio: str, actions: list[tuple[str, str, str | None]],
       key: str) -> dict[str, Any]:
    return {"id": mid, "from": sender, "subject": subject, "body": body,
            "label_category": category, "label_priority": prio,
            "label_actions": actions, "label_key_sentence": key}


SYNTHETIC_EMAILS: list[dict[str, Any]] = [
    _e("e01", "Security Team <security@northwind.example>",
       "Security alert: suspicious login",
       "We detected a suspicious login attempt on your account. "
       "Please reset your password today. "
       "Contact the security team if this was not you.",
       "security", "urgent",
       [("reset", "You", "2026-12-28")],
       "suspicious login attempt"),
    _e("e02", "Billing <billing@cloudhost.example>",
       "Invoice 1042 payment due",
       "Invoice 1042 for cloud hosting is ready. "
       "Please pay the amount due by tomorrow. "
       "A receipt will be emailed after payment.",
       "finance", "high",
       [("pay", "You", "2026-12-29")],
       "Please pay the amount due"),
    _e("e03", "Maya Chen <maya@northwind.example>",
       "Meeting invite: planning session",
       "You are invited to a planning meeting on Tuesday. "
       "The agenda covers the roadmap and staffing. "
       "Please confirm your attendance.",
       "meeting", "normal",
       [("confirm", "You", None)],
       "planning meeting on Tuesday"),
    _e("e04", "People Team <hr@northwind.example>",
       "HR policy update",
       "The leave policy has been updated for all employee groups. "
       "This note is for your information. No action needed.",
       "hr", "low", [], "leave policy has been updated"),
    _e("e05", "Arjun Mehta <arjun@northwind.example>",
       "Project launch checklist",
       "The launch checklist is nearly complete. "
       "Priya to send the launch report by Friday. "
       "The remaining milestone is final testing.",
       "project", "normal",
       [("send", "Priya", "2027-01-01")],
       "Priya to send the launch report"),
    _e("e06", "Community <newsletter@datacraft.example>",
       "Weekly digest: data stories",
       "This week in data: three community news stories and a webinar. "
       "Read more on the site. Unsubscribe at any time.",
       "newsletter", "low", [], "three community news stories"),
    _e("e07", "Support Desk <support@northwind.example>",
       "Support case: reporting outage",
       "There is an outage in the reporting service. "
       "Please check the incident ticket today. "
       "The support case will stay open until service returns.",
       "support", "urgent",
       [("check", "You", "2026-12-28")],
       "outage in the reporting service"),
    _e("e08", "Billing <billing@cloudhost.example>",
       "Receipt for December payment",
       "Your receipt for the December invoice payment is attached. "
       "This email is for your information. No action needed.",
       "finance", "low", [], "receipt for the December invoice"),
    _e("e09", "Sara Iqbal <sara@client.example>",
       "Urgent: reschedule client meeting",
       "We must reschedule the client meeting planned for this afternoon. "
       "Please confirm the new call time today. "
       "The agenda is unchanged.",
       "meeting", "urgent",
       [("confirm", "You", "2026-12-28")],
       "reschedule the client meeting"),
    _e("e10", "Recruitment <hr@northwind.example>",
       "Interview schedule for candidate",
       "The candidate interview panel is ready. "
       "Please schedule the interview by tomorrow. "
       "Recruitment will share the candidate notes.",
       "hr", "high",
       [("schedule", "You", "2026-12-29")],
       "schedule the interview by tomorrow"),
    _e("e11", "Arjun Mehta <arjun@northwind.example>",
       "Project status update",
       "The project status update shows the release milestone is complete. "
       "Testing results were shared with the team. "
       "No action needed this week.",
       "project", "low", [], "release milestone is complete"),
    _e("e12", "Lena Park <lena@northwind.example>",
       "Question about the budget file",
       "I am preparing the quarterly summary. "
       "Could you share the budget file by Wednesday? "
       "The finance figures are due after that.",
       "finance", "normal",
       [("share", "You", "2026-12-30")],
       "share the budget file"),
    _e("e13", "Security Team <security@northwind.example>",
       "Enrol in multi-factor authentication",
       "Multi-factor authentication becomes mandatory next month. "
       "Please enrol in MFA by 30 December 2026. "
       "The security guide explains each step.",
       "security", "high",
       [("enrol", "You", "2026-12-30")],
       "enrol in MFA by 30 December"),
    _e("e14", "Billing <billing@supplier.example>",
       "Overdue invoice payment",
       "Invoice 778 is overdue and payment is still outstanding. "
       "Please pay the amount due today. "
       "Billing may pause the service if payment is not received.",
       "finance", "urgent",
       [("pay", "You", "2026-12-28")],
       "Invoice 778 is overdue"),
    _e("e15", "Events <newsletter@datacraft.example>",
       "Webinar: practical dashboards",
       "Our newsletter invites you to a webinar on practical dashboards. "
       "Please register if you would like to attend. "
       "Unsubscribe to stop these emails.",
       "newsletter", "low",
       [("register", "You", None)],
       "webinar on practical dashboards"),
    _e("e16", "Maya Chen <maya@northwind.example>",
       "Sprint bug assignment",
       "A login bug is blocking the sprint release. "
       "Omar to fix the bug by Wednesday. "
       "The project board has the reproduction steps.",
       "project", "normal",
       [("fix", "Omar", "2026-12-30")],
       "Omar to fix the bug"),
    _e("e17", "Maya Chen <maya@northwind.example>",
       "Meeting minutes and decisions",
       "The meeting minutes record two decisions from the agenda. "
       "The next meeting is scheduled for January. "
       "No action needed from this note.",
       "meeting", "low", [], "meeting minutes record two decisions"),
    _e("e18", "People Team <hr@northwind.example>",
       "Holiday calendar for 2027",
       "The employee holiday calendar for 2027 is published. "
       "This note is for your information. No action needed.",
       "hr", "low", [], "holiday calendar for 2027"),
    _e("e19", "Help Desk <support@northwind.example>",
       "Ticket update: office printer",
       "The support ticket for the office printer has a new update. "
       "A technician visit is booked for Thursday. "
       "No action needed from you.",
       "support", "low", [], "office printer has a new update"),
    _e("e20", "Lena Park <lena@northwind.example>",
       "Thank you",
       "Thank you for the helpful workshop notes. "
       "The examples were clear and practical. "
       "I appreciated the discussion.",
       "general", "low", [], "helpful workshop notes"),
    _e("e21", "Release Manager <release@northwind.example>",
       "Urgent deployment approval",
       "The production deployment is waiting for release approval. "
       "Please approve the deployment today. "
       "The project checklist is complete.",
       "project", "urgent",
       [("approve", "You", "2026-12-28")],
       "approve the deployment today"),
    _e("e22", "Finance <finance@northwind.example>",
       "Expense approval request",
       "An expense claim needs finance approval. "
       "Please review the expense report by Friday. "
       "The receipt images are attached.",
       "finance", "normal",
       [("review", "You", "2027-01-01")],
       "review the expense report"),
    _e("e23", "Board Office <board@northwind.example>",
       "Board meeting deck review",
       "The board meeting deck is ready for review. "
       "Please review the deck by tomorrow. "
       "The agenda and minutes are attached.",
       "meeting", "high",
       [("review", "You", "2026-12-29")],
       "review the deck by tomorrow"),
    _e("e24", "Recruitment <hr@northwind.example>",
       "Offer letter signature",
       "The candidate offer letter is ready. "
       "Please sign the offer letter today. "
       "Recruitment will confirm the start date after signature.",
       "hr", "urgent",
       [("sign", "You", "2026-12-28")],
       "sign the offer letter today"),
    # Deliberately hard cases: implicit request and vague deadline.
    _e("e25", "Maya Chen <maya@northwind.example>",
       "Project notes",
       "It would be great if someone could look at the project notes "
       "before the client sees them. The launch date is approaching.",
       "project", "normal",
       [("look", "Unassigned", None)],
       "look at the project notes"),
    _e("e26", "Arjun Mehta <arjun@northwind.example>",
       "Roadmap document",
       "Please update the roadmap document sometime soon. "
       "The project milestone list is attached.",
       "project", "normal",
       [("update", "You", None)],
       "update the roadmap document"),
]


def evaluate(reference: date = REFERENCE_DATE) -> dict[str, Any]:
    category_correct = priority_correct = 0
    tp = fp = fn = 0
    deadline_total = deadline_correct = 0
    summary_hits = 0
    failures: list[dict[str, Any]] = []
    for item in SYNTHETIC_EMAILS:
        summary = summarise_email(item, reference)
        if summary.category == item["label_category"]:
            category_correct += 1
        else:
            failures.append({"id": item["id"], "field": "category",
                             "expected": item["label_category"],
                             "got": summary.category})
        if summary.priority == item["label_priority"]:
            priority_correct += 1
        else:
            failures.append({"id": item["id"], "field": "priority",
                             "expected": item["label_priority"],
                             "got": summary.priority})
        expected = item["label_actions"]
        matched_predicted: set[int] = set()
        for keyword, owner, deadline in expected:
            found = None
            for idx, action in enumerate(summary.action_items):
                if idx in matched_predicted:
                    continue
                if keyword.lower() in action.text.lower() \
                        and action.owner == owner:
                    found = idx
                    break
            if found is None:
                fn += 1
                failures.append({"id": item["id"], "field": "action",
                                 "expected": [keyword, owner, deadline],
                                 "got": [a.text for a in
                                         summary.action_items]})
            else:
                tp += 1
                matched_predicted.add(found)
                if deadline:
                    deadline_total += 1
                    if summary.action_items[found].deadline == deadline:
                        deadline_correct += 1
                    else:
                        failures.append({
                            "id": item["id"], "field": "deadline",
                            "expected": deadline,
                            "got": summary.action_items[found].deadline})
        fp += len(summary.action_items) - len(matched_predicted)
        if item["label_key_sentence"].lower() in summary.summary.lower():
            summary_hits += 1
        else:
            failures.append({"id": item["id"], "field": "summary",
                             "expected_contains":
                                 item["label_key_sentence"],
                             "got": summary.summary})
    total = len(SYNTHETIC_EMAILS)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "reference_date": reference.isoformat(),
        "emails": total,
        "category_accuracy": round(category_correct / total, 4),
        "priority_accuracy": round(priority_correct / total, 4),
        "action_precision": round(precision, 4),
        "action_recall": round(recall, 4),
        "action_f1": round(2 * precision * recall / (precision + recall), 4)
        if precision + recall else 0.0,
        "deadline_accuracy": round(deadline_correct / deadline_total, 4)
        if deadline_total else None,
        "deadline_cases": deadline_total,
        "summary_key_sentence_hit_rate": round(summary_hits / total, 4),
        "failures": failures,
        "note": "Synthetic, deliberately legible emails. Scores measure "
                "these rules on this set, not a real inbox.",
    }


def demo_digest() -> dict[str, Any]:
    sample = [SYNTHETIC_EMAILS[i] for i in (0, 1, 2, 3, 4, 5)]
    duplicate = dict(SYNTHETIC_EMAILS[1])
    duplicate["id"] = "e02-duplicate"
    duplicate["subject"] = "Re: Invoice 1042 payment due"
    thread_reply = dict(SYNTHETIC_EMAILS[2])
    thread_reply["id"] = "e03-reply"
    thread_reply["subject"] = "Re: Meeting invite: planning session"
    thread_reply["body"] = ("Thanks, the planning meeting time works. "
                            "Please share the agenda before Tuesday.")
    return daily_digest(sample + [duplicate, thread_reply])


def main() -> None:
    metrics = evaluate()
    digest = demo_digest()
    examples = {
        "digest_text": render_digest(digest),
        "digest": digest,
        "parsed_text_example": summarise_email(
            "From: Maya Chen <maya@northwind.example>\n"
            "To: You\n"
            "Subject: Project launch checklist\n\n"
            "Priya to send the launch report by Friday. "
            "Please confirm the release time today.").to_dict(),
    }
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "examples.json").write_text(
        json.dumps(examples, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items()
                      if k != "failures"}, indent=2))
    print(f"Failures: {len(metrics['failures'])}")
    print()
    print(examples["digest_text"])


if __name__ == "__main__":
    main()
