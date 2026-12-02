"""Turn a (possibly misheard) caller transcript into intents and slot values.

Speech recognition on phone audio drops and swaps words, so every extractor
here is forgiving: it fuzzy-matches day names, understands spoken times
("ten thirty", "half past four", "10:30") and spots corrections such as
"no, not Thursday, Tuesday" where the LAST mentioned value wins.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import get_close_matches

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]  # sunday is recognised so the agent can say "we're closed"
RELATIVE_DAYS = {"today": 0, "tomorrow": 1}
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
MINUTE_WORDS = {"fifteen": 15, "thirty": 30, "forty five": 45, "forty-five": 45}
KNOWN_NAMES = ["rahul", "amit", "arjun", "raj", "anita", "sanjay", "ravi", "priya", "neha", "sneha",
               "david", "sarah", "emma", "meera", "vikram", "ananya"]

YES = {"yes", "yeah", "yep", "correct", "right", "sure", "okay", "ok", "haan", "confirm", "perfect"}
NO = {"no", "nope", "nah", "wrong", "incorrect"}
HUMAN = ["human", "agent", "person", "receptionist", "someone", "representative", "operator"]
CORRECTION = {"not", "actually", "sorry", "instead", "wait", "change", "no"}


@dataclass
class Parse:
    intent: str | None = None          # book | cancel | human | None
    yes: bool = False
    no: bool = False
    day: str | None = None
    time: str | None = None            # "HH:MM", 24h
    name: str | None = None
    correction: bool = False
    words: list[str] = field(default_factory=list)


def _clean(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = re.sub(r"(\d)\s*([ap])\.?m\b\.?", r"\1 \2m", text)   # "10am", "4 p.m." -> "10 am", "4 pm"
    text = re.sub(r"[^a-z0-9:' ]+", " ", text)
    return text.split()


def find_day(words: list[str]) -> str | None:
    """Return the last day mentioned, fuzzy-matching misheard names ("tuesdy")."""
    found = None
    for w in words:
        if w in RELATIVE_DAYS:
            found = w
            continue
        if len(w) < 5:          # "two", "sun" etc. are too short to guess from
            continue
        match = get_close_matches(w, DAYS, n=1, cutoff=0.75)
        if match:
            found = match[0]
    return found


def _hour_24(hour: int, words_after: list[str], words_all: list[str]) -> int:
    tail = " ".join(words_after[:3])
    if "pm" in tail or "afternoon" in words_all or "evening" in words_all:
        return hour + 12 if hour < 12 else hour
    if "am" in tail or "morning" in words_all:
        return 0 if hour == 12 else hour
    # No am/pm said: a clinic is open 9-18, so 1-6 means afternoon.
    return hour + 12 if 1 <= hour <= 6 else hour


def find_time(words: list[str]) -> str | None:
    """Return the last time mentioned as HH:MM (24h)."""
    found = None
    text = " ".join(words)
    for i, w in enumerate(words):
        m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?", w)
        hour = minute = None
        if m and 1 <= int(m.group(1)) <= 12:
            hour, minute = int(m.group(1)), int(m.group(2) or 0)
        elif w in NUMBER_WORDS:
            prev = words[i - 1] if i else ""
            if prev in ("the", "on") and w in ("one", "two"):   # "the one", "on two" are rarely times
                continue
            hour, minute = NUMBER_WORDS[w], 0
            nxt = " ".join(words[i + 1:i + 3])
            for mw, mv in MINUTE_WORDS.items():
                if nxt.startswith(mw):
                    minute = mv
                    break
            if prev == "past" and i >= 2 and words[i - 2] == "half":
                minute = 30
        if hour is None:
            continue
        # need some time context so a stray "two" from ASR noise isn't taken as 2 pm
        context = words[max(0, i - 2):i + 3]
        has_ctx = (
            bool(m)
            or any(c in context for c in ("at", "am", "pm", "o'clock", "oclock", "around", "past", "by"))
            or any(c in words for c in ("morning", "afternoon", "evening"))
            or any(mw.split()[0] in context for mw in MINUTE_WORDS)
        )
        if not has_ctx:
            continue
        h24 = _hour_24(hour, words[i + 1:], words)
        found = f"{h24:02d}:{minute:02d}"
    if found is None and "noon" in text:
        found = "12:00"
    return found


def find_name(words: list[str]) -> str | None:
    for i, w in enumerate(words):
        if w in ("name", "this", "i'm", "im", "am") and i + 1 < len(words):
            cand = words[i + 1] if words[i + 1] not in ("is", "'s") else (words[i + 2] if i + 2 < len(words) else "")
            match = get_close_matches(cand, KNOWN_NAMES, n=1, cutoff=0.8)
            if match:
                return match[0].title()
            if cand.isalpha() and cand not in ("calling", "here", "a", "the", "looking", "not", "trying"):
                return cand.title()
    for w in words:
        match = get_close_matches(w, KNOWN_NAMES, n=1, cutoff=0.85)
        if match:
            return match[0].title()
    return None


def parse(text: str) -> Parse:
    words = _clean(text)
    p = Parse(words=words)
    joined = " ".join(words)
    if any(h in words for h in HUMAN) or "real person" in joined:
        p.intent = "human"
    elif "cancel" in words:
        p.intent = "cancel"
    elif any(w in words for w in ("book", "appointment", "booking", "schedule", "checkup", "visit", "see")):
        p.intent = "book"
    p.yes = bool(YES & set(words)) and not (NO & set(words))
    p.no = bool(NO & set(words))
    p.day = find_day(words)
    p.time = find_time(words)
    p.name = find_name(words)
    p.correction = bool(CORRECTION & set(words)) and (p.day is not None or p.time is not None)
    return p
