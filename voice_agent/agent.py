"""The call flow: a small state machine that collects name, day and time,
checks availability, reads the booking back, and books it.

Fallback paths: re-prompt once when the agent can't understand, hand over
to a human on the second miss, on request, or if the booking system fails.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from . import prompts as P
from .booking import DAYS as OPEN_DAYS, BookingClient, BookingError, TemporaryError
from .nlu import parse

MAX_MISSES = 2      # misunderstand the same step twice -> human
MAX_TURNS = 14      # a booking call should never need more


@dataclass
class CallResult:
    outcome: str = "in_progress"      # booked | transferred | abandoned
    reason: str | None = None
    booking: dict | None = None


@dataclass
class Agent:
    client: BookingClient
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    state: str = "name"
    name: str | None = None
    day: str | None = None
    time: str | None = None
    misses: int = 0
    turns: int = 0
    barge_ins: int = 0
    last_prompt: str = P.GREETING
    result: CallResult = field(default_factory=CallResult)
    transcript: list[tuple[str, str]] = field(default_factory=list)

    # ------------------------------------------------------------ helpers
    def _say(self, text: str) -> str:
        self.last_prompt = text
        self.transcript.append(("agent", text))
        return text

    def _transfer(self, reason: str, line: str = P.TRANSFER) -> str:
        self.result = CallResult("transferred", reason)
        self.state = "done"
        return self._say(line)

    def _miss(self) -> str:
        self.misses += 1
        if self.misses >= MAX_MISSES:
            return self._transfer(f"could not understand caller at step '{self.state}'")
        return self._say(P.REPROMPT.get(self.state, P.REPROMPT["confirm"]))

    def _next_question(self) -> str:
        """Ask for whatever is still missing, or check the slot when all is known."""
        self.misses = 0
        if not self.name:
            self.state = "name"
            return self._say(P.ASK_NAME)
        if self.day and self.day not in OPEN_DAYS:          # say it now, not after asking the time
            bad, self.day, self.state = self.day, None, "day"
            return self._say(P.CLOSED.format(day=bad.title()))
        if not self.day:
            self.state = "day"
            return self._say(P.ASK_DAY.format(name=self.name))
        if not self.time:
            self.state = "time"
            return self._say(P.ASK_TIME.format(day=self.day.title()))
        return self._check_slot()

    def _check_slot(self) -> str:
        try:
            slots = self.client.check(self.day, self.time)
        except BookingError:
            bad = self.day
            self.day, self.state = None, "day"
            return self._say(P.CLOSED.format(day=bad.title()))
        except TemporaryError:
            return self._transfer("booking system unavailable", P.TRANSFER_ERROR)
        if slots == [self.time]:
            self.state = "confirm"
            return self._say(P.CONFIRM.format(name=self.name, day=self.day.title(), time=P.say_time(self.time)))
        self.state = "time"
        wanted, self.time = self.time, None
        options = " or ".join(P.say_time(s) for s in slots)
        return self._say(P.OFFER.format(time=P.say_time(wanted), day=self.day.title(), options=options))

    # ------------------------------------------------------------ main entry
    def respond(self, caller_text: str, interrupted: bool = False) -> str:
        """Handle one caller turn. `interrupted` means the caller spoke over the agent."""
        if self.state == "done":
            return self._say(P.GOODBYE)
        self.turns += 1
        if interrupted:
            self.barge_ins += 1        # stop talking, listen to what they said
        self.transcript.append(("caller", caller_text))
        if self.turns > MAX_TURNS:
            return self._transfer("call too long")

        p = parse(caller_text)
        if not p.words:
            return self._miss()                       # silence or noise only
        if p.intent == "human":
            return self._transfer("caller asked for a person")
        if p.intent == "cancel":
            return self._transfer("cancellation (handled by front desk)")
        if any(w in p.words for w in ("repeat", "pardon")) or p.words in (["sorry"], ["what"]):
            return self._say(self.last_prompt)

        progressed = False
        if p.name and (self.state == "name" or not self.name):
            self.name, progressed = p.name, True
        elif self.state == "name" and len(p.words) == 1 and p.words[0].isalpha() and not (p.yes or p.no):
            self.name, progressed = p.words[0].title(), True     # caller just said their name
        if p.day and p.day != self.day:
            self.day, progressed = p.day, True
        if p.time and p.time != self.time:
            self.time, progressed = p.time, True

        if self.state == "confirm":
            if progressed:                       # a correction during read-back
                return self._next_question()
            wants_change = bool({"actually", "instead", "wait", "change", "different"} & set(p.words))
            if p.yes and not wants_change:
                return self._book()
            if p.no or wants_change:       # "actually ... instead" with the new value lost in ASR
                self.state = "change"
                return self._say(P.WHAT_TO_CHANGE)
            return self._miss()

        if self.state == "change":
            if progressed:
                return self._next_question()
            if "day" in p.words:
                self.day = None
                return self._next_question()
            if "time" in p.words:
                self.time = None
                return self._next_question()
            return self._miss()

        if progressed:
            return self._next_question()
        if p.intent == "book" and self.state == "name" and self.turns == 1:
            return self._say(P.ASK_NAME)               # "I want to book" before giving a name
        return self._miss()

    def _book(self) -> str:
        key = f"{self.call_id}:{self.name}:{self.day}:{self.time}"
        try:
            rec = self.client.book(self.name, self.day, self.time, key)
        except BookingError:
            self.state, self.time = "time", None       # slot got taken meanwhile
            return self._check_after_conflict()
        except TemporaryError:
            return self._transfer("booking system unavailable", P.TRANSFER_ERROR)
        self.result = CallResult("booked", booking=rec)
        self.state = "done"
        return self._say(P.BOOKED.format(day=rec["day"].title(), time=P.say_time(rec["time"]), booking_id=rec["booking_id"]))

    def _check_after_conflict(self) -> str:
        return self._say(P.ASK_TIME.format(day=self.day.title()))
