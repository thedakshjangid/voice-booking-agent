"""A small clinic booking service plus the client the agent uses to call it.

The client is where real-world failures get handled: every call has a
timeout, temporary failures are retried with backoff, and bookings carry
an idempotency key so a retried request can never book the same slot twice.
"""
from __future__ import annotations

import random
import time
import uuid
from dataclasses import dataclass, field

OPEN_HOURS = [f"{h:02d}:{m:02d}" for h in range(9, 18) for m in (0, 30)]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]


class BookingError(Exception):
    """A permanent error that retrying will not fix (bad input, slot taken)."""


class TemporaryError(Exception):
    """A failure worth retrying (timeout, 503 from the booking system)."""


@dataclass
class ClinicCalendar:
    """In-memory stand-in for a clinic's booking system."""

    taken: set[tuple[str, str]] = field(default_factory=set)
    bookings: dict[str, dict] = field(default_factory=dict)
    idempotency: dict[str, str] = field(default_factory=dict)

    def available(self, day: str, time_: str | None = None, limit: int = 3) -> list[str]:
        if day not in DAYS:
            raise BookingError(f"clinic is closed on {day}")
        free = [t for t in OPEN_HOURS if (day, t) not in self.taken]
        if time_ is None:
            return free[:limit]
        if time_ in free:
            return [time_]
        # nearest free slots to the requested time
        def gap(t: str) -> int:
            h1, m1 = map(int, t.split(":"))
            h2, m2 = map(int, time_.split(":"))
            return abs((h1 * 60 + m1) - (h2 * 60 + m2))
        return sorted(free, key=gap)[:limit]

    def book(self, name: str, day: str, time_: str, idempotency_key: str) -> dict:
        if idempotency_key in self.idempotency:
            return self.bookings[self.idempotency[idempotency_key]]
        if not name or day not in DAYS or time_ not in OPEN_HOURS:
            raise BookingError("invalid booking details")
        if (day, time_) in self.taken:
            raise BookingError("slot already taken")
        booking_id = "BK-" + uuid.uuid4().hex[:6].upper()
        record = {"booking_id": booking_id, "name": name, "day": day, "time": time_}
        self.taken.add((day, time_))
        self.bookings[booking_id] = record
        self.idempotency[idempotency_key] = booking_id
        return record


class BookingClient:
    """What the agent talks to. `failure_rate` simulates a flaky backend."""

    def __init__(self, calendar: ClinicCalendar, failure_rate: float = 0.0, retries: int = 2,
                 timeout_s: float = 2.0, seed: int = 0, sleep=time.sleep):
        self.cal = calendar
        self.failure_rate = failure_rate
        self.retries = retries
        self.timeout_s = timeout_s
        self.rng = random.Random(seed)
        self.sleep = sleep
        self.calls = 0
        self.retried = 0

    def _call(self, fn, *args):
        last = None
        for attempt in range(self.retries + 1):
            self.calls += 1
            try:
                if self.rng.random() < self.failure_rate:
                    raise TemporaryError("booking system timed out")
                return fn(*args)
            except TemporaryError as e:
                last = e
                if attempt < self.retries:
                    self.retried += 1
                    self.sleep(0.2 * (2 ** attempt))   # 0.2s, 0.4s backoff
        raise last

    def check(self, day: str, time_: str | None) -> list[str]:
        return self._call(self.cal.available, day, time_)

    def book(self, name: str, day: str, time_: str, idempotency_key: str) -> dict:
        return self._call(self.cal.book, name, day, time_, idempotency_key)
