"""Simulated callers and a speech-recognition noise model.

A real voice agent never sees what the caller said, only what the speech
recogniser heard. `asr_noise` mimics the usual phone-line errors: similar
sounding words swapped (four/for, ten/then, Tuesday/Thursday), words
dropped, and filler words inserted.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from voice_agent.prompts import say_time

CONFUSIONS = {
    "four": ["for"], "for": ["four"], "two": ["to", "too"], "to": ["two"],
    "ten": ["then", "tin"], "eight": ["ate"], "one": ["won"],
    "tuesday": ["thursday", "tuesdy", "choose day"], "thursday": ["thirsty", "tuesday"],
    "friday": ["fry day"], "monday": ["mundy"], "am": ["um", "and"], "pm": ["p m", "bm"],
    "yes": ["yet", "yeah"], "no": ["know", "now"], "book": ["look", "boot"],
    "anita": ["a neeta"], "rahul": ["rah hool"], "sanjay": ["sun jay"], "ravi": ["ravvy"],
}
FILLERS = ["uh", "um", "like", "hmm"]

NAMES = ["Anita", "Rahul", "Sanjay", "Ravi", "Amit", "Arjun", "Sarah", "David", "Emma", "Raj"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]
TIMES = ["09:00", "09:30", "10:00", "10:30", "11:00", "12:00", "14:00", "15:30", "16:00", "17:00"]
SPOKEN_HOUR = {9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 2: "two", 3: "three", 4: "four", 5: "five"}


def asr_noise(text: str, rate: float, rng: random.Random) -> str:
    if rate <= 0:
        return text
    out = []
    for w in text.split():
        bare = re.sub(r"[^a-z']", "", w.lower())
        r = rng.random()
        if r < rate * 0.5 and bare in CONFUSIONS:
            out.append(rng.choice(CONFUSIONS[bare]))
        elif r < rate * 0.75:
            continue                                   # word dropped
        elif r < rate:
            out.extend([rng.choice(FILLERS), w])       # filler inserted
        else:
            out.append(w)
    return " ".join(out)


def speak_time(hhmm: str, rng: random.Random) -> str:
    h, m = map(int, hhmm.split(":"))
    h12 = h - 12 if h > 12 else h
    style = rng.random()
    if style < 0.4:
        return say_time(hhmm)                                  # "10 am", "3:30 pm"
    if m == 30 and style < 0.7:
        return f"half past {SPOKEN_HOUR.get(h12, h12)} in the {'morning' if h < 12 else 'afternoon'}"
    word = SPOKEN_HOUR.get(h12, str(h12))
    mins = "" if m == 0 else " thirty"
    return f"at {word}{mins} {'am' if h < 12 else 'pm'}"


@dataclass
class Scenario:
    kind: str
    name: str
    day: str
    time: str
    rng: random.Random
    second_day: str | None = None
    second_time: str | None = None
    corrected: bool = False
    asked_human: bool = False
    stalled: bool = False
    interrupt_turn: int | None = None
    accepted: str | None = None          # slot the caller accepted when theirs was taken
    turn: int = 0
    log: list[str] = field(default_factory=list)

    @property
    def goal(self) -> tuple[str, str]:
        day = self.second_day if (self.corrected and self.kind == "correct_day") else self.day
        t = self.second_time if (self.corrected and self.kind == "correct_time") else self.time
        return day, (self.accepted or t)

    def reply(self, agent_said: str, state: str) -> tuple[str, bool]:
        """What the caller says next, and whether they talk over the agent."""
        self.turn += 1
        r = self.rng
        interrupt = self.interrupt_turn == self.turn
        day, t = self.goal

        if self.kind == "human" and self.turn == 2 and not self.asked_human:
            self.asked_human = True
            return r.choice(["can I just talk to a real person", "I want to speak to the receptionist"]), interrupt
        if self.kind == "silence" and self.turn == 2 and not self.stalled:
            self.stalled = True
            return r.choice(["uh", "", "hmm"]), interrupt
        if "repeat" in agent_said.lower():
            pass

        if state == "name":
            if self.kind == "all_at_once" and self.turn == 1:
                return f"hi this is {self.name.lower()}, I want to book {day} {speak_time(t, r)}", interrupt
            return r.choice([f"my name is {self.name}", f"it's {self.name}", f"this is {self.name} calling", self.name]), interrupt
        if state == "day":
            if self.kind == "closed_day" and "closed" not in agent_said.lower() and self.turn <= 3:
                return "can I come on sunday", interrupt
            if interrupt:
                return f"sorry, {day}", True
            return r.choice([day, f"{day} please", f"how about {day}", f"I can do {day}"]), interrupt
        if state == "time":
            if "taken" in agent_said.lower():
                offered = agent_said.lower().split("can do", 1)[-1]
                options = re.findall(r"(\d{1,2}(?::\d{2})? [ap]m)", offered)
                if options:
                    pick = options[0]
                    h = int(pick.split(":")[0].split()[0])
                    m = int(pick.split(":")[1].split()[0]) if ":" in pick else 0
                    h24 = h + 12 if "pm" in pick and h != 12 else h
                    self.accepted = f"{h24:02d}:{m:02d}"
                    return f"okay {pick} works", interrupt
            return speak_time(t, r), interrupt
        if state == "confirm":
            # A real caller listens to the read-back and objects if it is wrong.
            said = agent_said.lower()
            heard_day = next((d for d in DAYS if d in said), None)
            heard_time = re.search(r"at (\d{1,2}(?::\d{2})? [ap]m)", said)
            wrong_day = heard_day is not None and heard_day != day
            wrong_time = heard_time is not None and heard_time.group(1) != say_time(t)
            if (wrong_day or wrong_time) and not (self.kind in ("correct_day", "correct_time") and not self.corrected):
                self.fixes = getattr(self, "fixes", 0) + 1
                return f"no, {day} at {speak_time(t, r)}", interrupt
            if self.kind in ("correct_day", "correct_time") and not self.corrected:
                self.corrected = True
                if self.kind == "correct_day":
                    return f"no wait, not {self.day}, make it {self.second_day}", interrupt
                return f"actually can we do {speak_time(self.second_time, r)} instead", interrupt
            return r.choice(["yes", "yes please", "yeah that's right", "correct"]), interrupt
        if state == "change":
            return f"the day, {day}", interrupt
        return "okay", interrupt


KINDS = ["happy", "all_at_once", "correct_day", "correct_time", "taken_slot",
         "closed_day", "interrupt", "silence", "human", "flaky_backend"]


def make_scenario(kind: str, seed: int) -> Scenario:
    r = random.Random(seed)
    day, second = r.sample(DAYS, 2)
    t, t2 = r.sample(TIMES, 2)
    s = Scenario(kind, r.choice(NAMES), day, t, r, second_day=second, second_time=t2)
    if kind == "interrupt":
        s.interrupt_turn = 2
    return s
