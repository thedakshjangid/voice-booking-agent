import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from voice_agent import server
from voice_agent.agent import Agent
from voice_agent.booking import BookingClient, ClinicCalendar, TemporaryError
from voice_agent.nlu import parse


# ---------------------------------------------------------------- understanding speech
@pytest.mark.parametrize("text,day,time", [
    ("tuesday", "tuesday", None),
    ("tuesdy at 11 am", "tuesday", "11:00"),               # misheard day
    ("half past ten in the morning", None, "10:30"),
    ("at two thirty", None, "14:30"),                      # clinic hours: 2:30 means pm
    ("no not tuesday, thursday at 4 pm", "thursday", "16:00"),   # last value wins
    ("the one on friday", "friday", None),                 # "one" is not a time here
    ("can I come on sunday", "sunday", None),
])
def test_parse_days_and_times(text, day, time):
    p = parse(text)
    assert p.day == day
    assert p.time == time


def test_parse_name_and_intents():
    assert parse("my name is anita").name == "Anita"
    assert parse("it's sun jay").name in (None, "Sun")      # garbled names are not trusted blindly
    assert parse("can I talk to a real person").intent == "human"
    assert parse("yes please").yes and not parse("no").yes


# ---------------------------------------------------------------- call flow
def call(lines, calendar=None, **client_kw):
    agent = Agent(BookingClient(calendar or ClinicCalendar(), sleep=lambda s: None, **client_kw))
    replies = [agent.respond(l) for l in lines]
    return agent, replies


def test_happy_path_books_after_readback():
    agent, replies = call(["it's anita", "tuesday", "10 am", "yes"])
    assert "Tuesday at 10 am. Shall I book" in replies[2]
    assert agent.result.outcome == "booked"
    assert agent.result.booking["time"] == "10:00"


def test_correction_at_readback_uses_new_value():
    agent, replies = call(["it's anita", "tuesday", "10 am", "no wait, make it friday", "yes"])
    assert "Friday at 10 am" in replies[3]
    assert agent.result.booking["day"] == "friday"


def test_change_words_without_value_do_not_book():
    agent, replies = call(["it's anita", "tuesday", "10 am", "actually can we do pm instead"])
    assert agent.result.outcome == "in_progress"
    assert "change" in replies[-1].lower()


def test_taken_slot_offers_nearest_free_times():
    cal = ClinicCalendar()
    cal.taken.add(("thursday", "16:00"))
    agent, replies = call(["rahul", "thursday", "4 pm"], cal)
    assert "taken" in replies[-1] and "4:30 pm" in replies[-1]


def test_sunday_is_closed():
    agent, replies = call(["rahul", "sunday"])
    assert "closed on Sunday" in replies[-1]


def test_two_misses_hand_over_to_human():
    agent, _ = call(["rahul", "blah blah", "hmm what"])
    assert agent.result.outcome == "transferred"
    assert "could not understand" in agent.result.reason


def test_caller_asking_for_person_is_transferred_immediately():
    agent, _ = call(["I want to speak to the receptionist"])
    assert agent.result.outcome == "transferred"


def test_barge_in_is_counted_and_handled():
    agent = Agent(BookingClient(ClinicCalendar()))
    agent.respond("raj")
    agent.respond("friday", interrupted=True)
    assert agent.barge_ins == 1 and agent.state == "time"


# ---------------------------------------------------------------- booking backend
def test_retries_recover_from_flaky_backend():
    client = BookingClient(ClinicCalendar(), failure_rate=0.5, retries=5, seed=3, sleep=lambda s: None)
    assert client.check("monday", "10:00") == ["10:00"]
    assert client.retried >= 1


def test_gives_up_after_retries_and_transfers():
    agent, replies = call(["rahul", "monday", "10 am"], failure_rate=1.0, retries=1)
    assert agent.result.outcome == "transferred"
    assert "isn't responding" in replies[-1]


def test_idempotency_key_prevents_double_booking():
    cal = ClinicCalendar()
    a = cal.book("Ravi", "monday", "10:00", "key-1")
    b = cal.book("Ravi", "monday", "10:00", "key-1")       # same request retried
    assert a["booking_id"] == b["booking_id"] and len(cal.bookings) == 1


# ---------------------------------------------------------------- webhook
@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(server, "calendar", ClinicCalendar())
    return TestClient(server.app)


def signed(body: dict) -> tuple[bytes, dict]:
    raw = json.dumps(body).encode()
    sig = hmac.new(server.SECRET.encode(), raw, hashlib.sha256).hexdigest()
    return raw, {"x-signature": sig, "content-type": "application/json"}


def tool_call(call_id, name, args):
    return {"message": {"type": "tool-calls", "toolCallList": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}]}}


def test_webhook_rejects_unsigned_requests(api):
    r = api.post("/webhook/tool-calls", json=tool_call("c1", "check_availability", {"day": "monday"}))
    assert r.status_code == 401


def test_webhook_check_and_book_is_idempotent(api):
    raw, h = signed(tool_call("c1", "check_availability", {"day": "Monday", "time": "10am"}))
    res = json.loads(api.post("/webhook/tool-calls", content=raw, headers=h).json()["results"][0]["result"])
    assert res["slots"] == ["10:00"]
    raw, h = signed(tool_call("c2", "book_appointment", {"name": "Priya", "day": "monday", "time": "10:00"}))
    first = api.post("/webhook/tool-calls", content=raw, headers=h).json()
    again = api.post("/webhook/tool-calls", content=raw, headers=h).json()   # platform retry
    assert first == again
    assert len(server.calendar.bookings) == 1


def test_turn_endpoint_runs_a_call(api):
    call_id = api.post("/calls").json()["call_id"]
    for text in ["it's emma", "wednesday", "at eleven am"]:
        r = api.post(f"/calls/{call_id}/turn", json={"text": text}).json()
    assert r["state"] == "confirm"
    r = api.post(f"/calls/{call_id}/turn", json={"text": "yes"}).json()
    assert r["outcome"] == "booked" and r["booking"]["time"] == "11:00"


def test_simulator_smoke():
    from sim.run import run_call
    row = run_call("happy", seed=1, noise=0.0)
    assert row["outcome"] == "booked" and row["correct_booking"]
