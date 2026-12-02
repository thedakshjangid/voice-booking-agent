"""HTTP layer.

Two ways in:
1. /calls/...          run the built-in call flow turn by turn (used by the
                       TypeScript client and the simulator).
2. /webhook/tool-calls the tool-call webhook a voice AI platform (Vapi / Retell
                       style) sends when its LLM wants to check or book a slot.
                       Requests are signed with HMAC-SHA256 so nobody else can
                       book appointments, and the tool call id doubles as the
                       idempotency key so platform retries never double-book.

Run:  uvicorn voice_agent.server:app --reload
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import time

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from .agent import Agent
from .booking import BookingClient, BookingError, ClinicCalendar, TemporaryError
from .nlu import find_day, find_time, _clean
from .prompts import GREETING, SYSTEM_PROMPT

app = FastAPI(title="City Care voice booking agent")
calendar = ClinicCalendar()
calls: dict[str, Agent] = {}
SECRET = os.environ.get("WEBHOOK_SECRET", "dev-secret-change-me")


class Turn(BaseModel):
    text: str = Field(max_length=500)
    interrupted: bool = False


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/assistant-config")
def assistant_config():
    """Prompt + tool schema to paste into a voice platform's assistant settings."""
    def tool(name, desc, props, required):
        return {"type": "function", "function": {"name": name, "description": desc,
                "parameters": {"type": "object", "properties": props, "required": required}}}
    s = {"type": "string"}
    return {
        "system_prompt": SYSTEM_PROMPT,
        "first_message": GREETING,
        "tools": [
            tool("check_availability", "Free slots for a day, nearest to the asked time.", {"day": s, "time": s}, ["day"]),
            tool("book_appointment", "Book after the caller said yes.", {"name": s, "day": s, "time": s}, ["name", "day", "time"]),
            tool("transfer_to_human", "Hand the call to the front desk.", {"reason": s}, ["reason"]),
        ],
    }


@app.post("/calls")
def start_call():
    agent = Agent(BookingClient(calendar))
    calls[agent.call_id] = agent
    return {"call_id": agent.call_id, "say": GREETING}


@app.post("/calls/{call_id}/turn")
def turn(call_id: str, body: Turn):
    agent = calls.get(call_id)
    if agent is None:
        raise HTTPException(404, "unknown call")
    t0 = time.perf_counter()
    reply = agent.respond(body.text, interrupted=body.interrupted)
    return {
        "say": reply,
        "state": agent.state,
        "outcome": agent.result.outcome,
        "reason": agent.result.reason,
        "booking": agent.result.booking,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def _verify(raw: bytes, signature: str | None):
    expected = hmac.new(SECRET.encode(), raw, hashlib.sha256).hexdigest()
    if not signature or not hmac.compare_digest(expected, signature):
        raise HTTPException(401, "bad signature")


def _norm_day(value: str | None) -> str | None:
    return find_day(_clean(value or ""))


def _norm_time(value: str | None) -> str | None:
    if not value:
        return None
    return find_time(_clean(value if any(c in value for c in ":amp") else f"at {value}"))


@app.post("/webhook/tool-calls")
async def tool_calls(request: Request, x_signature: str | None = Header(default=None)):
    raw = await request.body()
    _verify(raw, x_signature)
    payload = json.loads(raw)
    client = BookingClient(calendar)
    results = []
    for call in payload.get("message", {}).get("toolCallList", []):
        fn = call.get("function", {})
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args or "{}")
        try:
            if fn.get("name") == "check_availability":
                day = _norm_day(args.get("day"))
                if not day:
                    raise BookingError("could not understand the day")
                result = {"day": day, "slots": client.check(day, _norm_time(args.get("time")))}
            elif fn.get("name") == "book_appointment":
                day, t = _norm_day(args.get("day")), _norm_time(args.get("time"))
                if not (args.get("name") and day and t):
                    raise BookingError("name, day and time are all required")
                result = client.book(args["name"], day, t, idempotency_key=call["id"])
            elif fn.get("name") == "transfer_to_human":
                result = {"transfer": True, "reason": args.get("reason", "")}
            else:
                result = {"error": f"unknown tool {fn.get('name')}"}
        except BookingError as e:
            result = {"error": str(e)}
        except TemporaryError:
            result = {"error": "booking system busy, offer to transfer"}
        results.append({"toolCallId": call.get("id"), "result": json.dumps(result)})
    return {"results": results}
