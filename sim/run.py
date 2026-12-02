"""Run simulated calls against the agent and write the metrics report.

    python -m sim.run            # 600 calls: 10 scenario types x 20 callers x 3 noise levels
"""
from __future__ import annotations

import csv
import json
import random
import statistics
import time
from pathlib import Path

from voice_agent.agent import Agent
from voice_agent.booking import BookingClient, ClinicCalendar
from voice_agent.prompts import GREETING
from sim.caller import KINDS, asr_noise, make_scenario

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
NOISE_LEVELS = [0.0, 0.1, 0.2]
CALLERS_PER_KIND = 20


def run_call(kind: str, seed: int, noise: float, retries: int = 2) -> dict:
    sc = make_scenario(kind, seed)
    cal = ClinicCalendar()
    if kind == "taken_slot":
        cal.taken.add((sc.day, sc.time))
    failure = 0.35 if kind == "flaky_backend" else 0.0
    client = BookingClient(cal, failure_rate=failure, retries=retries, seed=seed, sleep=lambda s: None)
    agent = Agent(client)
    asr_rng = random.Random(seed * 7 + int(noise * 100))
    said, latencies, turns = GREETING, [], 0
    while agent.state != "done" and turns < 16:
        text, interrupted = sc.reply(said, agent.state)
        heard = asr_noise(text, noise, asr_rng)
        t0 = time.perf_counter()
        said = agent.respond(heard, interrupted=interrupted)
        latencies.append((time.perf_counter() - t0) * 1000)
        turns += 1
    booked = agent.result.booking
    goal_day, goal_time = sc.goal
    correct = bool(booked) and booked["day"] == goal_day and booked["time"] == goal_time
    return {
        "kind": kind, "seed": seed, "noise": noise, "retries": retries,
        "outcome": agent.result.outcome if agent.state == "done" else "abandoned",
        "reason": agent.result.reason or "",
        "correct_booking": correct,
        "wrong_booking": bool(booked) and not correct,
        "turns": turns,
        "barge_ins": agent.barge_ins,
        "api_retries": client.retried,
        "p95_turn_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 3),
    }


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    contained = [r for r in rows if r["outcome"] == "booked"]
    expected_human = [r for r in rows if r["kind"] == "human"]
    bookable = [r for r in rows if r["kind"] != "human"]
    return {
        "calls": n,
        "containment_rate_pct": round(100 * len(contained) / n, 1),
        "containment_excl_human_requests_pct": round(
            100 * sum(r["outcome"] == "booked" for r in bookable) / len(bookable), 1) if bookable else None,
        "correct_booking_rate_pct": round(100 * sum(r["correct_booking"] for r in rows) / n, 1),
        "wrong_booking_rate_pct": round(100 * sum(r["wrong_booking"] for r in rows) / n, 1),
        "avg_turns_when_booked": round(statistics.mean(r["turns"] for r in contained), 2) if contained else None,
        "human_requests_transferred_pct": round(
            100 * sum(r["outcome"] == "transferred" for r in expected_human) / len(expected_human), 1) if expected_human else None,
        "p95_agent_turn_ms": round(max(r["p95_turn_ms"] for r in rows), 3),
    }


def main() -> dict:
    OUT.mkdir(exist_ok=True)
    rows = []
    for noise in NOISE_LEVELS:
        for kind in KINDS:
            for i in range(CALLERS_PER_KIND):
                rows.append(run_call(kind, seed=1000 + i * 31 + KINDS.index(kind), noise=noise))

    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by_noise = {f"{int(n * 100)}%": summarise([r for r in rows if r["noise"] == n]) for n in NOISE_LEVELS}
    by_kind = {k: summarise([r for r in rows if r["kind"] == k and r["noise"] == 0.1]) for k in KINDS}
    transfer_reasons: dict[str, int] = {}
    for r in rows:
        if r["outcome"] == "transferred" and r["kind"] != "human":
            key = r["reason"].split(" at step")[0] if "step" in r["reason"] else r["reason"]
            transfer_reasons[key] = transfer_reasons.get(key, 0) + 1

    # does retrying the booking API matter? same flaky-backend callers, no retries
    flaky_no_retry = [run_call("flaky_backend", 1000 + i * 31 + KINDS.index("flaky_backend"), 0.0, retries=0)
                      for i in range(CALLERS_PER_KIND * 5)]
    flaky_retry = [run_call("flaky_backend", 1000 + i * 31 + KINDS.index("flaky_backend"), 0.0, retries=2)
                   for i in range(CALLERS_PER_KIND * 5)]

    metrics = {
        "overall": summarise(rows),
        "by_asr_word_error": by_noise,
        "by_scenario_at_10pct_noise": by_kind,
        "transfer_reasons_excluding_requested": dict(sorted(transfer_reasons.items(), key=lambda x: -x[1])),
        "flaky_backend_35pct_failures": {
            "containment_without_retries_pct": summarise(flaky_no_retry)["containment_rate_pct"],
            "containment_with_2_retries_pct": summarise(flaky_retry)["containment_rate_pct"],
            "calls_each": len(flaky_retry),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
