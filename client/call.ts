// Plays a scripted caller against the running agent server, turn by turn.
// Usage: npx tsc && node dist/call.js [baseUrl]
type TurnReply = {
  say: string;
  state: string;
  outcome: "in_progress" | "booked" | "transferred" | "abandoned";
  reason: string | null;
  booking: { booking_id: string; name: string; day: string; time: string } | null;
  latency_ms: number;
};

const base = process.argv[2] ?? "http://127.0.0.1:8000";
const script: Array<{ text: string; interrupted?: boolean }> = [
  { text: "hi, this is priya" },
  { text: "thursday", interrupted: true }, // caller talks over the prompt
  { text: "at four pm" },
  { text: "no wait, make it friday" },     // correction during the read-back
  { text: "yes please" },
];

async function post<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(base + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(5000),
  });
  if (!res.ok) throw new Error(`${path} -> HTTP ${res.status}`);
  return (await res.json()) as T;
}

async function main(): Promise<void> {
  const start = await post<{ call_id: string; say: string }>("/calls");
  console.log(`AGENT: ${start.say}`);
  for (const turn of script) {
    console.log(`CALLER${turn.interrupted ? " (interrupts)" : ""}: ${turn.text}`);
    const r = await post<TurnReply>(`/calls/${start.call_id}/turn`, turn);
    console.log(`AGENT: ${r.say}   [${r.state}, ${r.latency_ms} ms]`);
    if (r.outcome !== "in_progress") {
      console.log(`RESULT: ${r.outcome}${r.booking ? ` ${r.booking.day} ${r.booking.time} (${r.booking.booking_id})` : ""}`);
      return;
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
