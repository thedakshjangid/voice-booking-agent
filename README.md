# Voice Booking Agent

A phone receptionist that books clinic appointments by voice, built and tested the way a forward deployed engineer would do it for a client: map the call flow, wire it to the booking system, then break it with realistic calls and fix what fails.

![Results by speech-recognition error rate](reports/noise_chart.png)

## What it does

A caller rings City Care Clinic. The agent asks for their name, day and time, checks the calendar, reads the booking back, and books only after a clear yes.

```
AGENT:  Hi, this is Asha from City Care Clinic. I can book an appointment for you. What's your name?
CALLER: hi, this is priya
AGENT:  Thanks, Priya. Which day works for you? We're open Monday to Saturday.
CALLER (interrupts): thursday
AGENT:  And what time on Thursday? We have slots from 9 am to 5:30 pm.
CALLER: at four pm
AGENT:  Okay, Priya, Thursday at 4 pm. Shall I book that?
CALLER: no wait, make it friday
AGENT:  Okay, Priya, Friday at 4 pm. Shall I book that?
CALLER: yes please
AGENT:  Done. You're booked for Friday at 4 pm. Your booking ID is BK-17EB54. Anything else?
```

(Real output of `client/call.ts` against the running server.)

It handles the things that break phone bots:

- **Corrections**: "no, not Thursday, Tuesday" uses the newest value and reads it back again.
- **Interruptions**: the caller can talk over a prompt; the agent stops and uses what they said.
- **Misheard words**: day names are fuzzy-matched ("tuesdy" is Tuesday), spoken times are understood ("half past ten in the morning", "10am", "at two thirty"), and a stray "two" is not taken as 2 pm unless there is time context.
- **Taken or closed slots**: offers the three nearest free times; says straight away when the clinic is closed (Sunday).
- **Fallback paths**: one re-prompt when it doesn't understand, a hand-over to the front desk on the second miss, immediately if the caller asks for a person, or if the booking system is down.
- **Flaky backend**: every booking call has a timeout and up to 2 retries with backoff, and an idempotency key so a retry can never book the same slot twice.

## Results (600 simulated calls)

10 kinds of call (normal, everything said at once, day correction, time correction, slot taken, closed day, interruption, silence, asks for a person, flaky booking system) x 20 callers x 3 levels of speech-recognition error. The recognition errors copy real phone-line mistakes: four/for, ten/then, Tuesday/Thursday, dropped words and filler words.

| Recognition word errors | Contained (booked, no human) | Right slot booked | Wrong slot booked |
|---|---|---|---|
| 0% | 100% | 100% | 0% |
| 10% | 96.7% | 96.7% | 0% |
| 20% | 91.1% | 90.0% | 1.1% |

*Excludes the 60 calls where the caller asked for a person; 93% of those were handed over (at 20% errors the word "person" itself sometimes gets lost).*

- **Wrong bookings: 2 out of 600 calls (0.3%).** Reading the booking back before booking is what keeps this low: the simulated callers say "no" when the read-back is wrong, the same as real people.
- **Average 4.6 turns** for a successful booking.
- **Retries matter**: with the booking system failing 35% of the time, containment was 40% with no retries and 93% with 2 retries (100 calls each).
- **Agent logic latency**: p95 under 0.2 ms per turn. This does not include speech recognition, text-to-speech or an LLM, which dominate real latency.

### Bugs the test calls found (and the fixes)

1. **"Actually, can we do 12 pm instead"** with "12" lost in recognition made the agent repeat "yes or no?", and the caller's "yeah" then booked the old time. Now words like *actually / instead / wait* at the read-back mean "change something", never "yes". Wrong bookings went from 1.2% to 0.3%.
2. **"Can I come on Sunday"** was not understood at all, so the caller was transferred. Sunday is now recognised and the agent says the clinic is closed.
3. **"10am"** written without a space (as some recognisers output) was not read as a time. Fixed in the text clean-up.

## How it's built

```
voice_agent/
  nlu.py       turns a misheard transcript into intent, name, day, time, yes/no, correction
  agent.py     the call flow (state machine) with re-prompts and hand-over rules
  prompts.py   every line the agent says + the system prompt for an LLM voice platform
  booking.py   clinic calendar + client with timeouts, retries and idempotency keys
  server.py    FastAPI: /calls turn-by-turn API and a signed tool-call webhook
sim/           simulated callers, recognition-noise model, metrics, chart
client/        TypeScript client that plays a scripted call against the server
audio_check/   real audio check: speech synthesis -> phone audio -> speech recognition
tests/         23 pytest tests
```

### Plugging into a voice platform

`GET /assistant-config` returns the system prompt, first message and tool definitions (`check_availability`, `book_appointment`, `transfer_to_human`) in the function-calling format that platforms such as Vapi and Retell use. The platform's LLM then calls `POST /webhook/tool-calls`:

- requests must carry an HMAC-SHA256 signature (`x-signature`) of the body, so nobody else can book appointments;
- the platform's tool-call id is used as the idempotency key, so if the platform retries a request the booking is not duplicated;
- loose values from the LLM ("Monday", "10am") are normalised before they reach the calendar.

## Real audio check (honest result)

`audio_check/run_audio.py` turns 14 caller phrases into speech with espeak-ng in 3 voices, plays them as clean audio and as phone-quality audio with background noise, and runs offline speech recognition (PocketSphinx with a booking grammar).

Result: the word error rate was 95% on clean audio and much worse on phone audio, and the right day/time came through only 19% of the time. Robotic synthetic voices plus an old offline recogniser are simply not good enough. That is why a real deployment would use a modern cloud recogniser, and why the agent never books without reading the details back first. I kept this check in the repo rather than hiding it.

## Run it

```bash
pip install -r requirements.txt
pytest -q                                   # 23 tests
python -m sim.run && python -m sim.chart    # 600 simulated calls -> reports/
uvicorn voice_agent.server:app --port 8000
cd client && npm install && npm run call    # TypeScript client plays a call
python -m audio_check.run_audio             # needs espeak-ng and ffmpeg
```

## Limits

- Not connected to a real phone line: that needs a telephony or voice platform account (Twilio, Vapi, Retell) and its API keys. The webhook is written for that hand-off.
- The understanding layer is rule-based so it is fast, testable and predictable; on a voice platform the LLM does the talking and this code serves the tools.
- The simulated callers are scripted, so the numbers show how the flow handles known problems, not how real patients behave.
- The calendar is in memory; a real clinic system would sit behind the same client.
