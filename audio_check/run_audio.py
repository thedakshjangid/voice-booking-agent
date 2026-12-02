"""Real-audio check: synthetic caller speech -> phone-quality audio -> speech
recognition -> the agent's parser. Needs espeak-ng and ffmpeg on the PATH.

    python -m audio_check.run_audio

The point is to see how much the recogniser gets wrong and whether the
agent still pulls out the right day and time. Fully offline, so it uses
PocketSphinx with a booking grammar, the way classic phone IVRs worked.
Production would use a cloud recogniser (Deepgram, Whisper API, etc).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import wave
from pathlib import Path

from pocketsphinx import Decoder

from voice_agent.nlu import parse

HERE = Path(__file__).resolve().parent
GRAMMAR = HERE / "booking.gram"
OUT = HERE.parent / "reports" / "audio_check.json"

UTTERANCES = [
    ("tuesday", "tuesday", None), ("friday please", "friday", None), ("how about monday", "monday", None),
    ("saturday", "saturday", None), ("thursday", "thursday", None), ("wednesday", "wednesday", None),
    ("ten am", None, "10:00"), ("at four pm", None, "16:00"), ("at eleven am", None, "11:00"),
    ("nine thirty am", None, "09:30"), ("at two pm", None, "14:00"), ("five pm", None, "17:00"),
    ("monday at ten am", "monday", "10:00"), ("friday at three pm", "friday", "15:00"),
]
VOICES = [("en-us", 150), ("en-gb", 145), ("en-us+f3", 160)]
CONDITIONS = {
    "clean_16k": [],
    "phone_8k_noise": ["-af", "highpass=f=300,lowpass=f=3400,volume=0.9", "-ar", "8000"],
}


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    d = [[i + j if i * j == 0 else 0 for j in range(len(h) + 1)] for i in range(len(r) + 1)]
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1][-1] / max(1, len(r))


def recognise(path: Path) -> str:
    w = wave.open(str(path), "rb")
    raw = w.readframes(w.getnframes())
    dec = Decoder(samprate=16000, jsgf=str(GRAMMAR), loglevel="FATAL")
    dec.start_utt()
    dec.process_raw(raw, full_utt=True)
    dec.end_utt()
    return dec.hyp().hypstr if dec.hyp() else ""


def main() -> dict:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for voice, speed in VOICES:
            for cond, filt in CONDITIONS.items():
                for text, want_day, want_time in UTTERANCES:
                    src, mid, final = tmp / "a.wav", tmp / "b.wav", tmp / "c.wav"
                    subprocess.run(["espeak-ng", "-v", voice, "-s", str(speed), "-w", str(src), text], check=True)
                    if cond == "phone_8k_noise":
                        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-f", "lavfi",
                                        "-i", "anoisesrc=color=pink:amplitude=0.02", "-filter_complex",
                                        "[0:a]highpass=f=300,lowpass=f=3400[v];[v][1:a]amix=inputs=2:duration=first",
                                        "-ar", "8000", str(mid)], check=True)
                    else:
                        mid = src
                    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mid), "-ar", "16000", "-ac", "1", str(final)], check=True)
                    heard = recognise(final)
                    p = parse(heard)
                    ok = (want_day is None or p.day == want_day) and (want_time is None or p.time == want_time)
                    rows.append({"voice": voice, "condition": cond, "said": text, "heard": heard,
                                 "wer": round(wer(text, heard), 3), "slot_correct": ok})

    def agg(rs):
        return {"utterances": len(rs), "word_error_rate_pct": round(100 * sum(r["wer"] for r in rs) / len(rs), 1),
                "slot_correct_pct": round(100 * sum(r["slot_correct"] for r in rs) / len(rs), 1)}

    result = {"overall": agg(rows),
              "by_condition": {c: agg([r for r in rows if r["condition"] == c]) for c in CONDITIONS},
              "by_voice": {v: agg([r for r in rows if r["voice"] == v]) for v, _ in VOICES},
              "examples": rows[:10]}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "examples"}, indent=2))
