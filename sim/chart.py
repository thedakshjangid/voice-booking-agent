"""Draw the README chart from reports/metrics.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
import csv
rows = [r for r in csv.DictReader(open(ROOT / "reports" / "results.csv")) if r["kind"] != "human"]
noise = sorted({r["noise"] for r in rows}, key=float)
levels = [f"{int(float(n) * 100)}%" for n in noise]
def pct(n, test):
    sub = [r for r in rows if r["noise"] == n]
    return round(100 * sum(test(r) for r in sub) / len(sub), 1)
m = {lvl: {"contained": pct(n, lambda r: r["outcome"] == "booked"),
           "right": pct(n, lambda r: r["correct_booking"] == "True"),
           "wrong": pct(n, lambda r: r["wrong_booking"] == "True")} for lvl, n in zip(levels, noise)}
(ROOT / "reports" / "chart_data.json").write_text(json.dumps(m, indent=2))
series = [("Contained (booked, no human)", "contained", "#2f6fd6"),
          ("Booked the right slot", "right", "#1a7f37"),
          ("Booked a wrong slot", "wrong", "#cf222e")]
fig, ax = plt.subplots(figsize=(7.5, 4))
for label, key, color in series:
    vals = [m[l][key] for l in levels]
    ax.plot(levels, vals, marker="o", markersize=7, linewidth=2, color=color, label=label)
    for x, v in zip(levels, vals):
        ax.annotate(f"{v:g}%", (x, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#59636e")
ax.set_ylim(-5, 110)
ax.set_xlabel("Simulated speech-recognition word errors", color="#59636e")
ax.set_ylabel("% of calls", color="#59636e")
ax.set_title("540 simulated calls (callers asking for a person excluded)", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.yaxis.grid(True, color="#d8dee4")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="center right")
fig.tight_layout()
fig.savefig(ROOT / "reports" / "noise_chart.png", dpi=160)
