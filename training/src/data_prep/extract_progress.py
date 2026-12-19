"""Progress bars for the YOLO26 pose extraction (reads logs_extract_y26.txt).
Usage: set PYTHONIOENCODING=utf-8 & .venv/Scripts/python.exe src/data_prep/extract_progress.py"""
import re
from pathlib import Path

LOG = Path(__file__).resolve().parents[2] / "logs_extract_y26.txt"
STAGES = [("Main (Le2i, URFD cam0, CAUCAFall, GMDCSA, MCF)", 652), ("Le2i Lecture/Office", 60), ("UP-Fall", 112),
          ("URFD cam1", 30)]
lines = [l for l in LOG.read_text(encoding="utf-8", errors="ignore").splitlines() if not l.startswith("WARNING")]
dones = [i for i, l in enumerate(lines) if l.startswith("done:")]
st, cur, times = len(dones), 0, []
for l in lines[dones[-1] + 1 if dones else 0:]:
    m = re.match(r"(\d+)/(\d+) .*?([\d.]+)s$", l.strip())
    if m:
        cur, _ = int(m.group(1)), times.append(float(m.group(3)))
total = sum(n for _, n in STAGES)
finished = sum(n for _, n in STAGES[:st]) + (cur if st < len(STAGES) else 0)


def bar(a, b, w=30):
    f = int(w * a / b)
    return "█" * f + "░" * (w - f) + f" {a}/{b} ({100 * a / b:.0f}%)"


for i, (name, n) in enumerate(STAGES):
    print(f"{name:48s} {bar(n if i < st else (cur if i == st else 0), n)}")
print(f"{'OVERALL':48s} {bar(finished, total)}")
avg = sum(times[-50:]) / max(len(times[-50:]), 1)
print(f"avg {avg:.1f}s/video (last 50) -> ~{(total - finished) * avg / 60:.0f} min left (rough)")
print("last:", lines[-1].strip() if lines else "-")
