"""Live progress window for the UP-Fall download + skeleton extraction (reads the log files, refreshes every 5 s).

Usage: .venv/Scripts/pythonw.exe src/data_prep/progress_window.py
"""
import re
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[2]
DL_LOG = ROOT / "logs_upfall_download2.txt"
EX_LOG = ROOT / "logs_extract_upfall.txt"
RAW = ROOT / "data" / "raw" / "upfall"
TRACKS = ROOT / "data" / "processed" / "keypoints_npy" / "tracks"
LIST = ROOT / "data" / "splits" / "upfall_extract.csv"
REFRESH_MS = 5000


def tail(p: Path, n=4096) -> str:
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode("utf-8", "ignore")
    except OSError:
        return ""


def download_state():
    t = tail(DL_LOG)
    m = re.findall(r"(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.?]+)it/s\]", t)
    done = "UP-Fall download complete" in t or (RAW / "download_complete").exists()
    failed = "failed after" in t
    if not m:
        return 0, 89769, "", "", "", done, failed, ""
    n, total, el, eta, rate = m[-1]
    phases = re.findall(r"=== phase (\w+)", t)
    el = (phases[-1] + " | elapsed " + el) if phases else el
    err = re.findall(r"attempt \d+ failed: .*", t)
    return int(n), int(total), el, eta, rate, done, failed, (err[-1][:120] if err else "")


def extract_state():
    try:
        total = sum(1 for _ in open(LIST, encoding="utf-8")) - 1
    except OSError:
        total = 0
    n = len(list(TRACKS.glob("upfall_*.npz")))
    t = tail(EX_LOG)
    last = [l for l in t.splitlines() if l.startswith(tuple("0123456789"))]
    finished = "done:" in t
    age = time.time() - EX_LOG.stat().st_mtime if EX_LOG.exists() else 1e9
    return n, total, (last[-1] if last else ""), finished, age


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("UP-Fall progress")
        self.geometry("560x330")
        self.resizable(False, False)
        pad = dict(padx=14, pady=(10, 2), sticky="w")
        f = ttk.Frame(self, padding=8)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="1. Download: falls (act 1-5) then sitting (act 8, first 10 s)", font=("Segoe UI", 11, "bold")).grid(row=0, column=0, **pad)
        self.dl_bar = ttk.Progressbar(f, length=520, maximum=100)
        self.dl_bar.grid(row=1, column=0, padx=14)
        self.dl_txt = ttk.Label(f, text="", font=("Segoe UI", 9))
        self.dl_txt.grid(row=2, column=0, padx=14, sticky="w")
        self.subj_txt = ttk.Label(f, text="", font=("Segoe UI", 9), foreground="#555")
        self.subj_txt.grid(row=3, column=0, padx=14, sticky="w")

        ttk.Label(f, text="2. Skeleton extraction (YOLO pose)", font=("Segoe UI", 11, "bold")).grid(row=4, column=0, **pad)
        self.ex_bar = ttk.Progressbar(f, length=520, maximum=100)
        self.ex_bar.grid(row=5, column=0, padx=14)
        self.ex_txt = ttk.Label(f, text="", font=("Segoe UI", 9))
        self.ex_txt.grid(row=6, column=0, padx=14, sticky="w")
        self.ex_last = ttk.Label(f, text="", font=("Consolas", 8), foreground="#555")
        self.ex_last.grid(row=7, column=0, padx=14, sticky="w")

        self.foot = ttk.Label(f, text="", font=("Segoe UI", 8), foreground="#777")
        self.foot.grid(row=8, column=0, padx=14, pady=(14, 0), sticky="w")
        self.update_view()

    def update_view(self):
        n, total, el, eta, rate, done, failed, err = download_state()
        pct = 100 if done else 100 * n / max(total, 1)
        self.dl_bar["value"] = pct
        if done:
            s = f"COMPLETE  ({total:,} files)"
        elif failed:
            s = f"FAILED at {n:,}/{total:,} - re-run download_upfall.py"
        else:
            s = f"{n:,} / {total:,} files  ({pct:.1f}%)   {rate} files/s   {el}   ETA {eta}"
        self.dl_txt["text"] = s + (f"\nlast retry: {err}" if err and not done else "")
        subs = sorted(int(p.name[7:]) for p in RAW.glob("Subject*") if p.is_dir())
        self.subj_txt["text"] = f"subjects on disk ({len(subs)}/17): {', '.join(map(str, subs))}"

        en, et, last, fin, age = extract_state()
        self.ex_bar["value"] = 100 * en / max(et, 1)
        state = "finished this batch" if fin else ("running" if age < 120 else "idle")
        self.ex_txt["text"] = (f"{en} / {et} listed camera folders  ({100 * en / max(et, 1):.0f}%)   [{state}]"
                               f"\nfull target: 510 fall clips + 102 sitting clips = 612")
        self.ex_last["text"] = last[:90]
        self.foot["text"] = f"refreshed {time.strftime('%H:%M:%S')}  ·  every {REFRESH_MS // 1000} s  ·  logs in {ROOT}"
        self.after(REFRESH_MS, self.update_view)


if __name__ == "__main__":
    App().mainloop()
