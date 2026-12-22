"""Download Sleep-EDF Expanded (sleep-cassette) one night at a time.

Each raw night is ~48 MB. One EEG channel is cut into 30 s epochs and stored as
spectrograms; the raw file never touches the disk, so all 153 nights fit in about 0.3 GB. Every night is written
atomically, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .edf import read_annotations, read_signal
from .features import spectrogram

BASE = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/"
CHANNEL = "EEG Fpz-Cz"
FS = 100
EPOCH = 30 * FS
STAGES = ["W", "N1", "N2", "N3", "REM"]
# R&K stages 3 and 4 are merged into N3, as in the AASM manual.
LABELS = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}
WAKE_MARGIN = 60  # epochs of wake (30 min) kept either side of sleep


def subject_of(record: str) -> str:
    """SC4ssNE0 -> ss. Both nights of one person share it."""
    return record[3:5]


def fetch(path: str, sha: str | None = None) -> bytes:
    """GET that waits out network drops instead of giving up."""
    delay = 2
    while True:
        try:
            with urllib.request.urlopen(BASE + path, timeout=60) as r:
                raw = r.read()
            if sha and hashlib.sha256(raw).hexdigest() != sha:
                raise OSError("checksum mismatch")
            return raw
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise
        except OSError as e:
            print(f"  {path}: {e}; retrying in {delay}s", flush=True)
        time.sleep(delay)
        delay = min(delay * 2, 60)


def make_epochs(signal: np.ndarray, annotations) -> tuple[np.ndarray, np.ndarray]:
    n = len(signal) // EPOCH
    y = np.full(n, -1, dtype=np.int8)
    for onset, dur, text in annotations:
        if text in LABELS:
            a = int(round(onset / 30))
            y[a : min(n, a + int(round(dur / 30)))] = LABELS[text]
    x = signal[: n * EPOCH].reshape(n, EPOCH)
    asleep = np.flatnonzero(y > 0)
    lo, hi = max(0, asleep[0] - WAKE_MARGIN), min(n, asleep[-1] + WAKE_MARGIN + 1)
    x, y = x[lo:hi], y[lo:hi]
    keep = y >= 0  # movement time and unscored epochs
    return x[keep], y[keep]


def build(out: Path, workers: int = 4, limit: int | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sums = {}
    for line in fetch("SHA256SUMS.txt").decode().splitlines():
        sha, _, path = line.partition(" ")
        sums[path.strip()] = sha
    psgs = sorted(p for p in sums if p.startswith("sleep-cassette/") and p.endswith("-PSG.edf"))
    hyps = {Path(p).name[:7]: p for p in sums if p.startswith("sleep-cassette/") and p.endswith("-Hypnogram.edf")}

    def one(psg: str):
        rec = Path(psg).name[:8]
        dst = out / f"{rec}.npz"
        if dst.exists():
            return
        if shutil.disk_usage(out).free < 700_000_000:
            raise SystemExit("less than 0.7 GB free, stopping")
        sig = read_signal(fetch(psg, sums[psg]), CHANNEL)
        assert sig.fs == FS, (rec, sig.fs)
        hyp = hyps[rec[:7]]
        x, y = make_epochs(sig.data, read_annotations(fetch(hyp, sums[hyp])))
        tmp = dst.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, x=spectrogram(x), y=y)
        os.replace(tmp, dst)
        print(f"{rec} {len(y)} epochs {np.bincount(y, minlength=5).tolist()}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, psgs[:limit]))
    print(f"done: {len(list(out.glob('*.npz')))} nights", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/epochs"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    build(a.out, a.workers, a.limit)
