"""Minimal EDF/EDF+ reader: one signal, plus hypnogram annotations."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass
class Signal:
    label: str
    fs: float
    data: np.ndarray  # microvolts, float32


def _header(raw: bytes):
    n_header = int(raw[184:192])
    n_records = int(raw[236:244])
    record_s = float(raw[244:252])
    ns = int(raw[252:256])
    pos = 256

    def field(width):
        nonlocal pos
        out = [raw[pos + i * width : pos + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
        pos += ns * width
        return out

    labels = field(16)
    field(80), field(8)
    pmin, pmax = field(8), field(8)
    dmin, dmax = field(8), field(8)
    field(80)
    nsamp = [int(x) for x in field(8)]
    return n_header, n_records, record_s, labels, pmin, pmax, dmin, dmax, nsamp


def read_signal(raw: bytes, label: str) -> Signal:
    n_header, n_records, record_s, labels, pmin, pmax, dmin, dmax, nsamp = _header(raw)
    if label not in labels:
        raise KeyError(f"{label!r} not in {labels}")
    k = labels.index(label)
    per_record = sum(nsamp)
    body = np.frombuffer(raw, dtype="<i2", offset=n_header)
    n_records = min(n_records if n_records > 0 else 1 << 62, len(body) // per_record)
    start = sum(nsamp[:k])
    digital = body[: n_records * per_record].reshape(n_records, per_record)[:, start : start + nsamp[k]].reshape(-1)
    lo, hi, dlo, dhi = float(pmin[k]), float(pmax[k]), float(dmin[k]), float(dmax[k])
    gain = (hi - lo) / (dhi - dlo)
    return Signal(label, nsamp[k] / record_s, ((digital - dlo) * gain + lo).astype(np.float32))


_TAL = re.compile(rb"([+-]\d+(?:\.\d+)?)(?:\x15(\d+(?:\.\d+)?))?\x14([^\x00]*)\x14\x00")


def read_annotations(raw: bytes) -> list[tuple[float, float, str]]:
    """(onset_s, duration_s, text) for every annotation in an EDF+ file."""
    n_header = int(raw[184:192])
    out = []
    for onset, dur, text in _TAL.findall(raw[n_header:]):
        for t in text.split(b"\x14"):
            if t:
                out.append((float(onset), float(dur or 0), t.decode("utf-8", "replace")))
    return out
