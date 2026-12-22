"""Writes small EDF files so the readers can be tested without any download."""
import numpy as np


def write_edf(signals, record_s=30, tal=None):
    """signals: list of (label, fs, digital int16 array, pmin, pmax)."""
    n_rec = len(signals[0][2]) // int(signals[0][1] * record_s) if signals else 1
    if tal is not None:
        signals = [("EDF Annotations", None, tal, -1, 1)]
        n_rec = 1
    per = [len(s[2]) // n_rec for s in signals]
    ns = len(signals)
    pad = lambda v, n: str(v).ljust(n)[:n].encode()
    h = pad(0, 8) + pad("X", 80) + pad("X", 80) + pad("01.01.00", 8) + pad("00.00.00", 8)
    h += pad(256 * (ns + 1), 8) + pad("", 44) + pad(n_rec, 8) + pad(record_s, 8) + pad(ns, 4)
    cols = [[s[0] for s in signals], [""] * ns, ["uV"] * ns, [s[3] for s in signals], [s[4] for s in signals],
            [-2048] * ns, [2047] * ns, [""] * ns, per, [""] * ns]
    for col, w in zip(cols, [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]):
        h += b"".join(pad(v, w) for v in col)
    body = b"".join(np.asarray(s[2][r * p : (r + 1) * p], "<i2").tobytes() for r in range(n_rec) for s, p in zip(signals, per))
    return h + body
