"""Spectrogram of a 30 s epoch. web/features.js implements the same maths; tests keep them in step."""
from __future__ import annotations

import numpy as np

FS = 100
WIN, HOP = 200, 100  # 2 s windows, 1 s hop
BINS = 60  # 0.5 to 30 Hz in 0.5 Hz steps
FRAMES = 29
DB_MIN, DB_RANGE = -20.0, 90.0
_HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)


def spectrogram(x: np.ndarray) -> np.ndarray:
    """(n, 3000) microvolts -> (n, 29, 60) uint8, log power in ~0.35 dB steps."""
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN, axis=1)[:, ::HOP]
    frames = frames - frames.mean(-1, keepdims=True)
    power = np.abs(np.fft.rfft(frames * _HANN, axis=-1)[..., 1 : BINS + 1]) ** 2 / (_HANN**2).sum()
    db = 10 * np.log10(power + 1e-6)
    return np.clip(np.round((db - DB_MIN) * 255 / DB_RANGE), 0, 255).astype(np.uint8)


def night_stats(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = s.astype(np.float32)
    return s.mean((0, 1)), s.std((0, 1)) + 1e-3


def normalise(s: np.ndarray) -> np.ndarray:
    """Z-score each frequency over the whole night, which removes per-person and electrode gain."""
    mean, std = night_stats(s)
    return (s.astype(np.float32) - mean) / std
