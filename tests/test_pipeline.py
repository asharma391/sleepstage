import numpy as np
import pytest
import torch

from sleepstage.data import EPOCH, make_epochs, subject_of
from sleepstage.edf import read_annotations, read_signal
from sleepstage.features import BINS, FRAMES, normalise, spectrogram
from sleepstage.model import SleepStager
from sleepstage.train import folds

from edf_util import write_edf


def test_edf_picks_the_right_channel_and_scales_to_microvolts():
    rng = np.random.default_rng(0)
    eeg, other = rng.integers(-2048, 2048, 9000), rng.integers(-2048, 2048, 90)
    raw = write_edf([("Temp", 1, other, 34, 40), ("EEG Fpz-Cz", 100, eeg, -192, 192)])
    s = read_signal(raw, "EEG Fpz-Cz")
    assert s.fs == 100
    np.testing.assert_allclose(s.data, (eeg + 2048) * 384 / 4095 - 192, atol=1e-3)
    with pytest.raises(KeyError):
        read_signal(raw, "EEG Pz-Oz")


def test_annotations():
    tal = b"+0\x14\x14\x00+0\x1530630\x14Sleep stage W\x14\x00+30630\x15120\x14Sleep stage 1\x14\x00"
    tal += b"\x00" * (len(tal) % 2)
    got = read_annotations(write_edf([], tal=np.frombuffer(tal, "<i2")))
    assert got == [(0.0, 30630.0, "Sleep stage W"), (30630.0, 120.0, "Sleep stage 1")]


def test_epochs_merge_n3_trim_wake_and_drop_unscored():
    n = 400
    ann = [(0, 200 * 30, "Sleep stage W"), (6000, 300, "Sleep stage 3"), (6300, 300, "Sleep stage 4"),
           (6600, 30, "Movement time"), (6630, 5370, "Sleep stage W")]
    x, y = make_epochs(np.zeros(n * EPOCH, np.float32), ann)
    assert (y == 3).sum() == 20
    assert (y == 0).sum() == 60 + 59  # 30 min each side, minus the movement epoch
    assert len(x) == len(y)


def test_spectrogram_peak_is_at_the_right_frequency():
    t = np.arange(EPOCH) / 100
    s = spectrogram(np.stack([50 * np.sin(2 * np.pi * f * t) for f in (2, 10, 13)]))
    assert s.shape == (3, FRAMES, BINS)
    assert [(k + 1) / 2 for k in s.mean(1).argmax(-1)] == [2, 10, 13]


def test_normalise_removes_gain():
    x = np.random.default_rng(1).normal(0, 30, (20, EPOCH))
    np.testing.assert_allclose(normalise(spectrogram(x)), normalise(spectrogram(x * 2)), atol=0.15)


def test_folds_never_share_a_person():
    subs = [f"{i:02d}" for i in range(78)]
    parts = folds(subs)
    assert sorted(s for p in parts for s in p) == subs
    assert subject_of("SC4011E0") == subject_of("SC4012E0") == "01"


def test_model_shape_on_a_whole_night():
    assert SleepStager().eval()(torch.zeros(1, 37, 29, 60)).shape == (1, 37, 5)
