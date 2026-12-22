"""The browser code must give the same numbers as the Python that trained the model."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sleepstage.edf import read_signal
from sleepstage.features import normalise, spectrogram

from edf_util import write_edf

WEB = Path(__file__).parent.parent / "web"
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs node")


def test_edf_and_spectrogram_match_javascript(tmp_path):
    t = np.arange(12 * 3000) / 100
    x = 400 * np.sin(2 * np.pi * 11 * t) + 300 * np.sin(2 * np.pi * 1.3 * t) + np.random.default_rng(0).normal(0, 200, len(t))
    raw = write_edf([("Resp", 1, np.zeros(360), -1, 1), ("EEG Fpz-Cz", 100, x.astype(int), -192, 192)])
    (tmp_path / "n.edf").write_bytes(raw)
    js = f"""
      import {{ readFileSync }} from "node:fs";
      import {{ readEdf }} from "{WEB}/edf.js";
      import {{ spectrogram, normalise }} from "{WEB}/features.js";
      const b = readFileSync("{tmp_path}/n.edf");
      const s = spectrogram(readEdf(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)).data);
      console.log(JSON.stringify([[...s], [...normalise(s)]]));
    """
    out = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, check=True).stdout
    s_js, n_js = map(np.array, json.loads(out))
    s_py = spectrogram(read_signal(raw, "EEG Fpz-Cz").data.reshape(-1, 3000))
    diff = np.abs(s_js - s_py.reshape(-1).astype(int))
    assert diff.max() <= 1 and (diff > 0).mean() < 0.001
    np.testing.assert_allclose(n_js, normalise(s_py).reshape(-1), atol=0.05)
