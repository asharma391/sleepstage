"""Export fold 0's model for the browser, with one night from a person that model never saw."""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from sleepstage.data import CHANNEL, EPOCH, WAKE_MARGIN, fetch, make_epochs
from sleepstage.edf import read_annotations, read_signal
from sleepstage.features import normalise, spectrogram
from sleepstage.model import SleepStager

RUN, OUT = Path("runs/cv"), Path("web")


def main():
    fold = json.loads((RUN / "fold0.json").read_text())
    model = SleepStager()
    model.load_state_dict(torch.load(RUN / "fold0.pt", weights_only=True))
    model.eval()
    tmp = OUT / "model.tmp.onnx"
    torch.onnx.export(model, (torch.zeros(1, 50, 29, 60),), str(tmp), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {1: "epochs"}, "logits": {1: "epochs"}}, dynamo=False, opset_version=17)

    # The test night closest to this fold's median accuracy, so the demo is typical rather than flattering.
    nights = sorted(fold["pred"])
    truth = {n: np.load(f"data/epochs/{n}.npz")["y"] for n in nights}
    acc = {n: float((np.array(fold["pred"][n]) == truth[n]).mean()) for n in nights}
    mid = float(np.median(list(acc.values())))
    rec = min(nights, key=lambda n: (abs(acc[n] - mid), n))

    listing = [l.split()[1] for l in fetch("SHA256SUMS.txt").decode().splitlines() if "sleep-cassette/" in l]
    psg = next(p for p in listing if f"/{rec}-PSG" in p)
    hyp = next(p for p in listing if f"/{rec[:7]}" in p and p.endswith("Hypnogram.edf"))
    sig, ann = read_signal(fetch(psg), CHANNEL).data, read_annotations(fetch(hyp))
    x, y = make_epochs(sig, ann)
    q = np.clip(np.round(x * 10), -32768, 32767).astype("<i2")

    feats = normalise(spectrogram(q / 10))[None]
    onnx_logits = ort.InferenceSession(str(tmp)).run(None, {"x": feats})[0]
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(feats)).numpy()
    assert np.abs(onnx_logits - torch_logits).max() < 1e-3
    os.replace(tmp, OUT / "model.onnx")
    (OUT / "night.bin").write_bytes(q.tobytes())
    results = json.loads((RUN / "results.json").read_text())
    (OUT / "night.json").write_text(json.dumps({
        "record": rec, "epochs": len(y), "stages": y.tolist(), "expected": onnx_logits[0].argmax(-1).tolist(),
        "results": {k: results[k] for k in ("people", "nights", "epochs", "accuracy", "macro_f1", "kappa", "f1")},
    }))
    print(rec, f"accuracy {acc[rec]:.3f}, fold median {mid:.3f}, {len(y)} epochs")


if __name__ == "__main__":
    main()
