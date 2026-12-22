# SleepStage

Reads a night of raw EEG from one forehead channel and labels every 30 seconds as Wake, N1, N2, N3 or REM. The model was scored only on people it never saw in training, and it runs in the browser.

**[Try it](https://asharma391.github.io/sleepstage/)**: runs a sample night on your device. You can also open your own EDF recording, which never leaves your computer.

## Results

Five-fold cross-validation on 153 nights from 78 people ([Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), channel Fpz-Cz). Every person is in the test set exactly once, and never in the training set of the model that tests them.

| Accuracy | Macro F1 | Cohen's kappa | 30-second epochs scored |
|---|---|---|---|
| **82.4%** | 0.774 | 0.760 | 195,469 |

| Stage | Wake | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|
| F1 | 0.93 | 0.53 | 0.83 | 0.74 | 0.84 |

Accuracy ranged from 81.0% to 83.9% across the five folds. N1, the brief drift into sleep, is the weak spot.

Things to know when comparing with other papers:

- Two nights from the same person always stay together. Splitting by night instead would leak the person into the test set and raise the score.
- Recordings are cut to 30 minutes of wake either side of sleep. Keeping the whole day would add easy Wake epochs and raise the accuracy.
- The saved checkpoint for each fold is picked on seven validation people taken from the training side, never on test people.
- One dataset, one montage, healthy adults with no sleep medication. It has not been tested on patients or on other headsets.

## How it works

1. **Read** the EDF file ([`edf.py`](sleepstage/edf.py), and [`edf.js`](web/edf.js) in the browser).
2. **Turn each 30 seconds into a spectrogram**, 29 time steps by 60 frequencies from 0.5 to 30 Hz, z-scored by frequency over the whole night ([`features.py`](sleepstage/features.py), [`features.js`](web/features.js)).
3. **Classify.** A small CNN reads each spectrogram, then a two-layer bidirectional GRU reads the night in order, because a stage depends on what came before and after ([`model.py`](sleepstage/model.py), 674,789 parameters).
4. **Run anywhere.** The model is exported to ONNX and runs through onnxruntime-web. A test checks that the JavaScript features match the Python ones.

Both the z-scoring and the GRU use the full night, so this works on finished recordings, not live.

## Run it

```bash
uv venv && uv pip install -e '.[dev]'
uv run pytest -q
uv run python -m sleepstage.data      # downloads and converts 153 nights; safe to stop and rerun
uv run python -m sleepstage.train     # five folds; finished folds are kept
uv run python scripts/export_web.py   # writes web/model.onnx and the sample night
python3 -m http.server -d web 8000
```

## Data and licence

Code is MIT. The sample night in `web/` comes from Sleep-EDF Expanded (Kemp et al., 2000; Goldberger et al., 2000, PhysioNet) under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).

A student research project, not a medical device.
