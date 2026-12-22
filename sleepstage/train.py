"""Subject-wise 5-fold cross-validation. No person is ever in both the training and the test set.

The checkpoint for each fold is picked on validation people taken from the training side, so the test
people play no part in any choice. Folds are saved as they finish; rerunning skips them.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from torch import nn

from .data import STAGES, subject_of
from .features import night_stats
from .model import SleepStager

SEQ = 128
BATCH = 16


def load(root: Path):
    nights = {}
    for p in sorted(root.glob("*.npz")):
        d = np.load(p)
        x = d["x"]  # kept as uint8 and scaled on the device: 0.3 GB for all nights instead of 1.4
        nights[p.stem] = (x, d["y"].astype(np.int64), *night_stats(x))
    return nights


def folds(subjects, k=5, seed=0):
    s = sorted(subjects)
    random.Random(seed).shuffle(s)
    return [s[i::k] for i in range(k)]


def metrics(y, p):
    return {
        "epochs": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "kappa": float(cohen_kappa_score(y, p)),
        "f1": dict(zip(STAGES, map(float, f1_score(y, p, average=None, labels=range(5))))),
        "confusion": confusion_matrix(y, p, labels=range(5)).tolist(),
    }


@torch.no_grad()
def predict(model, night, device):
    model.eval()
    x, _, mean, std = night
    return model(scale(x[None], mean, std, device))[0].argmax(-1).cpu().numpy()


def scale(x, mean, std, device):
    x = torch.from_numpy(x).to(device).float()
    return (x - torch.as_tensor(mean, device=device)) / torch.as_tensor(std, device=device)


def batches(nights, names, size, rng):
    """Random crops, enough to cover every training epoch about once."""
    crops = []
    for n in names:
        total = len(nights[n][1])
        off = rng.integers(0, SEQ)
        crops += [(n, min(max(a, 0), max(total - SEQ, 0))) for a in range(-int(off), total, SEQ)]
    rng.shuffle(crops)
    for i in range(0, len(crops), size):
        xs, ys, means, stds = [], [], [], []
        for n, a in crops[i : i + size]:
            x, y, mean, std = nights[n]
            means.append(mean)
            stds.append(std)
            a = int(a)
            xs.append(x[a : a + SEQ])
            ys.append(y[a : a + SEQ])
        yield np.stack(xs), np.stack(ys), np.stack(means)[:, None, None], np.stack(stds)[:, None, None]


def run_fold(nights, test, val, epochs, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pick = lambda subs: [n for n in nights if subject_of(n) in subs]
    held = set(test) | set(val)
    train_names = [n for n in nights if subject_of(n) not in held]
    val_names = pick(set(val))
    model = SleepStager().to(device)
    steps = sum(1 for _ in batches(nights, train_names, BATCH, np.random.default_rng(0)))
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=(steps + 8) * epochs)
    counts = np.bincount(np.concatenate([nights[n][1] for n in train_names]), minlength=5)
    weight = torch.tensor((counts.sum() / (5 * counts)) ** 0.5, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.05)
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        total = 0.0
        for x, y, mean, std in batches(nights, train_names, BATCH, rng):
            x = scale(x, mean, std, device)
            f, w = int(rng.integers(0, 54)), int(rng.integers(0, 7))
            x[..., f : f + w] = 0  # frequency masking
            loss = loss_fn(model(x).reshape(-1, 5), torch.from_numpy(y).to(device).reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        y = np.concatenate([nights[n][1] for n in val_names])
        p = np.concatenate([predict(model, nights[n], device) for n in val_names])
        if device == "mps":
            print(f"  gpu memory {torch.mps.driver_allocated_memory() / 1e9:.1f} GB", flush=True)
            torch.mps.empty_cache()
        score = f1_score(y, p, average="macro")
        print(f"  epoch {ep + 1:2d} loss {total / steps:.3f} val acc {accuracy_score(y, p):.3f} f1 {score:.3f}", flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, {n: predict(model, nights[n], device) for n in pick(set(test))}


def atomic(path: Path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/epochs"))
    ap.add_argument("--out", type=Path, default=Path("runs/cv"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--folds", type=int, nargs="*", help="only these folds, to split the work across processes")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if device == "mps":  # fail with an error instead of pushing the whole machine into swap
        torch.mps.set_per_process_memory_fraction(0.5)
    nights = load(a.data)
    subs = {subject_of(n) for n in nights}
    split = folds(subs, a.k)
    print(f"{len(nights)} nights, {len(subs)} people, {sum(len(v[1]) for v in nights.values())} epochs, {device}", flush=True)
    for i, test in enumerate(split):
        done = a.out / f"fold{i}.json"
        if done.exists() or (a.folds is not None and i not in a.folds):
            continue
        rest = [s for s in sorted(subs) if s not in test]
        random.Random(100 + i).shuffle(rest)
        val = rest[:7]
        assert not set(test) & set(val)
        model, pred = run_fold(nights, test, val, a.epochs, device, seed=i)
        atomic(a.out / f"fold{i}.pt", lambda t: torch.save({k: v.cpu() for k, v in model.state_dict().items()}, t))
        y = np.concatenate([nights[n][1] for n in pred])
        m = metrics(y, np.concatenate(list(pred.values())))
        m |= {"test_people": test, "val_people": val, "pred": {n: p.tolist() for n, p in pred.items()}}
        atomic(done, lambda t: t.write_text(json.dumps(m)))
        print(f"fold {i}: acc {m['accuracy']:.4f} f1 {m['macro_f1']:.4f} kappa {m['kappa']:.4f}", flush=True)
    if not all((a.out / f"fold{i}.json").exists() for i in range(a.k)):
        return
    res = [json.loads((a.out / f"fold{i}.json").read_text()) for i in range(a.k)]
    preds = {n: np.array(p) for r in res for n, p in r["pred"].items()}
    assert set(preds) == set(nights), "every night must be tested exactly once"
    y = np.concatenate([nights[n][1] for n in preds])
    out = metrics(y, np.concatenate(list(preds.values())))
    out |= {"people": len(subs), "nights": len(nights), "fold_accuracy": [r["accuracy"] for r in res]}
    atomic(a.out / "results.json", lambda t: t.write_text(json.dumps(out, indent=1)))
    print(json.dumps({k: out[k] for k in ("people", "nights", "epochs", "accuracy", "macro_f1", "kappa", "f1")}, indent=1))


if __name__ == "__main__":
    main()
