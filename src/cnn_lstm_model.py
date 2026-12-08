"""CNN-LSTM classifier for malicious URL detection (Sam Garcia's model).

Reads the shared splits data/clean/train.csv, val.csv and test.csv (built by
src/data_prep.py and src/make_splits.py) and writes results to results/cnn_lstm/.

Three input modes (--input):
    char      the normalised URL, one id per character
    features  the 45 URL features from the proposal (src/url_features.py),
              treated as a sequence of 45 values
    both      both branches side by side, joined before the output layer

Each branch is: Conv1D + MaxPool (local patterns) -> Conv1D + MaxPool
-> bidirectional LSTM (how those patterns relate along the sequence)
-> max over time. The branch outputs go through Dropout and a Linear layer.

Training uses the train split. Early stopping and the decision threshold are
chosen on the validation split, and the test split is only used for the final
numbers. Metrics match the rest of the project: accuracy, precision, recall,
F1, failure rate, false-positive rate, training time and prediction time.
Hyperparameters were chosen with src/tune_cnn_lstm.py (validation split only).

Usage:
    python src/cnn_lstm_model.py                    # full run with the tuned settings
    python src/cnn_lstm_model.py --input features   # override any setting
    python src/cnn_lstm_model.py --sample 5000      # quick smoke test, writes to results/cnn_lstm_smoke/
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from url_features import FeatureSpace

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"

# Characters get ids 2..; 0 is padding and 1 is "any other character".
PAD, UNK = 0, 1
CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" \
        "-._~:/?#[]@!$&'()*+,;=%"
CHAR_TO_ID = {c: i + 2 for i, c in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS) + 2

# Settings used for the final model (chosen by src/tune_cnn_lstm.py).
DEFAULTS = {
    "input": "both", "embed_dim": 64, "channels": 128, "kernel": 5, "hidden": 128,
    "dropout": 0.3, "lr": 1e-3, "max_len": 200, "batch_size": 512,
    "epochs": 6, "patience": 2, "weight_decay": 1e-4,
}


# ---------------------------------------------------------------- utilities

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    """Wait for queued GPU work so wall-clock timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def encode(urls, max_len):
    """Turn URLs into an int array (n, max_len): truncated, right-padded with 0."""
    out = np.zeros((len(urls), max_len), dtype=np.int64)
    for i, url in enumerate(urls):
        ids = [CHAR_TO_ID.get(c, UNK) for c in url[:max_len]]
        out[i, : len(ids)] = ids
    return out


# --------------------------------------------------------------------- data

class Splits:
    """The three splits with their features, built once and reused by the tuner."""

    def __init__(self, sample=0, seed=42):
        self.df = {}
        for name in ("train", "val", "test"):
            df = pd.read_csv(CLEAN_DIR / f"{name}.csv", keep_default_na=False)
            if sample and len(df) > sample:
                df = df.sample(n=sample, random_state=seed).reset_index(drop=True)
            self.df[name] = df
        self.y = {k: d["label"].to_numpy() for k, d in self.df.items()}
        self._char, self._feat, self.space = {}, None, None

    def char(self, split, max_len):
        key = (split, max_len)
        if key not in self._char:
            self._char[key] = encode(self.df[split]["url"], max_len)
        return self._char[key]

    def feat(self, split):
        if self._feat is None:  # the feature space is fitted on train only
            self.space = FeatureSpace().fit(self.df["train"]["url"])
            self._feat = {k: self.space.transform(d["url"]) for k, d in self.df.items()}
        return self._feat[split]

    def inputs(self, split, cfg):
        """Arrays the model needs for this config: (chars or None, features or None)."""
        c = self.char(split, cfg["max_len"]) if cfg["input"] in ("char", "both") else None
        f = self.feat(split) if cfg["input"] in ("features", "both") else None
        return c, f


# -------------------------------------------------------------------- model

class Branch(nn.Module):
    """Conv1D + pool, Conv1D + pool, bidirectional LSTM, max over time."""

    def __init__(self, in_ch, channels, kernel, hidden):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, channels, kernel_size=kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(channels, hidden, batch_first=True, bidirectional=True)

    def forward(self, h):                            # h: (batch, in_ch, length)
        h = self.pool(torch.relu(self.conv1(h)))
        h = self.pool(torch.relu(self.conv2(h)))
        h, _ = self.lstm(h.transpose(1, 2))          # (batch, length/4, 2*hidden)
        return h.max(dim=1).values                   # strongest signal anywhere


class CnnLstm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mode = cfg["input"]
        width = 0
        if self.mode in ("char", "both"):
            self.embed = nn.Embedding(VOCAB_SIZE, cfg["embed_dim"], padding_idx=PAD)
            self.char_branch = Branch(cfg["embed_dim"], cfg["channels"], cfg["kernel"], cfg["hidden"])
            width += 2 * cfg["hidden"]
        if self.mode in ("features", "both"):
            self.feat_branch = Branch(1, cfg["channels"], cfg["kernel"], cfg["hidden"])
            width += 2 * cfg["hidden"]
        self.drop = nn.Dropout(cfg["dropout"])
        self.out = nn.Linear(width, 1)

    def forward(self, chars=None, feats=None):
        parts = []
        if self.mode in ("char", "both"):
            parts.append(self.char_branch(self.embed(chars).transpose(1, 2)))
        if self.mode in ("features", "both"):
            parts.append(self.feat_branch(feats.unsqueeze(1)))   # (batch, 1, 45)
        return self.out(self.drop(torch.cat(parts, dim=1))).squeeze(1)  # logit (>0: malicious)


def _batch(arrays, idx, device):
    return [None if a is None else torch.from_numpy(a[idx]).to(device) for a in arrays]


@torch.no_grad()
def predict_proba(model, arrays, device, batch_size):
    model.eval()
    n = len(next(a for a in arrays if a is not None))
    probs = []
    for start in range(0, n, batch_size):
        idx = slice(start, start + batch_size)
        probs.append(torch.sigmoid(model(*_batch(arrays, idx, device))).float().cpu().numpy())
    return np.concatenate(probs)


# ------------------------------------------------------------------ metrics

def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    def div(a, b):
        return a / b if b else 0.0

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    accuracy = div(tp + tn, len(y_true))
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": div(2 * precision * recall, precision + recall),
        "failure_rate": 1 - accuracy,
        "false_positive_rate": div(fp, fp + tn),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def best_threshold(y_true, prob):
    """Threshold with the highest F1 (used on the validation split only)."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f1 = metrics(y_true, (prob >= t).astype(int))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(round(t, 2)), f1
    return best_t


# ----------------------------------------------------------------- training

def train_model(cfg, data, device, seed=42, log=print):
    """Train on data's train split, early-stop on validation F1 at 0.5.

    Returns (model with the best weights, history, best state, seconds spent training).
    """
    set_seed(seed)
    Xtr, Xva = data.inputs("train", cfg), data.inputs("val", cfg)
    ytr, yva = data.y["train"], data.y["val"]
    model = CnnLstm(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)

    history, best_f1, best_state, stale, seconds = [], -1.0, None, 0, 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        sync(device)
        t0 = time.perf_counter()
        model.train()
        order = torch.randperm(len(ytr), generator=gen).numpy()
        total = 0.0
        for start in range(0, len(order), cfg["batch_size"]):
            idx = order[start:start + cfg["batch_size"]]
            yb = torch.from_numpy(ytr[idx]).float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(*_batch(Xtr, idx, device)), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        sync(device)
        epoch_seconds = time.perf_counter() - t0
        seconds += epoch_seconds

        val_m = metrics(yva, (predict_proba(model, Xva, device, cfg["batch_size"]) >= 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": total / len(order), "val_f1": val_m["f1"],
                        "val_accuracy": val_m["accuracy"], "epoch_seconds": epoch_seconds})
        log(f"  epoch {epoch}: train loss {total / len(order):.4f}  val acc {val_m['accuracy']:.4f}  "
            f"val F1 {val_m['f1']:.4f}  ({epoch_seconds:.0f}s)")
        if val_m["f1"] > best_f1:
            best_f1, stale = val_m["f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= cfg["patience"]:
                log("  early stopping")
                break

    model.load_state_dict(best_state)
    return model, history, best_state, seconds


def evaluate_and_save(cfg, data, model, history, best_state, train_seconds, device, out_dir, seed):
    """Pick the threshold on val, score test once, write everything to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bs = cfg["batch_size"]
    Xva, Xte = data.inputs("val", cfg), data.inputs("test", cfg)
    yva, yte = data.y["val"], data.y["test"]
    threshold = best_threshold(yva, predict_proba(model, Xva, device, bs))
    print(f"threshold chosen on validation: {threshold}")

    predict_proba(model, [None if a is None else a[:bs] for a in Xte], device, bs)  # warm-up
    sync(device)
    t0 = time.perf_counter()
    test_prob = predict_proba(model, Xte, device, bs)
    sync(device)
    predict_seconds = time.perf_counter() - t0

    result = {
        "model": "cnn_lstm", "device": str(device), "config": cfg, "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs_run": len(history),
        "best_val_f1_at_0.5": max(h["val_f1"] for h in history),
        "threshold": threshold,
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "predict_urls_per_second": len(yte) / predict_seconds,
        "n_test": len(yte),
        "test_at_0.5": metrics(yte, (test_prob >= 0.5).astype(int)),
        "test_at_tuned_threshold": metrics(yte, (test_prob >= threshold).astype(int)),
    }
    test = data.df["test"].assign(prob_malicious=test_prob, pred=(test_prob >= threshold).astype(int))
    by_type = test.groupby(["source", "orig_type"]).apply(
        lambda g: pd.Series({"rows": len(g), "accuracy": (g["pred"] == g["label"]).mean()}),
        include_groups=False)
    result["accuracy_by_orig_type"] = {f"{s}/{t}": round(float(r.accuracy), 4) for (s, t), r in by_type.iterrows()}

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    checkpoint = {"state_dict": best_state, "config": cfg, "threshold": threshold}
    if cfg["input"] in ("features", "both"):
        checkpoint["feature_space"] = data.space.state()
    torch.save(checkpoint, out_dir / "model.pt")
    cols = ["url", "label", "orig_type", "source", "prob_malicious"]
    fp = test[(test["pred"] == 1) & (test["label"] == 0)].sort_values("prob_malicious", ascending=False)
    fn = test[(test["pred"] == 0) & (test["label"] == 1)].sort_values("prob_malicious")
    fp[cols].head(200).to_csv(out_dir / "false_positives.csv", index=False)
    fn[cols].head(200).to_csv(out_dir / "false_negatives.csv", index=False)

    m = result["test_at_tuned_threshold"]
    print(f"\nTEST (threshold {threshold}): acc {m['accuracy']:.4f}  precision {m['precision']:.4f}  "
          f"recall {m['recall']:.4f}  F1 {m['f1']:.4f}  FPR {m['false_positive_rate']:.4f}")
    print(f"train {train_seconds:.0f}s  predict {predict_seconds:.1f}s ({result['predict_urls_per_second']:,.0f} URLs/s)")
    print(f"wrote {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")
    return result


def load_checkpoint(path, device):
    """Rebuild a trained model from a model.pt written by this script."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = CnnLstm(ck["config"])
    model.load_state_dict(ck["state_dict"])
    space = FeatureSpace.from_state(ck["feature_space"]) if "feature_space" in ck else None
    return model.to(device), ck["config"], ck["threshold"], space


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", choices=["char", "features", "both"], default=None)
    for key in ("embed_dim", "channels", "kernel", "hidden", "max_len", "batch_size", "epochs", "patience"):
        ap.add_argument(f"--{key.replace('_', '-')}", type=int, default=None)
    for key in ("dropout", "lr", "weight_decay"):
        ap.add_argument(f"--{key.replace('_', '-')}", type=float, default=None)
    ap.add_argument("--sample", type=int, default=0, help="use at most this many rows per split (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    cfg = {k: (getattr(args, k) if getattr(args, k) is not None else v) for k, v in DEFAULTS.items()}
    out_dir = args.out_dir or (ROOT / "results" / ("cnn_lstm_smoke" if args.sample else "cnn_lstm"))
    device = pick_device(args.device)
    print(f"device: {device}\nconfig: {cfg}")

    data = Splits(args.sample, args.seed)
    print("train {:,}  val {:,}  test {:,}".format(*(len(data.df[s]) for s in ("train", "val", "test"))))
    model, history, best_state, seconds = train_model(cfg, data, device, args.seed)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    evaluate_and_save(cfg, data, model, history, best_state, seconds, device, out_dir, args.seed)


if __name__ == "__main__":
    main()
