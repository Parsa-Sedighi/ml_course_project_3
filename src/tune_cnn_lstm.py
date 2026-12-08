"""Hyperparameter search for the CNN-LSTM, using the validation split only.

Stage 1 compares the three input modes (char, features, both) with the same
starting settings. Stage 2 then tunes the winning mode one setting at a time:
for each setting, try the alternative values, and keep a new value only if it
beats the current best validation F1 by more than MIN_GAIN (so single-seed
noise is not chased). The test split is never scored here.

Score = F1 on the validation split at the best validation threshold.

Output (results/cnn_lstm_tuning/): tuning.csv (every run) and best_config.json.

Usage:
    python src/tune_cnn_lstm.py
"""

import json
import time
from pathlib import Path

import pandas as pd

from cnn_lstm_model import (ROOT, Splits, best_threshold, metrics, pick_device,
                            predict_proba, train_model)

OUT_DIR = ROOT / "results" / "cnn_lstm_tuning"
MIN_GAIN = 0.002

# Where tuning starts (the first configuration that was run for the project).
BASE = {
    "input": "char", "embed_dim": 32, "channels": 128, "kernel": 5, "hidden": 128,
    "dropout": 0.3, "lr": 2e-3, "max_len": 200, "batch_size": 512,
    "epochs": 6, "patience": 2, "weight_decay": 1e-4,
}
# Alternatives tried for each setting. embed_dim and max_len only matter when
# the model reads characters.
SEARCH = {
    "kernel": [3, 7],
    "hidden": [64, 256],
    "channels": [64, 256],
    "lr": [1e-3, 4e-3],
    "dropout": [0.5],
    "max_len": [100, 300],
    "embed_dim": [16, 64],
}
CHAR_ONLY = {"max_len", "embed_dim"}


def score(cfg, data, device, label):
    print(f"\n[{label}] {cfg}", flush=True)
    t0 = time.perf_counter()
    model, history, _, train_s = train_model(cfg, data, device, log=lambda s: print(s, flush=True))
    prob = predict_proba(model, data.inputs("val", cfg), device, cfg["batch_size"])
    yva = data.y["val"]
    thr = best_threshold(yva, prob)
    m = metrics(yva, (prob >= thr).astype(int))
    row = {"label": label, **cfg, "epochs_run": len(history), "val_threshold": thr,
           "val_f1": m["f1"], "val_accuracy": m["accuracy"],
           "val_fpr": m["false_positive_rate"], "train_seconds": train_s,
           "wall_seconds": time.perf_counter() - t0}
    print(f"  -> val F1 {m['f1']:.4f}  acc {m['accuracy']:.4f}  FPR {m['false_positive_rate']:.4f}", flush=True)
    return row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = pick_device("auto")
    data = Splits()
    rows = []

    def run(cfg, label):
        row = score(cfg, data, device, label)
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT_DIR / "tuning.csv", index=False)
        return row["val_f1"]

    # Stage 1: input mode.
    best, best_f1 = dict(BASE), -1.0
    for mode in ("char", "features", "both"):
        cfg = {**BASE, "input": mode}
        f1 = run(cfg, f"input={mode}")
        if f1 > best_f1:
            best, best_f1 = cfg, f1
    print(f"\nStage 1 winner: input={best['input']} (val F1 {best_f1:.4f})", flush=True)

    # Stage 2: one setting at a time around the winner.
    for key, values in SEARCH.items():
        if key in CHAR_ONLY and best["input"] == "features":
            continue
        for value in values:
            cfg = {**best, key: value}
            f1 = run(cfg, f"{key}={value}")
            if f1 > best_f1 + MIN_GAIN:
                best, best_f1 = cfg, f1
                print(f"  kept {key}={value}", flush=True)

    (OUT_DIR / "best_config.json").write_text(json.dumps({"val_f1": best_f1, "config": best}, indent=2))
    print(f"\nBest config (val F1 {best_f1:.4f}): {best}", flush=True)


if __name__ == "__main__":
    main()
