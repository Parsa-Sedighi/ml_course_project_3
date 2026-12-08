"""CNN-LSTM classifier for malicious URL detection (Sam Garcia's model).

Reads the shared splits data/clean/train.csv, val.csv and test.csv (built by
src/data_prep.py and src/make_splits.py) and writes results to results/cnn_lstm/.

Architecture (character level, the whole normalised URL is the input):
    Embedding -> Conv1D + MaxPool (local patterns: odd subdomains, path tokens)
              -> Conv1D + MaxPool
              -> bidirectional LSTM (how those patterns relate across the URL)
              -> global max-pool over time -> Dropout -> Linear -> logit

Training uses the train split, early stopping and the decision threshold are
chosen on the validation split, and the test split is only used for the final
numbers. Metrics match the rest of the project: accuracy, precision, recall,
F1, failure rate, false-positive rate, training time and prediction time.

Usage:
    python src/cnn_lstm_model.py                   # full run
    python src/cnn_lstm_model.py --sample 5000     # quick smoke test, writes to results/cnn_lstm_smoke/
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

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
RESULTS_DIR = ROOT / "results" / "cnn_lstm"

# Characters get ids 2..; 0 is padding and 1 is "any other character".
PAD, UNK = 0, 1
CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" \
        "-._~:/?#[]@!$&'()*+,;=%"
CHAR_TO_ID = {c: i + 2 for i, c in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS) + 2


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


def load_split(name, sample, seed):
    df = pd.read_csv(CLEAN_DIR / f"{name}.csv", keep_default_na=False)
    if sample and len(df) > sample:
        df = df.sample(n=sample, random_state=seed).reset_index(drop=True)
    return df


class CnnLstm(nn.Module):
    def __init__(self, embed_dim=32, channels=128, hidden=128, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=PAD)
        self.conv1 = nn.Conv1d(embed_dim, channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(channels, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h = self.embed(x).transpose(1, 2)            # (batch, embed, length)
        h = self.pool(torch.relu(self.conv1(h)))     # (batch, channels, length/2)
        h = self.pool(torch.relu(self.conv2(h)))     # (batch, channels, length/4)
        h, _ = self.lstm(h.transpose(1, 2))          # (batch, length/4, 2*hidden)
        h = h.max(dim=1).values                      # strongest signal anywhere in the URL
        return self.out(self.drop(h)).squeeze(1)     # logit (>0 means malicious)


@torch.no_grad()
def predict_proba(model, X, device, batch_size):
    model.eval()
    probs = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start:start + batch_size]).to(device)
        probs.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(probs)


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
    """Threshold with the highest F1 on the validation split."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f1 = metrics(y_true, (prob >= t).astype(int))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(round(t, 2)), f1
    return best_t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=200, help="characters kept per URL")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=2, help="epochs without val F1 gain before stopping")
    ap.add_argument("--sample", type=int, default=0, help="use at most this many rows per split (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or (ROOT / "results" / ("cnn_lstm_smoke" if args.sample else "cnn_lstm"))
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"device: {device}")

    train, val, test = (load_split(n, args.sample, args.seed) for n in ("train", "val", "test"))
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,}")
    Xtr, Xva, Xte = (encode(d["url"], args.max_len) for d in (train, val, test))
    ytr, yva, yte = (d["label"].to_numpy() for d in (train, val, test))
    print(f"{(train['url'].str.len() > args.max_len).mean():.1%} of train URLs are truncated at {args.max_len} characters")

    model = CnnLstm().to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    history, best_f1, best_state, stale = [], -1.0, None, 0
    gen = torch.Generator().manual_seed(args.seed)
    train_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        sync(device)
        t0 = time.perf_counter()
        model.train()
        order = torch.randperm(len(Xtr), generator=gen).numpy()
        total = 0.0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            xb = torch.from_numpy(Xtr[idx]).to(device)
            yb = torch.from_numpy(ytr[idx]).float().to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        sync(device)
        epoch_seconds = time.perf_counter() - t0
        train_seconds += epoch_seconds

        val_prob = predict_proba(model, Xva, device, args.batch_size)
        val_m = metrics(yva, (val_prob >= 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": total / len(order), "val_f1": val_m["f1"],
                        "val_accuracy": val_m["accuracy"], "epoch_seconds": epoch_seconds})
        print(f"epoch {epoch}: train loss {total / len(order):.4f}  val acc {val_m['accuracy']:.4f}  "
              f"val F1 {val_m['f1']:.4f}  ({epoch_seconds:.0f}s)")
        if val_m["f1"] > best_f1:
            best_f1, stale = val_m["f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print("early stopping")
                break

    model.load_state_dict(best_state)
    val_prob = predict_proba(model, Xva, device, args.batch_size)
    threshold = best_threshold(yva, val_prob)
    print(f"threshold chosen on validation: {threshold}")

    predict_proba(model, Xte[: args.batch_size], device, args.batch_size)  # warm-up
    sync(device)
    t0 = time.perf_counter()
    test_prob = predict_proba(model, Xte, device, args.batch_size)
    sync(device)
    predict_seconds = time.perf_counter() - t0

    result = {
        "model": "cnn_lstm",
        "device": str(device),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "parameters": sum(p.numel() for p in model.parameters()),
        "epochs_run": len(history),
        "best_val_f1_at_0.5": best_f1,
        "threshold": threshold,
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "predict_urls_per_second": len(Xte) / predict_seconds,
        "n_test": len(Xte),
        "test_at_0.5": metrics(yte, (test_prob >= 0.5).astype(int)),
        "test_at_tuned_threshold": metrics(yte, (test_prob >= threshold).astype(int)),
    }

    pred = (test_prob >= threshold).astype(int)
    test = test.assign(prob_malicious=test_prob, pred=pred)
    by_type = test.groupby(["source", "orig_type"]).apply(
        lambda g: pd.Series({"rows": len(g), "accuracy": (g["pred"] == g["label"]).mean()}),
        include_groups=False,
    )
    result["accuracy_by_orig_type"] = {f"{s}/{t}": round(float(r.accuracy), 4) for (s, t), r in by_type.iterrows()}

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    torch.save({"state_dict": best_state, "max_len": args.max_len, "threshold": threshold}, out_dir / "model.pt")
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


if __name__ == "__main__":
    main()
