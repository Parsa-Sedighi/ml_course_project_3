"""Linear SVM on the 45 URL features from the proposal (Parsa Sedighi's model).

Reads the shared splits data/clean/train.csv, val.csv and test.csv (built by
src/data_prep/data_prep.py and src/data_prep/make_splits.py) and writes its
results to results/svm/.

Features: the team's 45 URL features from Section 2.1.1 of the proposal,
computed by src/data_prep/url_features.py (FeatureSpace): 20 lengths, counts,
digit and special-character ratios and flags, and a one-hot encoding of the 25
most common top-level domains. The extractor is fitted on train only and
standardises every column, so a weight is the change in the SVM score when its
feature rises by one standard deviation.

Steps:
    1. fit the extractor and a LinearSVC on train, with the settings in
       results/svm_tuning/best_params.json (written by src/parsa/tune_svm.py)
    2. calibrate the SVM's scores into probabilities with Platt scaling and
       choose the decision threshold, both on val
    3. score test once

Outputs (results/svm/):
    metrics.json            settings, val and test metrics, timings, environment
    feature_weights.csv     the weight of each of the 45 features, with its mean
                            value in benign and malicious training URLs
    false_positives.csv     the 200 most confident errors of each kind, with
    false_negatives.csv     their predicted probability of being malicious
    error_breakdown.csv     test error rates by attack type, URL length, URL shape
                            and whether the host is an IP address
    confusion_matrix.png, roc_pr_curves.png, test_summary.png (the three
    together, for the report), calibration.png, feature_weights.png
    svm_model.joblib        the fitted extractor, calibrated SVM and threshold
                            (used by src/parsa/svm_error_analysis.py; load it
                            with the same scikit-learn version)

The metrics and the threshold rule are the CNN-LSTM's
(src/sam/cnn_lstm_model.py), so the two models' numbers compare directly.

Timing. train_seconds covers fitting the extractor and the SVM on train.
predict_seconds covers scoring the extracted test features, like the
CNN-LSTM's, which leaves out turning URLs into model input. Extracting the
test features is timed separately, and predict_seconds_with_features includes it.

Usage:
    python src/parsa/svm_model.py                 # full run: under a minute on a CPU
    python src/parsa/svm_model.py --sample 5000   # quick smoke test, writes to results/svm_smoke/
"""

import argparse
import json
import os
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score)
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "data_prep"))  # the shared feature extractor, as in src/sam/

from svm_figures import (plot_calibration, plot_confusion, plot_feature_weights, plot_roc_pr,
                         plot_test_summary)
from url_features import NUMERIC_NAMES, FeatureSpace, extract

CLEAN_DIR = ROOT / "data" / "clean"
RESULTS_DIR = ROOT / "results" / "svm"
TUNING_DIR = ROOT / "results" / "svm_tuning"
SMOKE_DIR = ROOT / "results" / "svm_smoke"  # output of --sample runs, not committed
SPLITS = ("train", "val", "test")

# SVM settings used when src/parsa/tune_svm.py has not written best_params.json.
BASELINE = {"C": 1.0, "loss": "squared_hinge", "class_weight": "balanced"}

N_ERRORS = 200  # errors listed in each error file, as for the CNN-LSTM
IP_HOST = r"\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?"  # a host that is an IPv4 address, maybe with a port

# Readable names for the 20 numeric features of src/data_prep/url_features.py, in its order.
FEATURE_LABELS = {
    "tld_len": "top-level domain length", "domain_len": "domain length",
    "n_subdomains": "number of subdomains", "subdomain_len": "subdomain length",
    "n_path_segments": "number of path segments", "path_len": "path length",
    "query_len": "query length", "n_query_params": "number of query parameters",
    "domain_digit_ratio": "digit ratio, domain", "domain_special_ratio": "special-character ratio, domain",
    "subdomain_digit_ratio": "digit ratio, subdomains",
    "subdomain_special_ratio": "special-character ratio, subdomains",
    "path_digit_ratio": "digit ratio, path", "path_special_ratio": "special-character ratio, path",
    "query_digit_ratio": "digit ratio, query", "query_special_ratio": "special-character ratio, query",
    "has_https": "has https://", "has_http": "has http://",
    "multi_tld": "several top-level-domain names in host", "raw_ip": "host is an IP address",
}


def feature_label(name):
    """A readable name for one of the 45 features: 'tld=de' becomes '.de'."""
    if name.startswith("tld="):
        return "." + name[len("tld="):]
    return FEATURE_LABELS.get(name, name)


def load_splits(sample=0, seed=42, names=SPLITS):
    """Read the shared splits. With sample > 0, keep at most that many rows per split."""
    missing = [n for n in names if not (CLEAN_DIR / f"{n}.csv").exists()]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}.csv in data/clean/: "
                         "run src/data_prep/data_prep.py and src/data_prep/make_splits.py first")
    splits = {}
    for name in names:
        # keep_default_na=False keeps URLs such as "null" or "nan" as text.
        df = pd.read_csv(CLEAN_DIR / f"{name}.csv", keep_default_na=False)
        if sample and len(df) > sample:
            df = df.sample(n=sample, random_state=seed).reset_index(drop=True)
        splits[name] = df
    return splits


def svm_params():
    """The settings chosen by cross-validation if they exist, else the baseline.

    Returns the settings, where they came from, and their cross-validated F1 (or None).
    """
    path = TUNING_DIR / "best_params.json"
    if path.exists():
        best = json.loads(path.read_text())
        return ({k: best[k] for k in BASELINE}, "results/svm_tuning/best_params.json",
                best.get("cv_best_f1_mean"))
    return dict(BASELINE), "baseline (no best_params.json yet)", None


def make_svm(params, seed=42):
    # max_iter is raised from the default 1,000 so that large C values converge.
    # LinearSVC's default dual="auto" solves the primal problem for the squared
    # hinge loss (far more URLs than features) and the dual problem for the
    # hinge loss, which LIBLINEAR can only solve that way.
    return LinearSVC(C=params["C"], loss=params["loss"], class_weight=params["class_weight"],
                     max_iter=5000, random_state=seed)


def fit_svm(params, X, y, seed=42):
    """Fit a LinearSVC. Returns it, the seconds taken, and whether it converged within max_iter."""
    svm = make_svm(params, seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter()
        svm.fit(X, y)
        seconds = time.perf_counter() - t0
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return svm, seconds, converged


# ------------------------------------------------------------------ metrics
# Same definitions as metrics() and best_threshold() in src/sam/cnn_lstm_model.py,
# so the SVM's numbers compare directly with the CNN-LSTM's. Copied rather
# than imported, so the SVM does not need PyTorch.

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


def best_f1(y_true, score):
    """F1 at the threshold on the score that gives the highest F1.

    Used to compare settings in src/parsa/tune_svm.py, since the final model gets its
    own threshold anyway.
    """
    precision, recall, _ = precision_recall_curve(y_true, score)
    return float((2 * precision * recall / np.maximum(precision + recall, 1e-12)).max())


# ------------------------------------------------------------- interpretation

def feature_weights(fs, svm, train):
    """Every feature's weight, with its mean raw value in benign and malicious training URLs.

    The inputs are standardised, so a weight is the change in the SVM score when
    the feature rises by one standard deviation (positive: towards malicious).
    For the yes/no features (flags and top-level domains) the mean is the share
    of URLs that have the feature.
    """
    numeric, tld = extract(train["url"])
    onehot = (tld[:, None] == np.asarray(fs.tlds, dtype=object)[None, :]).astype(np.float32)
    raw = np.hstack([numeric, onehot])
    y = train["label"].to_numpy()
    weights = pd.DataFrame({
        "feature": fs.names,
        "label": [feature_label(n) for n in fs.names],
        "group": ["URL structure"] * len(NUMERIC_NAMES) + ["top-level domain"] * len(fs.tlds),
        "weight": svm.coef_.ravel(),
        "mean_benign": raw[y == 0].mean(axis=0),
        "mean_malicious": raw[y == 1].mean(axis=0),
    })
    return weights.sort_values("weight", ascending=False).round(4).reset_index(drop=True)


def error_breakdown(test):
    """Test error rates at the chosen threshold, by attack type, URL length, URL shape and IP hosts.

    false_positive_rate: share of the group's benign URLs flagged as malicious.
    miss_rate: share of the group's malicious URLs not flagged (1 - recall).
    """
    url = test["url"]
    shape = np.select([url.str.contains("?", regex=False), url.str.contains("/", regex=False)],
                      ["has a query string", "has a path, no query"], "domain only")
    groupings = {
        "attack type": test["source"] + "/" + test["orig_type"],
        "URL length": pd.cut(url.str.len(), [0, 20, 40, 80, 160, np.inf],
                             labels=["1-20 chars", "21-40 chars", "41-80 chars", "81-160 chars", "over 160 chars"]),
        "URL shape": pd.Series(shape, index=test.index),
        "host is an IP address": test["host"].str.fullmatch(IP_HOST).map({True: "yes", False: "no"}),
    }
    rows = []
    for grouping, key in groupings.items():
        for group, part in test.groupby(key, observed=True):
            benign, malicious = part[part["label"] == 0], part[part["label"] == 1]
            rows.append({
                "grouping": grouping, "group": group, "urls": len(part),
                "malicious_share": part["label"].mean(),
                "accuracy": (part["pred"] == part["label"]).mean(),
                "false_positive_rate": (benign["pred"] == 1).mean() if len(benign) else np.nan,
                "miss_rate": (malicious["pred"] == 0).mean() if len(malicious) else np.nan,
            })
    return pd.DataFrame(rows).round(4)


def environment():
    """Where the timings were measured."""
    return {"os": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "tldextract": version("tldextract")}


def main():
    ap = argparse.ArgumentParser(description="Linear SVM on the 45 URL features: train, calibrate on val, score test.")
    ap.add_argument("--sample", type=int, default=0, help="use at most this many rows per split (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or (SMOKE_DIR if args.sample else RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_splits(args.sample, args.seed)
    train, val, test = data["train"], data["val"], data["test"]
    y_train, y_val, y_test = (d["label"].to_numpy() for d in (train, val, test))
    params, params_from, cv_f1 = svm_params()
    print(f"train {len(train):,}  val {len(val):,}  test {len(test):,}")
    print(f"SVM settings: {params}  ({params_from})")

    # 1. Fit the 45-feature extractor and the SVM on train.
    t0 = time.perf_counter()
    fs = FeatureSpace().fit(train["url"])
    X_train = fs.transform(train["url"])
    features_fit_seconds = time.perf_counter() - t0
    svm, svm_fit_seconds, converged = fit_svm(params, X_train, y_train, args.seed)
    print(f"{X_train.shape[1]} features.  Extracting train: {features_fit_seconds:.1f}s.  "
          f"SVM training: {svm_fit_seconds:.1f}s ({svm.n_iter_} iterations).")
    if not converged:
        print("warning: the SVM did not converge within max_iter")
    weights = feature_weights(fs, svm, train)

    # 2. Calibrate the scores and choose the threshold, both on val. FrozenEstimator
    # keeps the fitted SVM as it is, so only the sigmoid is fitted here.
    X_val = fs.transform(val["url"])
    t0 = time.perf_counter()
    calibrated = CalibratedClassifierCV(FrozenEstimator(svm), method="sigmoid").fit(X_val, y_val)
    calibrate_seconds = time.perf_counter() - t0
    val_prob = calibrated.predict_proba(X_val)[:, 1]
    threshold = best_threshold(y_val, val_prob)
    sigmoid = calibrated.calibrated_classifiers_[0].calibrators[0]  # P(malicious) = 1 / (1 + exp(a * score + b))
    a, b = float(sigmoid.a_), float(sigmoid.b_)
    print(f"threshold chosen on validation: {threshold} (an SVM score of {(np.log(1 / threshold - 1) - b) / a:.3f})")

    # 3. Score test once.
    t0 = time.perf_counter()
    X_test = fs.transform(test["url"])
    features_test_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    test_prob = calibrated.predict_proba(X_test)[:, 1]
    predict_seconds = time.perf_counter() - t0

    test = test.assign(prob_malicious=test_prob, pred=(test_prob >= threshold).astype(int))
    tuned = metrics(y_test, test["pred"])
    by_type = (test["pred"] == test["label"]).groupby([test["source"], test["orig_type"]]).mean()
    result = {
        "model": "svm", "device": "cpu",
        "params": params, "params_from": params_from, "cv_best_f1_mean": cv_f1,
        "features": {"extractor": "src/data_prep/url_features.py (FeatureSpace), fitted on train", "names": fs.names},
        "seed": args.seed,
        "n_features": X_train.shape[1], "svm_iterations": int(svm.n_iter_), "converged": converged,
        "platt_sigmoid": {"a": a, "b": b},
        "threshold": threshold,
        "threshold_as_svm_score": (np.log(1 / threshold - 1) - b) / a,
        "train_seconds": features_fit_seconds + svm_fit_seconds,
        "features_fit_seconds": features_fit_seconds,
        "svm_fit_seconds": svm_fit_seconds,
        "calibrate_seconds": calibrate_seconds,
        "predict_seconds": predict_seconds,
        "predict_urls_per_second": len(test) / predict_seconds,
        "features_test_seconds": features_test_seconds,
        "predict_seconds_with_features": features_test_seconds + predict_seconds,
        "predict_urls_per_second_with_features": len(test) / (features_test_seconds + predict_seconds),
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "val_at_tuned_threshold": metrics(y_val, (val_prob >= threshold).astype(int)),
        "val_roc_auc": roc_auc_score(y_val, val_prob),
        "test_at_0.5": metrics(y_test, (test_prob >= 0.5).astype(int)),
        "test_at_tuned_threshold": tuned,
        "accuracy_by_class": {"benign": 1 - tuned["false_positive_rate"], "malicious": tuned["recall"]},
        "accuracy_by_orig_type": {f"{s}/{t}": round(float(v), 4) for (s, t), v in by_type.items()},
        "test_roc_auc": roc_auc_score(y_test, test_prob),
        "test_pr_auc": average_precision_score(y_test, test_prob),
        "test_brier_score": brier_score_loss(y_test, test_prob),
        "environment": environment(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))

    # 4. Errors, feature weights and figures.
    cols = ["url", "label", "orig_type", "source", "prob_malicious"]
    fp = test[(test["pred"] == 1) & (test["label"] == 0)].sort_values("prob_malicious", ascending=False)
    fn = test[(test["pred"] == 0) & (test["label"] == 1)].sort_values("prob_malicious")
    fp[cols].head(N_ERRORS).to_csv(out_dir / "false_positives.csv", index=False)
    fn[cols].head(N_ERRORS).to_csv(out_dir / "false_negatives.csv", index=False)
    weights.to_csv(out_dir / "feature_weights.csv", index=False)
    error_breakdown(test).to_csv(out_dir / "error_breakdown.csv", index=False)

    plot_confusion(tuned, threshold, out_dir / "confusion_matrix.png")
    plot_roc_pr(y_test, test_prob, threshold, out_dir / "roc_pr_curves.png")
    plot_test_summary(y_test, test_prob, tuned, threshold, out_dir / "test_summary.png")
    plot_calibration(y_test, test_prob, threshold, out_dir / "calibration.png")
    plot_feature_weights(weights, out_dir / "feature_weights.png")
    joblib.dump({"features": fs.state(), "calibrated_svm": calibrated, "threshold": threshold},
                out_dir / "svm_model.joblib")

    m = tuned
    print(f"\nTEST (threshold {threshold}): acc {m['accuracy']:.4f}  precision {m['precision']:.4f}  "
          f"recall {m['recall']:.4f}  F1 {m['f1']:.4f}  FPR {m['false_positive_rate']:.4f}  "
          f"ROC-AUC {result['test_roc_auc']:.4f}")
    print(f"train {result['train_seconds']:.1f}s (features {features_fit_seconds:.1f}s + SVM {svm_fit_seconds:.1f}s)  "
          f"predict {predict_seconds:.3f}s ({result['predict_urls_per_second']:,.0f} URLs/s), "
          f"{result['predict_seconds_with_features']:.1f}s with feature extraction "
          f"({result['predict_urls_per_second_with_features']:,.0f} URLs/s)")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
