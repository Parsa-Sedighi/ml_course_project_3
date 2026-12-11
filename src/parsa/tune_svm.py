"""Cross-validation for the linear SVM on the 45 URL features, on the train split only (Parsa Sedighi's model).

The folds are grouped by host (3-fold StratifiedGroupKFold), so no site is in
both the fitting and the scoring part of a fold. That is the same rule as the
train/val/test split, and each fold keeps about the same share of malicious
URLs. The 45-feature extractor (src/data_prep/url_features.py) is fitted on the
fitting part of each fold only, so its list of top-level domains and its
standardisation never see the scoring part. The validation and test splits
are never used here.

Settings tried:
    stage 1   C in {0.001, 0.01, 0.1, 1, 10} x loss in {squared hinge, hinge},
              with balanced class weights
    stage 2   the stage-1 winner without class weights

How the winner is picked (fixed before the run): each setting is scored by its
F1 at its best threshold on the scoring part of each fold, averaged over the 3
folds, since the final model gets its own threshold on val. Settings within
0.001 of the best mean count as a tie, and a tie goes to the smaller C
(stronger regularisation), then to squared hinge (LinearSVC's default). A
setting that fails to converge in any fold is not picked. Balanced class
weights, the proposal's choice, are kept unless the model without them is
better by more than 0.001.

Each fold's features are extracted once and kept in memory, so every setting
is scored on the same matrices.

Output (results/svm_tuning/): cv_results.csv (every setting and fold),
best_params.json (read by src/parsa/svm_model.py) and cv_f1.png.

Usage:
    python src/parsa/tune_svm.py                  # full run (time: see best_params.json)
    python src/parsa/tune_svm.py --sample 20000   # quick smoke test, writes to results/svm_smoke/
    python src/parsa/tune_svm.py --plot-only      # redraw cv_f1.png from cv_results.csv
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from svm_figures import plot_cv
from svm_model import SMOKE_DIR, TUNING_DIR, best_f1, fit_svm, load_splits, metrics
from url_features import FeatureSpace  # importable once svm_model has added src/data_prep to the path

N_FOLDS = 3
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
LOSSES = ("squared_hinge", "hinge")
TIE = 0.001
RULE = ("highest mean F1 at each fold's best threshold; within 0.001 is a tie, which goes to the "
        "smaller C, then squared hinge; settings that fail to converge in any fold are not picked; "
        "balanced class weights unless no weights are better by more than 0.001")


def featurize_folds(train, seed):
    """Split train into folds grouped by host, and extract each fold's features once."""
    y = train["label"].to_numpy()
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    folds = []
    for k, (fit_idx, held_idx) in enumerate(cv.split(train["url"], y, groups=train["host"]), start=1):
        t0 = time.perf_counter()
        fs = FeatureSpace().fit(train["url"].iloc[fit_idx])
        folds.append({"fold": k, "X_fit": fs.transform(train["url"].iloc[fit_idx]), "y_fit": y[fit_idx],
                      "X_held": fs.transform(train["url"].iloc[held_idx]), "y_held": y[held_idx]})
        print(f"fold {k}: fit on {len(fit_idx):,} URLs, score on {len(held_idx):,} "
              f"({y[held_idx].mean():.1%} malicious) ({time.perf_counter() - t0:.0f}s)", flush=True)
    return folds


def score(params, fold, stage, seed):
    """Fit one setting on a fold's fitting part and score it on the held-out part."""
    svm, seconds, converged = fit_svm(params, fold["X_fit"], fold["y_fit"], seed)
    y, s = fold["y_held"], svm.decision_function(fold["X_held"])
    m = metrics(y, (s > 0).astype(int))
    return {"stage": stage, "C": params["C"], "loss": params["loss"],
            "class_weight": params["class_weight"] or "none", "fold": fold["fold"],
            "n_fit": len(fold["y_fit"]), "n_held": len(y),
            "best_f1": best_f1(y, s), "auc": roc_auc_score(y, s),
            "f1_at_0": m["f1"], "precision_at_0": m["precision"], "recall_at_0": m["recall"],
            "fpr_at_0": m["false_positive_rate"],
            "fit_seconds": seconds, "iterations": int(svm.n_iter_), "converged": converged}


def run(params, folds, stage, seed, rows):
    """Score one setting on every fold, adding a row per fold to rows."""
    new = [score(params, fold, stage, seed) for fold in folds]
    rows.extend(new)
    f1 = [r["best_f1"] for r in new]
    note = "" if all(r["converged"] for r in new) else "  DID NOT CONVERGE"
    print(f"  stage {stage}  C={params['C']:<6g} {params['loss']:<14} {params['class_weight'] or 'none':<9} "
          f"F1 {sum(f1) / len(f1):.4f} (folds {' '.join(f'{v:.4f}' for v in f1)})  "
          f"{sum(r['fit_seconds'] for r in new):.0f}s, up to {max(r['iterations'] for r in new)} iterations{note}",
          flush=True)


def summarise(cv):
    """One row per setting: means over the folds."""
    return (cv.groupby(["stage", "C", "loss", "class_weight"], sort=False)
              .agg(best_f1=("best_f1", "mean"), best_f1_sd=("best_f1", "std"), auc=("auc", "mean"),
                   f1_at_0=("f1_at_0", "mean"), fpr_at_0=("fpr_at_0", "mean"),
                   fit_seconds=("fit_seconds", "mean"), converged=("converged", "all"))
              .reset_index())


def pick_stage1(summary):
    """Best mean F1 among settings that converged in every fold. Ties: smaller C, then squared hinge."""
    ok = summary[(summary["stage"] == 1) & summary["converged"]]
    if ok.empty:
        raise SystemExit("no setting converged in every fold")
    tied = ok[ok["best_f1"] >= ok["best_f1"].max() - TIE]
    return tied.assign(is_hinge=tied["loss"] == "hinge").sort_values(["C", "is_hinge"]).iloc[0]


def main():
    ap = argparse.ArgumentParser(description="Grouped cross-validation for the SVM on the 45 URL features.")
    ap.add_argument("--sample", type=int, default=0, help="use at most this many train rows (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--plot-only", action="store_true", help="redraw cv_f1.png from cv_results.csv")
    args = ap.parse_args()

    out_dir = args.out_dir or (SMOKE_DIR if args.sample else TUNING_DIR)
    if args.plot_only:
        best = json.loads((out_dir / "best_params.json").read_text())
        plot_cv(pd.read_csv(out_dir / "cv_results.csv"), best, out_dir / "cv_f1.png")
        print(f"wrote {out_dir / 'cv_f1.png'}")
        return

    start = time.perf_counter()
    train = load_splits(args.sample, args.seed, names=("train",))["train"]
    print(f"train {len(train):,} URLs from {train['host'].nunique():,} hosts, "
          f"{N_FOLDS} folds grouped by host", flush=True)
    folds = featurize_folds(train, args.seed)

    rows = []
    for loss in LOSSES:
        for c in C_GRID:
            run({"C": c, "loss": loss, "class_weight": "balanced"}, folds, 1, args.seed, rows)
    win = pick_stage1(summarise(pd.DataFrame(rows)))
    params = {"C": float(win["C"]), "loss": win["loss"], "class_weight": "balanced"}
    print(f"stage 1 winner: C={params['C']:g}, {params['loss']}", flush=True)

    run({**params, "class_weight": None}, folds, 2, args.seed, rows)
    cv = pd.DataFrame(rows)
    summary = summarise(cv)
    unweighted = summary[summary["stage"] == 2].iloc[0]
    if unweighted["converged"] and unweighted["best_f1"] > win["best_f1"] + TIE:
        params["class_weight"] = None
    chosen = summary[(summary["C"] == params["C"]) & (summary["loss"] == params["loss"])
                     & (summary["class_weight"] == (params["class_weight"] or "none"))].iloc[0]

    best = {**params,
            "cv_best_f1_mean": round(float(chosen["best_f1"]), 4),
            "cv_best_f1_sd": round(float(chosen["best_f1_sd"]), 4),
            "cv_auc_mean": round(float(chosen["auc"]), 4),
            "features": "45 URL features (src/data_prep/url_features.py)",
            "rule": RULE, "folds": N_FOLDS, "grouped_by": "host", "n_train": len(train), "seed": args.seed,
            "minutes": round((time.perf_counter() - start) / 60, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    cv.round({"best_f1": 4, "auc": 4, "f1_at_0": 4, "precision_at_0": 4, "recall_at_0": 4, "fpr_at_0": 4,
              "fit_seconds": 2}).to_csv(out_dir / "cv_results.csv", index=False)
    (out_dir / "best_params.json").write_text(json.dumps(best, indent=2))
    plot_cv(cv, best, out_dir / "cv_f1.png")

    print(f"\n{summary.round(4).to_string(index=False)}")
    print(f"\nchosen: C={params['C']:g}, {params['loss']}, class_weight={params['class_weight']}  "
          f"(mean F1 {best['cv_best_f1_mean']:.4f}, sd {best['cv_best_f1_sd']:.4f})")
    print(f"wrote {out_dir}  ({best['minutes']} minutes)")


if __name__ == "__main__":
    main()
