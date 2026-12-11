"""Figures for the SVM, drawn by src/parsa/tune_svm.py and src/parsa/svm_model.py.

Colours: blue, orange and aqua are the first three slots of a colour-blind-safe
categorical palette. The feature weights use red (towards malicious) and blue
(towards benign), and the confusion matrix uses a one-hue blue ramp. Text is
grey or near-black, never coloured, and grid lines are solid hairlines, so
the figures also read in greyscale print.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score, roc_curve)

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

STYLE = {
    "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelcolor": INK_SOFT, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK_SOFT, "ytick.labelcolor": INK_SOFT,
    "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK_SOFT,
    "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
}
# A marker with a white ring, so it stays visible where it sits on a line.
RINGED = {"markersize": 7, "markeredgecolor": "white", "markeredgewidth": 1.5}
# In the cross-validation figure, each loss is nudged sideways on the log C axis so
# the fold bars do not overlap; the setting without class weights sits further right.
NUDGE = {"squared_hinge": 0.88, "hinge": 1.14}
NO_WEIGHTS_NUDGE = 1.5


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def plot_cv(cv, best, path):
    """Cross-validated F1 against C, one line per loss. Bars span the three folds.

    Settings that did not converge in every fold have hollow markers.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        stage1 = cv[cv["stage"] == 1]
        any_hollow = False
        for loss, colour, name in (("squared_hinge", BLUE, "squared hinge"), ("hinge", ORANGE, "hinge")):
            g = (stage1[stage1["loss"] == loss].groupby("C")
                 .agg(mean=("best_f1", "mean"), min=("best_f1", "min"), max=("best_f1", "max"),
                      converged=("converged", "all")))
            x = g.index * NUDGE[loss]
            ax.errorbar(x, g["mean"], yerr=[g["mean"] - g["min"], g["max"] - g["mean"]],
                        color=colour, marker="o", elinewidth=1, capsize=0, **RINGED,
                        label=f"{name} loss, balanced class weights")
            hollow = ~g["converged"].astype(bool)
            if hollow.any():
                any_hollow = True
                # zorder 3: errorbar draws its own markers above the default level.
                ax.plot(x[hollow.to_numpy()], g["mean"][hollow], "o", linestyle="none", markersize=7,
                        markerfacecolor="white", markeredgecolor=colour, markeredgewidth=1.5, zorder=3)
        stage2 = cv[cv["stage"] == 2]
        if len(stage2):
            f1 = stage2["best_f1"]
            ax.errorbar([stage2["C"].iloc[0] * NO_WEIGHTS_NUDGE], [f1.mean()],
                        yerr=[[f1.mean() - f1.min()], [f1.max() - f1.mean()]],
                        color=AQUA, marker="D", linestyle="none", elinewidth=1, capsize=0, **RINGED,
                        label=f"{stage2['loss'].iloc[0].replace('_', ' ')} loss, no class weights")

        # A ring around the chosen setting (a label would collide with the fold bars).
        chosen = cv[(cv["C"] == best["C"]) & (cv["loss"] == best["loss"])
                    & (cv["class_weight"] == (best["class_weight"] or "none"))]
        nudge = NO_WEIGHTS_NUDGE if best["class_weight"] is None else NUDGE[best["loss"]]
        ax.plot([best["C"] * nudge], [chosen["best_f1"].mean()], "o", markersize=15, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.2, label="chosen setting")
        if any_hollow:
            ax.plot([], [], "o", markersize=7, markerfacecolor="white", markeredgecolor=INK_SOFT,
                    markeredgewidth=1.5, linestyle="none", label="did not converge in every fold")

        grid_c = sorted(stage1["C"].unique())
        ax.set_xscale("log")
        ax.set_xticks(grid_c, [f"{c:g}" for c in grid_c])
        ax.minorticks_off()
        ax.set_xlabel("C (larger means weaker regularisation)")
        ax.set_ylabel("F1 at best threshold\n(mean of 3 folds)")
        ax.set_title("Cross-validation on train, folds grouped by host")
        # The three settings first, then the two markers that annotate them.
        handles, labels = ax.get_legend_handles_labels()
        order = sorted(range(len(labels)), key=lambda i: ("loss" not in labels[i], i))
        ax.legend([handles[i] for i in order], [labels[i] for i in order],
                  loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
        _save(fig, path)


def _confusion_panel(ax, m, threshold, title):
    """Confusion matrix: counts, and each cell's share of its true class."""
    cells = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    share = cells / cells.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blues", BLUE_RAMP), vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cells[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.5 else INK)
    names = ["benign", "malicious"]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true class")
    ax.set_title(title.format(threshold=threshold))
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _roc_pr_panels(roc_ax, pr_ax, y, prob, threshold):
    """ROC and precision-recall curves, with the operating point at the chosen threshold."""
    y, prob = np.asarray(y), np.asarray(prob)
    fpr, tpr, _ = roc_curve(y, prob)
    precision, recall, _ = precision_recall_curve(y, prob)
    pred = prob >= threshold
    op_fpr, op_recall, op_precision = pred[y == 0].mean(), pred[y == 1].mean(), y[pred].mean()
    roc_ax.plot([0, 1], [0, 1], color=AXIS, linewidth=0.8)  # a classifier that guesses
    roc_ax.plot(fpr, tpr, color=BLUE, label="SVM, all thresholds")
    roc_ax.plot(op_fpr, op_recall, "o", color=BLUE, **RINGED, label=f"SVM at threshold {threshold:.2f}")
    roc_ax.text(0.95, 0.06, f"SVM ROC-AUC {roc_auc_score(y, prob):.3f}", transform=roc_ax.transAxes,
                ha="right", color=INK_SOFT, fontsize=8)
    pr_ax.axhline(y.mean(), color=AXIS, linewidth=0.8)  # precision of flagging everything
    pr_ax.plot(recall, precision, color=BLUE)
    pr_ax.plot(op_recall, op_precision, "o", color=BLUE, **RINGED)
    pr_ax.text(0.04, 0.3, f"SVM PR-AUC {average_precision_score(y, prob):.3f}", transform=pr_ax.transAxes,
               color=INK_SOFT, fontsize=8)
    roc_ax.set(xlabel="false-positive rate", ylabel="recall", title="ROC curve", xlim=(0, 1), ylim=(0, 1.01))
    pr_ax.set(xlabel="recall", ylabel="precision", title="Precision-recall curve", xlim=(0, 1), ylim=(0.35, 1.01))
    pr_ax.annotate("share of URLs that are malicious", (0.02, y.mean()), xytext=(0, 4),
                   textcoords="offset points", color=INK_SOFT, fontsize=7.5)


def plot_confusion(m, threshold, path):
    """Test confusion matrix on its own."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.3, 2.9))
        _confusion_panel(ax, m, threshold, "Test set, threshold {threshold:.2f}")
        _save(fig, path)


def plot_roc_pr(y, prob, threshold, path):
    """ROC and precision-recall curves on test."""
    with plt.rc_context(STYLE):
        fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(6.4, 3.2))
        _roc_pr_panels(roc_ax, pr_ax, y, prob, threshold)
        fig.legend(*roc_ax.get_legend_handles_labels(), loc="lower center", ncol=2,
                   bbox_to_anchor=(0.5, -0.06), fontsize=7.5)
        fig.tight_layout()
        _save(fig, path)


def plot_test_summary(y, prob, m, threshold, path):
    """Confusion matrix, ROC and precision-recall curves side by side: the report's results figure."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [0.9, 1, 1]})
        _confusion_panel(axes[0], m, threshold, "Confusion matrix")
        _roc_pr_panels(axes[1], axes[2], y, prob, threshold)
        fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=2,
                   bbox_to_anchor=(0.5, -0.07), fontsize=7.5)
        fig.tight_layout(w_pad=1.5)
        _save(fig, path)


def plot_calibration(y, prob, threshold, path):
    """Reliability curve of the calibrated probabilities, and their spread by true class."""
    y, prob = np.asarray(y), np.asarray(prob)
    observed, predicted = calibration_curve(y, prob, n_bins=10)
    with plt.rc_context(STYLE):
        fig, (cal_ax, hist_ax) = plt.subplots(1, 2, figsize=(6.4, 2.9))
        cal_ax.plot([0, 1], [0, 1], color=AXIS, linewidth=0.8)  # perfect calibration
        cal_ax.plot(predicted, observed, color=BLUE, marker="o", markersize=5, markeredgecolor="white",
                    markeredgewidth=1.2)
        cal_ax.text(0.04, 0.9, f"Brier score {brier_score_loss(y, prob):.3f}", transform=cal_ax.transAxes,
                    color=INK_SOFT, fontsize=8)
        cal_ax.set(xlabel="predicted probability (10 bins)", ylabel="share actually malicious",
                   title="Calibration on test", xlim=(0, 1), ylim=(0, 1))

        bins = np.linspace(0, 1, 41)
        hist_ax.hist(prob[y == 0], bins=bins, histtype="step", color=BLUE, linewidth=1.6, label="benign URLs")
        hist_ax.hist(prob[y == 1], bins=bins, histtype="step", color=ORANGE, linewidth=1.6, label="malicious URLs")
        hist_ax.axvline(threshold, color=INK_SOFT, linewidth=1)
        hist_ax.annotate(f"threshold {threshold:.2f}", (threshold, 1), xycoords=("data", "axes fraction"),
                         xytext=(4, -10), textcoords="offset points", color=INK_SOFT, fontsize=8)
        hist_ax.set_yscale("log")
        hist_ax.set(xlabel="predicted probability of malicious", ylabel="test URLs (log scale)",
                    title="Predicted probability by true class", xlim=(0, 1))
        hist_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        fig.tight_layout()
        _save(fig, path)


def plot_feature_weights(weights, path):
    """The SVM weight of each of the 45 features: URL structure on the left, top-level domains on the right.

    weights: the table from feature_weights() in src/parsa/svm_model.py (columns label, group, weight).
    The features are standardised, so a weight is the change in the SVM score per
    standard deviation of the feature. Both panels share the x scale.
    """
    panels = (("URL structure", "URL structure (20 features)"),
              ("top-level domain", "Top-level domain (25 indicators)"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 4.4), sharex=True)
        for ax, (group, title) in zip(axes, panels):
            part = weights[weights["group"] == group].sort_values("weight", ascending=False)
            ypos = np.arange(len(part))
            ax.barh(ypos, part["weight"], height=0.62, color=np.where(part["weight"] > 0, RED, BLUE))
            ax.axvline(0, color=AXIS, linewidth=0.8)
            ax.set_yticks(ypos, part["label"], fontsize=7.5)
            ax.set_ylim(len(part) - 0.5, -0.5)  # largest weight at the top
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
            ax.set_xlabel("weight per standard deviation")
            ax.set_title(title)
        fig.legend(handles=[Patch(color=RED, label="pushes towards malicious"),
                            Patch(color=BLUE, label="pushes towards benign")],
                   loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=7.5)
        fig.tight_layout(w_pad=2)
        _save(fig, path)
