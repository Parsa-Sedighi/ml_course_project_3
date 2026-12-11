"""Where the final SVM's test errors come from (Parsa Sedighi's model).

Loads the model saved by src/parsa/svm_model.py (results/svm/svm_model.joblib) and
the shared splits, scores the test split again (the same probabilities and
threshold as svm_model.py), and writes results/svm/error_analysis.txt:

    1. errors by host      how concentrated the false positives and misses are
    2. URL patterns        false-positive rate and miss rate of test URLs with
                           a given pattern, and the pattern's malicious share in train
    3. doubtful labels     URLs that copy a PayPal or battle.net login page but
                           are labelled benign and are not on paypal.com or
                           battle.net
    4. explanations        how the 45 features move the score of the most
                           confident false positive and miss, and of two examples

Nothing here changes the model, the threshold or the test numbers.

Usage:
    python src/parsa/svm_error_analysis.py   # after src/parsa/svm_model.py; under a minute
"""

import argparse
import sys

import joblib
import numpy as np
import pandas as pd

from svm_model import RESULTS_DIR, feature_label, load_splits, metrics
from url_features import NUMERIC_NAMES, FeatureSpace, extract  # svm_model adds src/data_prep to the path

# Regexes on the lowercased, normalised URL.
PATTERNS = {
    "Joomla page (index.php?option=com_)": r"index\.php\?option=com_",
    "WordPress path (wp-content, wp-admin, wp-includes)": r"wp-(?:content|admin|includes)",
    "PHP page (.php)": r"\.php",
    "domain only (no path or query)": r"^[^/?]*$",
    "host is an IPv4 address": r"^\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?:[/?]|$)",
    "executable or archive (.exe, .zip, .apk, ...)": r"\.(?:exe|zip|apk|bin|rar|jar|scr)\b",
    "login-type word (login, account, verify, ...)": r"login|signin|account|verif|secure|update|banking|paypal",
    "run of 5 or more digits": r"\d{5,}",
}

# A word that names a brand's login pages, and the brand's own site. URLs with the
# word on another site copy the brand's pages, which is what phishing kits do.
BRANDS = (("webscr", "paypal.com"), ("paypal", "paypal.com"), ("battle.net", "battle.net"))

# Test URLs with doubtful labels, explained after the model's own most confident errors.
EXAMPLES = (
    ("labelled phishing, a PayPal phishing-kit page",
     "mery-fashions.com/r0x/pp2/paypal.com.cgibin.webscr.cmd.login.submit.dispatch.login/"
     "5885d80a13c0db1f8e263663d3faee8d0288a7fd2903afb85a5540fd442543d01"),
    ("labelled benign, imitates a Brazilian bank", "itau.com.br.parceriasdesucesso.com.br/index.html"),
)


def share(part, whole):
    return f"{part / whole:.1%}" if whole else "-"


def by_host(test, fp, fn, n=8):
    lines = ["1. ERRORS BY HOST", ""]
    host_size = test["host"].value_counts()
    for name, part in (("false positives", fp), ("misses", fn)):
        hosts = part["host"].value_counts()
        lines.append(f"{name}: {len(part):,} URLs from {hosts.size:,} hosts; the {n} hosts with the most "
                     f"cover {share(hosts.head(n).sum(), len(part))} of them")
        for host, count in hosts.head(n).items():
            labels = test.loc[test["host"] == host, "orig_type"].value_counts()
            mix = ", ".join(f"{v:,} {k}" for k, v in labels.items())
            lines.append(f"    {host:<40} {count:>5} errors, {host_size[host]:>5} test URLs ({mix})")
        lines.append("")
    top = fp["host"].value_counts().index[0]
    rest = test[test["host"] != top]
    m = metrics(rest["label"], rest["pred"])
    lines.append(f"without {top} ({host_size[top]:,} test URLs): false-positive rate "
                 f"{m['false_positive_rate']:.4f}, precision {m['precision']:.4f}, F1 {m['f1']:.4f}")
    return lines


def by_pattern(train, test):
    lines = ["2. URL PATTERNS (test split, at the chosen threshold)", "",
             f"{'pattern':<52}{'benign':>8}{'flagged':>9}{'malicious':>11}{'missed':>8}{'train % malicious':>19}"]
    rows = [("all test URLs", test, None)]
    rows += [(name, test[test["url"].str.lower().str.contains(rx, regex=True)], rx) for name, rx in PATTERNS.items()]
    for name, part, rx in rows:
        benign, malicious = part[part["label"] == 0], part[part["label"] == 1]
        if rx is None:
            in_train = train["label"].mean()
        else:
            in_train = train.loc[train["url"].str.lower().str.contains(rx, regex=True), "label"].mean()
        lines.append(f"{name:<52}{len(benign):>8,}{share(benign['pred'].sum(), len(benign)):>9}"
                     f"{len(malicious):>11,}{share((malicious['pred'] == 0).sum(), len(malicious)):>8}"
                     f"{in_train:>19.1%}")
    lines.append("")
    lines.append("flagged: share of the benign URLs predicted malicious; missed: share of the malicious "
                 "URLs predicted benign")
    return lines


def doubtful_labels(splits, test):
    lines = ["3. DOUBTFUL LABELS", ""]
    for word, site in BRANDS:
        for name in ("train", "val", "test"):
            df = test if name == "test" else splits[name]
            has = df[df["url"].str.lower().str.contains(word, regex=False)]
            host = has["host"].str.lower().str.strip("'")
            off_site = has[~((host == site) | host.str.endswith("." + site))]
            benign = off_site[off_site["label"] == 0]
            line = (f"'{word}' not on {site}, {name:<5}: {len(off_site):>5,} URLs, {len(benign):>5,} labelled benign "
                    f"({share(len(benign), len(off_site))})")
            if name == "test":
                malicious = off_site[off_site["label"] == 1]
                line += (f"; the SVM flags {share(benign['pred'].sum(), len(benign))} of the benign ones "
                         f"and {share(malicious['pred'].sum(), len(malicious))} of the {len(malicious):,} malicious ones")
            lines.append(line)
        lines.append("")
    any_brand = pd.Series(False, index=test.index)
    for word, site in BRANDS:
        host = test["host"].str.lower().str.strip("'")
        any_brand |= test["url"].str.lower().str.contains(word, regex=False) & ~((host == site) | host.str.endswith("." + site))
    doubted = test[any_brand & (test["label"] == 0)]
    lines.append(f"benign test URLs naming PayPal or battle.net off their sites: {len(doubted):,} "
                 f"({share(len(doubted), (test['label'] == 0).sum())} of benign test URLs)")
    return lines


def explain(examples, test, fs, svm, sigmoid, k=5):
    """Each feature's contribution to the score of a few URLs."""
    lines = ["4. SCORE EXPLANATIONS", "",
             "contribution of a feature = its standardised value in the URL x its SVM weight; "
             "score = sum of contributions + intercept", ""]
    weights, bias = svm.coef_.ravel(), float(svm.intercept_[0])
    urls = [url for _, url in examples]
    Z = fs.transform(urls)
    numeric, tld = extract(urls)
    for r, (why, url) in enumerate(examples):
        raw = list(numeric[r]) + [float(tld[r] == t) for t in fs.tlds]
        contrib = pd.Series(Z[r] * weights, index=range(len(weights)))
        score = contrib.sum() + bias
        prob = 1 / (1 + np.exp(sigmoid.a_ * score + sigmoid.b_))
        row = test[test["url"] == url]
        label = f"labelled {row['orig_type'].iloc[0]}" if len(row) else "not in test"
        lines.append(url)
        lines.append(f"    {why}; {label}; score {score:+.3f}, probability of malicious {prob:.4f}")
        for direction, part in (("towards benign   ", contrib.nsmallest(k)), ("towards malicious", contrib.nlargest(k))):
            items = []
            for j, c in part.items():
                value = f"{raw[j]:.2f}" if j < len(NUMERIC_NAMES) and "ratio" in fs.names[j] else f"{raw[j]:g}"
                items.append(f"{feature_label(fs.names[j])} = {value} ({c:+.3f})")
            lines.append(f"    {direction} " + "; ".join(items))
        lines.append("")
    return lines


def main():
    argparse.ArgumentParser(description="Error analysis of the final SVM on the test split.").parse_args()
    sys.stdout.reconfigure(errors="backslashreplace")
    model_path = RESULTS_DIR / "svm_model.joblib"
    if not model_path.exists():
        raise SystemExit(f"missing {model_path}: run src/parsa/svm_model.py first")
    bundle = joblib.load(model_path)
    if "features" not in bundle:
        raise SystemExit(f"{model_path} is not the 45-feature model: run src/parsa/svm_model.py again")
    fs = FeatureSpace.from_state(bundle["features"])
    calibrated, threshold = bundle["calibrated_svm"], bundle["threshold"]
    svm = calibrated.estimator.estimator  # the LinearSVC inside the FrozenEstimator
    sigmoid = calibrated.calibrated_classifiers_[0].calibrators[0]

    splits = load_splits()
    train, test = splits["train"], splits["test"]
    prob = calibrated.predict_proba(fs.transform(test["url"]))[:, 1]
    test = test.assign(prob_malicious=prob, pred=(prob >= threshold).astype(int))
    fp = test[(test["pred"] == 1) & (test["label"] == 0)].sort_values("prob_malicious", ascending=False)
    fn = test[(test["pred"] == 0) & (test["label"] == 1)].sort_values("prob_malicious")

    m = metrics(test["label"], test["pred"])
    lines = [f"SVM test errors at threshold {threshold}: {len(fp):,} false positives "
             f"(false-positive rate {m['false_positive_rate']:.4f}), {len(fn):,} misses "
             f"(miss rate {1 - m['recall']:.4f}), F1 {m['f1']:.4f}", ""]
    lines += by_host(test, fp, fn) + [""]
    lines += by_pattern(train, test) + [""]
    lines += doubtful_labels(splits, test) + [""]
    examples = [("most confident false positive", fp["url"].iloc[0]),
                ("most confident miss", fn["url"].iloc[0])] + list(EXAMPLES)
    lines += explain(examples, test, fs, svm, sigmoid)

    text = "\n".join(lines)
    (RESULTS_DIR / "error_analysis.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {RESULTS_DIR / 'error_analysis.txt'}")


if __name__ == "__main__":
    main()
