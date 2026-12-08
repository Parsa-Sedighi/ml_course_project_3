"""Evasion stress test for the trained CNN-LSTM (typosquatting and domain spoofing).

The proposal claims the CNN-LSTM adapts to evasion tactics such as
typosquatting and domain spoofing. The datasets have no such labels, so this
script builds synthetic variants of real test-split URLs and measures how the
model reacts. Everything is seeded and uses the test split only (the model was
tuned on validation).

Experiment A, "look-alikes of benign sites": take benign test URLs the model
already calls benign, make a look-alike, and report how many are now flagged
malicious. Higher is better. The originals score 0% by construction.
    typo        one edit in the domain name (swap, drop, repeat or neighbouring key)
    homoglyph   look-alike characters in the domain (o->0, l->1, i->1, e->3, s->5)
    spoof       a well-known brand put in front of the real host
                (secure.paypal.com.<host>/...), the usual domain-spoofing pattern

Experiment B, "evasion of detected malicious sites": take malicious test URLs the
model already detects and disguise them, then report how many are still detected
(retention). Higher is better.
    typo, homoglyph   as above
    benign padding    a harmless-looking path appended (/wiki/Main_Page)
    brand prefix      a trusted brand put in front of the host (www.google.com.<host>/...)

A synthetic typo of a benign site is not guaranteed to be malicious in the
real world, so treat experiment A as a sensitivity test, not as accuracy.

Usage:
    python src/evasion_benchmark.py                        # results/cnn_lstm
    python src/evasion_benchmark.py results/cnn_lstm_both  # another model folder
"""

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cnn_lstm_model import ROOT, Splits, load_checkpoint, pick_device, predict_proba
from url_features import _EXTRACT

N_PER_TEST = 3000
SEED = 2024
BRANDS = ["paypal", "apple", "microsoft", "amazon", "google", "netflix", "chase", "facebook"]
SPOOF_WORDS = ["secure", "login", "account", "verify"]
HOMOGLYPHS = {"o": "0", "l": "1", "i": "1", "e": "3", "s": "5"}
KEYBOARD = {"a": "s", "e": "r", "i": "o", "o": "p", "n": "m", "t": "y", "l": "k", "s": "d", "r": "t", "c": "v"}


def split_host(url):
    m = re.match(r"(?s)^([^/?#]*)(.*)$", url)
    return m.group(1), m.group(2)


def rebuild(url, change_domain):
    """Apply change_domain to the registered-domain label; None if not applicable."""
    host, rest = split_host(url)
    if ":" in host or "@" in host:
        return None
    ext = _EXTRACT(host)
    if not ext.domain or not ext.suffix:  # skip raw IPs and bare hostnames
        return None
    new = change_domain(ext.domain)
    if new is None or new == ext.domain:
        return None
    return ".".join(p for p in (ext.subdomain, new, ext.suffix) if p) + rest


def typo(rng):
    def f(domain):
        if len(domain) < 4:
            return None
        i = rng.randrange(1, len(domain) - 1)
        kind = rng.choice(["swap", "drop", "repeat", "key"])
        if kind == "swap":
            return domain[:i] + domain[i + 1] + domain[i] + domain[i + 2:]
        if kind == "drop":
            return domain[:i] + domain[i + 1:]
        if kind == "repeat":
            return domain[:i] + domain[i] + domain[i:]
        return domain[:i] + KEYBOARD.get(domain[i], domain[i]) + domain[i + 1:]
    return f


def homoglyph(domain):
    out = "".join(HOMOGLYPHS.get(c, c) for c in domain)
    return out if out != domain else None


def make_variants(urls, kind, rng):
    """Return (kept original index, new url) pairs for one transformation."""
    out = []
    for i, url in enumerate(urls):
        if kind == "typo":
            new = rebuild(url, typo(rng))
        elif kind == "homoglyph":
            new = rebuild(url, homoglyph)
        elif kind == "spoof":
            host, rest = split_host(url)
            new = f"{rng.choice(SPOOF_WORDS)}.{rng.choice(BRANDS)}.com.{host}{rest}"
        elif kind == "brand_prefix":
            host, rest = split_host(url)
            new = f"www.{rng.choice(BRANDS)}.com.{host}{rest}"
        elif kind == "benign_padding":
            new = url.rstrip("/") + "/wiki/Main_Page"
        if new:
            out.append((i, new))
    return out


def run_model(model, cfg, space, urls, device):
    """Probabilities for arbitrary URLs using the model's own input pipeline."""
    chars = feats = None
    if cfg["input"] in ("char", "both"):
        from cnn_lstm_model import encode
        chars = encode(urls, cfg["max_len"])
    if cfg["input"] in ("features", "both"):
        feats = space.transform(pd.Series(list(urls)))
    return predict_proba(model, [chars, feats], device, cfg["batch_size"])


def main():
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "cnn_lstm"
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    device = pick_device("auto")
    model, cfg, thr, space = load_checkpoint(model_dir / "model.pt", device)
    test = Splits().df["test"]
    prob = run_model(model, cfg, space, test["url"].tolist(), device)
    test = test.assign(prob=prob, pred=(prob >= thr).astype(int))
    print(f"model {model_dir.name} ({cfg['input']}), threshold {thr}")

    pools = {
        "A": ("benign sites the model calls benign", test[(test["label"] == 0) & (test["pred"] == 0)],
              ["typo", "homoglyph", "spoof"]),
        "B": ("malicious sites the model detects", test[(test["label"] == 1) & (test["pred"] == 1)],
              ["typo", "homoglyph", "benign_padding", "brand_prefix"]),
    }
    results, examples = {}, []
    for exp, (desc, pool, kinds) in pools.items():
        for kind in kinds:
            rng = random.Random(f"{SEED}-{exp}-{kind}")
            shuffled = pool.sample(frac=1, random_state=SEED)
            pairs = make_variants(shuffled["url"].tolist(), kind, rng)[:N_PER_TEST]
            orig = shuffled.iloc[[i for i, _ in pairs]]
            new_urls = [u for _, u in pairs]
            new_prob = run_model(model, cfg, space, new_urls, device)
            flagged = float((new_prob >= thr).mean())
            mean_shift = float((new_prob - orig["prob"].to_numpy()).mean())
            key = f"{exp}/{kind}"
            results[key] = {"description": desc, "n": len(pairs),
                            ("flagged_malicious" if exp == "A" else "still_detected"): flagged,
                            "mean_prob_change": mean_shift}
            print(f"{key:20s} n={len(pairs):5d}  {'flagged' if exp == 'A' else 'still detected'}: "
                  f"{flagged:.1%}  mean prob change {mean_shift:+.3f}")
            for j in range(min(4, len(pairs))):
                examples.append({"experiment": key, "original": orig["url"].iloc[j], "variant": new_urls[j],
                                 "prob_before": float(orig["prob"].iloc[j]), "prob_after": float(new_prob[j])})

    (model_dir / "evasion.json").write_text(json.dumps(
        {"model_dir": model_dir.name, "input": cfg["input"], "threshold": thr, "seed": SEED,
         "n_per_test": N_PER_TEST, "results": results}, indent=2))
    pd.DataFrame(examples).to_csv(model_dir / "evasion_examples.csv", index=False)
    print(f"wrote {model_dir.relative_to(ROOT)}/evasion.json and evasion_examples.csv")


if __name__ == "__main__":
    main()
