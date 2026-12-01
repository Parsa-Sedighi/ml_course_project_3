"""Split data/clean/urls.csv into train / validation / test sets by host.

Every URL from the same host (e.g. all en.wikipedia.org pages) goes to the
same split. 74% of URLs share a host with another URL, so a row-level random
split would let a model recognise sites it saw in training and overstate how
well it generalises.

The split is decided by a hash of the host, so it is deterministic: no seed,
and the same host always lands in the same split for everyone on the team.

Output: data/clean/train.csv, val.csv, test.csv with the columns of urls.csv
plus `host`.

Usage:
    python src/make_splits.py        # run after src/data_prep.py
"""

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"

# Share of hosts in each split, in this order. Row shares come out close to
# these because no single host is large (the biggest is 1.8% of rows).
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


def host_of(urls):
    """Host part of an already-normalised URL (no scheme), without any port."""
    host = urls.str.extract(r"(?s)^([^/?#]*)")[0]
    return host.str.replace(r":\d+$", "", regex=True)


def split_of(host):
    """Map a host to a split using a stable hash (same result on every machine)."""
    bucket = int(hashlib.md5(host.encode("utf-8")).hexdigest(), 16) % 10_000 / 10_000
    edge = 0.0
    for name, share in SPLITS.items():
        edge += share
        if bucket < edge:
            return name
    return name  # floating-point edge case at bucket ~1.0


def main():
    df = pd.read_csv(CLEAN_DIR / "urls.csv", keep_default_na=False)
    df["host"] = host_of(df["url"])
    split_by_host = {h: split_of(h) for h in df["host"].unique()}
    split = df["host"].map(split_by_host).rename("split")

    print(f"{len(df):,} URLs, {len(split_by_host):,} hosts\n")
    summary = pd.DataFrame({
        "rows": split.value_counts(),
        "share": split.value_counts(normalize=True).round(3),
        "malicious_rate": df["label"].groupby(split).mean().round(3),
        "hosts": pd.Series(split_by_host).value_counts(),
    }).loc[list(SPLITS)]
    print(summary.to_string())
    print("\nrows per orig_type:")
    print(pd.crosstab([df["source"], df["orig_type"]], split)[list(SPLITS)].to_string())

    for name in SPLITS:
        out = CLEAN_DIR / f"{name}.csv"
        df[split == name].to_csv(out, index=False)
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
