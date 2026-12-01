"""Download the two Kaggle URL datasets and merge them into one labelled table.

Output: data/clean/urls.csv, one row per unique normalised URL, with columns
    url        normalised URL (no scheme, no leading www., no trailing /,
               lowercase host); train on this
    label      0 = benign, 1 = malicious
    source     which dataset the row came from
    orig_type  the dataset's own label (benign/defacement/phishing/malware,
               or benign/malicious), kept to break results down by attack type
    url_raw    the URL exactly as the dataset gave it, for reference only

Usage:
    python src/data_prep.py            # download (cached by kagglehub) and build
    python src/data_prep.py --no-download   # use CSVs already in data/raw/
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"

# kaggle handle -> (file inside the dataset, short source name)
DATASETS = {
    "sid321axn/malicious-urls-dataset": ("malicious_phish.csv", "malicious_urls"),
    "siddharthkumar25/malicious-and-benign-urls": ("urldata.csv", "malicious_benign_urls"),
}

TYPE_TO_LABEL = {"benign": 0, "defacement": 1, "phishing": 1, "malware": 1}


def download_raw():
    """Fetch each dataset with kagglehub and copy its CSV into data/raw/."""
    import kagglehub

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for handle, (fname, _) in DATASETS.items():
        src = Path(kagglehub.dataset_download(handle)) / fname
        dst = RAW_DIR / fname
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        print(f"raw: {dst.relative_to(ROOT)}")


def load_malicious_urls(path):
    """651k URLs, type in {benign, defacement, phishing, malware}."""
    df = pd.read_csv(path)
    unknown = set(df["type"].unique()) - set(TYPE_TO_LABEL)
    if unknown:
        raise ValueError(f"{path.name}: unexpected type values {unknown}")
    return pd.DataFrame({
        "url": df["url"],
        "label": df["type"].map(TYPE_TO_LABEL).astype("int8"),
        "source": "malicious_urls",
        "orig_type": df["type"],
    })


def load_malicious_benign_urls(path):
    """450k URLs with a text label (benign/malicious) and a 0/1 result column."""
    df = pd.read_csv(path)
    from_text = df["label"].map({"benign": 0, "malicious": 1})
    if from_text.isna().any():
        bad = df.loc[from_text.isna(), "label"].unique()
        raise ValueError(f"{path.name}: unexpected label values {bad}")
    disagree = (from_text != df["result"]).sum()
    if disagree:
        raise ValueError(f"{path.name}: label and result disagree on {disagree} rows")
    print(f"{path.name}: label and result agree on all {len(df):,} rows")
    return pd.DataFrame({
        "url": df["url"],
        "label": df["result"].astype("int8"),
        "source": "malicious_benign_urls",
        "orig_type": df["label"],
    })


SCHEME_RE = r"^[a-zA-Z][a-zA-Z0-9+.-]*://"

# Earlier sources win when the same URL appears in both: malicious_urls keeps
# the finer attack type (defacement/phishing/malware) in orig_type.
SOURCE_PRIORITY = ["malicious_urls", "malicious_benign_urls"]


def normalize_urls(urls):
    """Remove formatting that tracks the label or the dataset, not maliciousness.

    In malicious_benign_urls nearly every benign URL is "https://www.<domain>"
    while malicious ones mostly are not, and in malicious_urls benign URLs
    usually have no scheme while malicious ones do. Left in, a model learns
    how each dataset was collected. We strip the scheme, a leading "www.",
    and trailing slashes, and lowercase the host (hosts are case-insensitive).
    """
    s = urls.astype(str).str.strip()
    s = s.str.replace(SCHEME_RE, "", regex=True)
    s = s.str.replace(r"(?i)^www\d*\.", "", regex=True)
    parts = s.str.extract(r"(?s)^([^/?#]*)(.*)$")
    s = parts[0].str.lower() + parts[1]
    return s.str.rstrip("/")


def deduplicate(df):
    """Drop corrupt, empty, conflicting and repeated URLs (compared after normalisation)."""
    n0 = len(df)
    # A few rows hold binary junk (control characters, line breaks), not URLs.
    corrupt = df["url_raw"].str.contains(r"[\x00-\x1f\x7f]", regex=True)
    df = df[~corrupt]
    df = df[df["url"].fillna("") != ""]
    n_empty = n0 - corrupt.sum() - len(df)

    # A URL labelled both benign and malicious is ambiguous: drop every copy.
    conflict = df.groupby("url")["label"].transform("nunique") > 1
    n_conflict_urls = df.loc[conflict, "url"].nunique()
    df = df[~conflict]

    rank = df["source"].map({s: i for i, s in enumerate(SOURCE_PRIORITY)})
    df = df.assign(_rank=rank).sort_values("_rank", kind="stable")
    n_within = df.duplicated(["source", "url"]).sum()
    n_across = df.drop_duplicates(["source", "url"]).duplicated("url").sum()
    df = df.drop_duplicates("url", keep="first").drop(columns="_rank")
    df = df.sort_index().reset_index(drop=True)

    print(f"\ndropped {corrupt.sum():,} corrupt rows (control characters in the URL)")
    print(f"dropped {n_empty:,} rows that were empty after normalisation")
    print(f"dropped {conflict.sum():,} rows for {n_conflict_urls:,} URLs labelled both ways")
    print(f"dropped {n_within:,} repeats within a source")
    print(f"dropped {n_across:,} URLs already present in the other source")
    print(f"kept {len(df):,} of {n0:,} rows")
    return df


def report(df):
    print(f"\nfinal: {len(df):,} unique URLs")
    print(df.groupby(["source", "orig_type", "label"]).size().to_string())
    print(f"\nlabel balance: {df['label'].value_counts().sort_index().to_dict()}")

    # Formatting left after normalisation, per source and label. A large gap
    # between labels means a model could still learn dataset formatting.
    raw, url = df["url_raw"], df["url"]
    checks = {
        "raw: scheme": raw.str.match(SCHEME_RE),
        "raw: https://": raw.str.lower().str.startswith("https://"),
        "clean: query string": url.str.contains(r"\?", regex=True),
        "clean: has a path": url.str.contains("/", regex=False),
    }
    table = pd.DataFrame({k: v.groupby([df["source"], df["label"]]).mean()
                          for k, v in checks.items()}).round(3)
    print("\nshare of URLs with each property (raw = before normalisation):")
    print(table.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-download", action="store_true",
                    help="skip kagglehub and use the CSVs already in data/raw/")
    args = ap.parse_args()

    if not args.no_download:
        download_raw()

    a = load_malicious_urls(RAW_DIR / "malicious_phish.csv")
    b = load_malicious_benign_urls(RAW_DIR / "urldata.csv")
    df = pd.concat([a, b], ignore_index=True)
    print(f"combined: {len(df):,} rows")

    df.insert(0, "url_raw", df["url"].astype(str))
    df["url"] = normalize_urls(df["url_raw"])
    df = deduplicate(df)
    df = df[["url", "label", "source", "orig_type", "url_raw"]]

    report(df)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    out = CLEAN_DIR / "urls.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
