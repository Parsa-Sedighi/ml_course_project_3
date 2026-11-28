"""Download the two Kaggle URL datasets and merge them into one labelled table.

Output: data/clean/urls.csv with columns
    url        the raw URL string
    label      0 = benign, 1 = malicious
    source     which dataset the row came from
    orig_type  the dataset's own label (benign/defacement/phishing/malware,
               or benign/malicious), kept to break results down by attack type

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


def report(df):
    print(f"\ncombined: {len(df):,} rows")
    print(df.groupby(["source", "orig_type", "label"]).size().to_string())
    print(f"\nlabel balance: {df['label'].value_counts().sort_index().to_dict()}")

    # Duplicates are reported, not dropped: whether to dedupe (and across
    # which split) is a modelling decision for the training script.
    within = df.duplicated(["source", "url"]).sum()
    per_src = df.drop_duplicates(["source", "url"])
    across = per_src.duplicated("url").sum()
    conflicts = (per_src.groupby("url")["label"].nunique() > 1).sum()
    print(f"\nduplicate URLs within a source: {within:,}")
    print(f"URLs present in both sources:   {across:,}")
    print(f"URLs with conflicting labels:   {conflicts:,}")

    # Share of URLs with an explicit scheme, per source and label. A large gap
    # means a model could learn the dataset's formatting instead of maliciousness.
    has_scheme = df["url"].str.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
    print("\nshare of URLs starting with a scheme (http:// etc.):")
    print(has_scheme.groupby([df["source"], df["label"]]).mean().round(3).to_string())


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
    df["url"] = df["url"].astype(str).str.strip()

    report(df)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    out = CLEAN_DIR / "urls.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
