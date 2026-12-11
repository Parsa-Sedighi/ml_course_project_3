import pandas as pd

first = pd.read_csv("data/malicious_phish.csv", usecols=["url", "type"])
second = pd.read_csv("data/urldata.csv", usecols=["url", "label"])

# Give both datasets the same column names: url and label.
first = first.rename(columns={"type": "label"})
urls = pd.concat([first, second], ignore_index=True)

# Create the target that Logistic Regression will predict.
label_map = {
    "benign": 0,
    "defacement": 1,
    "phishing": 1,
    "malware": 1,
    "malicious": 1,
}
urls["target"] = urls["label"].map(label_map)

print(urls["target"].value_counts(dropna=False))
print("Total rows:", len(urls)) 

# Trim extra spaces and count rows with a missing or blank URL.
urls["url"] = urls["url"].astype("string").str.strip()
missing = urls["url"].fillna("").eq("")
print("Rows with a missing URL:", missing.sum())

# Check the remaining URLs for repeats and conflicting labels.
valid = urls.loc[~missing]
print("Repeated rows beyond the first copy:", valid["url"].duplicated().sum())

labels_per_url = valid.groupby("url")["target"].nunique()
print("Distinct URLs labeled both 0 and 1:", (labels_per_url == 2).sum())

# Find URLs that have more than one target.
conflicting_urls = labels_per_url[labels_per_url > 1].index

# Remove every copy of those URLs, then keep one row per remaining URL.
clean = valid.loc[~valid["url"].isin(conflicting_urls), ["url", "target"]]
clean = clean.drop_duplicates(subset="url")

clean.to_csv("data/clean_urls.csv", index=False)

print("Clean rows:", len(clean))
print("Duplicates remaining:", clean["url"].duplicated().sum())
print(clean["target"].value_counts())

