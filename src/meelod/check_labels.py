import pandas as pd

first = pd.read_csv("data/malicious_phish.csv", usecols=["type"])
second = pd.read_csv("data/urldata.csv", usecols=["label"])

print("malicious_phish.csv")
print(first["type"].value_counts(dropna=False))

print("\nurldata.csv")
print(second["label"].value_counts(dropna=False))

