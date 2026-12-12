import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.data_prep.url_features import FeatureSpace
from time import perf_counter


# Load the team's normalized URLs and their labels.
columns = ["url", "label"]
train = pd.read_csv("data/clean/train.csv", usecols=columns, keep_default_na=False)
val = pd.read_csv("data/clean/val.csv", usecols=columns, keep_default_na=False)

# Learn the feature settings from training URLs, then apply them to both sets.
print("Building URL features...")
features = FeatureSpace().fit(train["url"])
X_train = features.transform(train["url"])
X_val = features.transform(val["url"])

# Train a baseline model and predict labels for the validation URLs.
print("Training Logistic Regression...")
model = LogisticRegression(C=1.0, max_iter=1000)
start = perf_counter()
model.fit(X_train, train["label"])
print(f"Training time: {perf_counter() - start:.3f} seconds")
predictions = model.predict(X_val) 

# Label 1 means malicious.
actual = val["label"]
print(f"Validation accuracy:  {accuracy_score(actual, predictions):.4f}")
print(f"Validation precision: {precision_score(actual, predictions):.4f}")
print(f"Validation recall:    {recall_score(actual, predictions):.4f}")
print(f"Validation F1:        {f1_score(actual, predictions):.4f}")

# Column 1 holds the probability that a URL is malicious.
probabilities = model.predict_proba(X_val)[:, 1]

print("\nThreshold  Accuracy  Precision  Recall  F1")
for threshold in [0.50, 0.45, 0.40, 0.35, 0.30, 0.25]:
    predicted = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted)
    recall = recall_score(actual, predicted)
    f1 = f1_score(actual, predicted)

    print(f"{threshold:9.2f}  {accuracy:.4f}    {precision:.4f}  {recall:.4f}  {f1:.4f}")

# Use the threshold selected on validation.
final_threshold = 0.45

test = pd.read_csv("data/clean/test.csv", usecols=["url", "label", "orig_type"], keep_default_na=False)
X_test = features.transform(test["url"])

start = perf_counter()
test_probabilities = model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= final_threshold).astype(int)
print(f"Prediction time for {len(test):,} URLs: {perf_counter() - start:.4f} seconds")
test_actual = test["label"] 

print(f"\nFinal test results ({len(test):,} URLs, threshold {final_threshold})")
print(f"Accuracy:  {accuracy_score(test_actual, test_predictions):.4f}")
print(f"Precision: {precision_score(test_actual, test_predictions):.4f}")
print(f"Recall:    {recall_score(test_actual, test_predictions):.4f}")
print(f"F1:        {f1_score(test_actual, test_predictions):.4f}")

print("\nTest predictions by original URL type")
by_type = pd.crosstab(test["orig_type"], test_predictions)
print(by_type.rename(columns={0: "predicted_benign", 1: "predicted_malicious"}))

weights = pd.Series(model.coef_[0], index=features.names)
print("\nFeatures with the strongest positive weights")
print(weights.nlargest(5))
print("\nFeatures with the strongest negative weights")
print(weights.nsmallest(5))


 
