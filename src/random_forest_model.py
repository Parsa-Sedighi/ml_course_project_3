import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss
)
import joblib
from data_prep.url_features import FeatureSpace

# Get filesystem location
ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
RESULT_DIR = ROOT / "results" / "random_forest"
RESULT_FILE = RESULT_DIR / "random_forest_hyperparameters.csv"
BEST_MODEL_DATA = RESULT_DIR / "random_forest_best.csv"
MODEL_FILE = RESULT_DIR / "random_forest.joblib"
BASE_PARAMS = {
    "n_estimators": 101,
    "max_depth": 5,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "random_state": 42,
    "n_jobs": -1
}
# Best Parameters Found
# BASE_PARAMS = {
#     "n_estimators": 601,
#     "max_depth": 25,
#     "min_samples_split": 4,
#     "min_samples_leaf": 1,
#     "max_features": "sqrt",
#     "random_state": 42,
#     "n_jobs": -1
# }


def load_data():
    # Open the pandas dataframes
    train_df = pd.read_csv(CLEAN_DIR / "train.csv")
    val_df = pd.read_csv(CLEAN_DIR / "val.csv")
    test_df = pd.read_csv(CLEAN_DIR / "test.csv")

    # Separate features and labels
    X_train = train_df["url"]
    y_train = train_df["label"]

    X_val = val_df["url"]
    y_val = val_df["label"]
    
    X_test = test_df["url"]
    y_test = test_df["label"]

    # Fit the feature space
    feature_space = FeatureSpace()
    feature_space.fit(X_train)

    # Extract the features
    X_train_features = feature_space.transform(X_train)
    X_val_features = feature_space.transform(X_val)
    X_test_features = feature_space.transform(X_test)

    return X_train_features, y_train, X_val_features, y_val, X_test_features, y_test


def evaluate_model(model, X_val, y_val):
    # Run predictions on x and y values
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)

    return {
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions, zero_division = 0),
        "recall": recall_score(y_val, predictions, zero_division = 0),
        "f1": f1_score(y_val, predictions, zero_division = 0),
        "log_loss": log_loss(y_val, probabilities, labels = model.classes_)
    }

def run_experiment(
    X_train,
    y_train,
    X_val,
    y_val,
    param_name,
    param_value,
    base_params
):

    # Start with baseline parameters
    params = base_params.copy()

    # Modify the parameter being tested
    params[param_name] = param_value

    # Train model
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)

    # Evaluate model
    scores = evaluate_model(model, X_val, y_val)

    # Record experiment information
    result = {
        "parameter": param_name,
        "value": str(param_value),
        **scores
    }

    # Append results immediately
    result_df = pd.DataFrame([result])

    result_df.to_csv(
        RESULT_FILE,
        mode = "a",
        header = not RESULT_FILE.exists(),
        index = False
    )

    # Print model outcomes
    print(
        f"{param_name}={param_value} | "
        f"Loss: {scores['log_loss']:.4f} | "
        f"F1: {scores['f1']:.4f}"
    )

    return model, scores

def main():
    # Create the file directory if it doesn't exist
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the data for training
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    # Hyperparameter experiments
    experiments = {
        "n_estimators": [201, 401, 601, 801, 1001, 1201],
        "max_depth": [2, 5, 10, 15, 20, 25, 30],
        "min_samples_split": [2, 4, 8, 16],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", 0.5]
    }

    # Set starting values
    best_loss = float("inf")
    best_model = None
    best_scores = None
    best_params = BASE_PARAMS.copy()

    # Test each hyperparameter independently
    for param_name, values in experiments.items():

        # Print what is being done
        print("==================================================")
        print(f"Begining tests on: {param_name}")

        # Test each value in the hyperparameter experiment
        for value in values:

            # Run the experiment
            model, scores = run_experiment(
                X_train,
                y_train,
                X_val,
                y_val,
                param_name,
                value,
                best_params
            )

            # Keep only the best
            if(scores["log_loss"] < best_loss):
                # Save information on best model
                best_params[param_name] = value
                best_model = model
                best_scores = scores
                best_loss = scores["log_loss"]

        # Print current results
        print(f"Current Best Hyperparameters: {best_params}")
        print(
            f"Current Best Model | "
            f"Loss: {best_scores['log_loss']:.4f} | "
            f"F1: {best_scores['f1']:.4f}"
            "\n\n"
        )

    # Save validation scores to output file
    result = {
        "Dataset" : "Validation",
        **best_scores
    }
    result_df = pd.DataFrame([result])
    result_df.to_csv(
        BEST_MODEL_DATA,
        index = False
    )

    # Save the model
    joblib.dump(best_model, MODEL_FILE)

    # Run on test set and report results
    test_scores = evaluate_model(best_model, X_test, y_test)

    # Append test dataset results to output file
    result = {
        "Dataset" : "Test",
        **test_scores
    }
    result_df = pd.DataFrame([result])
    result_df.to_csv(
        BEST_MODEL_DATA,
        mode = "a",
        header = not RESULT_FILE.exists(),
        index = False
    )
    
    # Print Final Results
    print("==================================================")
    print(f"Best Hyperparameters: {best_params}")
    print(
        f"Best Model | "
        f"Loss: {best_scores['log_loss']:.4f} | "
        f"F1: {best_scores['f1']:.4f}"
    )


if __name__ == "__main__":
    main()