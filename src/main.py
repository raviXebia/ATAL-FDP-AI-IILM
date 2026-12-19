import glob
import os
import warnings
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
)

warnings.filterwarnings("ignore")


DATA_FOLDER = "data"
MODEL_FOLDER = "models"
CHART_FOLDER = "visualizations"
TEST_SIZE = 0.20
RANDOM_STATE = 42

MODEL_PATH = os.path.join(MODEL_FOLDER, "intrusion_pipeline.joblib")
METRICS_PATH = os.path.join(MODEL_FOLDER, "model_comparison.csv")

os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(CHART_FOLDER, exist_ok=True)

def find_label_column(columns):
    """Find the original attack label column in this dataset"""
    accepted = {"label", "attack type", "attack_type", "class"}
    for col in columns:
        if col.strip().lower() in accepted:
            return col
    return None

def read_one_csv(file_path):
  try:
    # Read a larger initial slice (50,000 rows) to capture both classes reliably
    df = pd.read_csv(file_path, nrows=50000)
    # Strip whitespace from column names immediately upon loading
    df.columns = [col.strip() for col in df.columns]
    if len(df) > 5000:
        df = df.sample(n=5000, random_state=42).reset_index(drop=True)
    return df
  except Exception as e:
    print(f"Error reading {file_path}: {e}")
    return None


def load_all_csv_files():
    csv_files = glob.glob(
        os.path.join(DATA_FOLDER, "**", "*.csv"),
        recursive=True,
    )

    print("\nSTEP 1: READING AND COMBINING CSV FILES")
    print("Files found:", len(csv_files))

    dataframes = []

    for file_path in csv_files:
        print("Reading:", file_path)
        current_df = read_one_csv(file_path)
        current_df.columns = [str(col).strip() for col in current_df.columns]

        label_column = find_label_column(current_df.columns)
        if label_column is None:
            print("Skipped: no Label or Attack Type column.")
            continue

        dataframes.append(current_df)

    # Columns are aligned by name. Files with different columns are supported.
    combined_data = pd.concat(dataframes, ignore_index=True, sort=False)

    print("Combined dataset shape:", combined_data.shape)
    return combined_data


def prepare_data(data):
    print("\nSTEP 2: DATA CLEANING AND PREPARATION")

    data = data.copy()
    data["label"] = data["Label"].astype(str).str.strip().str.lower()

    # Remove rows with an empty/missing target.
    invalid_labels = data["label"].str.lower().isin(
        ["", "nan", "none", "null"]
    )
    print("Rows with missing labels:", int(invalid_labels.sum()))
    data = data.loc[~invalid_labels].copy()

    # Preserve original attack names and create a separate binary target.
    data["Target"] = np.where(
        data["label"].str.upper() == "BENIGN",
        "BENIGN",
        "MALICIOUS",
    )

    duplicate_count = int(data.duplicated().sum())
    print("Exact duplicate rows:", duplicate_count)
    if duplicate_count:
        data = data.drop_duplicates().copy()

    # Convert infinity values to missing values.
    data = data.replace([np.inf, -np.inf], np.nan)

    # Exclude identifiers and target columns from model features.
    excluded_columns = {"label", "Target"}
    identifier_names = [
        "flow id", "source ip", "destination ip",
        "src ip", "dst ip", "timestamp",
    ]

    for column in data.columns:
        normalised = re.sub(r"[_-]+", " ", str(column).lower()).strip()
        if normalised.startswith("unnamed"):
            excluded_columns.add(column)
        if any(name in normalised for name in identifier_names):
            excluded_columns.add(column)

    candidate_features = data.drop(
        columns=list(excluded_columns),
        errors="ignore",
    ).copy()

    # Convert numeric-looking columns. Non-numeric columns are not used.
    numeric_features = []
    for column in candidate_features.columns:
        converted = pd.to_numeric(candidate_features[column], errors="coerce")
        if converted.notna().any():
            candidate_features[column] = converted
            numeric_features.append(column)

    X = candidate_features[numeric_features].copy()

    # Remove completely empty and constant features.
    usable_columns = []
    for column in X.columns:
        if X[column].notna().any() and X[column].nunique(dropna=True) > 1:
            usable_columns.append(column)

    X = X[usable_columns].copy()

    if X.empty:
        raise ValueError("No usable numeric network traffic features were found.")

    # Remove rows where every selected feature is missing.
    valid_rows = ~X.isna().all(axis=1)
    print("Rows with no usable feature values:", int((~valid_rows).sum()))
    X = X.loc[valid_rows].copy()

    y = data.loc[X.index, "Target"].copy()
    original_labels = data.loc[X.index, "label"].copy()

    if y.nunique() != 2:
        raise ValueError("Both BENIGN and MALICIOUS records are required.")

    print("Records after cleaning:", len(X))
    print("Numeric features selected:", len(X.columns))
    print("\nSelected features:")
    for feature in X.columns:
        print(" -", feature)

    print("\nOriginal attack type counts:")
    print(original_labels.value_counts())

    print("\nBinary target counts:")
    print(y.value_counts())

    return X, y, original_labels


def split_data(X, y):
    print("\nSTEP 4: TRAIN / TEST SPLIT")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("\nTraining class proportions:")
    print(y_train.value_counts(normalize=True).round(3))
    print("\nTesting class proportions:")
    print(y_test.value_counts(normalize=True).round(3))

    return X_train, X_test, y_train, y_test


def train_models(X_train, X_test, y_train, y_test):
  print("\nSTEP 5: MODEL TRAINING")

  models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=1000,
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    ),
  }

  trained_models = []
  results = []

  for model_name, classifier in models.items():
    print("\nTraining",model_name)

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, pos_label="MALICIOUS", zero_division=0)
    recall = recall_score(y_test, predictions, pos_label="MALICIOUS", zero_division=0)
    f1 = f1_score(y_test, predictions, pos_label="MALICIOUS", zero_division=0)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    results.append(
        {
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
        }
    )
    trained_models.append({
        "name": model_name,
        "pipeline": pipeline,
        "predictions": predictions,
        "f1": f1
    })

  results_df = pd.DataFrame(results).sort_values(
      by="F1 Score",
      ascending=False,
  )

  print("Model Comparison")
  print(results_df.to_string(index=False))

  # Choose the model with best malicious F1 Score
  best = max(trained_models, key=lambda x: x["f1"])
  print("Selected model:",best["name"])

  print("Classification report")
  print(classification_report(y_test, best["predictions"], zero_division=0))

  return best["pipeline"], best["name"], results_df 


def save_and_load_model(best_pipeline, model_name, X_test):
    print("\nSTEP 6: SAVE AND LOAD MODEL")

    # Save the complete pipeline, including imputer and scaler.
    model_information = {
        "pipeline": best_pipeline,
        "model_name": model_name,
        "feature_columns": list(X_test.columns),
        "target_classes": ["BENIGN", "MALICIOUS"],
    }

    joblib.dump(model_information, MODEL_PATH)
    print("Saved model to:", MODEL_PATH)

    loaded_information = joblib.load(MODEL_PATH)
    loaded_pipeline = loaded_information["pipeline"]
    print("Loaded model:", loaded_information["model_name"])

    # Demonstrate predictions using the reloaded model.
    sample_records = X_test.head(5)
    sample_predictions = loaded_pipeline.predict(sample_records)

    print("\nSample predictions from loaded model:")
    for row_number, prediction in enumerate(sample_predictions, start=1):
        print(f"Record {row_number}: {prediction}")

    return loaded_pipeline



if __name__ == "__main__":
    # Guard lets the dashboard import these functions without retraining.
    raw_data = load_all_csv_files()
    X, y, original_labels = prepare_data(raw_data)
    X_train, X_test, y_train, y_test = split_data(X, y)
    best_pipeline, best_model_name, results_df = train_models(X_train, X_test, y_train, y_test)
    save_and_load_model(best_pipeline, best_model_name, X_test)
