"""Data and model logic for the intrusion detection dashboard.

Reuses the training functions in main.py so the dashboard rebuilds the exact
same sample, cleaning and train/test split that produced the saved model.
Everything here is cached: the heavy steps run once per session (or once per
machine for the full-dataset profile, which is persisted to disk).
"""

import contextlib
import glob
import io
import os
import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

import main

POSITIVE = "MALICIOUS"
NEGATIVE = "BENIGN"


def clean_label(label):
    """Normalise attack names: the CSVs contain a broken en dash in web attacks."""
    return str(label).replace("�", "-").replace("�", "-").strip()


def day_of(file_name):
    """'Tuesday-WorkingHours.pcap_ISCX.csv' -> 'Tuesday'."""
    return os.path.basename(file_name).split("-")[0]


def short_name(file_name):
    """'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv' -> 'Friday Afternoon DDos'."""
    stem = os.path.basename(file_name).replace(".pcap_ISCX.csv", "")
    parts = [p for p in stem.split("-") if p.lower() != "workinghours"]
    return " ".join(parts)


def csv_files():
    return sorted(glob.glob(os.path.join(main.DATA_FOLDER, "**", "*.csv"), recursive=True))


# --------------------------------------------------------------------------
# Full dataset profile (every row of every file, read in chunks)
# --------------------------------------------------------------------------

@st.cache_data(persist="disk", show_spinner=False)
def full_dataset_profile(file_signature):
    """Scan all CSVs once. Returns per-file summary and per-file label counts.

    file_signature (names + sizes) is only used as the cache key, so the
    profile is recomputed automatically when the data folder changes.
    """
    summaries, label_rows, quality_rows = [], [], []

    for path in csv_files():
        rows, missing, infinite = 0, 0, 0
        labels = {}
        row_hashes = []
        col_missing, col_inf = {}, {}

        for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False):
            chunk.columns = [c.strip() for c in chunk.columns]
            rows += len(chunk)

            for name, count in chunk["Label"].map(clean_label).value_counts().items():
                labels[name] = labels.get(name, 0) + int(count)

            miss = chunk.isna().sum()
            numeric = chunk.select_dtypes(include=np.number)
            inf = np.isinf(numeric).sum()
            missing += int(miss.sum())
            infinite += int(inf.sum())
            for col, n in miss[miss > 0].items():
                col_missing[col] = col_missing.get(col, 0) + int(n)
            for col, n in inf[inf > 0].items():
                col_inf[col] = col_inf.get(col, 0) + int(n)

            row_hashes.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy())

        hashes = np.concatenate(row_hashes)
        duplicates = int(len(hashes) - len(np.unique(hashes)))
        benign = labels.get(NEGATIVE, 0)

        summaries.append({
            "File": os.path.basename(path),
            "Capture": short_name(path),
            "Day": day_of(path),
            "Records": rows,
            "Benign": benign,
            "Malicious": rows - benign,
            "Attack types": len([k for k in labels if k != NEGATIVE]),
            "Missing values": missing,
            "Infinite values": infinite,
            "Duplicate rows": duplicates,
            "Size (MB)": round(os.path.getsize(path) / 1e6, 1),
        })
        for name, count in labels.items():
            label_rows.append({"Capture": short_name(path), "Day": day_of(path),
                               "Label": name, "Count": count})
        for col in set(col_missing) | set(col_inf):
            quality_rows.append({"Capture": short_name(path), "Feature": col,
                                 "Missing": col_missing.get(col, 0),
                                 "Infinite": col_inf.get(col, 0)})

    summary = pd.DataFrame(summaries)
    summary["Malicious %"] = (100 * summary["Malicious"] / summary["Records"]).round(2)
    return summary, pd.DataFrame(label_rows), pd.DataFrame(quality_rows)


def data_signature():
    return tuple((os.path.basename(p), os.path.getsize(p)) for p in csv_files())


# --------------------------------------------------------------------------
# Training sample, exactly as main.py builds it
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def training_data():
    """Rebuild the training sample and split with main.py's own functions.

    Returns a dict with X/y splits, original attack labels and the captured
    console log of the preparation steps.
    """
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        raw = main.load_all_csv_files()
        X, y, labels = main.prepare_data(raw)
        X_train, X_test, y_train, y_test = main.split_data(X, y)

    labels = labels.map(clean_label).str.title().replace({"Benign": NEGATIVE, "Ddos": "DDoS",
                                                          "Dos Slowloris": "DoS Slowloris",
                                                          "Ftp-Patator": "FTP-Patator",
                                                          "Portscan": "PortScan"})
    return {
        "raw_rows": len(raw),
        "X": X, "y": y, "labels": labels,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "log": log.getvalue(),
    }


@st.cache_resource(show_spinner=False)
def saved_model():
    """Load the persisted pipeline produced by main.py."""
    return joblib.load(main.MODEL_PATH)


@st.cache_data(show_spinner=False)
def model_comparison():
    """Retrain the three candidate models with main.train_models (~5 s)."""
    data = training_data()
    log = io.StringIO()
    start = time.perf_counter()
    with contextlib.redirect_stdout(log):
        _, best_name, results = main.train_models(
            data["X_train"], data["X_test"], data["y_train"], data["y_test"])
    return results.reset_index(drop=True), best_name, time.perf_counter() - start, log.getvalue()


# --------------------------------------------------------------------------
# Evaluation of the saved model
# --------------------------------------------------------------------------

def malicious_proba(pipeline, X):
    """X must hold the model's feature columns in training order."""
    classes = list(pipeline.classes_)
    return pipeline.predict_proba(X)[:, classes.index(POSITIVE)]


@st.cache_data(show_spinner=False)
def test_scores():
    """Malicious-class probabilities of the saved model on the held-out test set."""
    data = training_data()
    model = saved_model()
    return malicious_proba(model["pipeline"], data["X_test"][model["feature_columns"]])


def metrics_at(y_true, scores, threshold):
    preds = np.where(scores >= threshold, POSITIVE, NEGATIVE)
    cm = confusion_matrix(y_true, preds, labels=[NEGATIVE, POSITIVE])
    tn, fp, fn, tp = cm.ravel()
    return {
        "Accuracy": accuracy_score(y_true, preds),
        "Precision": precision_score(y_true, preds, pos_label=POSITIVE, zero_division=0),
        "Recall": recall_score(y_true, preds, pos_label=POSITIVE, zero_division=0),
        "F1 Score": f1_score(y_true, preds, pos_label=POSITIVE, zero_division=0),
        "False positive rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "cm": cm, "preds": preds,
    }


def roc_frame(y_true, scores):
    fpr, tpr, thr = roc_curve((y_true == POSITIVE).astype(int), scores)
    return pd.DataFrame({"FPR": fpr, "TPR": tpr, "Threshold": thr}), auc(fpr, tpr)


def pr_frame(y_true, scores):
    precision, recall, _ = precision_recall_curve((y_true == POSITIVE).astype(int), scores)
    return pd.DataFrame({"Recall": recall, "Precision": precision}), auc(recall, precision)


def feature_importance():
    model = saved_model()
    classifier = model["pipeline"].named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        values = np.abs(classifier.coef_).ravel()
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])
    return (pd.DataFrame({"Feature": model["feature_columns"], "Importance": values})
            .sort_values("Importance", ascending=False).reset_index(drop=True))


def predict_frame(df):
    """Predict on any frame holding the model's feature columns.

    Column names are stripped, missing feature columns are added as NaN (the
    pipeline's median imputer fills them) and infinities become NaN, matching
    the cleaning used at training time.
    """
    model = saved_model()
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    features = model["feature_columns"]
    missing = [c for c in features if c not in df.columns]
    X = df.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    scores = malicious_proba(model["pipeline"], X)
    return scores, missing
