# non-FL.py
# ------------------------------------------------------------
# Centralized baseline with:
# - Same model family as paper
# - Stratified split
# - Class imbalance handling where supported
# - Operational alert analysis
# - Runtime logging
# - CSV export for paper tables
# ------------------------------------------------------------

import os
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, matthews_corrcoef, balanced_accuracy_score, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier


def save_row_csv(path: str, row: dict):
    df = pd.DataFrame([row])
    file_exists = os.path.exists(path)
    df.to_csv(path, mode="a", header=not file_exists, index=False)


# ------------------------------------------------------------
# Load and preprocess data
# ------------------------------------------------------------
df = pd.read_csv("earthquake_data.csv")
df = df.dropna(subset=["sig", "gap", "alert", "depth", "mmi", "tsunami"])
df = df[df["depth"] > 0].copy()

alert_map = {"green": 1, "yellow": 2, "orange": 3, "red": 4}
df["alert_numeric"] = df["alert"].astype(str).str.lower().map(alert_map).fillna(1)

wp, wv, wE, wF, wH = 0.2, 0.2, 0.2, 0.2, 0.2
df["risk_score"] = (
    wp * df["sig"]
    + wv * df["gap"]
    + wE * df["alert_numeric"]
    + wF * (1 / df["depth"])
    + wH * df["mmi"]
)

np.random.seed(42)
df["distance_m"] = np.random.uniform(1000, 10000, size=len(df))
df["propagation_delay"] = df["distance_m"] / 1500.0

Psense, tsense, Ptransmit = 2.0, 1.0, 5.0
df["energy_usage"] = Psense * tsense + Ptransmit * df["propagation_delay"]

X = df[["risk_score", "propagation_delay", "energy_usage"]].values
y = df["tsunami"].astype(int).values

# ------------------------------------------------------------
# Class distribution table for manuscript
# ------------------------------------------------------------
def create_class_distribution_table(y, output_csv="class_distribution_table.csv"):
    total = len(y)

    non_tsunami_count = int((y == 0).sum())
    tsunami_count = int((y == 1).sum())

    class_distribution = pd.DataFrame([
        {
            "Class": "Non-tsunami event",
            "Target Label": 0,
            "Number of Samples": non_tsunami_count,
            "Percentage (%)": round((non_tsunami_count / total) * 100, 2),
        },
        {
            "Class": "Tsunami event",
            "Target Label": 1,
            "Number of Samples": tsunami_count,
            "Percentage (%)": round((tsunami_count / total) * 100, 2),
        },
        {
            "Class": "Total",
            "Target Label": "-",
            "Number of Samples": total,
            "Percentage (%)": 100.00,
        }
    ])

    class_distribution.to_csv(output_csv, index=False)

    print("\nClass Distribution Table for Manuscript:")
    print(class_distribution.to_string(index=False))

    return class_distribution


class_distribution_table = create_class_distribution_table(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.35,
    random_state=42,
    stratify=y,   # important for class imbalance handling
)

train_pos = int((y_train == 1).sum())
train_neg = int((y_train == 0).sum())
scale_pos_weight = float(train_neg / max(train_pos, 1))

# ------------------------------------------------------------
# Same model family as the paper.
# Added imbalance-aware settings where supported.
# MLP remains the DL-style baseline.
# ------------------------------------------------------------
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
    ),
    "XGBoost": XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=scale_pos_weight,
    ),
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "GradientBoosting": GradientBoostingClassifier(),
    "NaiveBayes": GaussianNB(),
    "MLP": MLPClassifier(max_iter=1000, random_state=42),
}


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="binary", zero_division=0)
    precision = precision_score(y_test, y_pred, average="binary", zero_division=0)
    recall = recall_score(y_test, y_pred, average="binary", zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    auc = np.nan
    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
        except Exception:
            auc = np.nan

    return {
        "model": name,
        "accuracy": float(accuracy),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "balanced_accuracy": float(bal_acc),
        "mcc": float(mcc),
        "auc": float(auc) if not np.isnan(auc) else np.nan,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


print("Non-FL Centralized Evaluation:\n")

for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    runtime_sec = time.time() - start

    result = evaluate_model(name, model, X_test, y_test)
    result["runtime_sec"] = runtime_sec

    print(
        f"{name}: "
        f"Accuracy={result['accuracy']:.4f}, "
        f"F1={result['f1']:.4f}, "
        f"Precision={result['precision']:.4f}, "
        f"Recall={result['recall']:.4f}, "
        f"FPR={result['fpr']:.4f}, "
        f"FNR={result['fnr']:.4f}, "
        f"MCC={result['mcc']:.4f}"
    )

    save_row_csv("centralized_results.csv", result)