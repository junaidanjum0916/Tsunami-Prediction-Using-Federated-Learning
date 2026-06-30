# client-hyper.py
# ------------------------------------------------------------
# Tuned Flower client with:
# - Same model family as current paper
# - Class imbalance handling where supported
# - IID / non-IID partitioning
# - Stratified train/test split
# - Operational alert analysis (TP, TN, FP, FN, FPR, FNR, MCC, etc.)
# - Hyperparameter logging
# - Round-wise CSV logging for convergence / scalability analysis
# ------------------------------------------------------------

import argparse
import os
import time
import warnings
import pickle

import flwr as fl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn import metrics
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    confusion_matrix,
    matthews_corrcoef,
    balanced_accuracy_score,
)
from xgboost import XGBClassifier


# ------------------------------------------------------------
# Utility: save one row to CSV
# ------------------------------------------------------------
def save_row_csv(path: str, row: dict):
    df = pd.DataFrame([row])
    file_exists = os.path.exists(path)
    df.to_csv(path, mode="a", header=not file_exists, index=False)


# ------------------------------------------------------------
# Optional feature-distribution plots
# ------------------------------------------------------------
def plot_feature_distributions(df, prefix=""):
    plt.figure(figsize=(6, 4))
    plt.hist(df["risk_score"], bins=20, edgecolor="black")
    plt.title("Risk Score Distribution")
    plt.xlabel("Risk Score")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{prefix}risk_score_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(df["propagation_delay"], bins=20, edgecolor="black")
    plt.title("Propagation Delay Distribution")
    plt.xlabel("Delay (s)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{prefix}propagation_delay_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(df["energy_usage"], bins=20, edgecolor="black")
    plt.title("Energy Usage Distribution")
    plt.xlabel("Energy (Joules)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{prefix}energy_usage_distribution.png", dpi=300)
    plt.close()


# ------------------------------------------------------------
# Data loading, feature engineering, and partitioning
# ------------------------------------------------------------
def load_and_preprocess(
    client_id=0,
    num_clients=5,
    partition_mode="iid",
    plot=False,
    random_state=42,
):
    df = pd.read_csv("earthquake_data.csv")

    # Data cleaning
    df = df.dropna(subset=["sig", "gap", "alert", "depth", "mmi", "tsunami"])
    df = df[df["depth"] > 0].copy()

    # Alert encoding
    alert_map = {"green": 1, "yellow": 2, "orange": 3, "red": 4}
    df["alert_numeric"] = df["alert"].astype(str).str.lower().map(alert_map).fillna(1)

    # Feature engineering: same as your current paper/code
    wp, wv, wE, wF, wH = 0.2, 0.2, 0.2, 0.2, 0.2
    df["risk_score"] = (
        wp * df["sig"]
        + wv * df["gap"]
        + wE * df["alert_numeric"]
        + wF * (1 / df["depth"])
        + wH * df["mmi"]
    )

    np.random.seed(random_state)
    df["distance_m"] = np.random.uniform(1000, 10000, size=len(df))
    df["propagation_delay"] = df["distance_m"] / 1500.0

    Psense, tsense, Ptransmit = 2.0, 1.0, 5.0
    df["ttransmit"] = df["propagation_delay"]
    df["energy_usage"] = Psense * tsense + Ptransmit * df["ttransmit"]

    if plot:
        plot_feature_distributions(df, prefix=f"client{client_id}_")

    # --------------------------------------------------------
    # Partition logic for IID vs non-IID
    # IID:
    #   shuffle and split evenly across clients
    # non-IID:
    #   sort by depth (proxy for region-specific seismic pattern)
    #   then split contiguous chunks so clients get biased subsets
    # --------------------------------------------------------
    if partition_mode == "iid":
        df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        partitions = np.array_split(df, num_clients)
        client_df = partitions[client_id].copy()

    elif partition_mode == "non_iid":
        # You may replace "depth" with latitude/longitude if present in your actual CSV
        df = df.sort_values(by=["depth", "mmi", "sig"]).reset_index(drop=True)
        partitions = np.array_split(df, num_clients)
        client_df = partitions[client_id].copy()

    else:
        raise ValueError("partition_mode must be 'iid' or 'non_iid'")

    # Features / target
    X = client_df[["risk_score", "propagation_delay", "energy_usage"]].values
    y = client_df["tsunami"].astype(int).values

    # Class distribution metadata for reviewer comment on imbalance
    positive_count = int((y == 1).sum())
    negative_count = int((y == 0).sum())

    # If a tiny client partition has only one class, stratify will fail.
    # Use stratify only when both classes exist.
    stratify_y = y if len(np.unique(y)) > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.35,
        random_state=random_state,
        shuffle=True,
        stratify=stratify_y,
    )

    metadata = {
        "num_samples": int(len(client_df)),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_ratio": float(positive_count / len(client_df)) if len(client_df) > 0 else 0.0,
        "avg_delay": float(client_df["propagation_delay"].mean()),
        "avg_energy": float(client_df["energy_usage"].mean()),
    }

    return X_train, X_test, y_train, y_test, metadata


# ------------------------------------------------------------
# Hyperparameter tuning for the same model family as your paper
# Added class imbalance handling where supported.
# Also strengthened MLP tuning slightly to better support DL comment.
# ------------------------------------------------------------
def tune_and_select_model(model_type, X_train, y_train):
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = float(neg / max(pos, 1))

    if model_type == "knn":
        param_grid = {
            "n_neighbors": [3, 5, 7],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        }
        grid = GridSearchCV(
            KNeighborsClassifier(),
            param_grid,
            cv=3,
            scoring="f1_macro",
            n_jobs=-1,
        )

    elif model_type == "svm":
        param_grid = {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"],
            "class_weight": [None, "balanced"],
        }
        grid = GridSearchCV(
            SVC(probability=True),
            param_grid,
            cv=3,
            scoring="f1_macro",
            n_jobs=-1,
        )

    elif model_type == "random_forest":
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "class_weight": [None, "balanced"],
        }
        grid = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid,
            cv=3,
            scoring="f1_macro",
            n_jobs=-1,
        )

    elif model_type == "xgboost":
        param_grid = {
            "n_estimators": [100, 200],
            "max_depth": [3, 6],
            "learning_rate": [0.01, 0.1],
            "subsample": [0.7, 1.0],
            "colsample_bytree": [0.7, 1.0],
            "scale_pos_weight": [1.0, scale_pos_weight],
        }
        grid = GridSearchCV(
            XGBClassifier(
                eval_metric="logloss",
                random_state=42,
            ),
            param_grid,
            cv=3,
            scoring="f1_macro",
            n_jobs=-1,
        )

    elif model_type == "logistic_regression":
        param_grid = {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
            "solver": ["lbfgs"],
            "class_weight": [None, "balanced"],
        }
        grid = GridSearchCV(
            LogisticRegression(max_iter=1000),
            param_grid,
            cv=3,
            scoring="f1_macro",
            n_jobs=-1,
        )

    elif model_type == "gradient_boosting":
        param_grid = {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5],
        }
        grid = GridSearchCV(
            GradientBoostingClassifier(),
            param_grid,
            cv=3,
            scoring="f1_macro",
            n_jobs=-1,
        )

    elif model_type == "naive_bayes":
        model = GaussianNB()
        model.fit(X_train, y_train)
        save_row_csv(
            "best_hyperparameters.csv",
            {
                "model": model_type,
                "best_params": "default",
                "best_cv_score": np.nan,
            },
        )
        return model

    elif model_type == "mlp":
        param_grid = {
            "hidden_layer_sizes": [(50,), (100,), (50, 50), (100, 50)],
            "activation": ["relu", "tanh"],
            "solver": ["adam"],
            "alpha": [0.0001, 0.001],
            "learning_rate_init": [0.001, 0.01],
        }
        grid = GridSearchCV(
            MLPClassifier(max_iter=1000, random_state=42),
            param_grid,
            cv=3,
            scoring="f1_macro",
            n_jobs=-1,
        )

    else:
        raise ValueError("Invalid model_type provided.")

    grid.fit(X_train, y_train)

    print(f"\nBest parameters for {model_type}: {grid.best_params_}\n")

    save_row_csv(
        "best_hyperparameters.csv",
        {
            "model": model_type,
            "best_params": str(grid.best_params_),
            "best_cv_score": grid.best_score_,
        },
    )

    return grid.best_estimator_


# ------------------------------------------------------------
# Operational evaluation:
# accuracy, f1, precision, recall + TP/TN/FP/FN + FPR/FNR +
# specificity + balanced accuracy + MCC + AUC when available.
# This addresses reviewer requests about false alarms / missed alerts.
# ------------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0

    accuracy = metrics.accuracy_score(y_test, y_pred)
    f1 = metrics.f1_score(y_test, y_pred, average="binary", zero_division=0)
    precision = metrics.precision_score(y_test, y_pred, average="binary", zero_division=0)
    recall = metrics.recall_score(y_test, y_pred, average="binary", zero_division=0)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred) if len(np.unique(y_test)) > 1 else 0.0

    auc = np.nan
    if hasattr(model, "predict_proba"):
        try:
            y_prob = model.predict_proba(X_test)[:, 1]
            auc = metrics.roc_auc_score(y_test, y_prob)
        except Exception:
            auc = np.nan

    result = {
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
        "y_pred": y_pred,
    }

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"F1 Score: {f1:.4f}")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"Specificity: {specificity * 100:.2f}%")
    print(f"FPR: {fpr:.4f}, FNR: {fnr:.4f}, MCC: {mcc:.4f}")

    return result

# ------------------------------------------------------------
# Actual vs Predicted plot for reviewer comment
# ------------------------------------------------------------
# ------------------------------------------------------------
# Actual vs Predicted plot for reviewer comment
# ------------------------------------------------------------
def plot_actual_vs_predicted(
    y_test,
    y_pred,
    model_type,
    client_id,
    num_clients,
    partition_mode,
    round_num,
    output_dir="actual_vs_predicted_plots"
):
    os.makedirs(output_dir, exist_ok=True)

    sample_index = np.arange(len(y_test))

    plt.figure(figsize=(10, 4))

    # Scatter-only plot is clearer for binary classification.
    # A small vertical offset avoids complete overlap of actual and predicted points.
    plt.scatter(
        sample_index,
        y_test + 0.03,
        marker="o",
        label="Actual",
        s=45
    )

    plt.scatter(
        sample_index,
        y_pred - 0.03,
        marker="x",
        label="Predicted",
        s=55
    )

    plt.xlabel("Test Sample Index")
    plt.ylabel("Class Label")
    plt.yticks([0, 1], ["Non-tsunami (0)", "Tsunami (1)"])
    plt.ylim(-0.2, 1.2)

    #plt.title(
    #    f"Actual vs Predicted Labels for Tuned FL {model_type.replace('_', ' ').title()} "
    #    f"({partition_mode.upper()}, Client {client_id})"
    #)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filename = (
        f"actual_vs_predicted_{model_type}_"
        f"{partition_mode}_clients{num_clients}_"
        f"client{client_id}_{round_num}.png"
    )

    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path

# ------------------------------------------------------------
# Estimate model size in bytes.
# This is a practical proxy for communication burden per round
# when preserving your current classical-model Flower setup.
# ------------------------------------------------------------
def estimate_model_size_bytes(model):
    try:
        return len(pickle.dumps(model))
    except Exception:
        return 0


# ------------------------------------------------------------
# Main Flower client
# ------------------------------------------------------------
def main(model_type, client_id=0, num_clients=5, partition_mode="iid"):
    X_train, X_test, y_train, y_test, metadata = load_and_preprocess(
        client_id=client_id,
        num_clients=num_clients,
        partition_mode=partition_mode,
        plot=False,
    )

    best_model = tune_and_select_model(model_type, X_train, y_train)

    # ------------------------------------------------------------
    # Generate actual vs predicted graph immediately
    # This does not wait for Flower server evaluation.
    # ------------------------------------------------------------
    if model_type == "naive_bayes" and partition_mode == "iid":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            best_model.fit(X_train, y_train)

        result_for_plot = evaluate_model(best_model, X_test, y_test)

        plot_path = plot_actual_vs_predicted(
            y_test=y_test,
            y_pred=result_for_plot["y_pred"],
            model_type=model_type,
            client_id=client_id,
            num_clients=num_clients,
            partition_mode=partition_mode,
            round_num="standalone",
        )

        print(f"\nActual vs predicted plot saved at: {plot_path}\n")
    # NOTE:
    # We keep the same classical-model Flower style to preserve your paper's model set.
    # get_parameters/set_parameters are kept minimal because many classical models
    # do not support clean FedAvg-style weight exchange in the same way as NN models.
    # This still supports round-wise Flower experiments and logging for reviewer analysis.

    class FederatedClient(fl.client.NumPyClient):
        def __init__(self):
            self.last_fit_time = 0.0
            self.estimated_comm_bytes = estimate_model_size_bytes(best_model) * 2  # send + receive proxy

        def get_parameters(self, config):
            return []

        def set_parameters(self, parameters):
            pass

        def fit(self, parameters, config):
            round_num = config.get("round", -1)

            start = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                best_model.fit(X_train, y_train)
            self.last_fit_time = time.time() - start

            # Log client fit metadata for scalability analysis
            save_row_csv(
                "client_fit_log_tuned.csv",
                {
                    "round": round_num,
                    "model": model_type,
                    "client_id": client_id,
                    "num_clients": num_clients,
                    "partition_mode": partition_mode,
                    "fit_time_sec": self.last_fit_time,
                    "estimated_comm_bytes": self.estimated_comm_bytes,
                    "num_samples": metadata["num_samples"],
                    "positive_count": metadata["positive_count"],
                    "negative_count": metadata["negative_count"],
                    "positive_ratio": metadata["positive_ratio"],
                    "avg_delay": metadata["avg_delay"],
                    "avg_energy": metadata["avg_energy"],
                },
            )

            # Metrics returned here can be aggregated at the server
            fit_metrics = {
                "fit_time_sec": self.last_fit_time,
                "estimated_comm_bytes": self.estimated_comm_bytes,
                "avg_delay": metadata["avg_delay"],
                "avg_energy": metadata["avg_energy"],
            }

            return self.get_parameters(config), len(X_train), fit_metrics

        def evaluate(self, parameters, config):
            round_num = config.get("round", -1)

            result = evaluate_model(best_model, X_test, y_test)

            if model_type == "naive_bayes" and partition_mode == "iid":
                plot_path = plot_actual_vs_predicted(
                y_test=y_test,
                y_pred=result["y_pred"],
                model_type=model_type,
                client_id=client_id,
                num_clients=num_clients,
                partition_mode=partition_mode,
                round_num=round_num,
            )

            # Remove y_pred before CSV logging because arrays should not be stored in the main metric table.
            result.pop("y_pred", None)

            row = {
                "round": round_num,
                "model": model_type,
                "client_id": client_id,
                "num_clients": num_clients,
                "partition_mode": partition_mode,
                "test_size": len(X_test),
                "fit_time_sec": self.last_fit_time,
                "avg_delay": metadata["avg_delay"],
                "avg_energy": metadata["avg_energy"],
                **result,
            }

            save_row_csv("client_eval_log_tuned.csv", row)

            # loss kept as 1 - accuracy to preserve Flower expectations
            loss = 1.0 - result["accuracy"]
            return loss, len(X_test), row

    fl.client.start_numpy_client(
        server_address="localhost:8080",
        client=FederatedClient(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=[
                            "random_forest", "knn", "svm", "xgboost",
                            "logistic_regression", "gradient_boosting",
                            "naive_bayes", "mlp"
                        ])
    parser.add_argument("--client_id", type=int, default=0)
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--partition_mode", type=str, default="iid", choices=["iid", "non_iid"])
    args = parser.parse_args()

    main(
        model_type=args.model,
        client_id=args.client_id,
        num_clients=args.num_clients,
        partition_mode=args.partition_mode,
    )