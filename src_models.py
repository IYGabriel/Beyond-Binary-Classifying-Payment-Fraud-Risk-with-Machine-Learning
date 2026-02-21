"""
models.py — Model Training, Evaluation, and Serialisation
Author: Iyanuoluwa Gabriel Olaniran | NCI MSc FinTech | H9PFDS
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, recall_score, precision_score, ConfusionMatrixDisplay
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib
import os
from typing import Tuple, Dict


RANDOM_STATE = 42
FEATURE_COLS = [
    "fraud_value_eur", "fraud_volume",
    "avg_fraud_per_tx",
    "value_growth_rate", "volume_growth_rate",
    "channel_risk_ratio"
]


# ─────────────────────────────────────────────────────────────
def prepare_train_test_split(
    df: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2
) -> Tuple:
    """
    Stratified train-test split preserving class distribution.

    Args:
        df: Feature DataFrame.
        y: Risk label Series.
        test_size: Proportion of data for the test set.

    Returns:
        Tuple (X_train, X_test, y_train, y_test, scaler)
    """
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    type_dummies = [c for c in df.columns if c.startswith("type_")]
    all_features = feature_cols + type_dummies

    X = df[all_features]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size,
        stratify=y, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train[feature_cols])
    X_test_s  = scaler.transform(X_test[feature_cols])

    return X_train, X_test, y_train, y_test, X_train_s, X_test_s, scaler


# ─────────────────────────────────────────────────────────────
def train_logistic_regression(
    X_train_s: np.ndarray,
    y_train: pd.Series
) -> LogisticRegression:
    """
    Train multinomial Logistic Regression with L2 regularisation.

    Softmax probability estimate:
        P(Y=k | x) = exp(w_k.T x + b_k) / Σ exp(w_j.T x + b_j)

    Args:
        X_train_s: Scaled training feature matrix.
        y_train: Training labels.

    Returns:
        Fitted LogisticRegression model.
    """
    lr = LogisticRegression(
        multi_class="multinomial",
        solver="lbfgs",
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
    lr.fit(X_train_s, y_train)
    return lr


# ─────────────────────────────────────────────────────────────
def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 200
) -> RandomForestClassifier:
    """
    Train a Random Forest ensemble classifier.

    Ensemble vote:
        ŷ(x) = mode( h_1(x), h_2(x), ..., h_B(x) )
    where B = n_estimators, each h_b trained on a bootstrap sample.

    Args:
        X_train: Training feature DataFrame.
        y_train: Training labels.
        n_estimators: Number of decision trees in the ensemble.

    Returns:
        Fitted RandomForestClassifier.
    """
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf


# ─────────────────────────────────────────────────────────────
def evaluate_model(
    model,
    X_test,
    y_test: pd.Series,
    model_name: str = "Model",
    save_dir: str = "outputs/figures"
) -> Dict:
    """
    Evaluate a trained classifier and produce confusion matrix plot.

    Args:
        model: Trained sklearn classifier.
        X_test: Test feature matrix.
        y_test: True test labels.
        model_name: Name for the plot title.
        save_dir: Directory to save figures.

    Returns:
        Dictionary with weighted F1, recall, and full report.
    """
    os.makedirs(save_dir, exist_ok=True)
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)
    f1_w   = f1_score(y_test, y_pred, average="weighted")
    rec_w  = recall_score(y_test, y_pred, average="weighted")

    print(f"\n{'='*55}")
    print(f"  {model_name} — Evaluation Report")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, zero_division=0))

    # ── Confusion Matrix Plot ────────────────────────────────
    cm = confusion_matrix(y_test, y_pred, labels=["HIGH", "LOW", "MEDIUM"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=["HIGH", "LOW", "MEDIUM"])
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"{save_dir}/cm_{model_name.lower().replace(' ', '_')}.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    return {"f1_weighted": f1_w, "recall_weighted": rec_w, "report": report}


# ─────────────────────────────────────────────────────────────
def run_fraud_typology_clustering(
    X: pd.DataFrame,
    k: int = 3,
    save_dir: str = "outputs/figures"
) -> Tuple[KMeans, PCA, np.ndarray]:
    """
    Apply KMeans clustering and PCA visualisation for fraud typology discovery.

    Objective:
        min Σ_k Σ_{x ∈ C_k} || x - μ_k ||²

    Args:
        X: Feature matrix (scaled).
        k: Number of clusters (default=3).
        save_dir: Directory to save figures.

    Returns:
        Tuple of (fitted KMeans, fitted PCA, cluster_labels).
    """
    os.makedirs(save_dir, exist_ok=True)
    from sklearn.preprocessing import StandardScaler as SS
    X_s = SS().fit_transform(X)

    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_s)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_s)

    typology_names = {
        0: "High-Volume / Low-Value (Scaled Attempts)",
        1: "High-Value / Low-Volume (Targeted Attacks)",
        2: "Mixed-Profile (Hybrid Behaviour)"
    }
    colours = ["#1a3a5c", "#c8922a", "#c0392b"]
    markers = ["o", "s", "^"]

    fig, ax = plt.subplots(figsize=(9, 6))
    for kid in range(k):
        mask = labels == kid
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=colours[kid],
            label=typology_names.get(kid, f"Cluster {kid}"),
            marker=markers[kid],
            s=90, alpha=0.85,
            edgecolors="white", linewidth=0.6
        )

    ax.set_xlabel("PCA Component 1", fontsize=11)
    ax.set_ylabel("PCA Component 2", fontsize=11)
    ax.set_title("Fraud Typology Clustering (KMeans + PCA)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9)
    plt.tight_layout()
    fig.savefig(f"{save_dir}/fraud_typologies_pca.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\nCluster sizes: { {i: int((labels==i).sum()) for i in range(k)} }")
    print(f"PCA explained variance: {pca.explained_variance_ratio_.round(3)}")

    return km, pca, labels


# ─────────────────────────────────────────────────────────────
def save_model(model, path: str) -> None:
    """Serialise a trained model to disk using joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: str):
    """Load a serialised model from disk."""
    return joblib.load(path)


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("models.py — import this module into your notebooks or pipeline script.")
