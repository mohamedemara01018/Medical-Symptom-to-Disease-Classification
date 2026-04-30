"""Evaluation helpers for classification experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(model, x_test, y_test) -> dict[str, float | str]:
    """Return common multi-class classification metrics."""
    y_pred = model.predict(x_test)
    roc_auc_macro_ovr = None
    try:
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(x_test)
            roc_auc_macro_ovr = roc_auc_score(y_test, y_score, multi_class="ovr", average="macro")
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(x_test)
            roc_auc_macro_ovr = roc_auc_score(y_test, y_score, multi_class="ovr", average="macro")
    except ValueError:
        roc_auc_macro_ovr = None

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "roc_auc_macro_ovr": roc_auc_macro_ovr,
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }


def save_confusion_matrix(model, x_test, y_test, labels: list[str], output_path: str | Path) -> None:
    """Save a readable confusion matrix image."""
    y_pred = model.predict(x_test)
    matrix = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(14, 11))
    sns.heatmap(
        pd.DataFrame(matrix, index=labels, columns=labels),
        cmap="Blues",
        annot=False,
        cbar=True,
    )
    plt.title("Confusion Matrix - Best Symptom Disease Classifier")
    plt.xlabel("Predicted Disease")
    plt.ylabel("Actual Disease")
    plt.xticks(rotation=75, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
