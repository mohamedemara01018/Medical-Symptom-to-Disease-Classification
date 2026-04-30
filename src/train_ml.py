"""Train and compare symptom-to-disease classification models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split

from evaluate import evaluate_classifier, save_confusion_matrix
from features import build_model_pipelines
from utils import MODELS_DIR, REPORTS_DIR, ensure_project_dirs, load_dataset


RANDOM_STATE = 42


def build_param_grids() -> dict[str, dict[str, list]]:
    """Small hyperparameter grids for required GridSearchCV tuning."""
    return {
        "Logistic Regression": {"model__C": [0.5, 1.0, 2.0]},
        "Linear SVM": {"model__C": [0.5, 1.0, 2.0]},
        "Multinomial Naive Bayes": {"model__alpha": [0.5, 1.0]},
        "K-Nearest Neighbors": {"model__n_neighbors": [3, 5, 7]},
        "Decision Tree": {"model__max_depth": [None, 10, 20]},
        "Random Forest": {"model__n_estimators": [150, 300]},
        "AdaBoost": {"model__n_estimators": [100, 150]},
    }


def train_models() -> tuple[str, object, pd.DataFrame]:
    """Train candidate models and persist the best one."""
    ensure_project_dirs()
    df = load_dataset()

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    results: list[dict[str, float | str]] = []
    fitted_models = {}
    param_grids = build_param_grids()

    for model_name, pipeline in build_model_pipelines().items():
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grids.get(model_name, {}),
            scoring="f1_macro",
            cv=3,
            n_jobs=-1,
        )
        search.fit(x_train, y_train)
        best_pipeline = search.best_estimator_
        metrics = evaluate_classifier(best_pipeline, x_test, y_test)
        results.append(
            {
                "model": model_name,
                "cv_f1_macro": search.best_score_,
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "roc_auc_macro_ovr": metrics["roc_auc_macro_ovr"],
                "best_params": search.best_params_,
            }
        )
        fitted_models[model_name] = (best_pipeline, metrics)

    results_df = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    best_name = str(results_df.iloc[0]["model"])
    best_model, best_metrics = fitted_models[best_name]

    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    (REPORTS_DIR / "classification_report.txt").write_text(
        f"Best model: {best_name}\n\n{best_metrics['classification_report']}",
        encoding="utf-8",
    )

    labels = sorted(df["label"].unique())
    save_confusion_matrix(
        best_model,
        x_test,
        y_test,
        labels=labels,
        output_path=REPORTS_DIR / "confusion_matrix.png",
    )

    metadata = {
        "best_model": best_name,
        "rows": int(len(df)),
        "classes": int(df["label"].nunique()),
        "test_size": 0.2,
        "random_state": RANDOM_STATE,
        "labels": labels,
    }
    (MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return best_name, best_model, results_df


if __name__ == "__main__":
    name, _, comparison = train_models()
    print("Training complete.")
    print(f"Best model: {name}")
    print(comparison.to_string(index=False))
