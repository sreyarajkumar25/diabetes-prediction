"""Evaluation metrics and confusion matrices on test set."""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import METRICS_DIR
from .preprocess import replace_zero_with_nan


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics


def save_confusion_matrix(cm: np.ndarray, path: Path, labels=None) -> None:
    labels = labels or [0, 1]
    df = pd.DataFrame(
        cm,
        index=[f"True_{l}" for l in labels],
        columns=[f"Pred_{l}" for l in labels],
    )
    df.to_csv(path)
    np.save(path.with_suffix(".npy"), cm)


def evaluate_models(
    models: dict,
    X_test,
    y_test,
    metrics_dir: Optional[Path] = None,
) -> dict:
    """Evaluate all trained models; save confusion matrices and metric tables."""
    metrics_dir = metrics_dir or METRICS_DIR
    metrics_dir.mkdir(parents=True, exist_ok=True)

    X_test = replace_zero_with_nan(X_test)
    all_results = {}
    summary_rows = []

    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_proba = None
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]

        cm = confusion_matrix(y_test, y_pred)
        save_confusion_matrix(
            cm,
            metrics_dir / f"confusion_matrix_{name}.csv",
        )

        metrics = compute_metrics(y_test, y_pred, y_proba)
        report = classification_report(y_test, y_pred, output_dict=True)

        result_path = metrics_dir / f"metrics_{name}.json"
        result_path.write_text(
            json.dumps(
                {"metrics": metrics, "classification_report": report},
                indent=2,
            )
        )

        all_results[name] = {
            "metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }
        summary_rows.append({"model": name, **metrics})

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(metrics_dir / "test_metrics_summary.csv", index=False)

    # Comparison matrix: models x metrics
    comparison = summary_df.set_index("model")
    comparison.to_csv(metrics_dir / "model_comparison_matrix.csv")

    return all_results
