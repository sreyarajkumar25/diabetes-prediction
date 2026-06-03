"""Plot confusion matrices and ROC curves."""

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, confusion_matrix

from .config import FIGURES_DIR
from .preprocess import replace_zero_with_nan


def plot_confusion_matrix(
    y_true,
    y_pred,
    title: str,
    save_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(models: dict, X_test, y_test, save_path: Path) -> None:
    X_test = replace_zero_with_nan(X_test)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            RocCurveDisplay.from_estimator(
                model, X_test, y_test, name=name.replace("_", " ").title(), ax=ax
            )
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_title("ROC Curves — Test Set")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def generate_all_figures(
    models: dict,
    X_test,
    y_test,
    figures_dir: Optional[Path] = None,
) -> None:
    figures_dir = figures_dir or FIGURES_DIR
    figures_dir.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        y_pred = model.predict(replace_zero_with_nan(X_test))
        plot_confusion_matrix(
            y_test,
            y_pred,
            f"Confusion Matrix — {name.replace('_', ' ').title()}",
            figures_dir / f"confusion_matrix_{name}.png",
        )

    plot_roc_curves(
        models,
        X_test,
        y_test,
        figures_dir / "roc_curves_test.png",
    )
