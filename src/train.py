"""Model training with hyperparameter tuning on validation set."""

import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .config import MODELS_DIR, RANDOM_STATE
from .preprocess import build_preprocessor, replace_zero_with_nan


def get_model_configs() -> dict:
    """Models and hyperparameter grids for GridSearchCV."""
    preprocessor = build_preprocessor()
    return {
        "logistic_regression": {
            "pipeline": Pipeline(
                [
                    ("preprocess", preprocessor),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
                "clf__solver": ["lbfgs", "liblinear"],
            },
        },
        "random_forest": {
            "pipeline": Pipeline(
                [
                    ("preprocess", build_preprocessor()),
                    (
                        "clf",
                        RandomForestClassifier(
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_split": [2, 5],
            },
        },
        "svm": {
            "pipeline": Pipeline(
                [
                    ("preprocess", build_preprocessor()),
                    (
                        "clf",
                        SVC(
                            probability=True,
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__C": [0.1, 1.0, 10.0],
                "clf__kernel": ["rbf", "linear"],
                "clf__gamma": ["scale", "auto"],
            },
        },
    }


def tune_and_train(
    X_train,
    y_train,
    X_val,
    y_val,
    models_dir: Optional[Path] = None,
) -> dict:
    """
    Hyperparameter tuning via GridSearchCV (5-fold CV on train),
    then refit best model on train+val and save artifacts.
    """
    models_dir = models_dir or MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train = replace_zero_with_nan(X_train)
    X_val = replace_zero_with_nan(X_val)

    results = {}
    configs = get_model_configs()

    for name, cfg in configs.items():
        grid = GridSearchCV(
            cfg["pipeline"],
            cfg["param_grid"],
            cv=5,
            scoring="roc_auc",
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_train)

        val_score = grid.score(X_val, y_val)
        best_params = grid.best_params_
        best_cv_auc = grid.best_score_

        # Refit on combined train + validation for final model
        X_combined = pd.concat([X_train, X_val], ignore_index=True)
        y_combined = pd.concat([y_train, y_val], ignore_index=True)
        final_model = grid.best_estimator_
        final_model.fit(replace_zero_with_nan(X_combined), y_combined)

        model_path = models_dir / f"{name}_best.joblib"
        joblib.dump(final_model, model_path)

        tuning_path = models_dir / f"{name}_tuning.json"
        tuning_path.write_text(
            json.dumps(
                {
                    "model": name,
                    "best_params": best_params,
                    "cv_roc_auc": float(best_cv_auc),
                    "val_roc_auc": float(val_score),
                },
                indent=2,
            )
        )

        results[name] = {
            "estimator": final_model,
            "best_params": best_params,
            "cv_roc_auc": best_cv_auc,
            "val_roc_auc": val_score,
            "path": str(model_path),
        }

    return results
