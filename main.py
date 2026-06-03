"""
Diabetes Prediction — Supervised ML Pipeline
Dataset: Kaggle Pima Indians Diabetes Database (uciml/pima-indians-diabetes-database)
https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
"""

from src.config import DATA_PROCESSED, FIGURES_DIR, METRICS_DIR, MODELS_DIR
from src.data_loader import create_train_val_test_splits, load_raw_dataset, xy_from_frame
from src.evaluate import evaluate_models
from src.train import tune_and_train
from src.visualize import generate_all_figures


def main() -> None:
    print("=" * 60)
    print("Diabetes Prediction — Supervised Learning Pipeline")
    print("=" * 60)

    # 1. Load supervised dataset
    print("\n[1/5] Loading dataset from Kaggle (Pima Indians Diabetes)...")
    df = load_raw_dataset()
    print(f"      Samples: {len(df)}, Features: {df.shape[1] - 1}, Target: Outcome (0/1)")

    # 2. Train / Validation / Test splits
    print("\n[2/5] Creating train (70%), validation (15%), test (15%) splits...")
    train_df, val_df, test_df = create_train_val_test_splits(df)
    print(f"      Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print(f"      Saved to: {DATA_PROCESSED}")

    X_train, y_train = xy_from_frame(train_df)
    X_val, y_val = xy_from_frame(val_df)
    X_test, y_test = xy_from_frame(test_df)

    # 3. Hyperparameter tuning + training
    print("\n[3/5] Training models with GridSearchCV hyperparameter tuning...")
    train_results = tune_and_train(X_train, y_train, X_val, y_val)
    for name, res in train_results.items():
        print(f"      {name}: CV AUC={res['cv_roc_auc']:.4f}, Val AUC={res['val_roc_auc']:.4f}")

    models = {name: res["estimator"] for name, res in train_results.items()}

    # 4. Test evaluation + matrices
    print("\n[4/5] Evaluating on test set (confusion matrices + metrics)...")
    evaluate_models(models, X_test, y_test)
    print(f"      Metrics saved to: {METRICS_DIR}")

    # 5. Figures
    print("\n[5/5] Generating plots...")
    generate_all_figures(models, X_test, y_test)
    print(f"      Figures saved to: {FIGURES_DIR}")
    print(f"      Models saved to: {MODELS_DIR}")

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
