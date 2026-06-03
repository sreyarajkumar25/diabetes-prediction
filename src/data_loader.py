"""Load Kaggle Pima Indians Diabetes dataset and create train/val/test splits."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    DATA_PROCESSED,
    DATA_RAW,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)


def load_raw_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load supervised diabetes CSV from Kaggle (Pima Indians Diabetes Database)."""
    path = path or DATA_RAW
    df = pd.read_csv(path)
    expected = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    return df


def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> None:
    output_dir = output_dir or DATA_PROCESSED
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)


def create_train_val_test_splits(
    df: Optional[pd.DataFrame] = None,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split supervised data into train (70%), validation (15%), test (15%).
    Stratified by Outcome to preserve class balance.
    """
    if df is None:
        df = load_raw_dataset()

    train_val, test = train_test_split(
        df,
        test_size=TEST_RATIO,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )
    val_relative = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train, val = train_test_split(
        train_val,
        test_size=val_relative,
        random_state=RANDOM_STATE,
        stratify=train_val[TARGET_COLUMN],
    )

    if save:
        save_splits(train, val, test)

    return train, val, test


def xy_from_frame(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return X, y
