"""Dataset cleaning and train/test split helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


@dataclass
class PreprocessedData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_columns: list[str]


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values for numeric and categorical columns."""
    cleaned = df.copy()
    numeric_columns = cleaned.select_dtypes(include=["number"]).columns
    categorical_columns = cleaned.select_dtypes(exclude=["number"]).columns

    for column in numeric_columns:
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    for column in categorical_columns:
        mode = cleaned[column].mode(dropna=True)
        cleaned[column] = cleaned[column].fillna(mode.iloc[0] if not mode.empty else "unknown")

    return cleaned


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Encode categorical features and separate the target column."""
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Expected target column '{TARGET_COLUMN}' in dataset")

    features = df.drop(columns=[TARGET_COLUMN])
    target = df[TARGET_COLUMN]
    encoded_features = pd.get_dummies(features, drop_first=False)
    return encoded_features, target


def preprocess_dataset(df: pd.DataFrame) -> PreprocessedData:
    """Clean the dataset, encode features, and split it for training."""
    cleaned = clean_missing_values(df)
    features, target = encode_features(cleaned)
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    return PreprocessedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_columns=list(features.columns),
    )
