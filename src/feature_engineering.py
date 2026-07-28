"""
Feature engineering and preprocessing module.

Provides V1 (metadata-only) and V2 (metadata + power trace stats) feature
preparation functions, plus a scikit-learn preprocessing pipeline using
ColumnTransformer with OneHotEncoder and StandardScaler.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    V1_NUMERICAL_FEATURES, V1_CATEGORICAL_FEATURES,
    V2_EXTRA_NUMERICAL_FEATURES, PRIMARY_TARGET, TARGET_PEAK_POWER,
    RANDOM_SEED, TEST_SPLIT_RATIO
)


def get_available_features(df: pd.DataFrame, feature_list: list) -> list:
    """Return only features that exist and have non-zero variance in the DataFrame."""
    available = []
    for f in feature_list:
        if f in df.columns:
            # Check if the column has at least some variation
            if df[f].nunique() > 1 or df[f].isna().all():
                available.append(f)
    return available


def prepare_features_v1(df: pd.DataFrame, target: str = None):
    """
    Prepare V1 feature set (metadata-only features).

    Parameters
    ----------
    df : pd.DataFrame
        The unified dataset.
    target : str, optional
        Target column name. Defaults to PRIMARY_TARGET.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with only metadata features.
    y : pd.Series
        Target vector.
    numerical_cols : list
        List of numerical feature names used.
    categorical_cols : list
        List of categorical feature names used.
    """
    if target is None:
        target = PRIMARY_TARGET

    numerical_cols = get_available_features(df, V1_NUMERICAL_FEATURES)
    categorical_cols = get_available_features(df, V1_CATEGORICAL_FEATURES)

    all_features = numerical_cols + categorical_cols
    X = df[all_features].copy()
    y = df[target].copy()

    # Fill NaN in numerical features with 0 (features not applicable to a category)
    X[numerical_cols] = X[numerical_cols].fillna(0)

    return X, y, numerical_cols, categorical_cols


def prepare_features_v2(df: pd.DataFrame, target: str = None):
    """
    Prepare V2 feature set (metadata + power trace statistics).

    Parameters
    ----------
    df : pd.DataFrame
        The unified dataset (must have been built with extract_trace_stats=True).
    target : str, optional
        Target column name. Defaults to PRIMARY_TARGET.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with metadata + trace stat features.
    y : pd.Series
        Target vector.
    numerical_cols : list
        List of numerical feature names used.
    categorical_cols : list
        List of categorical feature names used.
    """
    if target is None:
        target = PRIMARY_TARGET

    v2_numerical = V1_NUMERICAL_FEATURES + V2_EXTRA_NUMERICAL_FEATURES
    numerical_cols = get_available_features(df, v2_numerical)
    categorical_cols = get_available_features(df, V1_CATEGORICAL_FEATURES)

    all_features = numerical_cols + categorical_cols
    X = df[all_features].copy()
    y = df[target].copy()

    # Fill NaN in numerical features with 0
    X[numerical_cols] = X[numerical_cols].fillna(0)

    return X, y, numerical_cols, categorical_cols


def build_preprocessing_pipeline(numerical_cols: list, categorical_cols: list) -> ColumnTransformer:
    """
    Build a scikit-learn ColumnTransformer that applies:
    - StandardScaler to numerical features
    - OneHotEncoder to categorical features

    Parameters
    ----------
    numerical_cols : list
        Names of numerical feature columns.
    categorical_cols : list
        Names of categorical feature columns.

    Returns
    -------
    ColumnTransformer
        Fitted-ready preprocessing transformer.
    """
    transformers = []

    if numerical_cols:
        transformers.append(
            ("num", StandardScaler(), numerical_cols)
        )

    if categorical_cols:
        transformers.append(
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), categorical_cols)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor


def get_feature_names_from_pipeline(preprocessor: ColumnTransformer, numerical_cols: list, categorical_cols: list) -> list:
    """Get feature names after preprocessing (including one-hot encoded names)."""
    feature_names = list(numerical_cols)  # Scaled numerical features keep names

    if categorical_cols:
        try:
            ohe = preprocessor.named_transformers_["cat"]
            cat_feature_names = ohe.get_feature_names_out(categorical_cols)
            feature_names.extend(cat_feature_names)
        except Exception:
            pass

    return feature_names


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = None,
               stratify_col: pd.Series = None):
    """
    Split data into train and test sets.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target vector.
    test_size : float, optional
        Fraction for test set. Defaults to TEST_SPLIT_RATIO from config.
    stratify_col : pd.Series, optional
        Column to stratify by (e.g., workload_type).

    Returns
    -------
    X_train, X_test, y_train, y_test : tuple
    """
    if test_size is None:
        test_size = TEST_SPLIT_RATIO

    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=RANDOM_SEED,
        stratify=stratify_col
    )
