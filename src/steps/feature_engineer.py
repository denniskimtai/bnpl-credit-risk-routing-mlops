import pandas as pd
from zenml import step
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from typing import Tuple, List

FEATURE_COLUMNS = [
    "age",
    "monthly_income",
    "credit_score",
    "purchase_amount",
    "bnpl_installments",
    "debt_to_income_ratio",
    "risk_score",
    "app_usage_frequency",
    "employment_type",
    "product_category",
    "customer_segment",
    "location",
]

NUMERIC_FEATURES = [
    "age",
    "monthly_income",
    "credit_score",
    "purchase_amount",
    "bnpl_installments",
    "debt_to_income_ratio",
    "risk_score",
    "app_usage_frequency",
]

CATEGORICAL_FEATURES = [
    "employment_type",
    "product_category",
    "customer_segment",
    "location",
]


def build_preprocessor() -> ColumnTransformer:
    """Build the preprocessing graph without fitting it to data."""
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


@step
def feature_engineer(df: pd.DataFrame, target_col: str = "default_flag") -> Tuple[pd.DataFrame, pd.Series, ColumnTransformer, List[str]]:
    """
    Extract raw model inputs and construct an unfitted preprocessing graph.

    The returned preprocessor must be fitted after the train/validation/test
    split to avoid data leakage from validation or test rows.

    Args:
        df: Raw dataset loaded from the CSV.
        target_col: Name of the target column.

    Returns:
        Tuple containing raw feature DataFrame, target Series, unfitted preprocessor, and input feature names.
    """
    df = df.copy()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is not present in the dataset")

    missing_features = [column for column in FEATURE_COLUMNS if column not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required feature columns: {missing_features}")

    X = df[FEATURE_COLUMNS]
    y = df[target_col]
    preprocessor = build_preprocessor()

    return X, y, preprocessor, FEATURE_COLUMNS
