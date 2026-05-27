import pandas as pd
import numpy as np
from zenml import step
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from typing import Tuple, Dict, List, Optional

@step
def train_prep(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor: ColumnTransformer,
    split_strategy: str = "chronological",
    date_series: Optional[pd.Series] = None,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, ColumnTransformer, List[str], Dict[int, int], Dict[str, float]]:
    """
    Prepare train, validation, and test sets for model training.

    Args:
        X: Raw feature DataFrame.
        y: Target series.
        preprocessor: Unfitted preprocessing graph.
        split_strategy: Either "chronological" or "random".
        date_series: Event timestamps aligned to X/y, required for chronological splitting.
        test_size: Fraction of data to reserve for the test set.
        val_size: Fraction of data to reserve for the validation set.
        random_state: Seed for reproducibility.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, fitted_preprocessor,
        feature_names, class_counts, class_weights
    """
    if len(X) != len(y):
        raise ValueError("Feature matrix and target vector must have the same number of rows")

    if y.nunique() != 2:
        raise ValueError("This training preparation step expects binary classification")

    if test_size <= 0 or val_size <= 0 or test_size + val_size >= 1.0:
        raise ValueError("test_size and val_size must be positive and sum to less than 1.0")

    if split_strategy not in {"chronological", "random"}:
        raise ValueError("split_strategy must be either 'chronological' or 'random'")

    if split_strategy == "chronological":
        if date_series is None:
            raise ValueError("date_series is required for chronological splitting")
        if len(date_series) != len(X):
            raise ValueError("date_series must have the same number of rows as X and y")

        split_frame = X.copy()
        split_frame["_target"] = y.values
        split_frame["_event_date"] = pd.to_datetime(date_series, errors="raise").values
        split_frame = split_frame.sort_values(["_event_date"], kind="stable")

        n_rows = len(split_frame)
        train_end = int(n_rows * (1.0 - test_size - val_size))
        val_end = int(n_rows * (1.0 - test_size))

        train_frame = split_frame.iloc[:train_end]
        val_frame = split_frame.iloc[train_end:val_end]
        test_frame = split_frame.iloc[val_end:]

        X_train = train_frame.drop(columns=["_target", "_event_date"])
        y_train = train_frame["_target"]
        X_val = val_frame.drop(columns=["_target", "_event_date"])
        y_val = val_frame["_target"]
        X_test = test_frame.drop(columns=["_target", "_event_date"])
        y_test = test_frame["_target"]
    else:
        # First split off the test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )

        # Then split remaining data into training and validation
        val_fraction_of_remaining = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp,
            y_temp,
            test_size=val_fraction_of_remaining,
            stratify=y_temp,
            random_state=random_state,
        )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_val_df = pd.DataFrame(X_val_processed, columns=feature_names, index=X_val.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    classes = np.array(sorted(y_train.unique()))
    class_counts = y_train.value_counts().sort_index().to_dict()
    class_weights = {
        str(label): float(weight)
        for label, weight in zip(
            classes.tolist(),
            compute_class_weight(class_weight="balanced", classes=classes, y=y_train),
        )
    }

    return (
        X_train_df,
        X_val_df,
        X_test_df,
        y_train,
        y_val,
        y_test,
        preprocessor,
        feature_names,
        class_counts,
        class_weights,
    )
