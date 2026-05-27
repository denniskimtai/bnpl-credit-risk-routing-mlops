import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

def validate_split_logic():
    """Validate train/val/test split and class weight logic without ZenML."""
    # Load data from repository root
    data_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv",
    )
    data_path = os.path.abspath(data_path)
    df = pd.read_csv(data_path)
    
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Target variable: default_flag")
    print(f"Target value counts:\n{df['default_flag'].value_counts()}")
    print(f"Default rate: {df['default_flag'].mean():.2%}")
    
    # Extract target
    y = df['default_flag']
    X = pd.DataFrame({'dummy': range(len(df))})  # Dummy features for split validation
    
    print("\n" + "=" * 70)
    print("TRAIN/VAL/TEST SPLIT VALIDATION")
    print("=" * 70)
    
    # First split: extract test set
    test_size = 0.15
    val_size = 0.15
    random_state = 42
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    
    print(f"Test set size: {len(X_test)} ({len(X_test)/len(df):.1%})")
    print(f"Test default rate: {y_test.mean():.2%}")
    print(f"Test class distribution:\n{y_test.value_counts()}")
    
    # Second split: extract validation set
    val_fraction_of_remaining = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction_of_remaining,
        stratify=y_temp, random_state=random_state
    )
    
    print(f"\nValidation set size: {len(X_val)} ({len(X_val)/len(df):.1%})")
    print(f"Validation default rate: {y_val.mean():.2%}")
    print(f"Validation class distribution:\n{y_val.value_counts()}")
    
    print(f"\nTraining set size: {len(X_train)} ({len(X_train)/len(df):.1%})")
    print(f"Training default rate: {y_train.mean():.2%}")
    print(f"Training class distribution:\n{y_train.value_counts()}")
    
    # Validate splits sum to 100%
    total_pct = (len(X_train) + len(X_val) + len(X_test)) / len(df)
    print(f"\nSplit coverage: {total_pct:.1%} (should be 100%)")
    assert abs(total_pct - 1.0) < 0.01, "Splits don't sum to 100%"
    
    print("\n" + "=" * 70)
    print("CLASS WEIGHT CALCULATION (for balanced training)")
    print("=" * 70)
    
    class_counts = y_train.value_counts().to_dict()
    print(f"Class counts in training set: {class_counts}")
    
    # Compute balanced class weights
    classes = np.array(sorted(y_train.unique()))
    class_weight_values = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )
    
    class_weights = {
        str(label): float(weight)
        for label, weight in zip(classes.tolist(), class_weight_values)
    }
    
    print(f"\nBalanced class weights:")
    for label, weight in sorted(class_weights.items()):
        print(f"  Class {label}: {weight:.4f}")
    
    # Explain class weights
    n_samples = len(y_train)
    n_classes = len(y_train.unique())
    print(f"\nExplanation:")
    print(f"  - Balanced weight formula: n_samples / (n_classes * count_per_class)")
    print(f"  - n_samples = {n_samples}, n_classes = {n_classes}")
    for label in sorted(y_train.unique()):
        count = class_counts[label]
        expected_weight = n_samples / (n_classes * count)
        actual_weight = float(class_weights[str(label)])
        print(f"  - Class {label}: {n_samples} / ({n_classes} * {count}) = {expected_weight:.4f} (actual: {actual_weight:.4f})")
    
    print("\nWhy balanced weights?")
    print("  - Minority class (defaults) would be underweighted without balancing")
    print("  - Balanced weights ensure the model learns from rare but important events")
    print("  - Useful for imbalanced binary classification")
    
    print("\n" + "=" * 70)
    print("VALIDATION PASSED")
    print("=" * 70)
    return True

if __name__ == "__main__":
    validate_split_logic()
