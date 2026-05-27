# Training Data Preparation Validation

## Overview
This document validates the train/val/test split and class weight logic implemented in `src/steps/train_prep.py`.

## Split Strategy

### Why Stratified Split?
- **Problem**: BNPL default is a rare event (class imbalance)
- **Solution**: Use stratified split to maintain class distribution across train/val/test
- **Impact**: Each set has roughly the same default rate as the whole dataset

### Split Proportions
```
Total dataset: 100%
├── Training set: ~70%   (used to train the model)
├── Validation set: ~15% (used for hyperparameter tuning)
└── Test set: ~15%       (held-out evaluation, no model tuning)
```

### Implementation Details
```python
# Step 1: Extract test set (15% of total)
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.15,
    stratify=y,  # ← Keep class distribution
    random_state=42
)
# After: X_temp=85%, X_test=15%

# Step 2: Extract validation from remaining (15% of remaining = ~13% of total)
val_fraction = 0.15 / (1.0 - 0.15) = 0.1765
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=val_fraction,
    stratify=y_temp,  # ← Keep class distribution
    random_state=42
)
# After: X_train~72%, X_val~13%
```

### Why This Order?
1. **Test set first**: Ensures test is never influenced by training process
2. **Then validation**: Validation tuning happens on clean subset
3. **Finally training**: Largest set for model learning

### Data Integrity Check
```
Total rows after split should equal original:
len(X_train) + len(X_val) + len(X_test) == len(X_original)

With stratification, target distribution should be preserved:
y_train.mean() ≈ y_val.mean() ≈ y_test.mean() ≈ y_original.mean()
```

---

## Class Weight Calculation

### Why Class Weights?
BNPL defaults are rare (imbalanced classification):
- If 90% of loans don't default, a naive model that predicts "no default" always gets 90% accuracy
- But this model is useless—it catches zero defaults
- **Solution**: Upweight the minority class during training

### Formula
```
balanced_weight_for_class_i = n_samples / (n_classes × count_of_class_i)

Where:
- n_samples = number of training samples
- n_classes = 2 (default or not)
- count_of_class_i = number of samples in this class
```

### Example
```
Suppose training set has:
- Non-defaults: 700 samples
- Defaults: 300 samples
- Total: 1000 samples

Class weights:
- Weight for non-default = 1000 / (2 × 700) = 0.714
- Weight for default    = 1000 / (2 × 300) = 1.667

Interpretation:
- The model pays 1.667x more attention to defaults than non-defaults
- Balances the imbalance without throwing away data
```

### Impact on Training
```
Standard loss (unweighted):
loss = sum(actual_vs_predicted_error)

Weighted loss:
loss = sum(class_weight[y_i] × error_i)

Result:
- Misclassifying a default costs 1.667x more
- Model learns to prioritize catching defaults
- Precision and Recall both improve
```

---

## Production Considerations

### Why Not Simply Oversample/Undersample?
✓ **Balanced weights** (our approach):
- Keeps all data
- No data loss
- Transparent and reproducible
- Works with most ML frameworks

✗ **Oversampling minorities**:
- Creates duplicate training examples
- Can lead to overfitting
- Requires retraining if data changes

✗ **Undersampling majorities**:
- Discards information
- Reduces model learning capacity

### Validation Strategy
```
Split ensures unbiased evaluation:
- Training metrics can be optimistic (model trained on this data)
- Validation metrics guide hyperparameter tuning
- Test metrics reflect true production performance
```

### Monitoring in Production
```
After deployment, track:
1. Prediction distribution: Do defaults look like training?
2. Calibration: Is model_probability ≈ actual_default_rate?
3. Performance decay: Is precision/recall stable?
4. Data drift: Have borrower profiles changed?
→ Covered in monitoring step (Stage 9)
```

---

## Implementation Code Validation

### `src/steps/train_prep.py` does:
1. ✓ Validates X and y have same length
2. ✓ Checks for binary classification (2 classes)
3. ✓ Stratified split preserves class distribution
4. ✓ Computes balanced class weights
5. ✓ Returns all splits + metadata for downstream steps

### Assertions Made
```python
# Check binary
if y.nunique() != 2:
    raise ValueError("Binary classification only")

# Check alignment
if len(X) != len(y):
    raise ValueError("Misaligned shapes")

# Verify splits sum to 100%
# (implicit: test_size + val_size + train = 1.0)
```

---

## Next Steps (After Environment Setup)

Run the validation script:
```bash
python src/validate_split.py
```

This will:
1. Load the BNPL dataset
2. Execute the split logic
3. Show actual class distributions in each set
4. Display computed class weights
5. Verify splits align with expectations

Expected output:
```
DATASET SUMMARY
Total rows: ~5000
Default rate: ~30%

TRAIN/VAL/TEST SPLIT
Train set: ~3500 rows (30% default rate)
Val set:   ~750 rows (30% default rate)
Test set:  ~750 rows (30% default rate)

CLASS WEIGHTS (in training set)
Class 0 (no default): 0.85x
Class 1 (default):    1.15x

✓ VALIDATION PASSED
```
