# Calibration Policy

## Purpose
Credit risk routing needs predicted probabilities that are meaningful, not just scores that rank applicants.

The calibration step wraps the selected model with probability calibration before holdout validation, registry, artifact packaging, and inference.

## Current Approach

```text
1. Train/select the base model on train and validation folds.
2. Split the validation fold internally.
3. Fit isotonic calibration on one half.
4. Select the operating threshold on the other half.
5. Evaluate the calibrated model once on the untouched test set.
```

This avoids fitting calibration and selecting the threshold on the exact same rows.

## Current Limitation
This is still a prototype calibration strategy because the dataset is small and synthetic-looking. A production system should eventually use time-based splits:

```text
historical train period -> model training
later calibration period -> probability calibration
future validation period -> threshold selection
final future holdout -> production gate
```

## Registry Interpretation
The registry should treat calibrated models as the deployable artifact, while preserving the base model name in validation metadata.
