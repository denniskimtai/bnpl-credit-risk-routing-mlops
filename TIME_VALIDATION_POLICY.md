# Time-Based Validation Policy

## Purpose
Random splits are useful for early iteration, but production credit-risk systems should be validated on future-style data.

The time-based evaluation script sorts records by `transaction_date` and splits them chronologically:

- earlier records -> training
- later records -> validation
- latest records -> holdout test

## Why This Matters
This better approximates deployment conditions:

- model trains on past behavior
- thresholds are tuned on later behavior
- final evaluation is done on the most future-like slice

It helps expose:

- temporal drift
- unstable thresholds
- features that only look strong under random mixing

## Current Scope
The current implementation exists in two places:

```text
src/time_split_eval.py
src/steps/train_prep.py with split_strategy="chronological"
```

The main training flow now uses chronological splitting by default. The offline script remains useful for focused comparison and debugging.

## Expected Use
If chronological performance drops sharply, the team should treat the random-split results as optimistic and prioritize:

- stronger decision-time features
- threshold policy review
- calibration review
- drift monitoring readiness
