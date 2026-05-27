# Fairness Policy

## Purpose
The fairness step evaluates group-level decision behavior on the untouched holdout set.

It does not certify the model as fair. It surfaces disparities that need business, legal, and risk review before live rollout.

## Current Dimensions

- `location`
- `employment_type`
- `customer_segment`
- `age_band`

## Reported Metrics

- approval rate
- predicted default rate
- actual default rate
- precision
- recall

For each grouping dimension, the report also records the span between the lowest and highest group values for:

- approval rate
- predicted default rate
- actual default rate

## How To Use It
Treat the fairness report as a release gate input:

```text
large approval-rate disparities
large default-rate disparities
systematically weak recall for a subgroup
```

These should trigger a review of:

- feature definitions
- target construction
- threshold policy
- human-review escalation rules
- whether some features should be excluded or constrained

## Current Limitation
The dataset does not include legally protected attributes directly, so this is only a partial fairness review.
