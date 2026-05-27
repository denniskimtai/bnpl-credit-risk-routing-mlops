# Human Review Policy

## Stage 10 Scope
The current model is a candidate routing baseline. Human review is required before irreversible credit decisions are made from model output.

## Routing Rules

```text
auto_approve
  Log decision and sample cases for quality review.

human_review
  Send to credit reviewer queue.

auto_deny
  Send to strict review or deny queue, depending on business policy.
```

## Reviewer Payload

Reviewers should receive:

- Application id
- Customer profile
- Purchase context
- Predicted default probability
- Decision band
- Top risk factors with reviewer-friendly labels and effect summaries
- Model version
- Policy thresholds

## Reviewer Actions

- Approve
- Deny
- Request more information
- Override model band

## Feedback Loop

Each reviewed case should capture:

- Reviewer decision
- Override reason
- Final credit decision
- Repayment outcome when mature
- Outcome observation date

These records become the next training and monitoring dataset.
