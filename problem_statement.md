# Problem Statement: BNPL Credit Risk Assessment

## Business Context
Build a system that assesses e-commerce customers' credit worthiness for device financing, determining appropriate loan limits while minimizing default risk and maintaining responsible access to credit. The system must balance preventing losses from defaults against not unfairly denying credit to eligible customers.

## ML Formulation
- **Problem type**: Binary classification
- **Target variable**: `default_flag` (1 = default, 0 = no default)
- **Primary metric**: Precision at required recall level — because approving a default is worse than denying a good customer, but we need to maintain access
- **Guardrail metrics**: 
  - Recall (to ensure we don't deny too many)
  - Approval coverage (percentage of applications approved)
  - Calibration (probabilities reflect true risk)
  - Explainability (for human review)
- **Human-in-the-loop**: Review medium-risk applications and edge cases before final approval

## Data Summary
- Source: `data/Buy_Now_Pay_Later_BNPL_CreditRisk_Dataset.csv`
- Features: age, employment_type, monthly_income, credit_score, purchase_amount, bnpl_installments, repayment_delay_days, missed_payments, debt_to_income_ratio, risk_score, customer_segment, etc.
- Target: default_flag
- Size: [to be determined from full dataset inspection]

## Success Criteria
- Primary: Achieve precision > 0.8 at recall > 0.7 (adjustable based on business thresholds)
- Secondary: Maintain approval coverage > 50%, calibrated probabilities, and human-reviewable explanations