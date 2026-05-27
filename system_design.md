# System Design: BNPL Credit Risk Routing System

## Requirements

### Functional
- Score BNPL applications for device financing using decision-time features.
- Return predicted default probability, decision band, and reviewer-friendly risk factors.
- Route applications into `auto_approve`, `human_review`, or `auto_deny`.
- Package model artifacts with registry, deployment, fairness, monitoring, and review metadata.
- Track outcomes and reviewer overrides for retraining and monitoring.

### Non-Functional

| Requirement | Target |
|------------|--------|
| Scale | Start at 10 requests/second peak, design to grow to 100 requests/second |
| Latency | P50 under 150 ms, P99 under 500 ms for online scoring |
| Availability | 99.9% for inference API |
| Consistency | Eventual consistency is acceptable for review queues and monitoring logs |
| Durability | No loss of review decisions, overrides, or repayment outcomes |
| Prediction freshness | Real-time scoring on request |
| Model update frequency | Manual or scheduled promotion after offline validation |
| Feature freshness | Request-time features plus precomputed risk inputs available before decision |

## Assumptions
- The repo currently contains a local prototype, not a live integrated business system.
- Capacity estimates below are planning assumptions, not observed production traffic.
- The main evaluation mode is chronological splitting by `transaction_date`.
- The current promoted artifact is a candidate routing baseline, not an automated approval model.

## Estimation

| Metric | Calculation | Result |
|--------|------------|--------|
| Peak QPS | 300,000 applications/day * 3x peak factor / 86,400 | about 10 QPS |
| Planned growth QPS | 10 QPS * 10 | 100 QPS |
| Prediction payload | 2 KB request + 3 KB response | about 5 KB/request |
| Peak bandwidth | 10 QPS * 5 KB | about 50 KB/s |
| Growth bandwidth | 100 QPS * 5 KB | about 500 KB/s |
| Decision log storage | 300,000/day * 5 KB * 365 | about 548 GB/year |
| Review event storage | 200,000/day * 3 KB * 365 | about 204 GB/year |

These numbers suggest a single-region service with a small API fleet, a transactional store for decisions and reviews, and object storage for model artifacts is enough for the first production version.

## High-Level Architecture

```text
[Merchant/App Client]
        |
        v
[API Gateway / Auth]
        |
        v
[BNPL Routing API]
        |
        +--> [Feature Validation + Preprocessor]
        |
        +--> [Model Package Loader]
        |         |
        |         +--> [Model Artifacts]
        |         +--> [Registry Metadata]
        |
        +--> [Scoring + Calibration + SHAP Explanations]
        |
        +--> [Decision Policy Router]
        |         |
        |         +--> auto_approve
        |         +--> human_review
        |         +--> auto_deny
        |
        +--> [Decision Log Store]
        +--> [Review Queue Store]
        +--> [Monitoring Event Stream / Table]

[Offline Training Pipeline]
        |
        +--> [Raw Dataset / Feature Inputs]
        +--> [Chronological Split]
        +--> [Training + Calibration + Fairness]
        +--> [Artifact Packaging]
        +--> [Registry / Promotion Status]

[Monitoring + Analytics Jobs]
        |
        +--> [Drift Metrics]
        +--> [Band Default Rates]
        +--> [Override Analysis]
        +--> [Retraining Trigger Checks]
```

### Component Descriptions
- `BNPL Routing API`: serves online predictions and routing responses. If it fails, applications fall back to manual review.
- `Model Package Loader`: loads the currently selected artifact package. If it fails, the API should refuse automated routing and degrade to review-only.
- `Decision Policy Router`: maps calibrated probability to `auto_approve`, `human_review`, or `auto_deny`. If policy metadata is missing, default to `human_review`.
- `Decision Log Store`: immutable record of predictions and policy outputs. If unavailable, the system should not silently score and discard events.
- `Review Queue Store`: source of truth for reviewer workflow and overrides. If down, route all cases to a hold state rather than auto-decide.
- `Offline Training Pipeline`: retrains and evaluates models on chronological splits. If it fails, current production candidate remains active.
- `Monitoring Jobs`: compute drift and outcome-based metrics. If delayed, alerting degrades but routing can continue with caution.

## API Contracts

### `POST /predict`
Input:
- application features available at decision time

Output:
- `probability_default`
- `decision_band`
- `can_auto_decide`
- `deployment_mode`
- `registry_id`
- `model_name`
- `top_risk_factors`

### Review Queue API
Input:
- scored application
- reviewer metadata

Output:
- reviewer decision
- override reason
- final workflow state

## Data Ownership
- Routing API owns transient scoring logic, not long-term state.
- Decision Log Store owns prediction records and timestamps.
- Review Queue Store owns reviewer decisions and overrides.
- Artifact Package Store owns model binaries, preprocessors, and policy metadata.
- Monitoring Store owns drift and outcome-derived aggregates.

## Deep-Dive: Online Routing Service

### Data model
- Request payload: raw application-time fields.
- Response payload: calibrated score, band, explanation list, model metadata.
- Log payload: response plus application id, timestamps, and downstream action.

### Internal flow
1. Validate request schema.
2. Load current package manifest and artifacts.
3. Apply fitted preprocessor.
4. Score with calibrated classifier.
5. Compute SHAP-based top factors from the underlying tree model.
6. Apply routing thresholds.
7. Return response and persist decision log.

### Scaling strategy
- Keep the API stateless.
- Cache the loaded model package in memory.
- Scale horizontally behind a load balancer.
- Use asynchronous writes for monitoring and review-event fanout.

### Failure handling
- If model package loading fails: return service unavailable and route to manual review.
- If explanation generation fails: return score and band, log degraded explainability event.
- If logging fails: fail closed for production decisioning, or at minimum mark the decision as untracked.

## Deep-Dive: Offline Training and Promotion

### Data model
- Input dataset with `transaction_date`.
- Intermediate matrices for train, validation, and test.
- Output artifacts: model, preprocessor, registry record, fairness report, deployment plan.

### Approach
- Use chronological split by default.
- Train candidate models and pick by validation behavior.
- Calibrate probabilities on a held-out slice.
- Validate on future-style holdout.
- Package only candidate routing baselines unless strict gates pass.

### Scaling strategy
- Current local workflow is sufficient for small tabular data.
- At higher scale, move to orchestrated jobs with object storage for artifacts and metadata database for runs.

### Failure handling
- Failed retraining should not affect the active serving package.
- Promotion should require atomic metadata change, not in-place overwrite.
- Historical packages must remain available for rollback and audit.

## Deep-Dive: Review and Feedback Loop

### Data model
- `application_id`
- raw application snapshot
- model version and thresholds
- prediction and decision band
- reviewer decision
- override reason
- final customer outcome

### Approach
- `human_review` cases go to reviewer queue.
- `auto_approve` and `auto_deny` can be sampled or escalated for QA review.
- Repayment outcomes are joined later to evaluate band quality and train future models.

### Scaling strategy
- Start with a transactional database and queue-backed worker.
- Add event streaming only when reporting and downstream consumers justify it.

### Failure handling
- Queue outage: hold new review items in durable storage.
- Duplicate events: use idempotent application and decision ids.
- Missing repayment outcomes: monitor outcome lag separately from model accuracy.

## Tradeoffs

| Decision | Chosen | Alternative | Reason |
|----------|--------|-------------|--------|
| Split strategy | Chronological | Random stratified | Chronological is more realistic for production drift and future performance |
| Serving mode | Shadow/review routing | Fully automated approval | The current model fails the strict approval gate |
| Artifact registry | Local packaged artifacts | External MLflow or managed registry | Local packaging is simpler now, but not enough for long-term operations |
| API shape | Thin scoring service | Monolithic reviewer application | A thin API keeps model serving isolated and easier to evolve |
| Explainability | SHAP over tree model | No explanation or coefficient-only reasoning | Reviewers need interpretable risk drivers |
| Monitoring architecture | Contract plus logs first | Full streaming platform immediately | Start with lower operational burden; add streaming after usage justifies it |

## Operational Concerns

### Monitoring
- Golden signals for API: latency, traffic, errors, saturation.
- ML-specific metrics: score drift PSI, feature drift PSI, approval rate, review rate, auto-deny rate, default rate by band, Brier score after outcomes mature.
- Fairness metrics: approval-rate span, predicted-default-rate span, and actual-default-rate span by group.

### Deployment
- Use blue-green or canary rollout when changing active package.
- Keep the previous package manifest for rollback.
- Roll out policy-threshold changes with the model package, not as hidden runtime edits.

### Failure Modes
- Missing artifacts: block scoring and route to manual review.
- Broken preprocessing/model mismatch: fail package load at startup.
- Review queue outage: hold applications pending instead of auto-deciding.
- Monitoring lag: keep serving but alert that governance visibility is degraded.

### Cost Estimation
- API fleet: low cost at 10-100 QPS on CPU instances.
- Artifact storage: low cost in object storage or local volume at current scale.
- Review/decision database: moderate, dominated by retained event history.
- Offline training: CPU-friendly today; no GPU requirement for the current tabular models.

## Current System Status
- Preferred package: `3953a0476ca4`
- Current model: `random_forest_balanced_calibrated`
- Deployment mode: `shadow_or_review_routing`
- Automated credit decisions: disabled

## Recommended Next Moves
1. Add a real review-queue backend and persistence layer.
2. Persist monitoring events and matured outcomes in a durable store.
3. Move package metadata to an external registry backend.
4. Add protected-attribute or regulated proxy fairness review if available.
