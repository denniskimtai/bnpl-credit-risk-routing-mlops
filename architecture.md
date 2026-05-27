# MLOps Architecture: BNPL Credit Risk System

## Overview
This document outlines the production-grade MLOps architecture for the BNPL credit risk assessment system. The system uses ZenML for orchestration, ensuring reproducibility, versioning, and monitoring across all stages.

## 10-Stage Production Pipeline

### 1. Data Ingestion & Validation
**Purpose:** Pull raw data, validate schema and quality, version it for reproducibility.  
**Components:**
- ZenML `DataLoader` step: Read CSV from `data/` directory
- Validation: Check for missing values, data types, outliers
- Versioning: Store in ZenML artifact store with metadata
**Output:** Validated DataFrame artifact

### 2. Feature Engineering
**Purpose:** Transform raw features into ML-ready inputs, handle categorical encoding, scaling.  
**Components:**
- ZenML `FeatureEngineer` step: Create features like debt-to-income ratios, risk bins
- Preprocessing: Handle missing data, encode categories (one-hot, target encoding)
- Feature selection: Remove correlated features, add engineered ones
**Output:** Feature matrix and feature store

### 3. Training Data Preparation
**Purpose:** Split data, handle class imbalance, prepare for training.  
**Components:**
- ZenML `DataSplitter` step: Stratified train/val/test split (70/15/15)
- Balancing: SMOTE or undersampling for minority class (defaults)
- Scaling: Fit scalers on train set only
**Output:** Train/val/test datasets

### 4. Model Training
**Purpose:** Train and tune models using your primary metric (precision at recall).  
**Components:**
- ZenML `Trainer` step: Train models (LogisticRegression, RandomForest, XGBoost)
- Hyperparameter tuning: Grid/random search with cross-validation
- Evaluation: Compute precision@recall, calibration curves
**Output:** Trained model artifact with metrics

### 5. Model Validation
**Purpose:** Final validation on holdout set, check for overfitting and bias.  
**Components:**
- ZenML `Validator` step: Evaluate on test set
- Checks: Confusion matrix, ROC/PR curves, fairness metrics
- Threshold selection: Choose operating point for precision/recall trade-off
**Output:** Validation report and approved model

### 6. Model Registry
**Purpose:** Version and store models for deployment and rollback.  
**Components:**
- ZenML Model Registry: Store model versions with metadata
- Tagging: Tag production-ready models
- Lineage: Track which data/features trained each model
**Output:** Registered model version

### 7. Deployment
**Purpose:** Deploy model to production serving infrastructure.  
**Components:**
- ZenML `Deployer` step: Deploy to REST API (FastAPI) or batch
- Infrastructure: Docker containers, Kubernetes if needed
- A/B testing: Support for gradual rollout
**Output:** Deployed endpoint

### 8. Inference Pipeline
**Purpose:** Process new applications, generate predictions and explanations.  
**Components:**
- ZenML `Predictor` step: Load model, preprocess input, predict
- Explanations: SHAP values for feature importance
- Risk scoring: Output probability and risk category
**Output:** Prediction with explanation

### 9. Monitoring & Drift Detection
**Purpose:** Detect model decay, data drift, and performance degradation.  
**Components:**
- ZenML `Monitor` step: Track prediction distributions, feature drift
- Alerts: Notify on precision drop below threshold
- Retraining triggers: Automatic pipeline rerun on drift
**Output:** Monitoring dashboard and alerts

### 10. Human-in-the-Loop Integration
**Purpose:** Route uncertain predictions for human review.  
**Components:**
- Risk thresholds: Low risk (auto-approve), high risk (auto-deny), medium (human review)
- Review queue: Store pending applications in database
- Feedback loop: Incorporate human decisions back into training data
**Output:** Final approval decision

## Data Flow
Raw Data → Validation → Feature Engineering → Data Prep → Training → Validation → Registry → Deployment → Inference → Monitoring → Human Review

## Human-in-the-Loop Design
- **Low risk (prob < 0.2):** Auto-approve
- **High risk (prob > 0.8):** Auto-deny
- **Medium risk (0.2-0.8):** Queue for human review with SHAP explanations
- Reviewers see: Customer profile, risk score, key factors, recommendation

## Monitoring Strategy
- **Performance:** Precision, recall, approval rate tracked daily
- **Drift:** Feature distribution shifts, prediction confidence changes
- **Fairness:** Demographic parity checks across protected attributes
- **Retraining:** Trigger on precision < 0.75 or drift > 0.1

## Deployment Strategy
- **Initial:** REST API for real-time scoring
- **Scaling:** Batch processing for high volume
- **Infrastructure:** ZenML stack with local/cloud options

## ZenML Stack Configuration
- **Orchestrator:** Local (development) / Kubernetes (production)
- **Artifact Store:** Local filesystem / S3
- **Metadata Store:** SQLite / PostgreSQL
- **Model Deployer:** MLflow / Custom API

This architecture ensures production reliability, explainability, and human oversight while minimizing default risk.