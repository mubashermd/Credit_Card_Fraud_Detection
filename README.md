# Credit Card Fraud Detection

An end-to-end machine-learning application that identifies potentially fraudulent credit-card transactions with an Artificial Neural Network (ANN). The project trains on the supplied anonymized transaction data and provides a Streamlit dashboard for single-transaction and batch CSV predictions.

> **Important:** This is a demonstration project. Predictions must not be the only basis for financial, compliance, or customer-impacting decisions.

## Problem statement

Credit-card fraud is a rare but costly event. This makes it difficult to build a useful detector: a model can achieve high accuracy simply by predicting every transaction as legitimate. This project addresses that class imbalance by applying SMOTE to the training set and selecting a decision threshold using validation-set F1 score.

The objective is to estimate the probability that an anonymized transaction is fraudulent and classify it as **Potential fraud** or **Legitimate**.

## Architecture

```text
creditcard.csv
      |
      v
Training pipeline (train_model.py)
  - stratified train / validation / test split
  - StandardScaler fit on training data
  - SMOTE on training data only
  - ANN training with early stopping
  - validation-set F1 threshold selection
      |
      v
artifacts/
  - fraud_detector.keras
  - scaler.joblib
  - metadata.json
      |
      v
Streamlit application (app.py)
  - single transaction form
  - batch CSV upload
  - probability, classification, CSV download
```

## Tech stack

| Area | Technologies |
| --- | --- |
| Language | Python |
| Data processing | pandas, NumPy |
| Machine learning | TensorFlow/Keras, scikit-learn, imbalanced-learn |
| Imbalance handling | SMOTE |
| Model persistence | Keras `.keras`, joblib, JSON |
| Web interface | Streamlit |

## Features

- ANN-based binary classification for credit-card fraud detection.
- Stratified data splits to preserve the rare-fraud distribution.
- Leakage-aware preprocessing: the scaler is fit only on training data.
- SMOTE oversampling applied only to the training set.
- Early stopping monitored on validation recall.
- Validation-driven fraud threshold chosen to maximize F1 score.
- Single-transaction prediction form with training-data median defaults.
- Batch CSV inference with validation and downloadable predictions.
- Saved model, scaler, feature order, threshold, and evaluation metrics for reproducible inference.

## Data

The model uses the supplied `creditcard.csv` file. It expects these fields:

- `Time` — elapsed time from the dataset's first transaction.
- `V1`–`V28` — anonymized numerical transaction features.
- `Amount` — transaction amount.
- `Class` — target label used only for training and evaluation (`0` = legitimate, `1` = fraud).

For batch predictions, provide `Time`, `V1`–`V28`, and `Amount`. A `Class` column may be present but is ignored by the app.

## RAG / LLM workflow

This project does **not** use Retrieval-Augmented Generation (RAG) or an LLM. It is a conventional supervised machine-learning workflow: numerical features are scaled, passed to a trained ANN, and converted to a fraud decision using the saved probability threshold.

## Screenshots

The Streamlit dashboard has two views:

- **Single transaction** — enter values for `Time`, `V1`–`V28`, and `Amount` to receive a fraud probability and classification.
- **Batch CSV** — upload a CSV of transactions, inspect the results, and download the enriched file.

Run the application using the instructions below to view the dashboard locally. Screenshots can be added here once captured from the running app.

## Installation

### Prerequisites

- Python 3.10 or later
- The `creditcard.csv` dataset in the project root

### Set up the environment

In PowerShell, from the project directory:

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents script activation, use Command Prompt instead:

```cmd
env\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## How to run

### 1. Train the model

```powershell
python train_model.py
```

Training reads `creditcard.csv` and creates these files in `artifacts/`:

| File | Purpose |
| --- | --- |
| `fraud_detector.keras` | Trained TensorFlow/Keras ANN. |
| `scaler.joblib` | Fitted `StandardScaler` used at inference time. |
| `metadata.json` | Feature order, input defaults, threshold, and evaluation metrics. |

### 2. Start the dashboard

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`). Stop the application with `Ctrl+C`.

### 3. Make predictions

- Use **Single transaction** to enter one record manually.
- Use **Batch CSV** to upload a CSV containing the required feature columns.
- Download the resulting CSV, which adds `Fraud probability` and `Prediction` columns.

## Results

The committed model artifacts report the following metrics on the held-out test set:

| Metric | Result |
| --- | ---: |
| Accuracy | 99.61% |
| Precision | 29.11% |
| Recall | 86.73% |
| F1 score | 0.436 |
| ROC-AUC | 0.972 |
| Decision threshold | 0.95 |

Accuracy should be interpreted carefully because fraud is rare in this dataset. The recall, precision, F1 score, and ROC-AUC provide a more informative view of detector performance. The selected threshold favors a specific validation-set F1 trade-off and should be reviewed before deployment in a real fraud-operation setting.

## Project structure

```text
.
├── app.py                 # Streamlit dashboard
├── train_model.py         # Training and evaluation pipeline
├── creditcard.csv         # Training dataset
├── requirements.txt       # Python dependencies
└── artifacts/             # Saved model, scaler, and metadata
```

## Future improvements

- Add a time-aware validation strategy to better reflect production data drift.
- Compare the ANN with calibrated tree-based and anomaly-detection baselines.
- Tune the decision threshold against an explicit fraud-cost matrix.
- Add probability calibration and model-explainability tools.
- Track experiments, model versions, and data quality checks.
- Add automated tests and a CI workflow.
- Containerize the application and add authenticated, monitored deployment.
