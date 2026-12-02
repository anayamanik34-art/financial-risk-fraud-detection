# Financial Risk & Fraud Detection

A synthetic transaction-screening exercise covering data preparation, anomaly detection, risk ranking, and evaluation. An Isolation Forest learns from transaction features without using the fraud label; the synthetic label is used only to compare model flags against known demo cases.

## Data and limits

`data/transactions.csv` is fictional and contains no real accounts or payments. It is deliberately small and constructed for demonstration. The model is not validated for production, financial decisions, or real fraud prevention. A flagged record means “review this example,” not “fraud confirmed.”

## Run

Requires Python 3.10+.

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/detect_anomalies.py
```

The script writes scored rows to `outputs/scored_transactions.csv` and prints precision, recall, and F1 against the synthetic labels.

## Workflow

1. Coerce transaction features and the evaluation label to numeric values.
2. Remove rows with invalid or missing model inputs.
3. Standardize features and fit an Isolation Forest with a fixed seed.
4. Rank transactions by anomaly score.
5. Evaluate the unsupervised flags against the synthetic labels for illustration.

## Features

Amount, account age, transaction count in the past hour, distance from the usual location, UTC hour, and a synthetic merchant-risk indicator.

## Structure

- `data/transactions.csv` — fictional labeled example data
- `src/detect_anomalies.py` — preparation, anomaly detection, and summary metrics
- `outputs/` — generated scores (ignored by Git)

Real fraud systems need representative data, leakage controls, calibrated thresholds, monitoring, human review, and careful assessment of false positives.

## Screenshots and sample output

This is a script-based model demonstration with no graphical interface. The generated outputs/scored_transactions.csv and printed evaluation metrics are its reviewable outputs.

## Business value

The example demonstrates how anomaly scores can prioritize records for human review. It explicitly avoids treating model flags as confirmed fraud or as a production financial decision.

## Tech stack

Python 3.10+ · pandas · scikit-learn · Isolation Forest.
