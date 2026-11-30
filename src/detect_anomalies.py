from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "transactions.csv"
OUTPUT_DIR = Path("outputs")
FEATURES = [
    "amount_usd",
    "account_age_days",
    "transactions_last_hour",
    "distance_from_usual_km",
    "hour_utc",
    "merchant_risk_score",
]


def main() -> None:
    transactions = pd.read_csv(DATA_PATH)
    for column in [*FEATURES, "is_fraud"]:
        transactions[column] = pd.to_numeric(transactions[column], errors="coerce")
    transactions = transactions.dropna(subset=["transaction_id", *FEATURES, "is_fraud"]).copy()
    transactions["is_fraud"] = transactions["is_fraud"].astype(int)
    if transactions["is_fraud"].nunique() != 2:
        raise ValueError("The synthetic evaluation sample must contain both label classes.")

    scaled_features = StandardScaler().fit_transform(transactions[FEATURES])
    model = IsolationForest(
        n_estimators=300,
        contamination=0.13,
        random_state=42,
    )
    raw_predictions = model.fit_predict(scaled_features)
    transactions["is_anomaly"] = raw_predictions == -1
    transactions["anomaly_score"] = -model.decision_function(scaled_features)

    actual = transactions["is_fraud"]
    predicted = transactions["is_anomaly"].astype(int)
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    transactions.sort_values("anomaly_score", ascending=False).to_csv(
        OUTPUT_DIR / "scored_transactions.csv",
        index=False,
    )

    print(f"Transactions scored: {len(transactions)}")
    print(f"Precision against synthetic labels: {precision:.3f}")
    print(f"Recall against synthetic labels: {recall:.3f}")
    print(f"F1 against synthetic labels: {f1:.3f}")
    print(f"Scored rows written to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
