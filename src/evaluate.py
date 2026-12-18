"""Évalue le modèle sur le jeu de test.

Entrées : models/model.joblib, data/processed/test.csv
Sortie : reports/metrics.json
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "processed" / "test.csv"
MODEL = ROOT / "models" / "model.joblib"
METRICS = ROOT / "reports" / "metrics.json"


def compute_metrics(y, pred, proba) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "recall": round(float(recall_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred)), 4),
        "f1": round(float(f1_score(y, pred)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
    }


def main() -> None:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        target = yaml.safe_load(f)["data"]["target"]

    df = pd.read_csv(TEST)
    X, y = df.drop(columns=[target]), df[target]

    model = joblib.load(MODEL)
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    metrics = compute_metrics(y, pred, proba)

    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    for name, value in metrics.items():
        print(f"{name:<10} {value}")
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    print(f"En dépression : {tp} repérés, {fn} manqués")
    print(f"Sans dépression : {tn} bien classés, {fp} fausses alertes")


if __name__ == "__main__":
    main()
