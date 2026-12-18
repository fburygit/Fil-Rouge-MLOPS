"""Entraîne un random forest sur les données préparées.

Entrée : data/processed/train.csv
Sortie : models/model.joblib
"""

from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
MODEL = ROOT / "models" / "model.joblib"


def build_model(train_params: dict, X: pd.DataFrame) -> Pipeline:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    # Le modèle ne lit que des nombres : chaque catégorie devient une colonne 0/1.
    # handle_unknown : une catégorie jamais vue ne fait pas planter la prédiction.
    preprocess = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    clf = RandomForestClassifier(**train_params, n_jobs=-1)
    return Pipeline([("preprocess", preprocess), ("clf", clf)])


def main() -> None:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    target = params["data"]["target"]

    df = pd.read_csv(TRAIN)
    X, y = df.drop(columns=[target]), df[target]
    model = build_model(params["train"], X).fit(X, y)

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL)
    print(f"Modèle entraîné sur {len(df)} lignes : {MODEL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
