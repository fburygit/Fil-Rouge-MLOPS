"""Prépare les données pour l'entraînement.

Entrée : le CSV brut indiqué dans params.yaml (jamais modifié)
Sorties : data/processed/train.csv et data/processed/test.csv
"""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed"


def main() -> None:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    data = params["data"]
    target = data["target"]

    df = pd.read_csv(ROOT / data["raw_path"])
    df = df.drop(columns=data["drop_columns"])

    # Cible en 1 (dépression) / 0 (pas de dépression)
    df[target] = (df[target] == data["positive_label"]).astype(int)

    # stratify : même part de dépression dans train et test
    train, test = train_test_split(
        df,
        test_size=params["prepare"]["test_size"],
        random_state=params["prepare"]["random_state"],
        stratify=df[target],
    )

    OUT.mkdir(parents=True, exist_ok=True)
    # Fins de ligne fixes : fichiers identiques sous Windows, Mac et Linux
    train.to_csv(OUT / "train.csv", index=False, lineterminator="\n")
    test.to_csv(OUT / "test.csv", index=False, lineterminator="\n")
    print(f"train : {len(train)} lignes, test : {len(test)} lignes")


if __name__ == "__main__":
    main()
