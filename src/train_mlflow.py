"""Entraîne un modèle, trace l'essai dans MLflow et l'ajoute au registre.

Prérequis : données préparées (dvc repro) et serveur MLflow lancé.
Adresse du serveur : MLFLOW_TRACKING_URI, par défaut http://127.0.0.1:5000

    python src/train_mlflow.py                                   # params.yaml
    python src/train_mlflow.py --n-estimators 100 --max-depth 4  # variante
"""

import argparse
import os
import subprocess

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay  # noqa: E402

from evaluate import TEST, compute_metrics  # noqa: E402
from train import ROOT, TRAIN, build_model  # noqa: E402

EXPERIMENT = "student-depression"
REGISTERED_MODEL = "student-depression-model"
ALIAS = "staging"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def dvc_data_hash(raw_path: str) -> str:
    """Empreinte du CSV brut, lue dans son fichier .dvc."""
    with open(ROOT / f"{raw_path}.dvc", encoding="utf-8") as f:
        return yaml.safe_load(f)["outs"][0]["md5"]


def log_plots(y, pred, proba) -> None:
    confusion = ConfusionMatrixDisplay.from_predictions(y, pred)
    mlflow.log_figure(confusion.figure_, "plots/confusion_matrix.png")
    roc = RocCurveDisplay.from_predictions(y, proba)
    mlflow.log_figure(roc.figure_, "plots/roc_curve.png")
    plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-estimators", type=int)
    parser.add_argument("--max-depth", type=int)
    args = parser.parse_args()

    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    data, train_params = params["data"], params["train"]
    # Les options de la ligne de commande remplacent params.yaml pour cet essai
    for name, value in vars(args).items():
        if value is not None:
            train_params[name] = value

    target = data["target"]
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    X_train, y_train = train.drop(columns=[target]), train[target]
    X_test, y_test = test.drop(columns=[target]), test[target]

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    mlflow.set_experiment(EXPERIMENT)

    run_name = f"rf-n{train_params['n_estimators']}-d{train_params['max_depth']}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                **train_params,
                "drop_columns": ",".join(data["drop_columns"]),
                "git_commit": git("rev-parse", "--short", "HEAD"),
                "dvc_data_hash": dvc_data_hash(data["raw_path"]),
            }
        )
        # True : des fichiers n'étaient pas commités, git_commit est donc inexact
        dirty = bool(git("status", "--porcelain"))
        mlflow.set_tag("git_dirty", dirty)

        model = build_model(train_params, X_train).fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, pred, proba)
        mlflow.log_metrics(metrics)
        log_plots(y_test, pred, proba)

        info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_test.iloc[:5],
            registered_model_name=REGISTERED_MODEL,
            # MLflow 3 exige de déclarer ce type pour un random forest
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    # @staging désigne toujours le dernier modèle enregistré
    version = str(info.registered_model_version)
    MlflowClient().set_registered_model_alias(REGISTERED_MODEL, ALIAS, version)

    print(f"Essai : {run_name}")
    print(f"Métriques : {metrics}")
    print(f"Modèle : {REGISTERED_MODEL} v{version} @{ALIAS}")
    if dirty:
        print("Attention : modifications non commitées, git_commit est inexact")


if __name__ == "__main__":
    main()
