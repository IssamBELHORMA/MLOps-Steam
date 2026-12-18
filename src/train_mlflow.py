"""Entraîne le modèle de note Steam et trace l'expérience dans MLflow.

Prérequis :
- données préparées : data/processed/train.csv et test.csv (dvc repro prepare)
- un serveur MLflow joignable : MLFLOW_TRACKING_URI,
  par défaut http://127.0.0.1:5000

À chaque exécution :
- crée un run dans l'expérience steam-rating-regression
- logge les hyperparamètres, le commit Git et le hash DVC du dataset
- logge les métriques (rmse, mae, r2, baseline_rmse)
- logge les artefacts : plots/ (prédit vs réel, résidus, importance des
  features) et config/params.yaml
- enregistre le modèle dans le registre sous steam-rating-model
- pose l'alias @staging sur la nouvelle version
"""

import os
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from evaluate import compute_metrics, save_plots
from train import build_model

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
TEST = ROOT / "data" / "processed" / "test.csv"
PARAMS = ROOT / "params.yaml"
DVC_FILE = ROOT / "data" / "raw" / "steam.csv.dvc"
TARGET = "rating"

EXPERIMENT = "steam-rating-regression"
REGISTERED_MODEL = "steam-rating-model"
ALIAS = "staging"


def load_params() -> dict:
    with open(PARAMS, encoding="utf-8") as f:
        return yaml.safe_load(f)


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()


def dvc_data_hash() -> str:
    with open(DVC_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)["outs"][0]["md5"]


def main() -> None:
    params = load_params()
    train_params = params["train"]

    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    model = build_model(train_params)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    metrics = compute_metrics(y_test, pred, y_train.mean())
    plots = save_plots(y_test, pred, model, X_train.columns.tolist())

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    mlflow.set_experiment(EXPERIMENT)

    run_name = (
        f"rf-n{train_params['n_estimators']}"
        f"-d{train_params['max_depth']}"
        f"-l{train_params['min_samples_leaf']}"
    )
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "n_estimators": train_params["n_estimators"],
                "max_depth": train_params["max_depth"],
                "min_samples_leaf": train_params["min_samples_leaf"],
                "random_state": train_params["random_state"],
                "min_ratings": params["prepare"]["min_ratings"],
                "top_k": params["prepare"]["top_k"],
                "test_size": params["prepare"]["test_size"],
                "n_features": X_train.shape[1],
                "n_train": len(X_train),
                "git_commit": git_commit(),
                "dvc_data_hash": dvc_data_hash(),
            }
        )
        mlflow.set_tags(
            {"dataset": "steam-store-games", "task": "regression", "env": "dev"}
        )
        mlflow.log_metrics(metrics)
        for plot in plots:
            mlflow.log_artifact(str(plot), "plots")
        mlflow.log_artifact(str(PARAMS), "config")
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_test.iloc[:5],
            registered_model_name=REGISTERED_MODEL,
            # MLflow 3 sérialise les modèles sklearn avec skops : le type Tree
            # d'un RandomForest doit être déclaré comme de confiance.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    client = MlflowClient()
    client.set_registered_model_alias(
        REGISTERED_MODEL, ALIAS, str(info.registered_model_version)
    )
    print(f"run : {run_name}")
    print(f"métriques : {metrics}")
    print(f"modèle : {REGISTERED_MODEL} v{info.registered_model_version} @{ALIAS}")


if __name__ == "__main__":
    main()
