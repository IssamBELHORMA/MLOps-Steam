"""Évalue le modèle de régression sur le jeu de test.

Sorties : metrics.json, reports/pred_vs_actual.png, reports/residuals.png,
reports/feature_importance.png
"""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
TEST = ROOT / "data" / "processed" / "test.csv"
MODEL = ROOT / "models" / "model.pkl"
METRICS = ROOT / "metrics.json"
REPORTS = ROOT / "reports"
TARGET = "rating"


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_train_mean: float) -> dict:
    """RMSE / MAE / R² du modèle, et RMSE d'une baseline qui prédit la moyenne du train."""
    baseline = np.full(len(y_true), y_train_mean)
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "baseline_rmse": round(float(root_mean_squared_error(y_true, baseline)), 4),
    }


def save_plots(y_true: pd.Series, y_pred: np.ndarray, model, features: list[str]) -> list[Path]:
    REPORTS.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=4, alpha=0.3)
    ax.plot([0, 100], [0, 100], color="red", linewidth=1)
    ax.set(xlabel="Note réelle (% avis positifs)", ylabel="Note prédite", title="Prédit vs réel")
    pred_vs_actual = REPORTS / "pred_vs_actual.png"
    fig.savefig(pred_vs_actual, dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(y_true - y_pred, bins=60)
    ax.set(xlabel="Résidu (réel - prédit)", ylabel="Nombre de jeux", title="Distribution des résidus")
    residuals = REPORTS / "residuals.png"
    fig.savefig(residuals, dpi=120, bbox_inches="tight")
    plt.close(fig)

    importances = pd.Series(model.feature_importances_, index=features).nlargest(20).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    importances.plot.barh(ax=ax)
    ax.set(xlabel="Importance (impureté)", title="Top 20 des features")
    feature_importance = REPORTS / "feature_importance.png"
    fig.savefig(feature_importance, dpi=120, bbox_inches="tight")
    plt.close(fig)

    return [pred_vs_actual, residuals, feature_importance]


def main() -> None:
    test = pd.read_csv(TEST)
    X = test.drop(columns=[TARGET])
    y = test[TARGET]
    y_train_mean = pd.read_csv(TRAIN, usecols=[TARGET])[TARGET].mean()

    model = joblib.load(MODEL)
    pred = model.predict(X)

    metrics = compute_metrics(y, pred, y_train_mean)
    # newline="\n" : fichier identique sous Windows et Linux (hash dvc.lock stable)
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")
    save_plots(y, pred, model, X.columns.tolist())
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
