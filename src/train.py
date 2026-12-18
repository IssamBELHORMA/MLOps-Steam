"""Entraîne un RandomForestRegressor qui prédit la note (pourcentage d'avis positifs).

Entrée : data/processed/train.csv
Sortie : models/model.pkl
"""

from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "train.csv"
MODEL = ROOT / "models" / "model.pkl"
TARGET = "rating"


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["train"]


def build_model(params: dict) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        random_state=params["random_state"],
        n_jobs=-1,
    )


def main() -> None:
    params = load_params()
    df = pd.read_csv(TRAIN)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    model = build_model(params)
    model.fit(X, y)

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL)
    print(f"modèle entraîné sur {len(df)} lignes, {X.shape[1]} features -> {MODEL}")


if __name__ == "__main__":
    main()
