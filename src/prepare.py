"""Prépare le dataset Steam Store Games pour la régression de la note.

Entrée : data/raw/steam.csv
Sorties : data/processed/train.csv, data/processed/test.csv

Cible : rating = 100 * positive_ratings / (positive_ratings + negative_ratings),
soit le pourcentage d'avis positifs du jeu.
"""

import re
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "steam.csv"
OUT = ROOT / "data" / "processed"

TARGET = "rating"

# Colonnes multi-valeurs (séparées par « ; ») encodées en multi-hot
MULTI_VALUE = {"genres": "genre", "categories": "cat", "steamspy_tags": "tag"}


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["prepare"]


def slug(value: str) -> str:
    """Nom de colonne sûr : « Single-player » -> « single_player »."""
    return re.sub(r"[^0-9a-z]+", "_", value.lower()).strip("_")


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features calculées ligne par ligne (aucune information tirée du jeu de test)."""
    out = pd.DataFrame(index=df.index)
    out["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    out["english"] = df["english"]
    out["required_age"] = df["required_age"]
    out["achievements"] = df["achievements"]
    out["average_playtime"] = df["average_playtime"]
    out["median_playtime"] = df["median_playtime"]
    out["price"] = df["price"]
    out["is_free"] = (df["price"] == 0).astype(int)
    # owners est une fourchette texte « 20000-50000 » : on garde la borne basse
    out["owners_min"] = df["owners"].str.split("-").str[0].astype(int)
    platforms = df["platforms"].fillna("")
    out["on_mac"] = platforms.str.contains("mac").astype(int)
    out["on_linux"] = platforms.str.contains("linux").astype(int)
    out["self_published"] = (df["developer"] == df["publisher"]).astype(int)
    out["n_tags"] = df["steamspy_tags"].fillna("").str.split(";").str.len()
    return out


def multi_hot(series: pd.Series, vocabulary: list[str], prefix: str) -> pd.DataFrame:
    values = series.fillna("").str.split(";").apply(set)
    return pd.DataFrame(
        {f"{prefix}_{slug(v)}": values.apply(lambda s, v=v: int(v in s)) for v in vocabulary},
        index=series.index,
    )


def top_values(series: pd.Series, k: int) -> list[str]:
    return series.fillna("").str.split(";").explode().loc[lambda s: s != ""].value_counts().head(k).index.tolist()


def main() -> None:
    params = load_params()
    df = pd.read_csv(RAW)

    # Cible : pourcentage d'avis positifs, sur les jeux ayant assez d'avis
    total = df["positive_ratings"] + df["negative_ratings"]
    df = df[total >= params["min_ratings"]].copy()
    df[TARGET] = 100 * df["positive_ratings"] / (df["positive_ratings"] + df["negative_ratings"])

    train_raw, test_raw = train_test_split(
        df, test_size=params["test_size"], random_state=params["random_state"]
    )

    # Vocabulaire multi-hot appris sur le train uniquement
    vocabularies = {col: top_values(train_raw[col], params["top_k"]) for col in MULTI_VALUE}

    def build(part: pd.DataFrame) -> pd.DataFrame:
        blocks = [base_features(part)]
        blocks += [multi_hot(part[col], vocabularies[col], prefix) for col, prefix in MULTI_VALUE.items()]
        blocks.append(part[[TARGET]].round(4))
        # positive_ratings / negative_ratings ne sont PAS des features (fuite de la cible) ;
        # appid, name, developer, publisher sont exclus (identifiants / trop forte cardinalité)
        return pd.concat(blocks, axis=1)

    train, test = build(train_raw), build(test_raw)

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)
    print(f"jeux retenus : {len(df)} / features : {train.shape[1] - 1}")
    print(f"train : {len(train)} lignes, test : {len(test)} lignes")


if __name__ == "__main__":
    main()
