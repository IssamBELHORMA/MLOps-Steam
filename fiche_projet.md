# Fiche projet — BELHORMA Issam, SOUAL Zakaria

Projet : **MLOps-Steam**, prédiction de la note des jeux Steam (régression).

## 1. Objectif métier

Prédire la note d'un jeu Steam (pourcentage d'avis positifs) à partir de ses
caractéristiques et de ses premiers indicateurs d'audience. L'objectif est
d'aider un éditeur à repérer tôt les jeux exposés à une mauvaise réception et à
prioriser ses actions : correctifs, communication, promotions.

## 2. Jeu de données

- **Source** : Kaggle, *Steam Store Games (Clean dataset)*
  (`nikdavis/steam-store-games`), fichier `steam.csv`. Il est téléchargé avec
  l'API Kaggle (`kaggle datasets download`) le 18/12/2026.
- **Volume** : 27 075 lignes × 18 colonnes, pour des jeux sortis entre 1997 et
  mai 2019. Après filtrage (au moins 10 avis), il reste 20 511 jeux : 16 408
  pour l'entraînement et 4 103 pour le test (split 80/20, graine 42). Le modèle
  utilise 73 features.
- **Cible** : `rating = 100 × positive_ratings / (positive_ratings + negative_ratings)`.
  C'est une variable continue entre 0 et 100, donc une tâche de **régression**.
  Moyenne 72,8, médiane 76,6, écart-type 19,2. 13,3 % des jeux ont une note
  inférieure à 50.
- **Particularités** :
  - La note est très bruitée quand un jeu a peu d'avis (par exemple 1 avis
    positif sur 1 donne 100 %). Les jeux de moins de 10 avis sont exclus
    (paramètre `prepare.min_ratings`).
  - La distribution est asymétrique et concentrée entre 60 et 90.
  - Peu de valeurs manquantes : `developer` (1) et `publisher` (14).
  - `genres`, `categories` et `steamspy_tags` sont des colonnes multi-valeurs
    séparées par `;`. Elles sont encodées en multi-hot sur les 20 valeurs les
    plus fréquentes, vocabulaire appris sur le train uniquement.
  - `owners` est une fourchette texte (`20000-50000`). On en garde la borne
    basse.
  - **Features exclues** : `positive_ratings` et `negative_ratings` (elles
    définissent la cible : fuite de données), ainsi que `appid`, `name`,
    `developer` et `publisher` (identifiants ou cardinalité trop forte).
- **Versionné avec DVC** : oui. md5 `d24edebcee1b14996471fc75782cb597`
  (5 815 053 octets), remote `local` → `/tmp/dvc-storage`. Les sorties du
  pipeline (`data/processed`, `models/model.pkl`, `reports/`) sont aussi
  versionnées via `dvc.lock`.

## 3. Métrique cible

- **Métrique principale** : RMSE, en points de note. Les métriques
  secondaires sont la MAE et le R².
- **Seuil d'acceptation** : un RMSE au moins 10 % plus bas que celui d'une
  baseline naïve qui prédit toujours la note moyenne du train
  (`baseline_rmse` = 19,07). Cela donne **RMSE ≤ 17,2** sur le jeu de test.
  - Résultat actuel (version 3 de `steam-rating-model`) : RMSE 16,42, soit
    −13,9 % par rapport à la baseline. MAE 12,9, R² 0,26.
  - Le modèle est donc **accepté**.
- **Justification** :
  - Le RMSE s'exprime dans l'unité de la cible : « on se trompe en moyenne
    d'environ 16 points de pourcentage ». Il pénalise plus fortement les
    grosses erreurs, qui sont les plus coûteuses ici : prédire 85 % pour un
    jeu qui finit à 40 %, c'est rater une mauvaise réception.
  - La MAE le complète par une lecture robuste de l'erreur typique.
  - La comparaison à la baseline est indispensable : la cible est concentrée
    autour de 70-80, donc un modèle qui prédit la moyenne semble déjà correct.

## 4. Stratégie de déploiement envisagée

- **Stratégie** : **shadow**. Le nouveau modèle reçoit le même trafic que le
  modèle en place. Ses prédictions sont journalisées mais pas servies.
- **Justification** :
  - *Vérité terrain différée* : les avis s'accumulent pendant des semaines
    après la sortie d'un jeu. Un canary ne pourrait donc pas être évalué
    rapidement sur des résultats réels.
  - *Risque métier* : les prédictions servent à des décisions internes
    (priorisation). Le mode shadow permet de comparer les deux modèles sur les
    mêmes jeux réels sans aucun impact.
  - *Coût* : l'inférence est doublée, mais elle reste faible (RandomForest
    léger, prédictions par lots).
  - *Promotion* : après environ 30 jours, une fois assez d'avis réels
    collectés, on déplace l'alias `@production` sur le nouveau modèle si son
    RMSE est inférieur ou égal à celui du modèle en place.
- **Rollback prévu** : le service charge toujours
  `models:/steam-rating-model@production`. Revenir à la version précédente
  consiste à repointer l'alias vers l'ancienne version du registre MLflow
  (`set_registered_model_alias("steam-rating-model", "production", "<version>")`),
  sans redéployer de code.
  - Chaque version reste reproductible : le run MLflow contient `git_commit`
    et `dvc_data_hash`, donc `git checkout <commit>` puis `dvc pull` ou
    `dvc repro` restaurent le code, les données et le modèle.
  - Aujourd'hui, seul l'alias `@staging` existe (candidat : version 3).
    L'alias `@production` sera créé au premier déploiement.

## 5. Répartition dans le groupe

| Brique | Point de contact | Tâches réalisées / prévues |
|---|---|---|
| Dépôt Git et structure | BELHORMA Issam | arborescence, `.gitignore`, `requirements.txt`, `params.yaml`, commits et push par étape |
| Données et DVC | BELHORMA Issam | téléchargement via l'API Kaggle, `dvc init`, remote `/tmp/dvc-storage`, `dvc add` du dataset, pipeline `dvc.yaml` (prepare → train → evaluate), démonstration de reproductibilité |
| Préparation et modélisation | SOUAL Zakaria | définition de la cible, feature engineering (`src/prepare.py`), RandomForestRegressor (`src/train.py`), métriques et graphiques (`src/evaluate.py`) |
| MLflow et registre | SOUAL Zakaria | `src/train_mlflow.py` (paramètres, métriques, artefacts), comparaison des runs, enregistrement de `steam-rating-model`, alias `@staging` |
| Déploiement (prévu) | BELHORMA Issam | service chargeant `@production`, mise en place du shadow, procédure de rollback |
| Monitoring (prévu) | SOUAL Zakaria | dérive des features, suivi du RMSE au fil de l'arrivée des avis, alertes et déclenchement du réentraînement |

La documentation (`README.md`, `fiche_projet.md`) est rédigée à deux.

## 6. Risques identifiés

1. **Disponibilité des features au moment de la prédiction**. `owners`,
   `average_playtime` et `median_playtime` ne sont connus qu'après la sortie
   du jeu.
   - *Mitigation* : réserver l'usage du modèle aux jeux récemment sortis
     (quelques semaines).
   - Avant tout déploiement, entraîner et comparer dans MLflow une variante
     sans ces features, pour un usage avant la sortie.
   - Garder l'exclusion stricte de `positive_ratings` et `negative_ratings`.
2. **Dérive des données**. Le dataset s'arrête en mai 2019, alors que le
   marché a changé depuis (genres, prix, Early Access, volume de sorties).
   - *Mitigation* : monitoring de la distribution des features et des
     erreurs.
   - Réentraînement sur des données à jour versionnées avec DVC
     (`dvc add` puis `dvc repro`), traçable dans MLflow via `dvc_data_hash`.
3. **Performance modeste et biais vers la moyenne** (R² de 0,26). Le modèle
   surestime les jeux mal notés, ce qui est justement le cas le plus coûteux.
   - *Mitigation* : présenter la prédiction avec sa marge d'erreur (MAE
     d'environ 13 points) et ne jamais l'utiliser comme décision automatique.
   - Pistes d'amélioration : features texte (descriptions du jeu),
     gradient boosting, pondération par le nombre d'avis.
