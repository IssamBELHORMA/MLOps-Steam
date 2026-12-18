# MLOps-Steam — Prédiction de la note des jeux Steam

Projet MLOps : un modèle de **régression** prédit la note d'un jeu Steam,
c'est-à-dire le **pourcentage d'avis positifs**
(`rating = 100 × positive_ratings / (positive_ratings + negative_ratings)`).
On le prédit à partir des caractéristiques du jeu : genres, catégories, tags,
prix, plateformes, année de sortie, nombre de propriétaires, temps de jeu…

Chaîne outillée :

- **Git** pour le code, la configuration et la documentation ;
- **DVC** pour les données (versionnage et remote) et le pipeline
  `prepare → train → evaluate` ;
- **MLflow** pour les runs (paramètres, métriques, artefacts) et le registre de
  modèles (`steam-rating-model`, alias `@staging`).

## 1. Structure du dépôt

```
.
├── data/
│   ├── raw/steam.csv          # dataset brut (suivi par DVC, pas par Git)
│   └── processed/             # train.csv / test.csv (sortie de l'étape prepare)
├── models/model.pkl           # modèle entraîné (sortie de l'étape train)
├── reports/                   # graphiques d'évaluation (sortie de l'étape evaluate)
├── src/
│   ├── prepare.py             # nettoyage, cible, features, split train/test
│   ├── train.py               # entraînement RandomForestRegressor
│   ├── evaluate.py            # métriques (RMSE, MAE, R²) + graphiques
│   └── train_mlflow.py        # entraînement tracé dans MLflow + registre
├── params.yaml                # hyperparamètres (lus par les scripts et par DVC)
├── dvc.yaml / dvc.lock        # pipeline DVC et état figé de la dernière exécution
├── metrics.json               # métriques de la dernière évaluation
├── fiche_projet.md            # fiche de cadrage du projet
└── requirements.txt
```

## 2. Configuration

Il n'y a pas de dossier de configuration dédié. Toute la configuration tient
dans les fichiers et variables ci-dessous.

**`params.yaml`** : paramètres du pipeline, suivis par DVC. En modifier un
suffit pour que `dvc repro` rejoue les étapes qui en dépendent.

| Clé | Valeur | Rôle |
|---|---|---|
| `prepare.test_size` | 0.2 | part du jeu de test |
| `prepare.random_state` | 42 | graine du split |
| `prepare.min_ratings` | 10 | nombre minimal d'avis pour garder un jeu (en dessous, la note est trop bruitée) |
| `prepare.top_k` | 20 | nombre de genres / catégories / tags les plus fréquents encodés en multi-hot |
| `train.n_estimators` | 200 | nombre d'arbres de la forêt |
| `train.max_depth` | 20 | profondeur maximale des arbres (valeur retenue après les runs MLflow, voir section 7) |
| `train.min_samples_leaf` | 5 | taille minimale d'une feuille |
| `train.random_state` | 42 | graine du modèle |

**Remote DVC** (`.dvc/config`) : remote `local` → `/tmp/dvc-storage`, déclaré
comme remote par défaut.

**MLflow** :

| Élément | Valeur |
|---|---|
| Variable d'environnement | `MLFLOW_TRACKING_URI` (défaut : `http://127.0.0.1:5000`) |
| Backend store | `sqlite:///mlflow.db` (ignoré par Git) |
| Stockage des artefacts | `./mlruns` (ignoré par Git) |
| Expérience | `steam-rating-regression` |
| Modèle enregistré | `steam-rating-model` |
| Alias | `@staging` (posé sur la dernière version enregistrée) |

**Kaggle** : le client lit le jeton d'API dans `~/.kaggle/kaggle.json`
(Windows : `C:\Users\<user>\.kaggle\kaggle.json`). Ce fichier ne doit jamais être
commité.

## 3. Environnement

Les commandes de ce README sont écrites pour **Windows PowerShell**.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1         # si bloqué : Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
```

Vérifier :

```powershell
dvc version
mlflow --version
kaggle --version
```

## 4. Dataset

Source : Kaggle, [Steam Store Games (Clean dataset)](https://www.kaggle.com/datasets/nikdavis/steam-store-games).
Le jeu de données est récupéré avec l'API Kaggle :

```powershell
New-Item -ItemType Directory -Force data/raw
kaggle datasets download -d nikdavis/steam-store-games -p data/raw --unzip
# l'archive contient 6 CSV : seul steam.csv est utilisé, on supprime les autres
Remove-Item data/raw/steam_description_data.csv, data/raw/steam_media_data.csv,
   data/raw/steam_requirements_data.csv, data/raw/steam_support_info.csv,
   data/raw/steamspy_tag_data.csv
```

Vérifier :

```powershell
(Get-Content data/raw/steam.csv | Measure-Object -Line).Lines   # 27 076 lignes (en-tête comprise)
Get-Content data/raw/steam.csv -TotalCount 3
```

## 5. Exécution sans DVC

```powershell
python src/prepare.py      # -> data/processed/train.csv, test.csv
python src/train.py        # -> models/model.pkl
python src/evaluate.py     # -> metrics.json, reports/*.png
cat metrics.json
```

Préparation des données (`src/prepare.py`) :

- **Cible** : `rating` = pourcentage d'avis positifs (0 à 100). Seuls les jeux
  ayant au moins `min_ratings` avis sont gardés : 20 511 jeux sur 27 075.
- **Features** (73) : année de sortie, prix, gratuité, âge requis, anglais,
  succès, temps de jeu moyen et médian, borne basse du nombre de propriétaires,
  disponibilité Mac/Linux, auto-édition (développeur = éditeur), nombre de tags.
  S'y ajoutent les `top_k` genres, catégories et tags SteamSpy les plus
  fréquents, encodés en multi-hot (vocabulaire appris sur le train uniquement).
- **Exclues** : `positive_ratings` et `negative_ratings` (elles définissent la
  cible : fuite de données), ainsi que `appid`, `name`, `developer` et
  `publisher` (identifiants ou cardinalité trop forte).

Évaluation (`src/evaluate.py`) : RMSE, MAE, R², et `baseline_rmse` (RMSE d'un
modèle naïf qui prédit toujours la note moyenne du train). Le modèle n'est utile
que si son RMSE est nettement inférieur à cette baseline.

## 6. Mise sous DVC

### 6.1 Initialiser DVC et configurer le remote

```powershell
dvc init
dvc remote add -d local /tmp/dvc-storage
dvc remote list
git add .dvc/ .dvcignore
git commit -m "chore: initialise DVC + remote local"
```

> Sous PowerShell, `/tmp/dvc-storage` est écrit tel quel dans `.dvc/config`.
> Sous Windows, DVC résout ce chemin en `C:\tmp\dvc-storage`. Git Bash, en
> revanche, convertit `/tmp/...` en chemin Windows (voir la section 9).

### 6.2 Versionner le dataset

```powershell
dvc add data/raw/steam.csv
git add data/raw/steam.csv.dvc data/raw/.gitignore
git commit -m "data: versionne le dataset Steam"
dvc push
```

Vérification :

```powershell
dvc status                    # "Data and pipelines are up to date."
cat data/raw/steam.csv.dvc    # md5 d24edebcee1b14996471fc75782cb597, 5 815 053 octets
```

Après un `git clone`, récupérer les données avec `dvc pull` au lieu de les
télécharger à nouveau depuis Kaggle.

### 6.3 Pipeline DVC

Le pipeline `dvc.yaml` enchaîne trois étapes :

| Étape | Commande | Dépendances | Paramètres | Sorties |
|---|---|---|---|---|
| `prepare` | `python src/prepare.py` | `src/prepare.py`, `data/raw/steam.csv` | `prepare.*` | `data/processed` |
| `train` | `python src/train.py` | `src/train.py`, `data/processed/train.csv` | `train.*` | `models/model.pkl` |
| `evaluate` | `python src/evaluate.py` | `src/evaluate.py`, `models/model.pkl`, `data/processed/*.csv` | — | `metrics.json` (métrique), `reports/*.png` (plots) |

```powershell
dvc repro
dvc metrics show
dvc dag
git add dvc.yaml dvc.lock metrics.json data/.gitignore models/.gitignore reports/.gitignore
git commit -m "pipeline: premier run DVC"
dvc push                      # envoie aussi data/processed, le modèle et les plots
```

### 6.4 Démontrer la reproductibilité

Modifier `train.n_estimators` dans `params.yaml` (200 → 400), puis rejouer :

```powershell
$p = (Resolve-Path params.yaml).Path
(Get-Content $p -Raw -Encoding UTF8) -replace 'n_estimators: 200', 'n_estimators: 400' | ForEach-Object { [IO.File]::WriteAllText($p, $_) }

dvc status            # train : changed deps -> params.yaml : train.n_estimators
dvc repro
dvc metrics diff

git checkout params.yaml   # retour à 200 arbres
dvc repro                  # "Stage 'train' is cached - skipping run"
```

> Ne pas utiliser `Set-Content` ou `Out-File` : sous PowerShell 5.1, ils
> abîment les accents du fichier (encodage ANSI) ou ajoutent un BOM
> (`-Encoding UTF8`). `[IO.File]::WriteAllText` écrit en UTF-8 sans BOM.

| Métrique | HEAD (200 arbres) | 400 arbres | Écart |
|---|---|---|---|
| rmse | 16.6447 | 16.6266 | −0.018 |
| mae | 13.1321 | 13.1131 | −0.019 |
| r2 | 0.2377 | 0.2394 | +0.002 |

- **Rejouées** : `train` (le paramètre `train.n_estimators` qu'elle déclare a
  changé), puis `evaluate` (sa dépendance `models/model.pkl` a changé).
- **Non rejouée** : `prepare`. Ni son code, ni ses données, ni ses paramètres
  (`prepare.*`) n'ont changé. DVC compare les hash enregistrés dans `dvc.lock`
  et réutilise `data/processed`.

Le gain est négligeable (−0,02 point de RMSE) alors que le modèle double de
taille (35 Mo). On revient donc à 200 arbres. `dvc repro` ne réentraîne rien :
`Stage 'train' is cached - skipping run, checking out outputs`. DVC restaure
les sorties de ce jeu de paramètres depuis son *run-cache*.

## 7. MLflow : runs et registre de modèles

Script : `src/train_mlflow.py`. Il réutilise `build_model` (`src/train.py`),
ainsi que `compute_metrics` et `save_plots` (`src/evaluate.py`). À chaque
exécution, il crée un run dans l'expérience `steam-rating-regression` et
logge :

- **paramètres** : `n_estimators`, `max_depth`, `min_samples_leaf`,
  `random_state`, `min_ratings`, `top_k`, `test_size`, `n_features`, `n_train`,
  ainsi que `git_commit` et `dvc_data_hash`, qui relient le run au code et aux
  données exactes ;
- **métriques** : `rmse`, `mae`, `r2`, `baseline_rmse` ;
- **artefacts** : `plots/` (prédit vs réel, résidus, importance des features),
  `config/params.yaml` et le modèle (signature + exemple d'entrée).

Le script enregistre ensuite une nouvelle version de `steam-rating-model` et
pose l'alias `@staging` dessus.

Terminal 1 : serveur MLflow (reste ouvert) :

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlruns --host 127.0.0.1 --port 5000 --workers 1
```

Arrêter le serveur avec **Ctrl+C** (fermer le terminal laisse des processus
orphelins qui verrouillent `mlflow.db`).

Terminal 2 : entraînements :

```powershell
.venv\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"   # valable pour ce terminal uniquement
dvc repro prepare                                    # données préparées, si besoin

$p = (Resolve-Path params.yaml).Path
foreach ($depth in 12, 6, 20) {                      # runs 1, 2 et 3
    (Get-Content $p -Raw -Encoding UTF8) -replace 'max_depth: \d+', "max_depth: $depth" | ForEach-Object { [IO.File]::WriteAllText($p, $_) }
    python src/train_mlflow.py
}
```

La boucle se termine sur `max_depth: 20`, la valeur retenue et commitée.

UI : http://127.0.0.1:5000 → expérience `steam-rating-regression` → cocher
les runs → **Compare**.

| Run | max_depth | RMSE | MAE | R² | Version `steam-rating-model` |
|---|---|---|---|---|---|
| `rf-n200-d12-l5` | 12 | 16.6447 | 13.1321 | 0.2377 | v1 |
| `rf-n200-d6-l5` | 6 | 17.3905 | 13.8382 | 0.1679 | v2 |
| `rf-n200-d20-l5` | 20 | **16.4152** | **12.9050** | **0.2586** | v3 (`@staging`) |

Tous les runs : `n_estimators = 200`, `min_samples_leaf = 5`,
`git_commit = c0f0092`, `dvc_data_hash = d24edebc…`, `baseline_rmse = 19.0652`.

Lecture : `max_depth = 20` donne le meilleur résultat sur les trois
métriques. Il gagne 2,65 points de RMSE sur la baseline naïve, soit −13,9 %.
À 6, le modèle sous-apprend. `min_samples_leaf = 5` limite le
sur-apprentissage des arbres profonds. Cette configuration est reportée dans
`params.yaml`, et `dvc repro` produit exactement les mêmes métriques
(`metrics.json`).

L'alias `@staging` pointe sur la dernière version enregistrée. Ici, c'est
aussi la meilleure (v3). Si ce n'est pas le cas, on déplace l'alias à la main
(décision humaine) :

```powershell
python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('steam-rating-model', 'staging', '3')"
```

Charger le modèle par son alias (c'est ce que ferait un service de
déploiement) :

```python
import mlflow, pandas as pd
model = mlflow.pyfunc.load_model("models:/steam-rating-model@staging")
X = pd.read_csv("data/processed/test.csv").drop(columns=["rating"]).head(3)
print(model.predict(X))
```

Dans l'UI MLflow 3, le registre se trouve dans la barre latérale gauche,
sous **Model registry** (http://127.0.0.1:5000/#/models). Le modèle d'un run
est listé sous **Logged models**, pas dans l'onglet Artifacts.

## 8. Commandes DVC essentielles

- `dvc init` : initialise DVC dans un dépôt Git (crée `.dvc/` et `.dvcignore`).
- `dvc remote add` : déclare un stockage distant (dossier local, S3, GDrive…)
  où pousser les données. `-d` en fait le remote par défaut.
- `dvc remote list` : affiche les remotes configurés (nom et URL).
- `dvc add` : met un fichier ou un dossier sous suivi DVC. Il le copie dans le
  cache, crée le fichier `.dvc` (hash) et l'ajoute au `.gitignore`.
- `dvc push` : envoie les données du cache local vers le remote.
- `dvc pull` : récupère depuis le remote les données qui correspondent aux
  fichiers `.dvc` et à `dvc.lock` du commit courant.
- `dvc status` : indique ce qui a changé (données, code, paramètres) par
  rapport à ce qui est enregistré, donc ce qui n'est plus à jour.
- `dvc repro` : exécute le pipeline `dvc.yaml` en ne rejouant que les étapes
  dont une dépendance, un paramètre ou une sortie a changé, puis met à jour
  `dvc.lock`.
- `dvc dag` : affiche le graphe des étapes du pipeline et leurs dépendances.
- `dvc metrics show` : affiche les métriques déclarées (`metrics.json`).
- `dvc metrics diff` : compare les métriques de l'espace de travail à celles
  d'un commit (par défaut `HEAD`).

## 9. Dépannage

- **Erreur** : `README.md` illisible sur GitHub (caractères espacés) et `sed`
  sans effet sur le fichier.
  - Contexte : README initial créé sous PowerShell avec `echo "# MLOps-Steam" > README.md`.
  - Cause : Windows PowerShell 5.1 écrit en UTF-16 LE avec `>`.
  - Solution : réécrire le fichier en UTF-8. Sous PowerShell, utiliser
    `Out-File -Encoding utf8` ou `Set-Content -Encoding utf8`.

- **Erreur** : `.dvc/config` contient
  `C:/Users/<user>/AppData/Local/Temp/dvc-storage` au lieu de `/tmp/dvc-storage`.
  - Contexte : `dvc remote add -d local /tmp/dvc-storage` lancé depuis Git Bash.
  - Cause : Git Bash (MSYS) convertit automatiquement les chemins `/tmp/...`
    passés aux programmes Windows.
  - Solution :
    `MSYS_NO_PATHCONV=1 dvc remote modify local url /tmp/dvc-storage`.

- **Erreur** : `UntrustedTypesFoundException` (skops) lors du
  `mlflow.sklearn.log_model`.
  - Contexte : enregistrement d'un RandomForest avec MLflow 3.
  - Cause : MLflow 3 sérialise les modèles scikit-learn avec skops, qui refuse
    les types non déclarés comme sûrs.
  - Solution : `skops_trusted_types=["sklearn.tree._tree.Tree"]` dans
    `log_model`.

- **Erreur** : après un `git clone`, `dvc status` signale `src/*.py` comme
  `modified` et `dvc repro` rejoue tout le pipeline.
  - Contexte : Windows avec `core.autocrlf=true`.
  - Cause : Git extrait les fichiers en CRLF, alors que les hash de
    `dvc.lock` ont été calculés sur les fichiers en LF. DVC hache les octets
    bruts.
  - Solution : fichier `.gitattributes` (`* text=auto eol=lf`), qui impose LF
    à l'extraction quelle que soit la configuration Git locale.

## 10. Répartition des tâches

| Membre | Briques |
|---|---|
| BELHORMA Issam | dépôt Git et structure, données (API Kaggle), DVC (remote, versionnage, pipeline, reproductibilité), déploiement (prévu) |
| SOUAL Zakaria | préparation des données et modélisation (`prepare` / `train` / `evaluate`), MLflow (runs, comparaison, registre, alias), monitoring (prévu) |

Le détail et les points de contact sont dans `fiche_projet.md`.

## 11. Journal de bord

- Version de DVC : 3.67.1 ; MLflow : 3.18.2 ; Python : 3.13
- Date de téléchargement du dataset : 18/12/2026
- Taille du CSV : 27 076 lignes (en-tête comprise), soit 27 075 jeux × 18 colonnes
- Jeux retenus après filtrage (≥ 10 avis) : 20 511 (train 16 408 / test 4 103)
- Remote configuré (nom, chemin) : `local` → `/tmp/dvc-storage` (remote par défaut)
- Hash DVC du dataset : md5 `d24edebcee1b14996471fc75782cb597` (5 815 053 octets)
- Hash DVC du modèle : produit par l'étape `train` du pipeline (hash dans `dvc.lock`)
- Commande unique de reproduction du pipeline : `dvc repro`
- Métrique principale retenue : RMSE (seuil : RMSE ≤ 17,2, soit 10 % sous la baseline à 19,07)
- Paramètre modifié pour la démonstration DVC : `train.n_estimators` 200 → 400 (puis retour à 200)
- Étapes rejouées après modification : `train`, puis `evaluate` ; étape non rejouée : `prepare`
- Runs MLflow : `max_depth` ∈ {12, 6, 20} → 20 retenu (RMSE 16,42, MAE 12,91, R² 0,26)
- Modèle enregistré : `steam-rating-model` v3, alias `@staging`
