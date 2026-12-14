# Lab 2 | Partie II : MLOps engineering

Cette page explique comment la logique du notebook `notebooks/experiments.ipynb` a été transformée en code de production réutilisable, testé et traçable.

## Lancer le projet de zéro

```bash
git clone <url-du-repo> && cd salary_prediction
uv sync                                  # dépendances figées par uv.lock
# télécharger census.csv dans data/raw/census.csv (lien dans le lab)
make compose-up                          # serveur MLflow sur http://localhost:5050
uv run pytest                            # tests unitaires
uv run salary_prediction train           # nettoyage, entraînement, MLflow, Model Registry
uv run salary_prediction serve           # API de prédiction sur http://127.0.0.1:8000/docs
```

Le serveur MLflow est lu dans la variable d'environnement `MLFLOW_TRACKING_URI`, avec `http://localhost:5050` par défaut. Aucune URL ni aucun secret n'est stocké dans le catalogue.

## Du notebook aux modules (section 19)

| Étape du notebook | Module | Fonction principale |
| --- | --- | --- |
| Constantes (labels, chemins, alias) | `commons/constants.py` | `LABELS`, `DEFAULT_CATALOG_PATH` |
| Logs, hash du dataset, commit Git | `commons/utils.py` | `setup_logging`, `file_sha256`, `git_info` |
| Chemins et paramètres du dataset | `io/config_loader.py` | `load_dataset_catalog` |
| Lecture du CSV, écriture Parquet et Delta | `io/data_loader.py` | `load_raw_data`, `save_delta` |
| 3. Nettoyage | `jobs/preprocessing.py` | `clean_census`, `normalize_labels` |
| 4. Validation Pandera | `jobs/preprocessing.py` | `build_census_schema`, `validate_census` |
| 5. Split train / test | `jobs/splitting.py` | `split_dataset` |
| 6. Préprocessing et modèles | `jobs/training.py` | `build_pipeline`, `candidate_models` |
| 7. Validation croisée et sélection | `jobs/training.py` | `cross_validate_pipeline`, `select_best` |
| 7. Métriques | `jobs/evaluation.py` | `compute_metrics`, `compute_confusion` |
| 8. Tracking MLflow | `jobs/tracking.py` | `log_candidate`, `log_test_results` |
| Enregistrement du modèle (section 21) | `jobs/registry.py` | `register_model`, `run_staging_checks` |
| Enchaînement complet | `jobs/pipeline.py` | `run_training` |
| Prédiction (section 22) | `serving/predictor.py`, `serving/app.py` | `SalaryPredictor`, `create_app` |

Règles appliquées :

- chaque module a une seule responsabilité ;
- les fonctions prennent des entrées explicites et renvoient des sorties explicites ;
- les lectures et écritures de fichiers sont dans `io/`, jamais dans les fonctions de modèle ;
- le notebook `notebooks/pipeline_modules.ipynb` rejoue le workflow en appelant uniquement ces modules ;
- les comportements réutilisables sont couverts par les tests de `tests/unit_tests/`.

Le lab nomme le package `salaries_prediction` et le dossier `job/`. Ce repo utilise `salary_prediction` et `jobs/`, conformément à la structure du template.

## Tests (section 20)

| Exigence du lab | Test |
| --- | --- |
| Chargement du catalogue | `test_config_loader.py` (6 tests, dont fichier absent et clé manquante) |
| Nettoyage des valeurs manquantes et doublons | `test_preprocessing.py::test_cleaning_removes_missing_and_duplicate_rows` |
| Normalisation des labels | `test_preprocessing.py::test_salary_labels_are_normalized` |
| Rejet des données invalides par le schéma | `test_preprocessing.py::test_schema_rejects_invalid_data` |
| Split reproductible | `test_splitting.py::test_split_is_reproducible` |
| Structure des métriques | `test_evaluation.py::test_metric_output_structure` |
| Service de prédiction | `test_serving.py` (7 tests) |

Résultat : `uv run pytest` donne 28 tests qui passent.

## Model Registry (section 21)

`uv run salary_prediction train` enchaîne :

1. nettoyage, validation, sauvegarde Parquet et Delta ;
2. validation croisée des 3 modèles, puis un run MLflow par modèle ;
3. évaluation du gagnant sur le test set, une seule fois ;
4. enregistrement du pipeline complet (préprocessing + modèle) sous le nom `salary_prediction`, avec l'alias **`staging`** ;
5. contrôles de staging : rechargement depuis le registry, prédictions identiques à celles de l'entraînement (reproductibilité), probabilités valides, F1 au-dessus du seuil `min_f1_for_promotion` du catalogue (0,65) ;
6. si tout passe, l'alias **`champion`** est posé sur la version : c'est elle que sert l'API.

Chaque version porte les tags `dataset_version`, `delta_version`, `git_commit`, `run_id` et une description des limites du modèle (voir `docs/model_card.md`).

## Service de prédiction (section 22)

| Endpoint | Rôle |
| --- | --- |
| `GET /health` | État du service et version servie (`degraded` si aucun modèle n'est chargé) |
| `GET /model` | Métadonnées : nom, version, features, tags de traçabilité |
| `POST /predict` | Prédiction pour 1 à 1 000 personnes : label et probabilité `>50k` |

Exemple :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "records": [{"age": 45, "workclass": "Private", "education_num": 14,
               "marital_status": "Married-civ-spouse", "occupation": "Exec-managerial",
               "relationship": "Husband", "race": "White", "sex": "Male",
               "capital_gain": 15000, "capital_loss": 0, "hours_per_week": 50,
               "native_country": "United-States"}]
}'
```

Réponse : `{"model_name": "salary_prediction", "model_version": "1", "predictions": [{"label": ">50k", "probability_over_50k": 0.9987}]}`

Garanties :

- les types et les bornes sont validés par Pydantic, puis les catégories par le schéma Pandera ;
- une entrée invalide renvoie une erreur 422 avec le détail du problème, et l'absence de modèle renvoie une erreur 503 ;
- le pipeline sauvegardé est seulement appliqué : rien n'est réentraîné pendant une requête ;
- chaque requête est journalisée (méthode, route, statut, durée), et chaque réponse contient la version du modèle.
