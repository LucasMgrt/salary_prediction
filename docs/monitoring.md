# Monitoring | salary_prediction (section 23)

| Domaine | Mesure | Comment | Seuil d'alerte proposé |
| --- | --- | --- | --- |
| Qualité des données | Valeurs manquantes, catégories invalides | Schéma Pandera de `serving/predictor.py`, taux de réponses 422 | Plus de 1 % de requêtes 422 sur une journée |
| Dérive des données | Changement de distribution des features | PSI sur les numériques (`age`, `hours-per-week`...), test du χ² sur les catégorielles, par rapport au train | PSI > 0,2 sur une feature |
| Dérive des prédictions | Part des prédictions `>50k` | Compteur dans les logs de `/predict` | Écart de plus de 5 points avec les 24,9 % du train |
| Qualité du modèle | Accuracy, précision, rappel, F1 | Recalcul dès que les vrais labels sont disponibles, avec `jobs/evaluation.py` | F1 < 0,65 (seuil de promotion du catalogue) |
| Santé du système | Latence, erreurs, disponibilité | Logs de requêtes (durée en ms, statut), `GET /health` sondé régulièrement | p95 > 300 ms, taux de 5xx > 0,5 %, `/health` en `degraded` |
| Traçabilité | Version du modèle, version des données, commit | `GET /model`, tags du Model Registry, `model_version` dans chaque réponse | Version servie différente de l'alias `champion` |

## Que faire en cas d'alerte

1. **Données invalides** : vérifier la source en amont avant de toucher au modèle.
2. **Dérive confirmée** : récupérer de nouvelles données étiquetées, relancer `uv run salary_prediction train`. La nouvelle version passe en `staging` et ne devient `champion` que si les contrôles passent.
3. **Régression après mise à jour** : remettre l'alias `champion` sur la version précédente dans MLflow (retour arrière immédiat, sans redéploiement).
