# Model card | salary_prediction

## Résumé

| Élément | Valeur |
| --- | --- |
| Tâche | Classification binaire : revenu annuel `<=50k` ou `>50k` (USD) |
| Modèle retenu | `HistGradientBoostingClassifier` dans un pipeline scikit-learn (StandardScaler + OneHotEncoder) |
| Données | UCI Census Income (Adult), 1994, 30 139 lignes après nettoyage |
| Split | 80 / 20 stratifié, seed 42 (24 111 train, 6 028 test) |
| Sélection | F1 sur `>50k`, validation croisée stratifiée à 5 folds sur le train |
| Registry | `salary_prediction`, alias `staging` puis `champion` après contrôles |

## Performances

| Modèle | F1 CV | Précision CV | Rappel CV | Accuracy CV |
| --- | --- | --- | --- | --- |
| **HistGradientBoosting** | **0,7145 ± 0,003** | 0,775 | 0,663 | 0,868 |
| Random Forest | 0,6876 ± 0,011 | 0,776 | 0,618 | 0,860 |
| Régression logistique | 0,6655 ± 0,010 | 0,734 | 0,609 | 0,848 |

Test set (utilisé une seule fois) : F1 **0,7088**, précision 0,768, rappel 0,658, accuracy 0,865. Matrice de confusion : 988 `>50k` détectés, 513 manqués, 299 faux positifs sur 4 527 `<=50k`.

## Usage prévu

Estimer une tranche de revenu pour trier ou cibler une population (marketing, études). Le modèle n'est pas destiné à décider seul pour un individu.

## Limites

- **Données anciennes** : recensement de 1994, revenus non corrigés de l'inflation. Le seuil de 50 000 USD n'a plus le même sens aujourd'hui.
- **Population** : données américaines, avec près de 90 % de personnes nées aux États-Unis. Les autres pays sont très peu représentés.
- **Lignes supprimées** : les 7,4 % de lignes contenant `?` ont été retirées. Les personnes sans emploi déclaré (`workclass` ou `occupation` inconnus) sont donc sous-représentées.
- **Attributs sensibles** : `race` et `sex` font partie des features. Le modèle peut reproduire des biais historiques, et un audit d'équité est nécessaire avant tout usage sur des personnes (crédit, recrutement).
- **Rappel limité** : au seuil de 0,5, environ un haut revenu sur trois est manqué.
- **Valeurs plafonnées** : `capital-gain` = 99 999 et `hours-per-week` = 99 sont des codes plafonds du recensement.

## Traçabilité

Chaque version enregistrée porte : `dataset_version` (SHA-256 du CSV brut), `delta_version`, `git_commit`, `git_dirty`, `run_id` et `staging_checks = passed`.
