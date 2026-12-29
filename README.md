# Prédiction de l'intention d'achat — Retailrocket (PySpark / Spark MLlib)

Projet du module **Algorithmes pour le Big Data** (M2 Big Data).

**Problème.** Sur un site e-commerce, seul ~1 couple (visiteur, produit) sur 125 aboutit
à un achat. On cherche à prédire, à partir du parcours de navigation, si un visiteur
**achètera un produit avec lequel il a interagi dans les 7 jours suivant sa première
interaction**. Le score sert à prioriser les relances (e-mails, retargeting) et
à classer les recommandations.

- **Tâche** : classification binaire très déséquilibrée (0,8 % de positifs).
- **Indicateur principal** : aire sous la courbe précision-rappel (**AUC-PR**), adaptée au
  déséquilibre ; complétée par AUC-ROC, précision, rappel, F1, précision@k et temps d'entraînement.
- **Méthodes** : régression logistique, forêt aléatoire, gradient-boosted trees (Spark MLlib, Pipelines,
  `CrossValidator` / `TrainValidationSplit`), comparées à deux baselines (classe majoritaire,
  règle « produit ajouté au panier »).

Le rapport complet est dans [`reports/rapport.pdf`](reports/rapport.pdf).
Le support de présentation (15 diapositives) est dans [`reports/presentation.pdf`](reports/presentation.pdf)
(version PowerPoint : `reports/presentation.pptx`).
L'architecture du code et les explications détaillées des parties clés (variables
sans fuite, réglage, métriques distribuées) sont dans [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Données

[Retailrocket Recommender System Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)
(Kaggle, licence CC BY-NC-SA 4.0) — **≈ 1 Go de CSV bruts** :

| Fichier | Lignes | Contenu |
|---|---|---|
| `events.csv` | 2 756 101 | vues, ajouts au panier, achats (mai → sept. 2015) |
| `item_properties_part{1,2}.csv` | 20 275 902 | historique des propriétés produits (catégorie, prix, disponibilité…) |
| `category_tree.csv` | 1 669 | arbre des catégories |

## Prérequis

- [uv](https://docs.astral.sh/uv/) (gestionnaire de paquets Python), Python ≥ 3.11
- **Java 17 ou 21** (requis par PySpark 4). Si `JAVA_HOME` n'est pas défini, le code cherche
  automatiquement un JDK Homebrew (`brew install openjdk@21`) ou `/usr/libexec/java_home`.
- ~3 Go d'espace disque, 8 Go de RAM conseillés.

## Relancer le projet

```bash
uv sync                 # environnement + dépendances (pyspark, matplotlib)
make all                # pipeline complet (≈ 30 min sur un portable 14 cœurs)
make report             # (optionnel) recompile reports/rapport.pdf
```

ou étape par étape :

| Étape | Commande | Sorties |
|---|---|---|
| 1. Téléchargement | `uv run rr-download` | `data/raw/*.csv` (API publique Kaggle, sans compte) |
| 2. Qualité + nettoyage | `uv run rr-dataset` | `data/interim/*.parquet`, `reports/metrics/data_quality.json` |
| 3. Variables | `uv run rr-features` | `data/processed/pairs.parquet`, `reports/metrics/features_stats.json` |
| 4. Exploration | `uv run rr-eda` | `reports/figures/eda_*.png`, `reports/metrics/eda_stats.json` |
| 5. Entraînement | `uv run rr-train` | `models/{logreg,rf,gbt}/`, `reports/metrics/train_*.json` |
| 6. Évaluation | `uv run rr-evaluate` | `reports/metrics/test_metrics.json`, `results.md`, `reports/figures/eval_*.png` |

Options utiles : `uv run rr-train --models gbt --sample 0.1` (test rapide),
variables d'environnement `SPARK_MASTER` (défaut `local[*]`), `SPARK_DRIVER_MEMORY` (défaut `8g`).
Tests : `make test`. Lint : `make lint`.

## Organisation (inspirée de Cookiecutter Data Science)

```
├── Makefile                 <- commandes du pipeline
├── pyproject.toml / uv.lock <- dépendances (verrouillées)
├── data/
│   ├── raw/                 <- CSV Kaggle (immuables)
│   ├── interim/             <- Parquet nettoyés (events partitionné par mois)
│   └── processed/           <- table d'apprentissage (pairs, partitionnée par split)
├── docs/ARCHITECTURE.md     <- architecture du code, explications détaillées
├── models/                  <- PipelineModel Spark sérialisés
├── reports/
│   ├── figures/             <- figures générées
│   ├── metrics/             <- métriques JSON / Markdown
│   ├── rapport.typ          <- source du rapport (Typst)
│   ├── rapport.pdf          <- rapport final
│   └── presentation.pdf/.pptx <- support de présentation
├── src/retailrocket/
│   ├── config.py            <- chemins et paramètres (horizon, dates de découpage…)
│   ├── spark.py             <- SparkSession
│   ├── dataset.py           <- téléchargement, contrôle qualité, nettoyage
│   ├── features.py          <- variables point-in-time + cible + découpage temporel
│   ├── eda.py               <- analyse exploratoire
│   ├── plots.py             <- style graphique
│   └── modeling/
│       ├── pipelines.py     <- Pipelines MLlib et grilles d'hyperparamètres
│       ├── metrics.py       <- métriques distribuées (PR, ROC, AP, F1, P@k)
│       ├── train.py         <- réglage (CV / TVS), seuil, sauvegarde
│       └── evaluate.py      <- comparaison sur le test, importance, erreurs
└── tests/                   <- tests unitaires (anti-fuite, métriques)
```

## Choix méthodologiques clés

- **Pas de fuite d'information** : variables du couple calculées sur les événements
  *antérieurs au premier achat* ; historique visiteur et popularité produit calculés
  *strictement avant* la première interaction (fonctions de fenêtre Spark) ; propriétés
  produit = première valeur connue.
- **Découpage temporel** : apprentissage sur les couples démarrant avant le 15/08/2015,
  test sur ceux démarrant du 22/08 au 11/09/2015 (zone tampon de 7 jours = horizon de la cible).
- **Seuil de décision** choisi sur un jeu de validation (15 % du train), jamais sur le test.
- **pandas n'est pas utilisé** : tous les calculs sont faits avec Spark ; seuls des agrégats
  de petite taille sont rapatriés (`collect`) pour les figures.
