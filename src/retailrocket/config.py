"""Chemins et paramètres globaux du projet."""

from __future__ import annotations

import os
from pathlib import Path

PROJ_ROOT = Path(os.environ.get("RR_PROJ_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJ_ROOT / "models"
REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset"
)
RAW_FILES = [
    "events.csv",
    "item_properties_part1.csv",
    "item_properties_part2.csv",
    "category_tree.csv",
]

# Parquet intermédiaires (données nettoyées)
EVENTS_PARQUET = INTERIM_DATA_DIR / "events.parquet"
ITEM_PROPS_PARQUET = INTERIM_DATA_DIR / "item_properties.parquet"
CATEGORY_TREE_PARQUET = INTERIM_DATA_DIR / "category_tree.parquet"

# Parquet finaux (table d'apprentissage)
ITEM_FEATURES_PARQUET = PROCESSED_DATA_DIR / "item_features.parquet"
PAIRS_PARQUET = PROCESSED_DATA_DIR / "pairs.parquet"

# --- Paramètres de la tâche ---------------------------------------------------
SEED = 42
# Horizon de conversion : un couple (visiteur, produit) est positif s'il y a un
# achat dans les LABEL_HORIZON_DAYS jours qui suivent la première interaction.
LABEL_HORIZON_DAYS = 7
# Découpage temporel (dates UTC, sur la date de première interaction t0) :
#   train : t0 <  TRAIN_END_DATE
#   (zone tampon de LABEL_HORIZON_DAYS jours : les étiquettes du train sont
#    entièrement connues avant le début du test -> aucune fuite temporelle)
#   test  : TEST_START_DATE <= t0 < fin des données - LABEL_HORIZON_DAYS
#   (les couples trop récents ont une étiquette non observable en entier)
TRAIN_END_DATE = "2015-08-15"
TEST_START_DATE = "2015-08-22"
# Une nouvelle session commence après 30 min d'inactivité.
SESSION_GAP_MINUTES = 30
# Lissage bayésien des taux de conversion des produits (pseudo-observations).
RATE_SMOOTHING = 20.0
