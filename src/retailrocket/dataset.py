"""Étape 2–3 : collecte, contrôle qualité et nettoyage des données brutes.

Entrées  : data/raw/*.csv (téléchargés depuis Kaggle si absents)
Sorties  : data/interim/{events,item_properties,category_tree}.parquet
           reports/metrics/data_quality.json

Usage :
    uv run rr-download     # télécharge et décompresse l'archive Kaggle
    uv run rr-dataset      # contrôle qualité + nettoyage + écriture Parquet
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import IntegerType, LongType, StringType, StructField, StructType

from retailrocket import config
from retailrocket.spark import get_spark
from retailrocket.utils import Timer, logger, save_json

# Visiteurs dont l'activité totale dépasse ce seuil : comportements atypiques
# (robots, revendeurs professionnels) exclus de l'étude.
MAX_EVENTS_PER_VISITOR = 1000

EVENTS_SCHEMA = StructType(
    [
        StructField("timestamp", LongType(), True),
        StructField("visitorid", IntegerType(), True),
        StructField("event", StringType(), True),
        StructField("itemid", IntegerType(), True),
        StructField("transactionid", IntegerType(), True),
    ]
)
PROPS_SCHEMA = StructType(
    [
        StructField("timestamp", LongType(), True),
        StructField("itemid", IntegerType(), True),
        StructField("property", StringType(), True),
        StructField("value", StringType(), True),
    ]
)
CATEGORY_SCHEMA = StructType(
    [
        StructField("categoryid", IntegerType(), True),
        StructField("parentid", IntegerType(), True),
    ]
)


# ----------------------------------------------------------------------------
# Téléchargement
# ----------------------------------------------------------------------------
def download(force: bool = False) -> None:
    """Télécharge l'archive publique Kaggle et la décompresse dans data/raw."""
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    missing = [f for f in config.RAW_FILES if not (config.RAW_DATA_DIR / f).exists()]
    if not missing and not force:
        logger.info("Données brutes déjà présentes dans %s", config.RAW_DATA_DIR)
        return
    archive = config.RAW_DATA_DIR / "ecommerce-dataset.zip"
    if force or not archive.exists():
        logger.info("Téléchargement de %s ...", config.KAGGLE_DATASET_URL)
        urllib.request.urlretrieve(config.KAGGLE_DATASET_URL, archive)
    logger.info("Décompression de %s", archive)
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if name in config.RAW_FILES:
                zf.extract(name, config.RAW_DATA_DIR)


def download_main() -> None:
    parser = argparse.ArgumentParser(description=download.__doc__)
    parser.add_argument("--force", action="store_true")
    download(parser.parse_args().force)


# ----------------------------------------------------------------------------
# Lecture brute
# ----------------------------------------------------------------------------
def read_raw(spark: SparkSession) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Lit les CSV bruts avec un schéma explicite.

    Un schéma fourni évite l'inférence (une passe complète sur ~2,7 M lignes
    d'événements et ~20 M lignes de propriétés) et garantit les types : un
    champ mal formé devient NULL au lieu de faire basculer la colonne en texte.
    Les propriétés sont réparties sur deux fichiers, lus en un seul DataFrame.
    """
    raw = config.RAW_DATA_DIR
    events = spark.read.csv(str(raw / "events.csv"), header=True, schema=EVENTS_SCHEMA)
    props = spark.read.csv(
        [str(raw / "item_properties_part1.csv"), str(raw / "item_properties_part2.csv")],
        header=True,
        schema=PROPS_SCHEMA,
    )
    cats = spark.read.csv(str(raw / "category_tree.csv"), header=True, schema=CATEGORY_SCHEMA)
    return events, props, cats


def null_counts(df: DataFrame) -> dict[str, int]:
    """Nombre de valeurs nulles par colonne, calculé en une seule agrégation."""
    row = df.select([F.sum(F.col(c).isNull().cast("long")).alias(c) for c in df.columns]).first()
    return {c: int(row[c] or 0) for c in df.columns}


# ----------------------------------------------------------------------------
# Nettoyage
# ----------------------------------------------------------------------------
def clean_events(events: DataFrame, quality: dict) -> DataFrame:
    """Nettoie le journal d'événements et consigne chaque étape dans `quality`.

    Chaque étape compte ce qu'elle retire : le rapport de qualité
    (data_quality.json) documente ainsi toutes les décisions de nettoyage.
    """
    q: dict = {}
    q["raw_rows"] = events.count()
    q["null_counts"] = null_counts(events)
    q["raw_events_by_type"] = {
        r["event"]: r["count"] for r in events.groupBy("event").count().collect()
    }

    # 1. Lignes invalides (clé manquante, type d'événement inconnu)
    valid = events.dropna(subset=["timestamp", "visitorid", "event", "itemid"]).filter(
        F.col("event").isin("view", "addtocart", "transaction")
    )
    q["invalid_rows"] = q["raw_rows"] - valid.count()

    # 2. Doublons exacts
    dedup = valid.dropDuplicates()
    n_dedup = dedup.count()
    q["exact_duplicates"] = q["raw_rows"] - q["invalid_rows"] - n_dedup

    # 3. Cohérence transactionid <-> event
    q["transaction_without_id"] = dedup.filter(
        (F.col("event") == "transaction") & F.col("transactionid").isNull()
    ).count()
    q["non_transaction_with_id"] = dedup.filter(
        (F.col("event") != "transaction") & F.col("transactionid").isNotNull()
    ).count()

    # 4. Valeurs aberrantes : visiteurs hyper-actifs
    per_visitor = dedup.groupBy("visitorid").agg(
        F.count("*").alias("n_events"),
        F.sum((F.col("event") == "transaction").cast("int")).alias("n_tx"),
    )
    quant = per_visitor.select(
        F.percentile_approx("n_events", [0.5, 0.9, 0.99, 0.999], 100000).alias("q"),
        F.max("n_events").alias("max"),
    ).first()
    q["events_per_visitor_quantiles"] = dict(
        zip(["p50", "p90", "p99", "p99.9"], quant["q"], strict=True)
    )
    q["events_per_visitor_max"] = quant["max"]
    outliers = per_visitor.filter(F.col("n_events") > MAX_EVENTS_PER_VISITOR)
    o = outliers.agg(
        F.count("*").alias("visitors"), F.sum("n_events").alias("events"), F.sum("n_tx").alias("tx")
    ).first()
    q["outlier_threshold_events"] = MAX_EVENTS_PER_VISITOR
    q["outlier_visitors"] = int(o["visitors"])
    q["outlier_events_removed"] = int(o["events"] or 0)
    q["outlier_transactions_removed"] = int(o["tx"] or 0)

    # left_anti : garde les événements dont le visiteur N'EST PAS dans la liste
    # des visiteurs aberrants. Cette liste est petite (quelques dizaines d'ids) :
    # broadcast la copie sur chaque exécuteur et évite un shuffle des événements.
    # On ajoute aussi `ts` (horodatage lisible) et `event_date` (jour UTC).
    clean = (
        dedup.join(F.broadcast(outliers.select("visitorid")), "visitorid", "left_anti")
        .withColumn("ts", F.timestamp_millis("timestamp"))
        .withColumn("event_date", F.to_date("ts"))
        .select("timestamp", "ts", "event_date", "visitorid", "itemid", "event", "transactionid")
    )
    q["clean_rows"] = clean.count()
    fmt = "yyyy-MM-dd HH:mm:ss"
    rng = clean.agg(
        F.date_format(F.min("ts"), fmt).alias("min"), F.date_format(F.max("ts"), fmt).alias("max")
    ).first()
    q["period_utc"] = [rng["min"], rng["max"]]
    quality["events"] = q
    return clean


def clean_item_properties(props: DataFrame, quality: dict) -> DataFrame:
    """Propriétés produit : lignes sans clé retirées, doublons exacts supprimés."""
    q: dict = {}
    q["raw_rows"] = props.count()
    q["null_counts"] = null_counts(props)
    valid = props.dropna(subset=["timestamp", "itemid", "property"])
    dedup = valid.dropDuplicates()
    q["exact_duplicates"] = valid.count() - dedup.count()
    q["distinct_items"] = dedup.select("itemid").distinct().count()
    q["distinct_properties"] = dedup.select("property").distinct().count()
    clean = dedup.withColumn("ts", F.timestamp_millis("timestamp"))
    q["clean_rows"] = clean.count()
    quality["item_properties"] = q
    return clean


def clean_category_tree(cats: DataFrame, quality: dict) -> DataFrame:
    """Arbre des catégories : une ligne par catégorie (parentid NULL = racine)."""
    q = {
        "rows": cats.count(),
        "roots": cats.filter(F.col("parentid").isNull()).count(),
        "null_counts": null_counts(cats),
    }
    clean = cats.dropna(subset=["categoryid"]).dropDuplicates(["categoryid"])
    q["clean_rows"] = clean.count()
    quality["category_tree"] = q
    return clean


def run(spark: SparkSession) -> dict:
    """Pipeline complet : téléchargement si besoin, nettoyage, écriture Parquet."""
    download()
    events, props, cats = read_raw(spark)
    quality: dict = {}
    config.INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)

    with Timer("events"):
        ev = clean_events(events, quality)
        # Partitionnement par mois : lectures sélectives sur une période donnée
        (
            ev.withColumn("month", F.date_format("event_date", "yyyy-MM"))
            .repartition("month")
            .write.mode("overwrite")
            .partitionBy("month")
            .parquet(str(config.EVENTS_PARQUET))
        )
    with Timer("item_properties"):
        pr = clean_item_properties(props, quality)
        # Repartition par itemid : les lectures suivantes regroupent par produit
        pr.repartition(16, "itemid").write.mode("overwrite").parquet(str(config.ITEM_PROPS_PARQUET))
    with Timer("category_tree"):
        ct = clean_category_tree(cats, quality)
        # Table minuscule (~1 700 lignes) : un seul fichier suffit
        ct.coalesce(1).write.mode("overwrite").parquet(str(config.CATEGORY_TREE_PARQUET))

    save_json(quality, config.METRICS_DIR / "data_quality.json")
    logger.info("Qualité des données :\n%s", json.dumps(quality, indent=2, default=str))
    return quality


def main() -> None:
    argparse.ArgumentParser(description="Nettoyage des données brutes -> Parquet").parse_args()
    spark = get_spark("rr-dataset")
    try:
        run(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
