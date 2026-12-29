"""Étape 3 : construction des variables explicatives et de la table d'apprentissage.

Unité statistique : un couple (visiteur, produit), daté par sa première
interaction t0. Cible : le visiteur achète-t-il ce produit dans les
LABEL_HORIZON_DAYS jours suivant t0 ?

Garanties anti-fuite :
* variables du couple calculées uniquement sur les événements antérieurs au
  premier achat (et à l'horizon), transactions exclues ;
* variables visiteur et produit « point-in-time » : cumuls strictement
  antérieurs à t0, obtenus par fonctions de fenêtre ;
* propriétés produit : première valeur connue (snapshot le plus ancien) ;
* découpage temporel train / test avec zone tampon.

Entrées  : data/interim/*.parquet
Sorties  : data/processed/item_features.parquet, data/processed/pairs.parquet
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession, Window

from retailrocket import config
from retailrocket.spark import get_spark
from retailrocket.utils import Timer, logger, save_json

LABEL = "label"

# Variables numériques utilisées par les modèles. Les variables de comptage
# fortement asymétriques sont transformées par log1p dans le Pipeline.
COUNT_FEATURES = [
    "p_n_views",
    "p_n_carts",
    "p_n_events",
    "p_n_sessions",
    "p_duration_min",
    "v_prev_events",
    "v_prev_views",
    "v_prev_carts",
    "v_prev_purchases",
    "v_prev_items",
    "v_days_since_first",
    "i_prev_views",
    "i_prev_carts",
    "i_prev_purchases",
    "i_prev_visitors",
]
OTHER_NUMERIC_FEATURES = [
    "p_has_cart",
    "p_min_to_first_cart",
    "v_is_returning",
    "i_cart_rate",
    "i_buy_rate",
    "t0_hour",
    "t0_dow",
    "t0_is_weekend",
    "item_log_price",
    "item_price_missing",
    "item_available",
    "item_cat_depth",
    "item_has_props",
]
CATEGORICAL_FEATURES = ["item_root_cat"]


# ----------------------------------------------------------------------------
# Propriétés des produits
# ----------------------------------------------------------------------------
def category_roots(cats: DataFrame, max_depth: int = 12) -> DataFrame:
    """Pour chaque catégorie : sa catégorie racine et sa profondeur dans l'arbre."""
    parents = cats.select(F.col("categoryid").alias("cur"), F.col("parentid").alias("next"))
    cur = cats.select(
        "categoryid",
        F.col("categoryid").alias("root"),
        F.col("parentid").alias("cur"),
        F.lit(0).alias("depth"),
    )
    for _ in range(max_depth):
        cur = (
            cur.join(F.broadcast(parents), "cur", "left")
            .select(
                "categoryid",
                F.when(F.col("cur").isNotNull(), F.col("cur"))
                .otherwise(F.col("root"))
                .alias("root"),
                F.col("next").alias("cur"),
                (F.col("depth") + F.col("cur").isNotNull().cast("int")).alias("depth"),
            )
            .localCheckpoint()
        )
        if cur.filter(F.col("cur").isNotNull()).isEmpty():
            break
    return cur.select("categoryid", "root", "depth")


def build_item_features(props: DataFrame, cats: DataFrame) -> DataFrame:
    """Catégorie, prix (propriété 790) et disponibilité : première valeur connue."""
    keep = props.filter(F.col("property").isin("categoryid", "790", "available"))
    w = Window.partitionBy("itemid", "property").orderBy("timestamp")
    first_vals = (
        keep.withColumn("rk", F.row_number().over(w))
        .filter(F.col("rk") == 1)
        .groupBy("itemid")
        .pivot("property", ["categoryid", "790", "available"])
        .agg(F.first("value"))
    )
    items = first_vals.select(
        "itemid",
        F.col("categoryid").cast("int").alias("categoryid"),
        # Les valeurs numériques sont préfixées par « n » (ex. n15360.000)
        F.regexp_extract(F.col("790"), r"^n([0-9.]+)", 1).cast("double").alias("price"),
        F.col("available").cast("int").alias("item_available"),
    )
    roots = category_roots(cats)
    return (
        items.join(F.broadcast(roots), "categoryid", "left")
        .withColumn("item_root_cat", F.coalesce(F.col("root").cast("string"), F.lit("unknown")))
        .withColumn("item_cat_depth", F.coalesce(F.col("depth"), F.lit(-1)))
        .drop("root", "depth")
    )


# ----------------------------------------------------------------------------
# Couples (visiteur, produit)
# ----------------------------------------------------------------------------
def add_point_in_time_stats(ev: DataFrame) -> DataFrame:
    """Ajoute à chaque événement les cumuls visiteur et produit strictement antérieurs."""
    is_view = (F.col("event") == "view").cast("int")
    is_cart = (F.col("event") == "addtocart").cast("int")
    is_tx = (F.col("event") == "transaction").cast("int")
    # ordre déterministe en cas d'égalité de timestamp : vue < panier < achat
    ev_order = (
        F.when(F.col("event") == "view", 0).when(F.col("event") == "addtocart", 1).otherwise(2)
    )
    ev = ev.withColumn("is_view", is_view).withColumn("is_cart", is_cart).withColumn("is_tx", is_tx)
    ev = ev.withColumn("ev_order", ev_order)

    w_pair = Window.partitionBy("visitorid", "itemid").orderBy("timestamp", "ev_order")
    ev = ev.withColumn("pair_rank", F.row_number().over(w_pair)).withColumn(
        "first_touch", (F.col("pair_rank") == 1).cast("int")
    )

    before = (Window.unboundedPreceding, -1)
    w_v = Window.partitionBy("visitorid").orderBy("timestamp", "ev_order").rowsBetween(*before)
    w_i = Window.partitionBy("itemid").orderBy("timestamp", "ev_order").rowsBetween(*before)
    return (
        ev.withColumn("v_prev_events", F.count("*").over(w_v))
        .withColumn("v_prev_views", F.coalesce(F.sum("is_view").over(w_v), F.lit(0)))
        .withColumn("v_prev_carts", F.coalesce(F.sum("is_cart").over(w_v), F.lit(0)))
        .withColumn("v_prev_purchases", F.coalesce(F.sum("is_tx").over(w_v), F.lit(0)))
        .withColumn("v_prev_items", F.coalesce(F.sum("first_touch").over(w_v), F.lit(0)))
        .withColumn("v_first_ts", F.min("timestamp").over(w_v))
        .withColumn("i_prev_views", F.coalesce(F.sum("is_view").over(w_i), F.lit(0)))
        .withColumn("i_prev_carts", F.coalesce(F.sum("is_cart").over(w_i), F.lit(0)))
        .withColumn("i_prev_purchases", F.coalesce(F.sum("is_tx").over(w_i), F.lit(0)))
        .withColumn("i_prev_visitors", F.coalesce(F.sum("first_touch").over(w_i), F.lit(0)))
    )


def pair_window_features(ev: DataFrame, horizon_ms: int) -> DataFrame:
    """Cible et variables comportementales du couple sur [t0, coupure)."""
    bounds = ev.groupBy("visitorid", "itemid").agg(
        F.min("timestamp").alias("t0"),
        F.min(F.when(F.col("is_tx") == 1, F.col("timestamp"))).alias("t_buy"),
    )
    bounds = bounds.withColumn(
        LABEL,
        (F.col("t_buy").isNotNull() & (F.col("t_buy") <= F.col("t0") + horizon_ms)).cast("int"),
    ).withColumn(
        "cutoff",
        F.least(F.coalesce(F.col("t_buy"), F.lit(2**62)), F.col("t0") + horizon_ms),
    )

    obs = (
        ev.filter(F.col("is_tx") == 0)
        .select("visitorid", "itemid", "timestamp", "is_view", "is_cart")
        .join(bounds.select("visitorid", "itemid", "cutoff"), ["visitorid", "itemid"])
        .filter(F.col("timestamp") < F.col("cutoff"))
    )
    w = Window.partitionBy("visitorid", "itemid").orderBy("timestamp")
    gap_ms = config.SESSION_GAP_MINUTES * 60_000
    obs = obs.withColumn(
        "new_session",
        F.coalesce(
            ((F.col("timestamp") - F.lag("timestamp").over(w)) > gap_ms).cast("int"), F.lit(1)
        ),
    )
    agg = obs.groupBy("visitorid", "itemid").agg(
        F.sum("is_view").alias("p_n_views"),
        F.sum("is_cart").alias("p_n_carts"),
        F.count("*").alias("p_n_events"),
        F.sum("new_session").alias("p_n_sessions"),
        ((F.max("timestamp") - F.min("timestamp")) / 60_000.0).alias("p_duration_min"),
        F.min(F.when(F.col("is_cart") == 1, F.col("timestamp"))).alias("t_first_cart"),
    )
    return bounds.join(agg, ["visitorid", "itemid"], "left")


def build_pairs(ev: DataFrame, items: DataFrame) -> tuple[DataFrame, dict]:
    stats: dict = {}
    horizon_ms = config.LABEL_HORIZON_DAYS * 86_400_000
    max_ts = ev.agg(F.max("timestamp")).first()[0]

    ev = add_point_in_time_stats(ev).persist()
    first = ev.filter(F.col("pair_rank") == 1).select(
        "visitorid",
        "itemid",
        F.col("event").alias("first_event"),
        "v_prev_events",
        "v_prev_views",
        "v_prev_carts",
        "v_prev_purchases",
        "v_prev_items",
        "v_first_ts",
        "i_prev_views",
        "i_prev_carts",
        "i_prev_purchases",
        "i_prev_visitors",
    )
    win = pair_window_features(ev, horizon_ms)
    pairs = first.join(win, ["visitorid", "itemid"])

    # Couples dont le premier événement est un achat : aucun signal préalable
    # (anomalie de tracking) -> exclus.
    stats["pairs_total"] = pairs.count()
    stats["pairs_first_event_transaction"] = pairs.filter(
        F.col("first_event") == "transaction"
    ).count()
    pairs = pairs.filter(F.col("first_event") != "transaction")

    # Prior global des taux produit, estimé sur la période d'entraînement seulement
    train_end_ms = _date_ms(config.TRAIN_END_DATE)
    prior = (
        ev.filter(F.col("timestamp") < train_end_ms)
        .agg(
            (F.sum("is_cart") / F.sum("is_view")).alias("cart"),
            (F.sum("is_tx") / F.sum("is_view")).alias("buy"),
        )
        .first()
    )
    stats["prior_cart_rate"], stats["prior_buy_rate"] = prior["cart"], prior["buy"]
    a = config.RATE_SMOOTHING
    horizon_min = horizon_ms / 60_000.0
    t0_ts = F.timestamp_millis("t0")

    pairs = (
        pairs.withColumn("p_has_cart", (F.col("p_n_carts") > 0).cast("int"))
        .withColumn(
            "p_min_to_first_cart",
            F.coalesce((F.col("t_first_cart") - F.col("t0")) / 60_000.0, F.lit(horizon_min)),
        )
        .withColumn("v_is_returning", (F.col("v_prev_events") > 0).cast("int"))
        .withColumn(
            "v_days_since_first",
            F.coalesce((F.col("t0") - F.col("v_first_ts")) / 86_400_000.0, F.lit(0.0)),
        )
        .withColumn(
            "i_cart_rate", (F.col("i_prev_carts") + a * prior["cart"]) / (F.col("i_prev_views") + a)
        )
        .withColumn(
            "i_buy_rate",
            (F.col("i_prev_purchases") + a * prior["buy"]) / (F.col("i_prev_views") + a),
        )
        .withColumn("t0_ts", t0_ts)
        .withColumn("t0_hour", F.hour(t0_ts))
        .withColumn("t0_dow", F.dayofweek(t0_ts))
        .withColumn("t0_is_weekend", F.col("t0_dow").isin(1, 7).cast("int"))
    )

    pairs = (
        pairs.join(items, "itemid", "left")
        .withColumn("item_has_props", F.col("item_root_cat").isNotNull().cast("int"))
        .withColumn("item_price_missing", F.col("price").isNull().cast("int"))
        .withColumn("item_log_price", F.coalesce(F.log1p("price"), F.lit(0.0)))
        .withColumn("item_available", F.coalesce(F.col("item_available"), F.lit(-1)))
        .withColumn("item_cat_depth", F.coalesce(F.col("item_cat_depth"), F.lit(-1)))
        .withColumn("item_root_cat", F.coalesce(F.col("item_root_cat"), F.lit("unknown")))
    )

    # Découpage temporel
    test_start_ms = _date_ms(config.TEST_START_DATE)
    test_end_ms = max_ts - horizon_ms
    pairs = pairs.withColumn(
        "split",
        F.when(F.col("t0") < train_end_ms, "train")
        .when((F.col("t0") >= test_start_ms) & (F.col("t0") < test_end_ms), "test")
        .otherwise("excluded"),
    )
    stats["test_end_utc"] = datetime.fromtimestamp(test_end_ms / 1000, tz=UTC).isoformat()

    cols = (
        ["visitorid", "itemid", "t0", "t0_ts", "t_buy", "categoryid", "price", "split", LABEL]
        + COUNT_FEATURES
        + OTHER_NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )
    return pairs.select(*cols), stats


def _date_ms(d: str) -> int:
    return int(datetime.fromisoformat(d).replace(tzinfo=UTC).timestamp() * 1000)


def run(spark: SparkSession) -> dict:
    ev = spark.read.parquet(str(config.EVENTS_PARQUET)).drop("month")
    props = spark.read.parquet(str(config.ITEM_PROPS_PARQUET))
    cats = spark.read.parquet(str(config.CATEGORY_TREE_PARQUET))

    with Timer("item_features"):
        items = build_item_features(props, cats)
        items.write.mode("overwrite").parquet(str(config.ITEM_FEATURES_PARQUET))
    items = spark.read.parquet(str(config.ITEM_FEATURES_PARQUET))

    with Timer("pairs"):
        pairs, stats = build_pairs(ev, items)
        pairs.write.mode("overwrite").partitionBy("split").parquet(str(config.PAIRS_PARQUET))

    pairs = spark.read.parquet(str(config.PAIRS_PARQUET))
    split_stats = (
        pairs.groupBy("split")
        .agg(F.count("*").alias("n"), F.sum(LABEL).alias("pos"))
        .withColumn("pos_rate", F.col("pos") / F.col("n"))
        .collect()
    )
    stats["splits"] = {r["split"]: r.asDict() for r in split_stats}
    stats["n_items_with_props"] = items.count()
    save_json(stats, config.METRICS_DIR / "features_stats.json")
    logger.info("Statistiques : %s", stats)
    return stats


def main() -> None:
    argparse.ArgumentParser(description="Construction de la table d'apprentissage").parse_args()
    spark = get_spark("rr-features")
    try:
        run(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
