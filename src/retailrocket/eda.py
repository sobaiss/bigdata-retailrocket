"""Étape 3 : analyse exploratoire (statistiques, distributions, déséquilibre).

Tous les calculs sont faits avec Spark ; seuls des agrégats de petite taille
sont rapatriés pour tracer les figures (reports/figures/eda_*.png).
Statistiques : reports/metrics/eda_stats.json

Usage : uv run rr-eda
"""

from __future__ import annotations

import argparse

import matplotlib.dates as mdates
import pyspark.sql.functions as F
from matplotlib.ticker import FuncFormatter, PercentFormatter

from retailrocket import config
from retailrocket.features import LABEL
from retailrocket.plots import NEUTRAL, SEQ, SERIES, TEXT_2, fmt_thousands, new_fig, save
from retailrocket.spark import get_spark
from retailrocket.utils import logger, save_json


def events_overview(ev, stats):
    """Volumes globaux, entonnoir vue -> panier -> achat, figure par type."""
    by_type = {r["event"]: r["count"] for r in ev.groupBy("event").count().collect()}
    stats["events_by_type"] = by_type
    stats["n_events"] = sum(by_type.values())
    stats["n_visitors"] = ev.select("visitorid").distinct().count()
    stats["n_items"] = ev.select("itemid").distinct().count()
    stats["n_transactions"] = (
        ev.filter("event='transaction'").select("transactionid").distinct().count()
    )

    # Entonnoir de conversion au niveau visiteur
    vf = ev.groupBy("visitorid").agg(
        F.max((F.col("event") == "view").cast("int")).alias("v"),
        F.max((F.col("event") == "addtocart").cast("int")).alias("c"),
        F.max((F.col("event") == "transaction").cast("int")).alias("t"),
    )
    f = vf.agg(F.count("*").alias("all"), F.sum("c").alias("c"), F.sum("t").alias("t")).first()
    stats["visitors_funnel"] = {"visitors": f["all"], "with_cart": f["c"], "with_purchase": f["t"]}

    # Fig. 1 : volume par type d'événement (échelle log : 3 ordres de grandeur)
    order = ["view", "addtocart", "transaction"]
    labels = ["Vues", "Ajouts au panier", "Achats"]
    vals = [by_type[k] for k in order]
    fig, ax = new_fig(6, 3)
    bars = ax.barh(labels[::-1], vals[::-1], color=SERIES[0], height=0.55)
    ax.set_xscale("log")
    ax.set_xlim(1e4, 1e7)
    for b, v in zip(bars, vals[::-1], strict=True):
        ax.text(
            v * 1.15,
            b.get_y() + b.get_height() / 2,
            f"{v:,}".replace(",", " "),
            va="center",
            color=TEXT_2,
        )
    pct_cart, pct_tx = vals[1] / vals[0], vals[2] / vals[0]
    ax.set_title(f"Événements par type (panier = {pct_cart:.1%} des vues, achat = {pct_tx:.2%})")
    ax.set_xlabel("Nombre d'événements (échelle log)")
    ax.grid(axis="y", visible=False)
    save(fig, "eda_events_by_type")


def daily_activity(ev, stats):
    """Séries quotidiennes par type d'événement, avec la zone tampon du découpage."""
    daily = (
        ev.groupBy("event_date")
        .agg(
            F.sum((F.col("event") == "view").cast("int")).alias("view"),
            F.sum((F.col("event") == "addtocart").cast("int")).alias("cart"),
            F.sum((F.col("event") == "transaction").cast("int")).alias("tx"),
        )
        .orderBy("event_date")
        .collect()
    )
    days = [r["event_date"] for r in daily]
    fig, axes = new_fig(9, 5.5, nrows=3, sharex=True)
    for ax, key, lab, col in zip(
        axes,
        ["view", "cart", "tx"],
        ["Vues", "Ajouts au panier", "Achats"],
        SERIES[:3],
        strict=True,
    ):
        ax.plot(days, [r[key] for r in daily], color=col, linewidth=1.5)
        ax.set_ylabel(lab)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_thousands))
        ax.set_ylim(bottom=0)
    import datetime as dt

    for ax in axes:
        ax.axvspan(
            dt.date.fromisoformat(config.TRAIN_END_DATE),
            dt.date.fromisoformat(config.TEST_START_DATE),
            color="#efefef",
            zorder=0,
        )
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].set_title("Activité quotidienne (zone grise : tampon entre apprentissage et test)")
    save(fig, "eda_daily_activity")
    stats["days"] = len(days)


def hourly_patterns(ev, stats):
    """Volume de vues et taux d'achat par heure de la journée (UTC)."""
    h = (
        ev.withColumn("h", F.hour("ts"))
        .groupBy("h")
        .agg(
            F.sum((F.col("event") == "view").cast("int")).alias("view"),
            F.sum((F.col("event") == "transaction").cast("int")).alias("tx"),
        )
        .orderBy("h")
        .collect()
    )
    hours = [r["h"] for r in h]
    fig, axes = new_fig(9, 3.2, ncols=2)
    axes[0].bar(hours, [r["view"] for r in h], color=SERIES[0], width=0.7)
    axes[0].set_title("Vues par heure (UTC)")
    axes[0].yaxis.set_major_formatter(FuncFormatter(fmt_thousands))
    axes[1].bar(hours, [r["tx"] / r["view"] for r in h], color=SERIES[0], width=0.7)
    axes[1].set_title("Taux achats / vues par heure (UTC)")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    for ax in axes:
        ax.set_xlabel("Heure")
        ax.grid(axis="x", visible=False)
    save(fig, "eda_hourly")


def visitor_item_distributions(ev, stats):
    """Activité des visiteurs (loi de puissance) et concentration des vues produits."""
    per_v = ev.groupBy("visitorid").agg(F.count("*").alias("n"))
    per_i = ev.filter("event='view'").groupBy("itemid").agg(F.count("*").alias("n"))
    qv = per_v.select(F.percentile_approx("n", [0.5, 0.75, 0.9, 0.99], 100000)).first()[0]
    qi = per_i.select(F.percentile_approx("n", [0.5, 0.75, 0.9, 0.99], 100000)).first()[0]
    stats["events_per_visitor_quantiles"] = dict(zip(["p50", "p75", "p90", "p99"], qv, strict=True))
    stats["views_per_item_quantiles"] = dict(zip(["p50", "p75", "p90", "p99"], qi, strict=True))
    stats["visitors_single_event_share"] = per_v.filter("n = 1").count() / per_v.count()

    # Distribution (log-log) du nombre d'événements par visiteur
    hv = per_v.groupBy("n").count().orderBy("n").collect()
    # Courbe de concentration des vues sur les produits. On rapatrie un seul
    # entier par produit vu (moins de 235 000 valeurs) : la somme cumulée se fait ensuite
    # en Python, ce qui reste léger.
    items_sorted = per_i.orderBy(F.desc("n")).select("n").collect()
    counts = [r["n"] for r in items_sorted]
    total = sum(counts)
    cum, acc = [], 0
    for c in counts:
        acc += c
        cum.append(acc / total)
    n_items = len(counts)
    top10 = cum[int(0.1 * n_items) - 1]
    top1 = cum[int(0.01 * n_items) - 1]
    stats["views_share_top1pct_items"] = top1
    stats["views_share_top10pct_items"] = top10

    fig, axes = new_fig(10, 3.6, ncols=2)
    axes[0].scatter([r["n"] for r in hv], [r["count"] for r in hv], s=10, color=SERIES[0])
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Nombre d'événements du visiteur")
    axes[0].set_ylabel("Nombre de visiteurs")
    axes[0].set_title(
        f"Activité des visiteurs ({stats['visitors_single_event_share']:.0%} : 1 seul événement)"
    )
    step = max(1, n_items // 2000)
    xs = [(i + 1) / n_items for i in range(0, n_items, step)]
    axes[1].plot(xs, cum[::step], color=SERIES[0])
    axes[1].plot([0, 1], [0, 1], color=NEUTRAL, linewidth=1, linestyle="--")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].set_xlabel("Part des produits (les plus vus d'abord)")
    axes[1].set_ylabel("Part cumulée des vues")
    axes[1].set_title(f"Longue traîne : 10 % des produits = {top10:.0%} des vues")
    save(fig, "eda_long_tail")


def time_to_purchase(ev, stats):
    """Délai entre la 1re interaction d'un couple et son achat (justifie l'horizon de 7 j)."""
    pairs = (
        ev.groupBy("visitorid", "itemid")
        .agg(
            F.min("timestamp").alias("t0"),
            F.min(F.when(F.col("event") == "transaction", F.col("timestamp"))).alias("tb"),
        )
        .filter("tb is not null")
    )
    hours = pairs.select(((F.col("tb") - F.col("t0")) / 3_600_000.0).alias("h"))
    q = hours.select(F.percentile_approx("h", [0.5, 0.75, 0.9, 0.95, 0.99], 100000)).first()[0]
    stats["time_to_purchase_hours_quantiles"] = dict(
        zip(["p50", "p75", "p90", "p95", "p99"], q, strict=True)
    )
    stats["share_purchases_within_7d"] = hours.filter(F.col("h") <= 24 * 7).count() / hours.count()
    # Histogramme en échelle log : case b = floor(4·log10(minutes)), soit 4 cases
    # par décade. greatest(·, 0.1) évite log10(0) pour un achat immédiat.
    hist = (
        hours.select(F.floor(F.log10(F.greatest(F.col("h") * 60, F.lit(0.1))) * 4).alias("b"))
        .groupBy("b")
        .count()
        .orderBy("b")
        .collect()
    )
    fig, ax = new_fig(7, 3.5)
    xs = [10 ** (r["b"] / 4) for r in hist]
    widths = [10 ** ((r["b"] + 1) / 4) - 10 ** (r["b"] / 4) for r in hist]
    ax.bar(
        xs,
        [r["count"] for r in hist],
        width=widths,
        align="edge",
        color=SERIES[0],
        edgecolor="white",
        linewidth=1,
    )
    ax.set_xscale("log")
    for minutes, lab in [(60, "1 h"), (1440, "1 j"), (10080, "7 j")]:
        ax.axvline(minutes, color=NEUTRAL, linestyle="--", linewidth=1)
        ax.text(minutes * 1.08, ax.get_ylim()[1] * 0.92, lab, color=TEXT_2)
    ax.set_xlabel("Délai entre la 1re interaction et l'achat (minutes, échelle log)")
    ax.set_ylabel("Couples achetés")
    ax.set_title(
        f"Délai d'achat : médiane {q[0] * 60:.0f} min, "
        f"{stats['share_purchases_within_7d']:.0%} sous 7 jours"
    )
    ax.grid(axis="x", visible=False)
    save(fig, "eda_time_to_purchase")


def pairs_analysis(pairs, stats):
    """Taux d'achat des couples selon quelques variables clés, et déséquilibre.

    Calculé sur le train uniquement, pour ne rien apprendre du test.
    """
    splits = (
        pairs.groupBy("split").agg(F.count("*").alias("n"), F.sum(LABEL).alias("pos")).collect()
    )
    stats["pairs_by_split"] = {
        r["split"]: {"n": r["n"], "pos": r["pos"], "rate": r["pos"] / r["n"]} for r in splits
    }
    tr = pairs.filter("split='train'")

    def rate_by(expr, name, labels_fn=str):
        """(libellé, effectif, taux d'achat) pour chaque valeur de `expr`."""
        rows = (
            tr.groupBy(expr.alias("k"))
            .agg(F.count("*").alias("n"), F.avg(LABEL).alias("r"))
            .orderBy("k")
            .collect()
        )
        return [(labels_fn(r["k"]), r["n"], r["r"]) for r in rows]

    views = rate_by(
        F.least(F.col("p_n_views"), F.lit(6)), "views", lambda k: "6+" if k == 6 else str(k)
    )
    prev = rate_by(
        F.least(F.col("v_prev_purchases"), F.lit(3)), "prev", lambda k: "3+" if k == 3 else str(k)
    )
    cart = rate_by(F.col("p_has_cart"), "cart", lambda k: "Oui" if k else "Non")
    stats["conversion_by_cart"] = {k: {"n": n, "rate": r} for k, n, r in cart}

    fig, axes = new_fig(11, 3.4, ncols=3)
    for ax, data, title, xl in [
        (axes[0], views, "Nombre de vues du produit", "Vues du couple (avant achat)"),
        (axes[1], cart, "Ajout au panier", "Produit ajouté au panier"),
        (axes[2], prev, "Historique du visiteur", "Achats antérieurs du visiteur"),
    ]:
        ax.bar([d[0] for d in data], [d[2] for d in data], color=SEQ[4], width=0.6)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_title(title, fontsize=10)
        for x, (_, _, r) in enumerate(data):
            ax.text(x, r, f"{r:.1%}", ha="center", va="bottom", fontsize=8, color=TEXT_2)
        ax.set_xlabel(xl)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Taux d'achat des couples (train)")
    fig.tight_layout()
    save(fig, "eda_conversion_drivers")

    # Déséquilibre des classes
    fig, ax = new_fig(5.5, 2.6)
    names = ["train", "test"]
    rates = [stats["pairs_by_split"][s]["rate"] for s in names]
    ns = [stats["pairs_by_split"][s]["n"] for s in names]
    bars = ax.barh(["Apprentissage", "Test"][::-1], rates[::-1], color=SERIES[0], height=0.5)
    for b, r, n in zip(bars, rates[::-1], ns[::-1], strict=True):
        ax.text(
            r + 0.0002,
            b.get_y() + b.get_height() / 2,
            f"{r:.2%} de positifs  ({n:,} couples)".replace(",", " "),
            va="center",
            color=TEXT_2,
        )
    ax.set_xlim(0, 0.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_title("Déséquilibre des classes : ~1 couple sur 125 est acheté")
    ax.grid(axis="y", visible=False)
    save(fig, "eda_class_imbalance")


def run(spark) -> dict:
    """Enchaîne les analyses ; les événements, relus par chaque étape, sont en cache."""
    ev = spark.read.parquet(str(config.EVENTS_PARQUET)).cache()
    pairs = spark.read.parquet(str(config.PAIRS_PARQUET))
    stats: dict = {}
    for step in (
        events_overview,
        daily_activity,
        hourly_patterns,
        visitor_item_distributions,
        time_to_purchase,
    ):
        logger.info("EDA : %s", step.__name__)
        step(ev, stats)
    pairs_analysis(pairs, stats)
    save_json(stats, config.METRICS_DIR / "eda_stats.json")
    logger.info("EDA terminée : %s", stats)
    return stats


def main() -> None:
    argparse.ArgumentParser(description="Analyse exploratoire").parse_args()
    spark = get_spark("rr-eda")
    try:
        run(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
