"""Étape 5 : évaluation et comparaison sur le jeu de test temporel.

* Baselines : classe majoritaire, règle métier « produit ajouté au panier ».
* Modèles : régression logistique, forêt aléatoire, GBT (seuils choisis sur la
  validation à l'entraînement, jamais sur le test).
* Indicateurs : AUC-PR (principal), AUC-ROC, précision / rappel / F1 au seuil,
  accuracy (pour illustrer son caractère trompeur), précision@k, temps.
* Analyses : importance des variables, matrice de confusion, erreurs par segment.

Sorties : reports/metrics/test_metrics.json, reports/metrics/results.md,
          reports/figures/eval_*.png

Usage : uv run rr-evaluate
"""

from __future__ import annotations

import argparse
import math

import pyspark.sql.functions as F
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
from pyspark.ml import PipelineModel

from retailrocket import config
from retailrocket.features import LABEL
from retailrocket.modeling.metrics import SCORE, evaluate_scores, with_positive_score
from retailrocket.plots import (
    METHOD_COLORS,
    METHOD_LABELS,
    NEUTRAL,
    SEQ,
    SERIES,
    TEXT,
    TEXT_2,
    new_fig,
    save,
)
from retailrocket.spark import get_spark
from retailrocket.utils import Timer, load_json, logger, save_json

MODELS = ["logreg", "rf", "gbt"]
BASELINES = ["majority", "cart_rule"]

# Libellés lisibles des variables pour les figures d'importance
FEATURE_LABELS = {
    "log_p_n_views": "Vues du produit par le visiteur",
    "log_p_n_carts": "Ajouts au panier du produit",
    "log_p_n_events": "Interactions visiteur-produit",
    "log_p_n_sessions": "Sessions visiteur-produit",
    "log_p_duration_min": "Durée d'intérêt (min)",
    "log_v_prev_events": "Historique visiteur : événements",
    "log_v_prev_views": "Historique visiteur : vues",
    "log_v_prev_carts": "Historique visiteur : paniers",
    "log_v_prev_purchases": "Historique visiteur : achats",
    "log_v_prev_items": "Historique visiteur : produits distincts",
    "log_v_days_since_first": "Ancienneté du visiteur (jours)",
    "log_i_prev_views": "Popularité produit : vues",
    "log_i_prev_carts": "Popularité produit : paniers",
    "log_i_prev_purchases": "Popularité produit : achats",
    "log_i_prev_visitors": "Popularité produit : visiteurs",
    "p_has_cart": "Produit ajouté au panier (0/1)",
    "p_min_to_first_cart": "Délai avant 1er ajout au panier",
    "v_is_returning": "Visiteur déjà connu (0/1)",
    "i_cart_rate": "Taux d'ajout au panier du produit",
    "i_buy_rate": "Taux d'achat du produit",
    "t0_hour": "Heure de la 1re interaction",
    "t0_dow": "Jour de la semaine",
    "t0_is_weekend": "Week-end (0/1)",
    "item_log_price": "Prix (log)",
    "item_price_missing": "Prix inconnu (0/1)",
    "item_available": "Produit disponible",
    "item_cat_depth": "Profondeur de catégorie",
    "item_has_props": "Propriétés produit connues",
}


def feature_names(df, col: str = "raw_features") -> list[str]:
    """Noms des composantes du vecteur, lus dans les métadonnées du VectorAssembler.

    Le VectorAssembler range dans le schéma (clé « ml_attr ») le nom et la
    position de chaque composante, groupés par type (numeric, binary…). Les
    remettre à plat et trier par indice donne le nom de la i-ème importance ou
    du i-ème coefficient, y compris les colonnes one-hot de la catégorie.
    """
    attrs = df.schema[col].metadata["ml_attr"]["attrs"]
    flat = [a for group in attrs.values() for a in group]
    return [a["name"] for a in sorted(flat, key=lambda a: a["idx"])]


def pretty(name: str) -> str:
    """Libellé d'affichage d'une composante (les one-hot gardent leur catégorie)."""
    if name.startswith("item_root_cat_ohe_"):
        return f"Catégorie racine = {name.rsplit('_', 1)[-1]}"
    return FEATURE_LABELS.get(name, name)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_pr_roc(results: dict, prevalence: float) -> None:
    fig, axes = new_fig(11, 4.5, ncols=2)
    ax_pr, ax_roc = axes
    ax_pr.axhline(
        prevalence,
        color=METHOD_COLORS["majority"],
        linestyle="--",
        linewidth=1.5,
        label=f"{METHOD_LABELS['majority']} (AUC-PR={prevalence:.3f})",
    )
    ax_roc.plot(
        [0, 1],
        [0, 1],
        color=METHOD_COLORS["majority"],
        linestyle="--",
        linewidth=1.5,
        label=f"{METHOD_LABELS['majority']} (AUC=0.500)",
    )
    r = results["cart_rule"]
    ax_pr.scatter(
        [r["recall"]],
        [r["precision"]],
        s=60,
        color=METHOD_COLORS["cart_rule"],
        zorder=5,
        edgecolor="white",
        linewidth=2,
        label=f"{METHOD_LABELS['cart_rule']} (P={r['precision']:.2f}, R={r['recall']:.2f})",
    )
    ax_roc.scatter(
        [r["fp"] / (r["fp"] + r["tn"])],
        [r["recall"]],
        s=60,
        zorder=5,
        color=METHOD_COLORS["cart_rule"],
        edgecolor="white",
        linewidth=2,
        label=METHOD_LABELS["cart_rule"],
    )
    for m in MODELS:
        if m not in results:
            continue
        c = results[m]["_curves"]
        ax_pr.plot(
            [0] + c["recall"],
            [c["precision"][0]] + c["precision"],
            color=METHOD_COLORS[m],
            label=f"{METHOD_LABELS[m]} (AUC-PR={results[m]['auc_pr']:.3f})",
        )
        ax_roc.plot(
            [0] + c["fpr"],
            [0] + c["recall"],
            color=METHOD_COLORS[m],
            label=f"{METHOD_LABELS[m]} (AUC={results[m]['auc_roc']:.3f})",
        )
        ax_pr.scatter(
            [results[m]["recall"]],
            [results[m]["precision"]],
            s=40,
            zorder=6,
            color=METHOD_COLORS[m],
            edgecolor="white",
            linewidth=2,
        )
    ax_pr.set(xlabel="Rappel", ylabel="Précision", xlim=(0, 1), ylim=(0, 1.02))
    ax_pr.set_title("Précision-rappel (test) ; points = seuil retenu")
    ax_pr.legend(fontsize=8, loc="upper right")
    ax_roc.set(
        xlabel="Taux de faux positifs",
        ylabel="Taux de vrais positifs (rappel)",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax_roc.set_title("ROC (test)")
    ax_roc.legend(fontsize=8, loc="lower right")
    save(fig, "eval_pr_roc")


def plot_metric_bars(results: dict, train_info: dict) -> None:
    methods = [m for m in BASELINES + MODELS if m in results]
    names = [METHOD_LABELS[m].replace("Baseline : ", "").replace("règle ", "") for m in methods]
    fig, axes = new_fig(
        12, 3.8, ncols=3, layout="constrained", gridspec_kw={"width_ratios": [1, 0.75, 1.1]}
    )
    for ax, key, title in [
        (axes[0], "auc_pr", "AUC-PR (indicateur principal)"),
        (axes[1], "f1", "F1 au seuil retenu"),
    ]:
        vals = [results[m][key] for m in methods]
        bars = ax.barh(
            names[::-1], vals[::-1], color=[METHOD_COLORS[m] for m in methods][::-1], height=0.6
        )
        for b, v in zip(bars, vals[::-1], strict=True):
            ax.text(
                v + 0.01,
                b.get_y() + b.get_height() / 2,
                f"{v:.3f}",
                va="center",
                color=TEXT_2,
                fontsize=9,
            )
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])
    mods = [m for m in MODELS if m in train_info]
    t_fit = [train_info[m]["train_time_s"] for m in mods]
    t_tune = [train_info[m]["tuning_time_s"] for m in mods]
    y = list(range(len(mods)))[::-1]
    axes[2].barh(y, t_tune, color=SEQ[1], height=0.6, label="Réglage (grille complète)")
    axes[2].barh(
        y,
        t_fit,
        color=[METHOD_COLORS[m] for m in mods],
        height=0.6,
        label="Entraînement du modèle final",
    )
    for yi, tf, tt in zip(y, t_fit, t_tune, strict=True):
        axes[2].text(tt + 5, yi, f"{tf:.0f} s / {tt:.0f} s", va="center", color=TEXT_2, fontsize=9)
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([METHOD_LABELS[m] for m in mods])
    axes[2].set_xlim(0, max(t_tune) * 1.45)
    axes[2].set_title("Temps (s) : modèle final / réglage")
    axes[2].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    axes[2].grid(axis="y", visible=False)
    save(fig, "eval_metrics_bars")


def plot_importances(importances: dict) -> None:
    panels = [m for m in ["gbt", "rf", "logreg"] if m in importances]
    fig, axes = new_fig(5 * len(panels), 5.2, ncols=len(panels))
    if len(panels) == 1:
        axes = [axes]
    for ax, m in zip(axes, panels, strict=True):
        items = importances[m][:12]
        labels = [pretty(n) for n, _ in items][::-1]
        vals = [v for _, v in items][::-1]
        if m == "logreg":
            colors = [SERIES[0] if v > 0 else SERIES[7] for v in vals]
            ax.axvline(0, color=NEUTRAL, linewidth=1)
            ax.set_title(
                "Rég. logistique : coefficients\n(variables standardisées ; bleu + / rouge −)"
            )
        else:
            colors = METHOD_COLORS[m]
            ax.set_title(f"{METHOD_LABELS[m]} : importance\n(réduction d'impureté normalisée)")
        ax.barh(labels, vals, color=colors, height=0.65)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "eval_feature_importance")


def plot_confusion(res: dict, name: str) -> None:
    mat = [[res["tn"], res["fp"]], [res["fn"], res["tp"]]]
    total = sum(sum(r) for r in mat)
    fig, ax = new_fig(4.6, 3.8)
    lo = math.log10(max(min(min(r) for r in mat), 1))
    hi = math.log10(max(max(r) for r in mat))
    for i in range(2):
        for j in range(2):
            v = mat[i][j]
            k = round((math.log10(max(v, 1)) - lo) / (hi - lo) * 6) if hi > lo else 0
            shade = SEQ[max(0, min(6, k))]
            ax.add_patch(Rectangle((j, 1 - i), 0.98, 0.98, color=shade))
            dark = SEQ.index(shade) >= 4
            ax.text(
                j + 0.49,
                1 - i + 0.55,
                f"{v:,}".replace(",", " "),
                ha="center",
                va="center",
                fontsize=13,
                weight="bold",
                color="white" if dark else TEXT,
            )
            ax.text(
                j + 0.49,
                1 - i + 0.33,
                f"{v / total:.2%}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if dark else TEXT_2,
            )
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.49, 1.49], ["Prédit : pas d'achat", "Prédit : achat"])
    ax.set_yticks([1.49, 0.49], ["Réel : pas d'achat", "Réel : achat"])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Matrice de confusion — {METHOD_LABELS[name]}\n(seuil = {res['threshold']:.3f})")
    save(fig, "eval_confusion_matrix")


def plot_threshold(res: dict, name: str, val_threshold: float) -> None:
    c = res["_curves"]
    fig, ax = new_fig(7, 3.6)
    ax.plot(c["thr"], c["precision"], color=SERIES[0], label="Précision")
    ax.plot(c["thr"], c["recall"], color=SERIES[1], label="Rappel")
    ax.plot(c["thr"], c["f1"], color=SERIES[2], label="F1")
    ax.axvline(val_threshold, color=NEUTRAL, linestyle="--", linewidth=1)
    ax.text(val_threshold, 1.03, " seuil choisi sur la validation", color=TEXT_2, fontsize=8)
    ax.set(xlabel="Seuil de décision sur P(achat)", ylim=(0, 1.08), xlim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title(f"Arbitrage précision / rappel — {METHOD_LABELS[name]} (test)")
    # Zone vide entre la courbe de rappel (haut) et celles de précision / F1 (bas)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.62), ncol=3)
    save(fig, "eval_threshold")


# ----------------------------------------------------------------------------
# Analyse des erreurs
# ----------------------------------------------------------------------------
def error_analysis(pred, threshold: float) -> dict:
    """Où le modèle se trompe-t-il ? Deux vues, toutes deux agrégées par Spark.

    * segments : rappel et précision par sous-population (avec / sans panier,
      visiteur connu / nouveau, nombre de vues…) ;
    * profils  : moyenne de quelques variables pour chaque case de la matrice
      de confusion (TP, FP, FN, TN), pour décrire un faux positif « typique ».
    """
    p = pred.withColumn("pred", (F.col(SCORE) >= threshold).cast("int"))
    segments = {
        "panier": F.when(F.col("p_has_cart") == 1, "avec panier").otherwise("sans panier"),
        "visiteur": F.when(F.col("v_is_returning") == 1, "connu").otherwise("nouveau"),
        "vues": F.when(F.col("p_n_views") == 0, "0")
        .when(F.col("p_n_views") == 1, "1")
        .when(F.col("p_n_views") <= 3, "2-3")
        .otherwise("4+"),
        "achats_passes": F.when(F.col("v_prev_purchases") > 0, "déjà acheteur").otherwise(
            "jamais acheté"
        ),
        "propriétés": F.when(F.col("item_has_props") == 1, "connues").otherwise("inconnues"),
    }
    out: dict = {"segments": {}}
    for seg, expr in segments.items():
        rows = (
            p.groupBy(expr.alias("k"))
            .agg(
                F.count("*").alias("n"),
                F.sum(LABEL).alias("pos"),
                F.sum(F.col("pred") * F.col(LABEL)).alias("tp"),
                F.sum(F.col("pred") * (1 - F.col(LABEL))).alias("fp"),
                F.sum((1 - F.col("pred")) * F.col(LABEL)).alias("fn"),
            )
            .orderBy("k")
            .collect()
        )
        out["segments"][seg] = [
            {
                **r.asDict(),
                "recall": r["tp"] / r["pos"] if r["pos"] else None,
                "precision": r["tp"] / (r["tp"] + r["fp"]) if r["tp"] + r["fp"] else None,
            }
            for r in rows
        ]
    profile_cols = [
        "p_n_views",
        "p_n_carts",
        "p_duration_min",
        "v_prev_events",
        "v_prev_purchases",
        "i_prev_views",
        "i_buy_rate",
        "p_has_cart",
    ]
    kind = (
        F.when((F.col("pred") == 1) & (F.col(LABEL) == 1), "TP")
        .when((F.col("pred") == 1) & (F.col(LABEL) == 0), "FP")
        .when((F.col("pred") == 0) & (F.col(LABEL) == 1), "FN")
        .otherwise("TN")
    )
    rows = (
        p.groupBy(kind.alias("kind"))
        .agg(F.count("*").alias("n"), *[F.avg(c).alias(c) for c in profile_cols])
        .collect()
    )
    out["profiles"] = {r["kind"]: r.asDict() for r in rows}
    return out


# ----------------------------------------------------------------------------
def write_markdown(results: dict, train_info: dict, best: str) -> None:
    """Tableau récapitulatif reports/metrics/results.md (repris dans le rapport)."""
    lines = [
        "| Méthode | AUC-PR | AP | AUC-ROC | Précision | Rappel | F1 | Accuracy | P@100 | P@1000 "
        "| Entraînement (s) | Réglage (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in BASELINES + MODELS:
        if m not in results:
            continue
        r = results[m]
        ti = train_info.get(m, {})
        lines.append(
            f"| {METHOD_LABELS[m]}{' **(retenu)**' if m == best else ''} | {r['auc_pr']:.4f} "
            f"| {r['average_precision']:.4f} | {r['auc_roc']:.4f} | {r['precision']:.4f} "
            f"| {r['recall']:.4f} | {r['f1']:.4f} | {r['accuracy']:.4f} | {r['precision@100']:.2f} "
            f"| {r['precision@1000']:.3f} | {ti.get('train_time_s', 0):.1f} "
            f"| {ti.get('tuning_time_s', 0):.1f} |"
        )
    path = config.METRICS_DIR / "results.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(spark) -> dict:
    """Évalue baselines et modèles sur le test, trace les figures, écrit les JSON."""
    test = spark.read.parquet(str(config.PAIRS_PARQUET)).filter("split = 'test'").cache()
    n_test = test.count()
    prevalence = test.agg(F.avg(LABEL)).first()[0]
    logger.info("Test : %d couples, %.3f%% positifs", n_test, 100 * prevalence)

    results: dict = {}
    train_info: dict = {}
    importances: dict = {}
    preds: dict = {}

    # Les baselines sont exprimées comme des scores, ce qui permet de leur
    # appliquer exactement le même code d'évaluation que les modèles :
    #   majority  : score 0 partout -> ne prédit jamais d'achat ;
    #   cart_rule : score = 1 si le produit a été mis au panier, 0 sinon.
    results["majority"] = evaluate_scores(test.withColumn(SCORE, F.lit(0.0)), threshold=0.5)
    results["cart_rule"] = evaluate_scores(
        test.withColumn(SCORE, F.col("p_has_cart").cast("double")), threshold=0.5
    )

    # Colonnes conservées dans les prédictions mises en cache : le score, la
    # cible et les seules variables utiles à l'analyse des erreurs (on évite de
    # garder en mémoire les vecteurs de variables, volumineux).
    keep = [
        "visitorid",
        "itemid",
        LABEL,
        SCORE,
        "p_n_views",
        "p_n_carts",
        "p_has_cart",
        "p_duration_min",
        "v_prev_events",
        "v_prev_purchases",
        "v_is_returning",
        "i_prev_views",
        "i_buy_rate",
        "item_has_props",
    ]
    for m in MODELS:
        path = config.MODELS_DIR / m
        if not path.exists():
            logger.warning("Modèle %s absent, ignoré", m)
            continue
        info = load_json(config.METRICS_DIR / f"train_{m}.json")
        train_info[m] = info
        model = PipelineModel.load(str(path))
        with Timer(f"{m} inference") as t_inf:
            transformed = model.transform(test)
            pred = with_positive_score(transformed).select(*keep).cache()
            pred.count()  # action qui force le calcul : c'est elle qui est chronométrée
        # Seuil appris sur la validation à l'entraînement (jamais réglé sur le test)
        res = evaluate_scores(pred, threshold=info["threshold"])
        res["inference_time_s"] = t_inf.elapsed
        results[m] = res
        preds[m] = pred

        names = feature_names(transformed)
        clf = model.stages[-1]
        # Importance : coefficients (variables standardisées, donc comparables)
        # pour la logistique, réduction d'impureté normalisée pour les arbres.
        if m == "logreg":
            coefs = clf.coefficients.toArray().tolist()
            imp = sorted(zip(names, coefs, strict=True), key=lambda t: -abs(t[1]))
        else:
            vals = clf.featureImportances.toArray().tolist()
            imp = sorted(zip(names, vals, strict=True), key=lambda t: -t[1])
        importances[m] = imp
        logger.info("[%s] test AUC-PR=%.4f F1=%.4f", m, res["auc_pr"], res["f1"])

    # Modèle mis en avant dans les figures et l'analyse d'erreurs : meilleure
    # AUC-PR. C'est la comparaison finale ; aucun paramètre n'est ajusté ici.
    best = max((m for m in MODELS if m in results), key=lambda m: results[m]["auc_pr"])
    errors = error_analysis(preds[best], results[best]["threshold"])

    plot_pr_roc(results, prevalence)
    plot_metric_bars(results, train_info)
    plot_importances(importances)
    plot_confusion(results[best], best)
    plot_threshold(results[best], best, results[best]["threshold"])

    all_pairs = spark.read.parquet(str(config.PAIRS_PARQUET)).filter("split != 'excluded'")
    summary = {
        "spark_version": spark.version,
        "pairs_with_props_share": all_pairs.agg(F.avg("item_has_props")).first()[0],
        "n_test": n_test,
        "prevalence": prevalence,
        "best_model": best,
        "results": {m: {k: v for k, v in r.items() if k != "_curves"} for m, r in results.items()},
        "train": {m: {k: v for k, v in t.items()} for m, t in train_info.items()},
        "feature_importance": {m: imp[:20] for m, imp in importances.items()},
        "error_analysis": errors,
    }
    save_json(summary, config.METRICS_DIR / "test_metrics.json")
    write_markdown(results, train_info, best)
    logger.info(
        "Meilleur modèle : %s\n%s",
        best,
        (config.METRICS_DIR / "results.md").read_text(encoding="utf-8"),
    )
    return summary


def main() -> None:
    argparse.ArgumentParser(description="Évaluation sur le jeu de test").parse_args()
    spark = get_spark("rr-evaluate")
    try:
        run(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
