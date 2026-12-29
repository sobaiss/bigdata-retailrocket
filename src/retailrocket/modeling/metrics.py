"""Calcul distribué des indicateurs de performance pour la classification binaire.

Les courbes PR / ROC sont obtenues en agrégeant les scores (arrondis) par
groupBy Spark : seules quelques milliers de lignes agrégées sont rapatriées
sur le driver, quelle que soit la taille du jeu évalué.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pyspark.sql.functions as F
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame

from retailrocket.features import LABEL

SCORE = "score"


def with_positive_score(pred: DataFrame, prob_col: str = "probability") -> DataFrame:
    """Ajoute la colonne `score` = P(classe 1) à partir du vecteur de probabilités.

    MLlib produit `probability` sous forme de vecteur [P(0), P(1)] ;
    vector_to_array le convertit en tableau SQL pour en extraire l'indice 1.
    """
    return pred.withColumn(SCORE, vector_to_array(F.col(prob_col))[1])


def auc_scores(df: DataFrame, score: str = SCORE) -> dict[str, float]:
    """AUC-PR et AUC-ROC exactes, calculées par l'évaluateur distribué de MLlib."""
    ev = BinaryClassificationEvaluator(rawPredictionCol=score, labelCol=LABEL)
    return {
        "auc_pr": ev.setMetricName("areaUnderPR").evaluate(df),
        "auc_roc": ev.setMetricName("areaUnderROC").evaluate(df),
    }


def score_histogram(df: DataFrame, score: str = SCORE, decimals: int = 4) -> list[tuple]:
    """(seuil, nb_positifs, nb_négatifs) par valeur de score arrondie, décroissante.

    Arrondir à 4 décimales borne le résultat à au plus 10 001 lignes, quel que
    soit le nombre de couples évalués : c'est ce qui permet de rapatrier
    l'histogramme sur le driver. Le prix est une approximation négligeable des
    courbes (les seuils sont espacés de 1e-4).
    """
    rows = (
        df.groupBy(F.round(F.col(score), decimals).alias("s"))
        .agg(F.sum(LABEL).alias("pos"), F.sum(1 - F.col(LABEL)).alias("neg"))
        .orderBy(F.desc("s"))
        .collect()
    )
    return [(float(r["s"]), int(r["pos"]), int(r["neg"])) for r in rows]


def curves(hist: list[tuple]) -> dict[str, list[float]]:
    """Courbes PR et ROC (et F1 par seuil) à partir de l'histogramme des scores.

    Balayage cumulatif : l'histogramme est trié par score décroissant ; abaisser
    le seuil jusqu'à la case s revient à prédire positif tout ce qui a un score
    >= s. On accumule donc les positifs (tp) et les négatifs (fp) case par case,
    et chaque case donne un point (précision, rappel, taux de faux positifs).
    """
    total_pos = sum(h[1] for h in hist)
    total_neg = sum(h[2] for h in hist)
    tp = fp = 0
    out: dict[str, list[float]] = {k: [] for k in ("thr", "precision", "recall", "fpr", "f1")}
    for s, pos, neg in hist:
        tp += pos
        fp += neg
        # Convention : précision 1 tant qu'aucune prédiction positive n'est faite
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / total_pos if total_pos else 0.0
        out["thr"].append(s)
        out["precision"].append(prec)
        out["recall"].append(rec)
        out["fpr"].append(fp / total_neg if total_neg else 0.0)
        out["f1"].append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return out


def average_precision(c: dict[str, list[float]]) -> float:
    """AP = somme_k (R_k - R_{k-1}) * P_k (sans interpolation)."""
    ap, prev_r = 0.0, 0.0
    for p, r in zip(c["precision"], c["recall"], strict=True):
        ap += (r - prev_r) * p
        prev_r = r
    return ap


def best_f1_threshold(df: DataFrame, score: str = SCORE) -> tuple[float, float]:
    """Seuil maximisant le F1 (à choisir sur un jeu de validation)."""
    c = curves(score_histogram(df, score))
    i = max(range(len(c["f1"])), key=c["f1"].__getitem__)
    return c["thr"][i], c["f1"][i]


@dataclass
class ThresholdMetrics:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float


def metrics_at_threshold(df: DataFrame, threshold: float, score: str = SCORE) -> ThresholdMetrics:
    """Matrice de confusion et métriques dérivées pour un seuil donné.

    Les quatre cases sont obtenues en une seule agrégation distribuée : avec
    pred et label valant 0/1, pred·label vaut 1 exactement sur les vrais positifs, etc.
    """
    pred = (F.col(score) >= threshold).cast("int")
    r = df.agg(
        F.sum(pred * F.col(LABEL)).alias("tp"),
        F.sum(pred * (1 - F.col(LABEL))).alias("fp"),
        F.sum((1 - pred) * (1 - F.col(LABEL))).alias("tn"),
        F.sum((1 - pred) * F.col(LABEL)).alias("fn"),
    ).first()
    tp, fp, tn, fn = (int(r[k] or 0) for k in ("tp", "fp", "tn", "fn"))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return ThresholdMetrics(
        threshold, tp, fp, tn, fn, (tp + tn) / (tp + fp + tn + fn), prec, rec, f1
    )


def precision_at_k(df: DataFrame, ks: list[int], score: str = SCORE) -> dict[str, float]:
    """Précision parmi les k couples les mieux classés (ciblage marketing top-k)."""
    kmax = max(ks)
    # orderBy + limit : Spark ne garde que les kmax meilleurs par partition (top-k)
    top = [r[LABEL] for r in df.orderBy(F.desc(score)).select(LABEL).limit(kmax).collect()]
    return {f"precision@{k}": sum(top[:k]) / k for k in ks}


def evaluate_scores(df: DataFrame, threshold: float, score: str = SCORE) -> dict:
    """Tous les indicateurs d'un jeu de scores : AUC, AP, métriques au seuil, P@k."""
    res = auc_scores(df, score)
    hist = score_histogram(df, score)
    c = curves(hist)
    res["average_precision"] = average_precision(c)
    res.update(asdict(metrics_at_threshold(df, threshold, score)))
    res.update(precision_at_k(df, [100, 500, 1000], score))
    res["_curves"] = c
    return res
